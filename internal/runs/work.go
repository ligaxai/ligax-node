package runs

import (
	"context"
	"crypto/sha256"
	"encoding/hex"
	"errors"
	"fmt"
	"io"
	"math"
	"net/http"
	"net/url"
	"os"
	"path/filepath"
	"regexp"
	"strings"
	"sync"
	"time"

	"github.com/ligaxai/ligax-node/engine"
	"github.com/ligaxai/ligax-node/internal/wedge"
	"github.com/ligaxai/ligax-node/protocol"
)

// Wedge's error codes a failed run is reported with (it shows only these).
const (
	codeBaseUnavailable   = "base_model_unavailable"
	codeWorkerUnavailable = "worker_unavailable"
	codeDataUnreadable    = "dataset_unreadable"
	codeDataInvalid       = "dataset_invalid"
	codeOOM               = "out_of_memory"
	codeTrainingFailed    = "training_failed"
	codeUploadFailed      = "upload_failed"
	codeBadUpload         = "bad_upload"
	codeRunaway           = "runaway"
	codeInterrupted       = "interrupted"
)

// plainName is a file name with no folder in it: the only kind an adapter may hold. Weights and their
// config only; nothing a server would run.
var plainName = regexp.MustCompile(`^[A-Za-z0-9._-]{1,128}\.(safetensors|json)$`)

// resultExtra are the files one result format may hold beyond plainName, each by its exact name. A trainer whose
// model is not weights and config names its own files here, so the rule widens for that format alone and never
// for every pack: a language-model adapter still cannot return a .txt. decision-lightgbm's model.txt is LightGBM's
// own text model, which the decisions service loads as it is (data a library parses, not code it runs).
var resultExtra = map[string]map[string]bool{
	engine.FormatDecisionLightGBM: {"model.txt": true},
}

// resultName says whether a finished run of format may return a file called n.
func resultName(format, n string) bool { return plainName.MatchString(n) || resultExtra[format][n] }

// maxAdapterFile caps one adapter file: a rank-64 LoRA of a large base is a few GB at most.
const maxAdapterFile = 8 << 30

// uploadPatience is how long, in waits between tries, storing the adapter is tried before the run fails:
// a day, since the training it would waste took hours. uploadWaitMax is the longest wait between tries.
const (
	uploadPatience = 24 * time.Hour
	uploadWaitMax  = 5 * time.Minute
)

// work carries out one run, from fetching to its last report. ctx ends when the run is stopped or the
// program is; parent only when the program is.
func (m *Manager) work(ctx, parent context.Context, a *active) {
	args := a.rec.Args
	dir := m.runDir(args.JobID, args.Attempt)
	data, out := filepath.Join(dir, "data"), filepath.Join(dir, "out")
	if a.reason() != "" {
		m.stopped(parent, a) // a train.stop came before the program last stopped
		return
	}
	if a.rec.Adapter != nil {
		m.store(ctx, parent, a) // trained before the program last stopped: only the upload is left
		return
	}
	if a.rec.Build != nil {
		m.build(ctx, parent, a) // build.start: build.go
		return
	}
	// A base-free run (base null: a trainer that uses none) has no base folder: nothing is fetched or mounted for
	// it, and the pack is sent "base": null, never a path to an empty folder it might read as a base.
	folders, bdir := []string{data, out}, ""
	if args.Base != nil {
		bdir = m.baseDir(args.Base.RepoID, args.Base.Revision)
		folders = append(folders, bdir)
	}
	for _, d := range folders {
		if err := os.MkdirAll(d, 0o700); err != nil {
			m.fail(a, codeTrainingFailed, "This machine could not make the run's folders.")
			return
		}
	}
	orderID := a.rec.OrderID
	if a.resumed {
		orderID = ""
	}
	getting := "Getting the base model and the data."
	if args.Base == nil {
		getting = "Getting the data."
	}
	m.say(a, protocol.RunPreparing, 0, getting, orderID)

	f := &fetcher{HTTP: m.HTTP, Free: m.Free, Sleep: m.Sleep}
	var base any // null for a base-free run
	if args.Base != nil {
		for _, file := range args.Base.Files {
			if err := f.fetch(ctx, file.Link, file.SHA256, filepath.Join(bdir, file.Name)); err != nil {
				m.fetchFailed(ctx, parent, a, err, codeBaseUnavailable, "the base model")
				return
			}
		}
		base = map[string]any{"repo_id": args.Base.RepoID, "revision": args.Base.Revision, "path": bdir}
	}
	dataset := filepath.Join(data, "dataset.jsonl")
	if err := f.fetch(ctx, args.Links.Dataset.Link, args.Links.Dataset.SHA256, dataset); err != nil {
		m.fetchFailed(ctx, parent, a, err, codeDataUnreadable, "the data")
		return
	}
	var held any // null when the run has no held-out set
	if args.Links.HeldOut != nil {
		p := filepath.Join(data, "held_out.jsonl")
		if err := f.fetch(ctx, args.Links.HeldOut.Link, args.Links.HeldOut.SHA256, p); err != nil {
			m.fetchFailed(ctx, parent, a, err, codeDataUnreadable, "the held-out data")
			return
		}
		held = p
	}

	image := m.takePack(a, args.Engine)
	if puller, ok := m.Launcher.(interface {
		Pull(context.Context, string) error
	}); ok && strings.Contains(image, "@") {
		if err := puller.Pull(ctx, image); err != nil {
			if m.interrupted(ctx, parent, a) {
				return
			}
			m.Log.Warn("pack image", "error", err.Error())
			m.fail(a, codeTrainingFailed, "This machine could not get the trainer.")
			return
		}
	}
	limit := m.memoryCap()
	if limit == 0 && m.Memory != nil {
		if _, _, ok := m.Memory(); ok {
			// Too little free for anything: another machine may have room (Wedge tries one first).
			m.fail(a, codeOOM, "Too little memory was free on this machine to train.")
			return
		}
	}
	name := "ligax-run-" + filepath.Base(dir)[2:]
	// A container of this name left by a program that was killed would make the new one fail to start,
	// and could still be writing to the run's folders: it goes before anything here touches them.
	m.Launcher.Remove(name)
	mounts := []Mount{{Path: data}, {Path: out, Write: true}}
	if bdir != "" {
		mounts = append([]Mount{{Path: bdir}}, mounts...)
	}
	cmd, err := m.Launcher.Command(image, name, mounts)
	if err == nil {
		if p, ok := m.Launcher.(interface{ Prepare([]Mount) error }); ok {
			err = p.Prepare(mounts)
		}
	}
	if err != nil {
		m.Log.Error("pack command", "error", err.Error())
		m.fail(a, codeTrainingFailed, "This machine could not start the trainer.")
		return
	}
	var resume any
	if a.rec.Checkpoint != "" {
		resume = a.rec.Checkpoint
	}
	req := map[string]any{
		"v": 1, "job_id": args.JobID, "attempt": args.Attempt,
		"base":   base,
		"method": args.Method, "settings": args.Settings,
		"dataset_path": dataset, "held_out_path": held, "output_dir": out, "resume_from": resume,
	}
	if limit > 0 {
		req["memory_cap_bytes"] = limit
	}
	if ctx.Err() != nil {
		m.interrupted(ctx, parent, a)
		return
	}
	// The pack's own context is ctx: when it ends the pack is asked to stop and saves a checkpoint.
	run, err := engine.Pack{Command: cmd, MemoryLimit: uint64(max(limit, 0))}.Start(ctx, "train", req)
	if err != nil {
		m.Log.Error("pack start", "error", err.Error())
		m.fail(a, codeTrainingFailed, "This machine could not start the trainer.")
		return
	}
	a.mu.Lock()
	a.pack = run
	// Docker's Remove ends the container; a native pack has none, so the pack's own process group (or Job
	// Object) is killed as well. For Docker that kill reaches only the docker client, already ending.
	a.kill = func() { m.Launcher.Remove(name); run.Kill() }
	why := a.why
	a.mu.Unlock()
	if why == stopGuard {
		go func() { m.Launcher.Remove(name); run.Kill() }() // halted by the guard while the pack was starting
	}

	started := time.Now()
	spent := func() float64 { return a.rec.Spent + time.Since(started).Seconds() }
	unguard := m.watchRun(ctx, a)
	defer unguard()
	// A metric point is held until the next one, so a held-out loss the trainer logs on its own line for
	// the same step joins that step's point: Wedge keeps one point per step.
	var point *protocol.Metric
	sendPoint := func() {
		if point == nil {
			return
		}
		a.mu.Lock()
		state, prog := a.state, a.prog
		a.mu.Unlock()
		m.report(a, protocol.Report{State: state, Progress: &prog, Metrics: []protocol.Metric{*point}}, spent())
		point = nil
	}
	for e := range run.Events() {
		switch e.T {
		case "progress":
			state := e.State
			if state != protocol.RunTraining && state != protocol.RunSaving {
				state = protocol.RunPreparing
			}
			p := 0
			if e.Progress != nil {
				p = int(math.Floor(*e.Progress * 0.95)) // the last 5 are uploading and Wedge's check
			}
			m.report(a, protocol.Report{State: state, Progress: &p}, spent())
		case "metric":
			var pt struct {
				Step         *int     `json:"step"`
				Loss         *float64 `json:"loss"`
				EvalLoss     *float64 `json:"eval_loss"`
				LearningRate *float64 `json:"learning_rate"`
				Epoch        *float64 `json:"epoch"`
				TokensSeen   *int64   `json:"tokens_seen"`
			}
			if e.Decode(&pt) != nil || pt.Step == nil {
				continue
			}
			if pt.TokensSeen != nil && *pt.TokensSeen > a.rec.Tokens {
				a.rec.Tokens = *pt.TokensSeen
			}
			if point != nil && point.Step != *pt.Step {
				sendPoint()
			}
			if point == nil {
				point = &protocol.Metric{Step: *pt.Step}
			}
			point.Loss = or(pt.Loss, point.Loss)
			point.EvalLoss = or(pt.EvalLoss, point.EvalLoss)
			point.LearningRate = or(pt.LearningRate, point.LearningRate)
			point.Epoch = or(pt.Epoch, point.Epoch)
		case "checkpoint":
			if e.Dir != "" && within(e.Dir, out) {
				a.rec.Checkpoint = e.Dir
				if e.Step != nil {
					a.rec.Step = *e.Step
				}
				a.rec.Spent = spent()
				started = time.Now()
				a.mu.Lock()
				a.rec.Prog = a.prog
				a.mu.Unlock()
				_ = m.saveRecord(&a.rec)
			}
		}
	}
	unguard()
	sendPoint()
	a.rec.Spent = spent()
	end := run.Final()
	// The trainer has ended; its container goes before anything is reported, so a run Wedge hears has
	// ended holds nothing on this machine any more but its files.
	m.Launcher.Remove(name)
	a.mu.Lock()
	a.kill = nil
	a.mu.Unlock()
	if end.T == "result" && a.reason() == "" {
		m.finish(ctx, parent, a, end, out)
		return
	}
	switch why := a.reason(); {
	case end.Code == "stopped" || why != "":
		m.stopped(parent, a)
	case end.Code == "out_of_memory":
		m.fail(a, codeOOM, "The trainer needed more memory than this machine had free.")
	case end.Code == "bad_request":
		m.fail(a, codeDataInvalid, short(end.Message))
	case end.Code == engine.CodeNoGPU:
		// Wedge treats worker_unavailable as final today: the job fails rather than moving to another machine. The
		// self-test should have kept the job off this machine; one that loses its GPU after passing is the gap,
		// and re-placing on worker_unavailable (with this machine refused) is Wedge's follow-up, not the node's.
		m.fail(a, codeWorkerUnavailable, "This machine has no GPU the trainer can use.")
	case end.Code == "base_missing":
		m.fail(a, codeBaseUnavailable, "The base model's files were not complete.")
	default:
		msg := end.Message
		if msg == "" {
			msg = "Training failed."
		}
		m.fail(a, codeTrainingFailed, short(msg))
	}
}

// watchRun starts what watches a pack while it runs: the memory guard and, on a machine that can tell, the
// power source. The returned func stops both, once; call it when the pack's events end.
//
// The guard watches the pack only: once its events end, hashing and storing the files use little memory, and a
// guard trip then would throw away finished work as "runaway". A laptop trains only on mains power (R3.4a).
// Watched while the pack runs, as the guard is: unplugged then, the pack is asked to stop, and Wedge starts the
// run again as a new attempt (interrupted), from the start: this attempt's checkpoint goes with its files.
// Storing finished files is not stopped.
func (m *Manager) watchRun(ctx context.Context, a *active) func() {
	unguard := func() {}
	if g := m.guardFor(a); g != nil {
		gctx, gstop := context.WithCancel(ctx)
		g.Guard()
		go g.Run(gctx)
		var once sync.Once
		unguard = func() { once.Do(func() { g.Release(); gstop() }) }
	}
	if m.OnMains != nil {
		pctx, pstop := context.WithCancel(ctx)
		go m.watchPower(pctx, a)
		var once sync.Once
		prev := unguard
		unguard = func() { once.Do(func() { prev(); pstop() }) }
	}
	return unguard
}

// stopped ends a run that stopped, in the way its reason asks.
func (m *Manager) stopped(parent context.Context, a *active) {
	switch a.reason() {
	case stopOwner:
		m.end(a, protocol.Report{State: protocol.RunStopped, Message: "Stopped."})
	case stopGuard:
		m.end(a, protocol.Report{State: protocol.RunFailed, Code: codeRunaway,
			Message: "Training was stopped to keep memory free for the machine's other programs."})
	case stopUnplugged:
		// Wedge reads failed with code interrupted as INTERRUPTED: the run starts again, counted against its
		// restarts, on a machine that is plugged in.
		m.end(a, protocol.Report{State: protocol.RunFailed, Code: codeInterrupted,
			Message: "Training stopped because the machine was unplugged from power."})
	case stopMoved, stopGone:
		a.mu.Lock()
		a.ended = true
		order := a.stopOrder
		a.mu.Unlock()
		m.forgetRun(a.rec.Args.JobID, a.rec.Args.Attempt)
		if order != "" {
			m.box.add(protocol.Report{OrderID: order, State: protocol.ReportDone})
			m.poke()
		}
	default:
		if parent.Err() != nil {
			// The program is stopping: the run waits on disk with its checkpoint (or its adapter) and goes
			// on next start.
			a.mu.Lock()
			a.rec.Prog, a.rec.StopOrder = a.prog, a.stopOrder
			a.mu.Unlock()
			_ = m.saveRecord(&a.rec)
			m.Log.Info("run left for the next start", "job_id", a.rec.Args.JobID, "checkpoint", a.rec.Step)
			return
		}
		// The pack stopped on its own (stdin closed for another reason): count it as a failure.
		m.fail(a, codeTrainingFailed, "The trainer stopped unexpectedly.")
	}
}

// interrupted handles a context that ended before the pack started. It says whether it did.
func (m *Manager) interrupted(ctx, parent context.Context, a *active) bool {
	if ctx.Err() == nil {
		return false
	}
	m.stopped(parent, a)
	return true
}

func (m *Manager) fetchFailed(ctx, parent context.Context, a *active, err error, code, what string) {
	if m.interrupted(ctx, parent, a) {
		return
	}
	m.Log.Warn("fetch", "job_id", a.rec.Args.JobID, "what", what, "error", scrub(err))
	switch {
	case errors.Is(err, errBadHash):
		m.fail(a, code, "The downloaded "+strings.TrimPrefix(what, "the ")+" did not match what LigaX sent.")
	case errors.Is(err, errLowDisk):
		m.fail(a, codeTrainingFailed, "This machine has too little disk free for "+what+".")
	default:
		m.fail(a, code, "This machine could not download "+what+".")
	}
}

// finish checks the adapter the trainer named and keeps it in the record, then stores it.
func (m *Manager) finish(ctx, parent context.Context, a *active, end engine.Event, out string) {
	var res struct {
		Adapter    engine.Adapter `json:"adapter"`
		TokensSeen *int64         `json:"tokens_seen"`
	}
	// The output folder itself must still be the real folder the program made: a pack that replaced it with a
	// link would have the program read and upload files from wherever the link points.
	if fi, err := os.Lstat(out); err != nil || !fi.IsDir() {
		m.fail(a, codeTrainingFailed, "The trainer's output folder was replaced.")
		return
	}
	if end.Decode(&res) != nil || res.Adapter.Format == "" || !within(res.Adapter.Dir, out) || len(res.Adapter.Files) == 0 {
		m.fail(a, codeTrainingFailed, "The trainer's result did not name its adapter.")
		return
	}
	if res.TokensSeen != nil && *res.TokensSeen > a.rec.Tokens {
		a.rec.Tokens = *res.TokensSeen
	}
	var files []protocol.PlannedFile
	for _, n := range res.Adapter.Files {
		if !resultName(res.Adapter.Format, n) {
			m.fail(a, codeTrainingFailed, "The trainer named an adapter file that is not a plain weights or config file.")
			return
		}
		pf, err := describe(ctx, out, filepath.Join(res.Adapter.Dir, n))
		if err != nil {
			if m.interrupted(ctx, parent, a) {
				return
			}
			m.Log.Warn("adapter", "job_id", a.rec.Args.JobID, "file", n, "error", err.Error())
			m.fail(a, codeTrainingFailed, "The adapter's files could not be read.")
			return
		}
		files = append(files, pf)
	}
	a.rec.Adapter = &savedAdapter{Format: res.Adapter.Format, Dir: res.Adapter.Dir, Files: files}
	_ = m.saveRecord(&a.rec)
	m.store(ctx, parent, a)
}

// store uploads the adapter in the record and reports the run done with its files.
func (m *Manager) store(ctx, parent context.Context, a *active) {
	ad := a.rec.Adapter
	p := 96
	what := "the adapter"
	if a.rec.Build != nil {
		what = "the build"
	}
	m.report(a, protocol.Report{State: protocol.RunUploading, Progress: &p, Message: "Storing " + what + "."}, a.rec.Spent)
	switch err := m.upload(ctx, a, ad.Dir, ad.Files); {
	case err == nil:
	case wedge.Code(err) == protocol.CodeAttemptSuperseded:
		a.mu.Lock()
		a.why = stopMoved
		a.mu.Unlock()
		m.stopped(parent, a)
		return
	case ctx.Err() != nil:
		m.stopped(parent, a) // stopped, moved, removed, or the program is stopping: the record keeps the adapter
		return
	default:
		m.Log.Warn("upload", "job_id", a.rec.Args.JobID, "error", scrub(err))
		code := codeUploadFailed
		var we *wedge.Error
		if errors.As(err, &we) && we.Status == 422 {
			code = codeBadUpload
		}
		m.fail(a, code, "The files could not be stored.")
		return
	}
	done := 100
	if b := a.rec.Build; b != nil {
		m.end(a, protocol.Report{State: protocol.RunDone, Progress: &done, Message: "Built.",
			Output: &protocol.OutputReport{Kind: b.Kind, Format: ad.Format, Files: ad.Files}})
		return
	}
	m.end(a, protocol.Report{State: protocol.RunDone, Progress: &done, Message: "Trained.",
		Adapter: &protocol.AdapterReport{Format: ad.Format, Files: ad.Files}})
}

// upload asks Wedge for a link per file, checks each against the bucket list, and PUTs each file with
// exactly the headers it was signed for. Tried again through an outage of up to uploadPatience; each try
// asks for fresh links, so an expired one is not a reason to stop.
func (m *Manager) upload(ctx context.Context, a *active, dir string, files []protocol.PlannedFile) error {
	wait, waited := 5*time.Second, time.Duration(0)
	for {
		err := m.upload1(ctx, a, dir, files)
		if err == nil || ctx.Err() != nil || !retryable(err) || waited >= uploadPatience {
			return err
		}
		if m.Sleep(ctx, wait) != nil {
			return ctx.Err()
		}
		waited += wait
		wait = min(wait*2, uploadWaitMax)
	}
}

// errStored is storage saying the file is already there (written once, x-goog-if-generation-match: 0):
// an earlier try got it in, and Wedge checks its hash.
var errStored = errors.New("already stored")

func (m *Manager) upload1(ctx context.Context, a *active, dir string, files []protocol.PlannedFile) error {
	token, err := m.Token(ctx)
	if err != nil {
		return err
	}
	ans, err := m.Wedge.Uploads(ctx, token, protocol.UploadRequest{
		JobID: a.rec.Args.JobID, Attempt: a.rec.Args.Attempt, Files: files,
	})
	if err != nil {
		return err
	}
	out := filepath.Join(m.runDir(a.rec.Args.JobID, a.rec.Args.Attempt), "out")
	byName := map[string]protocol.UploadLink{}
	for _, l := range ans.Links {
		if err := protocol.CheckLink("uploads.link", l.Link, m.storage()); err != nil {
			return &wedge.Error{Status: 422, Code: "bad_link", Message: err.Error()}
		}
		byName[l.Name] = l
	}
	for _, f := range files {
		l, ok := byName[f.Name]
		if !ok {
			return &wedge.Error{Status: 422, Code: "invalid", Message: "no upload link for " + f.Name}
		}
		if err := m.put(ctx, out, filepath.Join(dir, f.Name), f.Size, l); err != nil && !errors.Is(err, errStored) {
			return err
		}
	}
	return nil
}

func (m *Manager) put(ctx context.Context, out, path string, size int64, l protocol.UploadLink) error {
	file, fi, err := openRegular(out, path)
	if err != nil {
		return &wedge.Error{Status: 422, Code: "bad_file", Message: "an adapter file is no longer a plain file"}
	}
	defer file.Close()
	if fi.Size() != size {
		return &wedge.Error{Status: 422, Code: "bad_file", Message: "an adapter file changed after it was hashed"}
	}
	req, err := http.NewRequestWithContext(ctx, http.MethodPut, l.Link, file)
	if err != nil {
		return err
	}
	req.ContentLength = size
	req.Header.Set("Content-Type", "application/octet-stream")
	for k, v := range l.Headers {
		req.Header.Set(k, v)
	}
	res, err := m.HTTP.Do(req)
	if err != nil {
		return err
	}
	defer res.Body.Close()
	_, _ = io.Copy(io.Discard, io.LimitReader(res.Body, 64<<10))
	switch {
	case res.StatusCode < 300:
		return nil
	case res.StatusCode == http.StatusPreconditionFailed:
		return errStored
	case res.StatusCode >= 500 || res.StatusCode == http.StatusTooManyRequests:
		return fmt.Errorf("storage answered %d", res.StatusCode)
	default:
		// An expired link (403) is asked for again; anything else ends the upload.
		return &wedge.Error{Status: res.StatusCode, Code: fmt.Sprintf("storage_%d", res.StatusCode)}
	}
}

func retryable(err error) bool {
	var we *wedge.Error
	if !errors.As(err, &we) {
		return true // the network
	}
	return we.Status >= 500 || we.Status == http.StatusForbidden || strings.HasPrefix(we.Code, "http_")
}

// say reports a state change with a message, and the order's id on the run's first report.
func (m *Manager) say(a *active, state string, progress int, msg, orderID string) {
	m.report(a, protocol.Report{OrderID: orderID, State: state, Progress: &progress, Message: msg}, a.rec.Spent)
}

// report queues one report about the run, with its usage so far, and keeps the heartbeat's view.
func (m *Manager) report(a *active, r protocol.Report, spent float64) {
	r.JobID, r.Attempt = a.rec.Args.JobID, a.rec.Args.Attempt
	u := &protocol.Usage{GPUSeconds: math.Round(spent)}
	if a.rec.Tokens > 0 {
		t := a.rec.Tokens
		u.TrainedTokens = &t
	}
	r.Usage = u
	a.mu.Lock()
	changed := a.state != r.State
	a.state = r.State
	if r.Progress != nil && *r.Progress > a.prog {
		a.prog = *r.Progress
	}
	if r.Progress != nil && *r.Progress < a.prog {
		p := a.prog // Wedge never moves backwards; neither does what it is told
		r.Progress = &p
	}
	a.mu.Unlock()
	m.box.add(r)
	if changed || r.OrderID != "" || final(r.State) {
		m.poke()
	}
}

func (m *Manager) fail(a *active, code, msg string) {
	m.end(a, protocol.Report{State: protocol.RunFailed, Code: code, Message: msg})
}

// end queues the run's last report. Its files go once Wedge took it (taken). The record stays, marked
// ended, so a restart before then does not run it again.
// A train.stop the run stopped for is carried out once this report is queued: the report carries its id.
func (m *Manager) end(a *active, r protocol.Report) {
	a.mu.Lock()
	a.ended = true
	if a.stopOrder != "" {
		r.OrderID = a.stopOrder
	}
	a.mu.Unlock()
	a.rec.Ended = true
	_ = m.saveRecord(&a.rec)
	m.report(a, r, a.rec.Spent)
}

// describe gives an adapter file's name, size and SHA-256. Only a regular file, no bigger than
// maxAdapterFile, is read (openRegular).
func describe(ctx context.Context, out, path string) (protocol.PlannedFile, error) {
	return describeUpTo(ctx, out, path, maxAdapterFile)
}

// describeUpTo is describe with its own size cap (a build's files are far larger than an adapter's).
func describeUpTo(ctx context.Context, out, path string, limit int64) (protocol.PlannedFile, error) {
	f, fi, err := openRegular(out, path)
	if err != nil {
		return protocol.PlannedFile{}, err
	}
	defer f.Close()
	if fi.Size() > limit {
		return protocol.PlannedFile{}, errors.New("a file is too big")
	}
	h := sha256.New()
	n, err := io.Copy(h, io.LimitReader(ctxReader{ctx, f}, limit+1))
	if err != nil {
		return protocol.PlannedFile{}, err
	}
	if n != fi.Size() {
		return protocol.PlannedFile{}, errors.New("an adapter file changed while it was read")
	}
	return protocol.PlannedFile{Name: filepath.Base(path), Size: n, SHA256: hex.EncodeToString(h.Sum(nil))}, nil
}

// ctxReader stops a long read when ctx ends.
type ctxReader struct {
	ctx context.Context
	r   io.Reader
}

func (c ctxReader) Read(p []byte) (int, error) {
	if err := c.ctx.Err(); err != nil {
		return 0, err
	}
	return c.r.Read(p)
}

// scrub is an error's text without the link it was about: a signed link is a key to the object for hours,
// and the log is kept and may be sent with a support request.
func scrub(err error) string {
	var ue *url.Error
	if errors.As(err, &ue) {
		host := "storage"
		if u, perr := url.Parse(ue.URL); perr == nil && u.Host != "" {
			host = u.Host
		}
		return ue.Op + " " + host + ": " + ue.Err.Error()
	}
	return err.Error()
}

func or[T any](a, b *T) *T {
	if a != nil {
		return a
	}
	return b
}

// within says whether path is dir or inside it, after symlinks: nothing a pack names outside its own
// output folder is read or kept.
func within(path, dir string) bool {
	p, err := filepath.EvalSymlinks(path)
	if err != nil {
		return false
	}
	d, err := filepath.EvalSymlinks(dir)
	if err != nil {
		return false
	}
	rel, err := filepath.Rel(d, p)
	return err == nil && rel != ".." && !strings.HasPrefix(rel, ".."+string(filepath.Separator))
}

func short(s string) string {
	if r := []rune(s); len(r) > 300 {
		return string(r[:300])
	}
	return s
}
