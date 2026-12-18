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
	"os"
	"path/filepath"
	"regexp"
	"strings"
	"time"

	"github.com/ligaxai/ligax-node/engine"
	"github.com/ligaxai/ligax-node/internal/wedge"
	"github.com/ligaxai/ligax-node/protocol"
)

// Wedge's error codes a failed run is reported with (it shows only these).
const (
	codeBaseUnavailable = "base_model_unavailable"
	codeDataUnreadable  = "dataset_unreadable"
	codeDataInvalid     = "dataset_invalid"
	codeOOM             = "out_of_memory"
	codeTrainingFailed  = "training_failed"
	codeUploadFailed    = "upload_failed"
	codeBadUpload       = "bad_upload"
	codeRunaway         = "runaway"
)

// plainName is a file name with no folder in it: the only kind an adapter may hold.
var plainName = regexp.MustCompile(`^[A-Za-z0-9._-]{1,128}$`)

// work carries out one run, from fetching to its last report. ctx ends when the run is stopped or the
// program is; parent only when the program is.
func (m *Manager) work(ctx, parent context.Context, a *active) {
	args := a.rec.Args
	dir := m.runDir(args.JobID, args.Attempt)
	data, out := filepath.Join(dir, "data"), filepath.Join(dir, "out")
	bdir := m.baseDir(args.Base.RepoID, args.Base.Revision)
	for _, d := range []string{data, out, bdir} {
		if err := os.MkdirAll(d, 0o700); err != nil {
			m.fail(a, codeTrainingFailed, "This machine could not make the run's folders.")
			return
		}
	}
	orderID := a.rec.OrderID
	if a.resumed {
		orderID = ""
	}
	m.say(a, protocol.RunPreparing, 0, "Getting the base model and the data.", orderID)

	f := &fetcher{HTTP: m.HTTP, Free: m.Free, Sleep: m.Sleep}
	for _, file := range args.Base.Files {
		if err := f.fetch(ctx, file.Link, file.SHA256, filepath.Join(bdir, file.Name)); err != nil {
			m.fetchFailed(ctx, parent, a, err, codeBaseUnavailable, "the base model")
			return
		}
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

	image := m.Packs[args.Engine]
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
	cmd, err := m.Launcher.Command(image, name, []Mount{{Path: bdir}, {Path: data}, {Path: out, Write: true}})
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
		"base":   map[string]any{"repo_id": args.Base.RepoID, "revision": args.Base.Revision, "path": bdir},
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
	run, err := engine.Pack{Command: cmd}.Start(ctx, "train", req)
	if err != nil {
		m.Log.Error("pack start", "error", err.Error())
		m.fail(a, codeTrainingFailed, "This machine could not start the trainer.")
		return
	}
	defer m.Launcher.Remove(name)
	a.mu.Lock()
	a.pack = run
	why := a.why
	a.mu.Unlock()
	if why != "" {
		run.Stop() // halted while the pack was starting
	}

	started := time.Now()
	spent := func() float64 { return a.rec.Spent + time.Since(started).Seconds() }
	if g := m.guardFor(a); g != nil {
		gctx, gstop := context.WithCancel(ctx)
		g.Guard()
		go g.Run(gctx)
		defer func() { g.Release(); gstop() }()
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
			a.mu.Lock()
			state, prog := a.state, a.prog
			a.mu.Unlock()
			m.report(a, protocol.Report{State: state, Progress: &prog, Metrics: []protocol.Metric{{
				Step: *pt.Step, Loss: pt.Loss, EvalLoss: pt.EvalLoss, LearningRate: pt.LearningRate, Epoch: pt.Epoch,
			}}}, spent())
		case "checkpoint":
			if e.Dir != "" && within(e.Dir, out) {
				a.rec.Checkpoint = e.Dir
				if e.Step != nil {
					a.rec.Step = *e.Step
				}
				a.rec.Spent = spent()
				started = time.Now()
				_ = m.saveRecord(&a.rec)
			}
		}
	}
	a.rec.Spent = spent()
	end := run.Final()
	if end.T == "result" {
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

// stopped ends a run that stopped, in the way its reason asks.
func (m *Manager) stopped(parent context.Context, a *active) {
	switch a.reason() {
	case stopOwner:
		m.end(a, protocol.Report{State: protocol.RunStopped, Message: "Stopped."})
	case stopGuard:
		m.end(a, protocol.Report{State: protocol.RunFailed, Code: codeRunaway,
			Message: "Training was stopped to keep memory free for the machine's other programs."})
	case stopMoved, stopGone:
		m.forgetRun(a.rec.Args.JobID, a.rec.Args.Attempt)
	default:
		if parent.Err() != nil {
			// The program is stopping: the run waits on disk with its checkpoint and goes on next start.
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
	m.Log.Warn("fetch", "job_id", a.rec.Args.JobID, "what", what, "error", err.Error())
	switch {
	case errors.Is(err, errBadHash):
		m.fail(a, code, "The downloaded "+strings.TrimPrefix(what, "the ")+" did not match what LigaX sent.")
	case errors.Is(err, errLowDisk):
		m.fail(a, codeTrainingFailed, "This machine has too little disk free for "+what+".")
	default:
		m.fail(a, code, "This machine could not download "+what+".")
	}
}

// finish uploads the adapter and reports the run done with its files.
func (m *Manager) finish(ctx, parent context.Context, a *active, end engine.Event, out string) {
	var res struct {
		Adapter engine.Adapter `json:"adapter"`
	}
	if end.Decode(&res) != nil || res.Adapter.Format == "" || !within(res.Adapter.Dir, out) || len(res.Adapter.Files) == 0 {
		m.fail(a, codeTrainingFailed, "The trainer's result did not name its adapter.")
		return
	}
	var files []protocol.PlannedFile
	for _, n := range res.Adapter.Files {
		if !plainName.MatchString(n) {
			m.fail(a, codeTrainingFailed, "The trainer named an adapter file that is not a plain name.")
			return
		}
		pf, err := describe(filepath.Join(res.Adapter.Dir, n))
		if err != nil {
			m.fail(a, codeTrainingFailed, "The adapter's files could not be read.")
			return
		}
		files = append(files, pf)
	}
	p := 96
	m.report(a, protocol.Report{State: protocol.RunUploading, Progress: &p, Message: "Storing the adapter."}, a.rec.Spent)
	switch err := m.upload(ctx, a, res.Adapter.Dir, files); {
	case err == nil:
	case wedge.Code(err) == protocol.CodeAttemptSuperseded:
		m.forgetRun(a.rec.Args.JobID, a.rec.Args.Attempt)
		return
	case ctx.Err() != nil && parent.Err() != nil:
		// The program is stopping mid-upload: keep the record. Next start trains on from the last
		// checkpoint (a few steps again at most) and uploads then.
		_ = m.saveRecord(&a.rec)
		return
	default:
		m.Log.Warn("upload", "job_id", a.rec.Args.JobID, "error", err.Error())
		code := codeUploadFailed
		var we *wedge.Error
		if errors.As(err, &we) && we.Status == 422 {
			code = codeBadUpload
		}
		m.fail(a, code, "The adapter could not be stored.")
		return
	}
	done := 100
	m.end(a, protocol.Report{State: protocol.RunDone, Progress: &done, Message: "Trained.",
		Adapter: &protocol.AdapterReport{Format: res.Adapter.Format, Files: files}})
}

// upload asks Wedge for a link per file, checks each against the bucket list, and PUTs each file with
// exactly the headers it was signed for. Tried a few times when the network fails.
func (m *Manager) upload(ctx context.Context, a *active, dir string, files []protocol.PlannedFile) error {
	var err error
	wait := 5 * time.Second
	for try := 1; try <= 5; try++ {
		err = m.upload1(ctx, a, dir, files)
		if err == nil || ctx.Err() != nil || !retryable(err) {
			return err
		}
		if m.Sleep(ctx, wait) != nil {
			return ctx.Err()
		}
		wait = min(wait*2, 2*time.Minute)
	}
	return err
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
	byName := map[string]protocol.UploadLink{}
	for _, l := range ans.Links {
		if err := protocol.CheckLink("uploads.link", l.Link, m.Storage); err != nil {
			return &wedge.Error{Status: 422, Code: "bad_link", Message: err.Error()}
		}
		byName[l.Name] = l
	}
	for _, f := range files {
		l, ok := byName[f.Name]
		if !ok {
			return &wedge.Error{Status: 422, Code: "invalid", Message: "no upload link for " + f.Name}
		}
		if err := m.put(ctx, filepath.Join(dir, f.Name), f.Size, l); err != nil && !errors.Is(err, errStored) {
			return err
		}
	}
	return nil
}

func (m *Manager) put(ctx context.Context, path string, size int64, l protocol.UploadLink) error {
	file, err := os.Open(path)
	if err != nil {
		return err
	}
	defer file.Close()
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
func (m *Manager) end(a *active, r protocol.Report) {
	a.rec.Ended = true
	_ = m.saveRecord(&a.rec)
	m.report(a, r, a.rec.Spent)
}

// describe gives a file's name, size and SHA-256.
func describe(path string) (protocol.PlannedFile, error) {
	f, err := os.Open(path)
	if err != nil {
		return protocol.PlannedFile{}, err
	}
	defer f.Close()
	h := sha256.New()
	n, err := io.Copy(h, f)
	if err != nil {
		return protocol.PlannedFile{}, err
	}
	return protocol.PlannedFile{Name: filepath.Base(path), Size: n, SHA256: hex.EncodeToString(h.Sum(nil))}, nil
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
