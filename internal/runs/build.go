package runs

// Builds (M3 of the retire-old-worker lane): a build.start merges a trained adapter into its base and exports
// the result, as the old per-box worker's "Full" (merged) and "Compact" builds did. It is carried out as a run:
// one at a time with trainings, under the box training lock, its base and adapter fetched and checked by hash,
// the pack's `merge` verb run in its container under the memory guard, its reports kept and sent in order, its
// files uploaded through write-once links asked for at upload time, stopped by train.stop, and its files deleted
// once Wedge took its last report. A build cut short by a restart merges again from the start: a merge keeps no
// checkpoint, and one that had finished only uploads.

import (
	"context"
	"math"
	"os"
	"path/filepath"
	"regexp"
	"strings"

	"github.com/ligaxai/ligax-node/engine"
	"github.com/ligaxai/ligax-node/protocol"
)

// buildKinds are the kinds each trainer pack builds here. A kind no pack lists is refused no_engine, so Wedge
// sees it in the heartbeat's engines (M3b) before it asks. Compact needs llama.cpp's converter and quantizer in
// the pack's image, which train-torch does not carry yet: until it does, only merged is listed.
var buildKinds = map[string][]string{"train-torch": {protocol.BuildMerged}}

// Wedge's error codes a failed build is reported with (ligax-wedge platform-ft builds: the old worker's).
const (
	codeAdapterUnavailable = "adapter_unavailable"
	codeMergeFailed        = "merge_failed"
	codeCompactUnavailable = "compact_unavailable"
)

// buildName is a file a build may store: the merged model's weights, config and tokenizer, or one GGUF file.
// Nothing a loader would run.
var buildName = regexp.MustCompile(`^[A-Za-z0-9][A-Za-z0-9._-]{0,127}\.(safetensors|json|txt|model|jinja|gguf)$`)

const (
	// maxBuildFile caps one stored file: merged shards are 5 GB, and a compact GGUF of a large base is tens of GB.
	maxBuildFile = 64 << 30
	// maxBuildFiles caps the files of one build: a large base's shards and its tokenizer.
	maxBuildFiles = 128
)

// BuildRefusal says whether a build.start would be refused, and why, without taking it (as Refusal for a
// train.start: checked before the order is logged).
func (m *Manager) BuildRefusal(b protocol.BuildStart) string {
	if code := m.buildRefusal(b); code != "" {
		return code
	}
	return m.Refusal(buildArgs(b))
}

func (m *Manager) buildRefusal(b protocol.BuildStart) string {
	for _, k := range buildKinds[b.Engine] {
		if k == b.Kind {
			return ""
		}
	}
	return CodeNoEngine
}

// StartBuild takes a build.start that checked out: a refusal code, or "" when it was taken (its first report
// then carries the order's id).
func (m *Manager) StartBuild(ctx context.Context, orderID string, b protocol.BuildStart) string {
	if code := m.buildRefusal(b); code != "" {
		return code
	}
	return m.start(ctx, record{OrderID: orderID, Args: buildArgs(b), Build: &b})
}

// buildArgs is the part of a build that a run's steps read: its job, attempt, engine and base.
func buildArgs(b protocol.BuildStart) protocol.TrainStart {
	base := b.Base // a build always has its base (build.start requires one)
	return protocol.TrainStart{JobID: b.JobID, Attempt: b.Attempt, Engine: b.Engine, Base: &base, Method: "build:" + b.Kind}
}

// build carries out one build, from fetching to its last report. ctx ends when it is stopped or the program is;
// parent only when the program is.
func (m *Manager) build(ctx, parent context.Context, a *active) {
	b := a.rec.Build
	dir := m.runDir(b.JobID, b.Attempt)
	adir, out := filepath.Join(dir, "adapter"), filepath.Join(dir, "out")
	bdir := m.baseDir(b.Base.RepoID, b.Base.Revision)
	for _, d := range []string{adir, out, bdir} {
		if err := os.MkdirAll(d, 0o700); err != nil {
			m.fail(a, codeMergeFailed, "This machine could not make the build's folders.")
			return
		}
	}
	orderID := a.rec.OrderID
	if a.resumed {
		orderID = ""
	}
	m.say(a, protocol.RunPreparing, 0, "Getting the base model and the adapter.", orderID)
	f := &fetcher{HTTP: m.HTTP, Free: m.Free, Sleep: m.Sleep}
	for _, file := range b.Base.Files {
		if err := f.fetch(ctx, file.Link, file.SHA256, filepath.Join(bdir, file.Name)); err != nil {
			m.fetchFailed(ctx, parent, a, err, codeBaseUnavailable, "the base model")
			return
		}
	}
	for _, file := range b.Adapter.Files {
		if err := f.fetch(ctx, file.Link, file.SHA256, filepath.Join(adir, file.Name)); err != nil {
			m.fetchFailed(ctx, parent, a, err, codeAdapterUnavailable, "the adapter")
			return
		}
	}
	if err := checkAdapter(adir, b.Adapter.Format); err != nil {
		m.Log.Warn("build: adapter", "job_id", b.JobID, "error", err.Error())
		m.fail(a, codeAdapterUnavailable, "The adapter is not one this machine can merge.")
		return
	}

	image := m.takePack(a, b.Engine)
	if puller, ok := m.Launcher.(interface {
		Pull(context.Context, string) error
	}); ok && strings.Contains(image, "@") {
		if err := puller.Pull(ctx, image); err != nil {
			if m.interrupted(ctx, parent, a) {
				return
			}
			m.Log.Warn("pack image", "error", err.Error())
			m.fail(a, codeMergeFailed, "This machine could not get the builder.")
			return
		}
	}
	limit := m.memoryCap()
	if limit == 0 && m.Memory != nil {
		if _, _, ok := m.Memory(); ok {
			m.fail(a, codeOOM, "Too little memory was free on this machine to build.")
			return
		}
	}
	name := "ligax-build-" + filepath.Base(dir)[2:]
	m.Launcher.Remove(name) // one left by a program that was killed, as for a run
	mounts := []Mount{{Path: bdir}, {Path: adir}, {Path: out, Write: true}}
	cmd, err := m.Launcher.Command(image, name, mounts)
	if err == nil {
		if p, ok := m.Launcher.(interface{ Prepare([]Mount) error }); ok {
			err = p.Prepare(mounts)
		}
	}
	if err != nil {
		m.Log.Error("pack command", "error", err.Error())
		m.fail(a, codeMergeFailed, "This machine could not start the builder.")
		return
	}
	req := map[string]any{
		"v": 1, "job_id": b.JobID, "attempt": b.Attempt, "kind": b.Kind,
		"base":       map[string]any{"repo_id": b.Base.RepoID, "revision": b.Base.Revision, "path": bdir},
		"adapter":    map[string]any{"format": b.Adapter.Format, "dir": adir},
		"output_dir": out,
	}
	if limit > 0 {
		req["memory_cap_bytes"] = limit
	}
	if ctx.Err() != nil {
		m.interrupted(ctx, parent, a)
		return
	}
	run, err := engine.Pack{Command: cmd, MemoryLimit: uint64(max(limit, 0))}.Start(ctx, "merge", req)
	if err != nil {
		m.Log.Error("pack start", "error", err.Error())
		m.fail(a, codeMergeFailed, "This machine could not start the builder.")
		return
	}
	a.mu.Lock()
	a.pack = run
	a.kill = func() { m.Launcher.Remove(name); run.Kill() }
	why := a.why
	a.mu.Unlock()
	if why == stopGuard {
		go func() { m.Launcher.Remove(name); run.Kill() }()
	}
	unguard := m.watchRun(ctx, a)
	defer unguard()
	for e := range run.Events() {
		if e.T != "progress" {
			continue
		}
		state := protocol.RunBuilding
		if e.State == protocol.RunSaving {
			state = protocol.RunSaving
		}
		p := 0
		if e.Progress != nil {
			p = int(math.Floor(*e.Progress * 0.95)) // the last 5 are uploading and Wedge's check
		}
		m.report(a, protocol.Report{State: state, Progress: &p}, a.rec.Spent)
	}
	unguard()
	end := run.Final()
	m.Launcher.Remove(name) // gone before anything is reported, as for a run
	a.mu.Lock()
	a.kill = nil
	a.mu.Unlock()
	if end.T == "result" && a.reason() == "" {
		m.finishBuild(ctx, parent, a, end, out)
		return
	}
	switch why := a.reason(); {
	case end.Code == "stopped" || why != "":
		m.stopped(parent, a)
	case end.Code == "out_of_memory":
		m.fail(a, codeOOM, "The build needed more memory than this machine had free.")
	case end.Code == engine.CodeNoGPU:
		m.fail(a, codeWorkerUnavailable, "This machine has no GPU the builder can use.")
	case end.Code == "base_missing":
		m.fail(a, codeBaseUnavailable, "The base model's files were not complete.")
	case end.Code == "unsupported_kind" && b.Kind == protocol.BuildCompact:
		m.fail(a, codeCompactUnavailable, "This machine cannot make compact files yet.")
	default:
		msg := end.Message
		if msg == "" {
			msg = "Merging the model failed."
		}
		m.fail(a, codeMergeFailed, short(msg))
	}
}

// finishBuild checks the files the pack named, keeps them in the record and stores them. The checks are a
// training's (finish), with a build's own names and sizes, and its format must be the one its kind makes.
func (m *Manager) finishBuild(ctx, parent context.Context, a *active, end engine.Event, out string) {
	b := a.rec.Build
	var res struct {
		Output engine.Adapter `json:"output"`
	}
	if fi, err := os.Lstat(out); err != nil || !fi.IsDir() {
		m.fail(a, codeMergeFailed, "The builder's output folder was replaced.")
		return
	}
	if end.Decode(&res) != nil || res.Output.Format != protocol.OutputFormat[b.Kind] || !within(res.Output.Dir, out) ||
		len(res.Output.Files) == 0 || len(res.Output.Files) > maxBuildFiles {
		m.fail(a, codeMergeFailed, "The builder's result did not name its files.")
		return
	}
	var files []protocol.PlannedFile
	seen := map[string]bool{}
	for _, n := range res.Output.Files {
		if !buildName.MatchString(n) || seen[n] || (b.Kind == protocol.BuildCompact) != strings.HasSuffix(n, ".gguf") {
			m.fail(a, codeMergeFailed, "The builder named a file a build may not store.")
			return
		}
		seen[n] = true
		pf, err := describeUpTo(ctx, out, filepath.Join(res.Output.Dir, n), maxBuildFile)
		if err != nil {
			if m.interrupted(ctx, parent, a) {
				return
			}
			m.Log.Warn("build", "job_id", b.JobID, "file", n, "error", err.Error())
			m.fail(a, codeMergeFailed, "The build's files could not be read.")
			return
		}
		files = append(files, pf)
	}
	a.rec.Adapter = &savedAdapter{Format: res.Output.Format, Dir: res.Output.Dir, Files: files}
	_ = m.saveRecord(&a.rec)
	m.store(ctx, parent, a)
}
