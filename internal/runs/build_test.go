package runs

import (
	"bufio"
	"context"
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/ligaxai/ligax-node/protocol"
)

// fakeMerge speaks engine/SPEC.md's merge verb. The job id picks what it does: "wait" waits for a stop and
// ends stopped; "oom" fails out of memory; "badname" names a file a build may not store; "nocompact" refuses a
// compact build as a pack without llama.cpp does; anything else merges (or, for compact, writes one GGUF).
func fakeMerge() {
	in := bufio.NewReader(os.Stdin)
	line, _ := in.ReadString('\n')
	var req struct {
		JobID string `json:"job_id"`
		Kind  string `json:"kind"`
		Base  struct {
			Path string `json:"path"`
		} `json:"base"`
		Adapter struct {
			Format string `json:"format"`
			Dir    string `json:"dir"`
		} `json:"adapter"`
		OutputDir string `json:"output_dir"`
		MemoryCap int64  `json:"memory_cap_bytes"`
	}
	emit := func(v map[string]any) {
		v["v"] = 1
		b, _ := json.Marshal(v)
		os.Stdout.Write(append(b, '\n'))
	}
	fail := func(code string) {
		emit(map[string]any{"t": "error", "code": code, "message": code})
		os.Exit(1)
	}
	if json.Unmarshal([]byte(line), &req) != nil {
		fail("bad_request")
	}
	if _, err := os.Stat(filepath.Join(req.Base.Path, "model.safetensors")); err != nil {
		fail("base_missing")
	}
	if _, err := os.Stat(filepath.Join(req.Adapter.Dir, "adapter_model.safetensors")); err != nil || req.Adapter.Format != "peft-safetensors" {
		fail("bad_request")
	}
	note, _ := json.Marshal(map[string]any{"memory_cap": req.MemoryCap, "kind": req.Kind})
	os.WriteFile(filepath.Join(req.OutputDir, "request-seen.json"), note, 0o600)
	emit(map[string]any{"t": "progress", "state": "building", "progress": 10, "message": "loading"})
	switch {
	case strings.Contains(req.JobID, "wait"):
		for {
			l, err := in.ReadString('\n')
			if err != nil || strings.Contains(l, `"stop"`) {
				fail("stopped")
			}
		}
	case strings.Contains(req.JobID, "oom"):
		fail("out_of_memory")
	case strings.Contains(req.JobID, "nocompact") && req.Kind == "compact":
		fail("unsupported_kind")
	}
	emit(map[string]any{"t": "progress", "state": "saving", "progress": 90, "message": "saving"})
	if req.Kind == "compact" {
		dir := filepath.Join(req.OutputDir, "compact")
		os.MkdirAll(dir, 0o700)
		os.WriteFile(filepath.Join(dir, "model-q4_k_m.gguf"), []byte("gguf"), 0o600)
		emit(map[string]any{"t": "result", "output": map[string]any{"format": "gguf", "dir": dir, "files": []string{"model-q4_k_m.gguf"}}})
		return
	}
	dir := filepath.Join(req.OutputDir, "merged")
	os.MkdirAll(dir, 0o700)
	names := []string{"model-00001-of-00002.safetensors", "model-00002-of-00002.safetensors", "config.json", "tokenizer.json"}
	if strings.Contains(req.JobID, "badname") {
		names = append(names, "modeling.py")
	}
	for _, n := range names {
		os.WriteFile(filepath.Join(dir, n), []byte("merged "+n), 0o600)
	}
	emit(map[string]any{"t": "result", "output": map[string]any{"format": "merged-safetensors", "dir": dir, "files": names}})
}

// buildOrder is a build.start for the rig's base with a stored PEFT adapter, under the given job id.
func (r *rig) buildOrder(job, kind, adapterConfig string) protocol.BuildStart {
	cfg, csum := r.st.put("/ligax-test/adapters/"+job+"/adapter_config.json", []byte(adapterConfig))
	w, wsum := r.st.put("/ligax-test/adapters/"+job+"/adapter_model.safetensors", []byte("adapter weights"))
	return protocol.BuildStart{JobID: job, Attempt: 1, Engine: "train-torch", Kind: kind, Base: *r.order.Base,
		Adapter: protocol.BuildAdapter{Format: protocol.FormatPEFT, Files: []protocol.File{
			{Name: "adapter_config.json", Link: cfg, SHA256: csum}, {Name: "adapter_model.safetensors", Link: w, SHA256: wsum}}}}
}

const lora = `{"peft_type":"LORA","r":8}`

func TestABuildGoesFromItsOrderToStoredMergedFilesAndLeavesNoFiles(t *testing.T) {
	r := newRig(t, "ok")
	b := r.buildOrder("j-b", protocol.BuildMerged, lora)
	if code := r.m.BuildRefusal(b); code != "" {
		t.Fatalf("refused: %s", code)
	}
	if code := r.m.StartBuild(context.Background(), "o-b", b); code != "" {
		t.Fatalf("refused: %s", code)
	}
	until(t, r.m, "built", func() bool { l, ok := r.w.last("j-b"); return ok && l.State == protocol.RunDone })
	r.m.Wait()
	until(t, r.m, "files deleted", func() bool { return gone(r.m.runDir("j-b", 1)) })
	rs := r.w.all()
	if rs[0].OrderID != "o-b" || rs[0].State != protocol.RunPreparing {
		t.Fatalf("the first report must take the order: %+v", rs[0])
	}
	states := map[string]bool{}
	for _, x := range rs {
		states[x.State] = true
	}
	if !states[protocol.RunBuilding] || states[protocol.RunTraining] {
		t.Fatalf("a build says building, never training: %v", states)
	}
	done, _ := r.w.last("j-b")
	if done.Adapter != nil || done.Output == nil || done.Output.Kind != protocol.BuildMerged ||
		done.Output.Format != protocol.OutputMerged || len(done.Output.Files) != 4 || done.Message != "Built." {
		t.Fatalf("done report: %+v", done)
	}
	for _, f := range done.Output.Files {
		stored := r.st.files["/ligax-test/adapters/a1/"+f.Name]
		h := sha256.Sum256(stored)
		if hex.EncodeToString(h[:]) != f.SHA256 || int64(len(stored)) != f.Size {
			t.Fatalf("%s: the stored file does not match the report", f.Name)
		}
	}
	if gone(filepath.Join(r.m.baseDir("t/tiny", "abc"), "model.safetensors")) {
		t.Fatal("the base went with the build's files")
	}
}

// Every way a build ends other than done, by the code Wedge shows.
func TestABuildFailsWithTheCodeWedgeShows(t *testing.T) {
	old := buildKinds["train-torch"]
	t.Cleanup(func() { buildKinds["train-torch"] = old })
	cases := []struct {
		name, job, kind, cfg string
		compact              bool // the pack lists compact (a pack with llama.cpp)
		want                 string
	}{
		{"out of memory", "j-oom", protocol.BuildMerged, lora, false, codeOOM},
		{"a file a build may not store", "j-badname", protocol.BuildMerged, lora, false, codeMergeFailed},
		{"not a LoRA", "j-ia3", protocol.BuildMerged, `{"peft_type":"IA3"}`, false, codeAdapterUnavailable},
		{"the pack cannot make compact", "j-nocompact", protocol.BuildCompact, lora, true, codeCompactUnavailable},
		{"compact where the pack can", "j-c", protocol.BuildCompact, lora, true, ""},
	}
	for _, c := range cases {
		t.Run(c.name, func(t *testing.T) {
			buildKinds["train-torch"] = old
			if c.compact {
				buildKinds["train-torch"] = []string{protocol.BuildMerged, protocol.BuildCompact}
			}
			r := newRig(t, "ok")
			if code := r.m.StartBuild(context.Background(), "o-1", r.buildOrder(c.job, c.kind, c.cfg)); code != "" {
				t.Fatalf("refused: %s", code)
			}
			until(t, r.m, "the last report", func() bool { l, ok := r.w.last(c.job); return ok && final(l.State) })
			r.m.Wait()
			l, _ := r.w.last(c.job)
			if c.want == "" {
				if l.State != protocol.RunDone || l.Output == nil || l.Output.Format != protocol.OutputGGUF || len(l.Output.Files) != 1 {
					t.Fatalf("compact: %+v", l)
				}
				return
			}
			if l.State != protocol.RunFailed || l.Code != c.want || l.Output != nil {
				t.Fatalf("got %s %s, want failed %s", l.State, l.Code, c.want)
			}
		})
	}
	t.Run("an adapter that is not its hash", func(t *testing.T) {
		buildKinds["train-torch"] = old
		r := newRig(t, "ok")
		b := r.buildOrder("j-hash", protocol.BuildMerged, lora)
		b.Adapter.Files[1].SHA256 = strings.Repeat("0", 64)
		r.m.StartBuild(context.Background(), "o-1", b)
		until(t, r.m, "failed", func() bool { l, ok := r.w.last("j-hash"); return ok && final(l.State) })
		if l, _ := r.w.last("j-hash"); l.Code != codeAdapterUnavailable {
			t.Fatalf("got %+v", l)
		}
	})
}

// A build is refused as a run is, and also for a kind no pack here builds.
func TestABuildIsRefusedByNameWhenItCannotBeCarriedOutHere(t *testing.T) {
	cases := []struct {
		name  string
		setup func(r *rig, b *protocol.BuildStart)
		want  string
	}{
		{"compact, which no pack here builds", func(r *rig, b *protocol.BuildStart) { b.Kind = protocol.BuildCompact }, CodeNoEngine},
		{"an engine that builds nothing", func(r *rig, b *protocol.BuildStart) { b.Engine = "train-mlx" }, CodeNoEngine},
		{"no pack for the engine", func(r *rig, b *protocol.BuildStart) { r.m.Packs = map[string]string{} }, CodeNoEngine},
		{"paused", func(r *rig, b *protocol.BuildStart) { r.m.Paused = func() bool { return true } }, CodePaused},
		{"no training", func(r *rig, b *protocol.BuildStart) {
			r.m.Limits = func() *protocol.Limits { return &protocol.Limits{NoTraining: true} }
		}, CodeNoTraining},
		{"a run is going", func(r *rig, b *protocol.BuildStart) {
			wait := r.order
			wait.Settings = map[string]any{"mode": "wait"}
			if code := r.m.Start(context.Background(), "o-run", wait); code != "" {
				panic(code)
			}
		}, CodeBusy},
	}
	for _, c := range cases {
		t.Run(c.name, func(t *testing.T) {
			r := newRig(t, "ok")
			b := r.buildOrder("j-b", protocol.BuildMerged, lora)
			c.setup(r, &b)
			t.Cleanup(func() { r.m.Stop("o-stop", "j-1", 1); r.m.Wait() })
			if got := r.m.BuildRefusal(b); got != c.want {
				t.Fatalf("BuildRefusal = %q, want %q", got, c.want)
			}
			if got := r.m.StartBuild(context.Background(), "o-b", b); got != c.want {
				t.Fatalf("StartBuild = %q, want %q", got, c.want)
			}
		})
	}
}

// train.stop stops a build as it stops a run: its last report is stopped and carries the stop order's id.
func TestTrainStopStopsABuild(t *testing.T) {
	r := newRig(t, "ok")
	b := r.buildOrder("j-wait", protocol.BuildMerged, lora)
	r.m.StartBuild(context.Background(), "o-b", b)
	until(t, r.m, "building", func() bool { l, ok := r.w.last("j-wait"); return ok && l.State == protocol.RunBuilding })
	if got := r.m.Running(); len(got) != 1 || got[0].State != protocol.RunBuilding {
		t.Fatalf("the heartbeat's running: %+v", got)
	}
	r.m.Stop("o-stop", "j-wait", 1)
	until(t, r.m, "stopped", func() bool { l, ok := r.w.last("j-wait"); return ok && l.State == protocol.RunStopped })
	r.m.Wait()
	if l, _ := r.w.last("j-wait"); l.OrderID != "o-stop" {
		t.Fatalf("the stop's report: %+v", l)
	}
}

// A build the program had to leave merges again at the next start, without reporting its order again.
func TestABuildLeftByARestartGoesOnAtTheNextStart(t *testing.T) {
	r := newRig(t, "ok")
	b := r.buildOrder("j-b", protocol.BuildMerged, lora)
	rec := record{OrderID: "o-b", Args: buildArgs(b), Build: &b}
	r.m.init()
	if err := r.m.saveRecord(&rec); err != nil {
		t.Fatal(err)
	}
	r.m.Resume(context.Background())
	until(t, r.m, "built", func() bool { l, ok := r.w.last("j-b"); return ok && l.State == protocol.RunDone })
	r.m.Wait()
	for _, x := range r.w.all() {
		if x.OrderID == "o-b" {
			t.Fatalf("a resumed build reported its order again: %+v", x)
		}
	}
	if l, _ := r.w.last("j-b"); l.Output == nil || l.Output.Kind != protocol.BuildMerged {
		t.Fatalf("done: %+v", l)
	}
}

// A build trains nothing, but it takes the GPU's memory as a run does: it holds the box training lock from its
// start to its end, and is refused busy while the other LigaX program on the machine holds it (D14).
func TestABuildTakesTheBoxTrainingLock(t *testing.T) {
	r := newRig(t, "ok")
	other, _ := boxLocks(t, r.m)
	if err := other.Take(false); err != nil {
		t.Fatal(err)
	}
	b := r.buildOrder("j-wait", protocol.BuildMerged, lora)
	if c := r.m.StartBuild(context.Background(), "o-b", b); c != CodeBusy {
		t.Fatalf("while the other program trains: %q, want busy", c)
	}
	other.Release()
	if c := r.m.StartBuild(context.Background(), "o-b", b); c != "" {
		t.Fatalf("free: %q", c)
	}
	until(t, r.m, "building", func() bool { l, ok := r.w.last("j-wait"); return ok && l.State == protocol.RunBuilding })
	if !r.m.TrainLock.Held() {
		t.Fatal("the lock is not held while the build runs")
	}
	r.m.Stop("o-stop", "j-wait", 1)
	r.m.Wait()
	if r.m.TrainLock.Held() {
		t.Fatal("still held after the build ended")
	}
}
