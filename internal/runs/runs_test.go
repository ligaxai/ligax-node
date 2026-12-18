package runs

import (
	"bufio"
	"context"
	"crypto/sha256"
	"crypto/tls"
	"crypto/x509"
	"encoding/hex"
	"encoding/json"
	"fmt"
	"io"
	"log/slog"
	"net"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"strings"
	"sync"
	"testing"
	"time"

	"github.com/ligaxai/ligax-node/internal/wedge"
	"github.com/ligaxai/ligax-node/protocol"
)

// The test binary doubles as a trainer pack: `<test binary> fake-trainer train`.
func TestMain(m *testing.M) {
	if len(os.Args) > 2 && os.Args[1] == "fake-trainer" {
		fakeTrainer()
		return
	}
	os.Exit(m.Run())
}

// fakeTrainer speaks engine/SPEC.md's train verb. settings.mode: "ok" trains 3 steps; "wait" trains a
// step, saves a checkpoint, then waits for a stop and ends stopped; "oom" fails out of memory.
func fakeTrainer() {
	in := bufio.NewReader(os.Stdin)
	line, _ := in.ReadString('\n')
	var req struct {
		Base struct {
			Path string `json:"path"`
		} `json:"base"`
		Settings    map[string]any `json:"settings"`
		DatasetPath string         `json:"dataset_path"`
		HeldOutPath *string        `json:"held_out_path"`
		OutputDir   string         `json:"output_dir"`
		ResumeFrom  *string        `json:"resume_from"`
		MemoryCap   int64          `json:"memory_cap_bytes"`
	}
	emit := func(v map[string]any) {
		v["v"] = 1
		b, _ := json.Marshal(v)
		os.Stdout.Write(append(b, '\n'))
	}
	if json.Unmarshal([]byte(line), &req) != nil {
		emit(map[string]any{"t": "error", "code": "bad_request", "message": "no request"})
		os.Exit(1)
	}
	if _, err := os.Stat(filepath.Join(req.Base.Path, "model.safetensors")); err != nil {
		emit(map[string]any{"t": "error", "code": "base_missing", "message": "no weights"})
		os.Exit(1)
	}
	if _, err := os.Stat(req.DatasetPath); err != nil {
		emit(map[string]any{"t": "error", "code": "bad_request", "message": "no dataset"})
		os.Exit(1)
	}
	// What the program asked for, for the test to read back.
	note, _ := json.Marshal(map[string]any{"resume_from": req.ResumeFrom, "memory_cap": req.MemoryCap,
		"held_out": req.HeldOutPath})
	os.WriteFile(filepath.Join(req.OutputDir, "request-seen.json"), note, 0o600)
	stop := make(chan struct{})
	go func() {
		for {
			l, err := in.ReadString('\n')
			if err != nil || strings.Contains(l, `"stop"`) {
				close(stop)
				return
			}
		}
	}()
	first := 1
	if req.ResumeFrom != nil {
		first = 2
	}
	emit(map[string]any{"t": "progress", "state": "training", "progress": 5})
	switch req.Settings["mode"] {
	case "oom":
		emit(map[string]any{"t": "error", "code": "out_of_memory", "message": "too big"})
		os.Exit(1)
	case "wait":
		if first == 1 {
			emit(map[string]any{"t": "progress", "state": "training", "progress": 30, "step": 1, "total_steps": 3})
			ck := filepath.Join(req.OutputDir, "checkpoints", "checkpoint-1")
			os.MkdirAll(ck, 0o700)
			<-stop
			emit(map[string]any{"t": "checkpoint", "dir": ck, "step": 1})
			emit(map[string]any{"t": "error", "code": "stopped", "message": "stopped"})
			os.Exit(1)
		}
	}
	for s := first; s <= 3; s++ {
		emit(map[string]any{"t": "progress", "state": "training", "progress": 5 + 30*s, "step": s, "total_steps": 3})
		emit(map[string]any{"t": "metric", "step": s, "loss": 2.0 / float64(s), "tokens_seen": 100 * s})
	}
	ad := filepath.Join(req.OutputDir, "adapter")
	os.MkdirAll(ad, 0o700)
	os.WriteFile(filepath.Join(ad, "adapter_model.safetensors"), []byte("weights"), 0o600)
	os.WriteFile(filepath.Join(ad, "adapter_config.json"), []byte(`{"peft_type":"LORA"}`), 0o600)
	emit(map[string]any{"t": "result", "adapter": map[string]any{"format": "peft-safetensors", "dir": ad,
		"files": []string{"adapter_model.safetensors", "adapter_config.json"}}, "tokens_seen": 300})
}

// fakeLauncher runs the test binary as the pack.
type fakeLauncher struct {
	mu      sync.Mutex
	removed []string
}

func (f *fakeLauncher) Command(image, name string, mounts []Mount) ([]string, error) {
	return []string{os.Args[0], "fake-trainer"}, nil
}

func (f *fakeLauncher) Remove(name string) {
	f.mu.Lock()
	f.removed = append(f.removed, name)
	f.mu.Unlock()
}

// storage is LigaX's bucket, over TLS at example.com, serving GETs and keeping PUTs.
type storage struct {
	srv   *httptest.Server
	mu    sync.Mutex
	files map[string][]byte
	puts  map[string]http.Header
}

func newStorage(t *testing.T) *storage {
	s := &storage{files: map[string][]byte{}, puts: map[string]http.Header{}}
	s.srv = httptest.NewTLSServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		s.mu.Lock()
		defer s.mu.Unlock()
		switch r.Method {
		case http.MethodGet:
			b, ok := s.files[r.URL.Path]
			if !ok {
				w.WriteHeader(http.StatusForbidden)
				return
			}
			w.Write(b)
		case http.MethodPut:
			if r.Header.Get("x-goog-if-generation-match") != "0" {
				w.WriteHeader(http.StatusForbidden)
				return
			}
			if _, ok := s.files[r.URL.Path]; ok {
				w.WriteHeader(http.StatusPreconditionFailed)
				return
			}
			b, _ := io.ReadAll(r.Body)
			s.files[r.URL.Path] = b
			s.puts[r.URL.Path] = r.Header.Clone()
		}
	}))
	t.Cleanup(s.srv.Close)
	return s
}

func (s *storage) put(path string, b []byte) (link, sum string) {
	s.mu.Lock()
	s.files[path] = b
	s.mu.Unlock()
	h := sha256.Sum256(b)
	return "https://example.com" + path, hex.EncodeToString(h[:])
}

// client reaches the test server for any https://example.com link, with its certificate trusted.
func (s *storage) client() *http.Client {
	pool := x509.NewCertPool()
	pool.AddCert(s.srv.Certificate())
	addr := s.srv.Listener.Addr().String()
	return &http.Client{Transport: &http.Transport{
		DialContext: func(ctx context.Context, _, _ string) (net.Conn, error) {
			return (&net.Dialer{}).DialContext(ctx, "tcp", addr)
		},
		TLSClientConfig: &tls.Config{RootCAs: pool, ServerName: "example.com"},
	}}
}

// fakeWedge keeps reports; supersede makes every run report after the first answer 409.
type fakeWedge struct {
	mu        sync.Mutex
	reports   []protocol.Report
	supersede bool
	link      string // the upload links' bucket path prefix
}

func (w *fakeWedge) Report(_ context.Context, _ string, r protocol.Report) error {
	w.mu.Lock()
	defer w.mu.Unlock()
	if w.supersede && r.JobID != "" && r.OrderID == "" {
		return &wedge.Error{Status: 409, Code: protocol.CodeAttemptSuperseded}
	}
	w.reports = append(w.reports, r)
	return nil
}

func (w *fakeWedge) Uploads(_ context.Context, _ string, r protocol.UploadRequest) (*protocol.UploadAnswer, error) {
	a := &protocol.UploadAnswer{}
	for _, f := range r.Files {
		a.Links = append(a.Links, protocol.UploadLink{Name: f.Name, Link: w.link + "/a1/" + f.Name,
			Headers: map[string]string{"x-goog-if-generation-match": "0"}})
	}
	return a, nil
}

func (w *fakeWedge) all() []protocol.Report {
	w.mu.Lock()
	defer w.mu.Unlock()
	return append([]protocol.Report(nil), w.reports...)
}

func (w *fakeWedge) last(job string) (protocol.Report, bool) {
	rs := w.all()
	for i := len(rs) - 1; i >= 0; i-- {
		if rs[i].JobID == job {
			return rs[i], true
		}
	}
	return protocol.Report{}, false
}

type rig struct {
	m     *Manager
	st    *storage
	w     *fakeWedge
	l     *fakeLauncher
	order protocol.TrainStart
}

var bucket = protocol.Storage{{Host: "example.com", Name: "ligax-test"}}

func newRig(t *testing.T, mode string) *rig {
	st := newStorage(t)
	w := &fakeWedge{link: "https://example.com/ligax-test/adapters"}
	l := &fakeLauncher{}
	weights, wsum := st.put("/ligax-test/bases/model.safetensors", []byte("base weights"))
	cfg, csum := st.put("/ligax-test/bases/config.json", []byte(`{}`))
	data, dsum := st.put("/ligax-test/runs/j-1/dataset.jsonl", []byte(`{"messages":[]}`+"\n"))
	r := &rig{st: st, w: w, l: l, order: protocol.TrainStart{
		JobID: "j-1", Attempt: 1, Engine: "train-torch", Method: "lora",
		Base: protocol.BaseFiles{RepoID: "t/tiny", Revision: "abc", Files: []protocol.File{
			{Name: "model.safetensors", Link: weights, SHA256: wsum}, {Name: "config.json", Link: cfg, SHA256: csum}}},
		Settings: map[string]any{"mode": mode},
		Links:    protocol.TrainLinks{Dataset: protocol.FileLink{Link: data, SHA256: dsum}},
	}}
	r.m = r.manager(t, t.TempDir())
	return r
}

func (r *rig) manager(t *testing.T, dir string) *Manager {
	return &Manager{
		Dir: dir, Storage: bucket, Packs: map[string]string{"train-torch": "sha256:" + strings.Repeat("a", 64)},
		Launcher: r.l, Wedge: r.w, HTTP: r.st.client(),
		Token:  func(context.Context) (string, error) { return "t", nil },
		Log:    slog.New(slog.NewTextHandler(logOut(), nil)),
		Memory: func() (uint64, uint64, bool) { return 100 << 30, 80 << 30, true },
		Sleep:  func(ctx context.Context, d time.Duration) error { return ctx.Err() },
	}
}

// until waits for cond while sending reports, as the program's Send loop does.
func until(t *testing.T, m *Manager, what string, cond func() bool) {
	t.Helper()
	deadline := time.Now().Add(20 * time.Second)
	for !cond() {
		if time.Now().After(deadline) {
			t.Fatalf("timed out waiting for %s", what)
		}
		m.flush(context.Background())
		time.Sleep(20 * time.Millisecond)
	}
	m.flush(context.Background())
}

func gone(path string) bool { _, err := os.Stat(path); return os.IsNotExist(err) }

func TestARunGoesFromItsOrderToAStoredAdapterAndLeavesNoFiles(t *testing.T) {
	r := newRig(t, "ok")
	if code := r.m.Start(context.Background(), "o-1", r.order); code != "" {
		t.Fatalf("refused: %s", code)
	}
	until(t, r.m, "done", func() bool { l, ok := r.w.last("j-1"); return ok && l.State == protocol.RunDone })
	m := r.m
	m.Wait()
	until(t, m, "files deleted", func() bool { return gone(m.runDir("j-1", 1)) })

	rs := r.w.all()
	if rs[0].OrderID != "o-1" || rs[0].State != protocol.RunPreparing || rs[0].JobID != "j-1" {
		t.Fatalf("first report must take the order: %+v", rs[0])
	}
	done, _ := r.w.last("j-1")
	if done.Adapter == nil || len(done.Adapter.Files) != 2 || *done.Progress != 100 {
		t.Fatalf("done report: %+v", done)
	}
	for _, f := range done.Adapter.Files {
		stored := r.st.files["/ligax-test/adapters/a1/"+f.Name]
		h := sha256.Sum256(stored)
		if hex.EncodeToString(h[:]) != f.SHA256 || int64(len(stored)) != f.Size {
			t.Fatalf("%s: stored file does not match the report", f.Name)
		}
		if r.st.puts["/ligax-test/adapters/a1/"+f.Name].Get("Content-Type") != "application/octet-stream" {
			t.Fatalf("%s sent without its content type", f.Name)
		}
	}
	var metrics int
	prog := -1
	for _, x := range rs {
		metrics += len(x.Metrics)
		if x.Progress != nil {
			if *x.Progress < prog {
				t.Fatalf("progress went back: %d after %d", *x.Progress, prog)
			}
			prog = *x.Progress
		}
	}
	if metrics != 3 || done.Usage == nil || done.Usage.TrainedTokens == nil || *done.Usage.TrainedTokens != 300 {
		t.Fatalf("metrics %d, usage %+v", metrics, done.Usage)
	}
	if !gone(m.recordPath()) || len(r.l.removed) != 1 {
		t.Fatalf("record or container left behind (removed %v)", r.l.removed)
	}
	// The base stays for the next run on this base; the run's own data does not.
	if gone(filepath.Join(m.baseDir("t/tiny", "abc"), "model.safetensors")) {
		t.Fatal("base deleted")
	}
}

func TestDataWhoseHashIsWrongFailsTheRunBeforeAnyTrainer(t *testing.T) {
	r := newRig(t, "ok")
	r.order.Links.Dataset.SHA256 = strings.Repeat("0", 64)
	r.m.Start(context.Background(), "o-1", r.order)
	until(t, r.m, "failed", func() bool { l, ok := r.w.last("j-1"); return ok && l.State == protocol.RunFailed })
	l, _ := r.w.last("j-1")
	if l.Code != codeDataUnreadable || len(r.l.removed) != 0 {
		t.Fatalf("got %+v; a trainer ran: %v", l, r.l.removed)
	}
	if !gone(filepath.Join(r.m.runDir("j-1", 1), "data", "dataset.jsonl")) {
		t.Fatal("a file with the wrong hash was kept")
	}
}

func TestAStopOrderStopsTheRunAndReportsItStopped(t *testing.T) {
	r := newRig(t, "wait")
	r.m.Start(context.Background(), "o-1", r.order)
	until(t, r.m, "training", func() bool { l, ok := r.w.last("j-1"); return ok && l.Progress != nil && *l.Progress >= 28 })
	r.m.Stop("o-2", "j-1", 1)
	until(t, r.m, "stopped", func() bool { l, ok := r.w.last("j-1"); return ok && l.State == protocol.RunStopped })
	var orderDone bool
	for _, x := range r.w.all() {
		orderDone = orderDone || (x.OrderID == "o-2" && x.State == protocol.ReportDone)
	}
	if !orderDone {
		t.Fatal("the stop order was not reported")
	}
	r.m.Wait()
	until(t, r.m, "files deleted", func() bool { return gone(r.m.runDir("j-1", 1)) })
}

func TestAStopForARunNotHereIsReportedStoppedSoWedgeCanFinishItsCancel(t *testing.T) {
	r := newRig(t, "ok")
	r.m.Stop("o-9", "j-7", 3)
	until(t, r.m, "report", func() bool { return len(r.w.all()) == 1 })
	if x := r.w.all()[0]; x.JobID != "j-7" || x.Attempt != 3 || x.State != protocol.RunStopped || x.OrderID != "o-9" {
		t.Fatalf("%+v", x)
	}
}

func TestARunWedgeSaysMovedIsStoppedAndDeleted(t *testing.T) {
	r := newRig(t, "wait")
	r.w.supersede = true // the first report (it carries the order id) is taken; the run's next is answered 409
	r.m.Start(context.Background(), "o-1", r.order)
	done := make(chan struct{})
	go func() { r.m.Wait(); close(done) }()
	until(t, r.m, "stopped", func() bool {
		select {
		case <-done:
			return true
		default:
			return false
		}
	})
	if !gone(r.m.runDir("j-1", 1)) || !gone(r.m.recordPath()) {
		t.Fatal("a moved run's files were kept")
	}
	if !r.m.box.empty() {
		t.Fatal("a moved run's reports were kept")
	}
}

func TestARunLeftByARestartGoesOnFromItsCheckpoint(t *testing.T) {
	r := newRig(t, "wait")
	dir := r.m.Dir
	ctx, cancel := context.WithCancel(context.Background())
	r.m.Start(ctx, "o-1", r.order)
	until(t, r.m, "training", func() bool { l, ok := r.w.last("j-1"); return ok && l.Progress != nil && *l.Progress >= 28 })
	cancel() // the program is told to stop
	r.m.Wait()
	if gone(r.m.recordPath()) {
		t.Fatal("the run's record went with the program")
	}
	n := len(r.w.all())

	m2 := r.manager(t, dir)
	m2.Resume(context.Background())
	until(t, m2, "done", func() bool { l, ok := r.w.last("j-1"); return ok && l.State == protocol.RunDone })
	m2.Wait()
	for _, x := range r.w.all()[n:] {
		if x.OrderID != "" {
			t.Fatalf("a resumed run took its order again: %+v", x)
		}
	}
	// The trainer was given the checkpoint: the fake goes on from step 2 only when resume_from is set.
	first := 0
	for _, x := range r.w.all()[n:] {
		if len(x.Metrics) > 0 && first == 0 {
			first = x.Metrics[0].Step
		}
	}
	if l, _ := r.w.last("j-1"); l.Adapter == nil || first != 2 {
		t.Fatalf("resumed at step %d, adapter %v", first, l.Adapter)
	}
}

func TestATrainStartIsRefusedWhenTheMachineCannotTakeIt(t *testing.T) {
	r := newRig(t, "wait")
	no := r.manager(t, t.TempDir())
	no.Packs = map[string]string{}
	if c := no.Start(context.Background(), "o", r.order); c != CodeNoEngine {
		t.Fatalf("no engine: %q", c)
	}
	paused := r.manager(t, t.TempDir())
	paused.Paused = func() bool { return true }
	if c := paused.Start(context.Background(), "o", r.order); c != CodePaused {
		t.Fatalf("paused: %q", c)
	}
	limited := r.manager(t, t.TempDir())
	limited.Limits = func() *protocol.Limits { return &protocol.Limits{NoTraining: true} }
	if c := limited.Start(context.Background(), "o", r.order); c != CodeNoTraining {
		t.Fatalf("no training: %q", c)
	}
	if c := r.m.Start(context.Background(), "o-1", r.order); c != "" {
		t.Fatalf("first: %q", c)
	}
	second := r.order
	second.JobID = "j-2"
	if c := r.m.Start(context.Background(), "o-2", second); c != CodeBusy {
		t.Fatalf("busy: %q", c)
	}
	r.m.Stop("o-3", "j-1", 1)
	r.m.Wait()
}

func TestAnUploadLinkOutsideTheBucketListIsNeverUsed(t *testing.T) {
	r := newRig(t, "ok")
	r.w.link = "https://example.com/someone-else/adapters"
	r.m.Start(context.Background(), "o-1", r.order)
	until(t, r.m, "failed", func() bool { l, ok := r.w.last("j-1"); return ok && l.State == protocol.RunFailed })
	if l, _ := r.w.last("j-1"); l.Code != codeBadUpload {
		t.Fatalf("%+v", l)
	}
	if len(r.st.puts) != 0 {
		t.Fatal("a file was sent to a bucket not on the list")
	}
}

func TestOutOfMemoryIsReportedSoWedgeTriesAnotherMachine(t *testing.T) {
	r := newRig(t, "oom")
	r.m.Start(context.Background(), "o-1", r.order)
	until(t, r.m, "failed", func() bool { l, ok := r.w.last("j-1"); return ok && l.State == protocol.RunFailed })
	if l, _ := r.w.last("j-1"); l.Code != codeOOM {
		t.Fatalf("%+v", l)
	}
}

func TestTheTrainerIsGivenACapUnderWhatIsFreeLessTheReserve(t *testing.T) {
	r := newRig(t, "ok")
	// 100 GiB in all, 80 free, 20% kept: 60 GiB; the policy's 8 GiB is lower and wins.
	if got := r.m.memoryCap(); got != 60<<30 {
		t.Fatalf("cap %d", got)
	}
	r.m.Limits = func() *protocol.Limits { return &protocol.Limits{MemoryCap: 8 << 30} }
	if got := r.m.memoryCap(); got != 8<<30 {
		t.Fatalf("policy cap %d", got)
	}
	r.m.Memory = func() (uint64, uint64, bool) { return 100 << 30, 15 << 30, true }
	if got := r.m.memoryCap(); got != 0 {
		t.Fatalf("under the reserve %d", got)
	}
}

func TestOutboxMergesProgressKeepsOrderAndSurvivesARestart(t *testing.T) {
	path := filepath.Join(t.TempDir(), "outbox.json")
	o := openOutbox(path)
	p := func(n int) *int { return &n }
	o.add(protocol.Report{OrderID: "o", JobID: "j", Attempt: 1, State: "preparing", Progress: p(0)})
	o.add(protocol.Report{JobID: "j", Attempt: 1, State: "training", Progress: p(10),
		Metrics: []protocol.Metric{{Step: 1}}})
	o.add(protocol.Report{JobID: "j", Attempt: 1, State: "training", Progress: p(20),
		Metrics: []protocol.Metric{{Step: 2}}})
	o.add(protocol.Report{JobID: "j", Attempt: 1, State: "failed", Code: "training_failed"})
	again := openOutbox(path)
	if len(again.pending) != 3 || *again.pending[1].Progress != 20 || len(again.pending[1].Metrics) != 2 {
		t.Fatalf("%+v", again.pending)
	}
	var sentStates []string
	err := again.flush(context.Background(), func(_ context.Context, r protocol.Report) error {
		if r.State == "failed" {
			return fmt.Errorf("network down")
		}
		sentStates = append(sentStates, r.State)
		return nil
	}, func(protocol.Report) {}, func(string, int) {})
	if err == nil || strings.Join(sentStates, ",") != "preparing,training" || len(again.pending) != 1 {
		t.Fatalf("sent %v, kept %d, err %v", sentStates, len(again.pending), err)
	}
	dropped := again.flush(context.Background(), func(context.Context, protocol.Report) error {
		return &wedge.Error{Status: 422, Code: "invalid"}
	}, func(protocol.Report) {}, func(string, int) {})
	if dropped != nil || !again.empty() {
		t.Fatal("a report Wedge refused as invalid was kept")
	}
}

func TestTheContainerIsLockedDown(t *testing.T) {
	d := Docker{GPUs: true, UID: 1000, GID: 1000}
	img := "us-docker.pkg.dev/p/r/train-torch@sha256:" + strings.Repeat("b", 64)
	cmd, err := d.Command(img, "ligax-run-x", []Mount{{Path: "/s/bases/b"}, {Path: "/s/runs/r/out", Write: true}})
	if err != nil {
		t.Fatal(err)
	}
	line := strings.Join(cmd, " ")
	for _, want := range []string{"--user 1000:1000", "--read-only", "--network none", "--cap-drop ALL",
		"--security-opt no-new-privileges", "--pull never", "--gpus all", "-v /s/bases/b:/s/bases/b:ro",
		"-v /s/runs/r/out:/s/runs/r/out:rw", "/tmp:rw,noexec"} {
		if !strings.Contains(line, want) {
			t.Errorf("missing %q in %s", want, line)
		}
	}
	if cmd[len(cmd)-1] != img || strings.Contains(line, "docker.sock") || strings.Contains(line, "--privileged") {
		t.Fatalf("bad command: %s", line)
	}
	for _, bad := range []string{"train-torch:latest", "x@sha256:short", "-v/@sha256:" + strings.Repeat("a", 64), ""} {
		if CheckImage(bad) == nil {
			t.Errorf("%q taken as an image", bad)
		}
	}
	if _, err := d.Command(img, "n", []Mount{{Path: "/a:/b"}}); err == nil {
		t.Error("a path with a colon was taken")
	}
}

func logOut() io.Writer {
	if os.Getenv("RUNS_LOG") != "" {
		return os.Stderr
	}
	return io.Discard
}
