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
	"net/url"
	"os"
	"path/filepath"
	"strings"
	"sync"
	"sync/atomic"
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
	if len(os.Args) > 2 && os.Args[1] == "fake-server" {
		fakeServer()
		return
	}
	if len(os.Args) > 2 && os.Args[1] == "sandbox-probe" {
		sandboxProbe(os.Args[2:])
		return
	}
	if len(os.Args) > 2 && os.Args[1] == "serving-probe" {
		servingProbe(os.Args[2:])
		return
	}
	if len(os.Args) > 1 && os.Args[1] == "pack-exec" {
		// As `ligax-node pack-exec`: returns only when it could not become the pack.
		fmt.Fprintln(os.Stderr, PackExec(os.Args[2:]))
		os.Exit(3)
	}
	os.Exit(m.Run())
}

// fakeTrainer speaks engine/SPEC.md's train verb. settings.mode: "ok" trains 3 steps; "wait" trains a
// step, saves a checkpoint, then waits for a stop and ends stopped; "oom" fails out of memory; "lightgbm" is a
// base-free trainer (it must be sent "base": null) returning train-decision's decision-lightgbm files;
// "txt_as_peft" returns a model.txt under a language-model format, which no run may store.
func fakeTrainer() {
	if len(os.Args) > 2 && os.Args[2] == "selftest" {
		fakeSelftest()
		return
	}
	if len(os.Args) > 2 && os.Args[2] == "merge" {
		fakeMerge()
		return
	}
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
	var raw map[string]json.RawMessage
	_ = json.Unmarshal([]byte(line), &raw)
	if req.Settings["mode"] == "lightgbm" {
		// A base-free trainer is sent an explicit null, never a folder: anything else is the program's mistake.
		if b, ok := raw["base"]; !ok || string(b) != "null" {
			emit(map[string]any{"t": "error", "code": "bad_request", "message": "a base-free run was sent a base"})
			os.Exit(1)
		}
	} else if _, err := os.Stat(filepath.Join(req.Base.Path, "model.safetensors")); err != nil {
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
	if mode := req.Settings["mode"]; mode == "lightgbm" || mode == "txt_as_peft" {
		// train-decision's flat output folder: the model, then the two report files.
		dir := filepath.Join(req.OutputDir, "decision")
		os.MkdirAll(dir, 0o700)
		files := []string{"model.txt", "features.json", "metrics.json", "predictions.json"}
		for _, n := range files {
			os.WriteFile(filepath.Join(dir, n), []byte("tree\n"), 0o600)
		}
		format := "decision-lightgbm"
		if mode == "txt_as_peft" {
			format = "peft-safetensors"
		}
		emit(map[string]any{"t": "result", "adapter": map[string]any{"format": format, "dir": dir, "files": files},
			"train_loss": nil, "eval_loss": nil, "tokens_seen": nil})
		return
	}
	switch req.Settings["mode"] {
	case "oom":
		emit(map[string]any{"t": "error", "code": "out_of_memory", "message": "too big"})
		os.Exit(1)
	case "no_gpu":
		emit(map[string]any{"t": "error", "code": "no_gpu", "message": "built for NVIDIA GPUs"})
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
	// The held-out loss comes on its own line, for the same step (TRL logs it apart).
	emit(map[string]any{"t": "metric", "step": 3, "eval_loss": 1.5})
	ad := filepath.Join(req.OutputDir, "adapter")
	os.MkdirAll(ad, 0o700)
	if req.Settings["mode"] == "link" {
		// A pack pointing its adapter at a file outside its folder: never read, never sent.
		os.Symlink(filepath.Join(req.Base.Path, "model.safetensors"), filepath.Join(ad, "adapter_model.safetensors"))
	} else {
		os.WriteFile(filepath.Join(ad, "adapter_model.safetensors"), []byte("weights"), 0o600)
	}
	os.WriteFile(filepath.Join(ad, "adapter_config.json"), []byte(`{"peft_type":"LORA"}`), 0o600)
	if req.Settings["mode"] == "swap_out" {
		// A pack putting a link where its output folder was: the program must not read through it.
		os.Rename(req.OutputDir, req.OutputDir+".elsewhere")
		os.Symlink(req.OutputDir+".elsewhere", req.OutputDir)
	}
	emit(map[string]any{"t": "result", "adapter": map[string]any{"format": "peft-safetensors", "dir": ad,
		"files": []string{"adapter_model.safetensors", "adapter_config.json"}}, "tokens_seen": 300})
}

// fakeLauncher runs the test binary as the pack.
type fakeLauncher struct {
	mu      sync.Mutex
	removed []string
	started int
	mounts  []Mount // the last command's
}

func (f *fakeLauncher) Command(image, name string, mounts []Mount) ([]string, error) {
	f.mu.Lock()
	f.started++
	f.mounts = append([]Mount(nil), mounts...)
	f.mu.Unlock()
	return []string{os.Args[0], "fake-trainer"}, nil
}

func (f *fakeLauncher) counts() (started, removed int) {
	f.mu.Lock()
	defer f.mu.Unlock()
	return f.started, len(f.removed)
}

func (f *fakeLauncher) Remove(name string) {
	f.mu.Lock()
	f.removed = append(f.removed, name)
	f.mu.Unlock()
}

// storage is LigaX's bucket, over TLS at example.com, serving GETs and keeping PUTs.
type storage struct {
	srv   *httptest.Server
	down  int // so many GETs answer 503
	mu    sync.Mutex
	files map[string][]byte
	puts  map[string]http.Header
	// held: a GET under this prefix waits for gate to close, outside mu, so a download can be held open.
	held string
	gate chan struct{}
}

// hold keeps every download under prefix open until the returned func is called.
func (s *storage) hold(prefix string) (release func()) {
	s.mu.Lock()
	s.held, s.gate = prefix, make(chan struct{})
	gate := s.gate
	s.mu.Unlock()
	var once sync.Once
	return func() { once.Do(func() { close(gate) }) }
}

func newStorage(t *testing.T) *storage {
	s := &storage{files: map[string][]byte{}, puts: map[string]http.Header{}}
	s.srv = httptest.NewTLSServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		s.mu.Lock()
		held, gate := s.held, s.gate
		s.mu.Unlock()
		// A one-byte range is the fetcher asking a file's size before it downloads (M7d): answered at
		// once, as storage does, even for a held file.
		if r.Method == http.MethodGet && r.Header.Get("Range") == "bytes=0-0" {
			s.mu.Lock()
			b, ok := s.files[r.URL.Path]
			s.mu.Unlock()
			if !ok || len(b) == 0 {
				w.WriteHeader(http.StatusForbidden)
				return
			}
			w.Header().Set("Content-Range", fmt.Sprintf("bytes 0-0/%d", len(b)))
			w.WriteHeader(http.StatusPartialContent)
			w.Write(b[:1])
			return
		}
		if r.Method == http.MethodGet && held != "" && strings.HasPrefix(r.URL.Path, held) {
			select {
			case <-gate:
			case <-r.Context().Done():
				return
			}
		}
		s.mu.Lock()
		defer s.mu.Unlock()
		switch r.Method {
		case http.MethodGet:
			if s.down > 0 {
				s.down--
				w.WriteHeader(http.StatusServiceUnavailable)
				return
			}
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

// fakeWedge keeps reports; supersede makes every run report after the first answer 409. Like Wedge, a
// report's order is settled (kept here) before its run is checked: supersedeState answers 409 to run
// reports in that state after keeping them.
type fakeWedge struct {
	mu             sync.Mutex
	reports        []protocol.Report
	supersede      bool
	supersedeState string
	link           string // the upload links' bucket path prefix
	uploadDown     int    // so many /uploads calls fail as if the network were down
	uploadCalls    int
	uploadErr      error
}

func (w *fakeWedge) Report(_ context.Context, _ string, r protocol.Report) error {
	w.mu.Lock()
	defer w.mu.Unlock()
	if w.supersede && r.JobID != "" && r.OrderID == "" {
		return &wedge.Error{Status: 409, Code: protocol.CodeAttemptSuperseded}
	}
	w.reports = append(w.reports, r)
	if w.supersedeState != "" && r.State == w.supersedeState && r.JobID != "" {
		return &wedge.Error{Status: 409, Code: protocol.CodeAttemptSuperseded}
	}
	return nil
}

func (w *fakeWedge) Uploads(_ context.Context, _ string, r protocol.UploadRequest) (*protocol.UploadAnswer, error) {
	w.mu.Lock()
	w.uploadCalls++
	down, failed := w.uploadCalls <= w.uploadDown, w.uploadErr
	w.mu.Unlock()
	if down {
		return nil, &net.OpError{Op: "dial", Net: "tcp", Err: fmt.Errorf("network is unreachable")}
	}
	if failed != nil {
		return nil, failed
	}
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
		Base: &protocol.BaseFiles{RepoID: "t/tiny", Revision: "abc", Files: []protocol.File{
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
		for _, pt := range x.Metrics {
			if pt.Step == 3 && (pt.Loss == nil || pt.EvalLoss == nil || *pt.EvalLoss != 1.5) {
				t.Fatalf("step 3's held-out loss did not join its point: %+v", pt)
			}
		}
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
	// Removed twice: a stale container of the same name before the start, the run's own after it ended.
	if !gone(m.recordPath()) || len(r.l.removed) != 2 {
		t.Fatalf("record or container left behind (removed %v)", r.l.removed)
	}
	// The base stays for the next run on this base; the run's own data does not.
	if gone(filepath.Join(m.baseDir("t/tiny", "abc"), "model.safetensors")) {
		t.Fatal("base deleted")
	}
}

// A trainer that uses no base (base null: LightGBM in train-decision) fetches and mounts no base, is sent
// "base": null, and stores its decision-lightgbm files, model.txt among them.
func TestABaseFreeRunFetchesNoBaseAndStoresItsModelFiles(t *testing.T) {
	r := newRig(t, "lightgbm")
	r.order.Base = nil
	if code := r.m.Start(context.Background(), "o-1", r.order); code != "" {
		t.Fatalf("refused: %s", code)
	}
	until(t, r.m, "ended", func() bool { l, ok := r.w.last("j-1"); return ok && final(l.State) })
	r.m.Wait()
	done, _ := r.w.last("j-1")
	if done.State != protocol.RunDone || done.Adapter == nil || done.Adapter.Format != "decision-lightgbm" ||
		len(done.Adapter.Files) != 4 || done.Adapter.Files[0].Name != "model.txt" {
		t.Fatalf("done report: %+v (%+v)", done, done.Adapter)
	}
	if _, ok := r.st.files["/ligax-test/adapters/a1/model.txt"]; !ok {
		t.Fatal("model.txt was not stored")
	}
	if first := r.w.all()[0]; first.Message != "Getting the data." {
		t.Fatalf("a base-free run said %q", first.Message)
	}
	for _, mt := range r.l.mounts {
		if strings.HasPrefix(mt.Path, filepath.Join(r.m.Dir, "bases")) {
			t.Fatalf("a base folder was mounted: %+v", r.l.mounts)
		}
	}
	if held, _ := os.ReadDir(filepath.Join(r.m.Dir, "bases")); len(held) != 0 {
		t.Fatalf("a base folder was made for a base-free run: %v", held)
	}
}

// A result file is checked against its own format's rule: model.txt is decision-lightgbm's, and a language-model
// adapter naming one still fails the run, unstored.
func TestAResultFileIsCheckedAgainstItsFormat(t *testing.T) {
	r := newRig(t, "txt_as_peft")
	r.m.Start(context.Background(), "o-1", r.order)
	until(t, r.m, "failed", func() bool { l, ok := r.w.last("j-1"); return ok && l.State == protocol.RunFailed })
	r.m.Wait()
	if l, _ := r.w.last("j-1"); l.Code != codeTrainingFailed || !strings.Contains(l.Message, "not a plain") {
		t.Fatalf("got %+v", l)
	}
	if len(r.st.puts) != 0 {
		t.Fatalf("stored %d files of a refused result", len(r.st.puts))
	}
}

func TestResultNames(t *testing.T) {
	cases := []struct {
		format, name string
		ok           bool
	}{
		{"peft-safetensors", "adapter_model.safetensors", true},
		{"peft-safetensors", "adapter_config.json", true},
		{"peft-safetensors", "model.txt", false}, // every language-model format's rule stays as it was
		{"mlx-lora", "model.txt", false},
		{"decision-gemma-lora", "adapter.safetensors", true},
		{"decision-gemma-lora", "predictions.json", true},
		{"decision-gemma-lora", "model.txt", false}, // model.txt is LightGBM's, no other format's
		{"decision-lightgbm", "model.txt", true},
		{"decision-lightgbm", "features.json", true},
		{"decision-lightgbm", "notes.txt", false}, // by exact name, not every .txt
		{"decision-lightgbm", "model.py", false},
		{"decision-lightgbm", "../model.txt", false},
		{"", "model.txt", false},
	}
	for _, c := range cases {
		if got := resultName(c.format, c.name); got != c.ok {
			t.Errorf("resultName(%q, %q) = %v, want %v", c.format, c.name, got, c.ok)
		}
	}
}

func TestTheMachineIsKeptAwakeForTheWholeRunAndNoLonger(t *testing.T) {
	r := newRig(t, "ok")
	var mu sync.Mutex
	held, took := 0, 0
	r.m.KeepAwake = func(string) (func(), error) {
		mu.Lock()
		held, took = held+1, took+1
		mu.Unlock()
		return func() { mu.Lock(); held--; mu.Unlock() }, nil
	}
	r.m.Start(context.Background(), "o-1", r.order)
	until(t, r.m, "done", func() bool { l, ok := r.w.last("j-1"); return ok && l.State == protocol.RunDone })
	r.m.Wait()
	mu.Lock()
	defer mu.Unlock()
	if took != 1 || held != 0 {
		t.Fatalf("taken %d, still held %d", took, held)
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
	// The stop order is settled by the run's own stopped report, once the trainer has ended: never before.
	for _, x := range r.w.all() {
		if x.OrderID == "o-2" && x.State != protocol.RunStopped {
			t.Fatalf("the stop order was settled before the run stopped: %+v", x)
		}
	}
	if l, _ := r.w.last("j-1"); l.OrderID != "o-2" {
		t.Fatalf("the stopped report does not carry the stop order: %+v", l)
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

func TestATrainerWithNoGPUToUseIsReportedAsTheMachineNotTakingIt(t *testing.T) {
	r := newRig(t, "no_gpu")
	r.m.Start(context.Background(), "o-1", r.order)
	until(t, r.m, "failed", func() bool { l, ok := r.w.last("j-1"); return ok && l.State == protocol.RunFailed })
	if l, _ := r.w.last("j-1"); l.Code != codeWorkerUnavailable {
		t.Fatalf("%+v", l)
	}
}

func TestTheTrainerIsGivenACapUnderWhatIsFreeLessTheReserve(t *testing.T) {
	r := newRig(t, "ok")
	// 100 GiB in all, 80 free, 20% kept and 5% more as a margin: 55 GiB; the policy's 8 GiB is lower and wins.
	if got := r.m.memoryCap(); got != 55<<30 {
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
	// A program installed as root never runs its pack as root.
	if u, g := packUser(0, 0); u != PackUser || g != PackUser {
		t.Errorf("root runs packs as %d:%d", u, g)
	}
	if u, g := packUser(1000, 0); u != 1000 || g != 1000 {
		t.Errorf("gid 0 kept: %d:%d", u, g)
	}
	if _, err := (Docker{UID: 0, GID: 0}).Command(img, "n", nil); err == nil {
		t.Error("a pack was given root")
	}
}

func TestTheGuardKillsTheTrainerAtOnceAndTheRunFailsAsRunaway(t *testing.T) {
	r := newRig(t, "wait")
	var low atomic.Bool
	r.m.Memory = func() (uint64, uint64, bool) {
		if low.Load() {
			return 100 << 30, 2 << 30, true
		}
		return 100 << 30, 80 << 30, true
	}
	r.m.Start(context.Background(), "o-1", r.order)
	until(t, r.m, "training", func() bool { l, ok := r.w.last("j-1"); return ok && l.Progress != nil && *l.Progress >= 28 })
	_, before := r.l.counts()
	low.Store(true)
	until(t, r.m, "failed", func() bool { l, ok := r.w.last("j-1"); return ok && l.State == protocol.RunFailed })
	if l, _ := r.w.last("j-1"); l.Code != codeRunaway {
		t.Fatalf("%+v", l)
	}
	// Removed by the guard at once, and again once the trainer ended.
	if _, after := r.l.counts(); after < before+2 {
		t.Fatalf("the container was not removed at once: %d then %d", before, after)
	}
	r.m.Wait()
	until(t, r.m, "files deleted", func() bool { return gone(r.m.runDir("j-1", 1)) })
}

func TestTheGuardDoesNotThrowAwayAFinishedTrainingWhileItIsStored(t *testing.T) {
	r := newRig(t, "ok")
	r.w.uploadDown = 8
	r.m.Sleep = func(ctx context.Context, _ time.Duration) error { return sleep(ctx, 150*time.Millisecond) }
	var low atomic.Bool
	r.m.Memory = func() (uint64, uint64, bool) {
		if low.Load() {
			return 100 << 30, 2 << 30, true
		}
		return 100 << 30, 80 << 30, true
	}
	r.m.Start(context.Background(), "o-1", r.order)
	until(t, r.m, "uploading", func() bool { l, ok := r.w.last("j-1"); return ok && l.State == protocol.RunUploading })
	low.Store(true) // the machine's owner opens programs while the adapter waits to be stored
	until(t, r.m, "ended", func() bool { l, ok := r.w.last("j-1"); return ok && final(l.State) })
	if l, _ := r.w.last("j-1"); l.State != protocol.RunDone {
		t.Fatalf("a finished training was thrown away: %+v", l)
	}
	r.m.Wait()
}

func TestAStopThatCameBeforeTheProgramWasKilledEndsTheRunStopped(t *testing.T) {
	r := newRig(t, "wait")
	r.m.init()
	rec := record{OrderID: "o-1", Args: r.order}
	if err := r.m.saveRecord(&rec); err != nil {
		t.Fatal(err)
	}
	r.m.saveStop(stopNote{JobID: "j-1", Attempt: 1, OrderID: "o-2"}) // written when the stop came; then killed
	r.m.Resume(context.Background())
	until(t, r.m, "stopped", func() bool { l, ok := r.w.last("j-1"); return ok && final(l.State) })
	r.m.Wait()
	if l, _ := r.w.last("j-1"); l.State != protocol.RunStopped || l.OrderID != "o-2" {
		t.Fatalf("%+v", l)
	}
	if started, _ := r.l.counts(); started != 0 {
		t.Fatal("a stopped run was trained again")
	}
	until(t, r.m, "files deleted", func() bool { return gone(r.m.recordPath()) && gone(r.m.stopPath()) })
}

func TestAStoppedRunWedgeHasAlreadyCancelledIsStillDeleted(t *testing.T) {
	r := newRig(t, "wait")
	r.w.supersedeState = protocol.RunStopped // Wedge cancelled on the stop order: the run report then gets 409
	r.m.Start(context.Background(), "o-1", r.order)
	until(t, r.m, "training", func() bool { l, ok := r.w.last("j-1"); return ok && l.Progress != nil && *l.Progress >= 28 })
	r.m.Stop("o-2", "j-1", 1)
	r.m.Wait()
	until(t, r.m, "files deleted", func() bool { return gone(r.m.runDir("j-1", 1)) && gone(r.m.recordPath()) })
	if l, _ := r.w.last("j-1"); l.OrderID != "o-2" || l.State != protocol.RunStopped {
		t.Fatalf("the stop order was not settled: %+v", l)
	}
}

func TestARunMovedWhileItsAdapterIsStoredIsDeletedNotFailed(t *testing.T) {
	r := newRig(t, "ok")
	r.w.uploadErr = &wedge.Error{Status: 409, Code: protocol.CodeAttemptSuperseded}
	r.m.Start(context.Background(), "o-1", r.order)
	r.m.Wait()
	until(t, r.m, "files deleted", func() bool { return gone(r.m.runDir("j-1", 1)) && gone(r.m.recordPath()) })
	for _, x := range r.w.all() {
		if final(x.State) {
			t.Fatalf("a moved run was reported ended: %+v", x)
		}
	}
}

func TestAnAdapterFileThatIsALinkIsNeverReadOrSent(t *testing.T) {
	r := newRig(t, "link")
	r.m.Start(context.Background(), "o-1", r.order)
	until(t, r.m, "failed", func() bool { l, ok := r.w.last("j-1"); return ok && l.State == protocol.RunFailed })
	if l, _ := r.w.last("j-1"); l.Code != codeTrainingFailed {
		t.Fatalf("%+v", l)
	}
	if len(r.st.puts) != 0 {
		t.Fatal("a linked file was sent")
	}
}

func TestAnOutputFolderReplacedByALinkIsNeverReadOrSent(t *testing.T) {
	r := newRig(t, "swap_out")
	r.m.Start(context.Background(), "o-1", r.order)
	until(t, r.m, "failed", func() bool { l, ok := r.w.last("j-1"); return ok && l.State == protocol.RunFailed })
	if l, _ := r.w.last("j-1"); l.Code != codeTrainingFailed || !strings.Contains(l.Message, "replaced") {
		t.Fatalf("%+v", l)
	}
	if len(r.st.puts) != 0 {
		t.Fatal("a file was sent through the link")
	}
}

func TestTheUploadWaitsOutAnOutageAndARestartUploadsWithoutTrainingAgain(t *testing.T) {
	// An outage longer than the old five tries: the run still ends done.
	r := newRig(t, "ok")
	r.w.uploadDown = 40
	r.m.Start(context.Background(), "o-1", r.order)
	until(t, r.m, "done", func() bool { l, ok := r.w.last("j-1"); return ok && l.State == protocol.RunDone })
	r.m.Wait()

	// The program stops while the adapter waits to be stored: the next start only uploads it.
	r2 := newRig(t, "ok")
	r2.w.uploadDown = 1 << 30
	r2.m.Sleep = func(ctx context.Context, _ time.Duration) error { <-ctx.Done(); return ctx.Err() } // still waiting
	ctx, cancel := context.WithCancel(context.Background())
	r2.m.Start(ctx, "o-1", r2.order)
	until(t, r2.m, "uploading", func() bool { l, ok := r2.w.last("j-1"); return ok && l.State == protocol.RunUploading })
	cancel()
	r2.m.Wait()
	trained, _ := r2.l.counts()
	r2.w.mu.Lock()
	r2.w.uploadDown = 0
	r2.w.mu.Unlock()
	m2 := r2.manager(t, r2.m.Dir)
	m2.Resume(context.Background())
	until(t, m2, "done", func() bool { l, ok := r2.w.last("j-1"); return ok && l.State == protocol.RunDone })
	m2.Wait()
	if again, _ := r2.l.counts(); again != trained {
		t.Fatal("a trained run was trained again after a restart")
	}
	if l, _ := r2.w.last("j-1"); l.Adapter == nil || len(r2.st.puts) != 2 {
		t.Fatalf("adapter %v, %d files stored", l.Adapter, len(r2.st.puts))
	}
}

func TestADownloadWaitsOutAnOutage(t *testing.T) {
	r := newRig(t, "ok")
	r.st.down = 30 // far more than the old six tries
	r.m.Start(context.Background(), "o-1", r.order)
	until(t, r.m, "done", func() bool { l, ok := r.w.last("j-1"); return ok && l.State == protocol.RunDone })
	r.m.Wait()
}

func TestAnEndedRunWhoseLastReportIsGoneIsDeletedOnTheNextStart(t *testing.T) {
	r := newRig(t, "ok")
	dir := r.m.runDir("j-1", 1)
	os.MkdirAll(dir, 0o700)
	r.m.init()
	rec := record{OrderID: "o-1", Args: r.order, Ended: true}
	if err := r.m.saveRecord(&rec); err != nil {
		t.Fatal(err)
	}
	r.m.Resume(context.Background())
	if !gone(dir) || !gone(r.m.recordPath()) {
		t.Fatal("an ended run with nothing left to report was kept")
	}
}

func TestSignedLinksNeverReachTheLog(t *testing.T) {
	err := &url.Error{Op: "Get", URL: "https://example.com/b/o?X-Goog-Signature=secretsig", Err: fmt.Errorf("timeout")}
	if got := scrub(fmt.Errorf("fetch: %w", err)); strings.Contains(got, "Signature") || !strings.Contains(got, "example.com") {
		t.Fatalf("%q", got)
	}
}

func logOut() io.Writer {
	if os.Getenv("RUNS_LOG") != "" {
		return os.Stderr
	}
	return io.Discard
}
