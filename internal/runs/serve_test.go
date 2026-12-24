package runs

import (
	"bufio"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"log/slog"
	"net"
	"net/http"
	"os"
	"path/filepath"
	"runtime"
	"slices"
	"strings"
	"sync"
	"sync/atomic"
	"testing"
	"time"

	"github.com/ligaxai/ligax-node/protocol"
)

// fakeServer speaks engine/SPEC.md's serve verb on the Unix socket it is given: each chat for an adapter it
// was started with, or for its base by repo id (as the pack's router), is answered with three SSE events and
// [DONE]; any other model is a 404. Flags in the base
// folder change it (the socket folder is cleared at each start): "crash-once" ends it just after ready
// (once); "slow" waits 400 ms between words.
func fakeServer() {
	in := bufio.NewReader(os.Stdin)
	line, _ := in.ReadString('\n')
	if len(os.Args) > 2 && os.Args[2] == "selftest" {
		fakeServerSelftest(line)
		return
	}
	var req struct {
		Base struct {
			RepoID string `json:"repo_id"`
			Path   string `json:"path"`
		} `json:"base"`
		Socket   string `json:"socket"`
		Adapters []struct {
			Name string `json:"name"`
			Dir  string `json:"dir"`
		} `json:"adapters"`
	}
	emit := func(v map[string]any) {
		v["v"] = 1
		b, _ := json.Marshal(v)
		fmt.Println(string(b))
	}
	if json.Unmarshal([]byte(line), &req) != nil || req.Socket == "" {
		emit(map[string]any{"t": "error", "code": "bad_request", "message": "no socket"})
		os.Exit(1)
	}
	// The request as it came, beside the socket, for tests that check what each server was given.
	_ = os.WriteFile(filepath.Join(filepath.Dir(req.Socket), "request.json"), []byte(line), 0o600)
	names := map[string]bool{req.Base.RepoID: req.Base.RepoID != ""}
	for _, a := range req.Adapters {
		if _, err := os.Stat(filepath.Join(a.Dir, "adapter_config.json")); err == nil {
			names[a.Name] = true
		}
	}
	dir := req.Base.Path
	for _, a := range req.Adapters { // a pack that cannot start with this adapter (vLLM refusing it)
		if exists(filepath.Join(dir, "refuse-"+a.Name)) {
			emit(map[string]any{"t": "error", "code": "failed", "message": "refused " + a.Name})
			os.Exit(1)
		}
	}
	slow := exists(filepath.Join(dir, "slow"))
	ln, err := net.Listen("unix", req.Socket)
	if err != nil {
		emit(map[string]any{"t": "error", "code": "failed", "message": err.Error()})
		os.Exit(1)
	}
	var running sync.WaitGroup
	srv := &http.Server{Handler: http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.Method != http.MethodPost || r.URL.Path != "/v1/chat/completions" {
			w.WriteHeader(http.StatusNotFound)
			return
		}
		running.Add(1)
		defer running.Done()
		var body struct {
			Model string `json:"model"`
		}
		_ = json.NewDecoder(r.Body).Decode(&body)
		if !names[body.Model] {
			w.WriteHeader(http.StatusNotFound)
			return
		}
		w.Header().Set("Content-Type", "text/event-stream")
		for i := 1; i <= 3; i++ {
			fmt.Fprintf(w, "data: {\"model\":%q,\"word\":%d}\n\n", body.Model, i)
			w.(http.Flusher).Flush()
			if slow {
				time.Sleep(400 * time.Millisecond)
			}
		}
		fmt.Fprint(w, "data: [DONE]\n\n")
	})}
	go func() { _ = srv.Serve(ln) }()
	if exists(filepath.Join(dir, "slow-start")) {
		time.Sleep(1500 * time.Millisecond)
	}
	emit(map[string]any{"t": "ready"})
	if os.Remove(filepath.Join(dir, "crash-once")) == nil {
		time.Sleep(100 * time.Millisecond)
		os.Exit(2)
	}
	for {
		l, err := in.ReadString('\n')
		if err != nil || strings.Contains(l, `"stop"`) {
			break
		}
	}
	ctx, cancel := context.WithTimeout(context.Background(), 20*time.Second)
	defer cancel()
	_ = srv.Shutdown(ctx) // answers in flight finish first, as SPEC asks
	running.Wait()
}

// fakeServerSelftest proves run through its socket; it claims more than its base, which the program caps.
func fakeServerSelftest(line string) {
	var req struct {
		Socket string `json:"socket"`
		Bases  []struct {
			ParamsB float64 `json:"params_b"`
		} `json:"bases"`
	}
	if json.Unmarshal([]byte(line), &req) != nil || req.Socket == "" || len(req.Bases) == 0 {
		fmt.Println(`{"v":1,"t":"error","code":"selftest_failed","reason":"other","detail":"no socket"}`)
		os.Exit(1)
	}
	fmt.Printf(`{"v":1,"t":"result","proved":["run"],"train_up_to_b":null,"run_up_to_b":%v,"first_word_ms":850}`+"\n",
		req.Bases[0].ParamsB+10)
}

func exists(p string) bool { _, err := os.Stat(p); return err == nil }

// serveLauncherFake runs fakeServer for a serve pack.
type serveLauncherFake struct {
	fakeLauncher
	serves int
}

func (f *serveLauncherFake) ServeCommand(image, name string, mounts []Mount) ([]string, error) {
	f.mu.Lock()
	f.serves++
	f.mu.Unlock()
	return []string{os.Args[0], "fake-server"}, nil
}

func (f *serveLauncherFake) starts() int {
	f.mu.Lock()
	defer f.mu.Unlock()
	return f.serves
}

type serveRig struct {
	m    *Manager
	st   *storage
	w    *fakeWedge
	l    *serveLauncherFake
	base protocol.Base
	sock string
}

var vllmPack = "sha256:" + strings.Repeat("b", 64)

// socketTemp is a short folder for the server's socket (a Unix socket path is limited to about 100 bytes).
// Serving through serve.go is Linux's (Docker) until a Mac and Windows serve through it too (stage 3, with
// Native.ServeCommand): on Windows these tests are skipped, not run against a socket layout it never uses.
func socketTemp(t *testing.T) (string, error) {
	t.Helper()
	if runtime.GOOS == "windows" {
		t.Skip("serve.go serves on Linux and Mac hosts with Unix sockets; Windows serving joins in stage 3")
	}
	return os.MkdirTemp("/tmp", "lx")
}

func newServeRig(t *testing.T) *serveRig {
	sock, err := socketTemp(t)
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { os.RemoveAll(sock) })
	r := &serveRig{st: newStorage(t), w: &fakeWedge{}, l: &serveLauncherFake{},
		base: protocol.Base{RepoID: "Qwen/Qwen3-1.7B", Revision: "abc"}, sock: filepath.Join(sock, "s")}
	r.m = r.manager(t.TempDir())
	r.hold(t)
	ctx, cancel := context.WithCancel(context.Background())
	t.Cleanup(func() { cancel(); r.m.StopServing() })
	r.m.ServeResume(ctx)
	old, oldEvery := ChatWait, WaitEvery
	ChatWait, WaitEvery = 15*time.Second, 50*time.Millisecond
	t.Cleanup(func() { ChatWait, WaitEvery = old, oldEvery })
	return r
}

func (r *serveRig) manager(dir string) *Manager {
	return &Manager{
		Dir: dir, Storage: bucket, Packs: map[string]string{"serve-vllm": vllmPack},
		Launcher: r.l, Wedge: r.w, HTTP: r.st.client(), SocketDir: r.sock,
		Token:  func(context.Context) (string, error) { return "t", nil },
		Log:    slog.New(slog.NewTextHandler(logOut(), nil)),
		Memory: func() (uint64, uint64, bool) { return 100 << 30, 80 << 30, true },
		Sleep: func(ctx context.Context, d time.Duration) error {
			select { // a short wait, so a restart after a crash is quick but not a spin
			case <-ctx.Done():
				return ctx.Err()
			case <-time.After(50 * time.Millisecond):
				return nil
			}
		},
	}
}

func (r *serveRig) baseDir() string { return r.m.baseDir(r.base.RepoID, r.base.Revision) }

// hold puts the base on the machine as a fetched one is.
func (r *serveRig) hold(t *testing.T) {
	if err := os.MkdirAll(r.m.baseDir(r.base.RepoID, r.base.Revision), 0o700); err != nil {
		t.Fatal(err)
	}
	if err := writeJSON(r.m.basesPath(), []heldBase{{RepoID: r.base.RepoID, Revision: r.base.Revision, ParamsB: 1.7}}); err != nil {
		t.Fatal(err)
	}
}

// adapter stores a PEFT adapter's two files and returns its load order.
func (r *serveRig) adapter(name string) protocol.AdapterLoad {
	cfg, csum := r.st.put("/ligax-test/adapters/"+name+"/adapter_config.json", []byte(`{"peft_type":"LORA","r":8}`))
	w, wsum := r.st.put("/ligax-test/adapters/"+name+"/adapter_model.safetensors", []byte("weights of "+name))
	return protocol.AdapterLoad{Name: name, Base: r.base, Format: protocol.FormatPEFT, Files: []protocol.File{
		{Name: "adapter_config.json", Link: cfg, SHA256: csum}, {Name: "adapter_model.safetensors", Link: w, SHA256: wsum}}}
}

type served struct {
	Name     string   `json:"name"`
	State    *string  `json:"state"`
	HeldFor  *string  `json:"held_for"`
	Adapters []string `json:"adapters"`
}

// held says the set server is held back for this reason, not starting (null) or anything else.
func held(ms []served, why string) bool {
	return len(ms) == 1 && ms[0].State != nil && *ms[0].State == "held" && ms[0].HeldFor != nil && *ms[0].HeldFor == why
}

func (r *serveRig) models(t *testing.T) []served {
	var out []served
	if err := json.Unmarshal(r.m.Models(), &out); err != nil {
		t.Fatal(err)
	}
	return out
}

// running waits until the server runs exactly these adapters.
func (r *serveRig) running(t *testing.T, names ...string) {
	t.Helper()
	want := strings.Join(names, ",")
	until(t, r.m, "the server running "+want, func() bool {
		ms := r.models(t)
		return len(ms) == 1 && ms[0].State != nil && *ms[0].State == "running" && strings.Join(ms[0].Adapters, ",") == want
	})
}

// chat sends one chat and returns its parts, and the wait frames it sent.
func (r *serveRig) chat(ctx context.Context, model string) (parts []string, waits int, err error) {
	err = r.m.Chat(ctx, json.RawMessage(`{"model":"`+model+`","stream":true,"messages":[]}`), func(d string) error {
		if d == "" {
			waits++
		} else {
			parts = append(parts, d)
		}
		return nil
	})
	return parts, waits, err
}

// saved is the models list on disk.
func (r *serveRig) saved() []modelSet {
	var sets []modelSet
	if b, err := os.ReadFile(r.m.setsPath()); err == nil {
		_ = json.Unmarshal(b, &sets)
	}
	return sets
}

func refusal(err error) string {
	var r *Refused
	if errors.As(err, &r) {
		return r.Code
	}
	return ""
}

func TestALoadedAdapterAnswersAChatLineByLineThroughTheSocket(t *testing.T) {
	r := newServeRig(t)
	if code := r.m.LoadRefusal(r.adapter("m-1")); code != "" {
		t.Fatalf("refused: %s", code)
	}
	r.m.Load(r.adapter("m-1"))
	r.running(t, "m-1")
	parts, _, err := r.chat(context.Background(), "m-1")
	if err != nil {
		t.Fatal(err)
	}
	got := strings.Join(parts, "")
	want := "data: {\"model\":\"m-1\",\"word\":1}\n\ndata: {\"model\":\"m-1\",\"word\":2}\n\ndata: {\"model\":\"m-1\",\"word\":3}\n\ndata: [DONE]\n\n"
	if got != want {
		t.Fatalf("answer:\n%q\nwant\n%q", got, want)
	}
	for _, p := range parts {
		if !strings.HasSuffix(p, "\n") {
			t.Fatalf("a part is not whole lines: %q", p)
		}
	}
	if _, _, err := r.chat(context.Background(), "m-2"); refusal(err) != "not_serving" {
		t.Fatalf("a model not served here: %v", err)
	}
	// The base answers by its repo id while an adapter is served: an evaluation compares the two.
	if parts, _, err := r.chat(context.Background(), r.base.RepoID); err != nil || len(parts) == 0 {
		t.Fatalf("the base by its repo id: %v %q", err, parts)
	}
	ms := r.models(t)
	if ms[0].Name != r.base.RepoID {
		t.Fatalf("the server is named for its base: %+v", ms)
	}
}

func TestALoadIsRefusedByNameWhenItCannotBeServedHere(t *testing.T) {
	r := newServeRig(t)
	a := r.adapter("m-1")

	other := a
	other.Base = protocol.Base{RepoID: "Qwen/Qwen3-4B", Revision: "x"}
	if code := r.m.LoadRefusal(other); code != CodeBaseMissing {
		t.Fatalf("base not held: %q", code)
	}
	mlx := a
	mlx.Format = protocol.FormatMLX
	if code := r.m.LoadRefusal(mlx); code != CodeNoEngine {
		t.Fatalf("mlx-lora: %q", code)
	}
	r.m.Limits = func() *protocol.Limits { return &protocol.Limits{NoChat: true} }
	if code := r.m.LoadRefusal(a); code != CodeNoChat {
		t.Fatalf("no_chat: %q", code)
	}
	r.m.Limits = nil
	r.m.Paused = func() bool { return true }
	if code := r.m.LoadRefusal(a); code != CodePaused {
		t.Fatalf("paused: %q", code)
	}
	r.m.Paused = nil
	r.m.Packs = map[string]string{}
	if code := r.m.LoadRefusal(a); code != CodeNoEngine {
		t.Fatalf("no serve pack: %q", code)
	}
	r.m.Packs = map[string]string{"serve-vllm": vllmPack}

	r.m.Load(a)
	r.running(t, "m-1")
	r.base = other.Base
	r.hold(t)
	if code := r.m.LoadRefusal(r.adapter("m-9")); code != CodeOtherBase {
		t.Fatalf("another base while one is served: %q", code)
	}
}

func TestAnAdapterWhoseFileIsNotItsHashIsNeverServed(t *testing.T) {
	r := newServeRig(t)
	a := r.adapter("m-1")
	a.Files[1].SHA256 = strings.Repeat("0", 64)
	r.m.Load(a)
	time.Sleep(500 * time.Millisecond)
	if ms := r.models(t); len(ms) != 0 || r.l.starts() != 0 {
		t.Fatalf("served an adapter that failed its hash: %+v, %d starts", ms, r.l.starts())
	}
	if exists(filepath.Join(r.m.adapterDir("m-1"), "adapter_model.safetensors")) {
		t.Fatal("a file that failed its hash was kept")
	}
}

func TestUnloadRestartsWithoutItAndDeleteReportsDeletedOnceTheFilesAreGone(t *testing.T) {
	r := newServeRig(t)
	r.m.Load(r.adapter("m-1"))
	r.m.Load(r.adapter("m-2"))
	r.running(t, "m-1", "m-2")

	r.m.Unload("m-1")
	r.running(t, "m-2")
	if !exists(filepath.Join(r.m.adapterDir("m-1"), "adapter_model.safetensors")) {
		t.Fatal("unload deleted the files")
	}
	if _, _, err := r.chat(context.Background(), "m-1"); refusal(err) != "not_serving" {
		t.Fatalf("an unloaded adapter answered: %v", err)
	}

	r.m.Delete("o-del", "m-2")
	until(t, r.m, "deleted reported", func() bool {
		for _, rep := range r.w.all() {
			if rep.OrderID == "o-del" && rep.State == protocol.ReportDeleted {
				return true
			}
		}
		return false
	})
	if exists(r.m.adapterDir("m-2")) {
		t.Fatal("deleted, but the files are there")
	}
	if ms := r.models(t); len(ms) != 0 {
		t.Fatalf("nothing is served once the last adapter is deleted: %+v", ms)
	}
	if exists(r.m.setsPath()) {
		t.Fatal("the models list outlived its last adapter")
	}

	r.m.Delete("o-again", "never-here")
	until(t, r.m, "deleting what is not here", func() bool {
		for _, rep := range r.w.all() {
			if rep.OrderID == "o-again" && rep.State == protocol.ReportDeleted {
				return true
			}
		}
		return false
	})
}

func TestTheServerComesBackAfterACrashAndAfterTheProgramStartsAgain(t *testing.T) {
	r := newServeRig(t)
	r.m.Load(r.adapter("m-1"))
	r.running(t, "m-1")
	before := r.l.starts()

	// The pack is killed (AT-8): it comes back without anyone acting.
	if err := os.WriteFile(filepath.Join(r.baseDir(), "crash-once"), nil, 0o600); err != nil {
		t.Fatal(err)
	}
	r.m.ModelAction("model.restart", r.base.RepoID)
	until(t, r.m, "started again after the crash", func() bool { return r.l.starts() >= before+2 })
	r.running(t, "m-1")
	if _, _, err := r.chat(context.Background(), "m-1"); err != nil {
		t.Fatal(err)
	}

	// The program stops and starts again: the same adapters are served.
	r.m.StopServing()
	m2 := r.manager(r.m.Dir)
	ctx, cancel := context.WithCancel(context.Background())
	defer func() { cancel(); m2.StopServing() }()
	m2.ServeResume(ctx)
	r.m = m2
	r.running(t, "m-1")
}

func TestAChatWaitsForTheServerToStartAndKeepsTheRelayAwake(t *testing.T) {
	r := newServeRig(t)
	// m-2 is in the list but the server that runs still lacks it: its chat waits for the restart.
	r.m.Load(r.adapter("m-1"))
	r.running(t, "m-1")
	if err := os.WriteFile(filepath.Join(r.baseDir(), "slow"), nil, 0o600); err != nil {
		t.Fatal(err)
	}
	r.m.Load(r.adapter("m-2"))
	until(t, r.m, "m-2 in the list", func() bool {
		s := r.m.sv()
		s.mu.Lock()
		defer s.mu.Unlock()
		set := s.setOf(r.base.RepoID)
		return set != nil && set.has("m-2")
	})
	parts, _, err := r.chat(context.Background(), "m-2")
	if err != nil {
		t.Fatalf("a chat during a load: %v", err)
	}
	if len(parts) != 4 {
		t.Fatalf("parts: %q", parts)
	}

	// Stopped: a chat waits, sending wait frames, then is refused when nothing comes up.
	ChatWait = 400 * time.Millisecond
	if code := r.m.ModelAction("model.stop", r.base.RepoID); code != "" {
		t.Fatal(code)
	}
	until(t, r.m, "stopped", func() bool {
		ms := r.models(t)
		return len(ms) == 1 && ms[0].State != nil && *ms[0].State == "stopped"
	})
	if _, _, err := r.chat(context.Background(), "m-2"); refusal(err) != "not_serving" {
		t.Fatalf("a stopped server answered: %v", err)
	}
	if code := r.m.ModelAction("model.start", "Qwen/Other"); code != CodeNoSuchModel {
		t.Fatalf("model.start for another server: %q", code)
	}
}

func TestAChatThatArrivesWhileTheServerStartsSendsWaitFrames(t *testing.T) {
	r := newServeRig(t)
	r.m.Load(r.adapter("m-1"))
	r.running(t, "m-1")
	// Hold the change lock, as a long start would, and mark it draining: the chat must wait.
	s := r.m.sv()
	s.opMu.Lock()
	s.mu.Lock()
	s.servers[r.base.RepoID].draining = true
	s.mu.Unlock()
	done := make(chan struct{})
	var waits int
	var err error
	go func() {
		_, waits, err = r.chat(context.Background(), "m-1")
		close(done)
	}()
	time.Sleep(300 * time.Millisecond)
	s.mu.Lock()
	s.servers[r.base.RepoID].draining = false
	s.notify()
	s.mu.Unlock()
	s.opMu.Unlock()
	<-done
	if err != nil || waits == 0 {
		t.Fatalf("waited without wait frames: waits %d, err %v", waits, err)
	}
}

func TestAnAnswerInFlightFinishesBeforeARestart(t *testing.T) {
	r := newServeRig(t)
	r.m.Load(r.adapter("m-1"))
	r.running(t, "m-1")
	// The next start is slow to answer; this answer, on the running server, must still end whole.
	if err := os.WriteFile(filepath.Join(r.baseDir(), "slow"), nil, 0o600); err != nil {
		t.Fatal(err)
	}
	r.m.ModelAction("model.restart", r.base.RepoID)
	r.running(t, "m-1")
	got := make(chan []string, 1)
	go func() {
		parts, _, _ := r.chat(context.Background(), "m-1")
		got <- parts
	}()
	time.Sleep(200 * time.Millisecond) // the chat is answering, slowly
	r.m.Load(r.adapter("m-2"))         // a load restarts the server
	parts := <-got
	if len(parts) != 4 || parts[3] != "data: [DONE]\n\n" {
		t.Fatalf("the answer in flight was cut by the restart: %q", parts)
	}
	r.running(t, "m-1", "m-2")
}

func TestTheServerStopsWhenThePolicySaysNoChatAndStartsWhenItAllowsChatAgain(t *testing.T) {
	r := newServeRig(t)
	r.m.Load(r.adapter("m-1"))
	r.running(t, "m-1")
	var mu sync.Mutex
	noChat := true
	r.m.Limits = func() *protocol.Limits {
		mu.Lock()
		defer mu.Unlock()
		return &protocol.Limits{NoChat: noChat}
	}
	// Held, with its reason: never null, which the platform reads as starting (2026-12-22).
	until(t, r.m, "held for no_chat", func() bool {
		r.m.ServePolicy()
		return held(r.models(t), "no_chat")
	})
	if _, _, err := r.chat(context.Background(), "m-1"); refusal(err) != CodeNoChat {
		t.Fatalf("a chat under no_chat: %v", err)
	}
	mu.Lock()
	noChat = false
	mu.Unlock()
	until(t, r.m, "started again", func() bool {
		r.m.ServePolicy()
		ms := r.models(t)
		return len(ms) == 1 && ms[0].State != nil && *ms[0].State == "running" && ms[0].HeldFor == nil
	})
}

// A list that allows this program no work holds the server as "barred" and says so, and the server starts
// again once the list allows it.
func TestAServerTheListBarsIsReportedHeldNotStarting(t *testing.T) {
	r := newServeRig(t)
	r.m.Load(r.adapter("m-1"))
	r.running(t, "m-1")
	var mu sync.Mutex
	standing := "update_needed"
	r.m.Standing = func() string {
		mu.Lock()
		defer mu.Unlock()
		return standing
	}
	until(t, r.m, "held as barred", func() bool {
		r.m.ServePolicy()
		return held(r.models(t), "barred")
	})
	mu.Lock()
	standing = ""
	mu.Unlock()
	until(t, r.m, "started again", func() bool {
		r.m.ServePolicy()
		ms := r.models(t)
		return len(ms) == 1 && ms[0].State != nil && *ms[0].State == "running" && ms[0].HeldFor == nil
	})
}

func TestLeavingLigaXStopsTheServerAndDeletesItsModels(t *testing.T) {
	r := newServeRig(t)
	r.m.Load(r.adapter("m-1"))
	r.running(t, "m-1")
	r.m.Forget()
	if exists(r.m.modelsDir()) {
		t.Fatal("the models outlived the machine's removal")
	}
	if ms := r.m.ServeInUse(); len(ms) != 0 {
		t.Fatalf("still serving: %v", ms)
	}
}

func TestAServingPackIsSelfTestedThroughASocketAndProvesRunCappedAtItsBase(t *testing.T) {
	r := newRig(t, "ok")
	sock, err := socketTemp(t)
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { os.RemoveAll(sock) })
	r.m.Launcher, r.m.Packs, r.m.SocketDir = &serveLauncherFake{}, map[string]string{"serve-vllm": vllmPack}, filepath.Join(sock, "s")
	p := r.prepare(t, "t/small", map[string][]byte{"model.safetensors": safetensors(1_700_000), "config.json": []byte(`{}`)})
	if code := r.m.Prepare(context.Background(), p); code != "" {
		t.Fatalf("prepare refused: %s", code)
	}
	until(t, r.m, "the self-test", func() bool { s := selftestOf(t, r.m); return s != nil && s.State != "running" })
	r.m.Wait()
	s := selftestOf(t, r.m)
	if s.State != "passed" || len(s.Proved) != 1 || s.Proved[0] != "run" || s.RunUpToB == nil || *s.RunUpToB != 1.7 ||
		s.FirstWordMS == nil || *s.FirstWordMS != 850 || s.TrainUpToB != nil {
		t.Fatalf("got %+v", s)
	}

	// The program is updated while the server answers: the server is not stopped to be tested, and the run
	// it proved stands (the machine would otherwise stop being sent chats until nobody chatted).
	sv := r.m.sv()
	starting := &modelServer{ref: vllmPack, ready: make(chan struct{})}
	small := &modelSet{Base: protocol.Base{RepoID: "t/small", Revision: "r1"}, Engine: "serve-vllm", Adapters: []setAdapter{{Name: "m-1"}}}
	setCur := func(ms *modelServer) {
		sv.mu.Lock()
		defer sv.mu.Unlock()
		if ms == nil {
			delete(sv.servers, "t/small")
			return
		}
		sv.servers["t/small"] = &baseServer{set: small, cur: ms}
	}
	setCur(starting)
	t.Cleanup(func() { setCur(nil) })
	r.m.Version = "next"
	if got := selftestOf(t, r.m); got != nil {
		t.Fatalf("a result proved by the program before was sent: %+v", got)
	}
	// Still starting, or another pack's: it may never answer, so nothing is carried.
	if r.m.carriedRun() != nil {
		t.Fatal("carried from a server still starting")
	}
	close(starting.ready)
	setCur(&modelServer{ref: "sha256:" + strings.Repeat("c", 64), ready: starting.ready})
	if r.m.carriedRun() != nil {
		t.Fatal("carried from a server of another pack")
	}
	setCur(starting)
	r.m.Due(context.Background())
	until(t, r.m, "the self-test after the update", func() bool { s := selftestOf(t, r.m); return s != nil && s.State != "running" })
	r.m.Wait()
	if s := selftestOf(t, r.m); s.State != "passed" || !slices.Contains(s.Proved, "run") || s.RunUpToB == nil ||
		*s.RunUpToB != 1.7 || s.FirstWordMS == nil || *s.FirstWordMS != 850 {
		t.Fatalf("after the update: %+v", s)
	}
	if saved, _ := r.m.saved(); !saved.RunOwed {
		t.Fatal("a carried run was saved as tested")
	}
	// The server is free again: the serve pack is tested for itself, and the result is its own.
	setCur(nil)
	r.m.Due(context.Background())
	until(t, r.m, "the serve pack tested once free", func() bool { s, _ := r.m.saved(); return !s.RunOwed })
	r.m.Wait()
	if s := selftestOf(t, r.m); s.State != "passed" || !slices.Contains(s.Proved, "run") {
		t.Fatalf("after the server was free: %+v", s)
	}

	// A result saved while the server was not yet ready (or ran the pack before) is owed run: once a
	// server of this pack is ready, the proof is put in without testing anything.
	trained := 1.7
	trainOnly := SelfTest{State: "passed", At: time.Now().UTC().Format(time.RFC3339), Proved: []string{"train"}, TrainUpToB: &trained}
	wordMS := 850
	if err := writeJSON(r.m.selftestPath(), savedTest{Key: r.m.testKey(context.Background()), Result: trainOnly, RunOwed: true,
		Run: &runProof{UpToB: &trained, FirstWordMS: &wordMS}}); err != nil {
		t.Fatal(err)
	}
	ready := make(chan struct{})
	close(ready)
	setCur(&modelServer{ref: vllmPack, ready: ready})
	if r.m.serverIdle() {
		t.Fatal("idle while a server runs")
	}
	sl := r.m.Launcher.(*serveLauncherFake)
	before := sl.starts()
	r.m.Due(context.Background())
	r.m.Wait()
	got, _ := r.m.saved()
	if !slices.Equal(got.Result.Proved, []string{"run", "train"}) || got.Result.RunUpToB == nil || *got.Result.RunUpToB != 1.7 ||
		got.Result.TrainUpToB == nil || !got.RunOwed || sl.starts() != before {
		t.Fatalf("run not carried in, or something was tested: %+v (%d starts)", got, sl.starts()-before)
	}
	// A carried result is not tested again while the server is meant to run, even between a crash and
	// its restart (no server, but a set that should run).
	sv.mu.Lock()
	sv.servers["t/small"] = &baseServer{set: small}
	sv.mu.Unlock()
	if r.m.serverIdle() || slices.Contains(r.m.testPacks(), "serve-vllm") {
		t.Fatal("a server waiting to restart counts as idle")
	}

	// No chat allowed: the server is not tested, and nothing it proved is carried.
	r.m.Limits = func() *protocol.Limits { return &protocol.Limits{NoChat: true} }
	if got := r.m.testPacks(); len(got) != 0 || r.m.carriedRun() != nil {
		t.Fatalf("tested or carried under no_chat: %v", got)
	}
}

// adapterWith stores an adapter whose config is cfg.
func (r *serveRig) adapterWith(name, cfg string) protocol.AdapterLoad {
	a := r.adapter(name)
	link, sum := r.st.put("/ligax-test/adapters/"+name+"/adapter_config.json", []byte(cfg))
	a.Files[0].Link, a.Files[0].SHA256 = link, sum
	return a
}

func TestALoadTheServerCannotTakeNeverCostsTheAdaptersItServes(t *testing.T) {
	r := newServeRig(t)
	r.m.Load(r.adapter("m-1"))
	r.running(t, "m-1")
	starts := r.l.starts()

	// Read before the restart: a rank vLLM does not serve, and DoRA, are never put in the set.
	for _, cfg := range []string{`{"peft_type":"LORA","r":1024}`, `{"peft_type":"LORA","r":8,"use_dora":true}`, `{"peft_type":"IA3"}`} {
		r.m.Load(r.adapterWith("m-bad", cfg))
	}
	time.Sleep(500 * time.Millisecond)
	if r.l.starts() != starts || exists(r.m.adapterDir("m-bad")) {
		t.Fatalf("an adapter the server cannot take restarted it (%d starts) or was kept", r.l.starts()-starts)
	}
	r.running(t, "m-1")

	// The pack refuses it at start: the server comes back with what it served, and the files go.
	if err := os.WriteFile(filepath.Join(r.baseDir(), "refuse-m-2"), nil, 0o600); err != nil {
		t.Fatal(err)
	}
	r.m.Load(r.adapter("m-2"))
	until(t, r.m, "back without m-2", func() bool {
		sets := r.saved()
		return len(sets) == 1 && len(sets[0].Adapters) == 1 && r.l.starts() >= starts+2
	})
	r.running(t, "m-1")
	if exists(r.m.adapterDir("m-2")) {
		t.Fatal("an adapter the server refused was kept")
	}
	if _, _, err := r.chat(context.Background(), "m-1"); err != nil {
		t.Fatalf("m-1 after the failed load: %v", err)
	}

	// The same name with other files is not written over the files the server has open.
	again := r.adapterWith("m-1", `{"peft_type":"LORA","r":16}`)
	starts = r.l.starts()
	r.m.Load(again)
	time.Sleep(500 * time.Millisecond)
	if r.l.starts() != starts {
		t.Fatal("a load of another m-1 restarted the server")
	}
	b, _ := os.ReadFile(filepath.Join(r.m.adapterDir("m-1"), "adapter_config.json"))
	if string(b) != `{"peft_type":"LORA","r":8}` {
		t.Fatalf("the served adapter's files were written over: %s", b)
	}
}

func TestAStartOrLoadOfWhatRunsAlreadyRestartsNothingAndADeleteSentTwiceIsCarriedOutOnce(t *testing.T) {
	r := newServeRig(t)
	r.m.Load(r.adapter("m-1"))
	r.running(t, "m-1")
	starts := r.l.starts()
	if code := r.m.ModelAction("model.start", r.base.RepoID); code != "" {
		t.Fatal(code)
	}
	r.m.Load(r.adapter("m-1"))
	time.Sleep(500 * time.Millisecond)
	if r.l.starts() != starts {
		t.Fatalf("restarted %d times for what ran already", r.l.starts()-starts)
	}
	if code := r.m.ModelAction("model.start", "Qwen/other"); code != CodeNoSuchModel {
		t.Fatalf("a model not here: %q", code)
	}

	r.m.Delete("o-1", "m-1")
	r.m.Delete("o-1", "m-1")
	until(t, r.m, "deleted", func() bool { return !exists(r.m.adapterDir("m-1")) })
	time.Sleep(300 * time.Millisecond)
	n := 0
	for _, rep := range r.w.all() {
		if rep.OrderID == "o-1" && rep.State == protocol.ReportDeleted {
			n++
		}
	}
	if n != 1 {
		t.Fatalf("%d deleted reports for one order", n)
	}
}

func TestAChatNamesItsModelOnce(t *testing.T) {
	for body, ok := range map[string]bool{
		`{"model":"m-1"}`:               true,
		`{"model":"m-1","Model":"m-2"}`: false, // which one the server reads is not ours to guess
		`{"MODEL":"m-1"}`:               false,
		`{"model":""}`:                  false,
		`{"model":7}`:                   false,
		`["model"]`:                     false,
	} {
		if _, got := chatModel(json.RawMessage(body)); got != ok {
			t.Errorf("%s: %v", body, got)
		}
	}
	r := newServeRig(t)
	r.m.Load(r.adapter("m-1"))
	r.running(t, "m-1")
	err := r.m.Chat(context.Background(), json.RawMessage(`{"model":"m-1","Model":"m-9","messages":[]}`), func(string) error { return nil })
	if refusal(err) != "bad_request" {
		t.Fatalf("two model keys: %v", err)
	}
}

func TestStoppingServingWhileTheServerStartsIsNotAFailedLoadAndStartsNothingAgain(t *testing.T) {
	r := newServeRig(t)
	if err := os.WriteFile(filepath.Join(r.baseDir(), "slow-start"), nil, 0o600); err != nil {
		t.Fatal(err)
	}
	r.m.Load(r.adapter("m-1"))
	until(t, r.m, "the server starting", func() bool { return len(r.m.ServeInUse()) == 1 })
	r.m.StopServing() // the machine is leaving
	time.Sleep(2 * time.Second)
	if n := r.l.starts(); n != 1 || len(r.m.ServeInUse()) != 0 {
		t.Fatalf("started %d times; serving %v", n, r.m.ServeInUse())
	}
	if sets := r.saved(); len(sets) != 1 || len(sets[0].Adapters) != 1 {
		t.Fatalf("the load was rolled back as if it failed: %+v", sets)
	}
}

// A pack the signed list no longer names is not kept running: the list is the only remote fix for a pack,
// so a server started with the old one restarts with the list's.
func TestAServerRestartsWithThePackTheListNamesNow(t *testing.T) {
	r := newServeRig(t)
	r.m.Load(r.adapter("m-1"))
	r.running(t, "m-1")
	if got := r.m.ServeInUse(); len(got) != 1 || got[0] != vllmPack {
		t.Fatalf("in use: %v", got)
	}
	fixed := vllmPack + "-fixed"
	r.m.SetRelease(map[string]string{"serve-vllm": fixed}, bucket)
	r.m.ServePolicy()
	until(t, r.m, "the server on the list's pack", func() bool {
		got := r.m.ServeInUse()
		return len(got) == 1 && got[0] == fixed
	})
	r.running(t, "m-1")
	// Once on the list's pack, the next heartbeats restart nothing.
	n := r.l.starts()
	for i := 0; i < 5; i++ {
		r.m.ServePolicy()
	}
	time.Sleep(300 * time.Millisecond)
	if r.l.starts() != n {
		t.Fatalf("restarted again on the same pack: %d starts, want %d", r.l.starts(), n)
	}
}

// pruningServe is the serve launcher with a Prune, so Manager.Prune takes its locks as on a real machine.
type pruningServe struct{ *serveLauncherFake }

func (pruningServe) Prune(context.Context, map[string]bool) []string { return nil }

// The heartbeat's policy and a list's prune run at once on a real machine, each taking the serve lock and the
// release lock: neither may hold one while it waits for the other, or both hang and the machine goes silent.
func TestThePolicyAndAPruneNeverWaitOnEachOther(t *testing.T) {
	r := newServeRig(t)
	r.m.Launcher = pruningServe{r.l}
	r.m.Standing = func() string { return "" }
	r.m.Load(r.adapter("m-1"))
	r.running(t, "m-1")
	done := make(chan struct{})
	go func() {
		defer close(done)
		stop := time.Now().Add(time.Second)
		var wg sync.WaitGroup
		wg.Add(2)
		go func() {
			defer wg.Done()
			for time.Now().Before(stop) {
				r.m.ServePolicy()
			}
		}()
		go func() {
			defer wg.Done()
			for time.Now().Before(stop) {
				r.m.Prune(context.Background(), nil)
			}
		}()
		wg.Wait()
	}()
	select {
	case <-done:
	case <-time.After(10 * time.Second):
		t.Fatal("the policy and a prune hung on each other's locks")
	}
}

// A list that no longer lets this program take work (update_needed, expired) stops the server and refuses
// chats; allowed again, it starts by itself.
func TestAProgramTheListNoLongerAllowsServesNothing(t *testing.T) {
	r := newServeRig(t)
	var standing atomic.Value
	standing.Store("")
	r.m.Standing = func() string { return standing.Load().(string) }
	r.m.Load(r.adapter("m-1"))
	r.running(t, "m-1")
	standing.Store("update_needed")
	r.m.ServePolicy()
	until(t, r.m, "the server stopped", func() bool { return len(r.m.ServeInUse()) == 0 })
	// Refused at once, not after ChatWait (10 minutes on a machine).
	at := time.Now()
	if _, _, err := r.chat(context.Background(), "m-1"); refusal(err) != "not_serving" || time.Since(at) > time.Second {
		t.Fatalf("a chat while barred: %v after %s", err, time.Since(at))
	}
	if code := r.m.ModelAction("model.start", r.base.RepoID); code != "update_needed" {
		t.Fatalf("model.start while barred: %q", code)
	}
	// A crash's restart that wakes while barred starts nothing, and leaves the restart to the policy.
	s := r.m.sv()
	s.mu.Lock()
	s.servers[r.base.RepoID].crashes = 1
	s.mu.Unlock()
	s.opMu.Lock()
	r.m.reconcile(r.base.RepoID)
	s.opMu.Unlock()
	standing.Store("")
	r.m.ServePolicy()
	r.running(t, "m-1")
}
