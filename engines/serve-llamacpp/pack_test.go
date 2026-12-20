package main

import (
	"bufio"
	"bytes"
	"context"
	"encoding/json"
	"net"
	"net/http"
	"os"
	"os/exec"
	"path/filepath"
	"runtime"
	"strings"
	"testing"
	"time"

	"github.com/ligaxai/ligax-node/engine"
	"github.com/ligaxai/ligax-node/engine/conformance"
)

var packBin, llamaBin string

func TestMain(m *testing.M) {
	dir, err := os.MkdirTemp("", "serve-llamacpp-")
	if err != nil {
		panic(err)
	}
	ext := ""
	if runtime.GOOS == "windows" {
		ext = ".exe"
	}
	packBin = filepath.Join(dir, "serve-llamacpp"+ext)
	llamaBin = filepath.Join(dir, "fakellama"+ext)
	for out, pkg := range map[string]string{packBin: ".", llamaBin: "./internal/fakellama"} {
		if b, err := exec.Command("go", "build", "-o", out, pkg).CombinedOutput(); err != nil {
			panic(string(b))
		}
	}
	code := m.Run()
	_ = os.RemoveAll(dir)
	os.Exit(code)
}

func pack(fault string) engine.Pack {
	return engine.Pack{Command: []string{packBin}, Grace: 30 * time.Second,
		Env: append(engine.SafeEnv(), "SERVE_LLAMACPP_SERVER="+llamaBin, "FAKELLAMA_FAULT="+fault)}
}

func baseFile(t *testing.T) string {
	t.Helper()
	p := filepath.Join(t.TempDir(), "qwen3-0.6b-q4_k_m.gguf")
	if err := os.WriteFile(p, []byte("GGUF"), 0o644); err != nil {
		t.Fatal(err)
	}
	return p
}

// The pack passes lane 1's conformance checks (engine/SPEC.md): describe, selftest, serve with a
// streamed chat, privacy of its output and log, and stop within the grace.
func TestConformance(t *testing.T) {
	r := conformance.Verify(context.Background(), conformance.Options{
		Pack:       pack(""),
		Base:       conformance.Base{RepoID: "Qwen/Qwen3-0.6B", Revision: "r", Path: baseFile(t), ParamsB: 0.6},
		Timeout:    2 * time.Minute,
		StopWithin: 30 * time.Second,
		WorkDir:    t.TempDir(),
	})
	if f := r.Failed(); len(f) > 0 {
		t.Fatalf("failed: %+v", f)
	}
	if len(r) < 3 {
		t.Fatalf("ran only %d checks: %+v", len(r), r)
	}
}

func freeTestPort(t *testing.T) int {
	l, err := net.Listen("tcp", "127.0.0.1:0")
	if err != nil {
		t.Fatal(err)
	}
	defer l.Close()
	return l.Addr().(*net.TCPAddr).Port
}

func adapterDir(t *testing.T) string {
	d := t.TempDir()
	if err := os.WriteFile(filepath.Join(d, "adapter.gguf"), []byte("GGUF"), 0o644); err != nil {
		t.Fatal(err)
	}
	return d
}

// running starts `serve` and waits for ready.
func running(t *testing.T, fault string, req map[string]any) (*engine.Run, int) {
	t.Helper()
	run, err := pack(fault).Start(context.Background(), "serve", req)
	if err != nil {
		t.Fatal(err)
	}
	for e := range run.Events() {
		if e.T == engine.EvReady {
			return run, e.Port
		}
		if e.T == engine.EvError {
			t.Fatalf("serve failed: %s %s", e.Code, string(e.Raw))
		}
	}
	t.Fatal("serve never said ready")
	return nil, 0
}

func chat(t *testing.T, port int, model string) (int, string) {
	t.Helper()
	body, _ := json.Marshal(map[string]any{"model": model, "stream": true,
		"messages": []map[string]string{{"role": "user", "content": "hi"}}})
	res, err := http.Post("http://127.0.0.1:"+itoa(port)+"/v1/chat/completions", "application/json", bytes.NewReader(body))
	if err != nil {
		t.Fatal(err)
	}
	defer res.Body.Close()
	var words strings.Builder
	sc := bufio.NewScanner(res.Body)
	for sc.Scan() {
		data, ok := strings.CutPrefix(sc.Text(), "data: ")
		if !ok || data == "[DONE]" {
			continue
		}
		var c struct {
			Choices []struct {
				Delta struct{ Content string } `json:"delta"`
			} `json:"choices"`
		}
		_ = json.Unmarshal([]byte(data), &c)
		for _, ch := range c.Choices {
			words.WriteString(ch.Delta.Content)
		}
	}
	return res.StatusCode, words.String()
}

func itoa(n int) string { b, _ := json.Marshal(n); return string(b) }

// Each chat reaches exactly the fine-tuned model it named; nothing else of llama-server's is reachable.
func TestRouting(t *testing.T) {
	port := freeTestPort(t)
	run, _ := running(t, "", map[string]any{"v": 1, "port": port, "memory_cap_bytes": 1 << 30,
		"base": map[string]any{"repo_id": "Qwen/Qwen3-1.7B", "path": baseFile(t)},
		"adapters": []any{
			map[string]any{"name": "ft-aaa", "format": "gguf-lora", "dir": adapterDir(t)},
			map[string]any{"name": "ft-bbb", "format": "gguf-lora", "dir": adapterDir(t)},
		}})
	defer run.Stop()

	for model, want := range map[string]string{"ft-aaa": "adapter 0 says hi", "ft-bbb": "adapter 1 says hi",
		"Qwen/Qwen3-1.7B": "base says hi"} {
		if code, got := chat(t, port, model); code != 200 || got != want {
			t.Fatalf("%s: %d %q, want %q", model, code, got, want)
		}
	}
	if code, _ := chat(t, port, "ft-ccc"); code != http.StatusNotFound {
		t.Fatalf("an unknown model must be 404, got %d", code)
	}
	for _, path := range []string{"/lora-adapters", "/tokenize", "/health", "/slots"} {
		res, err := http.Post("http://127.0.0.1:"+itoa(port)+path, "application/json", strings.NewReader(`{}`))
		if err != nil {
			t.Fatal(err)
		}
		res.Body.Close()
		if res.StatusCode != http.StatusNotFound && res.StatusCode != http.StatusMethodNotAllowed {
			t.Fatalf("%s must not be reachable, got %d", path, res.StatusCode)
		}
	}
}

// A stop lets a running answer finish before the pack ends (SPEC "serve").
func TestStopDrains(t *testing.T) {
	port := freeTestPort(t)
	run, _ := running(t, "slow_answer", map[string]any{"v": 1, "port": port,
		"base": map[string]any{"repo_id": "b", "path": baseFile(t)}})
	got := make(chan string, 1)
	go func() { _, words := chat(t, port, "b"); got <- words }()
	time.Sleep(500 * time.Millisecond)
	run.Stop()
	select {
	case w := <-got:
		if w != "base says hi" {
			t.Fatalf("the running answer was cut: %q", w)
		}
	case <-time.After(20 * time.Second):
		t.Fatal("the answer never finished")
	}
	for range run.Events() {
	}
	if f := run.Final(); f.T == engine.EvError {
		t.Fatalf("a clean stop ends with no error, got %s", f.Code)
	}
}

func finalOf(t *testing.T, verb string, fault string, req map[string]any) engine.Event {
	t.Helper()
	run, err := pack(fault).Start(context.Background(), verb, req)
	if err != nil {
		t.Fatal(err)
	}
	for range run.Events() {
	}
	return run.Final()
}

func TestStartFailures(t *testing.T) {
	base := baseFile(t)
	f := finalOf(t, "serve", "dies_loading", map[string]any{"v": 1, "port": freeTestPort(t),
		"base": map[string]any{"repo_id": "b", "path": base}})
	if f.T != engine.EvError || f.Code != "failed" || !strings.Contains(string(f.Raw), "unknown model architecture") {
		t.Fatalf("a load failure says why: %s", string(f.Raw))
	}
	f = finalOf(t, "serve", "", map[string]any{"v": 1, "port": freeTestPort(t), "memory_cap_bytes": 2,
		"base": map[string]any{"repo_id": "b", "path": base}})
	if f.Code != "out_of_memory" {
		t.Fatalf("a base over the cap is out_of_memory: %s", string(f.Raw))
	}
	f = finalOf(t, "serve", "", map[string]any{"v": 1, "port": freeTestPort(t),
		"base": map[string]any{"repo_id": "b", "path": filepath.Join(t.TempDir(), "none.gguf")}})
	if f.Code != "base_missing" {
		t.Fatalf("no base file is base_missing: %s", string(f.Raw))
	}
}

func TestSelftest(t *testing.T) {
	small, big := baseFile(t), baseFile(t)
	if err := os.WriteFile(big, bytes.Repeat([]byte("x"), 4096), 0o644); err != nil {
		t.Fatal(err)
	}
	f := finalOf(t, "selftest", "", map[string]any{"v": 1, "agent_message_tokens": 3000, "memory_cap_bytes": 1024,
		"bases": []any{
			map[string]any{"repo_id": "big", "path": big, "params_b": 8},
			map[string]any{"repo_id": "small", "path": small, "params_b": 0.6},
		}})
	var res struct {
		Proved      []string `json:"proved"`
		RunUpToB    *float64 `json:"run_up_to_b"`
		TrainUpToB  *float64 `json:"train_up_to_b"`
		FirstWordMS *int     `json:"first_word_ms"`
	}
	_ = json.Unmarshal(f.Raw, &res)
	if f.T != engine.EvResult || len(res.Proved) != 1 || res.Proved[0] != "run" || res.RunUpToB == nil ||
		*res.RunUpToB != 0.6 || res.TrainUpToB != nil || res.FirstWordMS == nil {
		t.Fatalf("it proves running the 0.6B only (8B is over the cap): %s", string(f.Raw))
	}

	f = finalOf(t, "selftest", "", map[string]any{"v": 1, "memory_cap_bytes": 1,
		"bases": []any{map[string]any{"repo_id": "big", "path": big, "params_b": 8}}})
	if f.Code != "selftest_failed" || !strings.Contains(string(f.Raw), `"reason":"low_memory"`) {
		t.Fatalf("nothing fits: low_memory, got %s", string(f.Raw))
	}
}

// Only the program may call the proxy: a web page's request (any Origin) or a rebound name (a Host
// that is not loopback and this port) is refused before anything reaches llama-server.
func TestRefusesBrowsers(t *testing.T) {
	port := freeTestPort(t)
	run, _ := running(t, "", map[string]any{"v": 1, "port": port,
		"base": map[string]any{"repo_id": "b", "path": baseFile(t)}})
	defer run.Stop()
	body := `{"model":"b","messages":[{"role":"user","content":"hi"}]}`
	for name, set := range map[string]func(*http.Request){
		"origin": func(r *http.Request) { r.Header.Set("Origin", "https://example.com") },
		"host":   func(r *http.Request) { r.Host = "attacker.example:" + itoa(port) },
	} {
		req, _ := http.NewRequest(http.MethodPost, "http://127.0.0.1:"+itoa(port)+"/v1/chat/completions", strings.NewReader(body))
		set(req)
		res, err := http.DefaultClient.Do(req)
		if err != nil {
			t.Fatal(err)
		}
		res.Body.Close()
		if res.StatusCode != http.StatusForbidden {
			t.Fatalf("%s: got %d, want 403", name, res.StatusCode)
		}
	}
	if code, _ := chat(t, port, "b"); code != 200 {
		t.Fatalf("the program's own call must still work, got %d", code)
	}
}

// As pack-exec starts it on a Mac: llama-server on the Unix socket it names, and the pack answering on the
// 127.0.0.1 socket it opened and passed down (engine/SPEC.md, "serve"); a passed socket on another address
// is refused, never served.
func TestAPackServesOnTheSocketsPackExecGives(t *testing.T) {
	if runtime.GOOS == "windows" {
		// Windows cannot hand a socket down by number, and a Windows pack is not sandboxed yet (R6a.7): it
		// still binds its own port. Passing it down there is the later step SECURITY.md names.
		t.Skip("sockets are passed down only on Unix")
	}
	sockDir, err := os.MkdirTemp("", "lx") // short: a Unix socket's path has a small limit
	if err != nil {
		t.Fatal(err)
	}
	defer os.RemoveAll(sockDir)
	sock := filepath.Join(sockDir, "inner.sock")
	start := func(addr string) (*exec.Cmd, *bufio.Reader, int) {
		ln, err := net.Listen("tcp", addr)
		if err != nil {
			t.Fatal(err)
		}
		f, _ := ln.(*net.TCPListener).File()
		ln.Close()
		defer f.Close()
		port := portOf(t, f)
		cmd := exec.Command(packBin, "serve")
		cmd.Env = append(engine.SafeEnv(), "SERVE_LLAMACPP_SERVER="+llamaBin, "LIGAX_LISTEN_FD=3", "LIGAX_INNER_SOCKET="+sock)
		cmd.ExtraFiles = []*os.File{f}
		in, _ := cmd.StdinPipe()
		out, _ := cmd.StdoutPipe()
		if err := cmd.Start(); err != nil {
			t.Fatal(err)
		}
		req, _ := json.Marshal(map[string]any{"v": 1, "port": port, "memory_cap_bytes": 1 << 30,
			"base": map[string]any{"repo_id": "Qwen/Qwen3-1.7B", "path": baseFile(t)}})
		in.Write(append(req, '\n'))
		t.Cleanup(func() { in.Close(); cmd.Process.Kill(); cmd.Wait() })
		return cmd, bufio.NewReader(out), port
	}
	_, out, port := start("127.0.0.1:0")
	line, _ := out.ReadString('\n')
	if !strings.Contains(line, `"ready"`) {
		t.Fatalf("not ready: %s", line)
	}
	if code, got := chat(t, port, "Qwen/Qwen3-1.7B"); code != 200 || got != "base says hi" {
		t.Fatalf("%d %q", code, got)
	}
	if fi, err := os.Stat(sock); err != nil || fi.Mode()&os.ModeSocket == 0 {
		t.Fatalf("llama-server is not on the Unix socket: %v", err)
	}
	// A socket open on every address is not the one the request names: refused.
	_, out, _ = start("0.0.0.0:0")
	line, _ = out.ReadString('\n')
	if !strings.Contains(line, `"error"`) || !strings.Contains(line, "is not 127.0.0.1") {
		t.Fatalf("a socket on every address was used: %s", line)
	}
}

func portOf(t *testing.T, f *os.File) int {
	t.Helper()
	ln, err := net.FileListener(f)
	if err != nil {
		t.Fatal(err)
	}
	defer ln.Close()
	return ln.Addr().(*net.TCPAddr).Port
}
