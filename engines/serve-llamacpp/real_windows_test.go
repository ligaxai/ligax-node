package main

import (
	"context"
	"os"
	"testing"
	"time"

	"github.com/ligaxai/ligax-node/engine"
	"github.com/ligaxai/ligax-node/internal/runs"
)

// On Windows the program opens the pack's 127.0.0.1 port and hands it down, and llama-server listens on a
// Unix socket (Windows 10 1803 and later have them), so no TCP port of the pack's own is open on any
// address. A real llama-server must bind that socket, answer, and pass the loopback check.
func TestRealServeOnTheSocketsTheProgramGives(t *testing.T) {
	f := realOrSkip(t)
	state, err := os.MkdirTemp("", "lx") // short: a Unix socket's path has a small limit
	if err != nil {
		t.Fatal(err)
	}
	defer os.RemoveAll(state)
	native := runs.NewNative(state)
	if err := os.Mkdir(native.Dir, 0o700); err != nil {
		t.Fatal(err)
	}
	sock, err := native.InnerSocket("ligax-run-serve")
	if err != nil {
		t.Fatal(err)
	}
	port := freeTestPort(t)
	lf, err := runs.OpenServePort(port)
	if err != nil {
		t.Fatal(err)
	}
	// As the program starts it: in its own Job Object, inheriting the socket (engine.Pack.Listener).
	p := engine.Pack{Command: []string{packBin}, Grace: 30 * time.Second, Listener: lf,
		Env: append(engine.SafeEnv(), "SERVE_LLAMACPP_SERVER="+f.server, "LIGAX_INNER_SOCKET="+sock)}
	run, err := p.Start(context.Background(), "serve", map[string]any{"v": 1, "port": port,
		"base": map[string]any{"repo_id": "ggml-org-dev/stories15M_MOE", "path": f.base}})
	if err != nil {
		t.Fatal(err)
	}
	defer run.Stop()
	for e := range run.Events() {
		if e.T == engine.EvReady {
			break
		}
		if e.T == engine.EvError {
			t.Fatalf("serve failed: %s\n%s", string(e.Raw), run.Log())
		}
	}
	if fi, err := os.Stat(sock); err != nil || fi.Mode()&os.ModeSocket == 0 {
		t.Fatalf("llama-server is not on the Unix socket: %v", err)
	}
	if err := runs.CheckListening(run.Pid(), port); err != nil {
		t.Fatalf("the loopback check: %v", err)
	}
	if code, got := greedy(t, port, "ggml-org-dev/stories15M_MOE"); code != 200 || got == "" {
		t.Fatalf("%d %q\n%s", code, got, run.Log())
	}
}
