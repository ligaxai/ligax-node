package main

import (
	"context"
	"os"
	"os/exec"
	"path/filepath"
	"strconv"
	"testing"
	"time"

	"github.com/ligaxai/ligax-node/engine"
	"github.com/ligaxai/ligax-node/internal/runs"
)

// On a Mac the program serves through `ligax-node pack-exec --serve --inner`, in the pack sandbox: no system
// service but Metal's compiler, no network but its two ports. A real llama-server must load, answer, and pass
// the program's loopback check (runs.CheckListening) from inside it.
func TestRealServeInItsMacSandbox(t *testing.T) {
	f := realOrSkip(t)
	node := filepath.Join(t.TempDir(), "ligax-node")
	if b, err := exec.Command("go", "build", "-o", node, "../../cmd/ligax-node").CombinedOutput(); err != nil {
		t.Fatalf("%v: %s", err, b)
	}
	state := t.TempDir()
	packs := filepath.Join(state, "packs")
	if err := os.Mkdir(packs, 0o700); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(state, "machine.key"), nil, 0o600); err != nil {
		t.Fatal(err)
	}
	port, inner := freeTestPort(t), freeTestPort(t)
	for inner == port {
		inner = freeTestPort(t)
	}
	cmd := []string{node, "pack-exec", packs, "ligax-run-serve", "--serve", strconv.Itoa(port),
		"--inner", strconv.Itoa(inner)}
	// The pack, llama.cpp and the model sit outside the temp folder on a CI machine: named, so it may read them.
	for _, p := range []string{packBin, f.server, f.base} {
		cmd = append(cmd, "--read", filepath.Dir(p))
	}
	cmd = append(cmd, "--", packBin)
	p := engine.Pack{Command: cmd, Grace: 30 * time.Second, Env: append(engine.SafeEnv(), "SERVE_LLAMACPP_SERVER="+f.server)}
	run, err := p.Start(context.Background(), "serve", map[string]any{"v": 1, "port": port, "inner_port": inner,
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
			t.Fatalf("serve failed in its sandbox: %s\n%s", string(e.Raw), run.Log())
		}
	}
	if err := runs.CheckListening(run.Pid(), runs.Ports{Front: port, Inner: inner}); err != nil {
		t.Fatalf("the loopback check: %v", err)
	}
	if code, got := greedy(t, port, "ggml-org-dev/stories15M_MOE"); code != 200 || got == "" {
		t.Fatalf("%d %q\n%s", code, got, run.Log())
	}
}
