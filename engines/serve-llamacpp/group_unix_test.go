//go:build !windows

package main

import (
	"bufio"
	"encoding/json"
	"errors"
	"os"
	"os/exec"
	"path/filepath"
	"strconv"
	"syscall"
	"testing"
	"time"

	"github.com/ligaxai/ligax-node/engine"
)

// The program ends a pack by killing its process group (engine/SPEC.md rule 6). llama-server must be
// in that group, so a pack killed mid-stop, or crashed, never leaves the model loaded.
func TestGroupKillEndsLlamaServer(t *testing.T) {
	pidFile := filepath.Join(t.TempDir(), "llama.pid")
	cmd := exec.Command(packBin, "serve")
	cmd.Env = append(engine.SafeEnv(), "SERVE_LLAMACPP_SERVER="+llamaBin, "FAKELLAMA_PIDFILE="+pidFile)
	cmd.SysProcAttr = &syscall.SysProcAttr{Setpgid: true} // as the program starts a pack
	stdin, _ := cmd.StdinPipe()
	stdout, _ := cmd.StdoutPipe()
	if err := cmd.Start(); err != nil {
		t.Fatal(err)
	}
	req, _ := json.Marshal(map[string]any{"v": 1, "port": freeTestPort(t), "base": map[string]any{"repo_id": "b", "path": baseFile(t)}})
	_, _ = stdin.Write(append(req, '\n'))
	sc := bufio.NewScanner(stdout)
	for sc.Scan() {
		var e struct{ T string }
		_ = json.Unmarshal(sc.Bytes(), &e)
		if e.T == "ready" {
			break
		}
	}
	b, err := os.ReadFile(pidFile)
	if err != nil {
		t.Fatal(err)
	}
	llamaPid, _ := strconv.Atoi(string(b))

	_ = syscall.Kill(-cmd.Process.Pid, syscall.SIGKILL)
	_ = cmd.Wait()
	for i := 0; i < 100; i++ {
		if err := syscall.Kill(llamaPid, 0); errors.Is(err, syscall.ESRCH) {
			return
		}
		time.Sleep(100 * time.Millisecond)
	}
	_ = syscall.Kill(llamaPid, syscall.SIGKILL)
	t.Fatal("llama-server outlived its pack")
}
