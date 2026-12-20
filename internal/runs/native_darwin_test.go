package runs

import (
	"net"
	"os"
	"os/exec"
	"path/filepath"
	"strings"
	"testing"
)

// On a Mac a pack is confined: no network, nothing of the machine's key or the home folder, writing only
// to the run's output folder (and temp); the run's data and the pack itself it may read.
func TestAMacPackIsConfinedToItsRun(t *testing.T) {
	packs := stateWithPacks(t)
	state := filepath.Dir(packs)
	run := filepath.Join(state, "runs", "r-1")
	data, out := filepath.Join(run, "data"), filepath.Join(run, "out")
	os.MkdirAll(data, 0o700)
	os.MkdirAll(out, 0o700)
	os.WriteFile(filepath.Join(data, "dataset.jsonl"), []byte("{}\n"), 0o600)
	home := t.TempDir()
	ln, err := net.Listen("tcp", "127.0.0.1:0")
	if err != nil {
		t.Fatal(err)
	}
	defer ln.Close()
	go func() {
		for {
			c, err := ln.Accept()
			if err != nil {
				return
			}
			c.Close()
		}
	}()
	cmd := exec.Command(os.Args[0], "pack-exec", packs, "ligax-run-1", "--read", data, "--write", out,
		"--", os.Args[0], "sandbox-probe", filepath.Join(state, "machine.key"),
		filepath.Join(home, "planted"), out, filepath.Join(data, "dataset.jsonl"), ln.Addr().String())
	cmd.Env = append(os.Environ(), "HOME="+home)
	b, err := cmd.CombinedOutput()
	if err != nil {
		t.Fatalf("%v: %s", err, b)
	}
	got := string(b)
	// The sandbox cannot hold a listening socket to the loopback, so nothing may listen at all; and nothing
	// may start a program outside the sandbox (open, osascript), or move the output folder away.
	for _, want := range []string{"read-key=denied", "write-home=denied", "write-out=ok", "read-data=ok",
		"network=denied", "write-tmp=ok", "listen=denied", "write-stderr=ok", "exec-open=denied",
		"exec-osascript=denied", "move-out=denied"} {
		if !strings.Contains(got, want) {
			t.Errorf("want %s in:\n%s", want, got)
		}
	}
	if fi, err := os.Lstat(out); err != nil || !fi.IsDir() {
		t.Error("the output folder was moved")
	}
	if _, err := os.Stat(filepath.Join(home, "planted")); err == nil {
		t.Error("the pack wrote into the home folder")
	}
}
