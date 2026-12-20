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
	probe := func(listen bool) string {
		args := []string{"pack-exec", packs, "ligax-run-1", "--read", data, "--write", out}
		if listen {
			args = append(args, "--listen")
		}
		args = append(args, "--", os.Args[0], "sandbox-probe", filepath.Join(state, "machine.key"),
			filepath.Join(home, "planted"), out, filepath.Join(data, "dataset.jsonl"), ln.Addr().String())
		cmd := exec.Command(os.Args[0], args...)
		cmd.Env = append(os.Environ(), "HOME="+home)
		b, err := cmd.CombinedOutput()
		if err != nil {
			t.Fatalf("%v: %s", err, b)
		}
		return string(b)
	}
	got := probe(false)
	for _, want := range []string{"read-key=denied", "write-home=denied", "write-out=ok", "read-data=ok",
		"network=denied", "write-tmp=ok", "listen=denied"} {
		if !strings.Contains(got, want) {
			t.Errorf("trainer: want %s in:\n%s", want, got)
		}
	}
	// A model server may listen on the loopback, and still reach nothing.
	got = probe(true)
	for _, want := range []string{"listen=ok", "network=denied", "read-key=denied"} {
		if !strings.Contains(got, want) {
			t.Errorf("server: want %s in:\n%s", want, got)
		}
	}
	if _, err := os.Stat(filepath.Join(home, "planted")); err == nil {
		t.Error("the pack wrote into the home folder")
	}
}
