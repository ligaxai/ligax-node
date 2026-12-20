package runs

import (
	"net"
	"os"
	"os/exec"
	"path/filepath"
	"strconv"
	"strings"
	"testing"
	"time"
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
	// The Python probes need the system's Python (the command line tools); where it is missing they say
	// denied whatever the sandbox does, so they prove nothing and are not asked for.
	if exec.Command("/usr/bin/python3", "-I", "-c", "1").Run() != nil {
		t.Log("no system Python: the LaunchServices and service probes were not run")
		return
	}
	for _, want := range []string{"lsopen-api=denied", "svc-nsurlsessiond=denied"} {
		if !strings.Contains(got, want) {
			t.Errorf("want %s in:\n%s", want, got)
		}
	}
}

// On a Mac a pack is never started outside its sandbox: with no path to this program to start it through,
// there is no command.
func TestAMacPackIsNotStartedWhenTheProgramCannotBeFound(t *testing.T) {
	n := &Native{Dir: t.TempDir(), Exe: "", Target: "darwin-arm64", confined: true}
	if _, err := n.Command("train-mlx-0.1.0.tar.gz@sha256:"+strings.Repeat("0", 64), "ligax-run-1", nil); err == nil {
		t.Fatal("a command came back with no way to sandbox it")
	}
}

// A serving pack binds nothing: it answers on the 127.0.0.1 socket pack-exec opened for it and runs its
// server on the one Unix socket it was given; no TCP bind on any address, no other socket, no other program.
func TestAMacServingPackBindsNothing(t *testing.T) {
	packs := stateWithPacks(t)
	other := listenOn(t, "127.0.0.1:0")
	ln, err := net.Listen("tcp", "127.0.0.1:0")
	if err != nil {
		t.Fatal(err)
	}
	port := ln.Addr().(*net.TCPAddr).Port
	ln.Close()
	it := strconv.Itoa
	got := make(chan string, 1)
	go func() {
		for i := 0; i < 200; i++ {
			if c, err := net.Dial("tcp", "127.0.0.1:"+it(port)); err == nil {
				b := make([]byte, 2)
				n, _ := c.Read(b)
				c.Close()
				got <- string(b[:n])
				return
			}
			time.Sleep(25 * time.Millisecond)
		}
		got <- ""
	}()
	cmd := exec.Command(os.Args[0], "pack-exec", packs, "ligax-run-1", "--serve", it(port), "--inner",
		"--", os.Args[0], "serving-probe", it(port), "127.0.0.1:"+it(other))
	b, err := cmd.CombinedOutput()
	if err != nil {
		t.Fatalf("%v: %s", err, b)
	}
	for _, want := range []string{"bind-every-address=denied", "bind-ipv6=denied", "bind-loopback=denied",
		"bind-inner=ok", "bind-other-socket=denied", "connect-inner=ok", "connect-other=denied", "passed=ok",
		"accepted=ok"} {
		if !strings.Contains(string(b), want) {
			t.Errorf("want %s in:\n%s", want, b)
		}
	}
	if g := <-got; g != "hi" {
		t.Errorf("the client got %q through the passed socket", g)
	}
}

// A pack sits inside the program's state folder, which is closed to it, and may still find its own folder:
// a launcher script's `cd "$(dirname "$0")"` (train-mlx's) looks up every folder above. Found live on dev, where
// the train-mlx self-test ended at once; the folders above may be looked up, never listed.
func TestAMacPackFindsItsOwnFolderInsideTheClosedState(t *testing.T) {
	packs := stateWithPacks(t)
	state := filepath.Dir(packs)
	dir := filepath.Join(packs, "abc123", "train-x")
	if err := os.MkdirAll(dir, 0o700); err != nil {
		t.Fatal(err)
	}
	script := filepath.Join(dir, "train-x")
	body := "#!/bin/sh\nhere=$(cd \"$(dirname \"$0\")\" && pwd) && echo cd=ok\n" +
		"ls \"$1\" >/dev/null 2>&1 && echo list-state=ok || echo list-state=denied\n" +
		"ls \"$2\" >/dev/null 2>&1 && echo list-packs=ok || echo list-packs=denied\n" +
		"stat \"$1/sibling.json\" >/dev/null 2>&1 && echo stat-sibling=ok || echo stat-sibling=denied\n"
	if err := os.WriteFile(script, []byte(body), 0o700); err != nil {
		t.Fatal(err)
	}
	// A file beside the packs: looking up the folders above must not open their entries' metadata (`subpath`
	// in place of `literal` would, and the list checks alone would not see it).
	if err := os.WriteFile(filepath.Join(state, "sibling.json"), []byte("{}"), 0o600); err != nil {
		t.Fatal(err)
	}
	b, err := exec.Command(os.Args[0], "pack-exec", packs, "ligax-run-1", "--read", filepath.Join(packs, "abc123"),
		"--", script, state, packs).CombinedOutput()
	if err != nil {
		t.Fatalf("%v: %s", err, b)
	}
	for _, want := range []string{"cd=ok", "list-state=denied", "list-packs=denied", "stat-sibling=denied"} {
		if !strings.Contains(string(b), want) {
			t.Errorf("want %s in:\n%s", want, b)
		}
	}
}
