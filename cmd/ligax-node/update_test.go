package main

import (
	"context"
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"errors"
	"io"
	"log/slog"
	"os"
	"os/exec"
	"path/filepath"
	"runtime"
	"strings"
	"testing"
	"time"

	"github.com/ligaxai/ligax-node/internal/agent"
	"github.com/ligaxai/ligax-node/internal/release"
	"github.com/ligaxai/ligax-node/internal/runs"
	"github.com/ligaxai/ligax-node/internal/update"
)

// The installed program really execs the build an update left, with the launcher's word in its environment
// and the same arguments. The kept "build" is a script that says what it was given, so the test sees which
// program ran.
func TestTheInstalledProgramExecsTheKeptBuild(t *testing.T) {
	if runtime.GOOS == "windows" || testing.Short() {
		t.Skip("no exec on Windows; builds the program")
	}
	tmp := t.TempDir()
	old := filepath.Join(tmp, "ligax-node")
	build := exec.Command("go", "build", "-o", old, "-ldflags", "-X main.version=1.3.2", ".")
	if out, err := build.CombinedOutput(); err != nil {
		t.Fatalf("%v: %s", err, out)
	}
	dir := filepath.Join(tmp, "state")
	script := "#!/bin/sh\necho \"launched $LIGAX_NODE_LAUNCHED $LIGAX_NODE_LAUNCHER $*\"\n"
	path := update.ProgramPath(dir, "1.4.0")
	os.MkdirAll(filepath.Dir(path), 0o700)
	os.WriteFile(path, []byte(script), 0o755)
	sum := sha256.Sum256([]byte(script))
	cur, _ := json.Marshal(update.Current{Version: "1.4.0", SHA256: hex.EncodeToString(sum[:])})
	os.WriteFile(filepath.Join(dir, update.CurrentFile), cur, 0o600)

	// Every run is pointed at the test's own folders: never at this machine's real state folder, where a
	// joined machine's program would start for real.
	run := func() ([]byte, error) {
		ctx, cancel := context.WithTimeout(context.Background(), 30*time.Second)
		defer cancel()
		cmd := exec.CommandContext(ctx, old, "run")
		cmd.Env = append(os.Environ(), "LIGAX_NODE_STATE="+dir, "HOME="+tmp, "XDG_STATE_HOME="+tmp)
		return cmd.CombinedOutput()
	}
	// A person asking the installed program its version hears which build runs; the first line keeps the
	// shape an update's check reads.
	vcmd := exec.Command(old, "version")
	vcmd.Env = append(os.Environ(), "LIGAX_NODE_STATE="+dir, "HOME="+tmp, "XDG_STATE_HOME="+tmp)
	if v, _ := vcmd.Output(); string(v) != "ligax-node 1.3.2\ninstalled 1.3.2, running 1.4.0 (updated by LigaX)\n" {
		t.Fatalf("version: %q", v)
	}
	out, err := run()
	if err != nil {
		t.Fatalf("%v: %s", err, out)
	}
	self, _ := filepath.EvalSymlinks(old)
	if !strings.Contains(string(out), "launched 1 "+self+" run") {
		t.Fatalf("output: %s", out)
	}

	// A kept build changed on disk is never started: the installed program runs itself, and goes back.
	os.WriteFile(path, []byte(script+"# changed\n"), 0o755)
	out, _ = run()
	if strings.Contains(string(out), "launched") || !strings.Contains(string(out), "going back") {
		t.Fatalf("output: %s", out)
	}
	if _, err := os.Stat(filepath.Join(dir, update.CurrentFile)); err == nil {
		t.Fatal("program-current kept")
	}
}

// While an update waits for its health check, pruning keeps the packs the build it came from ran, so a
// machine that goes back still has them; once healthy, they go with the next prune.
func TestPruningKeepsTheOldBuildsPacksUntilTheUpdateIsHealthy(t *testing.T) {
	dir := t.TempDir()
	native := runs.NewNative(dir)
	os.MkdirAll(native.Dir, 0o700)
	kept := "train-mlx-0.3.0-darwin-arm64-metal.tar.gz"
	other := "train-mlx-0.2.0-darwin-arm64-metal.tar.gz"
	for _, name := range []string{kept, other} {
		os.WriteFile(filepath.Join(native.Dir, name), []byte(name), 0o600)
	}
	mgr := &runs.Manager{Dir: dir, Launcher: native, Log: slog.New(slog.NewTextHandler(io.Discard, nil))}
	h := &release.Holder{Dir: dir}
	upd := &update.Updater{Dir: dir, Version: "1.4.0"}
	pending, _ := json.Marshal(update.Pending{OrderID: "o-1", From: "1.3.2", To: "1.4.0",
		KeepPacks: []string{kept + "@sha256:" + strings.Repeat("c", 64)}})
	os.WriteFile(filepath.Join(dir, update.PendingFile), pending, 0o600)
	wireRelease(context.Background(), h, nil, mgr, upd, slog.New(slog.NewTextHandler(io.Discard, nil)))
	l, err := release.Parse([]byte(`{"format":1,"serial":7,"issued_at":"2027-01-11T09:00:00Z",
 "expires_at":"2027-02-10T09:00:00Z","programs":[{"version":"1.4.0","target":"linux-amd64",
 "archive":"ligax-node-1.4.0-linux-amd64.tar.gz","sha256":"` + strings.Repeat("a", 64) + `","size":1}],
 "supported":["1.4.0"],"packs":[],"storage":[]}`))
	if err != nil {
		t.Fatal(err)
	}
	gone := func(name string) bool {
		_, err := os.Stat(filepath.Join(native.Dir, name))
		return err != nil
	}
	waitFor := func(name string) {
		for i := 0; i < 500 && !gone(name); i++ {
			time.Sleep(10 * time.Millisecond)
		}
	}
	h.Took(l)
	waitFor(other)
	if !gone(other) || gone(kept) {
		t.Fatalf("other gone %t, kept gone %t", gone(other), gone(kept))
	}
	os.Remove(filepath.Join(dir, update.PendingFile)) // healthy
	h.Took(l)
	waitFor(kept)
	if !gone(kept) {
		t.Fatal("the old build's pack was kept after the update was healthy")
	}
}

// A build being checked that cannot read the machine's state goes back instead of stopping as removed: a
// removed stop turns the service off on a machine nobody removed. Not being checked, it stops as before.
func TestABuildBeingCheckedGoesBackRatherThanStopAsRemoved(t *testing.T) {
	tmp := t.TempDir()
	dir := filepath.Join(tmp, "state")
	os.MkdirAll(dir, 0o700)
	t.Setenv("LIGAX_NODE_STATE", dir)
	t.Setenv("HOME", tmp)
	t.Setenv("XDG_STATE_HOME", tmp)
	was := version
	version = "1.4.0"
	defer func() { version = was; switchTo = "" }()

	t.Setenv(update.EnvLaunched, "")
	if err := run(); !errors.Is(err, agent.ErrRemoved) {
		t.Fatalf("not joined, no update: %v", err)
	}

	pending, _ := json.Marshal(update.Pending{OrderID: "o-1", From: "1.3.2", To: "1.4.0", Launcher: "/opt/example/ligax-node"})
	os.WriteFile(filepath.Join(dir, update.PendingFile), pending, 0o600)
	t.Setenv(update.EnvLaunched, "1")
	if err := run(); !errors.Is(err, errSwitch) || switchTo != "/opt/example/ligax-node" {
		t.Fatalf("checking: %v, switch to %q", err, switchTo)
	}
	if _, err := os.Stat(filepath.Join(dir, update.PendingFile)); err == nil {
		t.Fatal("update-pending kept")
	}
	if res := (&update.Updater{Dir: dir}).Results(); len(res) != 1 || res[0].OrderID != "o-1" || res[0].Code != update.CodeFailed {
		t.Fatalf("results %+v", res)
	}
}
