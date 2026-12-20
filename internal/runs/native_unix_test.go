//go:build !windows

package runs

import (
	"context"
	"os"
	"os/exec"
	"path/filepath"
	"strconv"
	"strings"
	"sync/atomic"
	"syscall"
	"testing"
	"time"

	"github.com/ligaxai/ligax-node/protocol"
)

// stateWithPacks is a program's state folder as join leaves it: its key, and packs/ closed to others.
func stateWithPacks(t *testing.T) string {
	state := t.TempDir()
	if err := os.WriteFile(filepath.Join(state, "machine.key"), []byte("k"), 0o600); err != nil {
		t.Fatal(err)
	}
	packs := filepath.Join(state, "packs")
	if err := os.Mkdir(packs, 0o700); err != nil {
		t.Fatal(err)
	}
	return packs
}

// A Mac's pack starts through pack-exec, which writes its pid and start time and becomes the pack; a later
// Remove (the next program, after this one was killed) ends that pack and its children.
func TestAPackLeftByAKilledProgramIsEndedByRemove(t *testing.T) {
	packs := stateWithPacks(t)
	n := &Native{Dir: packs, Exe: os.Args[0]}
	// What Native.Command makes, with sh standing in for the pack: it starts a child, as a trainer's data
	// loaders are, then waits.
	cmd := exec.Command(n.Exe, "pack-exec", packs, "ligax-run-1", "--", "/bin/sh", "-c", "sleep 60 & wait")
	cmd.SysProcAttr = &syscall.SysProcAttr{Setpgid: true} // as engine.Pack.Start does
	if err := cmd.Start(); err != nil {
		t.Fatal(err)
	}
	exited := make(chan struct{})
	go func() { _ = cmd.Wait(); close(exited) }()
	pidFile := pidPath(packs, "ligax-run-1")
	var f []string
	for i := 0; i < 100 && len(f) != 2; i++ {
		b, _ := os.ReadFile(pidFile)
		f = strings.Fields(string(b))
		time.Sleep(20 * time.Millisecond)
	}
	if len(f) != 2 || f[0] != strconv.Itoa(cmd.Process.Pid) {
		t.Fatalf("pid file %q, pack pid %d", f, cmd.Process.Pid)
	}
	if fi, _ := os.Stat(pidFile); fi.Mode().Perm() != 0o600 {
		t.Fatalf("pid file mode %v", fi.Mode())
	}
	time.Sleep(100 * time.Millisecond) // the pack itself is running, not pack-exec
	n.Remove("ligax-run-1")
	select {
	case <-exited:
	case <-time.After(10 * time.Second):
		cmd.Process.Kill()
		t.Fatal("the recorded pack outlived Remove")
	}
	if !groupGone(cmd.Process.Pid) {
		syscall.Kill(-cmd.Process.Pid, syscall.SIGKILL)
		t.Fatal("the pack's child outlived Remove")
	}
	if _, err := os.Stat(pidFile); !os.IsNotExist(err) {
		t.Fatal("the pid file was kept")
	}
}

// A pid file whose process ended, or that cannot be read, kills nothing.
func TestARemoveKillsOnlyTheProcessItRecorded(t *testing.T) {
	packs := stateWithPacks(t)
	n := &Native{Dir: packs}
	other := exec.Command("/bin/sleep", "60")
	other.SysProcAttr = &syscall.SysProcAttr{Setpgid: true}
	if err := other.Start(); err != nil {
		t.Fatal(err)
	}
	defer other.Process.Kill()
	start, ok := procStart(other.Process.Pid)
	if !ok {
		t.Fatal("start time not read")
	}
	for _, body := range []string{
		strconv.Itoa(other.Process.Pid) + " " + strconv.FormatInt(start+1, 10), // the pid was reused
		strconv.Itoa(other.Process.Pid),                                        // damaged
		"0 " + strconv.FormatInt(start, 10),
		"-1 " + strconv.FormatInt(start, 10),
		"x y",
		"",
	} {
		os.WriteFile(pidPath(packs, "ligax-run-1"), []byte(body), 0o600)
		n.Remove("ligax-run-1")
		if err := other.Process.Signal(syscall.Signal(0)); err != nil {
			t.Fatalf("pid file %q killed a process it did not record", body)
		}
	}
}

// pack-exec writes only a fresh pid file in the program's own packs folder, and never runs the pack untracked.
func TestPackExecRefusesAnyOtherFolder(t *testing.T) {
	packs := stateWithPacks(t)
	loose := filepath.Join(t.TempDir(), "packs")
	os.Mkdir(loose, 0o700) // named packs, but no program's state folder
	open := filepath.Join(t.TempDir(), "state")
	os.Mkdir(open, 0o700)
	os.WriteFile(filepath.Join(open, "machine.key"), nil, 0o600)
	os.Mkdir(filepath.Join(open, "packs"), 0o755) // others may read it
	link := filepath.Join(t.TempDir(), "state")
	os.Mkdir(link, 0o700)
	os.WriteFile(filepath.Join(link, "machine.key"), nil, 0o600)
	os.Symlink(packs, filepath.Join(link, "packs"))
	marker := filepath.Join(t.TempDir(), "ran")
	for name, args := range map[string][]string{
		"not packs":   {filepath.Dir(packs), "ligax-run-1"},
		"no key":      {loose, "ligax-run-1"},
		"open folder": {filepath.Join(open, "packs"), "ligax-run-1"},
		"a link":      {filepath.Join(link, "packs"), "ligax-run-1"},
		"relative":    {"packs", "ligax-run-1"},
		"bad name":    {packs, "../x"},
	} {
		cmd := exec.Command(os.Args[0], append(append([]string{"pack-exec"}, args...), "--", "/usr/bin/touch", marker)...)
		out, err := cmd.CombinedOutput()
		if err == nil {
			t.Fatalf("%s: pack-exec ran: %s", name, out)
		}
		if _, err := os.Stat(marker); err == nil {
			t.Fatalf("%s: the pack ran untracked", name)
		}
	}
}

// A whole run through the native launcher: the archive checked and unpacked, the trainer started through
// pack-exec from the pack's own folder, a stop that saves a checkpoint, and a guard kill that ends the
// pack at once although no container holds it.
func TestARunTrainsFromANativePack(t *testing.T) {
	for _, mode := range []string{"ok", "guard"} {
		t.Run(mode, func(t *testing.T) {
			trainer := "ok"
			if mode == "guard" {
				trainer = "wait"
			}
			r := newRig(t, trainer)
			packs := filepath.Join(r.m.Dir, "packs")
			os.MkdirAll(packs, 0o700)
			os.WriteFile(filepath.Join(r.m.Dir, "machine.key"), nil, 0o600)
			n := &Native{Dir: packs, Exe: os.Args[0], Target: hereTarget}
			t.Cleanup(func() { n.removeTree(packs) })
			ref := placed(t, n, "train-torch-0.1.0-test.tar.gz", tarGz(t, []item{
				{name: "train-torch/pack.json", body: packJSONFor("train-torch", hereTarget, "bin/train")},
				// The pack's own command: the test binary as the trainer (SafeEnv gives it nothing else).
				{name: "train-torch/bin/train", mode: 0o755, body: "#!/bin/sh\nexec '" + os.Args[0] + "' fake-trainer \"$@\"\n"},
			}))
			r.m.Launcher, r.m.Packs = n, map[string]string{"train-torch": ref}
			var low atomic.Bool
			r.m.Memory = func() (uint64, uint64, bool) {
				if low.Load() {
					return 100 << 30, 2 << 30, true
				}
				return 100 << 30, 80 << 30, true
			}
			if code := r.m.Start(context.Background(), "o-1", r.order); code != "" {
				t.Fatalf("refused: %s", code)
			}
			if mode == "guard" {
				until(t, r.m, "training", func() bool { l, ok := r.w.last("j-1"); return ok && l.Progress != nil && *l.Progress >= 28 })
				low.Store(true)
			}
			until(t, r.m, "ended", func() bool { l, ok := r.w.last("j-1"); return ok && final(l.State) })
			l, _ := r.w.last("j-1")
			switch {
			case mode == "ok" && l.State != protocol.RunDone:
				t.Fatalf("%+v", l)
			case mode == "guard" && l.Code != codeRunaway:
				t.Fatalf("%+v", l)
			}
			r.m.Wait()
			if _, err := os.Stat(pidPath(packs, "ligax-run-"+filepath.Base(r.m.runDir("j-1", 1))[2:])); !os.IsNotExist(err) {
				t.Fatal("the run's pid file was kept")
			}
		})
	}
}

// groupGone waits for a killed process group to be gone: a killed child stays a zombie until its new parent
// (init, on Linux) reaps it, and its group still takes signals until then.
func groupGone(pgid int) bool {
	for i := 0; i < 250; i++ {
		if syscall.Kill(-pgid, 0) != nil {
			return true
		}
		time.Sleep(20 * time.Millisecond)
	}
	return false
}
