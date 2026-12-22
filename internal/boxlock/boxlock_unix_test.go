//go:build linux || darwin

package boxlock

import (
	"os"
	"os/exec"
	"path/filepath"
	"syscall"
	"testing"
	"time"
)

// A lock file this program creates can be opened by a program running as another user, whatever its umask.
func TestCreatedReadableByEveryUser(t *testing.T) {
	path := filepath.Join(seal(t), "train.lock")
	old := syscall.Umask(0o077)
	defer syscall.Umask(old)
	l := &Lock{Path: func() (string, error) { return path, nil }}
	if err := l.Take(false); err != nil {
		t.Fatal(err)
	}
	defer l.Release()
	fi, err := os.Stat(path)
	if err != nil {
		t.Fatal(err)
	}
	if fi.Mode().Perm() != lockMode {
		t.Fatalf("mode = %v, want %v", fi.Mode().Perm(), os.FileMode(lockMode))
	}
}

// An existing file's mode is the administrator's: never changed.
func TestExistingModeKept(t *testing.T) {
	path := filepath.Join(seal(t), "train.lock")
	if err := os.WriteFile(path, nil, 0o640); err != nil {
		t.Fatal(err)
	}
	if err := os.Chmod(path, 0o640); err != nil {
		t.Fatal(err)
	}
	l := &Lock{Path: func() (string, error) { return path, nil }}
	if err := l.Take(false); err != nil {
		t.Fatal(err)
	}
	l.Release()
	if fi, _ := os.Stat(path); fi.Mode().Perm() != 0o640 {
		t.Fatalf("mode changed to %v", fi.Mode().Perm())
	}
}

// A real second process: flock is held against it, and dropped when the holder's process ends, however it
// ends (here: killed), with nothing released by hand.
func TestOtherProcess(t *testing.T) {
	if os.Getenv("BOXLOCK_HELPER") != "" {
		return
	}
	path := filepath.Join(seal(t), "train.lock")
	l := &Lock{Path: func() (string, error) { return path, nil }}
	if err := l.Take(false); err != nil {
		t.Fatal(err)
	}
	// flock(1) is not on every Mac; the test binary itself is the other program.
	cmd := exec.Command(os.Args[0], "-test.run=^TestHelperHolds$", "-test.v")
	cmd.Env = append(os.Environ(), "BOXLOCK_HELPER="+path, "BOXLOCK_WANT=held")
	if out, err := cmd.CombinedOutput(); err != nil {
		t.Fatalf("helper while held: %v\n%s", err, out)
	}
	l.Release()

	// The helper takes it and is killed while holding it.
	ready := filepath.Join(filepath.Dir(path), "ready")
	cmd = exec.Command(os.Args[0], "-test.run=^TestHelperHolds$")
	cmd.Env = append(os.Environ(), "BOXLOCK_HELPER="+path, "BOXLOCK_WANT=hold", "BOXLOCK_READY="+ready)
	if err := cmd.Start(); err != nil {
		t.Fatal(err)
	}
	deadline := time.Now().Add(20 * time.Second)
	for {
		if _, err := os.Stat(ready); err == nil {
			break
		}
		if time.Now().After(deadline) {
			cmd.Process.Kill()
			t.Fatal("helper never took the lock")
		}
		time.Sleep(20 * time.Millisecond)
	}
	if err := l.Take(true); err == nil {
		l.Release()
		t.Fatal("taken while the helper holds it")
	}
	_ = cmd.Process.Kill()
	_ = cmd.Wait()
	if err := l.Take(true); err != nil {
		t.Fatalf("after the holder was killed: %v", err)
	}
	l.Release()
}

func TestHelperHolds(t *testing.T) {
	path := os.Getenv("BOXLOCK_HELPER")
	if path == "" {
		t.Skip("helper for TestOtherProcess")
	}
	l := &Lock{Path: func() (string, error) { return path, nil }}
	err := l.Take(false)
	switch os.Getenv("BOXLOCK_WANT") {
	case "held":
		if !Busy(err) {
			t.Fatalf("want held, got %v", err)
		}
	case "hold":
		if err != nil {
			t.Fatal(err)
		}
		if err := os.WriteFile(os.Getenv("BOXLOCK_READY"), nil, 0o600); err != nil {
			t.Fatal(err)
		}
		time.Sleep(time.Minute) // killed long before
	}
}
