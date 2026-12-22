package boxlock

import (
	"errors"
	"os"
	"path/filepath"
	"runtime"
	"strings"
	"sync"
	"testing"
	"time"
)

// seal keeps a test away from every real state folder (the lock itself only touches its temp file).
func seal(t *testing.T) string {
	t.Helper()
	dir := t.TempDir()
	t.Setenv("LIGAX_NODE_STATE", filepath.Join(dir, "state"))
	t.Setenv("HOME", filepath.Join(dir, "home"))
	t.Setenv("XDG_STATE_HOME", filepath.Join(dir, "xdg"))
	return dir
}

// clock is a time a test moves by hand.
type clock struct {
	mu sync.Mutex
	t  time.Time
}

func (c *clock) now() time.Time      { c.mu.Lock(); defer c.mu.Unlock(); return c.t }
func (c *clock) add(d time.Duration) { c.mu.Lock(); c.t = c.t.Add(d); c.mu.Unlock() }

// two are a dev and a production program: two Locks, so two open files, as two processes would have.
func two(t *testing.T, path string) (dev, prod *Lock, c *clock) {
	c = &clock{t: time.Unix(1_000_000, 0)}
	at := func() (string, error) { return path, nil }
	return &Lock{Path: at, Now: c.now}, &Lock{Path: at, Now: c.now}, c
}

func TestTakeRefuseRelease(t *testing.T) {
	path := filepath.Join(seal(t), "train.lock")
	dev, prod, _ := two(t, path)
	if err := dev.Take(false); err != nil {
		t.Fatal(err)
	}
	if !dev.Held() || dev.Take(false) != nil {
		t.Fatal("a holder takes it again at once")
	}
	if err := prod.Take(false); !errors.Is(err, ErrHeld) || !Busy(err) {
		t.Fatalf("second program: %v, want ErrHeld", err)
	}
	if err := prod.Take(true); !errors.Is(err, ErrHeld) {
		t.Fatalf("a re-adopted run waits too while the other trains: %v", err)
	}
	dev.Release()
	if dev.Held() {
		t.Fatal("still held after release")
	}
	if err := prod.Take(false); err != nil {
		t.Fatalf("after release: %v", err)
	}
	prod.Release()
	prod.Release() // twice: nothing
}

func TestHoldOffGivesTheOtherATurn(t *testing.T) {
	path := filepath.Join(seal(t), "train.lock")
	dev, prod, c := two(t, path)
	if err := dev.Take(false); err != nil {
		t.Fatal(err)
	}
	dev.Release()
	if err := dev.Take(false); !errors.Is(err, ErrTurn) || !Busy(err) {
		t.Fatalf("just released: %v, want ErrTurn", err)
	}
	if err := prod.Take(false); err != nil {
		t.Fatalf("the other side's turn: %v", err)
	}
	prod.Release()
	c.add(HoldOff)
	if err := dev.Take(false); err != nil {
		t.Fatalf("after the hold-off: %v", err)
	}
	dev.Release()
	// A run this program goes on with after a restart is never held off.
	if err := dev.Take(true); err != nil {
		t.Fatalf("re-adopted: %v", err)
	}
	dev.Release()
}

func TestOffWithoutAPath(t *testing.T) {
	var nilLock *Lock
	if nilLock.Take(false) != nil || nilLock.Held() {
		t.Fatal("nil lock is off")
	}
	nilLock.Release()
	l := &Lock{Path: func() (string, error) { return "", nil }}
	if l.Take(false) != nil || l.Held() {
		t.Fatal("no path: off")
	}
	if Usable("") != nil {
		t.Fatal("no path is usable")
	}
}

func TestFailsClosed(t *testing.T) {
	dir := seal(t)
	broken := &Lock{Path: func() (string, error) { return "", errors.New("line 3: not a setting") }}
	var e *Error
	if err := broken.Take(false); !errors.As(err, &e) || Busy(err) {
		t.Fatalf("broken policy: %v", err)
	}
	cases := map[string]string{
		filepath.Join(dir, "no-such-folder", "train.lock"): "folder does not exist",
		dir: "not a plain file",
	}
	if runtime.GOOS != "windows" {
		target := filepath.Join(dir, "real.lock")
		if err := os.WriteFile(target, nil, 0o644); err != nil {
			t.Fatal(err)
		}
		link := filepath.Join(dir, "link.lock")
		if err := os.Symlink(target, link); err != nil {
			t.Fatal(err)
		}
		cases[link] = "is a link"
	}
	for path, want := range cases {
		l := &Lock{Path: func() (string, error) { return path, nil }}
		err := l.Take(false)
		if !errors.As(err, &e) || Busy(err) || l.Held() || !strings.Contains(e.Reason, want) {
			t.Errorf("%s: %v, want an *Error saying %q", filepath.Base(path), err, want)
		}
		if err := Usable(path); !errors.As(err, &e) || !strings.Contains(e.Reason, want) {
			t.Errorf("Usable(%s): %v", filepath.Base(path), err)
		}
		if strings.Contains(e.Reason, path) {
			t.Errorf("the reason names the path: %q", e.Reason)
		}
	}
}

func TestUsableDoesNotDropAHeldLock(t *testing.T) {
	path := filepath.Join(seal(t), "train.lock")
	dev, prod, _ := two(t, path)
	if err := dev.Take(false); err != nil {
		t.Fatal(err)
	}
	defer dev.Release()
	// The heartbeat opens and closes a second file; a POSIX (fcntl) lock would be dropped by that close.
	if err := Usable(path); err != nil {
		t.Fatal(err)
	}
	if err := prod.Take(false); !errors.Is(err, ErrHeld) {
		t.Fatalf("after Usable: %v, want still held", err)
	}
}

func TestDropStartsNoTurn(t *testing.T) {
	path := filepath.Join(seal(t), "train.lock")
	dev, prod, _ := two(t, path)
	if err := dev.Take(false); err != nil {
		t.Fatal(err)
	}
	dev.Drop()
	if dev.Held() {
		t.Fatal("held after drop")
	}
	if err := prod.Take(false); err != nil {
		t.Fatalf("other after drop: %v", err)
	}
	prod.Release()
	if err := dev.Take(false); err != nil {
		t.Fatalf("a drop is not a turn given: %v", err)
	}
	dev.Release()
}
