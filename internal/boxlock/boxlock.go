// Package boxlock is the box-wide training lock (D14): two LigaX programs on one machine (a dev one and a
// production one, each with its own install and state folder, as one OS user or two) never train at the
// same time. Each holds the machine's memory guard and its own one-run-at-a-time rule, but neither sees the
// other's run: both would read the memory free before either trainer had taken any, and both would start.
//
// The lock is an advisory lock on one file every program names in the machine's policy file
// (`box_train_lock`, internal/policy). A program holds it exactly while it trains: a run from its first
// download to its last report, or a self-test that trains. A new run is taken only after the lock is;
// otherwise it is refused `busy` and Wedge places it elsewhere or sends it again later. A run the program
// goes on with after a restart takes it again (level-triggered: nothing in memory has to survive a
// restart), and is never held off by the turn below.
//
// Turn-taking: after it lets the lock go, a program takes no new train work of its own for HoldOff, so
// a machine with a backlog on one side does not release and take the lock again in the same breath while
// the other side, which hears of its work only at its next heartbeat, waits for the whole backlog.
//
// Off unless the policy file names a path, and only a guard when every LigaX program on the machine
// names the same one. Wedge never sets it and no environment variable does: whether this machine may
// train twice at once is the administrator's to decide.
//
// Known gap, accepted (as in stage 1): a program killed outright drops the lock with its process; a
// trainer it started natively may outlive it for a moment, and the other program could start meanwhile.
// The memory guard still stands behind it.
package boxlock

import (
	"errors"
	"io/fs"
	"os"
	"sync"
	"time"
)

// HoldOff is how long after letting the lock go a program takes no new train work: two heartbeats
// (20 s each) and a margin, so the other program's Wedge has a clean turn to place its run.
const HoldOff = 45 * time.Second

// ErrHeld: another program on this machine is training (it holds the lock).
var ErrHeld = errors.New("another LigaX program on this machine is training")

// ErrTurn: this program let the lock go less than HoldOff ago; it is the other program's turn.
var ErrTurn = errors.New("this program just trained; the other LigaX program on this machine has its turn")

// Busy says whether err means "not now": a train order then gets the retryable `busy`.
func Busy(err error) bool { return errors.Is(err, ErrHeld) || errors.Is(err, ErrTurn) }

// Error is a lock that cannot be used: the program takes no train work while it stands (it fails closed:
// a lock it cannot take would otherwise guard nothing). Reason may be shown to LigaX and the person at the
// machine; it never holds the path, which can name a user.
type Error struct {
	Reason string
	Err    error
}

func (e *Error) Error() string { return "box training lock: " + e.Reason + ": " + e.Err.Error() }
func (e *Error) Unwrap() error { return e.Err }

var (
	errLink    = errors.New("is a link")
	errNotFile = errors.New("not a regular file")
)

// unusable says, in words safe to send, why the lock file could not be opened.
func unusable(err error) *Error {
	reason := "the file cannot be opened"
	switch {
	case errors.Is(err, errLink):
		reason = "the file is a link; name the file itself"
	case errors.Is(err, errNotFile):
		reason = "the path is not a plain file"
	case errors.Is(err, errUnsupported):
		reason = "this version cannot lock a file on this operating system"
	case errors.Is(err, fs.ErrPermission):
		reason = "this program's user may not open the file; every LigaX program's user must be able to read it"
	case errors.Is(err, fs.ErrNotExist):
		reason = "the file's folder does not exist"
	}
	return &Error{Reason: reason, Err: err}
}

// Lock is one program's hold on the box lock. One per process: a lock belongs to an open file (flock's
// open file description, LockFileEx's handle), so a second Lock on the same path in this process would
// conflict with the first, as another program's does. The zero Lock with a nil Path, and a nil *Lock,
// are off.
type Lock struct {
	// Path reads the lock's path from the policy file each time it is taken, so an administrator's edit
	// counts from the next train. "": off. An error (the policy file is broken): nothing is trained.
	Path    func() (string, error)
	HoldOff time.Duration    // 0: HoldOff
	Now     func() time.Time // nil: time.Now

	mu         sync.Mutex
	f          *os.File
	releasedAt time.Time
}

func (l *Lock) now() time.Time {
	if l.Now != nil {
		return l.Now()
	}
	return time.Now()
}

// Take takes the lock without waiting. nil: this program may train (it holds the lock, already or now,
// or no lock is named). ErrHeld or ErrTurn (Busy): not now. An *Error: the named lock cannot be used.
// readopt is a run this program was already carrying out (after a restart): it is never held off.
func (l *Lock) Take(readopt bool) error {
	if l == nil || l.Path == nil {
		return nil
	}
	l.mu.Lock()
	defer l.mu.Unlock()
	if l.f != nil {
		return nil
	}
	path, err := l.Path()
	if err != nil {
		return &Error{Reason: "the machine's policy file cannot be read", Err: err}
	}
	if path == "" {
		return nil
	}
	hold := l.HoldOff
	if hold <= 0 {
		hold = HoldOff
	}
	if !readopt && !l.releasedAt.IsZero() && l.now().Sub(l.releasedAt) < hold {
		return ErrTurn
	}
	f, err := open(path)
	if err != nil {
		return unusable(err)
	}
	ok, err := try(f)
	if err != nil {
		f.Close()
		return unusable(err)
	}
	if !ok {
		f.Close()
		return ErrHeld
	}
	l.f = f
	return nil
}

// Release lets the lock go, if this program holds it, and starts the other program's turn. Closing the
// file alone would release it too (and the operating system does when the process ends, however it
// ends); the explicit unlock makes the moment exact.
func (l *Lock) Release() { l.let(true) }

// Drop lets the lock go without starting the other program's turn: for work taken and then given up before
// anything trained (its record could not be written), which used none of this program's turn.
func (l *Lock) Drop() { l.let(false) }

func (l *Lock) let(turn bool) {
	if l == nil {
		return
	}
	l.mu.Lock()
	defer l.mu.Unlock()
	if l.f == nil {
		return
	}
	unlock(l.f)
	l.f.Close()
	l.f = nil
	if turn {
		l.releasedAt = l.now()
	}
}

// Held says whether this program holds the lock now.
func (l *Lock) Held() bool {
	if l == nil {
		return false
	}
	l.mu.Lock()
	defer l.mu.Unlock()
	return l.f != nil
}

// Usable opens the named lock file and closes it at once, without locking it: whether this program could
// take it. The heartbeat asks it, so a lock that cannot be used is said (and training refused) before any
// order comes. Closing this second file does not touch a lock this program holds through its own file:
// flock and LockFileEx locks belong to the file they were taken through (POSIX fcntl locks would not, which
// is why they are not used).
func Usable(path string) error {
	if path == "" {
		return nil
	}
	f, err := open(path)
	if err != nil {
		return unusable(err)
	}
	return f.Close()
}
