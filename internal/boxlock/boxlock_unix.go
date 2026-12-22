//go:build linux || darwin

package boxlock

import (
	"errors"
	"io/fs"
	"os"
	"syscall"
)

var errUnsupported = errors.New("unsupported")

// flags: read-only, because flock needs no write access, so the file's mode can let every LigaX program's
// user lock it without letting any of them change it. O_NOFOLLOW: a link put where the file should be is
// refused (ELOOP), never followed to some other file. O_NONBLOCK: a FIFO there cannot hang the open.
const flags = os.O_RDONLY | syscall.O_NOFOLLOW | syscall.O_NONBLOCK | syscall.O_CLOEXEC

// lockMode is the mode of a lock file this program creates: readable by every user, written by none but
// its owner. Two programs running as different users both need to open it, and reading is all flock asks.
// It is set on the open file past the umask: a service's umask of 077 would otherwise make the file the
// first program's alone, and the second program would fail closed and never train. Anyone on the machine
// can then hold the lock and keep LigaX from training, which is no new power: anyone can already fill the
// GPU's memory and have the memory guard stop a run. An administrator who wants it narrower creates the file
// first (0640 and a group both users are in, say): a file that exists is never changed here.
const lockMode = 0o644

func open(path string) (*os.File, error) {
	f, err := os.OpenFile(path, flags, 0)
	if errors.Is(err, fs.ErrNotExist) {
		// Created only when missing, and exclusively: opening an existing file with O_CREAT can be refused
		// in a sticky shared folder such as /tmp when another user owns it (Linux protected_regular).
		f, err = os.OpenFile(path, flags|os.O_CREATE|os.O_EXCL, lockMode)
		switch {
		case err == nil:
			if err := f.Chmod(lockMode); err != nil {
				f.Close()
				return nil, err
			}
		case errors.Is(err, fs.ErrExist):
			f, err = os.OpenFile(path, flags, 0) // the other program made it first, or it is a link
		}
	}
	if errors.Is(err, syscall.ELOOP) {
		return nil, errLink
	}
	if err != nil {
		return nil, err
	}
	fi, err := f.Stat()
	if err != nil {
		f.Close()
		return nil, err
	}
	if !fi.Mode().IsRegular() {
		f.Close()
		return nil, errNotFile
	}
	return f, nil
}

// try takes the lock without waiting: false when another open file holds it.
func try(f *os.File) (bool, error) {
	rc, err := f.SyscallConn()
	if err != nil {
		return false, err
	}
	var ferr error
	if err := rc.Control(func(fd uintptr) {
		for {
			ferr = syscall.Flock(int(fd), syscall.LOCK_EX|syscall.LOCK_NB)
			if ferr != syscall.EINTR {
				return
			}
		}
	}); err != nil {
		return false, err
	}
	if ferr == syscall.EWOULDBLOCK {
		return false, nil
	}
	return ferr == nil, ferr
}

func unlock(f *os.File) {
	if rc, err := f.SyscallConn(); err == nil {
		_ = rc.Control(func(fd uintptr) { _ = syscall.Flock(int(fd), syscall.LOCK_UN) })
	}
}
