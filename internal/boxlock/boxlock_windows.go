//go:build windows

package boxlock

import (
	"errors"
	"os"

	"golang.org/x/sys/windows"
)

var errUnsupported = errors.New("unsupported")

// open opens the lock file, creating it when missing. FILE_FLAG_OPEN_REPARSE_POINT opens a link (a symbolic
// link or a junction) itself rather than what it points at, and a link is then refused, never followed.
// Read access only: LockFileEx needs no more. The share mode lets every LigaX program open the file at once.
// The file's permissions are the folder's, inherited: ProgramData's default lets every local user read a
// file an administrator's program creates there; an administrator who wants it narrower sets the folder's.
func open(path string) (*os.File, error) {
	p, err := windows.UTF16PtrFromString(path)
	if err != nil {
		return nil, err
	}
	h, err := windows.CreateFile(p, windows.GENERIC_READ,
		windows.FILE_SHARE_READ|windows.FILE_SHARE_WRITE|windows.FILE_SHARE_DELETE, nil, windows.OPEN_ALWAYS,
		windows.FILE_ATTRIBUTE_NORMAL|windows.FILE_FLAG_OPEN_REPARSE_POINT, 0)
	if err != nil {
		// CreateFile refuses a folder with access denied (it opens one only with FILE_FLAG_BACKUP_SEMANTICS):
		// said as what it is, not as a permission the administrator would go looking for.
		if errors.Is(err, windows.ERROR_ACCESS_DENIED) {
			if a, aerr := windows.GetFileAttributes(p); aerr == nil && a&windows.FILE_ATTRIBUTE_DIRECTORY != 0 {
				return nil, errNotFile
			}
		}
		return nil, &os.PathError{Op: "open", Path: path, Err: err}
	}
	var info windows.ByHandleFileInformation
	if err := windows.GetFileInformationByHandle(h, &info); err != nil {
		windows.CloseHandle(h)
		return nil, err
	}
	switch {
	case info.FileAttributes&windows.FILE_ATTRIBUTE_REPARSE_POINT != 0:
		windows.CloseHandle(h)
		return nil, errLink
	case info.FileAttributes&windows.FILE_ATTRIBUTE_DIRECTORY != 0:
		windows.CloseHandle(h)
		return nil, errNotFile
	}
	return os.NewFile(uintptr(h), path), nil
}

// try takes the lock on the file's first byte without waiting: false when another handle holds it. A byte
// past the end of a file can be locked, so the empty file serves.
func try(f *os.File) (bool, error) {
	ol := new(windows.Overlapped)
	err := windows.LockFileEx(windows.Handle(f.Fd()),
		windows.LOCKFILE_EXCLUSIVE_LOCK|windows.LOCKFILE_FAIL_IMMEDIATELY, 0, 1, 0, ol)
	if errors.Is(err, windows.ERROR_LOCK_VIOLATION) {
		return false, nil
	}
	return err == nil, err
}

func unlock(f *os.File) {
	_ = windows.UnlockFileEx(windows.Handle(f.Fd()), 0, 1, 0, new(windows.Overlapped))
}
