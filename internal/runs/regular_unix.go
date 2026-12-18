//go:build unix

package runs

import (
	"errors"
	"os"
	"syscall"
)

// openRegular opens path to read only if it is itself a regular file: never through a symbolic link (a
// pack could point one at any file this program can read), never a FIFO or a device, which would block or
// never end. O_NONBLOCK keeps the open itself from waiting on a FIFO; it changes nothing for a file.
func openRegular(path string) (*os.File, os.FileInfo, error) {
	f, err := os.OpenFile(path, os.O_RDONLY|syscall.O_NOFOLLOW|syscall.O_NONBLOCK, 0)
	if err != nil {
		return nil, nil, err
	}
	fi, err := f.Stat()
	if err != nil {
		f.Close()
		return nil, nil, err
	}
	if !fi.Mode().IsRegular() {
		f.Close()
		return nil, nil, errors.New("not a regular file")
	}
	return f, fi, nil
}
