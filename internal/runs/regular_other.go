//go:build !unix

package runs

import (
	"errors"
	"os"
)

// openRegular opens path to read only if it is itself a regular file (see regular_unix.go). Without
// O_NOFOLLOW the file is looked at first, then checked to be the same one once open.
func openRegular(path string) (*os.File, os.FileInfo, error) {
	before, err := os.Lstat(path)
	if err != nil {
		return nil, nil, err
	}
	if !before.Mode().IsRegular() {
		return nil, nil, errors.New("not a regular file")
	}
	f, err := os.Open(path)
	if err != nil {
		return nil, nil, err
	}
	fi, err := f.Stat()
	if err != nil || !os.SameFile(before, fi) {
		f.Close()
		return nil, nil, errors.New("the file changed while it was opened")
	}
	return f, fi, nil
}
