package runs

import (
	"errors"
	"os"
	"path/filepath"
	"strings"
)

// openRegular opens path, which must lie inside the run's output folder out, to read only if it is a regular
// file. It is opened through a root on out (os.Root), never by its full path: each folder on the way is
// opened from the one before, so a pack, or a child it left, that swaps a folder for a link while the
// program reads gets no file from outside out, whatever the timing. Out itself is checked to be a real
// folder first (finish), and a pack cannot move it (the Mac sandbox; a container's mount on Linux).
// Never a FIFO or a device, which would block or never end.
func openRegular(out, path string) (*os.File, os.FileInfo, error) {
	// Only to name the file relative to out (a Mac's /var is /private/var): what is read is bounded by the
	// root, not by this.
	if fi, err := os.Lstat(out); err != nil || !fi.IsDir() {
		return nil, nil, errors.New("the output folder is not a real folder")
	}
	realOut, err := filepath.EvalSymlinks(out)
	if err != nil {
		return nil, nil, err
	}
	dir, err := filepath.EvalSymlinks(filepath.Dir(path))
	if err != nil {
		return nil, nil, err
	}
	rel, err := filepath.Rel(realOut, filepath.Join(dir, filepath.Base(path)))
	if err != nil || rel == "." || filepath.IsAbs(rel) || rel == ".." || strings.HasPrefix(rel, ".."+string(filepath.Separator)) {
		return nil, nil, errors.New("not inside the output folder")
	}
	root, err := os.OpenRoot(realOut)
	if err != nil {
		return nil, nil, err
	}
	defer root.Close()
	f, err := root.OpenFile(rel, os.O_RDONLY|openFlags, 0)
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
