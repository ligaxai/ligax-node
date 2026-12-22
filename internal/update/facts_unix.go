//go:build !windows

package update

import (
	"os"
	"syscall"
)

// lstatFacts reads a path's owner and mode without following a final link.
func lstatFacts(path string) (Facts, error) {
	fi, err := os.Lstat(path)
	if err != nil {
		return Facts{}, err
	}
	f := Facts{Mode: fi.Mode(), Symlink: fi.Mode()&os.ModeSymlink != 0, UID: ^uint32(0)}
	if st, ok := fi.Sys().(*syscall.Stat_t); ok {
		f.UID = st.Uid
	}
	return f, nil
}
