//go:build !windows

package runs

import (
	"errors"
	"os"
)

// OpenServePort is Windows only: a Mac's pack-exec opens the port itself (ServeCommand), and a Linux pack
// is a container.
func OpenServePort(int) (*os.File, error) {
	return nil, errors.New("the program opens a pack's port itself only on Windows")
}
