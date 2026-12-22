//go:build !linux && !darwin && !windows

package boxlock

import (
	"errors"
	"os"
)

// errUnsupported: no lock is taken on this system, so a policy that names one fails closed (no training).
var errUnsupported = errors.New("unsupported")

func open(string) (*os.File, error) { return nil, errUnsupported }

func try(*os.File) (bool, error) { return false, errUnsupported }

func unlock(*os.File) {}
