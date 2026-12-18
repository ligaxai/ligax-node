//go:build !windows

package state

import (
	"errors"
	"os"
	"runtime"
)

// mayOpen refuses root on a Mac: the program there is the person's own LaunchAgent, and a join with
// sudo would leave a key and state they cannot read as themselves.
func mayOpen() error {
	if runtime.GOOS == "darwin" && os.Geteuid() == 0 && os.Getenv("LIGAX_NODE_STATE") == "" {
		return errors.New("on a Mac, run ligax-node as yourself, without sudo")
	}
	return nil
}

func makeDir(dir string) error { return os.MkdirAll(dir, 0o700) }

// narrow is Windows only: on Unix the 0700 mode is the whole rule.
func narrow(string) error { return nil }

func programData() string { return "" }
