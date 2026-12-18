// Package service installs the program as a systemd service on Linux, so it starts with the machine
// and comes back after a crash. Run as root it is a system service; otherwise the user's own, which
// needs no administrator but runs only while the user is logged in unless lingering is on.
package service

import (
	"errors"
	"io"
	"os"
	"path/filepath"
	"runtime"
)

const Name = "ligax-node"

// ExitRemoved is the run's exit status when the machine was removed: systemd must not restart it.
const ExitRemoved = 3

var ErrUnsupported = errors.New("installing a service is Linux only in this version; start `ligax-node run` yourself")

// Runner runs systemctl; tests replace it.
type Runner func(name string, args ...string) error

// SystemState and SystemBin are where a root-installed service keeps its state and its program.
const (
	SystemState = "/var/lib/ligax-node"
	SystemBin   = "/usr/local/lib/ligax-node"
	SystemUnit  = "/etc/systemd/system/" + Name + ".service"
)

// install copies the program into dir (0755, made fresh) and returns the copy's path. The copy is
// written beside its final name and renamed over it, so a running service is never half-replaced.
func install(src, dir string) (string, error) {
	if err := os.MkdirAll(dir, 0o755); err != nil {
		return "", err
	}
	if err := os.Chmod(dir, 0o755); err != nil {
		return "", err
	}
	dst := filepath.Join(dir, Name+exeSuffix())
	if src == dst {
		return dst, nil
	}
	in, err := os.Open(src)
	if err != nil {
		return "", err
	}
	defer in.Close()
	tmp, err := os.CreateTemp(dir, "."+Name+"-*")
	if err != nil {
		return "", err
	}
	defer os.Remove(tmp.Name())
	if _, err := io.Copy(tmp, in); err != nil {
		tmp.Close()
		return "", err
	}
	if err := tmp.Chmod(0o755); err != nil {
		tmp.Close()
		return "", err
	}
	if err := tmp.Close(); err != nil {
		return "", err
	}
	return dst, os.Rename(tmp.Name(), dst)
}

// exeSuffix is what Windows needs on a program's name to start it.
func exeSuffix() string {
	if runtime.GOOS == "windows" {
		return ".exe"
	}
	return ""
}
