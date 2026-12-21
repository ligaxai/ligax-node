// Package service installs the program so it starts on its own and comes back after a crash: a
// systemd service on Linux (service_linux.go), a LaunchAgent on a Mac (service_darwin.go), a Windows
// service (service_windows.go). Elsewhere Default says ErrUnsupported.
package service

import (
	"errors"
	"fmt"
	"io"
	"os"
	"path"
	"path/filepath"
	"runtime"
)

const Name = "ligax-node"

// ExitRemoved is the run's exit status when the machine was removed: no service manager restarts it.
const ExitRemoved = 3

var ErrUnsupported = errors.New("installing a service is not supported on this system; start `ligax-node run` yourself")

// Runner runs systemctl or launchctl; tests replace it.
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

// pathFacts is what the root-only check needs of one path, read without following a final link.
type pathFacts struct {
	UID, GID uint32
	Mode     os.FileMode
}

// chainFS reads the file system for the root-only check; tests give it a made-up one.
type chainFS struct {
	Lstat   func(path string) (pathFacts, error)
	Resolve func(path string) (string, error) // every link followed (filepath.EvalSymlinks)
	Group   func(gid uint32) string           // the group's name, "" when unknown
}

// rootOnly says whether only root can change what f describes. A folder its group may write is
// accepted only for root's group and Debian's "staff", which Debian makes root's equal: /usr/local
// there is root:staff 2775 out of the box.
func (c chainFS) rootOnly(f pathFacts) bool {
	if f.UID != 0 || f.Mode.Perm()&0o002 != 0 {
		return false
	}
	return f.Mode.Perm()&0o020 == 0 || f.GID == 0 || c.Group(f.GID) == "staff"
}

// binProblem says why dir cannot safely hold the program a root service runs, or nil when it can. A
// root service runs the program kept in dir, so anyone who could change dir, or a folder above it,
// could swap the program and be root at the next start (security review 2026-12-21: some machines
// hand /usr/local to their main user). dir itself, when it exists, must be a real folder of root's;
// a folder above it may be a link of root's (on OSTree systems /usr/local is one) when where it
// leads passes the same test. Checked before anything is written there, and again after.
func (c chainFS) binProblem(dir string) error {
	dir = path.Clean(dir)
	if f, err := c.Lstat(dir); err == nil {
		if f.Mode&os.ModeSymlink != 0 {
			return fmt.Errorf("%s is a link; the program is only kept in a real folder", dir)
		}
		if !c.rootOnly(f) {
			return fmt.Errorf("%s can be changed by users other than root, who could swap the program", dir)
		}
	} else if !errors.Is(err, os.ErrNotExist) {
		return err
	}
	return c.chainProblem(path.Dir(dir), 0)
}

// chainProblem walks dir and every folder above it. The paths are Linux ones, the only system with a root
// service that keeps its own copy, so they are walked with slash-only path, not filepath: the same answer
// on every system the tests run on (filepath on Windows would turn /usr/local into \usr\local).
func (c chainFS) chainProblem(dir string, depth int) error {
	if depth > 8 {
		return fmt.Errorf("%s leads through too many links", dir)
	}
	for p := path.Clean(dir); ; p = path.Dir(p) {
		f, err := c.Lstat(p)
		if err != nil {
			return err
		}
		if f.Mode&os.ModeSymlink != 0 {
			if f.UID != 0 {
				return fmt.Errorf("%s is a link another user than root made, who could point it elsewhere", p)
			}
			to, err := c.Resolve(p)
			if err != nil {
				return err
			}
			if err := c.chainProblem(to, depth+1); err != nil {
				return err
			}
		} else if !c.rootOnly(f) {
			return fmt.Errorf("%s can be changed by users other than root, who could swap the program", p)
		}
		if p == path.Dir(p) {
			return nil
		}
	}
}
