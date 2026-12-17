// Package service installs the program as a systemd service on Linux, so it starts with the machine
// and comes back after a crash. Run as root it is a system service; otherwise the user's own, which
// needs no administrator but runs only while the user is logged in unless lingering is on.
package service

import (
	"errors"
	"fmt"
	"io"
	"os"
	"os/exec"
	"path/filepath"
	"runtime"
	"strings"
)

const Name = "ligax-node"

// ExitRemoved is the run's exit status when the machine was removed: systemd must not restart it.
const ExitRemoved = 3

var ErrUnsupported = errors.New("installing a service is Linux only in this version; start `ligax-node run` yourself")

// Runner runs systemctl; tests replace it.
type Runner func(name string, args ...string) error

type Service struct {
	System   bool   // a system service (root) rather than the user's
	Exe      string // absolute path of this program
	StateDir string
	UnitDir  string
	// BinDir, for a system service, is where the program is copied before the unit points at it.
	BinDir string
	Run    Runner
}

// SystemState and SystemBin are where a root-installed service keeps its state and its program.
const (
	SystemState = "/var/lib/ligax-node"
	SystemBin   = "/usr/local/lib/ligax-node"
	SystemUnit  = "/etc/systemd/system/" + Name + ".service"
)

// Default is the service for this program, as this user.
func Default(stateDir string) (*Service, error) {
	if runtime.GOOS != "linux" {
		return nil, ErrUnsupported
	}
	exe, err := os.Executable()
	if err != nil {
		return nil, err
	}
	if exe, err = filepath.EvalSymlinks(exe); err != nil {
		return nil, err
	}
	s := &Service{System: os.Geteuid() == 0, Exe: exe, StateDir: stateDir, Run: systemctl}
	if s.System {
		s.UnitDir, s.BinDir = "/etc/systemd/system", SystemBin
	} else {
		dir := os.Getenv("XDG_CONFIG_HOME")
		if dir == "" {
			home, err := os.UserHomeDir()
			if err != nil {
				return nil, err
			}
			dir = filepath.Join(home, ".config")
		}
		s.UnitDir = filepath.Join(dir, "systemd", "user")
	}
	return s, nil
}

func (s *Service) path() string { return filepath.Join(s.UnitDir, Name+".service") }

// Unit is the service file. Paths are quoted for systemd, which splits ExecStart on spaces.
func (s *Service) Unit() string {
	target := "default.target"
	if s.System {
		target = "multi-user.target"
	}
	return strings.Join([]string{
		"[Unit]",
		"Description=ligax-node: this machine's link to LigaX",
		"After=network-online.target",
		"Wants=network-online.target",
		"",
		"[Service]",
		"ExecStart=" + quote(s.Exe) + " run",
		"Environment=" + quoteEnv("LIGAX_NODE_STATE="+s.StateDir),
		"Restart=on-failure",
		"RestartSec=10",
		fmt.Sprintf("RestartPreventExitStatus=%d", ExitRemoved),
		"NoNewPrivileges=yes",
		"PrivateTmp=yes",
		"UMask=0077",
	}, "\n") + s.hardening() + strings.Join([]string{
		"",
		"[Install]",
		"WantedBy=" + target,
		"",
	}, "\n")
}

// hardening is for a system service: it runs as root, so it may write only its own folder.
func (s *Service) hardening() string {
	if !s.System {
		return "\n"
	}
	return "\nProtectSystem=strict\nProtectHome=yes\nReadWritePaths=" + quote(s.StateDir) + "\n"
}

// quoteEnv is for Environment=, which expands % specifiers but not $.
func quoteEnv(s string) string {
	r := strings.NewReplacer(`\`, `\\`, `"`, `\"`, "%", "%%")
	return `"` + r.Replace(s) + `"`
}

func quote(s string) string {
	r := strings.NewReplacer(`\`, `\\`, `"`, `\"`, "%", "%%", "$", "$$")
	return `"` + r.Replace(s) + `"`
}

func (s *Service) ctl(args ...string) error {
	if !s.System {
		args = append([]string{"--user"}, args...)
	}
	return s.Run("systemctl", args...)
}

// Install writes the unit and starts the service.
func (s *Service) Install() error {
	if strings.ContainsAny(s.Exe+s.StateDir, "\n\r") {
		return errors.New("the program's path holds a line break")
	}
	if s.System {
		// The unit runs as root whatever file sits at ExecStart. One started from a user's download
		// folder would let that user swap it and be root at the next restart, so a system service
		// runs a copy in a folder only root can write.
		exe, err := install(s.Exe, s.BinDir)
		if err != nil {
			return fmt.Errorf("copying the program to %s: %w", s.BinDir, err)
		}
		s.Exe = exe
	}
	if err := os.MkdirAll(s.UnitDir, 0o755); err != nil {
		return err
	}
	if err := os.WriteFile(s.path(), []byte(s.Unit()), 0o644); err != nil {
		return err
	}
	if err := s.ctl("daemon-reload"); err != nil {
		return err
	}
	return s.ctl("enable", "--now", Name+".service")
}

// Restart picks up a new join (the service may be waiting for one already).
func (s *Service) Restart() error { return s.ctl("restart", Name+".service") }

// Installed says whether the unit file exists.
func (s *Service) Installed() bool {
	_, err := os.Stat(s.path())
	return err == nil
}

// Uninstall stops the service and removes its unit. It leaves the machine's state to `leave`.
func (s *Service) Uninstall() error {
	if !s.Installed() {
		return nil
	}
	if err := s.ctl("disable", "--now", Name+".service"); err != nil {
		return err
	}
	if err := os.Remove(s.path()); err != nil && !errors.Is(err, os.ErrNotExist) {
		return err
	}
	if s.System && s.BinDir != "" {
		if err := os.Remove(filepath.Join(s.BinDir, Name)); err != nil && !errors.Is(err, os.ErrNotExist) {
			return err
		}
		os.Remove(s.BinDir) // only if empty
	}
	return s.ctl("daemon-reload")
}

// install copies the program into dir (0755, made fresh) and returns the copy's path. The copy is
// written beside its final name and renamed over it, so a running service is never half-replaced.
func install(src, dir string) (string, error) {
	if err := os.MkdirAll(dir, 0o755); err != nil {
		return "", err
	}
	if err := os.Chmod(dir, 0o755); err != nil {
		return "", err
	}
	dst := filepath.Join(dir, Name)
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

func systemctl(name string, args ...string) error {
	out, err := exec.Command(name, args...).CombinedOutput()
	if err != nil {
		return fmt.Errorf("%s %s: %w: %s", name, strings.Join(args, " "), err, strings.TrimSpace(string(out)))
	}
	return nil
}
