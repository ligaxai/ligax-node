// Package service installs the program as a systemd service on Linux, so it starts with the machine
// and comes back after a crash. Run as root it is a system service; otherwise the user's own, which
// needs no administrator but runs only while the user is logged in unless lingering is on.
package service

import (
	"errors"
	"fmt"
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
	Run      Runner
}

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
		s.UnitDir = "/etc/systemd/system"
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
		"Environment=" + quote("LIGAX_NODE_STATE="+s.StateDir),
		"Restart=on-failure",
		"RestartSec=10",
		fmt.Sprintf("RestartPreventExitStatus=%d", ExitRemoved),
		"NoNewPrivileges=yes",
		"PrivateTmp=yes",
		"UMask=0077",
		"",
		"[Install]",
		"WantedBy=" + target,
		"",
	}, "\n")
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
	return s.ctl("daemon-reload")
}

func systemctl(name string, args ...string) error {
	out, err := exec.Command(name, args...).CombinedOutput()
	if err != nil {
		return fmt.Errorf("%s %s: %w: %s", name, strings.Join(args, " "), err, strings.TrimSpace(string(out)))
	}
	return nil
}
