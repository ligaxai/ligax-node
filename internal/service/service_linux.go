//go:build linux

package service

import (
	"errors"
	"fmt"
	"os"
	"os/exec"
	"path/filepath"
	"runtime"
	"strings"
	"syscall"
)

type Service struct {
	System   bool   // a system service (root) rather than the user's
	Exe      string // absolute path of this program
	StateDir string
	UnitDir  string
	// BinDir, for a system service, is where the program is copied before the unit points at it.
	BinDir string
	// Owner reads a folder's owner and mode for the check that only root can change BinDir and the folders
	// above it; nil skips it (tests, whose folders are their own).
	Owner fileOwner
	Run   Runner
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
		s.UnitDir, s.BinDir, s.Owner = "/etc/systemd/system", SystemBin, lstatOwner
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
		if s.Owner != nil {
			if err := chainProblem(s.BinDir, s.Owner); err != nil {
				os.Remove(exe) // never left where a user could swap it for the unit to run
				return fmt.Errorf("the service was not installed: %w", err)
			}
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

// Note is what `join` prints once the service has started.
func (s *Service) Note() string {
	if !s.System {
		return "Started as this user's service. It runs while this user is logged in, unless an administrator " +
			"runs `loginctl enable-linger " + os.Getenv("USER") + "`."
	}
	return "Started as a system service. `ligax-node status` shows when it is approved."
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

func systemctl(name string, args ...string) error {
	out, err := exec.Command(name, args...).CombinedOutput()
	if err != nil {
		return fmt.Errorf("%s %s: %w: %s", name, strings.Join(args, " "), err, strings.TrimSpace(string(out)))
	}
	return nil
}

// lstatOwner is fileOwner from the file system, never following a final link.
func lstatOwner(path string) (uint32, os.FileMode, error) {
	info, err := os.Lstat(path)
	if err != nil {
		return 0, 0, err
	}
	st, ok := info.Sys().(*syscall.Stat_t)
	if !ok {
		return 0, 0, fmt.Errorf("%s: the owner cannot be read", path)
	}
	return st.Uid, info.Mode(), nil
}
