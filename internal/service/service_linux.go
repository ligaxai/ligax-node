//go:build linux

package service

import (
	"errors"
	"fmt"
	"os"
	"os/exec"
	"os/user"
	"path/filepath"
	"runtime"
	"strconv"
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
	// FS reads folders for the check that only root can change BinDir and the folders above it; nil skips
	// it (tests, whose folders are their own).
	FS  *chainFS
	Run Runner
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
		s.UnitDir, s.BinDir, s.FS = "/etc/systemd/system", SystemBin, &hostFS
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
		"UMask=0077",
	}, "\n") + s.hardening() + strings.Join([]string{
		"",
		"[Install]",
		"WantedBy=" + target,
		"",
	}, "\n")
}

// hardening is for a system service: it runs as root, so it may write only its own folder.
//
// PrivateTmp is here too, never in a user service. A user's systemd can give a service its own /tmp only
// inside an unprivileged user namespace, and from there connecting to the model server's socket is refused
// ("connect: permission denied" on Ubuntu 24.04, whose AppArmor restricts unprivileged user namespaces): the
// socket is the container's, made outside that namespace. Every chat to a model served by a user service
// then failed as model_error while training worked (found on dev, 2026-12-23). Root's PrivateTmp is a plain
// mount namespace and has no such effect.
func (s *Service) hardening() string {
	if !s.System {
		return "\n"
	}
	return "\nPrivateTmp=yes\nProtectSystem=strict\nProtectHome=yes\nReadWritePaths=" + quote(s.StateDir) + "\n"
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
		// Checked before root writes, changes or deletes anything there: a folder a user swapped for a
		// link would otherwise take root's chmod and copy wherever it points.
		if err := s.Preflight(); err != nil {
			return err
		}
		exe, err := install(s.Exe, s.BinDir)
		if err != nil {
			return fmt.Errorf("copying the program to %s: %w", s.BinDir, err)
		}
		if s.FS != nil {
			if err := s.FS.binProblem(s.BinDir); err != nil {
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

// Preflight says why the service could not be installed safely, before anything is written: `join`
// asks it before asking LigaX, so a machine is never approved only to be refused afterwards.
func (s *Service) Preflight() error {
	if !s.System || s.FS == nil {
		return nil
	}
	if err := s.FS.binProblem(s.BinDir); err != nil {
		return fmt.Errorf("the program cannot be kept safely: %w. Ask the machine's administrator to make it root's and writable by root only, then run the command again", err)
	}
	return nil
}

// hostFS is chainFS on this machine.
var hostFS = chainFS{
	Lstat: func(path string) (pathFacts, error) {
		info, err := os.Lstat(path)
		if err != nil {
			return pathFacts{}, err
		}
		st, ok := info.Sys().(*syscall.Stat_t)
		if !ok {
			return pathFacts{}, fmt.Errorf("%s: the owner cannot be read", path)
		}
		return pathFacts{UID: st.Uid, GID: st.Gid, Mode: info.Mode()}, nil
	},
	Resolve: filepath.EvalSymlinks,
	Group: func(gid uint32) string {
		g, err := user.LookupGroupId(strconv.FormatUint(uint64(gid), 10))
		if err != nil {
			return ""
		}
		return g.Name
	},
}
