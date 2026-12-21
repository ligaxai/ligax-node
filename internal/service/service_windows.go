//go:build windows

package service

import (
	"errors"
	"fmt"
	"os"
	"path/filepath"
	"time"

	"golang.org/x/sys/windows"
	"golang.org/x/sys/windows/svc"
	"golang.org/x/sys/windows/svc/mgr"

	"github.com/ligaxai/ligax-node/internal/state"
)

// Service is a Windows service (R6a.8). It runs as its own virtual account, NT SERVICE\ligax-node,
// not LocalSystem: the account owns the state folder and nothing else, so a fault in the program or
// a pack cannot act as the whole machine. It starts with Windows, before anyone signs in.
type Service struct {
	System   bool // always true: installing needs an administrator
	Exe      string
	StateDir string
	BinDir   string // %ProgramFiles%\LigaX\ligax-node: only administrators may change what the service runs
}

var errNotAdmin = errors.New("installing the service needs an administrator: run PowerShell as administrator")

func Default(stateDir string) (*Service, error) {
	exe, err := os.Executable()
	if err != nil {
		return nil, err
	}
	if exe, err = filepath.EvalSymlinks(exe); err != nil {
		return nil, err
	}
	if !windows.GetCurrentProcessToken().IsElevated() {
		return nil, errNotAdmin
	}
	// The service always reads %ProgramData%\ligax-node; a join kept elsewhere would leave it with
	// nothing to run.
	if os.Getenv("LIGAX_NODE_STATE") != "" {
		return nil, errors.New("LIGAX_NODE_STATE is for testing; the Windows service keeps its state in %ProgramData%\\ligax-node")
	}
	pf := os.Getenv("ProgramFiles")
	if pf == "" {
		pf = `C:\Program Files`
	}
	return &Service{System: true, Exe: exe, StateDir: stateDir, BinDir: filepath.Join(pf, "LigaX", "ligax-node")}, nil
}

// Install copies the program where only administrators can write, then creates and starts the
// service. It restarts after a crash; a stop it reports itself (removed, or told to stop) is final,
// which is how a removed machine stays stopped.
func (s *Service) Install() error {
	m, err := mgr.Connect()
	if err != nil {
		return err
	}
	defer m.Disconnect()
	old, oerr := m.OpenService(Name)
	if oerr == nil {
		// Joined again: stop the old service first, or Windows refuses to replace its running program.
		_ = stopAndWait(old)
	}
	exe, err := install(s.Exe, s.BinDir)
	if err != nil {
		if old != nil {
			old.Close()
		}
		return fmt.Errorf("copying the program to %s: %w", s.BinDir, err)
	}
	s.Exe = exe

	cfg := mgr.Config{
		DisplayName:      "LigaX node",
		Description:      "This machine's link to LigaX: runs the models and training that LigaX orders here.",
		StartType:        mgr.StartAutomatic,
		DelayedAutoStart: true, // after the network and the GPU driver
		ServiceStartName: state.ServiceAccount,
		SidType:          windows.SERVICE_SID_TYPE_UNRESTRICTED,
	}
	var sv *mgr.Service
	if oerr == nil {
		// UpdateConfig sends every field as it is, so start from the service's own (a ServiceType of
		// 0 is refused by ChangeServiceConfig).
		sv = old
		cur, err := sv.Config()
		if err != nil {
			sv.Close()
			return err
		}
		cur.BinaryPathName = `"` + exe + `" run`
		cur.DisplayName, cur.Description = cfg.DisplayName, cfg.Description
		cur.StartType, cur.DelayedAutoStart = cfg.StartType, cfg.DelayedAutoStart
		cur.ServiceStartName, cur.SidType = cfg.ServiceStartName, cfg.SidType
		if err := sv.UpdateConfig(cur); err != nil {
			sv.Close()
			return err
		}
	} else if sv, err = m.CreateService(Name, exe, cfg, "run"); err != nil {
		return err
	}
	defer sv.Close()
	restart := mgr.RecoveryAction{Type: mgr.ServiceRestart, Delay: 10 * time.Second}
	if err := sv.SetRecoveryActions([]mgr.RecoveryAction{restart, restart, restart}, 24*60*60); err != nil {
		return err
	}
	// Only a crash counts: a stop the program reports itself, with exit code 3 after a removal, does not.
	if err := sv.SetRecoveryActionsOnNonCrashFailures(false); err != nil {
		return err
	}
	// The account exists now: open the store again so its folder grants the account, and only it.
	if _, err := state.Open(s.StateDir); err != nil {
		return err
	}
	return sv.Start()
}

func (s *Service) Restart() error {
	m, err := mgr.Connect()
	if err != nil {
		return err
	}
	defer m.Disconnect()
	sv, err := m.OpenService(Name)
	if err != nil {
		return err
	}
	defer sv.Close()
	if err := stopAndWait(sv); err != nil {
		return err
	}
	return sv.Start()
}

func (s *Service) Installed() bool {
	m, err := mgr.Connect()
	if err != nil {
		return false
	}
	defer m.Disconnect()
	sv, err := m.OpenService(Name)
	if err != nil {
		return false
	}
	sv.Close()
	return true
}

// Uninstall stops and deletes the service and its copy of the program. It leaves the machine's state
// to `leave`.
func (s *Service) Uninstall() error {
	m, err := mgr.Connect()
	if err != nil {
		return err
	}
	defer m.Disconnect()
	sv, err := m.OpenService(Name)
	if err != nil {
		return nil // not installed
	}
	_ = stopAndWait(sv)
	err = sv.Delete()
	sv.Close()
	if err != nil {
		return err
	}
	// The running program may be this very copy; Windows will not delete it then, and `uninstall`
	// prints the path to delete by hand.
	_ = os.Remove(filepath.Join(s.BinDir, Name+exeSuffix()))
	_ = os.Remove(s.BinDir)
	return nil
}

func (s *Service) Note() string {
	return "Started as a Windows service. It starts with Windows. `ligax-node status` shows when it is approved."
}

// stopAndWait asks the service to stop and waits for it, up to the 30 s a pack has to stop plus a margin.
func stopAndWait(sv *mgr.Service) error {
	st, err := sv.Query()
	if err != nil || st.State == svc.Stopped {
		return err
	}
	if _, err := sv.Control(svc.Stop); err != nil {
		return err
	}
	for deadline := time.Now().Add(40 * time.Second); time.Now().Before(deadline); time.Sleep(300 * time.Millisecond) {
		if st, err = sv.Query(); err != nil || st.State == svc.Stopped {
			return err
		}
	}
	return errors.New("the service did not stop in time")
}

// Preflight has nothing to check here: Program Files is administrators' only, and Install sets the
// state folder's own rights.
func (s *Service) Preflight() error { return nil }
