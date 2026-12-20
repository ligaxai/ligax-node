//go:build !windows

package engine

import (
	"errors"
	"os"
	"os/exec"
	"syscall"
)

// ownGroup starts the pack in its own process group, so a kill reaches every process it started
// (vLLM workers, data loaders), not only the first.
func ownGroup(cmd *exec.Cmd) { cmd.SysProcAttr = &syscall.SysProcAttr{Setpgid: true} }

// killGroup ends the pack, its group, and on a Mac every process descended from it that left the group
// (setsid): those are found before anything is killed, while the pack is still their ancestor.
func killGroup(cmd *exec.Cmd) {
	if cmd.Process == nil {
		return
	}
	others := descendants(cmd.Process.Pid)
	_ = syscall.Kill(-cmd.Process.Pid, syscall.SIGKILL)
	_ = cmd.Process.Kill()
	for _, pid := range others {
		_ = syscall.Kill(pid, syscall.SIGKILL)
	}
}

// started matters on Windows only (its Job Object); a process group needs nothing at the start, and the
// memory limit is not enforced here (Pack.MemoryLimit).
func started(*exec.Cmd, uint64) error { return nil }

// release ends whatever the pack left in its group once the pack itself has been waited for, as closing the
// job does on Windows: a pack that exits normally must not leave a child working on in the run's folders.
// It runs straight after the wait: a group id is not handed out again while any member is alive, and pids
// are given out in turn, so in that moment the group is the pack's or no one's.
func release(cmd *exec.Cmd) {
	if cmd.Process != nil {
		_ = syscall.Kill(-cmd.Process.Pid, syscall.SIGKILL)
	}
}

// passListener refuses: only Windows hands a pack its socket this way (Pack.Listener).
func passListener(*exec.Cmd, *os.File) (string, error) {
	return "", errors.New("a listener is handed to a pack only on Windows: a Mac's goes through pack-exec")
}
