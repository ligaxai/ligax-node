//go:build !windows

package engine

import (
	"os/exec"
	"syscall"
)

// ownGroup starts the pack in its own process group, so a kill reaches every process it started
// (vLLM workers, data loaders), not only the first.
func ownGroup(cmd *exec.Cmd) { cmd.SysProcAttr = &syscall.SysProcAttr{Setpgid: true} }

func killGroup(cmd *exec.Cmd) {
	if cmd.Process == nil {
		return
	}
	_ = syscall.Kill(-cmd.Process.Pid, syscall.SIGKILL)
	_ = cmd.Process.Kill()
}

// started and release matter on Windows only (its Job Object); a process group needs neither, and the
// memory limit is not enforced here (Pack.MemoryLimit).
func started(*exec.Cmd, uint64) error { return nil }

func release(*exec.Cmd) {}
