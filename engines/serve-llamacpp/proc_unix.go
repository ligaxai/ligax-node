//go:build !windows

package main

import (
	"os/exec"
	"syscall"
)

// ownGroup leaves llama-server in the pack's own process group, on purpose: the program ends a pack
// by killing that group (engine/SPEC.md rule 6), so llama-server can never outlive the pack, even
// when the pack is killed mid-stop. On Linux it is also killed if the pack dies first.
func ownGroup(cmd *exec.Cmd) { cmd.SysProcAttr = parentDeath() }

// politeStop asks llama-server alone to stop; the pack itself keeps running to report.
func politeStop(cmd *exec.Cmd) {
	if cmd.Process != nil {
		_ = cmd.Process.Signal(syscall.SIGTERM)
	}
}

func killGroup(cmd *exec.Cmd) {
	if cmd.Process != nil {
		_ = cmd.Process.Kill()
	}
}
