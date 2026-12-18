//go:build windows

package main

import "os/exec"

// On Windows the program runs every pack in a Job Object with kill-on-close (engine/SPEC.md rule 6), and
// llama-server, started by the pack, is in that same job: when the pack ends, so does it.
func ownGroup(*exec.Cmd) {}

// politeStop has no signal to send on Windows; llama-server holds no state worth a polite end, and
// the proxy in front of it has already let running answers finish.
func politeStop(cmd *exec.Cmd) { killGroup(cmd) }

func killGroup(cmd *exec.Cmd) {
	if cmd.Process != nil {
		_ = cmd.Process.Kill()
	}
}
