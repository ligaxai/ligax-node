//go:build windows

package engine

import "os/exec"

// On Windows a pack's children are not in a group the program can kill here. M3 runs packs in a Job
// Object with kill-on-close; until then the program kills the pack itself, and stops waiting for
// output a short time after it exits (see read), so a child cannot hold a run open.
func ownGroup(*exec.Cmd) {}

func killGroup(cmd *exec.Cmd) {
	if cmd.Process != nil {
		_ = cmd.Process.Kill()
	}
}
