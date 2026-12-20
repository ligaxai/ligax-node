//go:build !windows

package main

import (
	"os"
	"os/exec"
	"testing"
)

// passListener hands a listening socket to the pack as pack-exec does on a Mac: as file descriptor 3.
func passListener(t *testing.T, cmd *exec.Cmd, f *os.File) string {
	t.Helper()
	cmd.ExtraFiles = []*os.File{f}
	return "3"
}
