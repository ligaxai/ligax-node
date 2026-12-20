//go:build windows

package main

import (
	"os"
	"os/exec"
	"strconv"
	"syscall"
	"testing"

	"golang.org/x/sys/windows"
)

// passListener hands a listening socket to the pack as the program does on Windows: an inheritable handle,
// the only one the pack inherits beyond its standard streams, named by its number.
func passListener(t *testing.T, cmd *exec.Cmd, f *os.File) string {
	t.Helper()
	h := windows.Handle(f.Fd())
	if err := windows.SetHandleInformation(h, windows.HANDLE_FLAG_INHERIT, windows.HANDLE_FLAG_INHERIT); err != nil {
		t.Fatal(err)
	}
	cmd.SysProcAttr = &syscall.SysProcAttr{AdditionalInheritedHandles: []syscall.Handle{syscall.Handle(h)}}
	return strconv.FormatUint(uint64(h), 10)
}
