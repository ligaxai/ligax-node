//go:build windows

package runs

import "errors"

// killRecorded has nothing to do on Windows: a pack runs in a Job Object that ends with the program that
// started it (engine/proc_windows.go), so no pack outlives a program that was killed.
func killRecorded(string) {}

// PackExec is a Mac's (Native.Exe); Windows packs start directly.
func PackExec([]string) error { return errors.New("pack-exec is not used on Windows") }
