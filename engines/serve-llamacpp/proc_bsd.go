//go:build !windows && !linux

package main

import "syscall"

// No parent-death signal outside Linux; the program's group kill covers a Mac.
func parentDeath() *syscall.SysProcAttr { return &syscall.SysProcAttr{} }
