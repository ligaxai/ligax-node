//go:build !darwin

package service

// Removed is called just before the program exits as removed. systemd and Windows' service manager
// see the exit status and do not restart it, so there is nothing to do here.
func Removed() {}
