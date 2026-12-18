//go:build !linux && !darwin && !windows

package host

// OnMains cannot tell on this system.
func OnMains() *bool { return nil }
