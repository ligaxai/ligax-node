//go:build !windows

package state

// narrow is Windows only: on Unix the 0700 mode is the whole rule.
func narrow(string) error { return nil }

func programData() string { return "" }
