//go:build !darwin && !linux

package runs

func threadPriority() (int, bool) { return 0, false }
