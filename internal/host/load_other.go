//go:build !darwin && !linux

package host

func loadavg1() (float64, bool) { return 0, false }
