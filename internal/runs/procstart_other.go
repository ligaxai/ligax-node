//go:build !darwin && !linux && !windows

package runs

// procStart cannot tell on this system: no recorded pack is ever killed, and pack-exec refuses to run.
func procStart(int) (int64, bool) { return 0, false }
