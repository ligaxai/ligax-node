//go:build !darwin && !linux

package runs

// Windows: a thread's priority is set through the Win32 API, which this build does not link; the
// download runs at normal priority there.
func lowerThread() {}
