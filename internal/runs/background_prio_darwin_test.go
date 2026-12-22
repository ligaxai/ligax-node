package runs

import "syscall"

// threadPriority reads the calling thread's background band: PRIO_DARWIN_BG reads back as 1.
func threadPriority() (int, bool) {
	p, err := syscall.Getpriority(prioDarwinThread, 0)
	return p, err == nil
}
