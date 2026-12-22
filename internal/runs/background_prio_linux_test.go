package runs

import "syscall"

// threadPriority reads the calling thread's nice value (the raw syscall's 20-nice form; only change counts).
func threadPriority() (int, bool) {
	p, err := syscall.Getpriority(syscall.PRIO_PROCESS, syscall.Gettid())
	return p, err == nil
}
