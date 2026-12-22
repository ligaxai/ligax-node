package runs

import "syscall"

// Linux keeps nice and the I/O class per thread: nice 10 for the copying and hashing, and the idle I/O
// class for the thread's own reads (ioprio_set(2)). Buffered writes reach the disk through the kernel's
// writeback, and HTTP/2 reads run on net/http's goroutines: neither is lowered.
const (
	ioprioWhoProcess = 1
	ioprioClassIdle  = 3
	ioprioClassShift = 13
)

func lowerThread() {
	tid := syscall.Gettid()
	_ = syscall.Setpriority(syscall.PRIO_PROCESS, tid, 10)
	_, _, _ = syscall.Syscall(syscall.SYS_IOPRIO_SET, ioprioWhoProcess, uintptr(tid), ioprioClassIdle<<ioprioClassShift)
}
