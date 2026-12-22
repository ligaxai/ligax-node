package runs

import "syscall"

// Linux keeps nice and the I/O class per thread: nice 10 for the CPU, and the idle I/O class, which
// reads and writes only when no other program wants the disk (ioprio_set(2)).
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
