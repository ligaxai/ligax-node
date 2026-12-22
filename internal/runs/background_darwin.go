package runs

import "syscall"

// setpriority(PRIO_DARWIN_THREAD, 0, PRIO_DARWIN_BG) puts the calling thread in the background band:
// its CPU, disk and network are throttled behind everything the person runs (sys/resource.h).
const (
	prioDarwinThread = 3
	prioDarwinBG     = 0x1000
)

func lowerThread() { _ = syscall.Setpriority(prioDarwinThread, 0, prioDarwinBG) }
