package runs

import "syscall"

// setpriority(PRIO_DARWIN_THREAD, 0, PRIO_DARWIN_BG) puts the calling thread in the background band
// (sys/resource.h). What runs on it is lowered: copying the body, hashing it and writing the file, the
// download's main cost. Under HTTP/2 the socket reads, TLS and the dial run on net/http's own goroutines,
// so the network share itself is not throttled.
const (
	prioDarwinThread = 3
	prioDarwinBG     = 0x1000
)

func lowerThread() { _ = syscall.Setpriority(prioDarwinThread, 0, prioDarwinBG) }
