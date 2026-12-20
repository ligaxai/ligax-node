//go:build unix

package runs

import "syscall"

// openFlags: never through a symbolic link at the last step, and O_NONBLOCK keeps the open itself from
// waiting on a FIFO; it changes nothing for a file.
const openFlags = syscall.O_NOFOLLOW | syscall.O_NONBLOCK
