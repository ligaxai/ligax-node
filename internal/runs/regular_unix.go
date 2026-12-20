//go:build unix

package runs

import "syscall"

// openFlags: O_NONBLOCK keeps the open itself from waiting on a FIFO; it changes nothing for a file. Links are
// the root's to judge (os.Root follows one only while it stays inside the output folder), so O_NOFOLLOW here
// changes nothing; it is kept as the plain intent.
const openFlags = syscall.O_NOFOLLOW | syscall.O_NONBLOCK
