package runs

import "golang.org/x/sys/unix"

// procStart is when a process started, in microseconds since 1970, from the kernel's own record.
func procStart(pid int) (int64, bool) {
	k, err := unix.SysctlKinfoProc("kern.proc.pid", pid)
	if err != nil || k.Proc.P_pid != int32(pid) {
		return 0, false
	}
	t := k.Proc.P_starttime
	us := int64(t.Sec)*1_000_000 + int64(t.Usec)
	return us, us > 0
}
