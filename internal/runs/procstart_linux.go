package runs

import (
	"os"
	"strconv"
	"strings"
)

// procStart is when a process started, in clock ticks since boot (field 22 of /proc/<pid>/stat). Linux runs
// packs in Docker; this keeps PackExec and its tests the same on every unix.
func procStart(pid int) (int64, bool) {
	b, err := os.ReadFile("/proc/" + strconv.Itoa(pid) + "/stat")
	if err != nil {
		return 0, false
	}
	s := string(b)
	i := strings.LastIndexByte(s, ')') // the command name may hold spaces and parentheses
	if i < 0 {
		return 0, false
	}
	f := strings.Fields(s[i+1:])
	if len(f) < 20 {
		return 0, false
	}
	v, err := strconv.ParseInt(f[19], 10, 64) // field 22 counted from the state, field 3
	return v, err == nil && v > 0
}
