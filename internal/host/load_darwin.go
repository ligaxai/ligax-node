package host

import (
	"encoding/binary"

	"golang.org/x/sys/unix"
)

// loadavg1 reads vm.loadavg: struct loadavg { fixpt_t ldavg[3]; long fscale; }, the long aligned to 8.
func loadavg1() (float64, bool) {
	b, err := unix.SysctlRaw("vm.loadavg")
	if err != nil || len(b) < 24 {
		return 0, false
	}
	one := binary.LittleEndian.Uint32(b[0:4])
	scale := binary.LittleEndian.Uint64(b[16:24])
	if scale == 0 {
		return 0, false
	}
	return float64(one) / float64(scale), true
}
