package host

import (
	"context"
	"os/exec"
	"strings"
	"time"

	"golang.org/x/sys/unix"

	"github.com/ligaxai/ligax-node/protocol"
)

// System is what a Mac joins with: its macOS, its chip (whose GPU shares the machine's memory), and
// whether it is a laptop. Never anything about its owner.
func System(ctx context.Context) protocol.System {
	s := protocol.System{OS: "darwin", Arch: Arch(), SharedMemory: ptr(true)}
	ctx, cancel := context.WithTimeout(ctx, 5*time.Second)
	defer cancel()
	if v, err := exec.CommandContext(ctx, "/usr/bin/sw_vers", "-productVersion").Output(); err == nil {
		s.OSName = "macOS " + strings.TrimSpace(string(v))
	}
	s.GPU = Chip() // "Apple M1 Max": the GPU is the chip's
	if out, err := exec.CommandContext(ctx, "/usr/bin/pmset", "-g", "batt").Output(); err == nil {
		s.IsLaptop = ptr(strings.Contains(string(out), "InternalBattery"))
	}
	return s
}

// Chip is the Mac's chip ("Apple M1 Max"), which is also its GPU.
func Chip() string {
	chip, err := unix.Sysctl("machdep.cpu.brand_string")
	if err != nil {
		return ""
	}
	return strings.TrimSpace(chip)
}

// Meminfo is the Mac's memory: the total, and what a new program can take, from the system's own "memory
// free percentage" (kern.memorystatus_level, what memory_pressure reports), the figure macOS itself judges
// memory pressure by. It is more than the free pages and less than free plus everything reclaimable, since
// macOS keeps much of the memory programs gave back compressed.
func Meminfo() (total, available uint64, ok bool) {
	total, err := unix.SysctlUint64("hw.memsize")
	if err != nil || total == 0 {
		return 0, 0, false
	}
	level, err := unix.SysctlUint32("kern.memorystatus_level")
	if err != nil || level > 100 {
		return 0, 0, false
	}
	return total, total / 100 * uint64(level), true
}

// DiskFree is the space the program's user may still write in dir's file system.
func DiskFree(dir string) *uint64 {
	var s unix.Statfs_t
	if unix.Statfs(dir, &s) != nil {
		return nil
	}
	return ptr(s.Bavail * uint64(s.Bsize))
}

// Pressure is Linux's; macOS's own measure is already in Meminfo's available.
func Pressure() *float64 { return nil }

// Read takes one reading. A Mac's GPU shares the machine's memory, so the host's figures are the GPU's;
// its use and temperature need root (powermetrics), so they are left out.
func Read(_ context.Context, disk string) Readings {
	r := Readings{DiskFree: DiskFree(disk)}
	if total, avail, ok := Meminfo(); ok {
		r.MemoryTotal, r.MemoryFree, r.MemorySource = ptr(total), ptr(avail), ptr("host")
		r.MemoryOthers = ptr(total - min(avail, total))
	}
	return r
}
