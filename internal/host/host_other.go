//go:build !linux

package host

import (
	"context"
	"os/exec"
	"runtime"
	"strings"
	"time"

	"github.com/ligaxai/ligax-node/protocol"
)

// On Windows and Mac the program builds and joins; its readings and services come with lane 2's
// work on those systems. Until then it reports what it knows and leaves the rest null.
func System(ctx context.Context) protocol.System {
	s := protocol.System{OS: runtime.GOOS, Arch: Arch()}
	if runtime.GOOS == "darwin" {
		ctx, cancel := context.WithTimeout(ctx, 5*time.Second)
		defer cancel()
		if v, err := exec.CommandContext(ctx, "sw_vers", "-productVersion").Output(); err == nil {
			s.OSName = "macOS " + strings.TrimSpace(string(v))
		}
	}
	if gpus := GPUs(ctx); len(gpus) > 0 {
		s.GPU = gpus[0].Name
	}
	return s
}

func Meminfo() (total, available uint64, ok bool) { return 0, 0, false }

// DiskFree is not read here yet; nil, so a run's disk checks are skipped and the trainer's own hold.
func DiskFree(string) *uint64 { return nil }

func Pressure() *float64 { return nil }

func Read(ctx context.Context, disk string) Readings {
	var r Readings
	if gpus := GPUs(ctx); len(gpus) > 0 {
		g := gpus[0]
		r.GPUUsePct, r.TemperatureC, r.PowerWatts = g.UsePct, g.TempC, g.PowerW
		r.MemoryTotal, r.MemoryFree = g.MemoryTotal, g.MemoryFree
		if g.MemoryTotal != nil {
			r.MemorySource = ptr("gpu")
		}
	}
	return r
}
