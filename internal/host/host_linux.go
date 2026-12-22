//go:build linux

package host

import (
	"bufio"
	"context"
	"os"
	"path/filepath"
	"strconv"
	"strings"
	"sync"
	"syscall"

	"github.com/ligaxai/ligax-node/protocol"
)

// System is what the machine joins with: who it is, never anything about its owner.
func System(ctx context.Context) protocol.System {
	s := protocol.System{OS: "linux", OSName: osName(), Arch: Arch()}
	gpus := GPUs(ctx)
	if len(gpus) > 0 {
		s.GPU = gpus[0].Name
		if len(gpus) > 1 {
			s.GPU += " ×" + strconv.Itoa(len(gpus))
		}
		// No GPU memory of its own: it shares the host's (a DGX Spark, a Jetson).
		s.SharedMemory = ptr(gpus[0].MemoryTotal == nil)
		s.GPUDriver = DriverVersion(ctx)
	}
	s.IsLaptop = ptr(hasBattery())
	return s
}

// Chip is a Mac's; a Linux machine's GPU is its NVIDIA card (GPUs).
func Chip() string { return "" }

// osName is "Ubuntu 24.04", from os-release's NAME and VERSION_ID; PRETTY_NAME carries point
// releases and "LTS", which a person comparing machines does not need.
func osName() string {
	f, err := os.Open("/etc/os-release")
	if err != nil {
		return ""
	}
	defer f.Close()
	kv := map[string]string{}
	sc := bufio.NewScanner(f)
	for sc.Scan() {
		k, v, ok := strings.Cut(sc.Text(), "=")
		if ok {
			kv[k] = strings.Trim(v, `"'`)
		}
	}
	name := strings.TrimSpace(kv["NAME"] + " " + kv["VERSION_ID"])
	if name == "" {
		name = kv["PRETTY_NAME"]
	}
	return name
}

func hasBattery() bool {
	matches, _ := filepath.Glob("/sys/class/power_supply/BAT*")
	return len(matches) > 0
}

// Meminfo reads the host's memory: available is what a new program can take without swapping.
func Meminfo() (total, available uint64, ok bool) {
	f, err := os.Open("/proc/meminfo")
	if err != nil {
		return 0, 0, false
	}
	defer f.Close()
	sc := bufio.NewScanner(f)
	var got int
	for sc.Scan() {
		fields := strings.Fields(sc.Text())
		if len(fields) < 2 {
			continue
		}
		kb, err := strconv.ParseUint(fields[1], 10, 64)
		if err != nil {
			continue
		}
		switch fields[0] {
		case "MemTotal:":
			total, got = kb<<10, got+1
		case "MemAvailable:":
			available, got = kb<<10, got+1
		}
	}
	return total, available, got == 2
}

// Pressure is the share of the last ten seconds some task waited for memory (PSI "some avg10").
func Pressure() *float64 {
	b, err := os.ReadFile("/proc/pressure/memory")
	if err != nil {
		return nil
	}
	for _, line := range strings.Split(string(b), "\n") {
		if !strings.HasPrefix(line, "some ") {
			continue
		}
		for _, f := range strings.Fields(line) {
			if v, ok := strings.CutPrefix(f, "avg10="); ok {
				return num(v)
			}
		}
	}
	return nil
}

// DiskFree is the space a program may still write under path; nil when it cannot be read.
func DiskFree(path string) *uint64 { return diskFree(path) }

func diskFree(path string) *uint64 {
	var st syscall.Statfs_t
	if err := syscall.Statfs(path, &st); err != nil {
		return nil
	}
	return ptr(st.Bavail * uint64(st.Bsize))
}

// cpu keeps the last /proc/stat totals, so cpu_pct is the share since the previous reading.
var cpu struct {
	sync.Mutex
	busy, all uint64
}

func cpuPct() *float64 {
	b, err := os.ReadFile("/proc/stat")
	if err != nil {
		return nil
	}
	line, _, _ := strings.Cut(string(b), "\n")
	f := strings.Fields(line)
	if len(f) < 5 || f[0] != "cpu" {
		return nil
	}
	var all, idle uint64
	for i, s := range f[1:] {
		v, _ := strconv.ParseUint(s, 10, 64)
		all += v
		if i == 3 || i == 4 { // idle, iowait
			idle += v
		}
	}
	cpu.Lock()
	defer cpu.Unlock()
	dAll, dBusy := all-cpu.all, (all-idle)-cpu.busy
	first := cpu.all == 0
	cpu.all, cpu.busy = all, all-idle
	if first || dAll == 0 {
		return nil
	}
	return ptr(float64(dBusy) * 100 / float64(dAll))
}

// Read takes one reading. `disk` is the folder whose free space counts (the program's state folder).
func Read(ctx context.Context, disk string) Readings {
	r := Readings{DiskFree: diskFree(disk), CPUPct: cpuPct(), Pressure: Pressure()}
	total, avail, memOK := Meminfo()
	gpus := GPUs(ctx)
	shared := len(gpus) > 0 && gpus[0].MemoryTotal == nil
	switch {
	case len(gpus) > 0 && !shared:
		g := gpus[0]
		r.MemoryTotal, r.MemoryFree, r.MemorySource = g.MemoryTotal, g.MemoryFree, ptr("gpu")
		if g.MemoryTotal != nil && g.MemoryFree != nil {
			r.MemoryOthers = ptr(*g.MemoryTotal - min(*g.MemoryFree, *g.MemoryTotal))
		}
	case memOK:
		// Shared memory, or no GPU: the host's figures are the machine's.
		r.MemoryTotal, r.MemoryFree, r.MemorySource = ptr(total), ptr(avail), ptr("host")
		// Nothing of LigaX's runs yet (M3): everything in use is other programs'.
		r.MemoryOthers = ptr(total - min(avail, total))
	}
	if len(gpus) > 0 {
		r.GPUUsePct, r.TemperatureC, r.PowerWatts = gpus[0].UsePct, gpus[0].TempC, gpus[0].PowerW
	}
	return r
}
