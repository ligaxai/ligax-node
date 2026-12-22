package host

import (
	"context"
	"fmt"
	"unsafe"

	"golang.org/x/sys/windows"

	"github.com/ligaxai/ligax-node/protocol"
)

var procGlobalMemoryStatusEx = kernel32.NewProc("GlobalMemoryStatusEx")

// System is what a Windows machine joins with: its Windows, its NVIDIA GPU if any, and whether it is a
// laptop. Never anything about its owner.
func System(ctx context.Context) protocol.System {
	s := protocol.System{OS: "windows", Arch: Arch()}
	if v := windows.RtlGetVersion(); v != nil {
		name := "Windows 10"
		if v.MajorVersion == 10 && v.BuildNumber >= 22000 { // Windows 11 kept the 10.0 version number
			name = "Windows 11"
		}
		if v.ProductType != 1 { // VER_NT_WORKSTATION; a server's build numbers overlap the desktop's
			name = "Windows Server"
		}
		s.OSName = fmt.Sprintf("%s (build %d)", name, v.BuildNumber)
	}
	if gpus := GPUs(ctx); len(gpus) > 0 {
		s.GPU = gpus[0].Name
		s.SharedMemory = ptr(gpus[0].MemoryTotal == nil)
		s.GPUDriver = DriverVersion(ctx)
	}
	s.IsLaptop = hasBattery()
	return s
}

// Chip is a Mac's; a Windows machine's GPU is its NVIDIA card (GPUs).
func Chip() string { return "" }

// hasBattery reads GetSystemPowerStatus's battery flag: 128 is "no system battery", 255 "cannot tell".
func hasBattery() *bool {
	var s struct {
		ACLineStatus, BatteryFlag, BatteryLifePercent, SystemStatusFlag byte
		BatteryLifeTime, BatteryFullLifeTime                            uint32
	}
	if procGetSystemPowerStatus.Find() != nil {
		return nil
	}
	if r, _, _ := procGetSystemPowerStatus.Call(uintptr(unsafe.Pointer(&s))); r == 0 || s.BatteryFlag == 255 {
		return nil
	}
	return ptr(s.BatteryFlag&128 == 0)
}

// Meminfo is the machine's physical memory, and what is available to a new program (GlobalMemoryStatusEx).
func Meminfo() (total, available uint64, ok bool) {
	var m struct {
		Length, MemoryLoad                       uint32
		TotalPhys, AvailPhys                     uint64
		TotalPageFile, AvailPageFile             uint64
		TotalVirtual, AvailVirtual, AvailExtVirt uint64
	}
	m.Length = uint32(unsafe.Sizeof(m))
	if procGlobalMemoryStatusEx.Find() != nil {
		return 0, 0, false
	}
	if r, _, _ := procGlobalMemoryStatusEx.Call(uintptr(unsafe.Pointer(&m))); r == 0 || m.TotalPhys == 0 {
		return 0, 0, false
	}
	return m.TotalPhys, min(m.AvailPhys, m.TotalPhys), true
}

// DiskFree is the space the service's account may still write on dir's volume.
func DiskFree(dir string) *uint64 {
	p, err := windows.UTF16PtrFromString(dir)
	if err != nil {
		return nil
	}
	var free uint64
	if windows.GetDiskFreeSpaceEx(p, &free, nil, nil) != nil {
		return nil
	}
	return ptr(free)
}

// Pressure is Linux's.
func Pressure() *float64 { return nil }

// Read takes one reading: an NVIDIA GPU's own memory where it has one, else the host's.
func Read(ctx context.Context, disk string) Readings {
	r := Readings{DiskFree: DiskFree(disk)}
	total, avail, memOK := Meminfo()
	gpus := GPUs(ctx)
	switch {
	case len(gpus) > 0 && gpus[0].MemoryTotal != nil:
		g := gpus[0]
		r.MemoryTotal, r.MemoryFree, r.MemorySource = g.MemoryTotal, g.MemoryFree, ptr("gpu")
		if g.MemoryFree != nil {
			r.MemoryOthers = ptr(*g.MemoryTotal - min(*g.MemoryFree, *g.MemoryTotal))
		}
	case memOK:
		r.MemoryTotal, r.MemoryFree, r.MemorySource = ptr(total), ptr(avail), ptr("host")
		r.MemoryOthers = ptr(total - min(avail, total))
	}
	if len(gpus) > 0 {
		r.GPUUsePct, r.TemperatureC, r.PowerWatts = gpus[0].UsePct, gpus[0].TempC, gpus[0].PowerW
	}
	return r
}
