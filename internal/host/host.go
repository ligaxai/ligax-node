// Package host says what this machine is and how it is doing: the system it joins with, and the
// readings in every heartbeat. A value it cannot read is left out (null), never guessed: LigaX shows
// "—" for it, never 0.
package host

import (
	"bufio"
	"bytes"
	"context"
	"errors"
	"os/exec"
	"runtime"
	"strconv"
	"strings"
	"time"
)

// Readings are the shapes of Wedge's machines contract ("readings"). Pointers: nil is "not read".
type Readings struct {
	GPUUsePct    *float64 `json:"gpu_use_pct"`
	GPUBusyPct   *float64 `json:"gpu_busy_pct"`
	MemoryFree   *uint64  `json:"memory_free"`
	MemorySpare  *uint64  `json:"memory_spare"`
	SpareSeconds *int     `json:"spare_seconds"`
	MemoryTotal  *uint64  `json:"memory_total"`
	TemperatureC *float64 `json:"temperature_c"`
	Throttled    *bool    `json:"throttled"`
	PowerWatts   *float64 `json:"power_watts"`
	DiskFree     *uint64  `json:"disk_free"`
	CPUPct       *float64 `json:"cpu_pct"`
	MemoryOthers *uint64  `json:"memory_others"`
	MemorySource *string  `json:"memory_source"` // "host" on a shared-memory machine, else "gpu"
	Fault        *string  `json:"fault"`
	// Memory pressure (Linux PSI "some avg10"), for the guard only; not sent.
	Pressure *float64 `json:"-"`
}

// GPU is one line of nvidia-smi. Memory is nil where the tool says N/A (a DGX Spark's GPU shares the
// host's memory, so the host's own figures are the true ones there).
type GPU struct {
	Name        string
	UsePct      *float64
	MemoryTotal *uint64
	MemoryFree  *uint64
	TempC       *float64
	PowerW      *float64
}

const nvidiaQuery = "name,utilization.gpu,memory.total,memory.free,temperature.gpu,power.draw"

// GPUs asks nvidia-smi; none (nil) when it is missing or fails. It never changes the driver (R1.8).
// DriverVersion is the NVIDIA driver nvidia-smi reports, "" when there is none or it does not answer.
func DriverVersion(ctx context.Context) string {
	ctx, cancel := context.WithTimeout(ctx, 5*time.Second)
	defer cancel()
	out, err := exec.CommandContext(ctx, "nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader").Output()
	if err != nil {
		return ""
	}
	first, _, _ := strings.Cut(strings.TrimSpace(string(out)), "\n")
	return strings.TrimSpace(first)
}

func GPUs(ctx context.Context) []GPU {
	gpus, _ := ReadGPUs(ctx)
	return gpus
}

// ReadGPUs is GPUs, and whether the read worked: a machine with no nvidia-smi has read its (no) GPUs,
// one whose nvidia-smi failed or timed out has not, and its last good read stands.
func ReadGPUs(ctx context.Context) ([]GPU, bool) {
	ctx, cancel := context.WithTimeout(ctx, 5*time.Second)
	defer cancel()
	out, err := exec.CommandContext(ctx, "nvidia-smi",
		"--query-gpu="+nvidiaQuery, "--format=csv,noheader,nounits").Output()
	if errors.Is(err, exec.ErrNotFound) {
		return nil, true
	}
	if err != nil {
		return nil, false
	}
	return parseNvidia(out), true
}

func parseNvidia(out []byte) []GPU {
	var gpus []GPU
	sc := bufio.NewScanner(bytes.NewReader(out))
	for sc.Scan() {
		f := strings.Split(sc.Text(), ",")
		if len(f) != 6 {
			continue
		}
		for i := range f {
			f[i] = strings.TrimSpace(f[i])
		}
		mib := func(s string) *uint64 {
			if v := num(s); v != nil && *v >= 0 {
				b := uint64(*v) << 20
				return &b
			}
			return nil
		}
		gpus = append(gpus, GPU{Name: f[0], UsePct: num(f[1]), MemoryTotal: mib(f[2]),
			MemoryFree: mib(f[3]), TempC: num(f[4]), PowerW: num(f[5])})
	}
	return gpus
}

// num reads a number, or nil for "[N/A]", "[Not Supported]" and the like.
func num(s string) *float64 {
	v, err := strconv.ParseFloat(strings.TrimSpace(s), 64)
	if err != nil {
		return nil
	}
	return &v
}

// Arch is the architecture as people and Wedge say it.
func Arch() string {
	switch runtime.GOARCH {
	case "amd64":
		return "x86_64"
	case "arm64":
		return "arm64"
	}
	return runtime.GOARCH
}

func ptr[T any](v T) *T { return &v }
