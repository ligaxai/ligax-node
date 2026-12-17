package host

import (
	"testing"
	"time"
)

func TestNvidiaLinesAreReadAndNAStaysUnknown(t *testing.T) {
	out := []byte("NVIDIA GB10, 37, [N/A], [N/A], 51, 18.20\nNVIDIA RTX 4090, 5, 24564, 20000, 40, [Not Supported]\nbad line\n")
	g := parseNvidia(out)
	if len(g) != 2 {
		t.Fatalf("gpus = %d", len(g))
	}
	if g[0].Name != "NVIDIA GB10" || g[0].MemoryTotal != nil || *g[0].UsePct != 37 || *g[0].PowerW != 18.2 {
		t.Fatalf("spark = %+v", g[0])
	}
	if *g[1].MemoryTotal != 24564<<20 || *g[1].MemoryFree != 20000<<20 || g[1].PowerW != nil {
		t.Fatalf("card = %+v", g[1])
	}
}

func TestWindowAveragesUseAndKeepsLeastFree(t *testing.T) {
	var w Window
	t0 := time.Unix(1_000_000, 0)
	add := func(sec int, use float64, free uint64) Readings {
		r := Readings{GPUUsePct: &use, MemoryFree: &free}
		w.Add(t0.Add(time.Duration(sec)*time.Second), &r)
		return r
	}
	for sec := 0; sec <= 40; sec += 20 {
		add(sec, 10, 500)
	}
	add(60, 30, 200)
	for sec := 80; sec < 120; sec += 20 {
		add(sec, 20, 400)
	}
	r := add(120, 20, 400)
	if *r.GPUBusyPct != 120.0/7 || *r.MemorySpare != 200 || *r.SpareSeconds != 120 {
		t.Fatalf("window = %v %v %v", *r.GPUBusyPct, *r.MemorySpare, *r.SpareSeconds)
	}
	// Watched without a break for six minutes: the oldest readings have left the window.
	for sec := 140; sec < 420; sec += 20 {
		add(sec, 40, 300)
	}
	r = add(420, 40, 300)
	// Kept: the reading at 120 s (on the window's edge, use 20) and fifteen at 40.
	if *r.GPUBusyPct != 620.0/16 || *r.MemorySpare != 300 || *r.SpareSeconds != 420 {
		t.Fatalf("later = %v %v %v", *r.GPUBusyPct, *r.MemorySpare, *r.SpareSeconds)
	}
	// Five minutes unwatched (LigaX unreachable): nothing before the gap counts.
	r = add(720, 50, 900)
	if *r.GPUBusyPct != 50 || *r.MemorySpare != 900 || *r.SpareSeconds != 0 {
		t.Fatalf("later = %v %v %v", *r.GPUBusyPct, *r.MemorySpare, *r.SpareSeconds)
	}
	w.Reset()
	r = add(730, 0, 100)
	if *r.SpareSeconds != 0 {
		t.Fatalf("after reset spare_seconds = %d", *r.SpareSeconds)
	}
}

func TestASlowerHeartbeatIsNotAGap(t *testing.T) {
	var w Window
	w.Every(60 * time.Second)
	t0 := time.Unix(2_000_000, 0)
	var r Readings
	for sec := 0; sec <= 180; sec += 60 {
		free := uint64(100)
		r = Readings{MemoryFree: &free}
		w.Add(t0.Add(time.Duration(sec)*time.Second), &r)
	}
	if *r.SpareSeconds != 180 {
		t.Fatalf("spare_seconds = %d", *r.SpareSeconds)
	}
}
