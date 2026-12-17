package guard

import (
	"context"
	"strings"
	"sync/atomic"
	"testing"
	"time"
)

func TestGuardStopsTrainingUnderTheReserveOnce(t *testing.T) {
	var avail atomic.Uint64
	avail.Store(50 << 30)
	var reasons []string
	g := &Guard{
		Read: func() (uint64, uint64, bool) { return avail.Load(), 100 << 30, true },
		Stop: func(r string) { reasons = append(reasons, r) },
	}
	if g.Check() {
		t.Fatal("stopped while nothing was guarded")
	}
	g.Guard()
	if g.Check() {
		t.Fatal("stopped with half the memory free")
	}
	avail.Store(19 << 30)
	if !g.Check() || g.Check() {
		t.Fatal("must stop once under 20%")
	}
	if len(reasons) != 1 || !strings.Contains(reasons[0], "20%") {
		t.Fatalf("reasons = %q", reasons)
	}
	g.Release()
	if g.Check() {
		t.Fatal("stopped after release")
	}
	g.Guard() // the next trainer is guarded again
	if !g.Check() {
		t.Fatal("next trainer not guarded")
	}
}

func TestUnreadableMemoryStopsNothingAndReserveIsSane(t *testing.T) {
	g := &Guard{ReservePct: 150, Read: func() (uint64, uint64, bool) { return 0, 0, false },
		Stop: func(string) { t.Fatal("stopped on an unreadable reading") }}
	g.Guard()
	if g.Check() || g.reserve() != DefaultReservePct {
		t.Fatal("bad")
	}
}

func TestRunReadsTwiceASecond(t *testing.T) {
	var reads atomic.Int32
	g := &Guard{Read: func() (uint64, uint64, bool) { reads.Add(1); return 90, 100, true }, Stop: func(string) {}}
	g.Guard()
	ctx, cancel := context.WithTimeout(context.Background(), 1600*time.Millisecond)
	defer cancel()
	g.Run(ctx)
	if n := reads.Load(); n < 2 || n > 4 {
		t.Fatalf("reads = %d", n)
	}
}
