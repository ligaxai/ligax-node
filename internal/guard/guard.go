// Package guard keeps the machine's memory safe from LigaX's own training (R1.11). It reads the
// memory a new program could take twice a second, and when that falls under the reserve it stops
// the training, never a running model, and says why. Stopping is the only thing it does.
package guard

import (
	"context"
	"fmt"
	"sync"
	"time"
)

// DefaultReservePct is the share of the machine's memory kept free for everyone else, until the
// operator sets another for this machine.
const DefaultReservePct = 20

// Every is how often memory is read.
const Every = 500 * time.Millisecond

// Memory is one reading: what a new program could take now, out of the whole. ok false means it
// could not be read, which on its own stops nothing: a guard that stops work because a file was
// briefly unreadable would make the machine useless. A trainer in a container (Linux) or a Job Object
// (Windows) still has its own hard cap then; a Mac's native trainer has none (only the memory_cap_bytes it
// was asked to keep to), so there this guard is the only protection.
type Memory func() (available, total uint64, ok bool)

// Guard watches while a trainer runs. Stop is called once per trainer it guards.
type Guard struct {
	ReservePct int
	Read       Memory
	// Stop ends the training (its own process group, so its children go too). The reason is
	// written to the log and sent to Wedge.
	Stop func(reason string)

	mu       sync.Mutex
	guarding bool
	stopped  bool
}

// Guard starts watching a trainer; Release stops watching (it finished, or was stopped).
func (g *Guard) Guard() {
	g.mu.Lock()
	g.guarding, g.stopped = true, false
	g.mu.Unlock()
}

func (g *Guard) Release() {
	g.mu.Lock()
	g.guarding = false
	g.mu.Unlock()
}

// Check reads once and stops the trainer if memory is under the reserve. It says whether it did.
func (g *Guard) Check() bool {
	g.mu.Lock()
	if !g.guarding || g.stopped {
		g.mu.Unlock()
		return false
	}
	g.mu.Unlock()
	avail, total, ok := g.Read()
	if !ok || total == 0 {
		return false
	}
	reserve := total / 100 * uint64(g.reserve())
	if avail >= reserve {
		return false
	}
	g.mu.Lock()
	if !g.guarding || g.stopped {
		g.mu.Unlock()
		return false
	}
	g.stopped = true
	g.mu.Unlock()
	g.Stop(fmt.Sprintf("training stopped: the machine had %d MiB free, under the %d%% kept for other programs (%d MiB)",
		avail>>20, g.reserve(), reserve>>20))
	return true
}

func (g *Guard) reserve() int {
	if g.ReservePct <= 0 || g.ReservePct >= 100 {
		return DefaultReservePct
	}
	return g.ReservePct
}

// Run checks every half second until ctx ends.
func (g *Guard) Run(ctx context.Context) {
	t := time.NewTicker(Every)
	defer t.Stop()
	for {
		select {
		case <-ctx.Done():
			return
		case <-t.C:
			g.Check()
		}
	}
}
