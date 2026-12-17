package host

import (
	"sync"
	"time"
)

// WindowSpan is how far back gpu_busy_pct and memory_spare look (wedge-machines-v1).
const WindowSpan = 5 * time.Minute

// MaxGap is the longest time between two readings that still counts as watching, while the
// heartbeat is Wedge's usual 20 s; Every changes it with the heartbeat.
const MaxGap = 45 * time.Second

type sample struct {
	at   time.Time
	use  *float64
	free *uint64
}

// Window watches the machine while none of LigaX's own work runs, so its numbers are other
// programs' use. Reset starts the watch again (a job of ours started); spare_seconds is 0 until a
// new reading comes in.
type Window struct {
	mu      sync.Mutex
	since   time.Time
	samples []sample
	gap     time.Duration
}

// Every tells the window how often readings come: a gap is more than two of them and a little.
func (w *Window) Every(d time.Duration) {
	w.mu.Lock()
	defer w.mu.Unlock()
	w.gap = 2*d + 5*time.Second
}

func (w *Window) Reset() {
	w.mu.Lock()
	defer w.mu.Unlock()
	w.since, w.samples = time.Time{}, nil
}

// Add takes a reading and fills its three window fields.
func (w *Window) Add(now time.Time, r *Readings) {
	w.mu.Lock()
	defer w.mu.Unlock()
	// A gap (no readings while LigaX could not be reached) is time nobody watched: start again.
	gap := w.gap
	if gap <= 0 {
		gap = MaxGap
	}
	if n := len(w.samples); w.since.IsZero() || (n > 0 && now.Sub(w.samples[n-1].at) > gap) {
		w.since, w.samples = now, nil
	}
	w.samples = append(w.samples, sample{now, r.GPUUsePct, r.MemoryFree})
	cut := now.Add(-WindowSpan)
	i := 0
	for i < len(w.samples) && w.samples[i].at.Before(cut) {
		i++
	}
	w.samples = w.samples[i:]

	var sum float64
	var n int
	var least *uint64
	for _, s := range w.samples {
		if s.use != nil {
			sum, n = sum+*s.use, n+1
		}
		if s.free != nil && (least == nil || *s.free < *least) {
			least = ptr(*s.free)
		}
	}
	r.GPUBusyPct, r.MemorySpare = nil, least
	if n > 0 {
		r.GPUBusyPct = ptr(sum / float64(n))
	}
	watched := int(now.Sub(w.since).Seconds())
	r.SpareSeconds = &watched
}
