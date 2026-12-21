package runs

import (
	"context"
	"encoding/json"
	"errors"
	"os"
	"slices"
	"sync"

	"github.com/ligaxai/ligax-node/internal/wedge"
	"github.com/ligaxai/ligax-node/protocol"
)

// maxPending caps the reports kept while Wedge is away. Progress reports merge into one, so only state
// changes and their metrics add up; past the cap the oldest progress-only report is dropped first.
const maxPending = 200

// maxMetrics is the most points one report carries; Wedge reads at most 500.
const maxMetrics = 400

// outbox keeps a run's reports in order until Wedge took them, across a lost network and a restart
// (R1.9). A report Wedge refused as invalid is dropped, never sent for ever.
type outbox struct {
	path string

	mu      sync.Mutex
	pending []protocol.Report
}

func openOutbox(path string) *outbox {
	o := &outbox{path: path}
	if b, err := os.ReadFile(path); err == nil {
		_ = json.Unmarshal(b, &o.pending) // a damaged file loses its reports, never the run
	}
	return o
}

// add queues r. A report like the last one waiting (same run, same state, nothing that must arrive on its
// own) is merged into it: newest progress, message and usage, metrics appended.
func (o *outbox) add(r protocol.Report) {
	o.mu.Lock()
	defer o.mu.Unlock()
	if n := len(o.pending); n > 0 && mergeable(o.pending[n-1], r) {
		last := &o.pending[n-1]
		last.Progress, last.Usage = r.Progress, r.Usage
		if r.Message != "" {
			last.Message = r.Message
		}
		last.Metrics = append(last.Metrics, r.Metrics...)
		if len(last.Metrics) > maxMetrics {
			last.Metrics = last.Metrics[len(last.Metrics)-maxMetrics:]
		}
	} else {
		o.pending = append(o.pending, r)
	}
	for len(o.pending) > maxPending {
		o.dropOne()
	}
	o.save()
}

func mergeable(a, b protocol.Report) bool {
	return a.JobID != "" && a.JobID == b.JobID && a.Attempt == b.Attempt && a.State == b.State &&
		a.OrderID == "" && b.OrderID == "" && a.Adapter == nil && b.Adapter == nil && a.Code == "" && b.Code == ""
}

// dropOne drops the oldest report that only says how a run was going; with none, the oldest that is not a
// run's last; only then the oldest of all. A run's last report is what deletes its files (taken).
func (o *outbox) dropOne() {
	for _, keep := range []func(protocol.Report) bool{
		func(r protocol.Report) bool { return r.OrderID != "" || final(r.State) },
		func(r protocol.Report) bool { return r.JobID != "" && final(r.State) },
	} {
		for i, r := range o.pending {
			if !keep(r) {
				o.pending = append(o.pending[:i], o.pending[i+1:]...)
				return
			}
		}
	}
	o.pending = o.pending[1:]
}

// holds says whether a report about one run attempt is still waiting.
func (o *outbox) holds(job string, attempt int) bool {
	o.mu.Lock()
	defer o.mu.Unlock()
	for _, r := range o.pending {
		if r.JobID == job && r.Attempt == attempt {
			return true
		}
	}
	return false
}

// drop removes every report of one run attempt (it is no longer on this machine).
func (o *outbox) drop(job string, attempt int) {
	o.mu.Lock()
	defer o.mu.Unlock()
	kept := o.pending[:0]
	for _, r := range o.pending {
		if r.JobID != job || r.Attempt != attempt {
			kept = append(kept, r)
		}
	}
	o.pending = kept
	o.save()
}

func (o *outbox) save() {
	b, err := json.Marshal(o.pending)
	if err != nil {
		return
	}
	tmp := o.path + ".tmp"
	if os.WriteFile(tmp, b, 0o600) == nil {
		_ = os.Rename(tmp, o.path)
	}
}

func (o *outbox) first() (protocol.Report, bool) {
	o.mu.Lock()
	defer o.mu.Unlock()
	if len(o.pending) == 0 {
		return protocol.Report{}, false
	}
	return o.pending[0], true
}

// pop removes the first report if it is still r. A merge may have grown it meanwhile: then it stays, to be
// sent again with the newer numbers, less the points Wedge just took (sent twice, a step shows twice).
func (o *outbox) pop(r protocol.Report) {
	o.mu.Lock()
	defer o.mu.Unlock()
	if len(o.pending) == 0 {
		return
	}
	a, _ := json.Marshal(o.pending[0])
	b, _ := json.Marshal(r)
	if string(a) == string(b) {
		o.pending = o.pending[1:]
	} else if mergeable(o.pending[0], r) {
		o.pending[0].Metrics = o.pending[0].Metrics[sentPoints(r.Metrics, o.pending[0].Metrics):]
	}
	o.save()
}

// sentPoints is how many of now's first points are the end of sent. A merge appends, and the cap trims from
// the front, so what was sent and still waits is the longest end of sent that now starts with.
func sentPoints(sent, now []protocol.Metric) int {
	enc := func(ps []protocol.Metric) []string {
		out := make([]string, len(ps))
		for i, p := range ps {
			b, _ := json.Marshal(p)
			out[i] = string(b)
		}
		return out
	}
	s, n := enc(sent), enc(now) // each point once: this runs under the lock the trainer's reports wait on
	for k := min(len(s), len(n)); k > 0; k-- {
		if slices.Equal(s[len(s)-k:], n[:k]) {
			return k
		}
	}
	return 0
}

func (o *outbox) empty() bool {
	o.mu.Lock()
	defer o.mu.Unlock()
	return len(o.pending) == 0
}

// What became of one sent report.
type sent int

const (
	sentOK         sent = iota // Wedge took it
	sentLater                  // no answer: kept, tried again
	sentSuperseded             // the run moved: stop it, delete its files
	sentDropped                // Wedge refused it as invalid: dropped
)

// flush sends reports in order until one cannot be sent. taken is told of each report Wedge took or
// refused for good (either way it is not sent again), and superseded of each run attempt Wedge says moved.
func (o *outbox) flush(ctx context.Context, send func(context.Context, protocol.Report) error,
	taken func(protocol.Report), superseded func(job string, attempt int)) error {
	for {
		r, ok := o.first()
		if !ok {
			return nil
		}
		switch classify(send(ctx, r)) {
		case sentOK:
			o.pop(r)
			taken(r)
		case sentSuperseded:
			o.drop(r.JobID, r.Attempt)
			superseded(r.JobID, r.Attempt)
		case sentDropped:
			o.pop(r)
			taken(r)
		default:
			return errors.New("reports wait for Wedge")
		}
	}
}

func classify(err error) sent {
	switch {
	case err == nil:
		return sentOK
	case wedge.Code(err) == protocol.CodeAttemptSuperseded:
		return sentSuperseded
	case wedge.Unreachable(err):
		return sentLater
	}
	var we *wedge.Error
	if errors.As(err, &we) && we.Status == 422 {
		return sentDropped
	}
	// 401/403 (a token or a removal), or anything else: kept; the heartbeat deals with the machine itself.
	return sentLater
}

func final(state string) bool {
	return state == protocol.RunDone || state == protocol.RunFailed || state == protocol.RunStopped
}
