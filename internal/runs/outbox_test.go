package runs

import (
	"context"
	"path/filepath"
	"testing"

	"github.com/ligaxai/ligax-node/protocol"
)

func progressAt(steps ...int) protocol.Report {
	r := protocol.Report{JobID: "j-1", Attempt: 1, State: protocol.RunTraining}
	for _, s := range steps {
		r.Metrics = append(r.Metrics, protocol.Metric{Step: s})
	}
	return r
}

// A point added while its report was on the way is sent next, and the points Wedge already took are not
// sent again (CI saw step 1 twice: four points for three steps).
func TestPointsWedgeTookAreNotSentAgainWhenTheReportGrewMeanwhile(t *testing.T) {
	o := openOutbox(filepath.Join(t.TempDir(), "outbox.json"))
	o.add(progressAt(1, 2))
	var got []int
	grew := false
	send := func(_ context.Context, r protocol.Report) error {
		for _, p := range r.Metrics {
			got = append(got, p.Step)
		}
		if !grew {
			grew = true
			o.add(progressAt(3)) // the trainer reports while the first send is out
		}
		return nil
	}
	if err := o.flush(context.Background(), send, func(protocol.Report) {}, func(string, int) {}); err != nil {
		t.Fatal(err)
	}
	if len(got) != 3 || got[0] != 1 || got[1] != 2 || got[2] != 3 {
		t.Fatalf("Wedge got steps %v, want [1 2 3]", got)
	}
	if !o.empty() {
		t.Fatal("a report was left waiting")
	}
}

// When the cap trimmed the oldest points meanwhile, only those still waiting and not yet sent go.
func TestPointsTrimmedByTheCapWhileSendingAreNotSentAgain(t *testing.T) {
	o := openOutbox(filepath.Join(t.TempDir(), "outbox.json"))
	first := make([]int, maxMetrics)
	for i := range first {
		first[i] = i + 1
	}
	o.add(progressAt(first...))
	var sends [][]int
	send := func(_ context.Context, r protocol.Report) error {
		var s []int
		for _, p := range r.Metrics {
			s = append(s, p.Step)
		}
		sends = append(sends, s)
		if len(sends) == 1 {
			o.add(progressAt(maxMetrics+1, maxMetrics+2)) // trims steps 1 and 2 from the waiting report
		}
		return nil
	}
	if err := o.flush(context.Background(), send, func(protocol.Report) {}, func(string, int) {}); err != nil {
		t.Fatal(err)
	}
	if len(sends) != 2 || len(sends[1]) != 2 || sends[1][0] != maxMetrics+1 || sends[1][1] != maxMetrics+2 {
		t.Fatalf("second send carried %v, want only the two new steps", sends[len(sends)-1])
	}
}
