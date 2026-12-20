package runs

import (
	"context"
	"sync/atomic"
	"testing"
	"time"

	"github.com/ligaxai/ligax-node/protocol"
)

func power(v *atomic.Int32) func() *bool {
	return func() *bool {
		switch v.Load() {
		case 1:
			t := true
			return &t
		case 2:
			f := false
			return &f
		}
		return nil
	}
}

// A laptop on battery refuses a run (R3.4a); mains, or a machine that cannot tell, takes it.
func TestARunIsRefusedOnBatteryOnly(t *testing.T) {
	r := newRig(t, "ok")
	var v atomic.Int32
	r.m.OnMains = power(&v)
	for state, want := range map[int32]string{0: "", 1: "", 2: CodeOnBattery} {
		v.Store(state)
		if got := r.m.Refusal(r.order); got != want {
			t.Fatalf("power %d: refusal %q, want %q", state, got, want)
		}
	}
	v.Store(2)
	if code := r.m.Start(context.Background(), "o-1", r.order); code != CodeOnBattery {
		t.Fatalf("started on battery: %q", code)
	}
}

// Unplugged during training: the trainer is asked to stop (it saves a checkpoint, never killed), and the run
// ends failed with code interrupted, which Wedge starts again.
func TestUnpluggedDuringTrainingTheRunEndsInterrupted(t *testing.T) {
	r := newRig(t, "wait")
	var v atomic.Int32
	v.Store(1)
	r.m.OnMains, r.m.PowerEvery = power(&v), 20*time.Millisecond
	r.m.Start(context.Background(), "o-1", r.order)
	until(t, r.m, "training", func() bool { l, ok := r.w.last("j-1"); return ok && l.Progress != nil && *l.Progress >= 28 })
	_, before := r.l.counts()
	v.Store(2)
	until(t, r.m, "failed", func() bool { l, ok := r.w.last("j-1"); return ok && l.State == protocol.RunFailed })
	if l, _ := r.w.last("j-1"); l.Code != codeInterrupted {
		t.Fatalf("%+v", l)
	}
	// Stopped, not killed: the container went only once the trainer had ended, as after any run.
	if _, after := r.l.counts(); after != before+1 {
		t.Fatalf("removed %d times, want once", after-before)
	}
	r.m.Wait()
}

// One battery reading between mains readings is a flicker: the run goes on.
func TestOneBatteryReadingStopsNothing(t *testing.T) {
	r := newRig(t, "wait")
	var n atomic.Int32
	r.m.PowerEvery = 10 * time.Millisecond
	r.m.OnMains = func() *bool {
		if n.Add(1)%2 == 0 {
			f := false
			return &f // every other reading says battery
		}
		t := true
		return &t
	}
	r.m.Start(context.Background(), "o-1", r.order)
	until(t, r.m, "training", func() bool { l, ok := r.w.last("j-1"); return ok && l.Progress != nil && *l.Progress >= 28 })
	time.Sleep(200 * time.Millisecond)
	r.m.Stop("o-2", "j-1", 1)
	until(t, r.m, "stopped", func() bool { l, ok := r.w.last("j-1"); return ok && final(l.State) })
	if l, _ := r.w.last("j-1"); l.State != protocol.RunStopped {
		t.Fatalf("a flicker stopped the run: %+v", l)
	}
	if n.Load() < 6 {
		t.Fatalf("power read only %d times", n.Load())
	}
	r.m.Wait()
}
