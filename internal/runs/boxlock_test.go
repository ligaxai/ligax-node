package runs

import (
	"context"
	"path/filepath"
	"testing"
	"time"

	"github.com/ligaxai/ligax-node/internal/boxlock"
	"github.com/ligaxai/ligax-node/protocol"
)

// boxLocks gives the manager the box lock (D14) and a second holder standing for the other LigaX program
// on the machine: its own Lock, so its own open file, as another process would have. Every state folder
// a test could reach is a temp one.
func boxLocks(t *testing.T, m *Manager) (other *boxlock.Lock, path string) {
	t.Helper()
	dir := t.TempDir()
	t.Setenv("LIGAX_NODE_STATE", filepath.Join(dir, "state"))
	t.Setenv("HOME", filepath.Join(dir, "home"))
	t.Setenv("XDG_STATE_HOME", filepath.Join(dir, "xdg"))
	path = filepath.Join(dir, "train.lock")
	at := func() (string, error) { return path, nil }
	m.TrainLock = &boxlock.Lock{Path: at}
	return &boxlock.Lock{Path: at}, path
}

func TestATrainIsRefusedBusyWhileTheOtherProgramTrainsAndTheLockGoesWithTheRun(t *testing.T) {
	r := newRig(t, "wait")
	other, _ := boxLocks(t, r.m)
	if err := other.Take(false); err != nil {
		t.Fatal(err)
	}
	if c := r.m.Start(context.Background(), "o-1", r.order); c != CodeBusy {
		t.Fatalf("while the other program trains: %q, want busy", c)
	}
	if !gone(r.m.recordPath()) || len(r.w.all()) != 0 || r.m.TrainLock.Held() {
		t.Fatal("a refused run left a record, a report or a held lock")
	}
	other.Release()

	if c := r.m.Start(context.Background(), "o-1", r.order); c != "" {
		t.Fatalf("free: %q", c)
	}
	until(t, r.m, "training", func() bool { l, ok := r.w.last("j-1"); return ok && l.Progress != nil && *l.Progress >= 28 })
	if err := other.Take(true); !boxlock.Busy(err) {
		t.Fatalf("the other program took the lock while this one trains: %v", err)
	}
	r.m.Stop("o-2", "j-1", 1) // any end lets it go: here a stop
	r.m.Wait()
	if r.m.TrainLock.Held() {
		t.Fatal("still held after the run ended")
	}
	// The other program's turn: this one takes no new train for the hold-off, the other may at once.
	second := r.order
	second.JobID = "j-2"
	if c := r.m.Start(context.Background(), "o-3", second); c != CodeBusy {
		t.Fatalf("just after its own run: %q, want busy (the other's turn)", c)
	}
	// (Take(true): the other let the lock go itself at the start of this test, so its own turn rule would
	// hold it back; what counts here is that the file is free.)
	if err := other.Take(true); err != nil {
		t.Fatalf("the other program after the run: %v", err)
	}
	other.Release()
}

func TestALockThatCannotBeUsedTakesNoTrainWork(t *testing.T) {
	r := newRig(t, "ok")
	boxLocks(t, r.m)
	missing := filepath.Join(t.TempDir(), "no-such-folder", "train.lock")
	r.m.TrainLock = &boxlock.Lock{Path: func() (string, error) { return missing, nil }}
	if c := r.m.Start(context.Background(), "o-1", r.order); c != CodeNoTraining {
		t.Fatalf("unusable lock: %q, want no_training", c)
	}
	if !gone(r.m.recordPath()) {
		t.Fatal("record written for a refused run")
	}
}

func TestARunGoingOnAfterARestartWaitsForTheLockAndIsNotHeldOff(t *testing.T) {
	r := newRig(t, "wait")
	other, path := boxLocks(t, r.m)
	dir := r.m.Dir
	ctx, cancel := context.WithCancel(context.Background())
	if c := r.m.Start(ctx, "o-1", r.order); c != "" {
		t.Fatalf("start: %q", c)
	}
	until(t, r.m, "training", func() bool { l, ok := r.w.last("j-1"); return ok && l.Progress != nil && *l.Progress >= 28 })
	cancel() // the program is told to stop: the run waits on disk, the lock goes with the process's hold
	r.m.Wait()
	if r.m.TrainLock.Held() {
		t.Fatal("held after the program stopped")
	}
	// In the moment between, the other program took it.
	if err := other.Take(false); err != nil {
		t.Fatal(err)
	}
	started, _ := r.l.counts()

	m2 := r.manager(t, dir)
	m2.TrainLock = &boxlock.Lock{Path: func() (string, error) { return path, nil }}
	m2.Sleep = func(ctx context.Context, d time.Duration) error { return sleep(ctx, 10*time.Millisecond) }
	old := lockRetry
	lockRetry = 10 * time.Millisecond
	t.Cleanup(func() { lockRetry = old })
	m2.Resume(context.Background())
	time.Sleep(200 * time.Millisecond)
	if s, _ := r.l.counts(); s != started {
		t.Fatal("the resumed run trained while the other program held the lock")
	}
	if rs := m2.Running(); len(rs) != 1 || rs[0].State != protocol.RunPreparing {
		t.Fatalf("a waiting run is shown preparing: %+v", rs)
	}
	other.Release()
	until(t, m2, "done", func() bool { l, ok := r.w.last("j-1"); return ok && l.State == protocol.RunDone })
	m2.Wait()
	if m2.TrainLock.Held() {
		t.Fatal("still held after the resumed run ended")
	}
}

func TestASelfTestThatTrainsTakesTheLock(t *testing.T) {
	r := newRig(t, "ok")
	other, _ := boxLocks(t, r.m)
	if err := other.Take(false); err != nil {
		t.Fatal(err)
	}
	ctx := context.Background()
	p := r.prepare(t, "t/small", map[string][]byte{"model.safetensors": safetensors(1_000_000)})
	if code := r.m.Prepare(ctx, p); code != "" {
		t.Fatalf("prepare refused: %s", code)
	}
	until(t, r.m, "the base", func() bool { return string(r.m.Bases()) != "[]" })
	r.m.Wait()
	if started, _ := r.l.counts(); started != 0 || selftestOf(t, r.m) != nil {
		t.Fatalf("a trainer's self-test ran while the other program trains: %d", started)
	}
	other.Release()
	r.m.Due(ctx)
	until(t, r.m, "the self-test", func() bool { s := selftestOf(t, r.m); return s != nil && s.State == "passed" })
	r.m.Wait()
	if r.m.TrainLock.Held() {
		t.Fatal("still held after the self-test")
	}
	// It took the lock and let it go: the other program's turn now.
	if c := r.m.Start(ctx, "o-1", r.order); c != CodeBusy {
		t.Fatalf("just after its self-test: %q, want busy", c)
	}
}

// The self-test runs the packs Due worked out, and only with the box lock Due took for them: a trainer that
// appears in between (a new release list, a policy now allowing training) is not tested without it.
func TestASelfTestTestsOnlyThePacksDueTookTheLockFor(t *testing.T) {
	r := newRig(t, "ok")
	boxLocks(t, r.m)
	r.m.Limits = func() *protocol.Limits { return &protocol.Limits{NoTraining: true} }
	ctx := context.Background()
	p := r.prepare(t, "t/small", map[string][]byte{"model.safetensors": safetensors(1_000_000)})
	if code := r.m.Prepare(ctx, p); code != "" {
		t.Fatalf("prepare refused: %s", code)
	}
	until(t, r.m, "the base", func() bool { return string(r.m.Bases()) != "[]" })
	r.m.Wait()
	// Between Due and the test the policy allows training again: m.testPacks() now lists the trainer.
	r.m.Limits = func() *protocol.Limits { return &protocol.Limits{} }
	if len(r.m.testPacks()) == 0 {
		t.Fatal("setup: the trainer should be testable now")
	}
	if res, _, _, _ := r.m.selftest(ctx, nil, nil, false); len(res.Proved) != 0 {
		t.Fatalf("tested packs Due never listed: %+v", res)
	}
	// Listed, but without the lock: still not tested.
	if res, _, _, _ := r.m.selftest(ctx, nil, []string{"train-torch"}, false); len(res.Proved) != 0 {
		t.Fatalf("a trainer tested without the box lock: %+v", res)
	}
	if started, _ := r.l.counts(); started != 0 {
		t.Fatalf("a trainer ran: %d", started)
	}
	// With it, it is.
	if res, _, _, _ := r.m.selftest(ctx, nil, []string{"train-torch"}, true); len(res.Proved) != 1 {
		t.Fatalf("with the lock: %+v", res)
	}
}
