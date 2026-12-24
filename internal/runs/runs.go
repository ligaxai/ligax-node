// Package runs carries out training orders (M4c). One run at a time: fetch the base, the data and the
// held-out set and check each by hash; run the trainer pack (in its container on Linux, natively from its
// release archive on a Mac or Windows) under the memory guard;
// turn its events into reports, kept and sent in order when Wedge is away (R1.9); upload the adapter
// through links Wedge gives at upload time; and delete the run's files once Wedge took its last report
// (R5.6). A run the program was told to leave (it was restarted, the machine slept) goes on from its last
// checkpoint when the program starts again (R1.10).
package runs

import (
	"context"
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"log/slog"
	"net/http"
	"os"
	"path/filepath"
	"strconv"
	"strings"
	"sync"
	"sync/atomic"
	"time"

	"github.com/ligaxai/ligax-node/engine"
	"github.com/ligaxai/ligax-node/internal/boxlock"
	"github.com/ligaxai/ligax-node/internal/guard"
	"github.com/ligaxai/ligax-node/protocol"
)

// Codes a refused train.start is reported with. Wedge then hands the run to another machine.
const (
	CodeBusy       = "busy"
	CodeNoEngine   = "no_engine"
	CodeNoTraining = "no_training"
	CodePaused     = "paused"
	// CodeOnBattery: the machine runs on battery, and a laptop trains only plugged in (R3.4a). A backstop:
	// the heartbeat's on_mains already keeps Wedge from placing a run here.
	CodeOnBattery = "on_battery"
)

// powerEvery is how often the power source is read during a run; it must read battery twice in a row
// before the run is stopped, so a moment's flicker of the reading stops nothing.
const powerEvery = 30 * time.Second

// Sender is the part of Wedge's client a run uses.
type Sender interface {
	Report(ctx context.Context, token string, r protocol.Report) error
	Uploads(ctx context.Context, token string, r protocol.UploadRequest) (*protocol.UploadAnswer, error)
}

// Manager holds the machine's one run.
type Manager struct {
	Dir string // the program's state folder; runs live under runs/, bases under bases/
	// Storage and Packs are where order links may point and the pack per engine, as the machine started:
	// SetRelease replaces both when a new release list is taken.
	Storage  protocol.Storage
	Packs    map[string]string // engine name -> image by digest, or native pack <archive>@sha256:<hex>
	Launcher Launcher          // Docker on Linux, Native on a Mac or Windows; nil: every train.start is refused
	Wedge    Sender
	Token    func(ctx context.Context) (string, error)
	HTTP     *http.Client // downloads and uploads; no overall timeout, a base is many GB
	Log      *slog.Logger
	// Memory reads the machine's memory (total, available). Nil or not ok: no cap is worked out here and
	// the guard does not run; the trainer's own handling of out-of-memory still holds.
	Memory     func() (total, available uint64, ok bool)
	Free       func(dir string) *uint64
	ReservePct int
	// Reserve, when set, is the reserve the machine's policy file asks for now (policy.File.ReservePct), read at
	// each use so a change takes effect without a restart; 0 from it means ReservePct (heartbeat.go).
	Reserve func() int
	// Limits is the machine's own policy as it is now (nil: no limits).
	Limits func() *protocol.Limits
	Paused func() bool
	Sleep  func(ctx context.Context, d time.Duration) error
	// KeepAwake keeps the machine from sleeping for lack of anyone at it while a run is carried out (host.KeepAwake).
	// Nil: not kept awake.
	KeepAwake func(why string) (release func(), err error)
	// OnMains says whether the machine runs on mains power (host.OnMains): nil when it cannot tell, which
	// counts as mains (a desktop). Nil func: never checked.
	OnMains func() *bool
	// CPULoad is the machine's load over the last minute per processor (host.Load): a test nobody asked for
	// waits while it is high. Nil, or nil returned: not known, which holds nothing back.
	CPULoad func() *float64
	// MayTest is Wedge's last word on whether this machine may run its self-test (M7d `may_test`): false
	// for a workspace's machine whose check nobody allowed, or one withdrawn, and until Wedge's first
	// answer since the program started (agent.MayTest). Nil allows (tests).
	MayTest func() bool
	// SocketDir, when set, is where the model server's socket folder goes instead of the state folder (tests:
	// a Unix socket's path is limited to about 100 bytes).
	SocketDir string
	// PowerEvery overrides powerEvery (tests only).
	PowerEvery time.Duration
	// Version is the program's own version: a self-test proved with another one is not sent (selftest.go).
	Version string

	// Standing is the release list's gate (release.Holder.Standing): "" when this program may take new work,
	// else the code a train.start is refused with (update_needed, release_list_stale, no_release_list).
	// Nil: no list is used (a test machine with `join --packs`).
	Standing func() string
	// Updating says a self-update is under way (update.Updater.Updating): new work is refused `busy` and no
	// self-test starts, so the machine is idle when the program is replaced. Nil: never.
	Updating func() bool
	// TrainLock is the box-wide training lock the machine's policy file names (D14, internal/boxlock): held
	// from a run's start to its end, and while a self-test trains, so another LigaX program on this machine
	// (a dev one beside production) never trains at the same time. Nil, or no path named: off.
	TrainLock *boxlock.Lock

	rmu sync.Mutex // guards Packs and Storage once SetRelease may run

	mu    sync.Mutex
	cur   *active
	chore string         // "selftest" while one goes: no run starts meanwhile, and no second chore
	wg    sync.WaitGroup // the chore's and the download's goroutines
	// stopChore ends the chore (the machine is leaving); gone: it left, so no chore starts again.
	stopChore context.CancelFunc
	// fetch names the base a `prepare` is downloading (repo@revision), "" when none. A download is not a
	// self-test: a run or a model server may go meanwhile, so a slow line does not hold a machine that has
	// already proved the base a run needs. One download at a time, and never the base a run is using.
	fetch     string
	stopFetch context.CancelFunc
	// fetching is the base download now going, with how far it has come; nil when none (M7d).
	fetching  atomic.Pointer[fetchProgress]
	gone      bool
	rechecks  int       // recheck orders taken: a self-test that began before the last one is not saved
	cutAt     time.Time // when the last self-test was cut short: the next waits cutAgainAfter
	cuts      int       // self-tests cut short in a row with cutKey: after cutsForVerdict, low memory is saved
	cutKey    string
	busySince time.Time // when a test nobody asked for began waiting for a quiet machine (quietEnough)
	busyLast  time.Time // the last busy reading: a gap over busyGap starts the wait again
	busyKey   string    // the machine key the wait is for
	askedKey  string    // the key a prepare's test is for: waited on, so not held for a quiet machine

	// Hardware names the machine's GPUs and memory (main: host.System and Memory), read at most every
	// hwEvery: a self-test proved on other hardware is not sent. Nil: not part of the key (tests).
	Hardware func(ctx context.Context) (string, bool)
	hwMu     sync.Mutex
	hw       string
	hwAt     time.Time
	box      *outbox
	srv      *serving // the model server (serve.go)
	smOnce   sync.Once
	wake     chan struct{}
	onceOK   sync.Once
}

// active is the run being carried out.
type active struct {
	rec     record
	resumed bool // carried on after a restart: its order was reported when it was first taken
	stop    context.CancelFunc
	why     string // why it is being stopped: stopOwner, stopGuard, stopMoved, stopUnplugged, or "" (the program is stopping)
	state   string
	prog    int
	pack    *engine.Run
	ref     string // the pack it runs, as Packs named it when it started; kept by Prune while it runs
	kill    func() // ends the trainer at once (its container, or its native process group); nil until it started
	// stopOrder is the train.stop order this run is stopping for: its last report carries the order's id,
	// so Wedge hears the stop was carried out only once the run has stopped.
	stopOrder string
	ended     bool // its last report is queued
	mu        sync.Mutex
	doneCh    chan struct{}
}

const (
	stopOwner = "owner"  // a train.stop order
	stopGuard = "guard"  // the memory guard
	stopMoved = "moved"  // Wedge says the run is on another machine now
	stopGone  = "remove" // the machine is leaving LigaX
	// stopUnplugged: the machine went on battery during training (R3.4a).
	stopUnplugged = "unplugged"
)

// record is what is kept on disk about the run, so a restarted program can go on with it.
type record struct {
	OrderID    string              `json:"order_id"`
	Args       protocol.TrainStart `json:"args"`
	Checkpoint string              `json:"checkpoint,omitempty"`
	Step       int                 `json:"step,omitempty"`
	Spent      float64             `json:"gpu_seconds,omitempty"` // seconds the trainer ran, all starts together
	Tokens     int64               `json:"trained_tokens,omitempty"`
	Prog       int                 `json:"progress,omitempty"` // what Wedge was last told, so it never goes back
	// Adapter is the trained adapter, kept once the trainer ended with it: a restart uploads exactly these
	// files and does not train again.
	Adapter *savedAdapter `json:"adapter,omitempty"`
	// StopOrder is a train.stop that came while the run was being carried out (see active.stopOrder).
	StopOrder string `json:"stop_order,omitempty"`
	// Ended: its last report is queued. A restart then waits for Wedge to take it, never runs it again.
	Ended bool `json:"ended,omitempty"`
	// Build is a build.start being carried out (build.go); nil for a training. Args then holds its job_id,
	// attempt, engine and base, so every step a run and a build share reads them from one place.
	Build *protocol.BuildStart `json:"build,omitempty"`
}

type savedAdapter struct {
	Format string                 `json:"format"`
	Dir    string                 `json:"dir"`
	Files  []protocol.PlannedFile `json:"files"`
}

func (m *Manager) init() {
	m.onceOK.Do(func() {
		_ = os.MkdirAll(filepath.Join(m.Dir, "runs"), 0o700)
		_ = os.MkdirAll(filepath.Join(m.Dir, "bases"), 0o700)
		m.box = openOutbox(filepath.Join(m.Dir, "runs", "outbox.json"))
		m.wake = make(chan struct{}, 1)
		if m.Sleep == nil {
			m.Sleep = sleep
		}
		if m.HTTP == nil {
			m.HTTP = &http.Client{Transport: &http.Transport{
				Proxy: http.ProxyFromEnvironment, ResponseHeaderTimeout: time.Minute, IdleConnTimeout: time.Minute,
				TLSHandshakeTimeout: 30 * time.Second,
			}}
		}
	})
}

// Start takes a train.start that checked out. It returns a refusal code, or "" when the run was taken:
// its reports then say how it goes, the first one carrying the order's id.
func (m *Manager) Start(ctx context.Context, orderID string, a protocol.TrainStart) string {
	return m.start(ctx, record{OrderID: orderID, Args: a})
}

// start takes a run, a training or a build (StartBuild), once every reason to refuse it is ruled out.
func (m *Manager) start(ctx context.Context, rec record) string {
	m.init()
	a := rec.Args
	if code := m.refusal(a); code != "" {
		return code
	}
	m.mu.Lock()
	defer m.mu.Unlock()
	if m.cur != nil || m.chore != "" || m.fetch == baseName(a.Base) {
		return CodeBusy
	}
	// Taken last, after every other reason to refuse, so a refusal never holds the lock; and here rather than
	// in Refusal, which only looks: the lock is held from this moment until the run's goroutine ends.
	if code := m.takeTrainLock("run"); code != "" {
		return code
	}
	if err := m.saveRecord(&rec); err != nil {
		m.TrainLock.Drop() // nothing trained: the turn rule does not start
		m.Log.Error("run not taken: its record cannot be written", "error", err.Error())
		return CodeBusy
	}
	m.launch(ctx, rec, false)
	return ""
}

// Refusal says whether a train.start would be refused, and why, without taking it. The order is checked
// here before it is written to the order log, so a refusal Wedge did not hear is refused again when the
// order comes back, never answered "done" from the log.
func (m *Manager) Refusal(a protocol.TrainStart) string {
	m.init()
	if code := m.refusal(a); code != "" {
		return code
	}
	m.mu.Lock()
	defer m.mu.Unlock()
	// The base being downloaded is not whole yet, and the run would fetch into the same folder.
	if m.cur != nil || m.chore != "" || m.fetch == baseName(a.Base) {
		return CodeBusy
	}
	return ""
}

// takeTrainLock takes the box lock for new train work (a run, or a self-test that trains), without waiting.
// "" when taken (or no lock is named); CodeBusy while the other program trains, or it is its turn (Wedge
// places the run elsewhere, or sends it again later); CodeNoTraining when the named lock cannot be used: a
// lock this program cannot take guards nothing, so it takes no train work (the heartbeat says why).
func (m *Manager) takeTrainLock(what string) string {
	err := m.TrainLock.Take(false)
	switch {
	case err == nil:
		return ""
	case boxlock.Busy(err):
		// A self-test owed is tried at every heartbeat: said once a run's worth, not every 20 seconds.
		lvl := slog.LevelInfo
		if what != "run" {
			lvl = slog.LevelDebug
		}
		m.Log.Log(context.Background(), lvl,
			what+" not started: another LigaX program on this machine is training, or has its turn", "reason", err.Error())
		return CodeBusy
	default:
		m.Log.Error(what+" not started: the box training lock cannot be used", "error", err.Error())
		return CodeNoTraining
	}
}

// waitTrainLock is a run carried on after a restart taking the box lock again: it was this program's when
// the program stopped, so it is never held off, but the other program may have taken the lock in the
// moment between (or the lock may have become unusable). It then waits, reported as preparing, rather than
// train beside the other: true once held, or when this run trains no more (only its upload is left, or it
// was told to stop); false when ctx ended first.
func (m *Manager) waitTrainLock(ctx context.Context, a *active) bool {
	if a.rec.Adapter != nil || a.reason() != "" {
		return true
	}
	said := ""
	for {
		err := m.TrainLock.Take(true)
		if err == nil {
			return true
		}
		if err.Error() != said {
			said = err.Error()
			m.Log.Warn("run waits for the box training lock", "job_id", a.rec.Args.JobID, "reason", said)
		}
		if m.Sleep(ctx, lockRetry) != nil {
			return false
		}
	}
}

// lockRetry is how often a resumed run tries the box lock again (a var for tests).
var lockRetry = 5 * time.Second

func (m *Manager) refusal(a protocol.TrainStart) string {
	if m.updating() {
		return CodeBusy
	}
	if m.Standing != nil {
		if s := m.Standing(); s != "" {
			return s
		}
	}
	switch {
	case m.Launcher == nil || m.pack(a.Engine) == "":
		return CodeNoEngine
	case m.Paused != nil && m.Paused():
		return CodePaused
	}
	if m.Limits != nil {
		if l := m.Limits(); l != nil && l.NoTraining {
			return CodeNoTraining
		}
	}
	if m.onBattery() {
		return CodeOnBattery
	}
	return ""
}

func (m *Manager) onBattery() bool {
	if m.OnMains == nil {
		return false
	}
	on := m.OnMains()
	return on != nil && !*on
}

// watchPower stops the run when the machine has been on battery for two readings in a row.
func (m *Manager) watchPower(ctx context.Context, a *active) {
	every := m.PowerEvery
	if every <= 0 {
		every = powerEvery
	}
	t := time.NewTicker(every)
	defer t.Stop()
	low := 0
	for {
		select {
		case <-ctx.Done():
			return
		case <-t.C:
		}
		if !m.onBattery() {
			low = 0
			continue
		}
		if low++; low >= 2 {
			m.Log.Warn("the machine is on battery: training stops, and Wedge starts it again", "job_id", a.rec.Args.JobID)
			a.halt(stopUnplugged)
			return
		}
	}
}

// Resume goes on with a run the program was carrying out when it last stopped, if any.
func (m *Manager) Resume(ctx context.Context) {
	m.init()
	b, err := os.ReadFile(m.recordPath())
	if err != nil {
		_ = os.Remove(m.stopPath()) // no run: a stop for one is left from before
		return
	}
	var rec record
	if json.Unmarshal(b, &rec) != nil || rec.Args.JobID == "" {
		m.Log.Warn("a run's record is damaged; its files are deleted")
		m.forgetRun(rec.Args.JobID, rec.Args.Attempt)
		return
	}
	if n, ok := m.readStop(); ok && n.JobID == rec.Args.JobID && n.Attempt == rec.Args.Attempt && rec.StopOrder == "" {
		rec.StopOrder = n.OrderID
	}
	if rec.Ended {
		if !m.box.holds(rec.Args.JobID, rec.Args.Attempt) {
			m.forgetRun(rec.Args.JobID, rec.Args.Attempt) // its last report is gone: nothing will delete it later
		}
		return // its last report is in the outbox; the files go when Wedge takes it
	}
	m.mu.Lock()
	defer m.mu.Unlock()
	if m.cur == nil {
		m.Log.Info("run goes on", "job_id", rec.Args.JobID, "attempt", rec.Args.Attempt, "step", rec.Step)
		m.launch(ctx, rec, true)
	}
}

// Stop carries out a train.stop. The run's own last report, once it has stopped and its container is
// gone, carries the order's id. A run this machine does not hold is reported stopped at once, so Wedge
// can finish a cancel it is waiting on.
func (m *Manager) Stop(orderID, job string, attempt int) {
	m.init()
	m.mu.Lock()
	cur := m.cur
	m.mu.Unlock()
	if cur != nil && cur.rec.Args.JobID == job && cur.rec.Args.Attempt == attempt {
		cur.mu.Lock()
		settled := cur.ended || cur.stopOrder != ""
		if !settled {
			cur.stopOrder = orderID
			// Kept on disk at once, apart from the run's record (the run's own goroutine writes that): a
			// program killed while the trainer saves then ends the run stopped at its next start.
			m.saveStop(stopNote{JobID: job, Attempt: attempt, OrderID: orderID})
		}
		cur.mu.Unlock()
		if settled {
			// The run already ended, or is stopping for an earlier stop: this one is done as it stands.
			m.box.add(protocol.Report{OrderID: orderID, State: protocol.ReportDone})
			m.poke()
			return
		}
		cur.halt(stopOwner)
		return
	}
	m.box.add(protocol.Report{OrderID: orderID, JobID: job, Attempt: attempt, State: protocol.RunStopped,
		Message: "This run was not on this machine."})
	m.poke()
}

// Running is what the heartbeat says about the run.
func (m *Manager) Running() []protocol.Running {
	m.mu.Lock()
	cur := m.cur
	m.mu.Unlock()
	if cur == nil {
		return []protocol.Running{}
	}
	cur.mu.Lock()
	defer cur.mu.Unlock()
	return []protocol.Running{{OrderID: cur.rec.OrderID, Attempt: cur.rec.Args.Attempt, State: cur.state,
		Progress: cur.prog}}
}

// Send keeps sending waiting reports until ctx ends: at once when a run's state changes, and every few
// seconds otherwise, so progress reports merge instead of one per step.
func (m *Manager) Send(ctx context.Context) {
	m.init()
	t := time.NewTicker(5 * time.Second)
	defer t.Stop()
	for {
		m.flush(ctx)
		select {
		case <-ctx.Done():
			return
		case <-t.C:
		case <-m.wake:
		}
	}
}

func (m *Manager) flush(ctx context.Context) {
	if m.box.empty() {
		return
	}
	token, err := m.Token(ctx)
	if err != nil {
		return
	}
	_ = m.box.flush(ctx, func(ctx context.Context, r protocol.Report) error {
		return m.Wedge.Report(ctx, token, r)
	}, m.taken, m.superseded)
}

// taken runs after Wedge took a report, or refused it for good. The last report of a run ends it here: its
// files go (R5.6). That report is queued only once the trainer has ended and its container is gone.
func (m *Manager) taken(r protocol.Report) {
	if r.JobID != "" && final(r.State) {
		m.forgetRun(r.JobID, r.Attempt)
	}
}

// superseded: the run is on another machine now. Stop it and delete its files; its reports are dropped.
func (m *Manager) superseded(job string, attempt int) {
	m.Log.Info("run no longer on this machine (finished, or moved); stopped and deleted here", "job_id", job, "attempt", attempt)
	m.mu.Lock()
	cur := m.cur
	m.mu.Unlock()
	if cur != nil && cur.rec.Args.JobID == job && cur.rec.Args.Attempt == attempt {
		cur.mu.Lock()
		ended := cur.ended
		cur.mu.Unlock()
		if !ended {
			cur.halt(stopMoved)
			return // the run's own end deletes its files
		}
	}
	m.forgetRun(job, attempt)
}

// Forget stops the run and deletes every file LigaX put here: the machine is leaving (remove).
func (m *Manager) Forget() {
	m.init()
	m.mu.Lock()
	cur := m.cur
	m.mu.Unlock()
	if cur != nil {
		cur.halt(stopGone)
		<-cur.doneCh
	}
	// A base being fetched or a self-test: ended and waited for, so no file is open while it is deleted
	// (Windows cannot delete one) and no part file is left behind.
	m.mu.Lock()
	m.gone = true
	stop, stopFetch := m.stopChore, m.stopFetch
	m.mu.Unlock()
	if stop != nil {
		stop()
	}
	if stopFetch != nil {
		stopFetch()
	}
	m.wg.Wait()
	m.StopServing() // its files are open while it runs
	ForgetFiles(m.Dir, false)
}

// ForgetFiles deletes the runs, the bases, the models and the unpacked packs. The release archives the installer put in
// packs/ stay, since the program cannot fetch them again, unless archives too (uninstall, which must leave
// the folder empty). An unpacked pack is read-only, so it is made writable first.
func ForgetFiles(stateDir string, archives bool) {
	_ = os.RemoveAll(filepath.Join(stateDir, "runs"))
	_ = os.RemoveAll(filepath.Join(stateDir, "bases"))
	_ = os.RemoveAll(filepath.Join(stateDir, "models")) // adapters loaded for chat, and what was served
	n := &Native{Dir: filepath.Join(stateDir, "packs")}
	if archives {
		n.removeTree(n.Dir)
		return
	}
	entries, _ := os.ReadDir(n.Dir)
	for _, e := range entries {
		if !packRef.MatchString(e.Name() + "@sha256:" + strings.Repeat("0", 64)) {
			n.removeTree(filepath.Join(n.Dir, e.Name())) // an unpacked pack, its manifest, a pid file
		}
	}
}

// Wait returns when the run (if any) has ended, after the program was told to stop.
func (m *Manager) Wait() {
	m.mu.Lock()
	cur := m.cur
	m.mu.Unlock()
	if cur != nil {
		<-cur.doneCh
	}
	m.wg.Wait() // a base being fetched or a self-test: both end with the program's context
}

func (m *Manager) poke() {
	select {
	case m.wake <- struct{}{}:
	default:
	}
}

// halt stops the run, whatever it is doing. Ending its context ends a download or an upload, and asks the
// pack to stop: it saves a checkpoint, then ends stopped. The memory guard does not wait for that: the
// container goes at once, since the machine's own programs need the memory now (R1.11).
func (a *active) halt(why string) {
	a.mu.Lock()
	if a.why == "" {
		a.why = why
	}
	kill := a.kill
	a.mu.Unlock()
	a.stop()
	if why == stopGuard && kill != nil {
		go kill()
	}
}

func (a *active) reason() string {
	a.mu.Lock()
	defer a.mu.Unlock()
	return a.why
}

// launch starts the run's goroutine. Called with m.mu held.
func (m *Manager) launch(parent context.Context, rec record, resumed bool) {
	ctx, cancel := context.WithCancel(parent)
	a := &active{rec: rec, resumed: resumed, stop: cancel, state: protocol.RunPreparing, prog: rec.Prog,
		stopOrder: rec.StopOrder, doneCh: make(chan struct{})}
	if rec.StopOrder != "" {
		a.why = stopOwner // told to stop before the program last stopped: it ends stopped, not trained on
	}
	m.cur = a
	go func() {
		defer close(a.doneCh)
		defer cancel()
		if m.KeepAwake != nil {
			// From the first download to the last report: a desktop set to sleep after some quiet minutes would
			// otherwise sleep in the middle of the run, which counts as no one at the machine.
			release, err := m.KeepAwake("LigaX is training a model on this machine")
			if err != nil {
				m.Log.Warn("the machine may sleep during the run; it goes on when it wakes", "error", err.Error())
			}
			defer release()
		}
		if !resumed || m.waitTrainLock(ctx, a) {
			m.work(ctx, parent, a)
		} else {
			m.stopped(parent, a) // stopped, moved or the program is stopping while it waited
		}
		// Let go before the run stops being this program's: released after m.cur is cleared, a new run
		// could find the lock still held by this one, keep it, and lose it here.
		m.TrainLock.Release()
		m.mu.Lock()
		if m.cur == a {
			m.cur = nil
		}
		m.mu.Unlock()
	}()
}

// The folders of one run attempt, named by a hash so nothing from an order becomes a path.
func (m *Manager) runDir(job string, attempt int) string {
	h := sha256.Sum256([]byte(job + "#" + strconv.Itoa(attempt)))
	return filepath.Join(m.Dir, "runs", "r-"+hex.EncodeToString(h[:8]))
}

func (m *Manager) baseDir(repo, rev string) string {
	h := sha256.Sum256([]byte(repo + "@" + rev))
	return filepath.Join(m.Dir, "bases", "b-"+hex.EncodeToString(h[:8]))
}

func (m *Manager) recordPath() string { return filepath.Join(m.Dir, "runs", "current.json") }

func (m *Manager) stopPath() string { return filepath.Join(m.Dir, "runs", "stop.json") }

// stopNote is a train.stop for the run being carried out.
type stopNote struct {
	JobID   string `json:"job_id"`
	Attempt int    `json:"attempt"`
	OrderID string `json:"order_id"`
}

func (m *Manager) saveStop(n stopNote) {
	b, _ := json.Marshal(n)
	tmp := m.stopPath() + ".tmp"
	if os.WriteFile(tmp, b, 0o600) == nil {
		_ = os.Rename(tmp, m.stopPath())
	}
}

func (m *Manager) readStop() (stopNote, bool) {
	var n stopNote
	b, err := os.ReadFile(m.stopPath())
	return n, err == nil && json.Unmarshal(b, &n) == nil && n.OrderID != ""
}

func (m *Manager) saveRecord(r *record) error {
	b, err := json.Marshal(r)
	if err != nil {
		return err
	}
	tmp := m.recordPath() + ".tmp"
	if err := os.WriteFile(tmp, b, 0o600); err != nil {
		return err
	}
	return os.Rename(tmp, m.recordPath())
}

// forgetRun deletes one run attempt's files and, if it is the one on record, the record.
func (m *Manager) forgetRun(job string, attempt int) {
	if job != "" {
		_ = os.RemoveAll(m.runDir(job, attempt))
	}
	if n, ok := m.readStop(); !ok || (n.JobID == job && n.Attempt == attempt) {
		_ = os.Remove(m.stopPath())
	}
	b, err := os.ReadFile(m.recordPath())
	if err != nil {
		return
	}
	var rec record
	if json.Unmarshal(b, &rec) != nil || (rec.Args.JobID == job && rec.Args.Attempt == attempt) {
		_ = os.Remove(m.recordPath())
	}
}

// ownName is a container name only this program uses: the kind, then a short hash of its state folder.
// Two LigaX programs on one machine (a development one beside production, D14) share the Docker daemon,
// and with one fixed name each program's start removed the other's container: its live model server, or
// a self-test under way.
func (m *Manager) ownName(kind string) string {
	h := sha256.Sum256([]byte(filepath.Clean(m.Dir)))
	return kind + "-" + hex.EncodeToString(h[:4])
}

// removeLegacy takes away a container left under the fixed name used before 0.1.11, but only one of this
// program's own: after an update the old build's model server may still run under it, holding the GPU's
// memory. Another program's container under that name is never touched.
func (m *Manager) removeLegacy(name string) {
	if l, ok := m.Launcher.(interface{ RemoveOwned(name, dir string) }); ok {
		l.RemoveOwned(name, m.Dir)
	}
}

// guardFor watches memory while the trainer runs (R1.11). Nil where memory cannot be read.
func (m *Manager) guardFor(a *active) *guard.Guard {
	if m.Memory == nil {
		return nil
	}
	if _, _, ok := m.Memory(); !ok {
		return nil
	}
	return &guard.Guard{
		ReservePct: m.reservePct(),
		Read: func() (uint64, uint64, bool) {
			total, avail, ok := m.Memory()
			return avail, total, ok
		},
		Stop: func(reason string) {
			m.Log.Warn("memory guard", "job_id", a.rec.Args.JobID, "reason", reason)
			a.halt(stopGuard)
		},
	}
}

// memoryCap is what the trainer may use: what is free now less the share kept for everyone else, and no
// more than the machine's policy allows. 0 when memory cannot be read.
func (m *Manager) memoryCap() int64 {
	if m.Memory == nil {
		return 0
	}
	total, avail, ok := m.Memory()
	if !ok || total == 0 {
		return 0
	}
	return m.capFor(total, avail)
}

// idleCap is the cap this machine would give with nothing else running: all its memory free.
func (m *Manager) idleCap() int64 {
	if m.Memory == nil {
		return 0
	}
	total, _, ok := m.Memory()
	if !ok || total == 0 {
		return 0
	}
	return m.capFor(total, total)
}

func (m *Manager) capFor(total, avail uint64) int64 {
	pct := m.reservePct()
	// A further 5% stays free above the guard's line, so a trainer at its cap is not stopped by the guard.
	keep := total / 100 * uint64(min(pct+5, 99))
	if avail <= keep {
		return 0
	}
	c := int64(avail - keep)
	if m.Limits != nil {
		if l := m.Limits(); l != nil && l.MemoryCap > 0 && l.MemoryCap < c {
			c = l.MemoryCap
		}
	}
	return c
}

func sleep(ctx context.Context, d time.Duration) error {
	t := time.NewTimer(d)
	defer t.Stop()
	select {
	case <-ctx.Done():
		return ctx.Err()
	case <-t.C:
		return nil
	}
}
