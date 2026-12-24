package runs

// The self-test (M4d, R1.4): what this machine can do, proved by doing it on the bases Wedge sent with
// `prepare` orders, never guessed from the GPU's name. Wedge places work on a machine only once its
// self-test has passed, and only bases as large as the largest it trained.
//
// It runs when what it proved may have changed: after a base arrives, when the program or a pack is not
// the one the stored result was proved with (after joining, after an update), and on a `recheck`. Never
// while a run is carried out, and a run is never started while it goes: one thing at a time.

import (
	"context"
	"crypto/sha256"
	"encoding/binary"
	"encoding/hex"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"math"
	"os"
	"path/filepath"
	"slices"
	"sort"
	"strings"
	"sync"
	"sync/atomic"
	"time"

	"github.com/ligaxai/ligax-node/engine"
	"github.com/ligaxai/ligax-node/internal/guard"
	"github.com/ligaxai/ligax-node/protocol"
)

// agentMessageTokens is the message a server's self-test answers, as long as an agent's turn usually is.
const agentMessageTokens = 3000

// selftestTimeout bounds one pack's self-test: it trains a few steps and answers one question.
const selftestTimeout = 30 * time.Minute

// SelfTest is the machine's last self-test, as the heartbeat sends it (wedge-machines-v1 `self_test`).
type SelfTest struct {
	State       string   `json:"state"` // running, passed, failed
	At          string   `json:"at"`
	Proved      []string `json:"proved"`
	Reason      *string  `json:"reason"`
	Detail      *string  `json:"detail"`
	TrainUpToB  *float64 `json:"train_up_to_b"`
	RunUpToB    *float64 `json:"run_up_to_b"`
	FirstWordMS *int     `json:"first_word_ms"`
	// TestedBases are the bases this result was proved on, sent with a stored result (M7c). A base held
	// and not listed has not been tested yet: Wedge holds it owed, not failed. Absent from a result saved
	// before M7c, which stands only while exactly the bases it tested are held.
	TestedBases []BaseRef `json:"tested_bases,omitempty"`
}

// BaseRef names a base: its repo id and revision.
type BaseRef struct {
	RepoID   string `json:"repo_id"`
	Revision string `json:"revision"`
}

// heldBase is a base whose every file arrived and checked out.
type heldBase struct {
	RepoID   string  `json:"repo_id"`
	Revision string  `json:"revision"`
	ParamsB  float64 `json:"params_b"`
}

// savedTest is the stored result and what it was proved with.
type savedTest struct {
	Key string `json:"key"`
	// Machine is the key without the bases, and Bases the bases the test held (repo@revision): a base
	// that arrives later leaves the result standing (stillHolds) until the base's own test runs.
	Machine string   `json:"machine,omitempty"`
	Bases   []string `json:"bases,omitempty"`
	Result  SelfTest `json:"result"`
	// Partial: a larger base was cut short for want of memory after a smaller one passed. The pass stands
	// (the machine trains what it proved), and the larger bases alone are tried again after lowMemoryFor.
	Partial bool `json:"partial,omitempty"`
	// RunOwed: the serve pack was not tested because a model server was meant to run. Its run is the one
	// carried from the result before (carriedRun), or none; it is tested for itself once no server is meant
	// to run (serverIdle), and a run missing meanwhile is carried in as soon as a server of this pack is ready.
	RunOwed bool `json:"run_owed,omitempty"`
	// Run is the last run proved, kept across a result saved while the serve pack was owed its test: it is
	// what carriedRun carries once a server of this pack is ready.
	Run *runProof `json:"run,omitempty"`
}

type runProof struct {
	UpToB       *float64 `json:"up_to_b"`
	FirstWordMS *int     `json:"first_word_ms"`
}

// runOf is the run a result proved, or nil.
func runOf(r SelfTest) *runProof {
	if !slices.Contains(r.Proved, "run") || r.RunUpToB == nil || r.FirstWordMS == nil {
		return nil
	}
	return &runProof{UpToB: r.RunUpToB, FirstWordMS: r.FirstWordMS}
}

// lastRun is the run a stored result proved, or the one it kept while its own was owed.
func (s savedTest) lastRun() *runProof {
	if p := runOf(s.Result); p != nil {
		return p
	}
	return s.Run
}

// retryDue says whether a saved result is owed a new test though nothing changed: a low-memory verdict, or
// a pass a larger base was cut short of, a day after it was last tried.
func (s savedTest) retryDue() bool {
	if lowMemoryStale(s.Result) {
		return true
	}
	if !s.Partial {
		return false
	}
	at, err := time.Parse(time.RFC3339, s.Result.At)
	return err == nil && time.Since(at) > lowMemoryFor
}

func (m *Manager) basesPath() string    { return filepath.Join(m.Dir, "bases", "held.json") }
func (m *Manager) selftestPath() string { return filepath.Join(m.Dir, "runs", "selftest.json") }

// Prepare takes a `prepare` order: it fetches the base, checks every file's hash, and then runs the
// self-test again once the machine is idle. It returns a refusal code, or "" when it was taken; the
// heartbeat's `bases` says when the base has arrived, so a fetch that failed is simply sent again by Wedge.
// The download is not a self-test: it does not report `running`, and a run or a model server may go while
// it does (only not on the base being downloaded). A self-test reads the bases, so none starts meanwhile.
func (m *Manager) Prepare(ctx context.Context, p protocol.Prepare) string {
	m.init()
	if m.updating() {
		return CodeBusy // the program is being replaced: Wedge sends the prepare again later
	}
	if m.Standing != nil {
		if s := m.Standing(); s != "" {
			return s // a program the list no longer allows takes no work, a fetch included
		}
	}
	if m.Launcher == nil || len(m.packs()) == 0 {
		return CodeNoEngine
	}
	if m.Paused != nil && m.Paused() {
		return CodePaused
	}
	m.mu.Lock()
	defer m.mu.Unlock()
	if m.gone || m.chore != "" || m.fetch != "" {
		return CodeBusy
	}
	if m.cur != nil && m.cur.rec.Args.Base != nil && baseName(*m.cur.rec.Args.Base) == baseName(p.Base) {
		return CodeBusy // the run is fetching it into the same folder: it is held once the run has it
	}
	fctx, cancel := context.WithCancel(ctx)
	m.fetch, m.stopFetch = baseName(p.Base), cancel
	m.wg.Add(1)
	go func() {
		defer m.wg.Done()
		// At low priority: nobody waits on a self-test base as on a run's (M7d, c). The test after it
		// is not: it measures this machine, and a throttled test would under-report it.
		var ok bool
		inBackground(func() { ok = m.fetchBase(fctx, p.Base) })
		// Wedge sends a prepare when someone asked for the check (Allow, or a run that needs the base), even
		// for a base already held: the test of the machine as it now is, is waited on, and does not wait
		// for a quiet machine. Kept for that key until its result is saved, so a test cut short or held back
		// keeps it, and a later update (another key) is nobody's ask.
		var asked string
		if ok {
			asked, _, _ = m.keys(ctx)
		}
		m.mu.Lock()
		cancel()
		m.fetch, m.stopFetch = "", nil
		if asked != "" {
			m.askedKey = asked
		}
		m.mu.Unlock()
		if ok {
			m.Due(ctx)
		}
	}()
	return ""
}

// fetchProgress is a base download as the heartbeat shows it. total is -1 while, or when, it is unknown.
type fetchProgress struct {
	RepoID, Revision string
	done, total      atomic.Int64
}

// FetchingReport is the heartbeat's `fetching`: the base on its way, the bytes it has and the bytes it
// will have (null while the files are sized, or when storage did not say), or null when nothing
// downloads (M7d). The person who allowed the check sees it go, with the time left worked out from it.
func (m *Manager) FetchingReport() json.RawMessage {
	p := m.fetching.Load()
	if p == nil {
		return json.RawMessage("null")
	}
	done, total := p.done.Load(), p.total.Load()
	var t *int64
	if total >= 0 {
		done = min(done, total)
		t = &total
	}
	b, _ := json.Marshal(map[string]any{
		"repo_id": p.RepoID, "revision": p.Revision, "bytes_done": max(done, 0), "bytes_total": t,
	})
	return b
}

// baseName is how a base is named while it downloads: its repo id and revision.
func baseName(b protocol.BaseFiles) string { return b.RepoID + "@" + b.Revision }

// fetching says whether fetch (the base being downloaded, "" for none) is the base of a run. A base-free run
// (base null) fetches no base, so no download is ever its own: it never waits on one.
func fetching(fetch string, b *protocol.BaseFiles) bool { return b != nil && fetch == baseName(*b) }

// startChore marks a chore as going and gives it a context Forget can end. Called with m.mu held.
func (m *Manager) startChore(ctx context.Context, what string) context.Context {
	cctx, cancel := context.WithCancel(ctx)
	m.chore, m.stopChore = what, cancel
	m.wg.Add(1)
	return cctx
}

func (m *Manager) endChore() {
	m.mu.Lock()
	if m.stopChore != nil {
		m.stopChore()
	}
	m.chore, m.stopChore = "", nil
	m.mu.Unlock()
}

func (m *Manager) fetchBase(ctx context.Context, b protocol.BaseFiles) bool {
	dir := m.baseDir(b.RepoID, b.Revision)
	if err := os.MkdirAll(dir, 0o700); err != nil {
		m.Log.Error("base folder", "error", err.Error())
		return false
	}
	prog := &fetchProgress{RepoID: b.RepoID, Revision: b.Revision}
	prog.total.Store(-1) // unknown while the files are sized, never 0 of 0
	m.fetching.Store(prog)
	defer m.fetching.Store(nil)
	f := &fetcher{HTTP: m.HTTP, Free: m.Free, Sleep: m.Sleep, Got: func(n int64) { prog.done.Add(n) }}
	// The sizes first, so the person waiting sees how much is left from the start, not only once the
	// largest file begins. A file already held counts as done; one storage will not size leaves the
	// total unknown (null), never a guess.
	total := int64(0)
	for _, file := range b.Files {
		dest := filepath.Join(dir, file.Name)
		n := int64(-1)
		if ok, _ := hasMarker(dest, file.SHA256); ok {
			if st, err := os.Stat(dest); err == nil {
				n = st.Size()
				prog.done.Add(n)
			}
		} else {
			n = f.size(ctx, file.Link)
		}
		if n < 0 || total < 0 {
			total = -1
			continue
		}
		total += n
	}
	prog.total.Store(total)
	for _, file := range b.Files {
		if err := f.fetch(ctx, file.Link, file.SHA256, filepath.Join(dir, file.Name)); err != nil {
			m.Log.Warn("base not fetched", "repo", b.RepoID, "error", scrub(err))
			return false
		}
	}
	var weights []string
	for _, file := range b.Files {
		if strings.HasSuffix(file.Name, ".safetensors") {
			weights = append(weights, filepath.Join(dir, file.Name))
		}
	}
	params, err := countParams(weights)
	if err != nil || params <= 0 {
		// A base whose size cannot be read proves nothing: the self-test would claim a size it guessed.
		m.Log.Warn("base not used: its size cannot be read", "repo", b.RepoID)
		return false
	}
	held := m.held()
	kept := held[:0]
	for _, h := range held {
		if h.RepoID != b.RepoID || h.Revision != b.Revision {
			kept = append(kept, h)
		}
	}
	kept = append(kept, heldBase{RepoID: b.RepoID, Revision: b.Revision, ParamsB: params})
	if err := writeJSON(m.basesPath(), kept); err != nil {
		m.Log.Error("bases list not written", "error", err.Error())
		return false
	}
	m.Log.Info("base ready", "repo", b.RepoID, "params_b", params)
	return true
}

// held lists the bases that arrived whole, whose folder is still there.
func (m *Manager) held() []heldBase {
	var list []heldBase
	if b, err := os.ReadFile(m.basesPath()); err == nil && json.Unmarshal(b, &list) == nil {
		out := list[:0]
		for _, h := range list {
			if _, err := os.Stat(m.baseDir(h.RepoID, h.Revision)); err == nil {
				out = append(out, h)
			}
		}
		return out
	}
	return nil
}

// Bases is the heartbeat's `bases`: what this machine holds, so Wedge sends no base twice.
func (m *Manager) Bases() json.RawMessage {
	m.init()
	list := m.held()
	if list == nil {
		list = []heldBase{}
	}
	b, _ := json.Marshal(list)
	return b
}

// SelfTestReport is the heartbeat's `self_test`: running while it goes, else the stored result for what
// the machine has now. A result proved with another program, pack or base set is not sent: it would
// claim what the machine as it is now has not shown.
func (m *Manager) SelfTestReport() json.RawMessage {
	m.init()
	m.mu.Lock()
	chore, fetch := m.chore, m.fetch
	m.mu.Unlock()
	running := func() json.RawMessage {
		b, _ := json.Marshal(SelfTest{State: "running", At: time.Now().UTC().Format(time.RFC3339), Proved: []string{}})
		return b
	}
	if chore != "" {
		return running()
	}
	// A base being downloaded is not a self-test: what the machine proved still holds, and Wedge places a
	// run on a base it proved while a larger one arrives.
	if s, ok := m.saved(); ok && m.stillHolds(context.Background(), s) {
		r := s.Result
		r.TestedBases = nil
		for _, name := range s.Bases {
			if i := strings.LastIndex(name, "@"); i > 0 {
				r.TestedBases = append(r.TestedBases, BaseRef{RepoID: name[:i], Revision: name[i+1:]})
			}
		}
		b, _ := json.Marshal(r)
		return b
	}
	// Nothing proved yet and the first base on its way: the test is under way, not missing. Null would say
	// the program does not test itself, and nothing can be placed here either way.
	if fetch != "" {
		return running()
	}
	return json.RawMessage("null")
}

// stillHolds says whether a stored result is true of the machine as it is now: the same program, packs,
// hardware and policy, and every base it tested still here. A base that arrived since does not undo it:
// the result claims nothing about that base (its sizes are what the tested bases proved), and the base is
// tested at the next idle moment. A tested base removed does undo it.
func (m *Manager) stillHolds(ctx context.Context, s savedTest) bool {
	key, machine, bases := m.keys(ctx)
	if s.Key == key {
		return true
	}
	if s.Machine == "" || s.Machine != machine || len(s.Bases) == 0 {
		return false // saved before results named their bases: only the exact key says it still holds
	}
	for _, b := range s.Bases {
		if !slices.Contains(bases, b) {
			return false
		}
	}
	return true
}

// Recheck forgets the stored result, so the self-test runs again at the next chance (a `recheck` order).
func (m *Manager) Recheck(ctx context.Context) {
	m.init()
	m.mu.Lock()
	m.rechecks++ // a self-test going now began before it: its result is not saved
	m.cutAt, m.cuts, m.cutKey = time.Time{}, 0, ""
	_ = os.Remove(m.selftestPath())
	m.mu.Unlock()
	m.Due(ctx)
}

// Due starts the self-test when it is owed and the machine is free: bases are held, and no result was
// proved with what the machine has now. The agent calls it every heartbeat; it returns at once.
//
// It trains for real on the owner's machine, so it takes no more than a run may: never on battery, never
// when too little memory is free for a run, capped and watched by the memory guard, and the machine is
// kept awake while it goes.
func (m *Manager) Due(ctx context.Context) {
	m.init()
	if m.Launcher == nil || len(m.testPacks()) == 0 && m.carriedRun() == nil || len(m.held()) == 0 {
		return
	}
	if m.barred() {
		return // a self-test runs packs: not while the list allows this program no work
	}
	if m.updating() {
		return // the program is being replaced; the new one tests when it is due
	}
	if m.MayTest != nil && !m.MayTest() {
		return // M7d: a workspace's machine whose check nobody allowed (or was withdrawn) tests nothing
	}
	if m.Paused != nil && m.Paused() || m.onBattery() {
		return
	}
	if m.Memory != nil {
		if _, _, ok := m.Memory(); ok && m.memoryCap() == 0 {
			return // too little free for a run: tried again at a later heartbeat
		}
	}
	if _, known := m.hardware(ctx); !known {
		return // tried again at a later heartbeat
	}
	key, machine, bases := m.keys(ctx)
	// A day-later try for a larger base starts above what was proved: the smaller base is not trained
	// again, and a try cut short keeps the pass (it is the floor): the pass is kept across the retry, though
	// the machine reports `running`, with no size, while the larger base is tried.
	var floor *float64
	// Asked for: no result yet (a first test after the person allowed it, or a recheck), or only the bases
	// changed (a base someone's consent or run brought). Nobody waits on the rest (an update, a day-later
	// retry, a server's own test), so those wait for a quiet machine (M7d).
	asked := true
	if s, ok := m.saved(); ok && s.Key == key {
		if s.RunOwed && !slices.Contains(s.Result.Proved, "run") {
			m.carryInto(s, key) // nothing is run: the stored result takes the proof of a ready server
		}
		if !s.retryDue() && !(s.RunOwed && m.serverIdle()) {
			m.mu.Lock()
			if m.fetch == "" && m.askedKey == key {
				m.askedKey = "" // what was asked for is proved already
			}
			m.mu.Unlock()
			return
		}
		if s.Partial && s.Result.State == "passed" {
			floor = s.Result.TrainUpToB
		}
		asked = false
	} else if ok && (s.Machine == "" || s.Machine != machine) {
		asked = false
	}
	m.mu.Lock()
	defer m.mu.Unlock()
	if m.gone || m.cur != nil || m.chore != "" || m.fetch != "" || ctx.Err() != nil {
		return // a download changes the bases: the test runs once it ends (Prepare calls Due again)
	}
	if !asked && m.askedKey != key && !m.quietEnough(machine) {
		return
	}
	m.busySince, m.busyLast, m.busyKey = time.Time{}, time.Time{}, ""
	// Cut short for want of memory lately: the owner is using it. Not every heartbeat: each try trains.
	if !m.cutAt.IsZero() && time.Since(m.cutAt) < cutAgainAfter {
		return
	}
	// A self-test that trains is training (D14): it takes the box lock like a run, and waits for a later
	// heartbeat while the other LigaX program on this machine trains or has its turn. One that only serves
	// does not: answering is not locked. The packs are worked out once, here under m.mu, and the test runs
	// exactly these: worked out again in the goroutine, a new release list or a policy change in between
	// could add a trainer the lock was never taken for.
	packs := m.testPacks()
	mayTrain, locked := false, false
	if slices.ContainsFunc(packs, func(eng string) bool { return strings.HasPrefix(eng, "train-") }) {
		if m.takeTrainLock("self-test") != "" {
			return
		}
		mayTrain, locked = true, m.TrainLock.Held() // no lock named: may train, nothing to release
	}
	began := m.rechecks
	cctx := m.startChore(ctx, "selftest")
	go func() {
		defer m.wg.Done()
		defer m.endChore()
		if locked {
			defer m.TrainLock.Release() // before endChore (deferred later, so run first): see launch
		}
		if m.KeepAwake != nil {
			if release, err := m.KeepAwake("LigaX is testing this machine"); err == nil {
				defer release()
			}
		}
		res, cut, partial, owed := m.selftest(cctx, floor, packs, mayTrain)
		// Cut short (the guard, too little memory free to cap it) before anything passed: not saved,
		// and owed again, until cutsForVerdict in a row save low memory. The program stopping, the
		// machine leaving or a recheck while it ran: never saved. The check and the write hold the lock
		// Recheck takes, so a recheck cannot land between them.
		m.mu.Lock()
		defer m.mu.Unlock()
		if cut && cctx.Err() == nil && m.rechecks == began {
			// Cut short again and again with the same machine and bases: it is not the moment, it is the
			// machine (a desktop never has more free, or the test itself takes the memory the guard keeps).
			// Saved, so it is not trained on every cutAgainAfter; the verdict is tried again after a day.
			if m.cutKey != key {
				m.cuts, m.cutKey = 0, key
			}
			m.cuts++
			if m.cuts < cutsForVerdict {
				m.cutAt = time.Now() // a recheck that came meanwhile is not made to wait
				m.Log.Info("self-test cut short: owed again", "times", m.cuts)
				return
			}
			res, cut = tooLittleMemory(), false
		}
		if cut || cctx.Err() != nil || m.rechecks != began {
			m.Log.Info("self-test cut short: owed again")
			return
		}
		m.cutAt, m.cuts, m.cutKey = time.Time{}, 0, ""
		if partial {
			m.Log.Info("self-test: a larger base was cut short; the smaller pass stands", "train_up_to_b", *res.TrainUpToB)
		}
		run := runOf(res)
		if prev, ok := m.saved(); ok && run == nil && owed {
			run = prev.lastRun()
		}
		if err := writeJSON(m.selftestPath(), savedTest{Key: key, Machine: machine, Bases: bases, Result: res, Partial: partial, RunOwed: owed, Run: run}); err != nil {
			m.Log.Error("self-test not saved", "error", err.Error())
		} else if m.askedKey == key {
			m.askedKey = "" // answered
		}
		m.Log.Info("self-test", "state", res.State, "proved", strings.Join(res.Proved, ","))
	}()
}

// busyLoad is the load, per processor, above which the owner is taken to be using the machine: more than
// half its processors kept busy over the last minute.
const busyLoad = 0.5

// busyWaitMax bounds how long a test nobody asked for waits for a quiet machine: an updated machine takes
// no work until its test passes again, so a machine always busy is tested anyway after this (the memory
// cap and guard still hold the test back from what the owner uses).
const busyWaitMax = 2 * time.Hour

// busyGap is how long without a busy reading starts the wait again: time the test could not have run
// anyway (on battery, a run going, a download) does not count toward busyWaitMax.
const busyGap = 5 * time.Minute

// quietEnough says whether a test nobody is waiting on may start now: the machine's load is low, or it
// cannot be read, or this machine's test has been held back by load for busyWaitMax. The wait belongs to
// one machine key: an update after another starts it again. Called with m.mu held.
func (m *Manager) quietEnough(machine string) bool {
	if m.CPULoad == nil {
		return true
	}
	l := m.CPULoad()
	if l == nil || *l <= busyLoad {
		return true
	}
	now := time.Now()
	if m.busyKey != machine || m.busySince.IsZero() || now.Sub(m.busyLast) > busyGap {
		m.busySince, m.busyKey = now, machine
		m.Log.Info("self-test waits for a quiet machine", "load_per_cpu", *l)
	}
	m.busyLast = now
	return now.Sub(m.busySince) >= busyWaitMax
}

// testPacks are the packs whose self-test may run here: trainers, unless the machine's own policy allows
// no training (R1.7); servers, unless it allows no chat, on a launcher that serves (M5c: Linux), and not while
// the model server holds the GPU (it is proving run already).
func (m *Manager) testPacks() []string {
	var out []string
	var l *protocol.Limits
	if m.Limits != nil {
		l = m.Limits()
	}
	_, serves := m.Launcher.(serveLauncher)
	for _, eng := range sortedKeys(m.packs()) {
		switch {
		case strings.HasPrefix(eng, "train-") && (l == nil || !l.NoTraining):
			out = append(out, eng)
		case strings.HasPrefix(eng, "serve-") && serves && (l == nil || !l.NoChat) && m.serverIdle():
			out = append(out, eng)
		}
	}
	return out
}

// carriedRun is the run proof the stored result holds, when a serve pack would be tested but for the
// model server answering now (testPacks leaves it out): the server running is the pack running. Nil when
// nothing is served, when the policy now refuses chat, or when nothing proved run before.
func (m *Manager) carriedRun() *SelfTest {
	if _, serves := m.Launcher.(serveLauncher); !serves {
		return nil
	}
	// Only a server that came up, with the pack the machine has now: one still starting may never be ready,
	// and one of the pack before proves nothing about this one.
	// Any ready server will do: each runs its own base on the same pack, and the proof is of the pack.
	sv := m.sv()
	type ready struct{ engine, ref string }
	var cands []ready
	sv.mu.Lock()
	for _, b := range sv.servers {
		if b.cur == nil || b.set == nil {
			continue
		}
		select {
		case <-b.cur.ready:
			cands = append(cands, ready{b.set.Engine, b.cur.ref})
		default:
		}
	}
	sv.mu.Unlock()
	found := false
	for _, c := range cands { // compared after the unlock: m.pack takes rmu (see ServePolicy)
		found = found || c.ref == m.pack(c.engine)
	}
	if !found {
		return nil
	}
	if m.Limits != nil {
		if l := m.Limits(); l != nil && l.NoChat {
			return nil
		}
	}
	s, ok := m.saved()
	if !ok {
		return nil
	}
	p := s.lastRun()
	if p == nil {
		return nil
	}
	return &SelfTest{Proved: []string{"run"}, RunUpToB: p.UpToB, FirstWordMS: p.FirstWordMS}
}

// serveSkipped says whether a serve pack would be tested but for a model server meant to run (testPacks).
func (m *Manager) serveSkipped() bool {
	if _, serves := m.Launcher.(serveLauncher); !serves || m.serverIdle() {
		return false
	}
	if l := m.limits(); l != nil && l.NoChat {
		return false
	}
	for eng := range m.packs() {
		if strings.HasPrefix(eng, "serve-") {
			return true
		}
	}
	return false
}

// carryInto puts a ready server's run into a stored result that is owed one, without testing anything: the
// server came up on this pack after the test ran (a release, or a start slower than the test).
func (m *Manager) carryInto(s savedTest, key string) {
	c := m.carriedRun()
	if c == nil {
		return
	}
	m.mu.Lock()
	defer m.mu.Unlock()
	if cur, ok := m.saved(); !ok || cur.Key != key || slices.Contains(cur.Result.Proved, "run") || m.chore != "" {
		return // changed meanwhile, or a self-test is running and will write its own
	}
	s.Result.Proved = append(s.Result.Proved, "run")
	sort.Strings(s.Result.Proved) // run, then train: as selftest lists them
	s.Result.RunUpToB, s.Result.FirstWordMS = c.RunUpToB, c.FirstWordMS
	if s.Result.State != "passed" {
		s.Result.State, s.Result.Reason, s.Result.Detail = "passed", nil, nil
	}
	if err := writeJSON(m.selftestPath(), s); err != nil {
		m.Log.Error("self-test not saved", "error", err.Error())
	}
}

// selftest runs each pack's self-test, one held base at a time from the smallest, and joins what they
// proved: a machine has passed when any pack proved something. It fails, with the first pack's reason,
// when none did. One base at a time, because the largest may not fit in what the machine has free while a
// smaller one does: tested together, the guard ending the run threw away what the smaller had proved, and
// a machine that trains 2B never got a reading (a 32 GB Mac with a 4B base, live).
//
// cut is true when a pack was stopped for what the machine was doing before it proved anything: nothing is
// decided. partial is true when a larger base was cut short after a smaller one passed: the pass stands.
// floor, when set, is the size an earlier test proved: only larger bases are tried, and it stands as passed.
// packs are the packs to test, as Due worked them out; mayTrain says Due took the box lock for them (or none
// is named). Without it no trainer is tested, whatever packs says.
func (m *Manager) selftest(ctx context.Context, floor *float64, packs []string, mayTrain bool) (_ SelfTest, cut, partial, owed bool) {
	out := SelfTest{State: "failed", At: time.Now().UTC().Format(time.RFC3339), Proved: []string{}}
	bases := m.held()
	sort.SliceStable(bases, func(i, j int) bool { return bases[i].ParamsB < bases[j].ParamsB })
	proved := map[string]bool{}
	var failed *engine.Event
	for _, eng := range packs {
		if strings.HasPrefix(eng, "train-") && !mayTrain {
			continue // belt and braces: a trainer is never tested without the box lock (D14)
		}
		var best *float64
		var wordMS *int
		if floor != nil && strings.HasPrefix(eng, "train-") {
			v := *floor
			best = &v
		}
		for _, b := range bases {
			if best != nil && b.ParamsB <= *best {
				continue // proved already
			}
			dir := m.baseDir(b.RepoID, b.Revision)
			req := []map[string]any{{"repo_id": b.RepoID, "revision": b.Revision, "path": dir, "params_b": b.ParamsB}}
			res, ev := m.selftestPack(ctx, eng, m.pack(eng), req, []Mount{{Path: dir}})
			if server := strings.HasPrefix(eng, "serve-"); server && ev == nil {
				// A server proves run, and only with the size it ran and a first word it measured (SPEC).
				if !slices.Contains(res.Proved, "run") || res.RunUpToB == nil || *res.RunUpToB <= 0 ||
					res.FirstWordMS == nil || *res.FirstWordMS <= 0 {
					break
				}
				best = maxSize(best, res.RunUpToB, b.ParamsB)
				wordMS = res.FirstWordMS
				continue
			}
			if ctx.Err() != nil {
				return out, true, false, false
			}
			if ev == errCutShort || ev == errTooLittleFree {
				if best == nil {
					return out, true, false, false
				}
				partial = true
				break
			}
			if ev != nil {
				// A larger base failing for good (too big for this GPU) leaves what a smaller one proved.
				if best == nil && failed == nil {
					failed = ev
				}
				break
			}
			// A trainer proves train, and only with the size it trained (SPEC): anything else it claims
			// is dropped, never taken as shown. Never more than the base it was given.
			if !slices.Contains(res.Proved, "train") || res.TrainUpToB == nil || *res.TrainUpToB <= 0 {
				break
			}
			best = maxSize(best, res.TrainUpToB, b.ParamsB)
		}
		if best != nil && strings.HasPrefix(eng, "serve-") {
			proved["run"] = true
			out.RunUpToB = maxSize(out.RunUpToB, best, math.Inf(1))
			out.FirstWordMS = wordMS // the largest base's: the slowest first word Wedge may count on
		} else if best != nil {
			proved["train"] = true
			out.TrainUpToB = maxSize(out.TrainUpToB, best, math.Inf(1))
		}
	}
	// A server that is answering now is not stopped to be tested (testPacks): the proof it gave before
	// stands, or an update of the program would cost a serving machine its run until nobody chats.
	if owed = m.serveSkipped(); owed {
		if c := m.carriedRun(); c != nil && !proved["run"] {
			proved["run"] = true
			out.RunUpToB, out.FirstWordMS = c.RunUpToB, c.FirstWordMS
		}
	}
	for _, p := range []string{"run", "train"} {
		if proved[p] {
			out.Proved = append(out.Proved, p)
		}
	}
	if len(out.Proved) > 0 {
		out.State = "passed"
		return out, false, partial, owed
	}
	reason, detail := "other", "No engine on this machine passed its self-test."
	if failed != nil {
		if engine.SelftestReasons[failed.Reason] {
			reason = failed.Reason
		}
		if failed.Detail != "" {
			detail = failed.Detail
		}
	}
	if r := []rune(detail); len(r) > 200 {
		detail = string(r[:200])
	}
	out.Reason, out.Detail = &reason, &detail
	return out, false, false, owed
}

// errCutShort is a pack's test ended by the memory guard, or never started for want of free memory. Like
// errTooLittleFree it is not a verdict by itself: the test is tried again after cutAgainAfter, and only
// cutsForVerdict in a row save low memory (after a smaller base passed, the pass is saved as partial).
var errCutShort = &engine.Event{T: "error", Code: "selftest_failed", Reason: "low_memory"}

// errTooLittleFree is low memory reported by the pack itself under a cap from what was free: cut short like
// errCutShort. Both count toward cutsForVerdict: the verdict lasts lowMemoryFor, so a machine whose test
// the guard always stops (others always use the memory, or the test itself takes what the guard keeps)
// costs a try a day, not a training run every cutAgainAfter for ever.
var errTooLittleFree = &engine.Event{T: "error", Code: "selftest_failed", Reason: "low_memory"}

// cutAgainAfter is how long after a self-test cut short the next is tried (a var for tests).
var cutAgainAfter = 15 * time.Minute

// cutsForVerdict self-tests cut short in a row, on the same machine and bases, about an hour apart (a test nobody asked for also waits up to
// busyWaitMax for a quiet machine before each try, so its verdict can take most of a day), and
// low memory is the machine's: saved as failed until something changes or a recheck comes.
const cutsForVerdict = 4

// lowMemoryFor is how long a low-memory verdict stands before the test is tried again: a machine judged by
// a busy hour recovers by itself, and one that is too small costs a try a day.
const lowMemoryFor = 24 * time.Hour

func lowMemoryStale(r SelfTest) bool {
	if r.State != "failed" || r.Reason == nil || *r.Reason != "low_memory" {
		return false
	}
	at, err := time.Parse(time.RFC3339, r.At)
	return err == nil && time.Since(at) > lowMemoryFor
}

func tooLittleMemory() SelfTest {
	reason, detail := "low_memory", "The self-test did not have enough free memory to train, several times over an hour."
	return SelfTest{State: "failed", At: time.Now().UTC().Format(time.RFC3339), Proved: []string{}, Reason: &reason, Detail: &detail}
}

// selftestPack runs one pack's self-test. It returns the result, or the failing event (one is made up
// when the pack could not start or broke the SPEC).
func (m *Manager) selftestPack(
	ctx context.Context, eng, image string, bases []map[string]any, mounts []Mount,
) (engine.SelftestResult, *engine.Event) {
	fail := func(detail string) (engine.SelftestResult, *engine.Event) {
		return engine.SelftestResult{}, &engine.Event{T: "error", Code: "selftest_failed", Reason: "other", Detail: detail}
	}
	ctx, cancel := context.WithTimeout(ctx, selftestTimeout)
	defer cancel()
	if puller, ok := m.Launcher.(interface {
		Pull(context.Context, string) error
	}); ok && strings.Contains(image, "@") {
		if err := puller.Pull(ctx, image); err != nil {
			m.Log.Warn("self-test: pack image", "engine", eng, "error", err.Error())
			return fail("This machine could not get the " + eng + " engine.")
		}
	}
	name := m.ownName("ligax-selftest-" + eng)
	m.removeLegacy("ligax-selftest-" + eng)
	m.Launcher.Remove(name)
	defer m.Launcher.Remove(name)
	var socket string
	command := m.Launcher.Command
	if sl, ok := m.Launcher.(serveLauncher); ok && strings.HasPrefix(eng, "serve-") {
		// A server measures through a socket in its own folder, as it serves (engine/SPEC.md).
		dir := m.socketDir() + "-test"
		_ = os.RemoveAll(dir)
		if err := os.MkdirAll(dir, 0o700); err != nil {
			return fail("This machine could not start the " + eng + " engine.")
		}
		defer os.RemoveAll(dir)
		mounts = append(mounts, Mount{Path: dir, Write: true})
		socket, command = filepath.Join(dir, "chat.sock"), sl.ServeCommand
	}
	cmd, err := command(image, name, mounts)
	if err == nil {
		if p, ok := m.Launcher.(interface{ Prepare([]Mount) error }); ok {
			err = p.Prepare(mounts)
		}
	}
	if err != nil {
		m.Log.Error("self-test: pack command", "engine", eng, "error", err.Error())
		return fail("This machine could not start the " + eng + " engine.")
	}
	req := map[string]any{"v": 1, "bases": bases, "agent_message_tokens": agentMessageTokens}
	if socket != "" {
		req["socket"] = socket
	}
	limit := m.memoryCap()
	if limit > 0 {
		req["memory_cap_bytes"] = limit
	} else if m.Memory != nil {
		if _, _, ok := m.Memory(); ok {
			return engine.SelftestResult{}, errCutShort // as a run: never uncapped (work.go)
		}
	}
	run, err := engine.Pack{Command: cmd, MemoryLimit: uint64(max(limit, 0))}.Start(ctx, "selftest", req)
	if err != nil {
		m.Log.Error("self-test: pack start", "engine", eng, "error", err.Error())
		return fail("This machine could not start the " + eng + " engine.")
	}
	run.Discard() // progress is not shown: the machine reads `running` until it ends
	// The memory guard watches it as it watches a run (R1.11): over the line, the test is ended. It is
	// never a pass, and never a failure either: the owner needed the memory, and the test is owed again.
	var tripped atomic.Bool
	if g := m.testGuard(func() { tripped.Store(true); run.Kill() }); g != nil {
		gctx, gstop := context.WithCancel(ctx)
		g.Guard()
		go g.Run(gctx)
		defer func() { g.Release(); gstop() }()
	}
	end := run.Final()
	if tripped.Load() {
		return engine.SelftestResult{}, errCutShort
	}
	if end.T != "result" {
		if end.Code == "selftest_failed" || end.Code == "no_gpu" {
			if end.Code == "no_gpu" {
				end.Reason = "no_gpu"
			}
			// Under a cap from what was free then, low memory is the moment, not the machine: a live pass
			// on a shared box passed the smallest base, then failed it two minutes later with others'
			// programs holding the memory. Only uncapped (memory unreadable) is it the machine's limit.
			// With about the cap an idle machine gets, though, nothing else was in the way: the machine is too
			// small, which is saved, or it would train and fail every cutAgainAfter for good.
			if end.Reason == "low_memory" && limit > 0 && float64(limit) < 0.9*float64(m.idleCap()) {
				return engine.SelftestResult{}, errTooLittleFree
			}
			return engine.SelftestResult{}, &end
		}
		// What the pack wrote to standard error is the only trace of why (a live Mac test ended with exit
		// 126 from its sandbox and nothing else said so). The self-test runs on LigaX's pinned bases with
		// no customer data, so its tail may be logged.
		m.Log.Error("self-test: ended without a result", "engine", eng, "end", end.T, "code", end.Code,
			"reason", end.Reason, "message", end.Message, "detail", end.Detail, "stderr_tail", tail(run.Log(), 2048))
		return fail("The " + eng + " engine's self-test ended without a result.")
	}
	var res engine.SelftestResult
	if end.Decode(&res) != nil {
		return fail("The " + eng + " engine's self-test result could not be read.")
	}
	return res, nil
}

// testGuard is the memory guard for a self-test; nil where memory cannot be read.
func (m *Manager) testGuard(stop func()) *guard.Guard {
	if m.Memory == nil {
		return nil
	}
	if _, _, ok := m.Memory(); !ok {
		return nil
	}
	var once sync.Once
	return &guard.Guard{
		ReservePct: m.reservePct(),
		Read: func() (uint64, uint64, bool) {
			total, avail, ok := m.Memory()
			return avail, total, ok
		},
		Stop: func(reason string) {
			m.Log.Warn("memory guard: self-test ended", "reason", reason)
			once.Do(stop)
		},
	}
}

// hwEvery is how often the hardware is read again for the key: a GPU removed shows within this.
const hwEvery = 10 * time.Minute

// hardware is the machine's hardware for the key, and whether it is known. A failed read (nvidia-smi
// timing out, as a first call often does while the driver wakes) keeps the last good one; with none
// yet, it is not known and is read again next time, so no test is keyed on a guess.
func (m *Manager) hardware(ctx context.Context) (string, bool) {
	if m.Hardware == nil {
		return "", true
	}
	m.hwMu.Lock()
	defer m.hwMu.Unlock()
	if m.hwAt.IsZero() || time.Since(m.hwAt) > hwEvery {
		if hw, ok := m.Hardware(ctx); ok {
			m.hw, m.hwAt = hw, time.Now()
		} else if !m.hwAt.IsZero() {
			m.hwAt = time.Now() // the last good one stands until the next try
		}
	}
	return m.hw, !m.hwAt.IsZero()
}

// testKey names what a result was proved with: this program, each pack, each base, the hardware and the
// machine's own policy. Any of them changed, the stored result is not sent and the test runs again.
func (m *Manager) testKey(ctx context.Context) string {
	key, _, _ := m.keys(ctx)
	return key
}

// keys names what a self-test result is about. machine covers the program, hardware, packs and policy;
// key adds the bases held, which is what a test is run against; bases lists those bases (repo@revision,
// sorted). All three come from one reading of the held bases.
func (m *Manager) keys(ctx context.Context) (key, machine string, bases []string) {
	hw, _ := m.hardware(ctx)
	packs := m.packs()
	policy := ""
	if m.Limits != nil {
		if l := m.Limits(); l != nil {
			// A smaller cap may train less; a policy that now allows training needs a test that trained.
			policy = fmt.Sprintf("policy\x00%d\x00%t\x00%t\x00", l.MemoryCap, l.NoTraining, l.NoChat)
		}
	}
	held := m.held()
	sort.Slice(held, func(i, j int) bool {
		return held[i].RepoID+"@"+held[i].Revision < held[j].RepoID+"@"+held[j].Revision
	})
	// key keeps the layout results were saved with before machine and bases were split out, so an update
	// does not throw away every machine's pass.
	k, mh := sha256.New(), sha256.New()
	for _, h := range []io.Writer{k, mh} {
		fmt.Fprintf(h, "v2\x00%s\x00hw\x00%s\x00", m.Version, hw)
		for _, eng := range sortedKeys(packs) {
			fmt.Fprintf(h, "pack\x00%s\x00%s\x00", eng, packs[eng])
		}
	}
	bases = []string{}
	for _, b := range held {
		fmt.Fprintf(k, "base\x00%s\x00%s\x00", b.RepoID, b.Revision)
		bases = append(bases, b.RepoID+"@"+b.Revision)
	}
	io.WriteString(k, policy)
	io.WriteString(mh, policy)
	return hex.EncodeToString(k.Sum(nil)), hex.EncodeToString(mh.Sum(nil)), bases
}

func (m *Manager) saved() (savedTest, bool) {
	var s savedTest
	b, err := os.ReadFile(m.selftestPath())
	if err != nil || json.Unmarshal(b, &s) != nil || s.Key == "" {
		return s, false
	}
	return s, true
}

// countParams adds up the elements of every tensor in the base's safetensors files (the ones its order
// named, nothing else in the folder), from their headers alone. That is the base's size as the files
// say it, not as its name suggests.
func countParams(names []string) (float64, error) {
	if len(names) == 0 {
		return 0, errors.New("no safetensors files")
	}
	var total float64
	for _, name := range names {
		n, err := tensorElements(name)
		if err != nil {
			return 0, err
		}
		total += n
	}
	b := math.Round(total/1e8) / 10 // billions, to one decimal
	if b == 0 && total > 0 {
		b = 0.1 // a very small base is still a base
	}
	return b, nil
}

// maxHeader bounds a safetensors header: a large model's is a few MB.
const maxHeader = 100 << 20

func tensorElements(path string) (float64, error) {
	f, err := os.Open(path)
	if err != nil {
		return 0, err
	}
	defer f.Close()
	var n uint64
	if err := binary.Read(f, binary.LittleEndian, &n); err != nil {
		return 0, err
	}
	if n == 0 || n > maxHeader {
		return 0, errors.New("safetensors header size out of range")
	}
	head := make([]byte, n)
	if _, err := io.ReadFull(f, head); err != nil {
		return 0, err
	}
	var tensors map[string]json.RawMessage
	if err := json.Unmarshal(head, &tensors); err != nil {
		return 0, err
	}
	var total float64
	for name, raw := range tensors {
		if name == "__metadata__" {
			continue
		}
		var t struct {
			Shape []int64 `json:"shape"`
		}
		if err := json.Unmarshal(raw, &t); err != nil {
			return 0, err
		}
		e := 1.0
		for _, d := range t.Shape {
			if d < 0 {
				return 0, errors.New("negative tensor dimension")
			}
			e *= float64(d)
		}
		total += e
	}
	return total, nil
}

func maxSize(cur, got *float64, ceiling float64) *float64 {
	if got == nil || *got <= 0 || math.IsNaN(*got) {
		return cur
	}
	v := math.Min(*got, ceiling)
	if cur == nil || v > *cur {
		return &v
	}
	return cur
}

func sortedKeys(m map[string]string) []string {
	keys := make([]string, 0, len(m))
	for k := range m {
		keys = append(keys, k)
	}
	sort.Strings(keys)
	return keys
}

func writeJSON(path string, v any) error {
	b, err := json.Marshal(v)
	if err != nil {
		return err
	}
	tmp := path + ".tmp"
	if err := os.WriteFile(tmp, b, 0o600); err != nil {
		return err
	}
	return os.Rename(tmp, path)
}
