package update

import (
	"archive/tar"
	"compress/gzip"
	"context"
	"errors"
	"fmt"
	"io"
	"log/slog"
	"os"
	"os/exec"
	"path/filepath"
	"strings"
	"sync"
	"time"

	"github.com/ligaxai/ligax-node/internal/release"
	"github.com/ligaxai/ligax-node/protocol"
)

// Updater carries out `update` orders in the running program, and is the new build's health check.
// Safe for the agent's loop and its own goroutines at once.
type Updater struct {
	Dir     string // the state folder
	Version string // this program's version
	Target  string // GOOS-GOARCH
	GOOS    string
	// List is the release list the machine holds (release.Holder.List); nil, or returning nil: no list.
	List func() *release.List
	// Download fetches an archive the list names, checked by its size and hash (release.Holder.Download).
	Download func(ctx context.Context, archive, sum, dest string) error
	// Busy says a run, a base download, a self-test or a chat is going (runs.Manager.Busy).
	Busy func() bool
	// Packs are the packs this build runs (runs.Manager.PackRefs), kept until the new build is healthy.
	Packs func() []string
	// Restart ends the run so `run` can exec the launcher (main: cancels the agent's context).
	Restart func()
	// OnHealthy runs once a new build passed its health check: the packs kept for going back may go.
	OnHealthy func()
	// Probe runs `<path> version` and returns what it printed; tests set it.
	Probe func(ctx context.Context, path string) (string, error)
	Now   func() time.Time
	// After waits for the health check's deadline (time.After); tests set it.
	After func(d time.Duration) <-chan time.Time
	// Sleep waits between looks at a busy machine before the switch; tests set it.
	Sleep func(d time.Duration)
	// Self is this program's path and Env its environment (os.Environ()): together they say which installed
	// program it would exec, which update-pending records.
	Self string
	Env  []string
	Log  *slog.Logger

	mu      sync.Mutex
	ctx     context.Context
	started time.Time
	working string                // the order being carried out, "" when none
	state   *protocol.UpdateState // downloading or switching, while working
	restart bool                  // a switch or a going back is waiting for `run` to end
	// launcher is the installed program's path as update-pending recorded it, for ExecLauncher.
	launcher string
}

// busyEvery is how often a busy machine is looked at again before the switch.
const busyEvery = 5 * time.Second

// downloadError is a failure on the way to the build, which a later order may get past
// (CodeDownloadFailed); every other failure is the build's own (CodeFailed).
type downloadError struct{ error }

func (e downloadError) Unwrap() error { return e.error }

// Open settles what a previous program left, and starts the health check when this build is the one an
// update switched to. Called once, at start, after the launcher ran.
func (u *Updater) Open(ctx context.Context) {
	u.mu.Lock()
	u.ctx, u.started = ctx, u.now()
	u.mu.Unlock()
	u.logLast()
	p := readPending(u.Dir)
	switch {
	case p == nil:
		// Nothing under way: builds no longer named go, the one program-current names stays (it may be this
		// program), and a download a stop cut short goes too.
		keep := ""
		var cur Current
		if ok, err := readJSON(filepath.Join(u.Dir, CurrentFile), &cur); ok && err == nil {
			keep = cur.Version
		}
		if gone := prune(u.Dir, keep); len(gone) > 0 {
			u.log().Info("old program builds removed", "removed", gone)
		}
	case p.To != u.Version:
		// Switched to p.To, and this program runs instead: the launcher found something wrong and could not
		// say so, or a newer program was installed by hand. Either way that update did not happen.
		// Going back points program-current at the build it came from, or drops it; one that names this
		// program, or prev, stays (the switch stopped between its two writes).
		u.log().Warn("the update did not start", "to", p.To, "running", u.Version)
		if err := rollBack(u.Dir, p, p.To, fmt.Sprintf("%s started instead of %s", u.Version, p.To), u.now()); err != nil {
			u.log().Error("the failed update could not be recorded", "error", err.Error())
		}
	default:
		u.log().Info("checking this update", "from", p.From, "to", p.To, "start", p.Starts)
		go u.watch(ctx)
	}
}

// watch goes back when the health check has not passed within HealthWithin of this start.
func (u *Updater) watch(ctx context.Context) {
	after := u.After
	if after == nil {
		after = time.After
	}
	select {
	case <-ctx.Done():
		return
	case <-after(HealthWithin):
	}
	u.mu.Lock()
	defer u.mu.Unlock()
	p := readPending(u.Dir)
	if p == nil || p.To != u.Version {
		return // healthy meanwhile
	}
	u.log().Warn("the update did not prove healthy in time: going back", "to", p.To)
	u.launcher = p.Launcher
	if err := rollBack(u.Dir, p, p.To, "no health check passed within 10 minutes", u.now()); err != nil {
		u.log().Error("going back", "error", err.Error())
	}
	u.switchLocked()
}

// Healthy is the new build's health check, run after each heartbeat Wedge answered (2xx): healthy when an
// update switched to this version and the list this machine holds supports it. Then the update is over: its
// order id is returned for a `done` report, the older builds go, and the packs kept for going back may too.
// "" otherwise.
func (u *Updater) Healthy() string {
	u.mu.Lock()
	defer u.mu.Unlock()
	if u.restart {
		return ""
	}
	p := readPending(u.Dir)
	if p == nil || p.To != u.Version {
		return ""
	}
	l := u.list()
	if l == nil || !l.IsSupported(u.Version) {
		return ""
	}
	if err := remove(filepath.Join(u.Dir, PendingFile)); err != nil {
		u.log().Error("the update passed its health check but could not be marked so", "error", err.Error())
		return ""
	}
	_ = remove(filepath.Join(u.Dir, FailedFile))
	gone := prune(u.Dir, u.Version)
	u.log().Info("the update passed its health check", "from", p.From, "to", p.To, "removed", gone)
	if u.OnHealthy != nil {
		go u.OnHealthy()
	}
	return p.OrderID
}

// Refusal is the code an `update` order is refused with, "" when it may be carried out. The release list's
// codes and not_in_this_version are permanent for the order; busy is not (the agent does not log it, and
// Wedge sends the order, or a new one, later).
func (u *Updater) Refusal(a protocol.Update) string {
	if u.GOOS == "windows" || u.List == nil || u.Download == nil {
		return CodeNotInThisVersion
	}
	l := u.list()
	if l == nil {
		return "no_release_list"
	}
	if _, err := l.CheckUpdate(u.Version, u.Target, a, u.now()); err != nil {
		var p *release.Problem
		if errors.As(err, &p) {
			return p.Code
		}
		return CodeFailed
	}
	if u.busy() {
		return CodeBusy
	}
	return ""
}

// Updating says an update is under way here: carried out, waiting for the switch, or switched to and not yet
// healthy. The run manager refuses new work meanwhile (runs.Manager.Updating), so the machine is idle when the
// program is replaced.
func (u *Updater) Updating() bool {
	u.mu.Lock()
	working := u.working != "" || u.restart
	u.mu.Unlock()
	return working || readPending(u.Dir) != nil
}

func (u *Updater) busy() bool {
	u.mu.Lock()
	working := u.working != "" || u.restart
	u.mu.Unlock()
	return working || readPending(u.Dir) != nil || (u.Busy != nil && u.Busy())
}

// Start carries out an update order that Refusal let through, out of the agent's way: a download takes
// minutes and the heartbeats go on meanwhile. It ends in a switch (Restart), or in update-result, which the
// agent reports.
func (u *Updater) Start(orderID string, until time.Time, a protocol.Update) {
	u.mu.Lock()
	ctx := u.ctx
	if ctx == nil {
		ctx = context.Background()
	}
	u.working = orderID
	u.state = &protocol.UpdateState{To: a.Version, State: protocol.UpdateDownloading, Since: u.stamp()}
	u.mu.Unlock()
	_ = remove(filepath.Join(u.Dir, FailedFile)) // a new try: the last failure is no longer the news
	go u.carry(ctx, orderID, until, a)
}

func (u *Updater) carry(ctx context.Context, orderID string, until time.Time, a protocol.Update) {
	err := u.install(ctx, orderID, until, a)
	u.mu.Lock()
	defer u.mu.Unlock()
	if err == nil {
		u.log().Info("switching to the new build", "from", u.Version, "to", a.Version, "order_id", orderID)
		u.switchLocked()
		return
	}
	code := CodeFailed
	var de downloadError
	if errors.As(err, &de) || errors.Is(err, context.Canceled) || errors.Is(err, context.DeadlineExceeded) && ctx.Err() != nil {
		code = CodeDownloadFailed
	}
	u.log().Warn("update failed", "to", a.Version, "order_id", orderID, "code", code, "error", err.Error())
	now := u.now().UTC()
	if code == CodeFailed {
		// Only the build's own failure is news for a day: a broken download is tried again by a new order.
		_ = writeJSON(filepath.Join(u.Dir, FailedFile), failed{To: a.Version, Code: code, At: now,
			Detail: err.Error(), Logged: true})
	}
	// The result last: it is what the agent reports, so everything else about the failure is in place first.
	if e := writeJSON(filepath.Join(u.Dir, ResultFile), Result{OrderID: orderID, To: a.Version, Code: code,
		Detail: err.Error(), At: now, Until: until}); e != nil {
		// Not lost: the order is in the log as carried out, and a version other than this one is refused if
		// Wedge sends it again (Outcome).
		u.log().Error("the failed update could not be recorded", "error", e.Error())
	}
	u.working, u.state = "", nil
}

// install downloads, unpacks and checks the build, then switches to it on disk. Every step before the last
// two writes leaves the machine as it was; a failure in between leaves an update-pending the next start
// settles (Open). The running program is never touched.
func (u *Updater) install(ctx context.Context, orderID string, until time.Time, a protocol.Update) error {
	l := u.list()
	if l == nil {
		return errors.New("no release list")
	}
	// Again: the list may have changed since the order was checked.
	b, err := l.CheckUpdate(u.Version, u.Target, a, u.now())
	if err != nil {
		return err
	}
	programs := filepath.Join(u.Dir, ProgramsDir)
	if err := os.MkdirAll(programs, 0o700); err != nil {
		return err
	}
	if err := os.Chmod(programs, 0o700); err != nil {
		return err
	}
	part := filepath.Join(programs, b.Version+".part")
	if err := os.RemoveAll(part); err != nil {
		return err
	}
	if err := os.Mkdir(part, 0o700); err != nil {
		return err
	}
	defer os.RemoveAll(part) // gone by the rename when all went well
	archive := filepath.Join(part, b.Archive)
	if err := u.Download(ctx, b.Archive, b.SHA256, archive); err != nil {
		if errors.Is(err, release.ErrBadArchive) {
			return fmt.Errorf("download: %w", err)
		}
		return downloadError{fmt.Errorf("download: %w", err)}
	}
	bin := filepath.Join(part, exeName())
	if err := unpack(archive, bin); err != nil {
		return fmt.Errorf("unpack: %w", err)
	}
	if err := os.Remove(archive); err != nil {
		return err
	}
	// The build must run here and say it is the version the list names: a build for another system, or one
	// that crashes at once, is never switched to.
	pctx, cancel := context.WithTimeout(ctx, ProbeWithin)
	out, err := u.probe(pctx, bin)
	cancel()
	if err != nil {
		return fmt.Errorf("the new build did not run: %w", err)
	}
	// The first line only: a later line may say what else runs (`ligax-node version`).
	if f := strings.Fields(firstLine(out)); len(f) != 2 || f[0] != "ligax-node" || f[1] != b.Version {
		return fmt.Errorf("the new build says %q, not ligax-node %s", strings.TrimSpace(firstLine(out)), b.Version)
	}
	// Idle at the switch: new work is refused while this runs (Updating), but a chat or a run that began
	// before may still be going. Wait for it until the order expires, then give up with nothing switched.
	for u.Busy != nil && u.Busy() {
		if ctx.Err() != nil {
			return downloadError{ctx.Err()}
		}
		if !u.now().Before(until) {
			return downloadError{errors.New("the machine stayed busy until the order expired")}
		}
		u.sleep(busyEvery)
	}
	if ctx.Err() != nil {
		return downloadError{ctx.Err()}
	}

	u.mu.Lock()
	u.state = &protocol.UpdateState{To: b.Version, State: protocol.UpdateSwitching, Since: u.stamp()}
	u.mu.Unlock()
	dest := filepath.Join(programs, b.Version)
	if err := os.RemoveAll(dest); err != nil { // a build of it from an earlier try: never the one running
		return err
	}
	if err := os.Rename(part, dest); err != nil {
		return err
	}
	sum, err := fileSHA(ProgramPath(u.Dir, b.Version))
	if err != nil {
		return err
	}
	var keep []string
	if u.Packs != nil {
		keep = u.Packs()
	}
	// Going back returns to this build: to the kept build it is, or, when it is the installed program
	// itself, to that. keep is its packs either way.
	var prev *Current
	var cur Current
	if ok, err := readJSON(filepath.Join(u.Dir, CurrentFile), &cur); ok && err == nil && cur.Version == u.Version &&
		intact(u.Dir, cur) {
		prev = &cur
	}
	launcher := u.Self
	if env := u.env(); getenv(env, EnvLaunched) == "1" && getenv(env, EnvLauncher) != "" {
		launcher = getenv(env, EnvLauncher)
	}
	p := Pending{OrderID: orderID, From: u.Version, To: b.Version, At: u.now().UTC(), Until: until, KeepPacks: keep,
		Prev: prev, Launcher: launcher}
	if err := writeJSON(filepath.Join(u.Dir, PendingFile), p); err != nil {
		return err
	}
	// program-current last: until it is written whole, the launcher runs what it ran before.
	if err := writeJSON(filepath.Join(u.Dir, CurrentFile), Current{Version: b.Version, SHA256: sum}); err != nil {
		_ = remove(filepath.Join(u.Dir, PendingFile))
		return err
	}
	u.mu.Lock()
	u.launcher = launcher
	u.mu.Unlock()
	return nil
}

// unpack takes the one program file out of a release archive (ligax-release pack): exactly one member, a
// regular file named ligax-node at the top, at most maxProgram. Anything else is refused, never half used.
func unpack(archive, dest string) error {
	f, err := os.Open(archive)
	if err != nil {
		return err
	}
	defer f.Close()
	gz, err := gzip.NewReader(f)
	if err != nil {
		return err
	}
	tr := tar.NewReader(gz)
	h, err := tr.Next()
	if err != nil {
		return err
	}
	if h.Typeflag != tar.TypeReg || h.Name != exeName() || h.Size <= 0 || h.Size > maxProgram {
		return fmt.Errorf("the archive holds %q, not the one program file", h.Name)
	}
	out, err := os.OpenFile(dest, os.O_WRONLY|os.O_CREATE|os.O_EXCL, 0o700)
	if err != nil {
		return err
	}
	n, err := io.Copy(out, io.LimitReader(tr, maxProgram+1))
	if err == nil {
		err = out.Sync()
	}
	if cerr := out.Close(); err == nil {
		err = cerr
	}
	if err != nil {
		return err
	}
	if n != h.Size {
		return errors.New("the program file is cut short")
	}
	if _, err := tr.Next(); err != io.EOF {
		return errors.New("the archive holds more than the program file")
	}
	// 0755 whatever the service's umask: the launcher, or a person, may run it as another user.
	return os.Chmod(dest, 0o755)
}

func firstLine(s string) string {
	line, _, _ := strings.Cut(s, "\n")
	if len(line) > 80 {
		line = line[:80]
	}
	return line
}

// Outcome is how to answer an update order the order log says was carried out, when Wedge sends it again:
// "" (nothing yet: it is still under way or being checked), done (this program is that version), or refused
// update_failed (it is not: the update failed, or was cut short by a stop before it could say so).
//
// A switch or a going back waiting for `run` to end is not settled either: this program is about to be
// replaced. A result naming the order is the answer whatever this program's version is.
func (u *Updater) Outcome(orderID string, a protocol.Update) (state, code string) {
	u.mu.Lock()
	unsettled := u.working == orderID || u.restart
	u.mu.Unlock()
	if unsettled {
		return "", ""
	}
	if p := readPending(u.Dir); p != nil && p.OrderID == orderID {
		return "", ""
	}
	var r Result
	if ok, err := readJSON(filepath.Join(u.Dir, ResultFile), &r); ok && err == nil && r.OrderID == orderID {
		return protocol.ReportRefused, r.Code
	}
	if a.Version == u.Version {
		return protocol.ReportDone, ""
	}
	// Carried out, and neither this version nor a recorded failure: a stop cut it short before it could say
	// so. Nothing about the build is known, so Wedge may try again.
	return protocol.ReportRefused, CodeDownloadFailed
}

// Results are the failed updates waiting to be reported: zero or one.
func (u *Updater) Results() []Result {
	var r Result
	if ok, err := readJSON(filepath.Join(u.Dir, ResultFile), &r); !ok || err != nil || r.OrderID == "" {
		if ok && (err != nil || r.OrderID == "") {
			_ = remove(filepath.Join(u.Dir, ResultFile)) // damaged: it can name no order
		}
		return nil
	}
	return []Result{r}
}

// Reported deletes the result once Wedge took its report.
func (u *Updater) Reported(orderID string) {
	var r Result
	if ok, err := readJSON(filepath.Join(u.Dir, ResultFile), &r); ok && err == nil && r.OrderID == orderID {
		_ = remove(filepath.Join(u.Dir, ResultFile))
	}
}

// KeepPacks are the packs the build that switched ran, while its update is not yet healthy: pruning keeps
// them, so a machine that goes back still has them.
func (u *Updater) KeepPacks() []string {
	if p := readPending(u.Dir); p != nil {
		return p.KeepPacks
	}
	return nil
}

// State is the heartbeat's `update`: the update under way, this build's health check, or a failure in the
// last FailedFor; nil otherwise.
func (u *Updater) State() *protocol.UpdateState {
	u.mu.Lock()
	if u.state != nil {
		s := *u.state
		u.mu.Unlock()
		return &s
	}
	started := u.started
	u.mu.Unlock()
	if p := readPending(u.Dir); p != nil && p.To == u.Version {
		return &protocol.UpdateState{To: p.To, State: protocol.UpdateChecking, Since: started.UTC().Format(time.RFC3339)}
	}
	var f failed
	if ok, err := readJSON(filepath.Join(u.Dir, FailedFile), &f); ok {
		if err == nil && u.now().Sub(f.At) < FailedFor {
			return &protocol.UpdateState{To: f.To, State: protocol.UpdateFailed, Code: f.Code,
				At: f.At.UTC().Format(time.RFC3339)}
		}
		_ = remove(filepath.Join(u.Dir, FailedFile))
	}
	return nil
}

// Launcher is the installed program's path update-pending recorded, for ExecLauncher; "" when none was.
func (u *Updater) Launcher() string {
	u.mu.Lock()
	defer u.mu.Unlock()
	return u.launcher
}

// logLast writes into the log file why the last update failed, once: a Mac's launcher writes to nowhere, so
// a going back it decided on, with an order or without, is otherwise never seen.
func (u *Updater) logLast() {
	var r Result
	if ok, err := readJSON(filepath.Join(u.Dir, ResultFile), &r); ok && err == nil {
		u.log().Warn("the last update failed", "order_id", r.OrderID, "to", r.To, "code", r.Code, "detail", r.Detail)
	}
	var f failed
	path := filepath.Join(u.Dir, FailedFile)
	if ok, err := readJSON(path, &f); ok && err == nil && !f.Logged {
		if r.OrderID == "" {
			u.log().Warn("the last update failed", "to", f.To, "code", f.Code, "detail", f.Detail)
		}
		f.Logged = true
		_ = writeJSON(path, f)
	}
}

// Restarting says `run` should exec the launcher once it has stopped: to switch, or to go back.
func (u *Updater) Restarting() bool {
	u.mu.Lock()
	defer u.mu.Unlock()
	return u.restart
}

// switchLocked asks `run` to end and exec the launcher. u.mu is held.
func (u *Updater) switchLocked() {
	if u.restart {
		return
	}
	u.restart = true
	if u.Restart != nil {
		u.Restart()
	}
}

func (u *Updater) list() *release.List {
	if u.List == nil {
		return nil
	}
	return u.List()
}

func (u *Updater) probe(ctx context.Context, path string) (string, error) {
	if u.Probe != nil {
		return u.Probe(ctx, path)
	}
	cmd := exec.CommandContext(ctx, path, "version")
	// A state folder that does not exist: the build says its own version and reads nothing of this machine's.
	cmd.Env = setenv(unsetenv(unsetenv(os.Environ(), EnvLaunched), EnvLauncher), "LIGAX_NODE_STATE",
		filepath.Join(filepath.Dir(path), "no-state"))
	out, err := cmd.Output()
	if len(out) > 4096 {
		out = out[:4096]
	}
	return string(out), err
}

func (u *Updater) env() []string {
	if u.Env != nil {
		return u.Env
	}
	return os.Environ()
}

func (u *Updater) sleep(d time.Duration) {
	if u.Sleep != nil {
		u.Sleep(d)
		return
	}
	time.Sleep(d)
}

func (u *Updater) now() time.Time {
	if u.Now != nil {
		return u.Now()
	}
	return time.Now()
}

func (u *Updater) stamp() string { return u.now().UTC().Format(time.RFC3339) }

func (u *Updater) log() *slog.Logger {
	if u.Log != nil {
		return u.Log
	}
	return slog.New(slog.NewTextHandler(io.Discard, nil))
}
