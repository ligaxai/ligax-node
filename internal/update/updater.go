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
	Log   *slog.Logger

	mu      sync.Mutex
	ctx     context.Context
	started time.Time
	working string                // the order being carried out, "" when none
	state   *protocol.UpdateState // downloading or switching, while working
	restart bool                  // a switch or a going back is waiting for `run` to end
}

// Open settles what a previous program left, and starts the health check when this build is the one an
// update switched to. Called once, at start, after the launcher ran.
func (u *Updater) Open(ctx context.Context) {
	u.mu.Lock()
	u.ctx, u.started = ctx, u.now()
	u.mu.Unlock()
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
		// Going back drops program-current too, so the next start runs the launcher's own build again.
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
	u.working, u.state = "", nil
	u.log().Warn("update failed", "to", a.Version, "order_id", orderID, "error", err.Error())
	now := u.now().UTC()
	if e := writeJSON(filepath.Join(u.Dir, ResultFile), Result{OrderID: orderID, To: a.Version, Code: CodeFailed,
		Detail: err.Error(), At: now, Until: until}); e != nil {
		// Not lost: the order is in the log as carried out, and a version other than this one is reported
		// update_failed if Wedge sends it again (Outcome).
		u.log().Error("the failed update could not be recorded", "error", e.Error())
	}
	_ = writeJSON(filepath.Join(u.Dir, FailedFile), failed{To: a.Version, Code: CodeFailed, At: now})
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
		return fmt.Errorf("download: %w", err)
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
	if f := strings.Fields(out); len(f) != 2 || f[0] != "ligax-node" || f[1] != b.Version {
		return fmt.Errorf("the new build says %q, not ligax-node %s", strings.TrimSpace(firstLine(out)), b.Version)
	}
	if ctx.Err() != nil {
		return ctx.Err()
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
	p := Pending{OrderID: orderID, From: u.Version, To: b.Version, At: u.now().UTC(), Until: until, KeepPacks: keep}
	if err := writeJSON(filepath.Join(u.Dir, PendingFile), p); err != nil {
		return err
	}
	// program-current last: until it is written whole, the launcher runs itself.
	if err := writeJSON(filepath.Join(u.Dir, CurrentFile), Current{Version: b.Version, SHA256: sum}); err != nil {
		_ = remove(filepath.Join(u.Dir, PendingFile))
		return err
	}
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
func (u *Updater) Outcome(orderID string, a protocol.Update) (state, code string) {
	u.mu.Lock()
	working := u.working == orderID
	u.mu.Unlock()
	if working {
		return "", ""
	}
	if p := readPending(u.Dir); p != nil && p.OrderID == orderID {
		return "", ""
	}
	if a.Version == u.Version {
		return protocol.ReportDone, ""
	}
	return protocol.ReportRefused, CodeFailed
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
	cmd.Env = unsetenv(unsetenv(os.Environ(), EnvLaunched), EnvLauncher)
	out, err := cmd.Output()
	if len(out) > 4096 {
		out = out[:4096]
	}
	return string(out), err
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
