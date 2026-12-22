package update

import (
	"archive/tar"
	"bytes"
	"compress/gzip"
	"context"
	"errors"
	"fmt"
	"log/slog"
	"os"
	"path/filepath"
	"strings"
	"testing"
	"time"

	"github.com/ligaxai/ligax-node/internal/release"
	"github.com/ligaxai/ligax-node/protocol"
)

// The machine: installed program 1.2.5 (the launcher), kept build 1.3.2 running, update to 1.4.0.
const installed = "/opt/example/ligax-node"

func launched() []string { return []string{EnvLaunched + "=1", EnvLauncher + "=" + installed} }

// switchFrom132 has 1.3.2, a kept build the launcher started, carry out the update to 1.4.0.
func switchFrom132(t *testing.T) *fixture {
	t.Helper()
	f := newFixture(t, "1.3.2")
	sum := keep(t, f.dir, "1.3.2", "build 1.3.2")
	writeJSON(filepath.Join(f.dir, CurrentFile), Current{Version: "1.3.2", SHA256: sum})
	f.u.Env = launched()
	f.u.Open(context.Background())
	f.u.Start("o-8", now.Add(10*time.Minute), f.order)
	f.wait(t)
	if r, _ := f.count(); r != 1 {
		t.Fatalf("no switch: %+v", f.u.Results())
	}
	p := readPending(f.dir)
	if p == nil || p.Prev == nil || p.Prev.Version != "1.3.2" || p.Launcher != installed || f.u.Launcher() != installed {
		t.Fatalf("pending %+v", p)
	}
	return f
}

func currentVersion(dir string) string {
	var c Current
	readJSON(filepath.Join(dir, CurrentFile), &c)
	return c.Version
}

// 1.2.5 → 1.3.2 healthy → 1.4.0 not healthy in time: the machine lands on 1.3.2, not on 1.2.5.
func TestGoingBackAfterTheHealthCheckLandsOnTheBuildThatRanBefore(t *testing.T) {
	f := switchFrom132(t)
	g := newFixture(t, "1.4.0")
	g.dir, g.u.Dir = f.dir, f.dir
	g.u.List = func() *release.List { return nil } // never healthy
	g.u.Open(context.Background())
	g.after <- now
	for i := 0; i < 500 && !g.u.Restarting(); i++ {
		time.Sleep(10 * time.Millisecond)
	}
	if !g.u.Restarting() || g.u.Launcher() != installed {
		t.Fatalf("no going back, launcher %q", g.u.Launcher())
	}
	if currentVersion(f.dir) != "1.3.2" || exists(f.dir, PendingFile) || !exists(f.dir, ResultFile) {
		t.Fatalf("current %q", currentVersion(f.dir))
	}
	// The installed program then starts 1.3.2, which settles and keeps its own build.
	e := &execs{}
	l := launcher(f.dir, e)
	l.Version = "1.2.5"
	l.Launch()
	if e.n != 1 || e.path != ProgramPath(f.dir, "1.3.2") {
		t.Fatalf("exec %d %q", e.n, e.path)
	}
	h := newFixture(t, "1.3.2")
	h.dir, h.u.Dir = f.dir, f.dir
	h.u.Open(context.Background())
	if !exists(filepath.Join(f.dir, ProgramsDir), "1.3.2") || exists(filepath.Join(f.dir, ProgramsDir), "1.4.0") {
		t.Fatal("pruning kept the wrong build")
	}
}

func TestRunningOutOfStartsLandsOnTheBuildThatRanBefore(t *testing.T) {
	f := switchFrom132(t)
	p := readPending(f.dir)
	p.Starts = MaxStarts
	writeJSON(filepath.Join(f.dir, PendingFile), p)
	e := &execs{}
	l := launcher(f.dir, e)
	l.Version = "1.2.5"
	l.Launch()
	if e.n != 1 || e.path != ProgramPath(f.dir, "1.3.2") || currentVersion(f.dir) != "1.3.2" || exists(f.dir, PendingFile) {
		t.Fatalf("exec %d %q, current %q", e.n, e.path, currentVersion(f.dir))
	}
	if res := (&Updater{Dir: f.dir}).Results(); len(res) != 1 || res[0].OrderID != "o-8" || res[0].Code != CodeFailed {
		t.Fatalf("results %+v", res)
	}
}

// Stopped between writing update-pending and program-current: the launcher starts 1.3.2 as before, and 1.3.2
// records the update as failed without touching program-current.
func TestACrashBetweenTheTwoWritesKeepsTheRunningBuild(t *testing.T) {
	f := newFixture(t, "1.3.2")
	sum := keep(t, f.dir, "1.3.2", "build 1.3.2")
	keep(t, f.dir, "1.4.0", "build 1.4.0")
	writeJSON(filepath.Join(f.dir, CurrentFile), Current{Version: "1.3.2", SHA256: sum})
	writeJSON(filepath.Join(f.dir, PendingFile), Pending{OrderID: "o-8", From: "1.3.2", To: "1.4.0", At: now,
		Prev: &Current{Version: "1.3.2", SHA256: sum}, Launcher: installed})
	e := &execs{}
	l := launcher(f.dir, e)
	l.Version = "1.2.5"
	l.Launch()
	if e.n != 1 || e.path != ProgramPath(f.dir, "1.3.2") {
		t.Fatalf("exec %d %q", e.n, e.path)
	}
	f.u.Env = launched()
	f.u.Open(context.Background())
	if currentVersion(f.dir) != "1.3.2" || exists(f.dir, PendingFile) || len(f.u.Results()) != 1 {
		t.Fatalf("current %q", currentVersion(f.dir))
	}
	// While it was pending, pruning kept both 1.3.2 and 1.4.0; now 1.4.0 goes at the next start.
	f.u.Open(context.Background())
	if !exists(filepath.Join(f.dir, ProgramsDir), "1.3.2") || exists(filepath.Join(f.dir, ProgramsDir), "1.4.0") {
		t.Fatal("pruning")
	}
}

func TestPruningKeepsPrevAndToWhilePending(t *testing.T) {
	dir := t.TempDir()
	for _, v := range []string{"1.2.0", "1.3.2", "1.4.0"} {
		keep(t, dir, v, v)
	}
	writeJSON(filepath.Join(dir, PendingFile), Pending{OrderID: "o", To: "1.4.0", Prev: &Current{Version: "1.3.2"}})
	prune(dir)
	for v, want := range map[string]bool{"1.2.0": false, "1.3.2": true, "1.4.0": true} {
		if exists(filepath.Join(dir, ProgramsDir), v) != want {
			t.Errorf("%s kept %t", v, !want)
		}
	}
}

// root's facts: every path root's and 0700, except those a test makes another user's.
func rootFacts(userOwned ...string) func(string) (Facts, error) {
	return func(p string) (Facts, error) {
		for _, u := range userOwned {
			if p == u {
				return Facts{UID: 501, Mode: os.ModeDir | 0o700}, nil
			}
		}
		return Facts{UID: 0, Mode: 0o700}, nil
	}
}

// As root, a build is started only from a state folder, programs folder, build folder and file that only
// root can change: else any user who can write there would be root at the next start.
func TestAsRootABuildInAFolderAnotherUserOwnsIsNotStarted(t *testing.T) {
	dir := t.TempDir()
	sum := keep(t, dir, "1.4.0", "new build")
	for _, owned := range []string{dir, filepath.Join(dir, ProgramsDir), filepath.Dir(ProgramPath(dir, "1.4.0")), ProgramPath(dir, "1.4.0")} {
		writeJSON(filepath.Join(dir, CurrentFile), Current{Version: "1.4.0", SHA256: sum})
		e := &execs{}
		l := launcher(dir, e)
		l.Root, l.GOOS, l.Lstat = true, "linux", rootFacts(owned)
		l.Launch()
		if e.n != 0 || exists(dir, CurrentFile) {
			t.Fatalf("%s another user's: started %d", owned, e.n)
		}
	}
	writeJSON(filepath.Join(dir, CurrentFile), Current{Version: "1.4.0", SHA256: sum})
	e := &execs{}
	l := launcher(dir, e)
	l.Root, l.GOOS, l.Lstat = true, "linux", rootFacts()
	l.Launch()
	if e.n != 1 {
		t.Fatal("a root-only build was not started")
	}
	// A Mac's program as root, with no state folder named: not launched at all, nothing touched.
	e = &execs{}
	l = launcher(dir, e)
	l.Root, l.GOOS, l.Lstat = true, "darwin", rootFacts()
	l.Launch()
	if e.n != 0 || !exists(dir, CurrentFile) {
		t.Fatal("a Mac launched as root")
	}
}

func TestALaunchedBuildExecsOnlyTheRecordedLauncher(t *testing.T) {
	self := "/state/programs/1.4.0/ligax-node"
	for _, c := range []struct {
		name     string
		recorded string
		root     bool
		lstat    func(string) (Facts, error)
		env      []string
		want     string
		refused  bool
	}{
		{"recorded", installed, false, rootFacts(), launched(), installed, false},
		{"not recorded", "/somewhere/else", false, rootFacts(), launched(), self, true},
		{"root, another user's", installed, true, rootFacts(installed), launched(), self, true},
		{"root, root's", installed, true, rootFacts(), launched(), installed, false},
		{"not launched", installed, false, rootFacts(), nil, self, false},
	} {
		if got, refused := launcherFor(self, c.recorded, c.root, c.lstat, c.env); got != c.want || refused != c.refused {
			t.Errorf("%s: %s %t", c.name, got, refused)
		}
	}
}

// A launched build whose launcher is refused execs itself only for a switch forward. Going back, it would run
// the failed build again: it exits instead, and the service manager starts the installed program.
func TestGoingBackWithARefusedLauncherExitsInsteadOfRunningItself(t *testing.T) {
	self := "/state/programs/1.4.0/ligax-node"
	dir := t.TempDir()
	cases := map[string]func(){
		"no program-current":      func() { os.Remove(filepath.Join(dir, CurrentFile)) },
		"program-current is prev": func() { writeJSON(filepath.Join(dir, CurrentFile), Current{Version: "1.3.2"}) },
		"program-current is this": func() { writeJSON(filepath.Join(dir, CurrentFile), Current{Version: "1.4.0"}) },
	}
	for name, set := range cases {
		set()
		if _, err := execTarget(self, "/somewhere/else", dir, "1.4.0", false, rootFacts(), launched()); !errors.Is(err, ErrNoLauncher) {
			t.Errorf("%s: %v", name, err)
		}
	}
	// Forward: program-current names a newer build, which this one, as launcher, starts.
	writeJSON(filepath.Join(dir, CurrentFile), Current{Version: "1.5.0"})
	if got, err := execTarget(self, "/somewhere/else", dir, "1.4.0", false, rootFacts(), launched()); err != nil || got != self {
		t.Fatalf("forward: %s %v", got, err)
	}
	// The recorded launcher is taken going back as forward.
	os.Remove(filepath.Join(dir, CurrentFile))
	if got, err := execTarget(self, installed, dir, "1.4.0", false, rootFacts(), launched()); err != nil || got != installed {
		t.Fatalf("recorded: %s %v", got, err)
	}
}

// The launcher's second look, going back again with no order, keeps the failure a moment ago: that is the
// one worth showing.
func TestTheLaunchersSecondPassKeepsTheFirstFailure(t *testing.T) {
	dir := t.TempDir()
	writeJSON(filepath.Join(dir, FailedFile), failed{To: "1.4.0", Code: CodeFailed, At: now.Add(-30 * time.Second), Detail: "first"})
	rollBack(dir, nil, "1.3.2", "second", now)
	var f failed
	readJSON(filepath.Join(dir, FailedFile), &f)
	if f.Detail != "first" {
		t.Fatalf("overwritten: %+v", f)
	}
	rollBack(dir, nil, "1.3.2", "later", now.Add(2*time.Minute))
	readJSON(filepath.Join(dir, FailedFile), &f)
	if f.Detail != "later" {
		t.Fatalf("an old failure was kept: %+v", f)
	}
}

// From Start on the machine refuses new work, and the switch waits for work already going, until the order
// expires: then nothing is switched and Wedge may try again.
func TestTheSwitchWaitsForAnIdleMachineAndGivesUpAtTheOrdersExpiry(t *testing.T) {
	f := newFixture(t, "1.3.2")
	f.u.Open(context.Background())
	if f.u.Updating() {
		t.Fatal("updating before an order")
	}
	clockAt := now
	var mu = &f.mu
	f.u.Now = func() time.Time { mu.Lock(); defer mu.Unlock(); return clockAt }
	f.u.Sleep = func(d time.Duration) { mu.Lock(); clockAt = clockAt.Add(d); mu.Unlock() }
	f.busy = true // a chat that began before the order
	f.u.Start("o-1", now.Add(time.Minute), f.order)
	if !f.u.Updating() {
		t.Fatal("not updating after Start: new work would be taken")
	}
	f.wait(t)
	if r, _ := f.count(); r != 0 || exists(f.dir, CurrentFile) || exists(f.dir, PendingFile) {
		t.Fatal("switched while busy")
	}
	res := f.u.Results()
	if len(res) != 1 || res[0].Code != CodeDownloadFailed || exists(f.dir, FailedFile) {
		t.Fatalf("results %+v, failed file %t", res, exists(f.dir, FailedFile))
	}
	if f.u.Updating() {
		t.Fatal("still updating after giving up")
	}
}

func TestADownloadThatBreaksMayBeTriedAgainAWrongArchiveMayNot(t *testing.T) {
	for _, c := range []struct {
		err  error
		code string
	}{
		{errors.New("connection reset"), CodeDownloadFailed},
		{context.Canceled, CodeDownloadFailed},
		{fmt.Errorf("x: %w", release.ErrBadArchive), CodeFailed},
	} {
		f := newFixture(t, "1.3.2")
		f.u.Download = func(context.Context, string, string, string) error { return c.err }
		f.u.Open(context.Background())
		f.u.Start("o-1", now.Add(10*time.Minute), f.order)
		f.wait(t)
		res := f.u.Results()
		if len(res) != 1 || res[0].Code != c.code || exists(f.dir, FailedFile) != (c.code == CodeFailed) {
			t.Errorf("%v: results %+v", c.err, res)
		}
	}
}

func TestOutcomeWaitsForASwitchAndAnswersFromTheResultFirst(t *testing.T) {
	f := newFixture(t, "1.4.0")
	f.u.restart = true
	if st, _ := f.u.Outcome("o-1", f.order); st != "" {
		t.Fatalf("answered %q while switching", st)
	}
	f.u.restart = false
	// A result for this order wins over "this program is that version".
	writeJSON(filepath.Join(f.dir, ResultFile), Result{OrderID: "o-1", To: "1.4.0", Code: CodeFailed})
	if st, code := f.u.Outcome("o-1", f.order); st != protocol.ReportRefused || code != CodeFailed {
		t.Fatal(st, code)
	}
	os.Remove(filepath.Join(f.dir, ResultFile))
	if st, _ := f.u.Outcome("o-1", f.order); st != protocol.ReportDone {
		t.Fatal(st)
	}
	g := newFixture(t, "1.3.2")
	if st, code := g.u.Outcome("o-1", g.order); st != protocol.ReportRefused || code != CodeDownloadFailed {
		t.Fatal(st, code)
	}
}

// A going back with no order behind it (the file changed) reaches the log file once, at the next start: a
// Mac's launcher has no log of its own.
func TestTheNextRunLogsWhyTheLastUpdateFailedOnce(t *testing.T) {
	f := newFixture(t, "1.2.5")
	keep(t, f.dir, "1.4.0", "x")
	writeJSON(filepath.Join(f.dir, CurrentFile), Current{Version: "1.4.0", SHA256: strings.Repeat("0", 64)})
	launcher(f.dir, &execs{}).Launch()
	var buf bytes.Buffer
	f.u.Log = slog.New(slog.NewTextHandler(&buf, nil))
	f.u.Open(context.Background())
	f.u.Open(context.Background())
	if n := strings.Count(buf.String(), "missing or changed on disk"); n != 1 {
		t.Fatalf("logged %d times: %s", n, buf.String())
	}
}

func TestRunningIsTheBuildTheInstalledProgramStarts(t *testing.T) {
	dir := t.TempDir()
	if Running(dir, "1.3.2") != "" {
		t.Fatal("running with nothing kept")
	}
	writeJSON(filepath.Join(dir, CurrentFile), Current{Version: "1.4.0"})
	if Running(dir, "1.3.2") != "1.4.0" || Running(dir, "1.4.0") != "" {
		t.Fatal("running")
	}
}

// rawTar is a gzip'd tar written header by header, so a header may declare more than it holds.
func rawTar(t *testing.T, hs ...*tar.Header) []byte {
	t.Helper()
	var tb bytes.Buffer
	tw := tar.NewWriter(&tb)
	for _, h := range hs {
		if err := tw.WriteHeader(h); err != nil {
			t.Fatal(err)
		}
		if h.Typeflag == tar.TypeReg && h.Size < 1<<20 {
			tw.Write(bytes.Repeat([]byte("x"), int(h.Size)))
		}
	}
	if hs[len(hs)-1].Size < 1<<20 {
		tw.Close()
	}
	var gb bytes.Buffer
	gz := gzip.NewWriter(&gb)
	gz.Write(tb.Bytes())
	gz.Close()
	return gb.Bytes()
}

func TestUnpackRefusesAnythingButTheOneProgramFile(t *testing.T) {
	reg := func(name string, size int64) *tar.Header {
		return &tar.Header{Name: name, Typeflag: tar.TypeReg, Mode: 0o755, Size: size}
	}
	exe := exeName()
	cases := []struct {
		name string
		hs   []*tar.Header
	}{
		{"symlink", []*tar.Header{{Name: exe, Typeflag: tar.TypeSymlink, Linkname: "/bin/sh"}}},
		{"hardlink", []*tar.Header{{Name: exe, Typeflag: tar.TypeLink, Linkname: "other"}}},
		{"parent path", []*tar.Header{reg("../"+exe, 4)}},
		{"dot path", []*tar.Header{reg("./"+exe, 4)}},
		{"directory", []*tar.Header{{Name: exe + "/", Typeflag: tar.TypeDir, Mode: 0o755}}},
		{"device", []*tar.Header{{Name: exe, Typeflag: tar.TypeChar, Devmajor: 1, Devminor: 3}}},
		{"over 512 MiB", []*tar.Header{reg(exe, maxProgram+1)}},
		{"program then another", []*tar.Header{reg(exe, 4), reg("other", 4)}},
		{"another then program", []*tar.Header{reg("other", 4), reg(exe, 4)}},
	}
	for _, c := range cases {
		t.Run(c.name, func(t *testing.T) {
			dir := t.TempDir()
			archive := filepath.Join(dir, "a.tar.gz")
			os.WriteFile(archive, rawTar(t, c.hs...), 0o600)
			if err := unpack(archive, filepath.Join(dir, "out")); err == nil {
				t.Fatal("unpacked")
			}
		})
	}
	// The one program file is taken.
	dir := t.TempDir()
	archive := filepath.Join(dir, "a.tar.gz")
	os.WriteFile(archive, rawTar(t, reg(exe, 4)), 0o600)
	if err := unpack(archive, filepath.Join(dir, "out")); err != nil {
		t.Fatal(err)
	}
}
