package update

import (
	"archive/tar"
	"bytes"
	"compress/gzip"
	"context"
	"crypto/sha256"
	"encoding/hex"
	"errors"
	"fmt"
	"os"
	"path/filepath"
	"runtime"
	"strings"
	"sync"
	"testing"
	"time"

	"github.com/ligaxai/ligax-node/internal/release"
	"github.com/ligaxai/ligax-node/protocol"
)

var now = time.Date(2027, 1, 20, 12, 0, 0, 0, time.UTC)

func clock() time.Time { return now }

// keep writes a build of v under programs/ and returns its hash.
func keep(t *testing.T, dir, v, body string) string {
	t.Helper()
	path := ProgramPath(dir, v)
	if err := os.MkdirAll(filepath.Dir(path), 0o700); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(path, []byte(body), 0o755); err != nil {
		t.Fatal(err)
	}
	sum := sha256.Sum256([]byte(body))
	return hex.EncodeToString(sum[:])
}

func exists(dir, name string) bool {
	_, err := os.Stat(filepath.Join(dir, name))
	return err == nil
}

type execs struct {
	path string
	argv []string
	env  []string
	n    int
	err  error
}

func (e *execs) exec(path string, argv, env []string) error {
	e.path, e.argv, e.env, e.n = path, argv, env, e.n+1
	return e.err
}

func launcher(dir string, e *execs, env ...string) *Launcher {
	return &Launcher{Dir: dir, Version: "1.3.2", Self: "/usr/local/lib/ligax-node/ligax-node",
		Args: []string{"/usr/local/lib/ligax-node/ligax-node", "run"}, Env: append([]string{"HOME=/root"}, env...),
		Exec: e.exec, Now: clock}
}

func TestTheLauncherStartsTheNewerBuildItKeeps(t *testing.T) {
	dir := t.TempDir()
	sum := keep(t, dir, "1.4.0", "new build")
	writeJSON(filepath.Join(dir, CurrentFile), Current{Version: "1.4.0", SHA256: sum})
	e := &execs{}
	launcher(dir, e).Launch()
	if e.n != 1 || e.path != ProgramPath(dir, "1.4.0") || e.argv[0] != e.path || e.argv[1] != "run" {
		t.Fatalf("exec %d %q %v", e.n, e.path, e.argv)
	}
	if getenv(e.env, EnvLaunched) != "1" || getenv(e.env, EnvLauncher) != "/usr/local/lib/ligax-node/ligax-node" ||
		getenv(e.env, "HOME") != "/root" {
		t.Fatalf("env %v", e.env)
	}
}

func TestALaunchedBuildDoesNotLaunchAgain(t *testing.T) {
	dir := t.TempDir()
	sum := keep(t, dir, "1.4.0", "new build")
	writeJSON(filepath.Join(dir, CurrentFile), Current{Version: "1.4.0", SHA256: sum})
	e := &execs{}
	launcher(dir, e, EnvLaunched+"=1").Launch()
	launcher(t.TempDir(), e).Launch() // nothing kept at all
	if e.n != 0 {
		t.Fatal("launched")
	}
}

func TestAKeptBuildNotNewerThanTheInstalledProgramIsForgotten(t *testing.T) {
	for _, v := range []string{"1.3.2", "1.2.5"} {
		dir := t.TempDir()
		sum := keep(t, dir, v, "older build")
		writeJSON(filepath.Join(dir, CurrentFile), Current{Version: v, SHA256: sum})
		e := &execs{}
		launcher(dir, e).Launch()
		if e.n != 0 || exists(dir, CurrentFile) || exists(dir, ResultFile) {
			t.Fatalf("%s: exec %d, current %t", v, e.n, exists(dir, CurrentFile))
		}
	}
}

func TestABuildChangedOnDiskIsNeverStartedAndGoesBack(t *testing.T) {
	dir := t.TempDir()
	keep(t, dir, "1.4.0", "new build")
	writeJSON(filepath.Join(dir, CurrentFile), Current{Version: "1.4.0", SHA256: strings.Repeat("0", 64)})
	writeJSON(filepath.Join(dir, PendingFile), Pending{OrderID: "o-1", From: "1.3.2", To: "1.4.0", At: now})
	e := &execs{}
	launcher(dir, e).Launch()
	if e.n != 0 || exists(dir, CurrentFile) || exists(dir, PendingFile) {
		t.Fatal("a build whose hash differs was started or left in place")
	}
	var r Result
	if ok, _ := readJSON(filepath.Join(dir, ResultFile), &r); !ok || r.OrderID != "o-1" || r.Code != CodeFailed || r.To != "1.4.0" {
		t.Fatalf("result %+v", r)
	}
}

func TestABuildThatNeverGetsHealthyRunsOutOfStarts(t *testing.T) {
	dir := t.TempDir()
	sum := keep(t, dir, "1.4.0", "new build")
	writeJSON(filepath.Join(dir, CurrentFile), Current{Version: "1.4.0", SHA256: sum})
	writeJSON(filepath.Join(dir, PendingFile), Pending{OrderID: "o-1", From: "1.3.2", To: "1.4.0", At: now})
	e := &execs{}
	for i := 1; i <= MaxStarts; i++ {
		launcher(dir, e).Launch()
		if p := readPending(dir); e.n != i || p == nil || p.Starts != i {
			t.Fatalf("start %d: exec %d pending %+v", i, e.n, p)
		}
	}
	launcher(dir, e).Launch()
	if e.n != MaxStarts || exists(dir, CurrentFile) || exists(dir, PendingFile) || !exists(dir, ResultFile) {
		t.Fatalf("start %d: not rolled back", MaxStarts+1)
	}
}

func TestAnExecThatFailsGoesBack(t *testing.T) {
	dir := t.TempDir()
	sum := keep(t, dir, "1.4.0", "new build")
	writeJSON(filepath.Join(dir, CurrentFile), Current{Version: "1.4.0", SHA256: sum})
	writeJSON(filepath.Join(dir, PendingFile), Pending{OrderID: "o-1", From: "1.3.2", To: "1.4.0", At: now})
	launcher(dir, &execs{err: errors.New("exec format error")}).Launch()
	if exists(dir, CurrentFile) || !exists(dir, ResultFile) {
		t.Fatal("not rolled back")
	}
}

func TestExecLauncherTakesTheLauncherGivenAndDropsLaunched(t *testing.T) {
	// The path choice only: a real exec would replace the test.
	env := []string{EnvLaunched + "=1", EnvLauncher + "=/opt/ligax-node", "A=b"}
	if got := getenv(unsetenv(env, EnvLaunched), EnvLaunched); got != "" {
		t.Fatal(got)
	}
	if got := getenv(setenv(env, EnvLauncher, "/x"), EnvLauncher); got != "/x" {
		t.Fatal(got)
	}
}

// fixture is an updater on version 1.3.2 for linux-amd64, holding a list whose current version is 1.4.0.
type fixture struct {
	u        *Updater
	dir      string
	archive  []byte
	order    protocol.Update
	busy     bool
	probe    string
	restarts int
	healthy  int
	after    chan time.Time
	mu       sync.Mutex
}

func listWith(t *testing.T, sum string, size int, expires time.Time) *release.List {
	t.Helper()
	raw := fmt.Sprintf(`{"format":1,"serial":7,"issued_at":"%s","expires_at":"%s",
 "programs":[
  {"version":"1.4.0","target":"linux-amd64","archive":"ligax-node-1.4.0-linux-amd64.tar.gz","sha256":"%s","size":%d},
  {"version":"1.3.2","target":"linux-amd64","archive":"ligax-node-1.3.2-linux-amd64.tar.gz","sha256":"%s","size":1}],
 "supported":["1.4.0","1.3.2"],"packs":[],"storage":[{"host":"storage.googleapis.com","name":"example-releases"}]}`,
		expires.Add(-10*24*time.Hour).Format(time.RFC3339), expires.Format(time.RFC3339), sum, size, strings.Repeat("b", 64))
	l, err := release.Parse([]byte(raw))
	if err != nil {
		t.Fatal(err)
	}
	return l
}

func tarball(t *testing.T, members map[string]string) []byte {
	t.Helper()
	var buf bytes.Buffer
	gz := gzip.NewWriter(&buf)
	tw := tar.NewWriter(gz)
	for name, body := range members {
		tw.WriteHeader(&tar.Header{Name: name, Mode: 0o755, Size: int64(len(body)), Typeflag: tar.TypeReg})
		tw.Write([]byte(body))
	}
	tw.Close()
	gz.Close()
	return buf.Bytes()
}

func newFixture(t *testing.T, version string) *fixture {
	f := &fixture{dir: t.TempDir(), probe: "ligax-node 1.4.0\n", after: make(chan time.Time, 1)}
	f.archive = tarball(t, map[string]string{exeName(): "#!/bin/sh\necho ligax-node 1.4.0\n"})
	sum := sha256.Sum256(f.archive)
	l := listWith(t, hex.EncodeToString(sum[:]), len(f.archive), now.Add(20*24*time.Hour))
	f.order = protocol.Update{Version: "1.4.0", SHA256: hex.EncodeToString(sum[:]),
		Link: "https://storage.googleapis.com/example-releases/ligax-node-1.4.0-linux-amd64.tar.gz?X-Goog-Signature=x"}
	f.u = &Updater{Dir: f.dir, Version: version, Target: "linux-amd64", GOOS: "linux",
		List: func() *release.List { return l },
		Download: func(_ context.Context, archive, sum, dest string) error {
			if archive != "ligax-node-1.4.0-linux-amd64.tar.gz" || sum != f.order.SHA256 {
				return errors.New("not the list's archive")
			}
			return os.WriteFile(dest, f.archive, 0o600)
		},
		Busy: func() bool { f.mu.Lock(); defer f.mu.Unlock(); return f.busy },
		Packs: func() []string {
			return []string{"train-mlx-0.3.0-darwin-arm64-metal.tar.gz@sha256:" + strings.Repeat("c", 64)}
		},
		Restart: func() {
			f.mu.Lock()
			f.restarts++
			f.mu.Unlock()
		},
		OnHealthy: func() { f.mu.Lock(); f.healthy++; f.mu.Unlock() },
		Probe:     func(context.Context, string) (string, error) { return f.probe, nil },
		Now:       clock,
		After:     func(time.Duration) <-chan time.Time { return f.after },
	}
	return f
}

func (f *fixture) count() (restarts, healthy int) {
	f.mu.Lock()
	defer f.mu.Unlock()
	return f.restarts, f.healthy
}

// wait until the update carried out ends: in a switch or a result.
func (f *fixture) wait(t *testing.T) {
	t.Helper()
	for i := 0; i < 500; i++ {
		if r, _ := f.count(); r > 0 || exists(f.dir, ResultFile) {
			return
		}
		time.Sleep(10 * time.Millisecond)
	}
	t.Fatal("the update did not end")
}

func TestAnUpdateIsDownloadedCheckedAndSwitchedTo(t *testing.T) {
	f := newFixture(t, "1.3.2")
	f.u.Open(context.Background())
	if code := f.u.Refusal(f.order); code != "" {
		t.Fatal(code)
	}
	f.u.Start("o-1", now.Add(10*time.Minute), f.order)
	if s := f.u.State(); s == nil || s.State != protocol.UpdateDownloading || s.To != "1.4.0" {
		t.Fatalf("state %+v", s)
	}
	f.wait(t)
	if r, _ := f.count(); r != 1 || !f.u.Restarting() {
		t.Fatal("no switch")
	}
	var cur Current
	readJSON(filepath.Join(f.dir, CurrentFile), &cur)
	sum, _ := fileSHA(ProgramPath(f.dir, "1.4.0"))
	if cur.Version != "1.4.0" || cur.SHA256 != sum {
		t.Fatalf("current %+v", cur)
	}
	p := readPending(f.dir)
	if p == nil || p.OrderID != "o-1" || p.From != "1.3.2" || p.Starts != 0 || len(p.KeepPacks) != 1 {
		t.Fatalf("pending %+v", p)
	}
	// Windows keeps no execute bit: there the build only has to be there.
	if fi, err := os.Stat(ProgramPath(f.dir, "1.4.0")); err != nil || (runtime.GOOS != "windows" && fi.Mode().Perm() != 0o755) {
		t.Fatalf("program %v %v", fi, err)
	}
	if exists(filepath.Join(f.dir, ProgramsDir), "1.4.0.part") || exists(filepath.Join(f.dir, ProgramsDir, "1.4.0"), "ligax-node-1.4.0-linux-amd64.tar.gz") {
		t.Fatal("the download was left behind")
	}
	// Under way: a second order is busy, never carried out twice.
	if code := f.u.Refusal(f.order); code != CodeBusy {
		t.Fatal(code)
	}
}

func TestABuildThatDoesNotSayItsVersionIsNeverSwitchedTo(t *testing.T) {
	for name, edit := range map[string]func(f *fixture){
		"wrong version": func(f *fixture) { f.probe = "ligax-node 1.3.9\n" },
		"two files": func(f *fixture) {
			f.archive = tarball(t, map[string]string{exeName(): "a", "other": "b"})
		},
	} {
		t.Run(name, func(t *testing.T) {
			f := newFixture(t, "1.3.2")
			edit(f)
			if name == "two files" { // the list names this archive's hash
				sum := sha256.Sum256(f.archive)
				l := listWith(t, hex.EncodeToString(sum[:]), len(f.archive), now.Add(20*24*time.Hour))
				f.u.List = func() *release.List { return l }
				f.order.SHA256 = hex.EncodeToString(sum[:])
			}
			f.u.Open(context.Background())
			f.u.Start("o-1", now.Add(10*time.Minute), f.order)
			f.wait(t)
			if r, _ := f.count(); r != 0 || exists(f.dir, CurrentFile) || exists(f.dir, PendingFile) {
				t.Fatal("switched")
			}
			if exists(filepath.Join(f.dir, ProgramsDir), "1.4.0.part") || exists(filepath.Join(f.dir, ProgramsDir), "1.4.0") {
				t.Fatal("left a build behind")
			}
			res := f.u.Results()
			if len(res) != 1 || res[0].OrderID != "o-1" || res[0].Code != CodeFailed {
				t.Fatalf("results %+v", res)
			}
			if s := f.u.State(); s == nil || s.State != protocol.UpdateFailed || s.Code != CodeFailed {
				t.Fatalf("state %+v", s)
			}
			// Sent again, the order is refused, never done: the program is not that version.
			if st, code := f.u.Outcome("o-1", f.order); st != protocol.ReportRefused || code != CodeFailed {
				t.Fatal(st, code)
			}
			f.u.Reported("o-1")
			if len(f.u.Results()) != 0 {
				t.Fatal("result kept after its report")
			}
		})
	}
}

func TestRefusals(t *testing.T) {
	f := newFixture(t, "1.3.2")
	if code := f.u.Refusal(f.order); code != "" {
		t.Fatal(code)
	}
	cases := map[string]func(f *fixture) protocol.Update{
		CodeNotInThisVersion: func(f *fixture) protocol.Update { f.u.GOOS = "windows"; return f.order },
		"no_release_list": func(f *fixture) protocol.Update {
			f.u.List = func() *release.List { return nil }
			return f.order
		},
		"downgrade": func(f *fixture) protocol.Update { f.u.Version = "1.4.0"; return f.order },
		"not_in_release_list": func(f *fixture) protocol.Update {
			o := f.order
			o.Version = "1.5.0"
			return o
		},
		"mismatch": func(f *fixture) protocol.Update {
			o := f.order
			o.Link = "https://storage.googleapis.com/example-releases/other.tar.gz"
			return o
		},
		"release_list_expired": func(f *fixture) protocol.Update {
			f.u.Now = func() time.Time { return now.Add(40 * 24 * time.Hour) }
			return f.order
		},
		CodeBusy: func(f *fixture) protocol.Update { f.busy = true; return f.order },
	}
	for want, set := range cases {
		f := newFixture(t, "1.3.2")
		if got := f.u.Refusal(set(f)); got != want {
			t.Errorf("%s: got %q", want, got)
		}
	}
	// A test build, which holds no list at all, carries out no update.
	f = newFixture(t, "1.3.2")
	f.u.List, f.u.Download = nil, nil
	if got := f.u.Refusal(f.order); got != CodeNotInThisVersion {
		t.Fatal(got)
	}
	// An update switched to and not yet settled makes the machine busy too.
	f = newFixture(t, "1.3.2")
	writeJSON(filepath.Join(f.dir, PendingFile), Pending{OrderID: "o-1", From: "1.3.2", To: "1.4.0", At: now})
	if got := f.u.Refusal(f.order); got != CodeBusy {
		t.Fatal(got)
	}
}

func TestTheNewBuildIsHealthyOnceWedgeAnswersAndTheListSupportsIt(t *testing.T) {
	f := newFixture(t, "1.4.0")
	keep(t, f.dir, "1.4.0", "new")
	keep(t, f.dir, "1.3.9", "older")
	os.MkdirAll(filepath.Join(f.dir, ProgramsDir, "1.5.0.part"), 0o700)
	writeJSON(filepath.Join(f.dir, PendingFile), Pending{OrderID: "o-1", From: "1.3.2", To: "1.4.0", At: now})
	f.u.Open(context.Background())
	if s := f.u.State(); s == nil || s.State != protocol.UpdateChecking {
		t.Fatalf("state %+v", s)
	}
	// Not yet: the list held does not support this version.
	supported := false
	l := f.u.List()
	f.u.List = func() *release.List {
		if supported {
			return l
		}
		return nil
	}
	if id := f.u.Healthy(); id != "" {
		t.Fatal("healthy without a list")
	}
	supported = true
	if id := f.u.Healthy(); id != "o-1" {
		t.Fatalf("healthy %q", id)
	}
	if exists(f.dir, PendingFile) || !exists(filepath.Join(f.dir, ProgramsDir), "1.4.0") ||
		exists(filepath.Join(f.dir, ProgramsDir), "1.3.9") || exists(filepath.Join(f.dir, ProgramsDir), "1.5.0.part") {
		t.Fatal("not settled: pending kept or other builds left")
	}
	if f.u.Healthy() != "" || f.u.State() != nil {
		t.Fatal("healthy twice")
	}
	for i := 0; i < 100; i++ {
		if _, h := f.count(); h == 1 {
			break
		}
		time.Sleep(10 * time.Millisecond)
	}
	if _, h := f.count(); h != 1 {
		t.Fatal("packs kept for going back were not let go")
	}
	// Sent again, the order is done: this program is that version.
	if st, _ := f.u.Outcome("o-1", f.order); st != protocol.ReportDone {
		t.Fatal(st)
	}
	f.after <- now // the deadline after healthy: nothing happens
}

func TestANewBuildNotHealthyInTenMinutesGoesBack(t *testing.T) {
	f := newFixture(t, "1.4.0")
	sum := keep(t, f.dir, "1.4.0", "new")
	writeJSON(filepath.Join(f.dir, CurrentFile), Current{Version: "1.4.0", SHA256: sum})
	writeJSON(filepath.Join(f.dir, PendingFile), Pending{OrderID: "o-1", From: "1.3.2", To: "1.4.0", At: now, Until: now.Add(time.Hour)})
	f.u.List = func() *release.List { return nil } // Wedge answers, but no list supports it
	ctx, cancel := context.WithCancel(context.Background())
	defer cancel()
	f.u.Open(ctx)
	if f.u.Healthy() != "" {
		t.Fatal("healthy")
	}
	f.after <- now.Add(HealthWithin)
	for i := 0; i < 500; i++ {
		if r, _ := f.count(); r == 1 {
			break
		}
		time.Sleep(10 * time.Millisecond)
	}
	if r, _ := f.count(); r != 1 || !f.u.Restarting() {
		t.Fatal("no going back")
	}
	if exists(f.dir, CurrentFile) || exists(f.dir, PendingFile) {
		t.Fatal("program-current or update-pending left")
	}
	var r Result
	if ok, _ := readJSON(filepath.Join(f.dir, ResultFile), &r); !ok || r.OrderID != "o-1" || r.Code != CodeFailed ||
		!r.Until.Equal(now.Add(time.Hour)) {
		t.Fatalf("result %+v", r)
	}
}

// The launcher's own build, after a going back, settles what is left: a pending update to another version
// is a failed one, and builds no longer named go.
func TestTheOldBuildSettlesAnUpdateThatDidNotStart(t *testing.T) {
	f := newFixture(t, "1.3.2")
	sum := keep(t, f.dir, "1.4.0", "new")
	writeJSON(filepath.Join(f.dir, CurrentFile), Current{Version: "1.4.0", SHA256: sum})
	writeJSON(filepath.Join(f.dir, PendingFile), Pending{OrderID: "o-1", From: "1.3.2", To: "1.4.0", At: now})
	f.u.Open(context.Background())
	if exists(f.dir, PendingFile) || exists(f.dir, CurrentFile) {
		t.Fatal("left in place")
	}
	if res := f.u.Results(); len(res) != 1 || res[0].OrderID != "o-1" {
		t.Fatalf("results %+v", res)
	}
	// Next start: nothing pending, so the builds nobody runs go.
	f.u.Open(context.Background())
	if exists(filepath.Join(f.dir, ProgramsDir), "1.4.0") {
		t.Fatal("an unused build was kept")
	}
}

func TestAFailureIsShownForADay(t *testing.T) {
	f := newFixture(t, "1.3.2")
	writeJSON(filepath.Join(f.dir, FailedFile), failed{To: "1.4.0", Code: CodeFailed, At: now.Add(-23 * time.Hour)})
	if s := f.u.State(); s == nil || s.State != protocol.UpdateFailed || s.To != "1.4.0" {
		t.Fatalf("state %+v", s)
	}
	f.u.Now = func() time.Time { return now.Add(2 * time.Hour) }
	if s := f.u.State(); s != nil || exists(f.dir, FailedFile) {
		t.Fatalf("still shown %+v", s)
	}
}

func TestKeepPacksAreTheSwitchingBuildsWhilePending(t *testing.T) {
	f := newFixture(t, "1.4.0")
	if f.u.KeepPacks() != nil {
		t.Fatal("kept with nothing pending")
	}
	writeJSON(filepath.Join(f.dir, PendingFile), Pending{OrderID: "o-1", From: "1.3.2", To: "1.4.0", KeepPacks: []string{"a"}})
	if k := f.u.KeepPacks(); len(k) != 1 || k[0] != "a" {
		t.Fatal(k)
	}
}

func TestForgetRemovesEveryBuildAndFile(t *testing.T) {
	dir := t.TempDir()
	keep(t, dir, "1.4.0", "x")
	for _, name := range []string{PendingFile, CurrentFile, ResultFile, FailedFile} {
		os.WriteFile(filepath.Join(dir, name), []byte("{}"), 0o600)
	}
	if err := Forget(dir); err != nil {
		t.Fatal(err)
	}
	if entries, _ := os.ReadDir(dir); len(entries) != 0 {
		t.Fatalf("left %v", entries)
	}
}
