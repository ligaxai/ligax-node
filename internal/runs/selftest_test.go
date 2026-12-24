package runs

import (
	"bufio"
	"bytes"
	"context"
	"crypto/sha256"
	"encoding/binary"
	"encoding/hex"
	"encoding/json"
	"log/slog"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"strconv"
	"strings"
	"sync"
	"sync/atomic"
	"testing"
	"time"

	"github.com/ligaxai/ligax-node/protocol"
)

// fakeSelftest speaks SPEC's selftest verb: it proves train up to the largest base it was given, or fails
// with no_gpu when that base's folder holds a file named no-gpu.
func fakeSelftest() {
	line, _ := bufio.NewReader(os.Stdin).ReadString('\n')
	var req struct {
		Bases []struct {
			Path    string  `json:"path"`
			ParamsB float64 `json:"params_b"`
		} `json:"bases"`
		Tokens int `json:"agent_message_tokens"`
	}
	emit := func(v map[string]any) {
		v["v"] = 1
		b, _ := json.Marshal(v)
		os.Stdout.Write(append(b, '\n'))
	}
	if json.Unmarshal([]byte(line), &req) != nil || len(req.Bases) == 0 || req.Tokens == 0 {
		emit(map[string]any{"t": "error", "code": "bad_request", "message": "no request"})
		os.Exit(1)
	}
	largest := 0.0
	for _, b := range req.Bases {
		if _, err := os.Stat(filepath.Join(b.Path, "no-result")); err == nil {
			// As a sandbox that will not let the pack reach its folder: a reason on stderr, nothing on stdout.
			os.Stderr.WriteString("sh: cd: packs/train: Not a directory\n")
			os.Exit(126)
		}
		if _, err := os.Stat(filepath.Join(b.Path, "no-gpu")); err == nil {
			emit(map[string]any{"t": "error", "code": "selftest_failed", "reason": "no_gpu", "detail": "no NVIDIA GPU is visible"})
			os.Exit(1)
		}
		largest = max(largest, b.ParamsB)
	}
	emit(map[string]any{"t": "progress", "progress": 50})
	// A base holding `slow-once` makes the first test wait (`started` written) until `release` is
	// there, or until it is killed; the next test runs straight through.
	for _, b := range req.Bases {
		if os.Remove(filepath.Join(b.Path, "slow-once")) == nil {
			os.WriteFile(filepath.Join(b.Path, "started"), nil, 0o600)
			for i := 0; i < 1000; i++ {
				if _, err := os.Stat(filepath.Join(b.Path, "release")); err == nil {
					break
				}
				time.Sleep(20 * time.Millisecond)
			}
		}
	}
	for _, b := range req.Bases {
		if _, err := os.Stat(filepath.Join(b.Path, "low-memory")); err == nil {
			emit(map[string]any{"t": "error", "code": "selftest_failed", "reason": "low_memory", "detail": "even the smallest base did not train"})
			os.Exit(1)
		}
	}
	// Claims more than it was given: the program must cap it at the largest base.
	emit(map[string]any{"t": "result", "proved": []string{"train"}, "train_up_to_b": largest + 10,
		"run_up_to_b": nil, "first_word_ms": nil})
}

// safetensors is a weights file holding only a header: n×1000 elements of one tensor.
func safetensors(n int) []byte {
	head, _ := json.Marshal(map[string]any{
		"__metadata__": map[string]string{"format": "pt"},
		"w":            map[string]any{"dtype": "BF16", "shape": []int{n, 1000}, "data_offsets": []int{0, 0}},
	})
	out := make([]byte, 8, 8+len(head))
	binary.LittleEndian.PutUint64(out, uint64(len(head)))
	return append(out, head...)
}

func (r *rig) prepare(t *testing.T, repo string, files map[string][]byte) protocol.Prepare {
	t.Helper()
	p := protocol.Prepare{Base: protocol.BaseFiles{RepoID: repo, Revision: "r1"}}
	for name, body := range files {
		link, sum := r.st.put("/ligax-test/bases/"+repo+"/"+name, body)
		p.Base.Files = append(p.Base.Files, protocol.File{Name: name, Link: link, SHA256: sum})
	}
	return p
}

func selftestOf(t *testing.T, m *Manager) *SelfTest {
	t.Helper()
	var s *SelfTest
	if err := json.Unmarshal(m.SelfTestReport(), &s); err != nil {
		t.Fatal(err)
	}
	return s
}

func TestABasePreparedIsSelfTestedAndThePassIsReportedCappedAtItsSize(t *testing.T) {
	r := newRig(t, "ok")
	r.m.Version = "1.0.0"
	ctx := context.Background()
	if s := selftestOf(t, r.m); s != nil {
		t.Fatalf("no base yet, so no self-test: got %+v", s)
	}
	p := r.prepare(t, "t/small", map[string][]byte{"model.safetensors": safetensors(1_700_000), "config.json": []byte(`{}`)})
	if code := r.m.Prepare(ctx, p); code != "" {
		t.Fatalf("prepare refused: %s", code)
	}
	until(t, r.m, "the self-test", func() bool { s := selftestOf(t, r.m); return s != nil && s.State == "passed" })
	r.m.Wait()
	s := selftestOf(t, r.m)
	if len(s.Proved) != 1 || s.Proved[0] != "train" || s.TrainUpToB == nil || *s.TrainUpToB != 1.7 || s.RunUpToB != nil {
		t.Fatalf("got %+v (train_up_to_b %v)", s, s.TrainUpToB)
	}
	var bases []heldBase
	if err := json.Unmarshal(r.m.Bases(), &bases); err != nil || len(bases) != 1 || bases[0].ParamsB != 1.7 {
		t.Fatalf("bases %s", r.m.Bases())
	}
	// Proved with this program: another version sends nothing until it has proved it again.
	r.m.Version = "1.1.0"
	if s := selftestOf(t, r.m); s != nil {
		t.Fatalf("a result proved by another version was sent: %+v", s)
	}
	r.m.Due(ctx)
	until(t, r.m, "the self-test again", func() bool { s := selftestOf(t, r.m); return s != nil && s.State == "passed" })
	r.m.Wait()
}

func TestAFailedSelfTestSaysWhyByName(t *testing.T) {
	r := newRig(t, "ok")
	p := r.prepare(t, "t/nogpu", map[string][]byte{"model.safetensors": safetensors(1_000_000), "no-gpu": []byte("x")})
	if code := r.m.Prepare(context.Background(), p); code != "" {
		t.Fatalf("prepare refused: %s", code)
	}
	until(t, r.m, "the self-test", func() bool { s := selftestOf(t, r.m); return s != nil && s.State == "failed" })
	r.m.Wait()
	s := selftestOf(t, r.m)
	if s.Reason == nil || *s.Reason != "no_gpu" || s.Detail == nil || len(s.Proved) != 0 || s.TrainUpToB != nil {
		t.Fatalf("got %+v", s)
	}
}

func TestASelfTestThatEndsWithNoResultLogsWhatThePackSaid(t *testing.T) {
	r := newRig(t, "ok")
	var out lockedBuffer
	r.m.Log = slog.New(slog.NewTextHandler(&out, nil))
	p := r.prepare(t, "t/noresult", map[string][]byte{"model.safetensors": safetensors(1_000_000), "no-result": []byte("x")})
	if code := r.m.Prepare(context.Background(), p); code != "" {
		t.Fatalf("prepare refused: %s", code)
	}
	until(t, r.m, "the self-test", func() bool { s := selftestOf(t, r.m); return s != nil && s.State == "failed" })
	r.m.Wait()
	if got := out.String(); !strings.Contains(got, "ended without a result") || !strings.Contains(got, "Not a directory") || !strings.Contains(got, "126") {
		t.Fatalf("the log does not say why: %s", got)
	}
}

type lockedBuffer struct {
	mu sync.Mutex
	b  bytes.Buffer
}

func (l *lockedBuffer) Write(p []byte) (int, error) {
	l.mu.Lock()
	defer l.mu.Unlock()
	return l.b.Write(p)
}
func (l *lockedBuffer) String() string { l.mu.Lock(); defer l.mu.Unlock(); return l.b.String() }

func TestABaseWhoseFileIsWrongIsNotHeldAndNotTested(t *testing.T) {
	r := newRig(t, "ok")
	p := r.prepare(t, "t/bad", map[string][]byte{"model.safetensors": safetensors(1_000_000)})
	p.Base.Files[0].SHA256 = "0000000000000000000000000000000000000000000000000000000000000000"
	if code := r.m.Prepare(context.Background(), p); code != "" {
		t.Fatalf("prepare refused: %s", code)
	}
	r.m.Wait()
	if string(r.m.Bases()) != "[]" || selftestOf(t, r.m) != nil {
		t.Fatalf("bases %s self-test %s", r.m.Bases(), r.m.SelfTestReport())
	}
}

func TestABaseDownloadsWhileARunGoesButNotTheRunsOwnBase(t *testing.T) {
	r := newRig(t, "wait")
	ctx, cancel := context.WithCancel(context.Background())
	defer cancel()
	if code := r.m.Start(ctx, "o-1", r.order); code != "" {
		t.Fatalf("start refused: %s", code)
	}
	own := protocol.Prepare{Base: *r.order.Base}
	if code := r.m.Prepare(ctx, own); code != CodeBusy {
		t.Fatalf("the run's own base, which the run is fetching into the same folder: got %q", code)
	}
	p := r.prepare(t, "t/small", map[string][]byte{"model.safetensors": safetensors(1_000_000)})
	if code := r.m.Prepare(ctx, p); code != "" {
		t.Fatalf("another base while a run goes: got %q", code)
	}
	r.m.Stop("o-2", r.order.JobID, r.order.Attempt)
	until(t, r.m, "the run to stop", func() bool { return len(r.m.Running()) == 0 })
	r.m.Wait()
}

func TestADownloadIsNotASelfTestARunStartsMeanwhileButNotOnThatBase(t *testing.T) {
	r := newRig(t, "wait")
	ctx, cancel := context.WithCancel(context.Background())
	defer cancel()
	release := r.st.hold("/ligax-test/bases/t/big/")
	defer release()
	big := r.prepare(t, "t/big", map[string][]byte{"model.safetensors": safetensors(4_000_000)})
	if code := r.m.Prepare(ctx, big); code != "" {
		t.Fatalf("prepare refused: %s", code)
	}
	// Nothing proved yet: the first download is the test under way (state running), never null, which
	// would read as a program that does not test itself. Placement is the same either way: nothing passed.
	if s := selftestOf(t, r.m); s == nil || s.State != "running" {
		t.Fatalf("the first download: got %s", r.m.SelfTestReport())
	}
	other := r.prepare(t, "t/other", map[string][]byte{"model.safetensors": safetensors(1_000_000)})
	if code := r.m.Prepare(ctx, other); code != CodeBusy {
		t.Fatalf("a second download at once: got %q", code)
	}
	onBig := r.order
	onBig.Base = &big.Base
	if code := r.m.Refusal(onBig); code != CodeBusy {
		t.Fatalf("a run on the base being downloaded: got %q", code)
	}
	if code := r.m.Start(ctx, "o-1", r.order); code != "" {
		t.Fatalf("a run on another base while a download goes: got %q", code)
	}
	release()
	r.m.Stop("o-2", r.order.JobID, r.order.Attempt)
	until(t, r.m, "the run to stop", func() bool { return len(r.m.Running()) == 0 })
	r.m.Wait()
}

func TestAPassStandsWhileALargerBaseArrivesUntilItsOwnTestAndNotOnceATestedBaseIsGone(t *testing.T) {
	r := newRig(t, "ok")
	ctx := context.Background()
	small := r.prepare(t, "t/small", map[string][]byte{"model.safetensors": safetensors(1_700_000)})
	if code := r.m.Prepare(ctx, small); code != "" {
		t.Fatalf("prepare refused: %s", code)
	}
	until(t, r.m, "the self-test", func() bool { s := selftestOf(t, r.m); return s != nil && s.State == "passed" })
	r.m.Wait()

	release := r.st.hold("/ligax-test/bases/t/big/")
	defer release()
	big := r.prepare(t, "t/big", map[string][]byte{"model.safetensors": safetensors(4_000_000)})
	if code := r.m.Prepare(ctx, big); code != "" {
		t.Fatalf("prepare refused: %s", code)
	}
	passed := func() bool {
		s := selftestOf(t, r.m)
		return s != nil && s.State == "passed" && s.TrainUpToB != nil && *s.TrainUpToB == 1.7
	}
	if !passed() {
		t.Fatalf("the 1.7B pass was not sent while the larger base downloads: %s", r.m.SelfTestReport())
	}
	// Paused once the download was taken: the larger base arrives, and its own test waits.
	var paused atomic.Bool
	paused.Store(true)
	r.m.Paused = paused.Load
	release()
	r.m.Wait()
	var bases []heldBase
	if err := json.Unmarshal(r.m.Bases(), &bases); err != nil || len(bases) != 2 {
		t.Fatalf("bases %s", r.m.Bases())
	}
	if !passed() {
		t.Fatalf("a base that arrived undid the pass of the ones tested: %s", r.m.SelfTestReport())
	}
	// It names what it tested, so Wedge holds the larger base owed its test, not failed.
	if s := selftestOf(t, r.m); len(s.TestedBases) != 1 || s.TestedBases[0] != (BaseRef{RepoID: "t/small", Revision: "r1"}) {
		t.Fatalf("tested_bases: %+v", s.TestedBases)
	}
	// A tested base gone: the result no longer says what this machine can do.
	if err := os.RemoveAll(r.m.baseDir("t/small", "r1")); err != nil {
		t.Fatal(err)
	}
	if s := selftestOf(t, r.m); s != nil {
		t.Fatalf("a result was sent for a base no longer here: %+v", s)
	}
	// And the larger base is tested at the next idle moment.
	paused.Store(false)
	r.m.Due(ctx)
	until(t, r.m, "the larger base's test", func() bool {
		s := selftestOf(t, r.m)
		return s != nil && s.State == "passed" && s.TrainUpToB != nil && *s.TrainUpToB == 4
	})
	r.m.Wait()
}

func TestParamsAreCountedFromTheHeadersAndAJunkFileIsRefused(t *testing.T) {
	dir := t.TempDir()
	one, two, other := filepath.Join(dir, "model-00001.safetensors"), filepath.Join(dir, "model-00002.safetensors"),
		filepath.Join(dir, "consolidated.safetensors")
	os.WriteFile(one, safetensors(2_000_000), 0o600)
	os.WriteFile(two, safetensors(2_000_000), 0o600)
	os.WriteFile(other, safetensors(9_000_000), 0o600) // in the folder, not named by the order: not counted
	if got, err := countParams([]string{one, two}); err != nil || got != 4 {
		t.Fatalf("got %v %v", got, err)
	}
	if got, _ := countParams([]string{filepath.Join(dir, "tiny.safetensors")}); got != 0 {
		t.Fatal("a missing file was given a size")
	}
	tiny := filepath.Join(dir, "tiny.safetensors")
	os.WriteFile(tiny, safetensors(1_000), 0o600)
	if got, err := countParams([]string{tiny}); err != nil || got != 0.1 {
		t.Fatalf("a very small base: got %v %v", got, err)
	}
	junk := filepath.Join(dir, "junk.safetensors")
	os.WriteFile(junk, []byte{0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0x7f}, 0o600)
	if _, err := countParams([]string{junk}); err == nil {
		t.Fatal("a header size out of range was read")
	}
	if _, err := countParams(nil); err == nil {
		t.Fatal("no weights were given a size")
	}
}

func TestAMachineThatAllowsNoTrainingRunsNoTrainersSelfTest(t *testing.T) {
	r := newRig(t, "ok")
	r.m.Limits = func() *protocol.Limits { return &protocol.Limits{NoTraining: true} }
	p := r.prepare(t, "t/small", map[string][]byte{"model.safetensors": safetensors(1_000_000)})
	if code := r.m.Prepare(context.Background(), p); code != "" {
		t.Fatalf("prepare refused: %s", code)
	}
	until(t, r.m, "the base", func() bool { return string(r.m.Bases()) != "[]" })
	r.m.Wait()
	if started, _ := r.l.counts(); started != 0 || selftestOf(t, r.m) != nil {
		t.Fatalf("a trainer ran on a machine that allows no training: %d", started)
	}
	// The policy changes: the test is owed now, and runs.
	r.m.Limits = func() *protocol.Limits { return &protocol.Limits{} }
	r.m.Due(context.Background())
	until(t, r.m, "the self-test", func() bool { s := selftestOf(t, r.m); return s != nil && s.State == "passed" })
	r.m.Wait()
}

func TestAResultProvedOnOtherHardwareIsNotSentAndNoTestRunsOnBattery(t *testing.T) {
	r := newRig(t, "ok")
	hw := "GPU A|128"
	r.m.Hardware = func(context.Context) (string, bool) { return hw, true }
	p := r.prepare(t, "t/small", map[string][]byte{"model.safetensors": safetensors(1_000_000)})
	if code := r.m.Prepare(context.Background(), p); code != "" {
		t.Fatalf("prepare refused: %s", code)
	}
	until(t, r.m, "the self-test", func() bool { s := selftestOf(t, r.m); return s != nil && s.State == "passed" })
	r.m.Wait()
	hw = "|128" // the GPU is gone
	r.m.hwAt = time.Time{}
	if s := selftestOf(t, r.m); s != nil {
		t.Fatalf("a result proved with a GPU that is gone was sent: %+v", s)
	}
	unplugged := false
	r.m.OnMains = func() *bool { return &unplugged }
	r.m.Due(context.Background())
	r.m.Wait()
	if s := selftestOf(t, r.m); s != nil {
		t.Fatalf("a self-test ran on battery: %+v", s)
	}
}

func TestARecheckDuringASelfTestIsNotAnsweredByIt(t *testing.T) {
	r := newRig(t, "ok")
	p := r.prepare(t, "t/small", map[string][]byte{"model.safetensors": safetensors(1_000_000), "slow-once": []byte("x")})
	if code := r.m.Prepare(context.Background(), p); code != "" {
		t.Fatalf("prepare refused: %s", code)
	}
	dir := r.m.baseDir("t/small", "r1")
	until(t, r.m, "the self-test to start", func() bool { return !gone(filepath.Join(dir, "started")) })
	r.m.Recheck(context.Background()) // while the test runs: it began before the recheck
	if err := os.WriteFile(filepath.Join(dir, "release"), nil, 0o600); err != nil {
		t.Fatal(err)
	}
	r.m.Wait()
	if s := selftestOf(t, r.m); s != nil {
		t.Fatalf("the test that began before the recheck answered it: %+v", s)
	}
	r.m.Due(context.Background())
	until(t, r.m, "the self-test", func() bool { s := selftestOf(t, r.m); return s != nil && s.State == "passed" })
	r.m.Wait()
}

func againAtOnce(t *testing.T) {
	was := cutAgainAfter
	cutAgainAfter = 0
	t.Cleanup(func() { cutAgainAfter = was })
}

func TestASelfTestTheMemoryGuardEndsIsNotSavedAndRunsAgain(t *testing.T) {
	againAtOnce(t)
	r := newRig(t, "ok")
	var low atomic.Bool
	r.m.Memory = func() (uint64, uint64, bool) {
		if low.Load() {
			return 100 << 30, 2 << 30, true
		}
		return 100 << 30, 80 << 30, true
	}
	p := r.prepare(t, "t/small", map[string][]byte{"model.safetensors": safetensors(1_000_000), "slow-once": []byte("x")})
	if code := r.m.Prepare(context.Background(), p); code != "" {
		t.Fatalf("prepare refused: %s", code)
	}
	dir := r.m.baseDir("t/small", "r1")
	until(t, r.m, "the self-test to start", func() bool { return !gone(filepath.Join(dir, "started")) })
	low.Store(true) // the owner opens a large program while the test trains
	r.m.Wait()
	if s := selftestOf(t, r.m); s != nil {
		t.Fatalf("a test the owner's memory use ended was kept as a verdict: %+v", s)
	}
	r.m.Due(context.Background()) // still too little free: not started
	if s := selftestOf(t, r.m); s != nil {
		t.Fatalf("a test started with too little memory free: %+v", s)
	}
	low.Store(false)
	r.m.Due(context.Background())
	until(t, r.m, "the self-test again", func() bool { s := selftestOf(t, r.m); return s != nil && s.State == "passed" })
	r.m.Wait()
}

func TestLeavingEndsABaseFetchAndLeavesNoFiles(t *testing.T) {
	r := newRig(t, "ok")
	p := r.prepare(t, "t/small", map[string][]byte{"model.safetensors": safetensors(1_000_000)})
	if code := r.m.Prepare(context.Background(), p); code != "" {
		t.Fatalf("prepare refused: %s", code)
	}
	r.m.Forget()
	if !gone(filepath.Join(r.m.Dir, "bases")) {
		t.Fatal("bases left behind")
	}
	if code := r.m.Prepare(context.Background(), p); code == "" {
		t.Fatal("a base was taken after the machine left")
	}
}

func TestAFailedHardwareReadKeepsTheLastGoodOneAndNoneYetStartsNoTest(t *testing.T) {
	r := newRig(t, "ok")
	reads := []struct {
		hw string
		ok bool
	}{{"", false}, {"gpu:24|64", true}, {"", false}}
	n := 0
	r.m.Hardware = func(context.Context) (string, bool) { x := reads[min(n, len(reads)-1)]; n++; return x.hw, x.ok }
	if hw, known := r.m.hardware(context.Background()); known || hw != "" {
		t.Fatalf("a failed first read was taken as known: %q", hw)
	}
	p := r.prepare(t, "t/small", map[string][]byte{"model.safetensors": safetensors(1_000_000)})
	r.m.Due(context.Background()) // nothing held yet; Prepare below calls Due after the fetch
	if code := r.m.Prepare(context.Background(), p); code != "" {
		t.Fatalf("prepare refused: %s", code)
	}
	until(t, r.m, "the self-test", func() bool { s := selftestOf(t, r.m); return s != nil && s.State == "passed" })
	r.m.Wait()
	r.m.hwMu.Lock()
	r.m.hwAt = time.Now().Add(-2 * hwEvery) // due to be read again: the read fails
	r.m.hwMu.Unlock()
	if hw, known := r.m.hardware(context.Background()); !known || hw != "gpu:24|64" {
		t.Fatalf("the last good read was not kept: %q %v", hw, known)
	}
	if s := selftestOf(t, r.m); s == nil || s.State != "passed" {
		t.Fatalf("a failed read hid the result: %+v", s)
	}
}

type pruneLauncher struct {
	*fakeLauncher
	pruned int
}

func (p *pruneLauncher) Prune(context.Context, map[string]bool) []string {
	p.pruned++
	return []string{"x"}
}

func TestNoPackIsPrunedWhileABaseIsFetchedOrTested(t *testing.T) {
	r := newRig(t, "ok")
	pl := &pruneLauncher{fakeLauncher: r.l}
	r.m.Launcher = pl
	r.m.init()
	r.m.mu.Lock()
	r.m.chore = "selftest"
	r.m.mu.Unlock()
	if got := r.m.Prune(context.Background(), nil); got != nil || pl.pruned != 0 {
		t.Fatalf("pruned during a chore: %v", got)
	}
	r.m.mu.Lock()
	r.m.chore = ""
	r.m.mu.Unlock()
	if got := r.m.Prune(context.Background(), nil); len(got) != 1 || pl.pruned != 1 {
		t.Fatalf("not pruned once free: %v", got)
	}
}

func TestLowMemoryUnderACapIsTheMomentNotTheMachineAndIsTriedAgainLater(t *testing.T) {
	r := newRig(t, "ok")
	p := r.prepare(t, "t/small", map[string][]byte{"model.safetensors": safetensors(1_000_000), "low-memory": []byte("x")})
	if code := r.m.Prepare(context.Background(), p); code != "" {
		t.Fatalf("prepare refused: %s", code)
	}
	r.m.Wait()
	if s := selftestOf(t, r.m); s != nil {
		t.Fatalf("low memory under a cap was kept as a verdict on the machine: %+v", s)
	}
	r.m.mu.Lock()
	cut := !r.m.cutAt.IsZero()
	r.m.mu.Unlock()
	if !cut {
		t.Fatal("the test was not cut short")
	}
	// Not straight away: each try trains on the owner's machine.
	r.m.Due(context.Background())
	r.m.mu.Lock()
	chore := r.m.chore
	r.m.mu.Unlock()
	if chore != "" {
		t.Fatal("tried again at once after a cut-short test")
	}
	// Once the back-off has run out it tries again (still short here), and a recheck tries at once.
	was := cutAgainAfter
	cutAgainAfter = 50 * time.Millisecond
	t.Cleanup(func() { cutAgainAfter = was })
	time.Sleep(60 * time.Millisecond)
	r.m.Due(context.Background())
	r.m.mu.Lock()
	chore = r.m.chore
	r.m.mu.Unlock()
	if chore == "" {
		t.Fatal("not tried again once the back-off ran out")
	}
	r.m.Wait()
	cutAgainAfter = was
	os.Remove(filepath.Join(r.m.baseDir("t/small", "r1"), "low-memory"))
	r.m.Recheck(context.Background())
	until(t, r.m, "the self-test again", func() bool { s := selftestOf(t, r.m); return s != nil && s.State == "passed" })
	r.m.Wait()
}

func TestLowMemoryWithAllItsMemoryFreeIsTheMachinesLimit(t *testing.T) {
	r := newRig(t, "ok")
	r.m.Memory = func() (uint64, uint64, bool) { return 100 << 30, 100 << 30, true } // nothing else running
	p := r.prepare(t, "t/small", map[string][]byte{"model.safetensors": safetensors(1_000_000), "low-memory": []byte("x")})
	if code := r.m.Prepare(context.Background(), p); code != "" {
		t.Fatalf("prepare refused: %s", code)
	}
	until(t, r.m, "the self-test", func() bool { s := selftestOf(t, r.m); return s != nil && s.State == "failed" })
	r.m.Wait()
	if s := selftestOf(t, r.m); s.Reason == nil || *s.Reason != "low_memory" {
		t.Fatalf("a machine too small to train was not told so: %+v", s)
	}
}

func TestLowMemoryWithNoCapIsTheMachinesLimit(t *testing.T) {
	r := newRig(t, "ok")
	r.m.Memory = nil // memory cannot be read: no cap was given, so the pack saw the whole machine
	p := r.prepare(t, "t/small", map[string][]byte{"model.safetensors": safetensors(1_000_000), "low-memory": []byte("x")})
	if code := r.m.Prepare(context.Background(), p); code != "" {
		t.Fatalf("prepare refused: %s", code)
	}
	until(t, r.m, "the self-test", func() bool { s := selftestOf(t, r.m); return s != nil && s.State == "failed" })
	r.m.Wait()
	if s := selftestOf(t, r.m); s.Reason == nil || *s.Reason != "low_memory" {
		t.Fatalf("%+v", s)
	}
}

func TestCutShortAgainAndAgainIsSavedAsTheMachinesLowMemory(t *testing.T) {
	againAtOnce(t)
	r := newRig(t, "ok") // 80 of 100 GB free: under an idle cap, so each try is cut short
	p := r.prepare(t, "t/small", map[string][]byte{"model.safetensors": safetensors(1_000_000), "low-memory": []byte("x")})
	if code := r.m.Prepare(context.Background(), p); code != "" {
		t.Fatalf("prepare refused: %s", code)
	}
	r.m.Wait()
	for i := 1; i < cutsForVerdict; i++ {
		if s := selftestOf(t, r.m); s != nil {
			t.Fatalf("saved after %d cut short: %+v", i, s)
		}
		r.m.Due(context.Background())
		r.m.Wait()
	}
	s := selftestOf(t, r.m)
	if s == nil || s.State != "failed" || s.Reason == nil || *s.Reason != "low_memory" {
		t.Fatalf("not told it is too small after %d tries: %+v", cutsForVerdict, s)
	}
	// A recheck starts over: owed again, and counted from nothing.
	r.m.Recheck(context.Background())
	r.m.Wait()
	if s := selftestOf(t, r.m); s != nil {
		t.Fatalf("the first try after a recheck was saved: %+v", s)
	}
}

func TestARecheckDuringATestThatIsCutShortIsNotMadeToWait(t *testing.T) {
	r := newRig(t, "ok")
	p := r.prepare(t, "t/small", map[string][]byte{"model.safetensors": safetensors(1_000_000), "low-memory": []byte("x"), "slow-once": []byte("x")})
	if code := r.m.Prepare(context.Background(), p); code != "" {
		t.Fatalf("prepare refused: %s", code)
	}
	dir := r.m.baseDir("t/small", "r1")
	until(t, r.m, "the self-test to start", func() bool { return !gone(filepath.Join(dir, "started")) })
	r.m.Recheck(context.Background())
	os.WriteFile(filepath.Join(dir, "release"), nil, 0o600)
	r.m.Wait()
	r.m.mu.Lock()
	waiting := !r.m.cutAt.IsZero()
	r.m.mu.Unlock()
	if waiting {
		t.Fatal("a recheck was made to wait for the back-off")
	}
	r.m.Due(context.Background())
	r.m.mu.Lock()
	chore := r.m.chore
	r.m.mu.Unlock()
	if chore == "" {
		t.Fatal("the recheck's test did not start at once")
	}
	r.m.Wait()
}

func TestGuardStopsInARowMakeAVerdictThatIsTriedAgainAfterADay(t *testing.T) {
	againAtOnce(t)
	r := newRig(t, "ok")
	var low atomic.Bool
	r.m.Memory = func() (uint64, uint64, bool) {
		if low.Load() {
			return 100 << 30, 2 << 30, true
		}
		return 100 << 30, 80 << 30, true
	}
	p := r.prepare(t, "t/small", map[string][]byte{"model.safetensors": safetensors(1_000_000)})
	if code := r.m.Prepare(context.Background(), p); code != "" {
		t.Fatalf("prepare refused: %s", code)
	}
	r.m.Wait()
	dir := r.m.baseDir("t/small", "r1")
	os.Remove(filepath.Join(r.m.Dir, "runs", "selftest.json"))
	for i := 0; i < cutsForVerdict; i++ {
		if s := selftestOf(t, r.m); s != nil {
			t.Fatalf("a verdict after %d guard stops: %+v", i, s)
		}
		os.WriteFile(filepath.Join(dir, "slow-once"), nil, 0o600)
		os.Remove(filepath.Join(dir, "started"))
		low.Store(false)
		r.m.Due(context.Background())
		until(t, r.m, "the self-test to start", func() bool { return !gone(filepath.Join(dir, "started")) })
		low.Store(true) // the guard stops it: the owner, or the test itself, took the memory
		r.m.Wait()
	}
	// Not a training run every cutAgainAfter for ever: low memory, tried again after a day.
	s := selftestOf(t, r.m)
	if s == nil || s.State != "failed" || s.Reason == nil || *s.Reason != "low_memory" {
		t.Fatalf("guard stops in a row made no verdict: %+v", s)
	}
}

func TestALargerBaseCutShortKeepsWhatTheSmallerProved(t *testing.T) {
	againAtOnce(t)
	r := newRig(t, "ok")
	var low atomic.Bool
	r.m.Memory = func() (uint64, uint64, bool) {
		if low.Load() {
			return 100 << 30, 2 << 30, true
		}
		return 100 << 30, 80 << 30, true
	}
	small := r.prepare(t, "t/small", map[string][]byte{"model.safetensors": safetensors(1_000_000)})
	if code := r.m.Prepare(context.Background(), small); code != "" {
		t.Fatalf("prepare refused: %s", code)
	}
	r.m.Wait()
	// The larger base waits when it starts, and the guard stops it there; the smaller one ran first.
	large := r.prepare(t, "t/large", map[string][]byte{"model.safetensors": safetensors(4_000_000), "slow-once": []byte("x")})
	if code := r.m.Prepare(context.Background(), large); code != "" {
		t.Fatalf("prepare refused: %s", code)
	}
	dir := r.m.baseDir("t/large", "r1")
	until(t, r.m, "the larger base's test", func() bool { return !gone(filepath.Join(dir, "started")) })
	low.Store(true)
	r.m.Wait()
	s := selftestOf(t, r.m)
	if s == nil || s.State != "passed" || s.TrainUpToB == nil || *s.TrainUpToB != 1 {
		t.Fatalf("the smaller pass was not kept at its own size: %+v", s)
	}
	saved, _ := r.m.saved()
	if !saved.Partial || saved.retryDue() {
		t.Fatalf("not marked to try the larger base later, or owed at once: %+v", saved)
	}
	// A day on, the larger base alone is owed again: the smaller is not trained again (it would fail now),
	// and a try cut short keeps the pass and waits another day.
	dayOld := func() {
		cur, _ := r.m.saved()
		cur.Result.At = time.Now().Add(-25 * time.Hour).UTC().Format(time.RFC3339)
		writeJSON(r.m.selftestPath(), cur)
	}
	dayOld()
	if again, _ := r.m.saved(); !again.retryDue() {
		t.Fatal("the larger base was never tried again")
	}
	smallDir := r.m.baseDir("t/small", "r1")
	os.WriteFile(filepath.Join(smallDir, "no-result"), nil, 0o600)
	low.Store(false)
	os.WriteFile(filepath.Join(dir, "slow-once"), nil, 0o600)
	os.Remove(filepath.Join(dir, "started"))
	r.m.Due(context.Background())
	until(t, r.m, "the larger base's test again", func() bool { return !gone(filepath.Join(dir, "started")) })
	low.Store(true)
	r.m.Wait()
	after, _ := r.m.saved()
	if after.Result.State != "passed" || after.Result.TrainUpToB == nil || *after.Result.TrainUpToB != 1 || !after.Partial || after.retryDue() {
		t.Fatalf("the retry lost the pass, trained the smaller base again, or is owed at once: %+v", after)
	}
	// With room, the larger base passes and the result is whole.
	low.Store(false)
	dayOld()
	r.m.Due(context.Background())
	r.m.Wait()
	whole, _ := r.m.saved()
	if whole.Partial || whole.Result.TrainUpToB == nil || *whole.Result.TrainUpToB != 4 {
		t.Fatalf("the larger base passed but was not kept: %+v", whole)
	}
}

func TestALowMemoryVerdictIsTriedAgainAfterADay(t *testing.T) {
	old := SelfTest{State: "failed", At: time.Now().Add(-25 * time.Hour).UTC().Format(time.RFC3339), Proved: []string{}}
	if lowMemoryStale(old) {
		t.Fatal("a failure with no reason went stale")
	}
	reason := "low_memory"
	old.Reason = &reason
	if !lowMemoryStale(old) {
		t.Fatal("a day-old low-memory verdict stood")
	}
	old.At = time.Now().UTC().Format(time.RFC3339)
	if lowMemoryStale(old) {
		t.Fatal("a fresh low-memory verdict went stale")
	}
}

// A program the list no longer allows (update_needed) fetches no base and runs no self-test: both run packs
// or take work, which Standing gates like a run.
func TestABarredProgramPreparesNothingAndTestsNothing(t *testing.T) {
	r := newRig(t, "ok")
	r.m.Standing = func() string { return "update_needed" }
	p := r.prepare(t, "t/barred", map[string][]byte{"model.safetensors": safetensors(1_000_000)})
	if code := r.m.Prepare(context.Background(), p); code != "update_needed" {
		t.Fatalf("prepare while barred: %q", code)
	}
	r.m.Due(context.Background())
	r.m.Wait()
	if s := selftestOf(t, r.m); s != nil {
		t.Fatalf("a self-test ran while barred: %+v", s)
	}
}

// A base held from before the bar, its test owed: Due tests nothing while barred, and tests it once allowed.
func TestABarredProgramDoesNotTestABaseItHolds(t *testing.T) {
	r := newRig(t, "ok")
	r.m.Limits = func() *protocol.Limits { return &protocol.Limits{NoTraining: true} } // held, not tested yet
	p := r.prepare(t, "t/small", map[string][]byte{"model.safetensors": safetensors(1_000_000)})
	if code := r.m.Prepare(context.Background(), p); code != "" {
		t.Fatalf("prepare refused: %s", code)
	}
	until(t, r.m, "the base", func() bool { return string(r.m.Bases()) != "[]" })
	r.m.Wait()
	r.m.Limits = func() *protocol.Limits { return &protocol.Limits{} }
	var standing atomic.Value
	standing.Store("update_needed")
	r.m.Standing = func() string { return standing.Load().(string) }
	r.m.Due(context.Background())
	r.m.Wait()
	if started, _ := r.l.counts(); started != 0 || selftestOf(t, r.m) != nil {
		t.Fatalf("a self-test ran while barred: %d", started)
	}
	standing.Store("")
	r.m.Due(context.Background())
	until(t, r.m, "the self-test", func() bool { s := selftestOf(t, r.m); return s != nil && s.State == "passed" })
	r.m.Wait()
}

// M7d: a test someone is waiting on (the first, after the person allowed it) starts on a busy machine; a
// test nobody asked for (after an update) waits for a quiet one, and runs anyway after busyWaitMax.
func TestATestNobodyAskedForWaitsForAQuietMachineAndTheFirstDoesNot(t *testing.T) {
	r := newRig(t, "ok")
	r.m.Version = "1.0.0"
	load := 0.9
	r.m.CPULoad = func() *float64 { v := load; return &v }
	ctx := context.Background()
	p := r.prepare(t, "t/small", map[string][]byte{"model.safetensors": safetensors(1_700_000), "config.json": []byte(`{}`)})
	if code := r.m.Prepare(ctx, p); code != "" {
		t.Fatalf("prepare refused: %s", code)
	}
	until(t, r.m, "the first test, busy or not", func() bool { s := selftestOf(t, r.m); return s != nil && s.State == "passed" })
	r.m.Wait()

	r.m.Version = "1.1.0" // an update: nobody is waiting on this test
	r.m.Due(ctx)
	r.m.Wait()
	if s := selftestOf(t, r.m); s != nil {
		t.Fatalf("a test nobody asked for ran on a busy machine: %+v", s)
	}
	r.m.mu.Lock()
	r.m.busySince = time.Now().Add(-busyWaitMax - time.Minute) // busy all this while
	r.m.mu.Unlock()
	r.m.Due(ctx)
	until(t, r.m, "the test after waiting long enough", func() bool { s := selftestOf(t, r.m); return s != nil && s.State == "passed" })
	r.m.Wait()

	r.m.Version = "1.2.0"
	load = 0.2 // quiet: it runs at once
	r.m.Due(ctx)
	until(t, r.m, "the test on a quiet machine", func() bool { s := selftestOf(t, r.m); return s != nil && s.State == "passed" })
	r.m.Wait()
}

// A recheck forgets the result: someone asked, so it is not held for a quiet machine.
func TestARecheckIsNotHeldForAQuietMachine(t *testing.T) {
	r := newRig(t, "ok")
	r.m.Version = "1.0.0"
	r.m.CPULoad = func() *float64 { v := 5.0; return &v }
	ctx := context.Background()
	p := r.prepare(t, "t/small", map[string][]byte{"model.safetensors": safetensors(1_700_000), "config.json": []byte(`{}`)})
	if code := r.m.Prepare(ctx, p); code != "" {
		t.Fatalf("prepare refused: %s", code)
	}
	until(t, r.m, "the first test", func() bool { s := selftestOf(t, r.m); return s != nil && s.State == "passed" })
	r.m.Wait()
	r.m.Recheck(ctx)
	until(t, r.m, "the recheck", func() bool { s := selftestOf(t, r.m); return s != nil && s.State == "passed" })
	r.m.Wait()
}

// Only the bases changed (a base someone's consent or run brought): waited on, so it starts on a busy machine.
func TestANewBaseOnTheSameMachineIsTestedThoughItIsBusy(t *testing.T) {
	r := newRig(t, "ok")
	r.m.Version = "1.0.0"
	ctx := context.Background()
	small := r.prepare(t, "t/small", map[string][]byte{"model.safetensors": safetensors(1_700_000), "config.json": []byte(`{}`)})
	if code := r.m.Prepare(ctx, small); code != "" {
		t.Fatalf("prepare refused: %s", code)
	}
	until(t, r.m, "the first test", func() bool { s := selftestOf(t, r.m); return s != nil && s.State == "passed" })
	r.m.Wait()
	r.m.CPULoad = func() *float64 { v := 0.9; return &v }
	// The larger base is put in place by hand, not by a prepare: no prepare's ask, only the bases changed.
	if err := os.MkdirAll(r.m.baseDir("t/big", "r1"), 0o700); err != nil {
		t.Fatal(err)
	}
	if err := writeJSON(r.m.basesPath(), append(r.m.held(), heldBase{RepoID: "t/big", Revision: "r1", ParamsB: 4})); err != nil {
		t.Fatal(err)
	}
	r.m.mu.Lock()
	if r.m.askedKey != "" {
		r.m.mu.Unlock()
		t.Fatal("the first test's ask was not cleared when it was answered")
	}
	r.m.mu.Unlock()
	r.m.Due(ctx)
	until(t, r.m, "the larger base's test", func() bool {
		s := selftestOf(t, r.m)
		return s != nil && s.State == "passed" && s.TrainUpToB != nil && *s.TrainUpToB == 4
	})
	r.m.Wait()
}

// Allow after an update, the base already held: Wedge sends a prepare, so the test is waited on.
func TestAPrepareForAHeldBaseAfterAnUpdateIsTestedThoughItIsBusy(t *testing.T) {
	r := newRig(t, "ok")
	r.m.Version = "1.0.0"
	ctx := context.Background()
	p := r.prepare(t, "t/small", map[string][]byte{"model.safetensors": safetensors(1_700_000), "config.json": []byte(`{}`)})
	if code := r.m.Prepare(ctx, p); code != "" {
		t.Fatalf("prepare refused: %s", code)
	}
	until(t, r.m, "the first test", func() bool { s := selftestOf(t, r.m); return s != nil && s.State == "passed" })
	r.m.Wait()
	r.m.CPULoad = func() *float64 { v := 0.9; return &v }
	r.m.Version = "1.1.0"
	r.m.Due(ctx)
	r.m.Wait()
	if s := selftestOf(t, r.m); s != nil {
		t.Fatalf("the update's test ran on a busy machine before anyone asked: %+v", s)
	}
	if code := r.m.Prepare(ctx, p); code != "" {
		t.Fatalf("prepare refused: %s", code)
	}
	until(t, r.m, "the asked-for test", func() bool { s := selftestOf(t, r.m); return s != nil && s.State == "passed" })
	r.m.Wait()
}

// Time the test could not have run anyway does not count: a gap in busy readings starts the wait again,
// and so does another machine key.
func TestTheQuietWaitStartsAgainAfterAGapOrAnotherUpdate(t *testing.T) {
	m := &Manager{Log: slog.New(slog.DiscardHandler)}
	m.CPULoad = func() *float64 { v := 0.9; return &v }
	if m.quietEnough("a") {
		t.Fatal("busy, and no wait yet")
	}
	m.busySince = time.Now().Add(-busyWaitMax - time.Minute)
	m.busyLast = time.Now().Add(-busyGap - time.Minute) // on battery meanwhile: no busy reading
	if m.quietEnough("a") {
		t.Fatal("hours unseen counted toward the wait")
	}
	m.busySince = time.Now().Add(-busyWaitMax - time.Minute)
	m.busyLast = time.Now()
	if m.quietEnough("b") {
		t.Fatal("another update's wait was taken over")
	}
	m.busySince = time.Now().Add(-busyWaitMax - time.Minute)
	m.busyLast = time.Now()
	if !m.quietEnough("b") {
		t.Fatal("waited busyWaitMax while busy: it runs")
	}
}

// A prepare's ask outlives a test that did not start (cut short lately): the retry is still not held.
func TestAnAskedTestHeldBackByACutIsStillAskedAfterIt(t *testing.T) {
	r := newRig(t, "ok")
	r.m.Version = "1.0.0"
	ctx := context.Background()
	p := r.prepare(t, "t/small", map[string][]byte{"model.safetensors": safetensors(1_700_000), "config.json": []byte(`{}`)})
	if code := r.m.Prepare(ctx, p); code != "" {
		t.Fatalf("prepare refused: %s", code)
	}
	until(t, r.m, "the first test", func() bool { s := selftestOf(t, r.m); return s != nil && s.State == "passed" })
	r.m.Wait()
	r.m.CPULoad = func() *float64 { v := 0.9; return &v }
	r.m.Version = "1.1.0"
	r.m.mu.Lock()
	r.m.cutAt = time.Now() // an update's test was cut short a moment ago
	r.m.mu.Unlock()
	if code := r.m.Prepare(ctx, p); code != "" { // the person allows the check now
		t.Fatalf("prepare refused: %s", code)
	}
	r.m.Wait()
	if s := selftestOf(t, r.m); s != nil {
		t.Fatalf("tested inside the cut-short wait: %+v", s)
	}
	r.m.mu.Lock()
	r.m.cutAt = time.Now().Add(-cutAgainAfter - time.Minute) // the wait is over; still busy
	r.m.mu.Unlock()
	r.m.Due(ctx)
	until(t, r.m, "the asked test after the cut", func() bool { s := selftestOf(t, r.m); return s != nil && s.State == "passed" })
	r.m.Wait()
}

// M7d: a machine Wedge says may not test (its check not allowed, or withdrawn) tests nothing, an update or
// a recheck included; allowed again, it does.
func TestAMachineThatMayNotTestTestsNothing(t *testing.T) {
	r := newRig(t, "ok")
	r.m.Version = "1.0.0"
	ctx := context.Background()
	p := r.prepare(t, "t/small", map[string][]byte{"model.safetensors": safetensors(1_700_000), "config.json": []byte(`{}`)})
	if code := r.m.Prepare(ctx, p); code != "" {
		t.Fatalf("prepare refused: %s", code)
	}
	until(t, r.m, "the first test", func() bool { s := selftestOf(t, r.m); return s != nil && s.State == "passed" })
	r.m.Wait()
	may := false
	r.m.MayTest = func() bool { return may }
	r.m.Version = "1.1.0"
	r.m.Due(ctx)
	r.m.Recheck(ctx)
	r.m.Wait()
	if s := selftestOf(t, r.m); s != nil {
		t.Fatalf("a machine that may not test was tested: %+v", s)
	}
	may = true
	r.m.Due(ctx)
	until(t, r.m, "the test once allowed", func() bool { s := selftestOf(t, r.m); return s != nil && s.State == "passed" })
	r.m.Wait()
}

// fetchingOf reads the heartbeat's `fetching`.
func fetchingOf(t *testing.T, m *Manager) map[string]any {
	t.Helper()
	var f map[string]any
	if err := json.Unmarshal(m.FetchingReport(), &f); err != nil {
		t.Fatal(err)
	}
	return f
}

func TestABaseDownloadShowsHowFarItHasComeAndNothingOnceItIsDone(t *testing.T) {
	r := newRig(t, "ok")
	ctx := context.Background()
	if f := fetchingOf(t, r.m); f != nil {
		t.Fatalf("nothing downloads yet: got %v", f)
	}
	weights := safetensors(1_700_000)
	release := r.st.hold("/ligax-test/bases/t/small/")
	defer release()
	small := r.prepare(t, "t/small", map[string][]byte{"model.safetensors": weights, "config.json": []byte("{}")})
	if code := r.m.Prepare(ctx, small); code != "" {
		t.Fatalf("prepare refused: %s", code)
	}
	// Sized before the first byte, so the time left can be shown from the start.
	until(t, r.m, "the download's size", func() bool {
		f := fetchingOf(t, r.m)
		return f != nil && f["bytes_total"] == float64(len(weights)+2)
	})
	f := fetchingOf(t, r.m)
	if f["repo_id"] != "t/small" || f["bytes_total"] != float64(len(weights)+2) || f["bytes_done"] != float64(0) {
		t.Fatalf("the download under way: got %v", f)
	}
	release()
	until(t, r.m, "the download to end", func() bool { return fetchingOf(t, r.m) == nil })
	r.m.Wait()
}

func TestAFailedTryHandsBackWhatItCountedSoProgressNeverPassesTheFile(t *testing.T) {
	body := bytes.Repeat([]byte("x"), 1<<20)
	sum := sha256.Sum256(body)
	var tries atomic.Int32
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Length", strconv.Itoa(len(body)))
		if tries.Add(1) == 1 {
			w.Write(body[:len(body)/2]) // cut short: the client reads an unexpected end
			return
		}
		w.Write(body)
	}))
	defer srv.Close()
	var got atomic.Int64
	f := &fetcher{HTTP: srv.Client(), Sleep: func(context.Context, time.Duration) error { return nil },
		Got: func(n int64) { got.Add(n) }}
	dest := filepath.Join(t.TempDir(), "w.bin")
	if err := f.fetch(context.Background(), srv.URL, hex.EncodeToString(sum[:]), dest); err != nil {
		t.Fatal(err)
	}
	if tries.Load() != 2 || got.Load() != int64(len(body)) {
		t.Fatalf("tries %d, counted %d of %d", tries.Load(), got.Load(), len(body))
	}
}
