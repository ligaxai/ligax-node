package conformance

import (
	"context"
	"encoding/json"
	"os"
	"os/exec"
	"path/filepath"
	"runtime"
	"slices"
	"strconv"
	"strings"
	"testing"
	"time"

	"github.com/ligaxai/ligax-node/engine"
)

var fakeBin string

func TestMain(m *testing.M) {
	dir, err := os.MkdirTemp("", "fakepack-")
	if err != nil {
		panic(err)
	}
	fakeBin = filepath.Join(dir, "fakepack")
	if runtime.GOOS == "windows" {
		fakeBin += ".exe"
	}
	if out, err := exec.Command("go", "build", "-o", fakeBin, "../internal/fakepack").CombinedOutput(); err != nil {
		panic(string(out))
	}
	code := m.Run()
	_ = os.RemoveAll(dir)
	os.Exit(code)
}

func fake(t *testing.T, kind, fault string) Options {
	return Options{
		Pack: engine.Pack{Command: []string{fakeBin}, Grace: 2 * time.Second,
			Env: append(engine.SafeEnv(), "FAKEPACK_KIND="+kind, "FAKEPACK_FAULT="+fault)},
		Base:       Base{RepoID: "Qwen/Qwen3-0.6B", Revision: "r", Path: t.TempDir(), ParamsB: 0.6},
		Settings:   map[string]any{"epochs": 1},
		Timeout:    time.Minute,
		StopWithin: 2 * time.Second,
		WorkDir:    t.TempDir(),
	}
}

func TestAGoodPackPasses(t *testing.T) {
	for _, kind := range []string{"train", "serve"} {
		t.Run(kind, func(t *testing.T) {
			r := Verify(context.Background(), fake(t, kind, ""))
			if f := r.Failed(); len(f) > 0 {
				t.Fatalf("failed: %+v", f)
			}
			// describe, selftest, train, unknown setting, stop, resume, merge merged, merge refused
			if kind == "train" && len(r) != 8 {
				t.Fatalf("ran %d checks: %+v", len(r), r)
			}
		})
	}
}

// Each broken pack must be caught, by the check that names the rule it broke.
func TestBrokenPacksAreCaught(t *testing.T) {
	cases := []struct{ kind, fault, check string }{
		{"train", "bad_format", "describe"},
		{"train", "no_final", "train: final event"},
		{"train", "progress_down", "train: progress"},
		{"train", "accepts_unknown_setting", "unknown setting refused"},
		{"train", "leaks_prompt", "train: privacy"},
		{"train", "ignores_stop", "stop"},
		{"serve", "leaks_prompt", "serve: privacy"},
		{"train", "leaks_early", "train: privacy"},
		{"train", "guesses", "selftest"},
		{"serve", "guesses", "selftest"},
		{"train", "always_fails", "selftest"},
		{"train", "error_exit0", "unknown setting refused: final event"},
		{"train", "long_line", "train: final event"},
		{"train", "leaks_on_stop", "stop: privacy"},
		{"train", "claims_extra", "selftest"},
		{"train", "bad_build", "describe"},
		{"train", "merge_wrong_format", "merge merged"},
		{"train", "merge_runs_code", "merge merged"},
		{"train", "merge_accepts_any", "merge refused"},
	}
	for _, c := range cases {
		t.Run(c.kind+"/"+c.fault, func(t *testing.T) {
			r := Verify(context.Background(), fake(t, c.kind, c.fault))
			for _, f := range r.Failed() {
				if f.Check == c.check {
					return
				}
			}
			t.Fatalf("not caught by %q: %+v", c.check, r)
		})
	}
}

// decisionFake is the fake decision trainer with the options a base-free, stepless pack is checked with: its
// method, its own dataset (a train bundle carrying the canary placeholder) and no base.
func decisionFake(t *testing.T, fault string) Options {
	o := fake(t, "decision", fault)
	o.Base, o.Settings = Base{}, nil
	o.Method, o.BaseFree, o.Stepless = "lightgbm", true, true
	o.Dataset = filepath.Join(t.TempDir(), "bundle.jsonl")
	bundle := `{"contract_version": "1", "kind": "ligax.decision-train-bundle", "rows": [{"text": {"note": "` + CanaryPlaceholder + `"}}]}`
	if err := os.WriteFile(o.Dataset, []byte(bundle+"\n"), 0o644); err != nil {
		t.Fatal(err)
	}
	return o
}

// A base-free trainer passes with its own method, dataset and no base, and train_up_to_b null; the same pack
// checked as a base-using one does not, and a base size of 0 is caught either way.
func TestABaseFreeTrainerPassesOnlyAsOne(t *testing.T) {
	r := Verify(context.Background(), decisionFake(t, ""))
	if f := r.Failed(); len(f) > 0 {
		t.Fatalf("failed: %+v", f)
	}
	// describe, selftest, train, unknown setting, stop: not resumable, no builds
	if len(r) != 5 {
		t.Fatalf("ran %d checks: %+v", len(r), r)
	}
	cases := []struct {
		name  string
		opts  func(*Options)
		fault string
		check string
	}{
		// Checked as a chat LoRA: method lora is refused, and train_up_to_b null is still required to be a size.
		{"as a lora trainer", func(o *Options) { o.Method, o.BaseFree = "", false }, "", "selftest"},
		{"method lora", func(o *Options) { o.Method = "" }, "", "train"},
		{"sent a base", func(o *Options) { o.BaseFree, o.Base = false, Base{RepoID: "t/tiny", Revision: "r", ParamsB: 4} }, "", "train"},
		{"the chat dataset", func(o *Options) { o.Dataset = "" }, "", "train"},
		{"a size it was not given", nil, "wants_base", "selftest"},
		{"train_up_to_b 0", nil, "claims_zero", "selftest"},
		{"waits for a step", func(o *Options) { o.Stepless = false }, "", "stop"},
	}
	for _, c := range cases {
		t.Run(c.name, func(t *testing.T) {
			o := decisionFake(t, c.fault)
			if c.opts != nil {
				c.opts(&o)
			}
			for _, f := range Verify(context.Background(), o).Failed() {
				if f.Check == c.check {
					return
				}
			}
			t.Fatalf("not caught by %q", c.check)
		})
	}
}

// The dataset option carries the canary, so a pack that prints its training text is still caught.
func TestTheDatasetOptionKeepsThePrivacyCheck(t *testing.T) {
	for _, f := range Verify(context.Background(), decisionFake(t, "leaks_prompt")).Failed() {
		if f.Check == "train: privacy" {
			return
		}
	}
	t.Fatal("a pack printing its own dataset was not caught")
}

// A GPU build on a machine with no GPU passes only by ending train with no_gpu, by name: not by training (it would
// not be the build it says), and not by dying (a crash is what this check exists to catch).
func TestAGPUBuildWithNoGPUMustSaySo(t *testing.T) {
	// check names the finding that must catch a bad case: a self-test that passes, or fails for another reason, is
	// caught there; a train that trains or dies is caught by "train without a GPU".
	cases := []struct {
		fault, check string
		ok           bool
	}{
		{"no_gpu", "", true},
		{"", "selftest", false},
		{"no_gpu_train_only", "selftest", false},
		{"always_fails", "selftest", false},
		{"no_final", "train without a GPU", false},
	}
	for _, c := range cases {
		t.Run("fault="+c.fault, func(t *testing.T) {
			o := fake(t, "train", c.fault)
			o.ExpectNoGPU = true
			r := Verify(context.Background(), o)
			failed := r.Failed()
			if c.ok && len(failed) > 0 {
				t.Fatalf("failed: %+v", failed)
			}
			if !c.ok && !slices.ContainsFunc(failed, func(f Finding) bool { return strings.HasPrefix(f.Check, c.check) }) {
				t.Fatalf("not caught: %+v", r)
			}
		})
	}
}

// TestPack checks a real pack. See the package comment.
func TestPack(t *testing.T) {
	cmdJSON, baseJSON := os.Getenv("LIGAX_PACK"), os.Getenv("LIGAX_PACK_BASE")
	if cmdJSON == "" {
		t.Skip("set LIGAX_PACK and LIGAX_PACK_BASE to check a real pack")
	}
	var o Options
	if err := json.Unmarshal([]byte(cmdJSON), &o.Pack.Command); err != nil {
		t.Fatalf("LIGAX_PACK is a JSON array: %v", err)
	}
	// A trainer that is not a chat LoRA: its method, its own dataset file (CanaryPlaceholder in it is replaced by
	// the canary), and for one that uses no base, base null and train_up_to_b null allowed (Options.BaseFree); a
	// trainer with no steps (one LightGBM fit) is stopped at its first training progress (Options.Stepless).
	o.Method, o.Dataset = os.Getenv("LIGAX_PACK_METHOD"), os.Getenv("LIGAX_PACK_DATASET")
	o.BaseFree, o.Stepless = os.Getenv("LIGAX_PACK_BASE_FREE") == "1", os.Getenv("LIGAX_PACK_STEPLESS") == "1"
	// The base may be left out only for a base-free check: anything else needs a base to train or serve.
	if baseJSON != "" || !o.BaseFree {
		if err := json.Unmarshal([]byte(baseJSON), &o.Base); err != nil {
			t.Fatalf("LIGAX_PACK_BASE: %v", err)
		}
	}
	// On a runner with no GPU a trainer's self-test fails honestly (no_gpu); say so, never by default.
	o.AllowSelftestFailure = os.Getenv("LIGAX_PACK_ALLOW_SELFTEST_FAILURE") == "1"
	o.Socket = os.Getenv("LIGAX_PACK_SOCKET") // a server that answers on a Unix socket (serve-vllm)
	// A GPU build of a trainer on a runner with no GPU: train must end no_gpu by name (see Options.ExpectNoGPU).
	if os.Getenv("LIGAX_PACK_EXPECT_NO_GPU") == "1" {
		o.ExpectNoGPU, o.AllowSelftestFailure = true, true
	}
	if s := os.Getenv("LIGAX_PACK_SETTINGS"); s != "" {
		_ = json.Unmarshal([]byte(s), &o.Settings)
	}
	// A real pack gets the safe environment, plus what LIGAX_PACK_ENV adds (a JSON array of
	// NAME=value, for example HF_HOME): never the whole environment of whoever runs the test.
	o.Pack.Env = engine.SafeEnv()
	if s := os.Getenv("LIGAX_PACK_ENV"); s != "" {
		var extra []string
		if err := json.Unmarshal([]byte(s), &extra); err != nil {
			t.Fatalf("LIGAX_PACK_ENV is a JSON array: %v", err)
		}
		o.Pack.Env = append(o.Pack.Env, extra...)
	}
	for _, f := range Verify(context.Background(), o) {
		if f.OK {
			t.Logf("pass  %s", f.Check)
		} else {
			t.Errorf("FAIL  %s: %s", f.Check, strings.TrimSpace(f.Detail))
		}
	}
}

// ── the runner itself ────────────────────────────────────────────────────────────────────────

func trainReq(t *testing.T) map[string]any {
	out := t.TempDir()
	data := filepath.Join(out, "d.jsonl")
	_ = os.WriteFile(data, []byte(`{"messages":[]}`+"\n"), 0o644)
	return map[string]any{"v": 1, "settings": map[string]any{}, "dataset_path": data, "output_dir": out}
}

func TestUnreadEventsDoNotHoldTheRun(t *testing.T) {
	o := fake(t, "train", "floods")
	r, err := o.Pack.Start(context.Background(), "train", trainReq(t))
	if err != nil {
		t.Fatal(err)
	}
	done := make(chan engine.Event)
	go func() { done <- r.Final() }() // nobody reads Events
	select {
	case f := <-done:
		if f.T != engine.EvResult {
			t.Fatalf("final = %+v", f)
		}
	case <-time.After(20 * time.Second):
		t.Fatal("the run waited for a reader")
	}
	r.Discard()
}

func TestAChildDoesNotHoldTheRunAndDiesWithIt(t *testing.T) {
	if runtime.GOOS == "windows" {
		t.Skip("Windows packs run in a Job Object from M3")
	}
	o := fake(t, "train", "leaves_child")
	req := trainReq(t)
	r, err := o.Pack.Start(context.Background(), "train", req)
	if err != nil {
		t.Fatal(err)
	}
	r.Discard()
	done := make(chan engine.Event)
	go func() { done <- r.Final() }()
	select {
	case f := <-done:
		if f.T != engine.EvResult {
			t.Fatalf("a clean finish ended as %+v", f)
		}
	case <-time.After(10 * time.Second):
		t.Fatal("a child holding standard output kept the run open")
	}
	b, err := os.ReadFile(filepath.Join(req["output_dir"].(string), "child.pid"))
	if err != nil {
		t.Fatal(err)
	}
	pid, _ := strconv.Atoi(strings.TrimSpace(string(b)))
	time.Sleep(200 * time.Millisecond)
	if err := exec.Command("kill", "-0", strconv.Itoa(pid)).Run(); err == nil {
		t.Fatal("the child outlived its pack")
	}
}

func TestPacksGetOnlyTheSafeEnvironment(t *testing.T) {
	t.Setenv("LIGAX_SECRET_FOR_TEST", "x")
	for _, kv := range engine.SafeEnv() {
		if strings.HasPrefix(kv, "LIGAX_SECRET_FOR_TEST=") {
			t.Fatal("a secret reached the pack's environment")
		}
	}
}
