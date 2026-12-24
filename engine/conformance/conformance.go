// Package conformance checks an engine pack against engine/SPEC.md. Every pack must pass it before it
// ships: ligax-node's own (train-torch, serve-vllm) and lane 2's (train-mlx, serve-llamacpp).
//
// Run it on a real pack:
//
//	LIGAX_PACK='["python3","-m","train_mlx"]' \
//	LIGAX_PACK_BASE='{"repo_id":"Qwen/Qwen3-0.6B","revision":"…","path":"/models/qwen3-0.6b","params_b":0.6}' \
//	go test ./engine/conformance -run TestPack -v -timeout 60m
//
// A trainer that is not a chat LoRA (train-decision) names its method, its own dataset and, for a trainer that
// uses no base, LIGAX_PACK_BASE_FREE=1; see TestPack for every variable.
package conformance

import (
	"bufio"
	"bytes"
	"context"
	"crypto/rand"
	"encoding/hex"
	"encoding/json"
	"fmt"
	"net"
	"net/http"
	"net/url"
	"os"
	"path/filepath"
	"strings"
	"sync"
	"time"

	"github.com/ligaxai/ligax-node/engine"
)

// Base is the base model the checks train or serve.
type Base struct {
	RepoID   string  `json:"repo_id"`
	Revision string  `json:"revision"`
	Path     string  `json:"path"`
	ParamsB  float64 `json:"params_b"`
}

// Options says which pack to check and with what.
type Options struct {
	Pack engine.Pack
	Base Base
	// Settings is a training run's settings; a small run keeps the check short.
	Settings map[string]any
	// Timeout bounds each verb. Default 30 minutes.
	Timeout time.Duration
	// StopWithin is how fast a stop must end the pack. Default engine.StopGrace.
	StopWithin time.Duration
	// Port is where a server pack is asked to listen. Default: a free one.
	Port int
	// Socket, when set, is the Unix socket a server pack answers on instead of a port: how a container pack
	// with no network serves on Linux (serve-vllm).
	Socket string
	// MemoryCap is memory_cap_bytes in every request. Default 8 GiB.
	MemoryCap int64
	// AllowSelftestFailure passes an honest failed self-test (a machine with no GPU). Off by
	// default: a pack that always says "failed" must not pass.
	AllowSelftestFailure bool
	// ExpectNoGPU checks a GPU build of a trainer on a machine with no GPU (a CI runner): train must end with no_gpu
	// by name, never crash; stop and resume are skipped, since nothing trains. Implies AllowSelftestFailure.
	ExpectNoGPU bool
	// WorkDir holds datasets and outputs. Default a new temporary folder.
	WorkDir string
	// Method is the training method every train request names. Default "lora".
	Method string
	// Dataset, when set, is a file of the trainer's own data, sent in place of the suite's chat dataset (a
	// decision trainer reads one train bundle, not chat lines). It is copied into WorkDir with every
	// CanaryPlaceholder in it replaced by the run's canary, so the privacy checks still look for training text: a
	// dataset without the placeholder leaves them nothing to find.
	Dataset string
	// BaseFree says Method uses no base (LightGBM in train-decision): train requests send "base": null, as the
	// program does for a train.start whose base is null, and a self-test that proved train may give
	// train_up_to_b null, since a pack that proved only base-free trainers trained no base. A number there is
	// still checked against Base. Base may then be empty: the self-test is sent no bases.
	BaseFree bool
	// Stepless says Method trains in one fit with no steps to report (LightGBM): the stop check stops it at its
	// first training progress instead of after a finished step. Rule 4's "after a step" is about having
	// something to checkpoint, and a trainer with no steps has none (it must not be resumable).
	Stepless bool
}

// CanaryPlaceholder is the text in Options.Dataset that is replaced by the run's canary.
const CanaryPlaceholder = "${LIGAX_CANARY}"

// Finding is one check's outcome.
type Finding struct {
	Check  string
	OK     bool
	Detail string
}

// Report is every check that ran.
type Report []Finding

// Failed lists the checks that did not pass.
func (r Report) Failed() []Finding {
	var out []Finding
	for _, f := range r {
		if !f.OK {
			out = append(out, f)
		}
	}
	return out
}

type checker struct {
	o      Options
	r      Report
	canary string
}

func freePort() int {
	l, err := net.Listen("tcp", "127.0.0.1:0")
	if err != nil {
		return 39411
	}
	defer l.Close()
	return l.Addr().(*net.TCPAddr).Port
}

func (c *checker) maxParams() float64 { return c.o.Base.ParamsB }

func (c *checker) method() string {
	if c.o.Method != "" {
		return c.o.Method
	}
	return "lora"
}

// base is what a train request sends as its base: null for a base-free method.
func (c *checker) base() any {
	if c.o.BaseFree {
		return nil
	}
	return c.o.Base
}

func (c *checker) pass(check string) { c.r = append(c.r, Finding{Check: check, OK: true}) }

func (c *checker) fail(check, format string, a ...any) {
	c.r = append(c.r, Finding{Check: check, Detail: fmt.Sprintf(format, a...)})
}

// Verify runs every check that applies to the pack's kind and returns what it found.
func Verify(ctx context.Context, o Options) Report {
	if o.Timeout <= 0 {
		o.Timeout = 30 * time.Minute
	}
	if o.StopWithin <= 0 {
		o.StopWithin = engine.StopGrace
	}
	if o.Port == 0 {
		o.Port = freePort()
	}
	if o.MemoryCap == 0 {
		o.MemoryCap = 8 << 30
	}
	if o.ExpectNoGPU {
		o.AllowSelftestFailure = true
	}
	if o.WorkDir == "" {
		o.WorkDir, _ = os.MkdirTemp("", "ligax-conformance-")
	}
	b := make([]byte, 8)
	_, _ = rand.Read(b)
	c := &checker{o: o, canary: "LIGAX-CANARY-" + hex.EncodeToString(b)}

	d, ok := c.describe(ctx)
	if !ok {
		return c.r
	}
	c.selftest(ctx, d)
	switch d.Kind {
	case engine.KindTrain:
		dataset := c.dataset()
		if o.ExpectNoGPU {
			c.trainNoGPU(ctx, dataset)
			c.unknownSetting(ctx, dataset)
			c.pass("stop and resume: skipped, no GPU (expected)")
			if len(d.Builds) > 0 {
				c.pass("merge: skipped, no GPU (expected)")
			}
			break
		}
		adapter := c.train(ctx, d, dataset)
		c.unknownSetting(ctx, dataset)
		c.stopAndResume(ctx, d, dataset)
		c.merge(ctx, d, adapter)
	case engine.KindServe:
		c.serve(ctx)
	}
	return c.r
}

type finished struct {
	events []engine.Event
	final  engine.Event
	log    string
	took   time.Duration
	leaked bool
	broke  []string
}

// leakWatch finds the canary anywhere in a stream, even split across two writes.
type leakWatch struct {
	mu     sync.Mutex
	canary []byte
	carry  map[string][]byte
	found  bool
}

func (w *leakWatch) see(stream string, b []byte) {
	w.mu.Lock()
	defer w.mu.Unlock()
	buf := append(append([]byte(nil), w.carry[stream]...), b...)
	if stream == "stdout" {
		buf = append(buf, '\n') // stdout comes in whole lines
	}
	if bytes.Contains(buf, w.canary) {
		w.found = true
	}
	keep := len(w.canary) - 1
	if len(buf) < keep {
		keep = len(buf)
	}
	w.carry[stream] = append([]byte(nil), buf[len(buf)-keep:]...)
}

// run starts a verb, optionally calls during(run, event) on each event, and waits for the end.
func (c *checker) run(ctx context.Context, verb string, req any, during func(*engine.Run, engine.Event)) (finished, error) {
	ctx, cancel := context.WithTimeout(ctx, c.o.Timeout)
	defer cancel()
	start := time.Now()
	watch := &leakWatch{canary: []byte(c.canary), carry: map[string][]byte{}}
	pack := c.o.Pack
	pack.Watch = watch.see
	r, err := pack.Start(ctx, verb, req)
	if err != nil {
		return finished{}, err
	}
	var f finished
	for e := range r.Events() {
		f.events = append(f.events, e)
		if during != nil {
			during(r, e)
		}
	}
	f.final, f.log, f.took, f.broke = r.Final(), r.Log(), time.Since(start), r.Broke()
	watch.mu.Lock()
	f.leaked = watch.found
	watch.mu.Unlock()
	return f, nil
}

// rules checks the event stream against SPEC rules 2 and 3, and that the canary never appears.
func (c *checker) rules(check string, f finished) bool {
	if f.leaked {
		c.fail(check+": privacy", "the pack's output or log holds training or chat text")
		return false
	}
	if len(f.broke) > 0 {
		c.fail(check+": final event", "%s", strings.Join(f.broke, "; "))
		return false
	}
	last := -1.0
	for _, e := range f.events {
		if e.Progress != nil {
			if *e.Progress < 0 || *e.Progress > 100 || *e.Progress < last {
				c.fail(check+": progress", "progress went from %v to %v", last, *e.Progress)
				return false
			}
			last = *e.Progress
		}
	}
	if f.final.T == engine.EvError && f.final.Code == engine.CodeCrashed {
		c.fail(check+": final event", "the pack %s; log: %s", f.final.Message, lastLine(f.log))
		return false
	}
	if f.final.T == engine.EvError && !engine.ErrorCodes[f.final.Code] {
		c.fail(check+": error code", "unknown error code %q", f.final.Code)
		return false
	}
	return true
}

func (c *checker) describe(ctx context.Context) (engine.Describe, bool) {
	var d engine.Describe
	// An unknown request field must be ignored (SPEC rule 1).
	f, err := c.run(ctx, "describe", map[string]any{"v": 1, "a_field_from_the_future": true}, nil)
	if err != nil {
		c.fail("describe", "could not start: %v", err)
		return d, false
	}
	if len(f.events) == 0 || f.events[0].T != engine.EvDescribe || f.events[0].Decode(&d) != nil {
		c.fail("describe", "no describe event (final: %s %s)", f.final.T, f.final.Code)
		return d, false
	}
	switch {
	case d.Name == "" || d.Version == "":
		c.fail("describe", "name and version are required")
	case d.Kind != engine.KindTrain && d.Kind != engine.KindServe:
		c.fail("describe", "kind %q is not train or serve", d.Kind)
	case len(d.AdapterFormats) == 0:
		c.fail("describe", "no adapter formats")
	default:
		for _, k := range d.Builds {
			if !engine.BuildKinds[k] || d.Kind != engine.KindTrain {
				c.fail("describe", "builds names %q: only a trainer builds, and only merged or compact", k)
				return d, false
			}
		}
		for _, fm := range d.AdapterFormats {
			if !engine.AdapterFormats[fm] {
				c.fail("describe", "adapter format %q is not in SPEC", fm)
				return d, false
			}
		}
		c.pass("describe")
		return d, true
	}
	return d, false
}

func (c *checker) selftest(ctx context.Context, d engine.Describe) {
	bases := []Base{c.o.Base}
	if c.o.BaseFree && c.o.Base.RepoID == "" {
		bases = []Base{} // a base-free trainer checked with no base at all
	}
	req := map[string]any{"v": 1, "bases": bases, "agent_message_tokens": 3000,
		"memory_cap_bytes": c.o.MemoryCap}
	if c.o.Socket != "" && d.Kind == engine.KindServe {
		req["socket"] = c.o.Socket // where it answers while it measures
	}
	f, err := c.run(ctx, "selftest", req, nil)
	if err != nil {
		c.fail("selftest", "could not start: %v", err)
		return
	}
	if !c.rules("selftest", f) {
		return
	}
	if f.final.T == engine.EvError {
		if f.final.Code != "selftest_failed" || !engine.SelftestReasons[f.final.Reason] || len(f.final.Detail) > 200 {
			c.fail("selftest", "a failed self-test needs code selftest_failed, a known reason and detail up to 200 characters")
			return
		}
		if !c.o.AllowSelftestFailure {
			c.fail("selftest", "the self-test failed (%s); set AllowSelftestFailure only on a machine that cannot pass", f.final.Reason)
			return
		}
		// With no GPU, the self-test must say so by name: the program stops placing work on a machine whose self-test
		// failed, and a reason like low_disk would send the operator looking in the wrong place.
		if c.o.ExpectNoGPU && f.final.Reason != "no_gpu" && f.final.Reason != "driver_too_old" {
			c.fail("selftest", "a GPU build with no GPU to use must fail its self-test with no_gpu or driver_too_old, got %s", f.final.Reason)
			return
		}
		c.pass("selftest (failed honestly: " + f.final.Reason + ")")
		return
	}
	if c.o.ExpectNoGPU {
		// A self-test that passes with no GPU would let the program place training here that can only fail.
		c.fail("selftest", "a GPU build with no GPU to use must fail its self-test with no_gpu, not pass")
		return
	}
	var res engine.SelftestResult
	if f.final.Decode(&res) != nil {
		c.fail("selftest", "result is not readable")
		return
	}
	proved := map[string]bool{}
	for _, p := range res.Proved {
		proved[p] = true
	}
	over := func(v *float64) bool { return v != nil && *v > c.maxParams()+1e-9 }
	switch {
	case d.Kind == engine.KindTrain && (!proved["train"] || proved["run"]):
		c.fail("selftest", "a trainer proves train, and only train")
	case d.Kind == engine.KindServe && (!proved["run"] || proved["train"]):
		c.fail("selftest", "a server proves run, and only run")
	case len(proved) != len(res.Proved) || len(proved) > 2 || (len(proved) == 2 && !(proved["run"] && proved["train"])):
		c.fail("selftest", "proved holds something other than run and train, or a repeat")
	case !proved["train"] && res.TrainUpToB != nil:
		c.fail("selftest", "train_up_to_b is set but train was not proved")
	case !proved["run"] && (res.RunUpToB != nil || res.FirstWordMS != nil):
		c.fail("selftest", "run_up_to_b or first_word_ms is set but run was not proved")
	case proved["train"] && !c.o.BaseFree && (res.TrainUpToB == nil || *res.TrainUpToB <= 0):
		c.fail("selftest", "proved train but train_up_to_b is empty")
	case proved["train"] && c.o.BaseFree && res.TrainUpToB != nil && *res.TrainUpToB <= 0:
		// null: only base-free trainers were proved. A number is a base it trained, so it must be one.
		c.fail("selftest", "train_up_to_b must be null or a base size over 0")
	case proved["run"] && (res.RunUpToB == nil || *res.RunUpToB <= 0):
		c.fail("selftest", "proved run but run_up_to_b is empty")
	case proved["run"] && (res.FirstWordMS == nil || *res.FirstWordMS <= 0):
		c.fail("selftest", "proved run but first_word_ms was not measured")
	case over(res.TrainUpToB) || over(res.RunUpToB):
		c.fail("selftest", "claims a larger base than the %.1fB it was given: proved, never guessed", c.maxParams())
	default:
		c.pass("selftest")
	}
}

func (c *checker) dataset() string {
	dir := filepath.Join(c.o.WorkDir, "data")
	_ = os.MkdirAll(dir, 0o755)
	if c.o.Dataset != "" {
		raw, err := os.ReadFile(c.o.Dataset)
		if err != nil {
			c.fail("dataset", "could not read %s: %v", c.o.Dataset, err)
			return c.o.Dataset // the train checks then fail on the pack's own refusal
		}
		p := filepath.Join(dir, filepath.Base(c.o.Dataset))
		_ = os.WriteFile(p, bytes.ReplaceAll(raw, []byte(CanaryPlaceholder), []byte(c.canary)), 0o644)
		return p
	}
	var b strings.Builder
	for i := 0; i < 16; i++ {
		row := map[string]any{"messages": []map[string]string{
			{"role": "user", "content": fmt.Sprintf("Question %d about %s?", i, c.canary)},
			{"role": "assistant", "content": fmt.Sprintf("Answer %d.", i)},
		}}
		j, _ := json.Marshal(row)
		b.Write(j)
		b.WriteByte('\n')
	}
	p := filepath.Join(dir, "train.jsonl")
	_ = os.WriteFile(p, []byte(b.String()), 0o644)
	return p
}

func (c *checker) trainReq(dataset, out string, settings map[string]any, resume any) map[string]any {
	_ = os.MkdirAll(out, 0o755)
	if settings == nil {
		settings = c.o.Settings
	}
	if settings == nil {
		settings = map[string]any{}
	}
	return map[string]any{"v": 1, "job_id": "conformance", "attempt": 1, "base": c.base(), "method": c.method(),
		"settings": settings, "dataset_path": dataset, "held_out_path": nil, "output_dir": out,
		"resume_from": resume, "memory_cap_bytes": c.o.MemoryCap, "a_field_from_the_future": true}
}

// train runs one training and returns the adapter it wrote, for the merge check (nil when it failed).
func (c *checker) train(ctx context.Context, d engine.Describe, dataset string) *engine.Adapter {
	f, err := c.run(ctx, "train", c.trainReq(dataset, filepath.Join(c.o.WorkDir, "out-train"), nil, nil), nil)
	if err != nil {
		c.fail("train", "could not start: %v", err)
		return nil
	}
	if !c.rules("train", f) {
		return nil
	}
	if f.final.T != engine.EvResult {
		c.fail("train", "ended with %s %s: %s", f.final.T, f.final.Code, f.final.Message)
		return nil
	}
	var res struct {
		Adapter engine.Adapter `json:"adapter"`
	}
	if f.final.Decode(&res) != nil || !contains(d.AdapterFormats, res.Adapter.Format) {
		c.fail("train", "the adapter's format is missing or not one describe named")
		return nil
	}
	for _, name := range res.Adapter.Files {
		if _, err := os.Stat(filepath.Join(res.Adapter.Dir, name)); err != nil {
			c.fail("train", "adapter file %s is missing", name)
			return nil
		}
	}
	if len(res.Adapter.Files) == 0 {
		c.fail("train", "the adapter lists no files")
		return nil
	}
	c.pass("train")
	return &res.Adapter
}

// mergeReq is a merge of the trained adapter into the check's base.
func (c *checker) mergeReq(kind string, adapter *engine.Adapter, out string) map[string]any {
	_ = os.MkdirAll(out, 0o755)
	return map[string]any{"v": 1, "job_id": "conformance.build-" + kind, "attempt": 1, "kind": kind, "base": c.o.Base,
		"adapter": map[string]any{"format": adapter.Format, "dir": adapter.Dir}, "output_dir": out,
		"memory_cap_bytes": c.o.MemoryCap, "a_field_from_the_future": true}
}

// buildFile is a file a build may store (internal/runs buildName): weights, config, tokenizer, or one GGUF.
func buildFile(kind, name string) bool {
	ok := name != "" && !strings.ContainsAny(name, `/\`) && !strings.HasPrefix(name, ".")
	ext := filepath.Ext(name)
	if kind == "compact" {
		return ok && ext == ".gguf"
	}
	return ok && (ext == ".safetensors" || ext == ".json" || ext == ".txt" || ext == ".model" || ext == ".jinja")
}

// merge checks a trainer's merge verb (the retire-old-worker lane's M3) for each kind describe lists: one final
// event, the output format the kind makes, every named file present, plain and of a kind a build may store, and
// at least one weights file. A kind it does not list, and one that does not exist, must be refused by name.
func (c *checker) merge(ctx context.Context, d engine.Describe, adapter *engine.Adapter) {
	if len(d.Builds) == 0 {
		return // no merge verb: nothing to check
	}
	if adapter == nil {
		c.fail("merge", "no trained adapter to merge (train failed)")
		return
	}
	for _, kind := range d.Builds {
		check := "merge " + kind
		f, err := c.run(ctx, "merge", c.mergeReq(kind, adapter, filepath.Join(c.o.WorkDir, "out-merge-"+kind)), nil)
		if err != nil {
			c.fail(check, "could not start: %v", err)
			continue
		}
		if !c.rules(check, f) {
			continue
		}
		var res struct {
			Output engine.Adapter `json:"output"`
		}
		if f.final.T != engine.EvResult || f.final.Decode(&res) != nil {
			c.fail(check, "ended with %s %s: %s", f.final.T, f.final.Code, f.final.Message)
			continue
		}
		if res.Output.Format != engine.BuildOutput[kind] || len(res.Output.Files) == 0 {
			c.fail(check, "the output's format must be %s, with its files listed", engine.BuildOutput[kind])
			continue
		}
		weights, bad := false, ""
		for _, name := range res.Output.Files {
			fi, err := os.Lstat(filepath.Join(res.Output.Dir, name))
			switch {
			case !buildFile(kind, name):
				bad = name + " is not a file a build may store"
			case err != nil || !fi.Mode().IsRegular():
				bad = name + " is missing or not a plain file"
			}
			weights = weights || strings.HasSuffix(name, ".safetensors") || strings.HasSuffix(name, ".gguf")
		}
		if bad == "" && !weights {
			bad = "no weights file"
		}
		if bad != "" {
			c.fail(check, "%s", bad)
			continue
		}
		c.pass(check)
	}
	want := engine.CodeBadInput
	kind := "a_kind_nobody_knows"
	if !contains(d.Builds, "compact") {
		kind, want = "compact", "unsupported_kind" // listed nowhere here: refused by name, before any work
	}
	f, err := c.run(ctx, "merge", c.mergeReq(kind, adapter, filepath.Join(c.o.WorkDir, "out-merge-refused")), nil)
	switch {
	case err != nil:
		c.fail("merge refused", "could not start: %v", err)
	case !c.rules("merge refused", f):
	case f.final.T != engine.EvError || f.final.Code != want:
		c.fail("merge refused", "a merge of %s must end with %s, got %s %s", kind, want, f.final.T, f.final.Code)
	default:
		c.pass("merge refused")
	}
}

// trainNoGPU: with no GPU to use, a GPU build's train ends with no_gpu, keeping every rule on the way.
func (c *checker) trainNoGPU(ctx context.Context, dataset string) {
	f, err := c.run(ctx, "train", c.trainReq(dataset, filepath.Join(c.o.WorkDir, "out-train"), nil, nil), nil)
	if err != nil {
		c.fail("train without a GPU", "could not start: %v", err)
		return
	}
	if !c.rules("train without a GPU", f) {
		return
	}
	if f.final.T != engine.EvError || f.final.Code != engine.CodeNoGPU {
		c.fail("train without a GPU", "must end with error no_gpu, got %s %s: %s", f.final.T, f.final.Code, f.final.Message)
		return
	}
	c.pass("train without a GPU")
}

func (c *checker) unknownSetting(ctx context.Context, dataset string) {
	s := map[string]any{"a_setting_nobody_knows": 1}
	for k, v := range c.o.Settings {
		s[k] = v
	}
	f, err := c.run(ctx, "train", c.trainReq(dataset, filepath.Join(c.o.WorkDir, "out-unknown"), s, nil), nil)
	if err != nil {
		c.fail("unknown setting refused", "could not start: %v", err)
		return
	}
	if !c.rules("unknown setting refused", f) {
		return
	}
	if f.final.T != engine.EvError || f.final.Code != engine.CodeBadInput {
		c.fail("unknown setting refused", "a setting the trainer does not know must end with bad_request, got %s %s", f.final.T, f.final.Code)
		return
	}
	c.pass("unknown setting refused")
}

func (c *checker) stopAndResume(ctx context.Context, d engine.Describe, dataset string) {
	var stoppedAt time.Time
	f, err := c.run(ctx, "train", c.trainReq(dataset, filepath.Join(c.o.WorkDir, "out-stop"), nil, nil),
		func(r *engine.Run, e engine.Event) {
			// After a finished step: before the first one a trainer has nothing to checkpoint (SPEC rule 4). A
			// stepless trainer has no step to wait for, and nothing to checkpoint at all.
			if stoppedAt.IsZero() && e.T == engine.EvProgress && e.State == "training" && (e.Step != nil || c.o.Stepless) {
				stoppedAt = time.Now()
				r.Stop()
			}
		})
	ended := time.Now()
	if err != nil {
		c.fail("stop", "could not start: %v", err)
		return
	}
	if stoppedAt.IsZero() {
		c.fail("stop", "no training step to stop after")
		return
	}
	// Killed once its grace ran out: it ignored the stop, which is this rule, not a crash. Read before
	// the general rules, or a slow machine reports the same fault as a crash (`stop: final event`).
	if f.final.T == engine.EvError && f.final.Code == engine.CodeCrashed && ended.Sub(stoppedAt) >= c.o.StopWithin {
		c.fail("stop", "did not stop within %s: it had to be killed", c.o.StopWithin)
		return
	}
	if !c.rules("stop", f) {
		return
	}
	took := ended.Sub(stoppedAt)
	if f.final.T != engine.EvError || f.final.Code != engine.CodeStopped {
		c.fail("stop", "a stop must end with error stopped, got %s %s", f.final.T, f.final.Code)
		return
	}
	if took > c.o.StopWithin {
		c.fail("stop", "took %s to stop, more than %s", took, c.o.StopWithin)
		return
	}
	c.pass("stop")
	if !d.Resumable {
		return
	}
	if c.o.Stepless {
		c.fail("resume", "a stepless trainer has no step to resume from: describe must say resumable false")
		return
	}
	var ck struct {
		Dir  string `json:"dir"`
		Step int    `json:"step"`
	}
	for _, e := range f.events {
		if e.T == engine.EvCheckpoint {
			_ = e.Decode(&ck)
		}
	}
	if ck.Dir == "" {
		c.fail("resume", "a resumable trainer must report a checkpoint when stopped")
		return
	}
	g, err := c.run(ctx, "train", c.trainReq(dataset, filepath.Join(c.o.WorkDir, "out-stop"), nil, ck.Dir), nil)
	if err != nil || g.final.T != engine.EvResult {
		c.fail("resume", "resuming did not finish: %s %s", g.final.T, g.final.Code)
		return
	}
	if !c.rules("resume", g) {
		return
	}
	for _, e := range g.events {
		if e.Step != nil && e.T == engine.EvProgress && e.State == "training" {
			if *e.Step <= ck.Step {
				c.fail("resume", "resumed at step %d, the checkpoint was step %d", *e.Step, ck.Step)
				return
			}
			break
		}
	}
	c.pass("resume")
}

func (c *checker) serve(ctx context.Context) {
	ready := make(chan int, 1)
	var chatErr error
	done := make(chan finished, 1)
	go func() {
		req := map[string]any{"v": 1, "base": c.o.Base, "adapters": []any{}, "port": c.o.Port,
			"memory_cap_bytes": c.o.MemoryCap}
		if c.o.Socket != "" {
			delete(req, "port")
			req["socket"] = c.o.Socket
		}
		f, err := c.run(ctx, "serve", req,
			func(r *engine.Run, e engine.Event) {
				if e.T != engine.EvReady {
					return
				}
				select {
				case ready <- e.Port:
				default:
					return // ready twice: the first one counts
				}
				cctx, cancel := context.WithTimeout(ctx, 2*time.Minute)
				chatErr = c.chat(cctx, e.Port)
				cancel()
				r.Stop()
			})
		if err != nil {
			c.fail("serve", "could not start: %v", err)
		}
		done <- f
	}()
	f := <-done
	select {
	case <-ready:
	default:
		c.fail("serve", "never said ready (final: %s %s)", f.final.T, f.final.Code)
		return
	}
	if !c.rules("serve", f) {
		return
	}
	if chatErr != nil {
		c.fail("serve: chat", "%v", chatErr)
		return
	}
	c.pass("serve")
}

func (c *checker) chat(ctx context.Context, port int) error {
	// With a tool, as agents chat: a server that cannot read tool calls refuses such a chat (vLLM: 400).
	body, _ := json.Marshal(map[string]any{"model": c.o.Base.RepoID, "stream": true, "max_tokens": 8,
		"messages": []map[string]string{{"role": "user", "content": "Say hi. " + c.canary}},
		"tools": []any{map[string]any{"type": "function", "function": map[string]any{
			"name": "lookup", "description": "Looks a word up.",
			"parameters": map[string]any{"type": "object", "properties": map[string]any{"word": map[string]string{"type": "string"}}},
		}}}})
	u := url.URL{Scheme: "http", Host: fmt.Sprintf("127.0.0.1:%d", port), Path: "/v1/chat/completions"}
	client := http.DefaultClient
	if c.o.Socket != "" {
		u.Host = "model"
		client = &http.Client{Transport: &http.Transport{DialContext: func(ctx context.Context, _, _ string) (net.Conn, error) {
			var d net.Dialer
			return d.DialContext(ctx, "unix", c.o.Socket)
		}}}
	}
	req, _ := http.NewRequestWithContext(ctx, http.MethodPost, u.String(), bytes.NewReader(body))
	req.Header.Set("Content-Type", "application/json")
	res, err := client.Do(req)
	if err != nil {
		return err
	}
	defer res.Body.Close()
	if res.StatusCode != http.StatusOK {
		return fmt.Errorf("chat answered %d", res.StatusCode)
	}
	sc := bufio.NewScanner(res.Body)
	for sc.Scan() {
		if strings.HasPrefix(sc.Text(), "data:") {
			return nil
		}
	}
	return fmt.Errorf("the chat streamed nothing")
}

func contains(list []string, s string) bool {
	for _, x := range list {
		if x == s {
			return true
		}
	}
	return false
}

func lastLine(s string) string {
	s = strings.TrimSpace(s)
	if i := strings.LastIndexByte(s, '\n'); i >= 0 {
		s = s[i+1:]
	}
	if len(s) > 200 {
		s = s[:200]
	}
	return s
}
