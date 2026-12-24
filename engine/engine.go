// Package engine runs engine packs: the separate processes that train or serve models (SPEC.md).
// The program never links a trainer or a model server in. It starts the pack, sends one request line,
// reads JSON-line events, and can stop it with a control line on every system.
package engine

import (
	"bufio"
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"os"
	"os/exec"
	"sync"
	"time"
)

// StopGrace is how long a pack has to stop before it is killed (SPEC rule 4).
const StopGrace = 30 * time.Second

// Kinds, verbs, event types, adapter formats and error codes from SPEC.md.
const (
	KindTrain = "train"
	KindServe = "serve"

	EvDescribe   = "describe"
	EvProgress   = "progress"
	EvMetric     = "metric"
	EvCheckpoint = "checkpoint"
	EvReady      = "ready"
	EvResult     = "result"
	EvError      = "error"
	// EvEnd is the program's own: describe or serve ended cleanly, which has no final event of its own.
	EvEnd = "end"

	FormatPEFT   = "peft-safetensors"
	FormatMLX    = "mlx-lora"
	FormatGGUF   = "gguf-lora"
	CodeStopped  = "stopped"
	CodeCrashed  = "crashed"
	CodeBadInput = "bad_request"
	CodeNoGPU    = "no_gpu"
)

// The decision trainers' results (train-decision, a LigaX pool pack): a LoRA adapter of a Strands Decider
// checkpoint, and a LightGBM model that uses no base. Formats a pack may write, not ones a server loads:
// decision serving is off, so neither has a serve engine (internal/runs serveEngine), and adapter.load and
// build.start refuse both (protocol.AdapterFiles).
const (
	FormatDecisionGemmaLoRA = "decision-gemma-lora"
	FormatDecisionLightGBM  = "decision-lightgbm"
)

// AdapterFormats are the names a pack may use.
var AdapterFormats = map[string]bool{FormatPEFT: true, FormatMLX: true, FormatGGUF: true,
	FormatDecisionGemmaLoRA: true, FormatDecisionLightGBM: true}

// ErrorCodes a pack may end with. CodeCrashed is the program's own.
var ErrorCodes = map[string]bool{
	"bad_request": true, "base_missing": true, "unsupported_method": true, "out_of_memory": true,
	"stopped": true, "selftest_failed": true, "no_gpu": true, "failed": true,
	// unsupported_kind: a merge of a kind this pack does not make here (compact without llama.cpp).
	"unsupported_kind": true,
}

// SelftestReasons are the fixed reasons a failed self-test may give (Wedge shows a help page for each).
var SelftestReasons = map[string]bool{
	"driver_too_old": true, "no_gpu": true, "low_memory": true, "low_disk": true, "no_network": true, "other": true,
}

// Event is one line a pack wrote. Raw keeps the whole line so callers can read fields this type lacks.
type Event struct {
	V          int             `json:"v"`
	T          string          `json:"t"`
	State      string          `json:"state,omitempty"`
	Progress   *float64        `json:"progress,omitempty"`
	Message    string          `json:"message,omitempty"`
	Step       *int            `json:"step,omitempty"`
	TotalSteps *int            `json:"total_steps,omitempty"`
	Dir        string          `json:"dir,omitempty"`
	Port       int             `json:"port,omitempty"`
	Code       string          `json:"code,omitempty"`
	Reason     string          `json:"reason,omitempty"`
	Detail     string          `json:"detail,omitempty"`
	Raw        json.RawMessage `json:"-"`
}

// Describe is the answer to the describe verb.
type Describe struct {
	Name           string   `json:"name"`
	Kind           string   `json:"kind"`
	Version        string   `json:"version"`
	AdapterFormats []string `json:"adapter_formats"`
	BaseFormats    []string `json:"base_formats,omitempty"` // "hf" or "gguf"; none means "hf"
	Methods        []string `json:"methods"`
	Resumable      bool     `json:"resumable"`
	// Builds are the kinds a trainer's `merge` verb makes here ("merged", "compact"); none: it has no merge verb.
	Builds []string `json:"builds,omitempty"`
}

// BuildKinds are the kinds a `merge` may make, and BuildOutput the output format each one names.
var (
	BuildKinds  = map[string]bool{"merged": true, "compact": true}
	BuildOutput = map[string]string{"merged": "merged-safetensors", "compact": "gguf"}
)

// SelftestResult is a passed self-test's result event.
type SelftestResult struct {
	Proved      []string `json:"proved"`
	TrainUpToB  *float64 `json:"train_up_to_b"`
	RunUpToB    *float64 `json:"run_up_to_b"`
	FirstWordMS *int     `json:"first_word_ms"`
}

// Adapter is what a finished training run wrote.
type Adapter struct {
	Format string   `json:"format"`
	Dir    string   `json:"dir"`
	Files  []string `json:"files"`
}

// Pack is how to start one pack: its command (without the verb) and environment.
type Pack struct {
	Command []string
	// Env is the pack's whole environment. Nil gives it only SafeEnv: a pack is someone else's
	// code, and the program's own environment may hold its tokens.
	Env []string
	Dir string
	// Grace overrides StopGrace (tests only; the program always uses StopGrace).
	Grace time.Duration
	// Watch, when set, sees every line the pack wrote to standard output and every piece of its
	// standard error, as they come (conformance checks all of it for training and chat text).
	Watch func(stream string, b []byte)
	// MemoryLimit, when set, is the most memory the pack and everything it starts may commit together. Windows
	// enforces it on the pack's Job Object (an allocation past it fails); elsewhere it is ignored, and the memory
	// guard and the memory_cap_bytes the trainer is asked to keep to are what hold it.
	MemoryLimit uint64
	// Listener, Windows only, is the 127.0.0.1 socket a serving pack answers on, opened by the program
	// (runs.OpenServePort): the pack inherits it, named in LIGAX_LISTEN_FD, and binds no port of its own
	// (engine/SPEC.md). Start always closes it, so only the pack holds it once started. Set on any other
	// system, Start refuses: a Mac's goes through pack-exec, and a Linux pack is a container.
	Listener *os.File
}

// safeNames are the only variables a pack inherits when Pack.Env is nil.
var safeNames = []string{"PATH", "HOME", "USER", "LANG", "LC_ALL", "TMPDIR", "TMP", "TEMP",
	"SYSTEMROOT", "WINDIR", "COMSPEC", "CUDA_VISIBLE_DEVICES", "LD_LIBRARY_PATH"}

// SafeEnv is the environment a pack gets by default: a few harmless variables from the program's own,
// and Python told to write each line at once, in UTF-8 (SPEC "Running a pack").
func SafeEnv() []string {
	// PYTHONDONTWRITEBYTECODE: a pack is read-only (a native pack's tree is checked file by file before each
	// run, and Windows does not enforce a read-only folder, so a new __pycache__ would make it unpacked again).
	// A pack that runs Python with -I loses all three and passes -B itself (engine/SPEC.md).
	env := []string{"PYTHONUNBUFFERED=1", "PYTHONIOENCODING=utf-8", "PYTHONDONTWRITEBYTECODE=1"}
	for _, n := range safeNames {
		if v, ok := os.LookupEnv(n); ok {
			env = append(env, n+"="+v)
		}
	}
	return env
}

// MaxLine is the longest event line read. A longer one ends the run as crashed.
const MaxLine = 4 << 20

// Run is one running verb of a pack.
type Run struct {
	cmd    *exec.Cmd
	stdin  io.WriteCloser
	events chan Event
	log    *tail
	errOut *os.File      // the pack's standard error, read into log
	logged chan struct{} // closed when standard error has been read to its end
	done   chan struct{}
	final  *Event
	mu     sync.Mutex
	stopMu sync.Once
	grace  time.Duration
	verb   string
	watch  func(string, []byte)
	broke  []string

	qmu     sync.Mutex
	queue   []Event
	more    chan struct{}
	closed  bool
	discard chan struct{}
	dOnce   sync.Once
	exited  chan struct{}
}

// Start runs `<command> <verb>` and sends req as the first line of standard input.
func (p Pack) Start(ctx context.Context, verb string, req any) (*Run, error) {
	if p.Listener != nil {
		defer p.Listener.Close()
	}
	if len(p.Command) == 0 {
		return nil, errors.New("pack has no command")
	}
	line, err := json.Marshal(req)
	if err != nil {
		return nil, err
	}
	args := append(append([]string{}, p.Command[1:]...), verb)
	cmd := exec.Command(p.Command[0], args...)
	cmd.Env, cmd.Dir = p.Env, p.Dir
	if cmd.Env == nil {
		cmd.Env = SafeEnv()
	}
	ownGroup(cmd)
	if p.Listener != nil {
		h, err := passListener(cmd, p.Listener)
		if err != nil {
			return nil, err
		}
		// A copy: cmd.Env may share p.Env's array.
		cmd.Env = append(append([]string{}, cmd.Env...), "LIGAX_LISTEN_FD="+h)
	}
	// Both outputs are our own pipes, so Wait returns when the pack exits, whatever its children
	// still hold open; WaitDelay is only a backstop.
	cmd.WaitDelay = 2 * time.Second
	stdin, err := cmd.StdinPipe()
	if err != nil {
		return nil, err
	}
	// Our own pipe, not StdoutPipe: Wait must not close what the reader is still reading, and a
	// child that keeps the write end open is dealt with by killing the group.
	outR, outW, err := os.Pipe()
	if err != nil {
		return nil, err
	}
	cmd.Stdout = outW
	errR, errW, err := os.Pipe()
	if err != nil {
		outR.Close()
		outW.Close()
		return nil, err
	}
	cmd.Stderr = errW
	grace := p.Grace
	if grace <= 0 {
		grace = StopGrace
	}
	r := &Run{cmd: cmd, stdin: stdin, events: make(chan Event), log: &tail{max: 8 << 10, watch: p.Watch},
		done: make(chan struct{}), grace: grace, verb: verb, watch: p.Watch, more: make(chan struct{}, 1),
		discard: make(chan struct{}), exited: make(chan struct{})}
	r.errOut = errR
	if err := cmd.Start(); err != nil {
		outR.Close()
		outW.Close()
		errR.Close()
		errW.Close()
		return nil, err
	}
	outW.Close() // only the pack holds the write ends now
	errW.Close()
	if err := started(cmd, p.MemoryLimit); err != nil {
		_ = cmd.Wait()
		release(cmd)
		outR.Close()
		errR.Close()
		return nil, err
	}
	r.logged = make(chan struct{})
	go func() { _, _ = io.Copy(r.log, errR); close(r.logged) }()
	if _, err := stdin.Write(append(line, '\n')); err != nil {
		killGroup(cmd)
		_ = cmd.Wait()
		release(cmd)
		outR.Close()
		errR.Close()
		return nil, fmt.Errorf("pack did not take its request: %w", err)
	}
	var waitErr error
	go func() { waitErr = cmd.Wait(); release(cmd); close(r.exited) }()
	go r.forward()
	go r.read(outR, &waitErr)
	go func() {
		select {
		case <-ctx.Done():
			r.Stop()
		case <-r.done:
		}
	}()
	return r, nil
}

// Events delivers every event, the final one last, then closes. Read it to the end, or call Discard:
// the run itself never waits for a reader.
func (r *Run) Events() <-chan Event { return r.events }

// Discard drops events nobody will read.
func (r *Run) Discard() { r.dOnce.Do(func() { close(r.discard) }) }

// Final is the run's final event once the run has ended: result or error from the pack, error
// crashed when it ended without one, or end when describe or serve ended cleanly. It does not
// depend on anyone reading Events.
func (r *Run) Final() Event {
	<-r.done
	r.mu.Lock()
	defer r.mu.Unlock()
	return *r.final
}

// Broke lists the SPEC rules the pack broke without failing outright (conformance reports them).
func (r *Run) Broke() []string {
	<-r.done
	r.mu.Lock()
	defer r.mu.Unlock()
	return append([]string(nil), r.broke...)
}

// Done is closed once the run has ended and its final event is set.
func (r *Run) Done() <-chan struct{} { return r.done }

// Log is the end of what the pack wrote to standard error.
func (r *Run) Log() string { return r.log.String() }

// Pid is the pack's process id: the root of what it starts, for checks such as which process holds a port
// (runs.CheckListening). Once the pack has exited it may belong to another process.
func (r *Run) Pid() int { return r.cmd.Process.Pid }

// Stop asks the pack to stop, then kills it and everything it started after the grace period.
func (r *Run) Stop() {
	r.stopMu.Do(func() {
		_, _ = r.stdin.Write([]byte(`{"v":1,"t":"stop"}` + "\n"))
		go func() {
			select {
			case <-r.done:
			case <-time.After(r.grace):
				killGroup(r.cmd)
			}
		}()
	})
}

// Kill ends the pack and everything it started at once, without the grace a stop gives: for a run whose
// machine needs the memory back now. Nothing happens once the pack has exited (its pid may be reused).
func (r *Run) Kill() {
	select {
	case <-r.exited:
	default:
		killGroup(r.cmd)
	}
}

func (r *Run) push(e Event) {
	r.qmu.Lock()
	r.queue = append(r.queue, e)
	r.qmu.Unlock()
	select {
	case r.more <- struct{}{}:
	default:
	}
}

// forward hands queued events to Events in order, so the reader never blocks on a slow caller.
func (r *Run) forward() {
	defer close(r.events)
	for {
		r.qmu.Lock()
		if len(r.queue) == 0 {
			closed := r.closed
			r.qmu.Unlock()
			if closed {
				return
			}
			<-r.more
			continue
		}
		e := r.queue[0]
		r.queue = r.queue[1:]
		r.qmu.Unlock()
		select {
		case r.events <- e:
		case <-r.discard:
		}
	}
}

func (r *Run) read(out *os.File, waitErr *error) {
	lines := make(chan []byte)
	scanErr := make(chan error, 1)
	go func() {
		sc := bufio.NewScanner(out)
		sc.Buffer(make([]byte, 64<<10), MaxLine)
		for sc.Scan() {
			lines <- append([]byte(nil), sc.Bytes()...)
		}
		scanErr <- sc.Err()
		close(lines)
	}()
	var final *Event
	var broke []string
	crashed := ""
	exited := r.exited
	var late <-chan time.Time
loop:
	for {
		select {
		case b, ok := <-lines:
			if !ok {
				break loop
			}
			if r.watch != nil {
				r.watch("stdout", b)
			}
			b = bytes.TrimSpace(b)
			var e Event
			if len(b) == 0 || json.Unmarshal(b, &e) != nil || e.T == "" {
				continue // not an event: ignored, never fatal
			}
			e.Raw = append(json.RawMessage(nil), b...)
			if final != nil {
				broke = append(broke, "an event came after the final event")
				continue
			}
			if e.T == EvResult || e.T == EvError {
				f := e
				final = &f // delivered once the process has ended, so its exit status can overrule it
				continue
			}
			r.push(e)
		case <-exited:
			// The pack has ended. Whatever it started dies with it (SPEC: a pack never outlives
			// the program), then the output is read to its end; a writer that lingers anyway is
			// given a short time.
			exited = nil
			killGroup(r.cmd)
			late = time.After(2 * time.Second)
		case <-late:
			out.Close()
			late = nil
		}
	}
	if err := <-scanErr; err != nil && errors.Is(err, bufio.ErrTooLong) {
		crashed = "an event line was longer than the limit"
	}
	if crashed != "" {
		killGroup(r.cmd)
	}
	<-r.exited
	out.Close()
	select { // read standard error to its end; a writer that lingers gets a short time
	case <-r.logged:
	case <-time.After(2 * time.Second):
		r.errOut.Close()
		<-r.logged
	}
	err := *waitErr
	if errors.Is(err, exec.ErrWaitDelay) {
		err = nil // the pack itself exited; only its output was held open
	}
	switch {
	case crashed != "":
		final = &Event{V: 1, T: EvError, Code: CodeCrashed, Message: crashed}
	case final == nil && err == nil && (r.verb == "describe" || r.verb == "serve"):
		final = &Event{V: 1, T: EvEnd}
	case final == nil:
		final = &Event{V: 1, T: EvError, Code: CodeCrashed, Message: exitText(err)}
	case final.T == EvResult && err != nil:
		final = &Event{V: 1, T: EvError, Code: CodeCrashed, Message: "result then " + exitText(err)}
	case final.T == EvError && err == nil:
		broke = append(broke, "ended with an error event but exit code 0")
	}
	_ = r.stdin.Close()
	r.push(*final)
	r.qmu.Lock()
	r.closed = true
	r.qmu.Unlock()
	select {
	case r.more <- struct{}{}:
	default:
	}
	r.mu.Lock()
	r.final, r.broke = final, broke
	r.mu.Unlock()
	close(r.done)
}

func exitText(err error) string {
	if err == nil {
		return "ended without a final event"
	}
	return "ended: " + err.Error()
}

// Decode reads a final or describe event into v.
func (e Event) Decode(v any) error { return json.Unmarshal(e.Raw, v) }

// tail keeps the last max bytes written.
type tail struct {
	mu    sync.Mutex
	max   int
	buf   []byte
	watch func(string, []byte)
}

func (t *tail) Write(p []byte) (int, error) {
	if t.watch != nil {
		t.watch("stderr", p)
	}
	t.mu.Lock()
	defer t.mu.Unlock()
	t.buf = append(t.buf, p...)
	if len(t.buf) > t.max {
		t.buf = append([]byte(nil), t.buf[len(t.buf)-t.max:]...)
	}
	return len(p), nil
}

func (t *tail) String() string {
	t.mu.Lock()
	defer t.mu.Unlock()
	return string(t.buf)
}
