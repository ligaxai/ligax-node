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
)

// AdapterFormats are the names a pack may use.
var AdapterFormats = map[string]bool{FormatPEFT: true, FormatMLX: true, FormatGGUF: true}

// ErrorCodes a pack may end with. CodeCrashed is the program's own.
var ErrorCodes = map[string]bool{
	"bad_request": true, "base_missing": true, "unsupported_method": true, "out_of_memory": true,
	"stopped": true, "selftest_failed": true, "failed": true,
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
	Methods        []string `json:"methods"`
	Resumable      bool     `json:"resumable"`
}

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
	Env     []string
	Dir     string
	// Grace overrides StopGrace (tests only; the program always uses StopGrace).
	Grace time.Duration
}

// Run is one running verb of a pack.
type Run struct {
	cmd    *exec.Cmd
	stdin  io.WriteCloser
	events chan Event
	log    *tail
	done   chan struct{}
	final  *Event
	mu     sync.Mutex
	stopMu sync.Once
	grace  time.Duration
	verb   string
}

// Start runs `<command> <verb>` and sends req as the first line of standard input.
func (p Pack) Start(ctx context.Context, verb string, req any) (*Run, error) {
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
	stdin, err := cmd.StdinPipe()
	if err != nil {
		return nil, err
	}
	stdout, err := cmd.StdoutPipe()
	if err != nil {
		return nil, err
	}
	grace := p.Grace
	if grace <= 0 {
		grace = StopGrace
	}
	r := &Run{cmd: cmd, stdin: stdin, events: make(chan Event, 64), log: &tail{max: 8 << 10}, done: make(chan struct{}), grace: grace, verb: verb}
	cmd.Stderr = r.log
	if err := cmd.Start(); err != nil {
		return nil, err
	}
	if _, err := stdin.Write(append(line, '\n')); err != nil {
		_ = cmd.Process.Kill()
		_ = cmd.Wait()
		return nil, fmt.Errorf("pack did not take its request: %w", err)
	}
	go r.read(stdout)
	go func() {
		select {
		case <-ctx.Done():
			r.Stop()
		case <-r.done:
		}
	}()
	return r, nil
}

// Events delivers every event, the final one last, then closes.
func (r *Run) Events() <-chan Event { return r.events }

// Final is the run's final event once Events has closed: result or error from the pack, error
// crashed when it ended without one, or end when describe or serve ended cleanly.
func (r *Run) Final() Event {
	<-r.done
	r.mu.Lock()
	defer r.mu.Unlock()
	return *r.final
}

// Log is the end of what the pack wrote to standard error.
func (r *Run) Log() string { return r.log.String() }

// Stop asks the pack to stop, then kills it after the grace period (StopGrace).
func (r *Run) Stop() {
	r.stopMu.Do(func() {
		_, _ = r.stdin.Write([]byte(`{"v":1,"t":"stop"}` + "\n"))
		go func() {
			select {
			case <-r.done:
			case <-time.After(r.grace):
				_ = r.cmd.Process.Kill()
			}
		}()
	})
}

func (r *Run) read(stdout io.Reader) {
	defer close(r.done)
	defer close(r.events)
	sc := bufio.NewScanner(stdout)
	sc.Buffer(make([]byte, 64<<10), 4<<20)
	var final *Event
	for sc.Scan() {
		b := bytes.TrimSpace(sc.Bytes())
		if len(b) == 0 {
			continue
		}
		var e Event
		if json.Unmarshal(b, &e) != nil || e.T == "" {
			continue // not an event: ignored, never fatal
		}
		e.Raw = append(json.RawMessage(nil), b...)
		if final != nil {
			continue // nothing counts after the final event (SPEC rule 2)
		}
		if e.T == EvResult || e.T == EvError {
			f := e
			final = &f // delivered once the process has ended, so its exit status can overrule it
			continue
		}
		r.events <- e
	}
	err := r.cmd.Wait()
	_ = r.stdin.Close()
	switch {
	case final == nil && err == nil && (r.verb == "describe" || r.verb == "serve"):
		final = &Event{V: 1, T: EvEnd}
	case final == nil:
		final = &Event{V: 1, T: EvError, Code: CodeCrashed, Message: exitText(err)}
	case final.T == EvResult && err != nil:
		final = &Event{V: 1, T: EvError, Code: CodeCrashed, Message: "result then " + exitText(err)}
	}
	r.events <- *final
	r.mu.Lock()
	r.final = final
	r.mu.Unlock()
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
	mu  sync.Mutex
	max int
	buf []byte
}

func (t *tail) Write(p []byte) (int, error) {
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
