package main

import (
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"net"
	"net/http"
	"os"
	"os/exec"
	"path/filepath"
	"runtime"
	"strconv"
	"sync"
	"time"
)

// LoadTimeout is how long llama-server may take to load a base and say it is healthy. A 14B base from
// a slow disk is minutes, not seconds.
const LoadTimeout = 15 * time.Minute

// ContextTokens is each answer's context: an agent's message (about 3,000 tokens, SPEC selftest) with
// room for tools and the answer. Not the model's own maximum, which can be far larger and costs memory.
const ContextTokens = 8192

// serverBinary is llama.cpp's llama-server, shipped in the pack beside this program (or in `bin/`).
// SERVE_LLAMACPP_SERVER overrides it for tests; the program never sets it (a pack gets SafeEnv only).
func serverBinary() (string, error) {
	if p := os.Getenv("SERVE_LLAMACPP_SERVER"); p != "" {
		return p, nil
	}
	name := "llama-server"
	if runtime.GOOS == "windows" {
		name += ".exe"
	}
	self, err := os.Executable()
	if err != nil {
		return "", err
	}
	dir := filepath.Dir(self)
	for _, p := range []string{filepath.Join(dir, name), filepath.Join(dir, "bin", name)} {
		if _, err := os.Stat(p); err == nil {
			return p, nil
		}
	}
	return "", &Problem{Code: "failed", Message: "llama-server is missing from the pack"}
}

// llama is one running llama-server, on a private port of 127.0.0.1.
type llama struct {
	cmd    *exec.Cmd
	port   int
	exited chan struct{}
	err    error
	// out keeps llama-server's output **only until it is healthy**: loading messages, which hold no
	// prompt, are what explains a failed start. After that it is thrown away, so no chat text can reach
	// the pack's log (SPEC "Running a pack").
	out *startLog
}

type startLog struct {
	mu   sync.Mutex
	buf  bytes.Buffer
	open bool
}

func (l *startLog) Write(p []byte) (int, error) {
	l.mu.Lock()
	defer l.mu.Unlock()
	if l.open {
		// Only the tail: llama.cpp prints a great deal while loading, and the reason it failed is last.
		l.buf.Write(p)
		if l.buf.Len() > 128<<10 {
			tail := append([]byte(nil), l.buf.Bytes()[l.buf.Len()-64<<10:]...)
			l.buf.Reset()
			l.buf.Write(tail)
		}
	}
	return len(p), nil
}

func (l *startLog) close() string {
	l.mu.Lock()
	defer l.mu.Unlock()
	l.open = false
	s := l.buf.String()
	l.buf.Reset()
	return s
}

func freePort() (int, error) {
	l, err := net.Listen("tcp", "127.0.0.1:0")
	if err != nil {
		return 0, err
	}
	defer l.Close()
	return l.Addr().(*net.TCPAddr).Port, nil
}

// startLlama starts llama-server for a base and adapters and waits until it answers /health.
func startLlama(ctx context.Context, base string, adapters []string) (*llama, error) {
	bin, err := serverBinary()
	if err != nil {
		return nil, err
	}
	port, err := freePort()
	if err != nil {
		return nil, err
	}
	args := []string{
		"--model", base,
		"--host", "127.0.0.1", "--port", strconv.Itoa(port),
		// Chat templates from the model, which is what makes tool calls work.
		"--jinja",
		// Every layer on the GPU when there is one; a build without a GPU ignores it.
		"--n-gpu-layers", "999",
		"--ctx-size", strconv.Itoa(ContextTokens),
		"--no-webui",
	}
	for _, a := range adapters {
		args = append(args, "--lora", a)
	}
	if len(adapters) > 0 {
		// Loaded, applied to nothing: each chat names its own (Router.Rewrite).
		args = append(args, "--lora-init-without-apply")
	}
	cmd := exec.Command(bin, args...)
	cmd.Env = os.Environ() // already the program's SafeEnv
	l := &llama{cmd: cmd, port: port, exited: make(chan struct{}), out: &startLog{open: true}}
	cmd.Stdout, cmd.Stderr = l.out, l.out
	ownGroup(cmd)
	if err := cmd.Start(); err != nil {
		return nil, &Problem{Code: "failed", Message: "llama-server did not start"}
	}
	go func() { l.err = cmd.Wait(); close(l.exited) }()

	wait, cancel := context.WithTimeout(ctx, LoadTimeout)
	defer cancel()
	for {
		select {
		case <-l.exited:
			code, msg := loadReason(l.out.close(), append([]string{base}, adapters...))
			return nil, &Problem{Code: code, Message: msg}
		case <-wait.Done():
			l.stop()
			if ctx.Err() != nil {
				return nil, &Problem{Code: "stopped", Message: "stopped while loading"}
			}
			return nil, &Problem{Code: "failed", Message: "llama-server did not load in time"}
		case <-time.After(250 * time.Millisecond):
		}
		if l.healthy(wait) {
			_ = l.out.close()
			return l, nil
		}
	}
}

func (l *llama) url(path string) string { return fmt.Sprintf("http://127.0.0.1:%d%s", l.port, path) }

func (l *llama) healthy(ctx context.Context) bool {
	req, _ := http.NewRequestWithContext(ctx, http.MethodGet, l.url("/health"), nil)
	res, err := http.DefaultClient.Do(req)
	if err != nil {
		return false
	}
	_, _ = io.Copy(io.Discard, res.Body)
	res.Body.Close()
	return res.StatusCode == http.StatusOK
}

// stop ends llama-server: politely first, then by force, and never leaves a process behind (SPEC rule 6).
func (l *llama) stop() {
	select {
	case <-l.exited:
		return
	default:
	}
	politeStop(l.cmd)
	select {
	case <-l.exited:
	case <-time.After(5 * time.Second):
		killGroup(l.cmd)
		<-l.exited
	}
}

// tokens counts a text's tokens with the base's own tokenizer.
func (l *llama) tokens(ctx context.Context, text string) (int, error) {
	body, _ := json.Marshal(map[string]any{"content": text})
	req, _ := http.NewRequestWithContext(ctx, http.MethodPost, l.url("/tokenize"), bytes.NewReader(body))
	req.Header.Set("Content-Type", "application/json")
	res, err := http.DefaultClient.Do(req)
	if err != nil {
		return 0, err
	}
	defer res.Body.Close()
	var out struct {
		Tokens []json.RawMessage `json:"tokens"`
	}
	if err := json.NewDecoder(res.Body).Decode(&out); err != nil {
		return 0, err
	}
	if len(out.Tokens) == 0 {
		return 0, errors.New("no tokens")
	}
	return len(out.Tokens), nil
}
