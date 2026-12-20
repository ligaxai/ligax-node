package main

import (
	"bytes"
	"context"
	"crypto/rand"
	"encoding/hex"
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

// llama is one running llama-server, on a private port of 127.0.0.1, or on a Unix socket when the program
// gives one (innerSocket).
type llama struct {
	cmd    *exec.Cmd
	port   int
	sock   string
	client *http.Client
	// key is this run's own API key: llama-server answers chats, tokenizing and its admin routes only
	// with it (its health and model list stay open, and say nothing of a chat), so no other process on
	// the machine can skip the proxy and its one route by calling llama-server directly.
	key    string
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

// innerSocket is where llama-server listens when `ligax-node pack-exec` says (a Mac): a Unix socket, the one
// its sandbox lets the pack open, because a TCP port there could be bound on every address (engine/SPEC.md).
func innerSocket() string { return os.Getenv("LIGAX_INNER_SOCKET") }

// startLlama starts llama-server for a base and adapters, on innerSocket or else a free port of 127.0.0.1,
// and waits until it answers /health.
func startLlama(ctx context.Context, base string, adapters []string) (*llama, error) {
	bin, err := serverBinary()
	if err != nil {
		return nil, err
	}
	host, port, sock := "127.0.0.1", 0, innerSocket()
	client := http.DefaultClient
	if sock != "" {
		// llama-server listens on a Unix socket when its host ends in .sock; a socket left by an earlier
		// start (the selftest starts one per base) would stop it binding.
		_ = os.Remove(sock)
		host = sock
		client = &http.Client{Transport: &http.Transport{DialContext: func(ctx context.Context, _, _ string) (net.Conn, error) {
			return (&net.Dialer{}).DialContext(ctx, "unix", sock)
		}}}
	} else if port, err = freePort(); err != nil {
		return nil, err
	}
	args := []string{
		"--model", base,
		"--host", host, "--port", strconv.Itoa(port),
		// Chat templates from the model, which is what makes tool calls work.
		"--jinja",
		// Every layer on the GPU when there is one; a build without a GPU ignores it.
		"--n-gpu-layers", "999",
		"--ctx-size", strconv.Itoa(ContextTokens),
		"--no-webui",
		// One KV cache shared by every slot, so a single chat may use the whole context (the pinned
		// build's default only when the slot count is automatic; said here so it never changes under us).
		"--kv-unified",
	}
	for _, a := range adapters {
		args = append(args, "--lora", a)
	}
	if len(adapters) > 0 {
		// Loaded, applied to nothing: each chat names its own (Router.Rewrite).
		args = append(args, "--lora-init-without-apply")
	}
	// The key goes in a file only this user can read, not on the command line, where any local user
	// could read it (ps). llama-server reads it as it starts; the file is gone once it is healthy.
	key, keyFile, cleanup, err := newKey()
	if err != nil {
		return nil, &Problem{Code: "failed", Message: "could not make the model server's key"}
	}
	defer cleanup()
	// No /slots: its prompts are other chats' text.
	args = append(args, "--api-key-file", keyFile, "--no-slots")
	cmd := exec.Command(bin, args...)
	cmd.Env = os.Environ() // already the program's SafeEnv
	l := &llama{cmd: cmd, port: port, sock: sock, client: client, key: key, exited: make(chan struct{}), out: &startLog{open: true}}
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

func (l *llama) url(path string) string {
	if l.sock != "" {
		return "http://llama-server" + path // the client dials the socket; the host is only a name
	}
	return fmt.Sprintf("http://127.0.0.1:%d%s", l.port, path)
}

// post is a request to llama-server with this run's key.
func (l *llama) post(ctx context.Context, path string, body []byte) *http.Request {
	req, _ := http.NewRequestWithContext(ctx, http.MethodPost, l.url(path), bytes.NewReader(body))
	req.Header.Set("Content-Type", "application/json")
	req.Header.Set("Authorization", "Bearer "+l.key)
	return req
}

// newKey makes a random key in a new private folder, and the function that removes both.
func newKey() (key, file string, cleanup func(), err error) {
	b := make([]byte, 32)
	if _, err = rand.Read(b); err != nil {
		return "", "", nil, err
	}
	key = hex.EncodeToString(b)
	dir, err := os.MkdirTemp("", "serve-llamacpp-")
	if err != nil {
		return "", "", nil, err
	}
	cleanup = func() { _ = os.RemoveAll(dir) }
	file = filepath.Join(dir, "key")
	if err = os.WriteFile(file, []byte(key+"\n"), 0o600); err != nil {
		cleanup()
		return "", "", nil, err
	}
	return key, file, cleanup, nil
}

func (l *llama) healthy(ctx context.Context) bool {
	req, _ := http.NewRequestWithContext(ctx, http.MethodGet, l.url("/health"), nil)
	res, err := l.client.Do(req)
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
	req := l.post(ctx, "/tokenize", body)
	res, err := l.client.Do(req)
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
