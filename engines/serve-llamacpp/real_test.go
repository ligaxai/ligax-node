package main

import (
	"bytes"
	"context"
	"encoding/json"
	"io"
	"net/http"
	"os"
	"path/filepath"
	"strings"
	"testing"
	"time"

	"github.com/ligaxai/ligax-node/engine"
	"github.com/ligaxai/ligax-node/engine/conformance"
)

// These tests run the pack against a **real** llama-server and a real model, so the fake in
// internal/fakellama cannot drift from llama.cpp unnoticed. They need three files and are skipped
// without them; CI's serve-llamacpp workflow supplies a pinned llama.cpp build, a 15M-parameter
// base and a LoRA made for it (llama.cpp's own test pair), on CPU only — which also proves a
// machine with no graphics card answers (AT-14).
//
//	SERVE_LLAMACPP_REAL_SERVER  path to llama-server
//	SERVE_LLAMACPP_REAL_BASE    a GGUF base
//	SERVE_LLAMACPP_REAL_LORA    a GGUF LoRA for that base
type realFiles struct{ server, base, lora string }

func realOrSkip(t *testing.T) realFiles {
	t.Helper()
	f := realFiles{os.Getenv("SERVE_LLAMACPP_REAL_SERVER"), os.Getenv("SERVE_LLAMACPP_REAL_BASE"),
		os.Getenv("SERVE_LLAMACPP_REAL_LORA")}
	if f.server == "" || f.base == "" || f.lora == "" {
		t.Skip("set SERVE_LLAMACPP_REAL_SERVER, _BASE and _LORA to run against a real llama-server")
	}
	return f
}

func realPack(f realFiles) engine.Pack {
	return engine.Pack{Command: []string{packBin}, Grace: 30 * time.Second,
		Env: append(engine.SafeEnv(), "SERVE_LLAMACPP_SERVER="+f.server)}
}

func TestRealConformance(t *testing.T) {
	f := realOrSkip(t)
	r := conformance.Verify(context.Background(), conformance.Options{
		Pack:    realPack(f),
		Base:    conformance.Base{RepoID: "ggml-org-dev/stories15M_MOE", Revision: "r", Path: f.base, ParamsB: 0.015},
		Timeout: 5 * time.Minute,
		// The test base was trained on 256 tokens, and llama.cpp keeps a chat to that; SPEC's 3,000-token
		// message cannot fit. TestRealSelftest proves a passing self-test on a shorter message, and
		// TestRealSelftestAgentLength that this failure says so.
		AllowSelftestFailure: true,
		StopWithin:           30 * time.Second,
		WorkDir:              t.TempDir(),
	})
	if failed := r.Failed(); len(failed) > 0 {
		t.Fatalf("failed: %+v", failed)
	}
}

// greedy asks for a short greedy answer without streaming, so the same model gives the same words.
func greedy(t *testing.T, port int, model string) (int, string) {
	t.Helper()
	body, _ := json.Marshal(map[string]any{"model": model, "temperature": 0, "top_k": 1, "seed": 7,
		"max_tokens": 32, "messages": []map[string]string{{"role": "user", "content": "Once upon a time"}}})
	res, err := http.Post("http://127.0.0.1:"+itoa(port)+"/v1/chat/completions", "application/json", bytes.NewReader(body))
	if err != nil {
		t.Fatal(err)
	}
	defer res.Body.Close()
	raw, _ := io.ReadAll(res.Body)
	var c struct {
		Choices []struct {
			Message struct{ Content string } `json:"message"`
		} `json:"choices"`
	}
	_ = json.Unmarshal(raw, &c)
	if len(c.Choices) == 0 {
		return res.StatusCode, ""
	}
	return res.StatusCode, c.Choices[0].Message.Content
}

// The adapter really changes the answer when, and only when, a chat names it: the base answers the
// same before and after an adapter chat, so a LoRA left switched on would show.
func TestRealAdapterRouting(t *testing.T) {
	f := realOrSkip(t)
	dir := t.TempDir()
	lora, err := os.ReadFile(f.lora)
	if err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(dir, "adapter.gguf"), lora, 0o644); err != nil {
		t.Fatal(err)
	}
	port := freeTestPort(t)
	run, err := realPack(f).Start(context.Background(), "serve", map[string]any{"v": 1, "port": port,
		"base":     map[string]any{"repo_id": "ggml-org-dev/stories15M_MOE", "path": f.base},
		"adapters": []any{map[string]any{"name": "ft-shakespeare", "format": "gguf-lora", "dir": dir}}})
	if err != nil {
		t.Fatal(err)
	}
	defer run.Stop()
	ready := false
	for e := range run.Events() {
		if e.T == engine.EvReady {
			ready = true
			break
		}
		if e.T == engine.EvError {
			t.Fatalf("serve failed: %s", string(e.Raw))
		}
	}
	if !ready {
		t.Fatal("serve never said ready")
	}

	code, before := greedy(t, port, "ggml-org-dev/stories15M_MOE")
	if code != 200 || before == "" {
		t.Fatalf("base: %d %q", code, before)
	}
	code, tuned := greedy(t, port, "ft-shakespeare")
	if code != 200 || tuned == "" {
		t.Fatalf("adapter: %d %q", code, tuned)
	}
	_, after := greedy(t, port, "ggml-org-dev/stories15M_MOE")
	if tuned == before {
		t.Fatalf("the adapter changed nothing: %q", tuned)
	}
	if after != before {
		t.Fatalf("the base answer changed after an adapter chat: %q then %q", before, after)
	}
	if code, _ := greedy(t, port, "ft-other"); code != http.StatusNotFound {
		t.Fatalf("an unknown model must be 404, got %d", code)
	}
}

func TestRealSelftest(t *testing.T) {
	f := realOrSkip(t)
	run, err := realPack(f).Start(context.Background(), "selftest", map[string]any{"v": 1,
		"agent_message_tokens": 200, "memory_cap_bytes": 4 << 30,
		"bases": []any{map[string]any{"repo_id": "ggml-org-dev/stories15M_MOE", "path": f.base, "params_b": 0.015}}})
	if err != nil {
		t.Fatal(err)
	}
	for range run.Events() {
	}
	fin := run.Final()
	var res struct {
		Proved      []string `json:"proved"`
		RunUpToB    *float64 `json:"run_up_to_b"`
		FirstWordMS *int     `json:"first_word_ms"`
	}
	_ = json.Unmarshal(fin.Raw, &res)
	if fin.T != engine.EvResult || len(res.Proved) != 1 || res.RunUpToB == nil || *res.RunUpToB != 0.015 ||
		res.FirstWordMS == nil || *res.FirstWordMS <= 0 {
		t.Fatalf("selftest: %s", string(fin.Raw))
	}
}

// An agent-length message (SPEC's 3,000 tokens) on the test base: logged, not judged, because the
// 15M test base was trained on a context far shorter than any base LigaX offers. Its detail says why.
func TestRealSelftestAgentLength(t *testing.T) {
	f := realOrSkip(t)
	run, err := realPack(f).Start(context.Background(), "selftest", map[string]any{"v": 1,
		"agent_message_tokens": 3000, "memory_cap_bytes": 4 << 30,
		"bases": []any{map[string]any{"repo_id": "ggml-org-dev/stories15M_MOE", "path": f.base, "params_b": 0.015}}})
	if err != nil {
		t.Fatal(err)
	}
	for range run.Events() {
	}
	fin := run.Final()
	if fin.Code != "selftest_failed" || !strings.Contains(string(fin.Raw), "exceeds the available context size") {
		t.Fatalf("a message longer than the base's context must fail and say so: %s", string(fin.Raw))
	}
}
