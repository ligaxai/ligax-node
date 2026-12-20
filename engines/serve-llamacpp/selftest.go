package main

import (
	"bufio"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"net/http"
	"os"
	"sort"
	"strings"
	"time"
)

// SelftestRequest is the selftest request (engine/SPEC.md, "selftest").
type SelftestRequest struct {
	Bases              []Base `json:"bases"`
	AgentMessageTokens int    `json:"agent_message_tokens"`
	MemoryCapBytes     int64  `json:"memory_cap_bytes"`
	// InnerPort is as in a serve request: where llama-server listens, when the program says.
	InnerPort int `json:"inner_port"`
}

// filler is plain text a tokenizer splits evenly; repeated to the length of an agent's message.
const filler = "The quarterly report lists every open order, its customer, the amount owed and the date it is due. "

// selftest proves what this machine can run **by running it** (SPEC): each base, smallest first, is
// loaded and asked one message as long as an agent's. The largest that answers is `run_up_to_b`, and
// `first_word_ms` is measured on it. Whether that is quick enough for agents is Wedge's call.
func selftest(ctx context.Context, line []byte) {
	var req SelftestRequest
	if err := json.Unmarshal(line, &req); err != nil {
		fail("bad_request", "the request is not JSON")
	}
	if len(req.Bases) == 0 {
		fail("bad_request", "no bases to test")
	}
	if p := checkInner(req.InnerPort, 0); p != nil {
		fail(p.Code, p.Message)
	}
	if req.AgentMessageTokens <= 0 {
		req.AgentMessageTokens = 3000
	}
	bases := append([]Base(nil), req.Bases...)
	sort.SliceStable(bases, func(i, j int) bool { return bases[i].ParamsB < bases[j].ParamsB })

	var provedB float64
	var firstWord int
	proved := false // not provedB == 0: a base sent without params_b is 0 and can still answer
	tooBig, failures := 0, 0
	why := "no base could be loaded and asked a message"
	for i, b := range bases {
		emit(map[string]any{"t": "progress", "progress": float64(i*100) / float64(len(bases)),
			"message": "trying " + b.RepoID})
		ms, err := tryBase(ctx, b, req.AgentMessageTokens, req.MemoryCapBytes, req.InnerPort)
		if ctx.Err() != nil {
			fail("stopped", "stopped during the self-test")
		}
		var p *Problem
		switch {
		case err == nil:
			provedB, firstWord, proved = b.ParamsB, ms, true
		case errors.As(err, &p) && p.Code == "out_of_memory":
			tooBig++
		default:
			failures++
		}
		if err != nil {
			if p != nil || errors.As(err, &p) {
				why = p.Message
			}
			break // a larger base will not do better than this one did
		}
	}
	emit(map[string]any{"t": "progress", "progress": 100, "message": "done"})
	if !proved {
		reason := "other"
		if tooBig > 0 && failures == 0 {
			reason = "low_memory"
		}
		emit(map[string]any{"t": "error", "code": "selftest_failed", "reason": reason,
			"detail": clip(why, 200)})
		os.Exit(1)
	}
	emit(map[string]any{"t": "result", "proved": []string{"run"}, "train_up_to_b": nil,
		"run_up_to_b": provedB, "first_word_ms": firstWord})
}

// tryBase loads one base, asks one agent-length message and returns the time to its first word.
func tryBase(ctx context.Context, b Base, tokens int, capBytes int64, inner int) (int, error) {
	file, err := BaseFile(b.Path)
	if err != nil {
		return 0, err
	}
	if st, err := os.Stat(file); err == nil && capBytes > 0 && st.Size() > capBytes {
		return 0, &Problem{Code: "out_of_memory", Message: "larger than the memory cap"}
	}
	l, err := startLlama(ctx, file, nil, inner)
	if err != nil {
		return 0, err
	}
	defer l.stop()

	per, err := l.tokens(ctx, filler)
	if err != nil {
		return 0, err
	}
	message := strings.Repeat(filler, tokens/per+1)
	return firstWordMS(ctx, l, message)
}

// firstWordMS sends one streamed chat and times the first piece of an answer (thinking included: it
// is what an agent waits for before anything else happens).
func firstWordMS(ctx context.Context, l *llama, message string) (int, error) {
	body, _ := json.Marshal(map[string]any{"stream": true, "max_tokens": 8, "messages": []map[string]string{
		{"role": "user", "content": message + "\nSay hello."}}})
	cctx, cancel := context.WithTimeout(ctx, 5*time.Minute)
	defer cancel()
	req := l.post(cctx, "/v1/chat/completions", body)
	start := time.Now()
	res, err := http.DefaultClient.Do(req)
	if err != nil {
		return 0, err
	}
	defer res.Body.Close()
	if res.StatusCode != http.StatusOK {
		// llama-server's own reason (context size, a template error): it names no prompt text.
		var e struct {
			Error struct{ Message string } `json:"error"`
		}
		_ = json.NewDecoder(io.LimitReader(res.Body, 4<<10)).Decode(&e)
		_, why := loadReason(e.Error.Message, nil)
		return 0, &Problem{Code: "failed", Message: fmt.Sprintf("the test message was refused (%d): %s",
			res.StatusCode, strings.TrimPrefix(why, "llama-server ended while loading: "))}
	}
	sc := bufio.NewScanner(res.Body)
	sc.Buffer(make([]byte, 64<<10), 1<<20)
	for sc.Scan() {
		data, ok := strings.CutPrefix(sc.Text(), "data:")
		if !ok {
			continue
		}
		var chunk struct {
			Choices []struct {
				Delta struct {
					Content          string `json:"content"`
					ReasoningContent string `json:"reasoning_content"`
				} `json:"delta"`
			} `json:"choices"`
		}
		if json.Unmarshal([]byte(strings.TrimSpace(data)), &chunk) != nil {
			continue
		}
		for _, c := range chunk.Choices {
			if c.Delta.Content != "" || c.Delta.ReasoningContent != "" {
				// At least 1 ms: a measured time is never zero, and zero would read as "not measured".
				return max(1, int(time.Since(start).Milliseconds())), nil
			}
		}
	}
	return 0, &Problem{Code: "failed", Message: "the test message got no answer"}
}

func clip(s string, n int) string {
	if len(s) > n {
		return s[:n]
	}
	return s
}
