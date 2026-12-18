// serve-llamacpp is the engine pack that runs a workspace's models on its own machine with llama.cpp
// (lane 2 R6a.1): Linux, Windows and Mac, with or without a GPU. It is the only model server on customer
// machines; vLLM stays on LigaX's own boxes.
//
// It follows engine/SPEC.md: `serve-llamacpp <verb>`, the request as the first line of standard input,
// JSON-line events on standard output. It wraps llama.cpp's own `llama-server`, shipped beside it in the
// pack, and puts a small proxy in front of it, so that a chat reaches exactly the fine-tuned model it
// named and nothing else of llama-server's is reachable (SPEC "serve": no route that loads an adapter
// from a path a caller names).
package main

import (
	"bufio"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"os"
	"os/signal"
	"strings"
	"syscall"
)

// Version is this pack's version, reported by describe.
const Version = "0.1.0"

func emit(v map[string]any) {
	v["v"] = 1
	b, _ := json.Marshal(v)
	// One write per line, so a line is never split (SPEC rule 5).
	_, _ = os.Stdout.Write(append(b, '\n'))
}

func fail(code, message string) {
	emit(map[string]any{"t": "error", "code": code, "message": message})
	os.Exit(1)
}

func failWith(err error) {
	var p *Problem
	if errors.As(err, &p) {
		fail(p.Code, p.Message)
	}
	fail("failed", err.Error())
}

func main() {
	if len(os.Args) < 2 {
		fmt.Fprintln(os.Stderr, "usage: serve-llamacpp describe|selftest|serve")
		os.Exit(2)
	}
	verb := os.Args[len(os.Args)-1]
	in := bufio.NewScanner(os.Stdin)
	in.Buffer(make([]byte, 64<<10), 4<<20)
	if !in.Scan() {
		fail("bad_request", "no request on standard input")
	}
	line := append([]byte(nil), in.Bytes()...)
	ctx, stop := context.WithCancel(context.Background())
	go watchStop(in, stop)

	switch verb {
	case "describe":
		emit(map[string]any{"t": "describe", "name": "serve-llamacpp", "kind": "serve", "version": Version,
			"adapter_formats": []string{FormatGGUF}, "base_formats": []string{"gguf"},
			"methods": []string{}, "resumable": false})
	case "selftest":
		selftest(ctx, line)
	case "serve":
		req, err := ParseRequest(line)
		if err != nil {
			failWith(err)
		}
		if err := serve(ctx, req); err != nil {
			failWith(err)
		}
	default:
		fail("bad_request", "unknown verb "+verb)
	}
}

// watchStop cancels ctx on the stop line, the end of standard input (the program went away) or SIGTERM:
// all three mean stop, on every system (SPEC rule 4).
func watchStop(in *bufio.Scanner, stop context.CancelFunc) {
	sig := make(chan os.Signal, 1)
	signal.Notify(sig, syscall.SIGTERM, os.Interrupt)
	lines := make(chan struct{})
	go func() {
		for in.Scan() {
			var c struct {
				T string `json:"t"`
			}
			if json.Unmarshal(in.Bytes(), &c) == nil && strings.EqualFold(c.T, "stop") {
				break
			}
		}
		close(lines)
	}()
	select {
	case <-sig:
	case <-lines:
	}
	stop()
}
