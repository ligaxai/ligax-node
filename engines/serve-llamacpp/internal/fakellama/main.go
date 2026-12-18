// fakellama stands in for llama.cpp's llama-server in serve-llamacpp's tests: the same flags it uses,
// /health that is 503 while "loading", /tokenize, and a streamed /v1/chat/completions whose answer says
// which adapter the request applied ("adapter 1", or "base"). FAKELLAMA_FAULT breaks one thing.
package main

import (
	"encoding/json"
	"fmt"
	"net/http"
	"os"
	"strings"
	"time"
)

func main() {
	fault := os.Getenv("FAKELLAMA_FAULT")
	port := ""
	var loras []string
	for i := 1; i < len(os.Args); i++ {
		switch os.Args[i] {
		case "--port":
			i++
			port = os.Args[i]
		case "--lora":
			i++
			loras = append(loras, os.Args[i])
		case "--model":
			i++
			if fault == "prints_args" {
				fmt.Fprintln(os.Stderr, "model:", os.Args[i])
			}
		}
	}
	if fault == "dies_loading" {
		fmt.Fprintln(os.Stderr, "llama_model_load: error loading model: unknown model architecture")
		os.Exit(1)
	}
	started := time.Now()
	mux := http.NewServeMux()
	mux.HandleFunc("GET /health", func(w http.ResponseWriter, r *http.Request) {
		if time.Since(started) < 300*time.Millisecond || fault == "never_healthy" {
			w.WriteHeader(http.StatusServiceUnavailable)
			return
		}
		fmt.Fprint(w, `{"status":"ok"}`)
	})
	mux.HandleFunc("POST /tokenize", func(w http.ResponseWriter, r *http.Request) {
		var b struct {
			Content string `json:"content"`
		}
		_ = json.NewDecoder(r.Body).Decode(&b)
		toks := make([]int, len(strings.Fields(b.Content)))
		_ = json.NewEncoder(w).Encode(map[string]any{"tokens": toks})
	})
	// A route the pack must never expose.
	mux.HandleFunc("POST /lora-adapters", func(w http.ResponseWriter, r *http.Request) { fmt.Fprint(w, "changed") })
	mux.HandleFunc("POST /v1/chat/completions", func(w http.ResponseWriter, r *http.Request) {
		var b struct {
			Lora []struct {
				ID    int     `json:"id"`
				Scale float64 `json:"scale"`
			} `json:"lora"`
		}
		_ = json.NewDecoder(r.Body).Decode(&b)
		answer := "base"
		for _, l := range b.Lora {
			if l.Scale != 0 {
				if l.ID < 0 || l.ID >= len(loras) {
					w.WriteHeader(http.StatusBadRequest)
					return
				}
				answer = fmt.Sprintf("adapter %d", l.ID)
			}
		}
		w.Header().Set("Content-Type", "text/event-stream")
		flusher := w.(http.Flusher)
		for _, word := range []string{answer, " says", " hi"} {
			c, _ := json.Marshal(map[string]any{"choices": []any{map[string]any{"delta": map[string]any{"content": word}}}})
			fmt.Fprintf(w, "data: %s\n\n", c)
			flusher.Flush()
			if fault == "slow_answer" {
				time.Sleep(time.Second)
			}
		}
		fmt.Fprint(w, "data: [DONE]\n\n")
	})
	if err := http.ListenAndServe("127.0.0.1:"+port, mux); err != nil {
		os.Exit(1)
	}
}
