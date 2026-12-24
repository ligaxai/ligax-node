// fakepack is a pack that follows engine/SPEC.md, for tests. FAKEPACK_KIND picks train, serve or decision (a
// trainer like train-decision's LightGBM: method lightgbm, no base, one train bundle, no steps);
// FAKEPACK_FAULT makes it break one rule, so the conformance tests can prove they catch it.
package main

import (
	"bufio"
	"encoding/json"
	"fmt"
	"net"
	"net/http"
	"os"
	"os/exec"
	"os/signal"
	"path/filepath"
	"strings"
	"syscall"
	"time"
)

var fault = os.Getenv("FAKEPACK_FAULT")

func emit(v map[string]any) {
	v["v"] = 1
	b, _ := json.Marshal(v)
	fmt.Println(string(b))
}

func main() {
	kind := os.Getenv("FAKEPACK_KIND")
	if kind == "" {
		kind = "train"
	}
	verb := os.Args[len(os.Args)-1]
	in := bufio.NewScanner(os.Stdin)
	in.Buffer(make([]byte, 64<<10), 4<<20)
	if !in.Scan() {
		os.Exit(2)
	}
	var req map[string]any
	_ = json.Unmarshal(in.Bytes(), &req)
	stop := make(chan struct{})
	go func() { // control lines, end of input, or SIGTERM: all mean stop
		sig := make(chan os.Signal, 1)
		signal.Notify(sig, syscall.SIGTERM)
		lines := make(chan struct{})
		go func() {
			for in.Scan() {
				if strings.Contains(in.Text(), `"stop"`) {
					break
				}
			}
			close(lines)
		}()
		select {
		case <-sig:
		case <-lines:
		}
		if fault != "ignores_stop" {
			close(stop)
		}
	}()
	if kind == "decision" {
		decision(verb, req, stop)
		return
	}
	switch verb {
	case "describe":
		formats := []string{"peft-safetensors"}
		if fault == "bad_format" {
			formats = []string{"pickle"}
		}
		d := map[string]any{"t": "describe", "name": "fake-" + kind, "kind": kind, "version": "0.0.1",
			"adapter_formats": formats, "methods": []string{"lora"}, "resumable": kind == "train"}
		if kind == "train" {
			d["builds"] = []string{"merged"}
			if fault == "bad_build" {
				d["builds"] = []string{"full"}
			}
		}
		emit(d)
	case "selftest":
		emit(map[string]any{"t": "progress", "progress": 50, "message": "checking"})
		size := 0.6
		if bases, ok := req["bases"].([]any); ok && len(bases) > 0 {
			if b, ok := bases[0].(map[string]any); ok {
				size, _ = b["params_b"].(float64)
			}
		}
		if fault == "guesses" {
			size = 70 // a size it never tried
		}
		switch {
		case fault == "no_gpu": // a GPU build on a machine with none
			emit(map[string]any{"t": "error", "code": "selftest_failed", "reason": "no_gpu", "detail": "no NVIDIA GPU is visible"})
			os.Exit(1)
		case fault == "always_fails":
			emit(map[string]any{"t": "error", "code": "selftest_failed", "reason": "other", "detail": "no reason"})
			os.Exit(1)
		case kind == "train" && fault == "claims_extra": // a run size it never proved
			emit(map[string]any{"t": "result", "proved": []string{"train"}, "train_up_to_b": size, "run_up_to_b": size, "first_word_ms": 100})
		case kind == "train":
			emit(map[string]any{"t": "result", "proved": []string{"train"}, "train_up_to_b": size, "run_up_to_b": nil, "first_word_ms": nil})
		default:
			emit(map[string]any{"t": "result", "proved": []string{"run"}, "train_up_to_b": nil, "run_up_to_b": size, "first_word_ms": 420})
		}
	case "train":
		train(req, stop)
	case "merge":
		merge(req)
	case "serve":
		serve(req, stop)
	}
}

func train(req map[string]any, stop chan struct{}) {
	settings, _ := req["settings"].(map[string]any)
	for k := range settings {
		if k != "epochs" && k != "learning_rate" && fault != "accepts_unknown_setting" {
			emit(map[string]any{"t": "error", "code": "bad_request", "message": "unknown setting " + k})
			if fault == "error_exit0" {
				os.Exit(0)
			}
			os.Exit(1)
		}
	}
	if fault == "no_gpu" || fault == "no_gpu_train_only" { // _train_only: the self-test wrongly passed
		emit(map[string]any{"t": "error", "code": "no_gpu", "message": "built for NVIDIA GPUs; none here"})
		os.Exit(1)
	}
	if fault == "leaks_prompt" || fault == "leaks_early" {
		b, _ := os.ReadFile(req["dataset_path"].(string))
		fmt.Fprintln(os.Stderr, "example:", string(b))
		if fault == "leaks_early" { // then enough noise to push it out of any short tail
			fmt.Fprintln(os.Stderr, strings.Repeat("loading weights ... ok\n", 2000))
		}
	}
	if fault == "floods" {
		for i := 0; i < 2000; i++ {
			emit(map[string]any{"t": "metric", "step": 0, "loss": 1.0})
		}
	}
	if fault == "long_line" {
		fmt.Println(`{"v":1,"t":"metric","pad":"` + strings.Repeat("x", 5<<20) + `"}`)
	}
	if fault == "leaves_child" { // a worker that keeps our standard output open and outlives us
		child := exec.Command("sleep", "30")
		child.Stdout, child.Stderr = os.Stdout, os.Stderr
		_ = child.Start()
		_ = os.WriteFile(filepath.Join(req["output_dir"].(string), "child.pid"), []byte(fmt.Sprint(child.Process.Pid)), 0o644)
	}
	out := req["output_dir"].(string)
	start := 0
	if from, ok := req["resume_from"].(string); ok && from != "" {
		b, _ := os.ReadFile(filepath.Join(from, "step"))
		fmt.Sscan(string(b), &start)
	}
	total := 10
	for step := start + 1; step <= total; step++ {
		select {
		case <-stop:
			if fault == "leaks_on_stop" { // quiet while training, careless while saving
				b, _ := os.ReadFile(req["dataset_path"].(string))
				fmt.Fprintln(os.Stderr, "saving at example:", string(b))
			}
			ck := filepath.Join(out, "checkpoint")
			_ = os.MkdirAll(ck, 0o755)
			_ = os.WriteFile(filepath.Join(ck, "step"), []byte(fmt.Sprint(step-1)), 0o644)
			emit(map[string]any{"t": "checkpoint", "dir": ck, "step": step - 1})
			emit(map[string]any{"t": "error", "code": "stopped", "message": "stopped on request"})
			os.Exit(1)
		case <-time.After(150 * time.Millisecond):
		}
		p := 10 + step*8
		if fault == "progress_down" && step == 5 {
			p = 1
		}
		emit(map[string]any{"t": "progress", "state": "training", "progress": p, "step": step, "total_steps": total})
		emit(map[string]any{"t": "metric", "step": step, "loss": 2.0 / float64(step)})
	}
	if fault == "no_final" {
		os.Exit(0)
	}
	dir := filepath.Join(out, "adapter")
	_ = os.MkdirAll(dir, 0o755)
	_ = os.WriteFile(filepath.Join(dir, "adapter_model.safetensors"), []byte("x"), 0o644)
	_ = os.WriteFile(filepath.Join(dir, "adapter_config.json"), []byte("{}"), 0o644)
	emit(map[string]any{"t": "result", "adapter": map[string]any{"format": "peft-safetensors", "dir": dir,
		"files": []string{"adapter_model.safetensors", "adapter_config.json"}}, "train_loss": 0.2, "tokens_seen": 1000})
}

// decision is a base-free, stepless trainer, as train-decision's LightGBM is. Faults: wants_base (its self-test
// claims a base size it was not given), claims_zero (train_up_to_b 0, neither null nor a base) and leaks_prompt
// (it prints its bundle).
func decision(verb string, req map[string]any, stop chan struct{}) {
	switch verb {
	case "describe":
		emit(map[string]any{"t": "describe", "name": "fake-decision", "kind": "train", "version": "0.0.1",
			"adapter_formats": []string{"decision-lightgbm"}, "methods": []string{"lightgbm"}, "resumable": false})
	case "selftest":
		res := map[string]any{"t": "result", "proved": []string{"train"}, "train_up_to_b": nil, "run_up_to_b": nil,
			"first_word_ms": nil}
		if fault == "wants_base" {
			res["train_up_to_b"] = 4
		}
		if fault == "claims_zero" {
			res["train_up_to_b"] = 0
		}
		emit(res)
	case "train":
		settings, _ := req["settings"].(map[string]any)
		switch b, _ := os.ReadFile(fmt.Sprint(req["dataset_path"])); {
		case req["method"] != "lightgbm":
			emit(map[string]any{"t": "error", "code": "unsupported_method", "message": "this pack trains lightgbm"})
			os.Exit(1)
		case req["base"] != nil:
			emit(map[string]any{"t": "error", "code": "bad_request", "message": "lightgbm uses no base"})
			os.Exit(1)
		case len(settings) > 0:
			emit(map[string]any{"t": "error", "code": "bad_request", "message": "settings travel in the bundle"})
			os.Exit(1)
		case !strings.Contains(string(b), `"kind": "ligax.decision-train-bundle"`):
			emit(map[string]any{"t": "error", "code": "bad_request", "message": "the dataset is not a train bundle"})
			os.Exit(1)
		}
		if fault == "leaks_prompt" {
			b, _ := os.ReadFile(fmt.Sprint(req["dataset_path"]))
			fmt.Fprintln(os.Stderr, "bundle:", string(b))
		}
		emit(map[string]any{"t": "progress", "state": "preparing", "progress": 5})
		emit(map[string]any{"t": "progress", "state": "training", "progress": 20})
		select {
		case <-stop:
			emit(map[string]any{"t": "error", "code": "stopped", "message": "stopped on request"})
			os.Exit(1)
		case <-time.After(time.Second):
		}
		dir := filepath.Join(req["output_dir"].(string), "decision")
		_ = os.MkdirAll(dir, 0o755)
		files := []string{"model.txt", "features.json", "metrics.json", "predictions.json"}
		for _, n := range files {
			_ = os.WriteFile(filepath.Join(dir, n), []byte("x"), 0o644)
		}
		emit(map[string]any{"t": "progress", "state": "saving", "progress": 100})
		emit(map[string]any{"t": "result", "adapter": map[string]any{"format": "decision-lightgbm", "dir": dir,
			"files": files}, "train_loss": nil, "eval_loss": nil, "tokens_seen": nil})
	}
}

// merge folds the adapter into the base as train-torch's merge verb does, in name only: two files. Faults:
// merge_wrong_format names gguf for a merged build; merge_runs_code lists a .py file; merge_accepts_any takes a
// kind it does not make.
func merge(req map[string]any) {
	kind, _ := req["kind"].(string)
	if kind != "merged" && fault != "merge_accepts_any" {
		code := "bad_request"
		if kind == "compact" {
			code = "unsupported_kind"
		}
		emit(map[string]any{"t": "error", "code": code, "message": "not a kind this pack makes"})
		os.Exit(1)
	}
	emit(map[string]any{"t": "progress", "state": "building", "progress": 10})
	dir := filepath.Join(req["output_dir"].(string), "merged")
	_ = os.MkdirAll(dir, 0o755)
	files := []string{"model.safetensors", "config.json"}
	if fault == "merge_runs_code" {
		files = append(files, "modeling.py")
	}
	for _, n := range files {
		_ = os.WriteFile(filepath.Join(dir, n), []byte("x"), 0o644)
	}
	format := "merged-safetensors"
	if fault == "merge_wrong_format" {
		format = "gguf"
	}
	emit(map[string]any{"t": "progress", "state": "saving", "progress": 100})
	emit(map[string]any{"t": "result", "output": map[string]any{"format": format, "dir": dir, "files": files}})
}

func serve(req map[string]any, stop chan struct{}) {
	ln, err := net.Listen("tcp", fmt.Sprintf("127.0.0.1:%v", req["port"]))
	if err != nil {
		emit(map[string]any{"t": "error", "code": "failed", "message": "port taken"})
		os.Exit(1)
	}
	mux := http.NewServeMux()
	mux.HandleFunc("POST /v1/chat/completions", func(w http.ResponseWriter, r *http.Request) {
		if fault == "leaks_prompt" {
			var b map[string]any
			_ = json.NewDecoder(r.Body).Decode(&b)
			fmt.Fprintln(os.Stderr, "chat:", b)
		}
		w.Header().Set("Content-Type", "text/event-stream")
		fmt.Fprint(w, "data: {\"choices\":[{\"delta\":{\"content\":\"hi\"}}]}\n\ndata: [DONE]\n\n")
	})
	go http.Serve(ln, mux)
	emit(map[string]any{"t": "ready", "port": req["port"]})
	<-stop
	os.Exit(0)
}
