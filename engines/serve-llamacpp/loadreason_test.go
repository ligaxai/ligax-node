package main

import (
	"strings"
	"testing"
)

func TestLoadReason(t *testing.T) {
	// Real llama-server b13368 output for a file that is not a GGUF (trimmed).
	bad := `0.00.077.753 E gguf_init_from_reader: failed to read header
0.00.081.858 I srv    load_model: loading model '/Users/someone/models/bad.gguf'
0.00.083.217 E llama_model_load: error loading model: llama_model_loader: failed to load model from /Users/someone/models/bad.gguf
0.07.867.390 E srv  server_run_i: exiting due to model loading error`
	code, msg := loadReason(bad, []string{"/Users/someone/models/bad.gguf"})
	if code != "failed" || !strings.Contains(msg, "failed to read header") || strings.Contains(msg, "someone") {
		t.Fatalf("%s %q", code, msg)
	}

	oom := `0.01.000.000 E ggml_backend_cuda_buffer_type_alloc_buffer: allocating 9000.00 MiB on device 0: cudaMalloc failed: out of memory
0.01.000.100 E llama_model_load: error loading model: unable to allocate CUDA0 buffer`
	if code, _ := loadReason(oom, nil); code != "out_of_memory" {
		t.Fatalf("a model that does not fit is out_of_memory, got %s", code)
	}

	// A warning about pinned memory is not a model that does not fit.
	warn := `0.01.000.000 W ggml_backend_cuda_host_malloc: failed to allocate 512.00 MiB of pinned memory
0.01.000.100 E llama_model_load: error loading model: unknown model architecture: 'x'`
	if code, _ := loadReason(warn, nil); code != "failed" {
		t.Fatalf("a pinned-memory warning is not out_of_memory, got %s", code)
	}
	// Paths the pack did not pass are cut to names too.
	dll := `0.00.001.000 E load_backend: failed to load C:\Users\someone\AppData\pack\ggml-cuda.dll from /Users/someone/x/libggml.dylib`
	if _, msg := loadReason(dll, nil); strings.Contains(msg, "someone") || !strings.Contains(msg, "ggml-cuda.dll") {
		t.Fatalf("%q", msg)
	}
	// Ordinary slashes stay; a folder with a space is still cut.
	for in, want := range map[string]string{
		"E x: 42 tokens/s for meta-llama/Llama-3 (1/2)":              "42 tokens/s for meta-llama/Llama-3 (1/2)",
		`E x: no backend in C:\Users\Jane Doe\AppData\ggml-cuda.dll`: "no backend in ggml-cuda.dll",
		"E x: see https://github.com/ggml-org/llama.cpp/issues":      "see https://github.com/ggml-org/llama.cpp/issues",
		"E x: missing /Users/Jane Doe/Library/ligax/lib.dylib":       "missing lib.dylib",
	} {
		if _, msg := loadReason(in, nil); !strings.HasSuffix(msg, want) || strings.Contains(msg, "Jane") {
			t.Fatalf("%q -> %q, want ...%q", in, msg, want)
		}
	}
	if _, msg := loadReason("", nil); !strings.HasSuffix(msg, "no output") {
		t.Fatalf("%q", msg)
	}
	if _, msg := loadReason("plain last words\n", nil); !strings.HasSuffix(msg, "plain last words") {
		t.Fatalf("%q", msg)
	}
}
