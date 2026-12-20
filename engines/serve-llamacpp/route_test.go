package main

import (
	"encoding/json"
	"errors"
	"os"
	"path/filepath"
	"testing"
)

func files(t *testing.T) (base string, adapterDir string) {
	t.Helper()
	dir := t.TempDir()
	base = filepath.Join(dir, "base.gguf")
	if err := os.WriteFile(base, []byte("GGUF"), 0o644); err != nil {
		t.Fatal(err)
	}
	adapterDir = filepath.Join(dir, "ft-1")
	if err := os.MkdirAll(adapterDir, 0o755); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(adapterDir, "adapter.gguf"), []byte("GGUF"), 0o644); err != nil {
		t.Fatal(err)
	}
	return base, adapterDir
}

func request(t *testing.T, v map[string]any) []byte {
	t.Helper()
	b, _ := json.Marshal(v)
	return b
}

func TestParseRequest(t *testing.T) {
	base, ad := files(t)
	ok := map[string]any{"v": 1, "port": 9412, "base": map[string]any{"repo_id": "Qwen/Qwen3-1.7B", "path": base},
		"adapters": []any{map[string]any{"name": "ft-1", "format": "gguf-lora", "dir": ad}}, "extra": true}
	if _, err := ParseRequest(request(t, ok)); err != nil {
		t.Fatalf("a good request was refused: %v", err)
	}
	// A folder holding exactly one GGUF is a base too; two is ambiguous and refused.
	ok["base"] = map[string]any{"repo_id": "b", "path": filepath.Dir(base)}
	if _, err := ParseRequest(request(t, ok)); err != nil {
		t.Fatalf("a folder with one .gguf must pass: %v", err)
	}
	if err := os.WriteFile(filepath.Join(filepath.Dir(base), "other.gguf"), []byte("GGUF"), 0o644); err != nil {
		t.Fatal(err)
	}
	if _, err := ParseRequest(request(t, ok)); err == nil {
		t.Fatal("a folder with two .gguf files must not pass")
	}
}

func TestRefusals(t *testing.T) {
	base, ad := files(t)
	hf := t.TempDir() // a Hugging Face folder: safetensors, no GGUF
	if err := os.WriteFile(filepath.Join(hf, "model.safetensors"), []byte("x"), 0o644); err != nil {
		t.Fatal(err)
	}
	cases := map[string]struct {
		req  map[string]any
		code string
	}{
		"no base file":  {map[string]any{"port": 9412, "base": map[string]any{"path": filepath.Join(t.TempDir(), "x.gguf")}}, "base_missing"},
		"base not gguf": {map[string]any{"port": 9412, "base": map[string]any{"path": hf}}, "base_missing"},
		"low port":      {map[string]any{"port": 80, "base": map[string]any{"path": base}}, "bad_request"},
		"inner low":     {map[string]any{"port": 9412, "inner_port": 80, "base": map[string]any{"path": base}}, "bad_request"},
		"inner = port":  {map[string]any{"port": 9412, "inner_port": 9412, "base": map[string]any{"path": base}}, "bad_request"},
		"peft adapter": {map[string]any{"port": 9412, "base": map[string]any{"path": base},
			"adapters": []any{map[string]any{"name": "a", "format": "peft-safetensors", "dir": ad}}}, "bad_request"},
		"twice": {map[string]any{"port": 9412, "base": map[string]any{"path": base},
			"adapters": []any{map[string]any{"name": "a", "format": "gguf-lora", "dir": ad},
				map[string]any{"name": "a", "format": "gguf-lora", "dir": ad}}}, "bad_request"},
		"odd name": {map[string]any{"port": 9412, "base": map[string]any{"path": base},
			"adapters": []any{map[string]any{"name": "../x y", "format": "gguf-lora", "dir": ad}}}, "bad_request"},
		"name is the base": {map[string]any{"port": 9412, "base": map[string]any{"repo_id": "a", "path": base},
			"adapters": []any{map[string]any{"name": "a", "format": "gguf-lora", "dir": ad}}}, "bad_request"},
	}
	for name, c := range cases {
		t.Run(name, func(t *testing.T) {
			_, err := ParseRequest(request(t, c.req))
			var p *Problem
			if !errors.As(err, &p) || p.Code != c.code {
				t.Fatalf("want %s, got %v", c.code, err)
			}
		})
	}
}

func TestRewrite(t *testing.T) {
	rt := NewRouter(Request{Base: Base{RepoID: "Qwen/Qwen3-1.7B"},
		Adapters: []Adapter{{Name: "ft-a"}, {Name: "ft-b"}}})
	read := func(b []byte) []map[string]float64 {
		var m struct {
			Lora []map[string]float64 `json:"lora"`
		}
		_ = json.Unmarshal(b, &m)
		return m.Lora
	}

	out, err := rt.Rewrite([]byte(`{"model":"ft-b","messages":[],"lora":[{"id":0,"scale":5}]}`))
	if err != nil {
		t.Fatal(err)
	}
	got := read(out)
	if len(got) != 2 || got[0]["scale"] != 0 || got[1]["scale"] != 1 || got[1]["id"] != 1 {
		t.Fatalf("ft-b must get adapter 1 only, and the caller's own lora is replaced: %v", got)
	}

	out, err = rt.Rewrite([]byte(`{"model":"Qwen/Qwen3-1.7B","stream":true}`))
	if err != nil {
		t.Fatal(err)
	}
	for _, l := range read(out) {
		if l["scale"] != 0 {
			t.Fatalf("the base gets no adapter: %v", read(out))
		}
	}
	var keep map[string]any
	_ = json.Unmarshal(out, &keep)
	if keep["stream"] != true {
		t.Fatal("the rest of the body is kept")
	}

	for _, body := range []string{`{"model":"ft-c"}`, `{}`, `{"model":""}`} {
		if _, err := rt.Rewrite([]byte(body)); !errors.Is(err, ErrUnknownModel) {
			t.Fatalf("%s: want unknown model, got %v", body, err)
		}
	}
	for _, body := range []string{`[]`, `null`, `{"model":3}`, `nope`} {
		if _, err := rt.Rewrite([]byte(body)); !errors.Is(err, ErrBadBody) {
			t.Fatalf("%s: want bad body, got %v", body, err)
		}
	}
}

// Tool calls are llama-server's (--jinja and the model's own template): the router must hand every
// tool field on exactly as sent.
func TestRewriteKeepsTools(t *testing.T) {
	rt := NewRouter(Request{Base: Base{RepoID: "b"}, Adapters: []Adapter{{Name: "ft-a", Format: FormatGGUF}}})
	in := `{"model":"ft-a","messages":[{"role":"user","content":"hi"}],` +
		`"tools":[{"type":"function","function":{"name":"lookup","parameters":{"type":"object","properties":{"id":{"type":"string"}}}}}],` +
		`"tool_choice":"auto","parallel_tool_calls":false}`
	out, err := rt.Rewrite([]byte(in))
	if err != nil {
		t.Fatal(err)
	}
	var a, b map[string]any
	_ = json.Unmarshal([]byte(in), &a)
	_ = json.Unmarshal(out, &b)
	for _, k := range []string{"tools", "tool_choice", "parallel_tool_calls", "messages"} {
		x, _ := json.Marshal(a[k])
		y, _ := json.Marshal(b[k])
		if string(x) != string(y) {
			t.Fatalf("%s changed: %s -> %s", k, x, y)
		}
	}
}
