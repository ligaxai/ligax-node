package main

import (
	"encoding/json"
	"errors"
	"fmt"
	"os"
	"path/filepath"
	"regexp"
	"strings"
)

// Request is a serve request (engine/SPEC.md, "serve"). Unknown fields are ignored (rule 1).
type Request struct {
	V        int       `json:"v"`
	Base     Base      `json:"base"`
	Adapters []Adapter `json:"adapters"`
	Port     int       `json:"port"`
	// InnerPort, when sent, is the port llama-server listens on behind this pack's own; the program picks
	// it so a Mac sandbox can allow exactly the two (engine/SPEC.md, "serve"). Without it a free one is used.
	InnerPort int `json:"inner_port"`
	// MemoryCapBytes is the most the pack may use. llama.cpp has no cap of its own, so a base whose
	// file is larger is refused before anything loads (SPEC rule 8); the program's guard is the second line.
	MemoryCapBytes int64 `json:"memory_cap_bytes"`
}

// Base is the base model: for this pack, one GGUF file (`path`).
type Base struct {
	RepoID   string  `json:"repo_id"`
	Revision string  `json:"revision"`
	Path     string  `json:"path"`
	ParamsB  float64 `json:"params_b"`
}

// Adapter is one fine-tuned model to serve beside the base.
type Adapter struct {
	// Name is what a chat asks for in `model` (Wedge's served name).
	Name   string `json:"name"`
	Format string `json:"format"`
	Dir    string `json:"dir"`
}

// FormatGGUF is the only adapter format llama-server loads. Converting from PEFT or MLX is a separate,
// tested step (lane 2 R6a.4, `adapters/`), never done here.
const FormatGGUF = "gguf-lora"

// MaxAdapters bounds how many fine-tuned models one server holds (each costs memory and start time).
const MaxAdapters = 16

var safeName = regexp.MustCompile(`^[A-Za-z0-9][A-Za-z0-9._:/-]{0,127}$`)

// Problem is a refusal with one of SPEC's error codes.
type Problem struct {
	Code    string
	Message string
}

func (p *Problem) Error() string { return p.Code + ": " + p.Message }

func bad(format string, a ...any) *Problem {
	return &Problem{Code: "bad_request", Message: fmt.Sprintf(format, a...)}
}

// ParseRequest reads and checks a serve request. Paths must exist (the program downloaded them, SPEC
// rule 7); a missing base is `base_missing`, everything else wrong is `bad_request`.
func ParseRequest(line []byte) (Request, error) {
	var r Request
	if err := json.Unmarshal(line, &r); err != nil {
		return r, bad("the request is not JSON")
	}
	if r.Port < 1024 || r.Port > 65535 {
		return r, bad("port %d is not a user port", r.Port)
	}
	if err := checkInner(r.InnerPort, r.Port); err != nil {
		return r, err
	}
	if r.Base.Path == "" {
		return r, bad("base.path is missing")
	}
	if _, err := BaseFile(r.Base.Path); err != nil {
		return r, err
	}
	if len(r.Adapters) > MaxAdapters {
		return r, bad("at most %d adapters", MaxAdapters)
	}
	seen := map[string]bool{r.Base.RepoID: true}
	for i, a := range r.Adapters {
		if !safeName.MatchString(a.Name) {
			return r, bad("adapter %d has no usable name", i)
		}
		if seen[a.Name] {
			return r, bad("adapter name %q is used twice", a.Name)
		}
		seen[a.Name] = true
		if a.Format != FormatGGUF {
			return r, bad("adapter %q is %q; this pack serves %s only", a.Name, a.Format, FormatGGUF)
		}
		if _, err := AdapterFile(a.Dir); err != nil {
			return r, err
		}
	}
	return r, nil
}

// BaseFile is the GGUF file a base path names: the path itself, or the one .gguf file in a folder.
func BaseFile(path string) (string, error) {
	return oneGGUF(path, &Problem{Code: "base_missing", Message: "the base has no GGUF file"})
}

// AdapterFile is the one .gguf file in an adapter's folder.
func AdapterFile(dir string) (string, error) {
	return oneGGUF(dir, bad("an adapter folder must hold exactly one .gguf file"))
}

func oneGGUF(path string, missing *Problem) (string, error) {
	st, err := os.Stat(path)
	if err != nil {
		return "", missing
	}
	if !st.IsDir() {
		if strings.EqualFold(filepath.Ext(path), ".gguf") {
			return path, nil
		}
		return "", missing
	}
	matches, _ := filepath.Glob(filepath.Join(path, "*.gguf"))
	if len(matches) != 1 {
		return "", missing
	}
	return matches[0], nil
}

// Router maps the `model` a chat asks for to llama-server's per-request adapters. The base answers to
// its repo id; each adapter to its name and nothing else. llama-server holds every adapter loaded but
// applied to no request (`--lora-init-without-apply`), so a chat gets exactly the one it named.
type Router struct {
	base     string
	adapters map[string]int // name → llama-server's adapter id (its order on the command line)
	count    int
}

// NewRouter builds the routes for one serve request.
func NewRouter(r Request) Router {
	ids := make(map[string]int, len(r.Adapters))
	for i, a := range r.Adapters {
		ids[a.Name] = i
	}
	return Router{base: r.Base.RepoID, adapters: ids, count: len(r.Adapters)}
}

// ErrUnknownModel is a chat for a model this server does not hold.
var ErrUnknownModel = errors.New("unknown model")

// ErrBadBody is a chat body that is not a JSON object.
var ErrBadBody = errors.New("bad body")

// Rewrite returns the body to send to llama-server: the caller's, with `lora` set by this pack. A
// caller never chooses adapters or scales itself, so it cannot reach another model's adapter.
func (rt Router) Rewrite(body []byte) ([]byte, error) {
	var m map[string]json.RawMessage
	if err := json.Unmarshal(body, &m); err != nil || m == nil {
		return nil, ErrBadBody
	}
	var model string
	if raw, ok := m["model"]; ok {
		if err := json.Unmarshal(raw, &model); err != nil {
			return nil, ErrBadBody
		}
	}
	chosen := -1
	switch id, ok := rt.adapters[model]; {
	case ok:
		chosen = id
	case model == rt.base && rt.base != "":
	default:
		return nil, ErrUnknownModel
	}
	// Every adapter is listed: the chosen one at strength 1, the rest at 0, so nothing earlier in
	// llama-server's state carries over into this answer.
	lora := make([]map[string]any, rt.count)
	for i := range lora {
		scale := 0.0
		if i == chosen {
			scale = 1.0
		}
		lora[i] = map[string]any{"id": i, "scale": scale}
	}
	b, _ := json.Marshal(lora)
	m["lora"] = b
	return json.Marshal(m)
}

// checkInner checks an inner_port: none (0), or a user port other than the pack's own.
func checkInner(inner, port int) *Problem {
	if inner == 0 {
		return nil
	}
	if inner < 1024 || inner > 65535 || inner == port {
		return bad("inner_port %d is not a user port of its own", inner)
	}
	return nil
}
