package conformance

import (
	"context"
	"encoding/json"
	"os"
	"os/exec"
	"path/filepath"
	"runtime"
	"strings"
	"testing"
	"time"

	"github.com/ligaxai/ligax-node/engine"
)

var fakeBin string

func TestMain(m *testing.M) {
	dir, err := os.MkdirTemp("", "fakepack-")
	if err != nil {
		panic(err)
	}
	fakeBin = filepath.Join(dir, "fakepack")
	if runtime.GOOS == "windows" {
		fakeBin += ".exe"
	}
	if out, err := exec.Command("go", "build", "-o", fakeBin, "../internal/fakepack").CombinedOutput(); err != nil {
		panic(string(out))
	}
	code := m.Run()
	_ = os.RemoveAll(dir)
	os.Exit(code)
}

func fake(t *testing.T, kind, fault string) Options {
	return Options{
		Pack: engine.Pack{Command: []string{fakeBin}, Grace: 2 * time.Second,
			Env: append(os.Environ(), "FAKEPACK_KIND="+kind, "FAKEPACK_FAULT="+fault)},
		Base:       Base{RepoID: "Qwen/Qwen3-0.6B", Revision: "r", Path: t.TempDir(), ParamsB: 0.6},
		Settings:   map[string]any{"epochs": 1},
		Timeout:    time.Minute,
		StopWithin: 2 * time.Second,
		Port:       39400 + len(fault),
		WorkDir:    t.TempDir(),
	}
}

func TestAGoodPackPasses(t *testing.T) {
	for _, kind := range []string{"train", "serve"} {
		t.Run(kind, func(t *testing.T) {
			r := Verify(context.Background(), fake(t, kind, ""))
			if f := r.Failed(); len(f) > 0 {
				t.Fatalf("failed: %+v", f)
			}
			if kind == "train" && len(r) != 6 { // describe, selftest, train, unknown setting, stop, resume
				t.Fatalf("ran %d checks: %+v", len(r), r)
			}
		})
	}
}

// Each broken pack must be caught, by the check that names the rule it broke.
func TestBrokenPacksAreCaught(t *testing.T) {
	cases := []struct{ kind, fault, check string }{
		{"train", "bad_format", "describe"},
		{"train", "no_final", "train: final event"},
		{"train", "progress_down", "train: progress"},
		{"train", "accepts_unknown_setting", "unknown setting refused"},
		{"train", "leaks_prompt", "train: privacy"},
		{"train", "ignores_stop", "stop"},
		{"serve", "leaks_prompt", "serve: privacy"},
	}
	for _, c := range cases {
		t.Run(c.kind+"/"+c.fault, func(t *testing.T) {
			r := Verify(context.Background(), fake(t, c.kind, c.fault))
			for _, f := range r.Failed() {
				if f.Check == c.check {
					return
				}
			}
			t.Fatalf("not caught by %q: %+v", c.check, r)
		})
	}
}

// TestPack checks a real pack. See the package comment.
func TestPack(t *testing.T) {
	cmdJSON, baseJSON := os.Getenv("LIGAX_PACK"), os.Getenv("LIGAX_PACK_BASE")
	if cmdJSON == "" {
		t.Skip("set LIGAX_PACK and LIGAX_PACK_BASE to check a real pack")
	}
	var o Options
	if err := json.Unmarshal([]byte(cmdJSON), &o.Pack.Command); err != nil {
		t.Fatalf("LIGAX_PACK is a JSON array: %v", err)
	}
	if err := json.Unmarshal([]byte(baseJSON), &o.Base); err != nil {
		t.Fatalf("LIGAX_PACK_BASE: %v", err)
	}
	if s := os.Getenv("LIGAX_PACK_SETTINGS"); s != "" {
		_ = json.Unmarshal([]byte(s), &o.Settings)
	}
	o.Pack.Env = os.Environ()
	for _, f := range Verify(context.Background(), o) {
		if f.OK {
			t.Logf("pass  %s", f.Check)
		} else {
			t.Errorf("FAIL  %s: %s", f.Check, strings.TrimSpace(f.Detail))
		}
	}
}
