package check

import (
	"context"
	"errors"
	"os"
	"path/filepath"
	"strings"
	"testing"
)

func env(t *testing.T) Env {
	free := uint64(100 << 30)
	return Env{GOOS: "linux", StateDir: t.TempDir(), PolicyPath: filepath.Join(t.TempDir(), "p.yaml"),
		LookPath: func(s string) (string, error) { return "/usr/bin/" + s, nil },
		Exists:   func(string) bool { return true }, Memory: 128 << 30, DiskFree: &free}
}

func TestAReadyMachineHasNoProblems(t *testing.T) {
	if ps := Run(context.Background(), env(t)); len(ps) != 0 {
		t.Fatal(ps)
	}
}

func TestEveryProblemSaysItsFix(t *testing.T) {
	e := env(t)
	e.GOOS = "darwin"
	e.LookPath = func(string) (string, error) { return "", errors.New("no") }
	e.Exists = func(string) bool { return false }
	e.Memory = 8 << 30
	low := uint64(5 << 30)
	e.DiskFree = &low
	os.WriteFile(e.PolicyPath, []byte("allow_all: true\n"), 0o600)
	e.Reach = func(context.Context) error { return errors.New("connection refused") }
	ps := Run(context.Background(), e)
	if !Stops(ps) || len(ps) != 5 || ps[0].Level != Note || !strings.Contains(ps[0].Text, "sandbox-exec") {
		t.Fatalf("%d problems: %v", len(ps), ps)
	}
	for _, p := range ps {
		if p.Text == "" || p.Fix == "" || strings.Contains(p.String(), "\n") {
			t.Errorf("not one plain line with a fix: %q", p)
		}
	}
	if Stops([]Problem{{Level: Note}}) {
		t.Fatal("a note stopped the join")
	}
}

// A Mac and Windows take work now: a ready Mac has nothing to fix and is never told to get an NVIDIA GPU,
// and a Windows or Linux machine without one is told it can still serve.
func TestEachSystemIsJudgedByWhatItRunsOn(t *testing.T) {
	mac := env(t)
	mac.GOOS = "darwin"
	mac.LookPath = func(s string) (string, error) {
		if s == "nvidia-smi" {
			return "", errors.New("no")
		}
		return "/usr/bin/" + s, nil
	}
	if ps := Run(context.Background(), mac); len(ps) != 0 {
		t.Fatalf("a ready Mac: %v", ps)
	}
	for _, goos := range []string{"windows", "linux"} {
		e := env(t)
		e.GOOS = goos
		e.LookPath = func(s string) (string, error) {
			if s == "nvidia-smi" {
				return "", errors.New("no")
			}
			return "/usr/bin/" + s, nil
		}
		ps := Run(context.Background(), e)
		if len(ps) != 1 || ps[0].Level != Note || !strings.Contains(ps[0].Text, "can serve small models") {
			t.Fatalf("%s without a GPU: %v", goos, ps)
		}
	}
}
