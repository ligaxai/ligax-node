// Package check is `ligax-node check`: what stands between this machine and working for LigaX, one
// plain line per problem with its fix (R1.5). It runs before a join and changes nothing.
package check

import (
	"context"
	"errors"
	"fmt"
	"os"
	"path/filepath"

	"github.com/ligaxai/ligax-node/internal/policy"
)

// A Stop problem keeps the machine from joining; a Note is worth knowing but does not.
const (
	Stop = "stop"
	Note = "note"
)

type Problem struct {
	Level string
	Text  string
	Fix   string
}

func (p Problem) String() string { return p.Text + " " + p.Fix }

// Env is what the checks look at; tests fill it in.
type Env struct {
	GOOS       string
	StateDir   string
	PolicyPath string
	LookPath   func(string) (string, error)
	Exists     func(string) bool
	// Memory is the machine's whole memory in bytes, 0 when unknown; DiskFree the state folder's.
	Memory   uint64
	DiskFree *uint64
	// Driver is the NVIDIA driver version nvidia-smi reports, "" when there is none or it cannot say.
	Driver string
	// Reach tries the Wedge address; nil when none is given yet.
	Reach func(ctx context.Context) error
}

// SmallestBase is the memory the smallest base model needs to train here (4B, LoRA; D15).
const SmallestBase = 17 << 30

// FreeDisk is what one base model and its saved runs take.
const FreeDisk = 40 << 30

func Run(ctx context.Context, e Env) []Problem {
	var ps []Problem
	add := func(level, text, fix string) { ps = append(ps, Problem{level, text, fix}) }

	if e.GOOS == "darwin" {
		// A Mac runs every pack in /usr/bin/sandbox-exec's sandbox, and none without it (SECURITY.md;
		// the runner uses that path, never one found on PATH).
		if !e.Exists("/usr/bin/sandbox-exec") {
			add(Note, "This Mac has no sandbox-exec, so it can join but runs no training or model.",
				"Use a Mac with macOS's own /usr/bin/sandbox-exec in place.")
		}
	}
	if err := writable(e.StateDir); err != nil {
		add(Stop, fmt.Sprintf("The program cannot write its folder %s.", e.StateDir),
			"Run it as the user who owns that folder, or set LIGAX_NODE_STATE to a folder that user can write.")
	}
	if f, err := policy.LoadFile(e.PolicyPath); err != nil {
		add(Stop, "The policy file cannot be read: "+err.Error()+".",
			"Fix that line, or remove the file to have no limits.")
	} else if _, problem := f.Effective(); problem != "" {
		// A note, not a stop: the machine can join and answer chats; it trains nothing until it is fixed.
		add(Note, "The box training lock the policy file names cannot be used: "+problem+", so this machine trains nothing.",
			"Make the file (or its folder) readable by every LigaX program's user, or remove box_train_lock.")
	}
	if e.GOOS == "linux" && !e.Exists("/run/systemd/system") {
		add(Note, "systemd is not running, so the program cannot start itself with the machine.",
			"Join with --no-service and start `ligax-node run` some other way.")
	}
	// A Mac trains and serves on its own GPU (Metal); elsewhere training needs an NVIDIA one, and a machine
	// without one can still serve small models on its processor (AT-14).
	if e.GOOS != "darwin" {
		if _, err := e.LookPath("nvidia-smi"); err != nil {
			add(Note, "No NVIDIA GPU was found (nvidia-smi is missing): this machine can serve small models but not train.",
				"If it has an NVIDIA GPU, install NVIDIA's driver for it; this program never installs or changes it.")
		}
	}
	if p := DriverProblem(e.Driver); p != nil {
		ps = append(ps, *p)
	}
	if n := Needs(e); n.Docker {
		add(Note, "Docker is not installed; training and serving run in it.",
			"`ligax-node check` in a terminal offers to install it, or install Docker Engine yourself.")
	} else if n.Toolkit {
		add(Note, "NVIDIA's Container Toolkit is not installed; without it Docker cannot give a pack the GPU.",
			"`ligax-node check` in a terminal offers to install it, or follow NVIDIA's install guide.")
	}
	if e.Memory > 0 && e.Memory < SmallestBase {
		add(Note, fmt.Sprintf("This machine has %.0f GiB of memory; the smallest model needs 17 GiB to train.",
			float64(e.Memory)/(1<<30)), "It can still serve small models.")
	}
	if e.DiskFree != nil && *e.DiskFree < FreeDisk {
		add(Note, fmt.Sprintf("Only %.0f GiB of disk is free.", float64(*e.DiskFree)/(1<<30)),
			"Free 40 GiB or more for one model and its saved runs.")
	}
	if e.Reach != nil {
		if err := e.Reach(ctx); err != nil {
			add(Stop, "LigaX cannot be reached: "+err.Error()+".",
				"Allow outgoing HTTPS (port 443) from this machine; nothing needs to come in.")
		}
	}
	return ps
}

// Stops says whether any problem keeps the machine from joining.
func Stops(ps []Problem) bool {
	for _, p := range ps {
		if p.Level == Stop {
			return true
		}
	}
	return false
}

func writable(dir string) error {
	if err := os.MkdirAll(dir, 0o700); err != nil {
		return err
	}
	f, err := os.CreateTemp(dir, ".check-*")
	if err != nil {
		return err
	}
	name := f.Name()
	f.Close()
	if filepath.Dir(name) != filepath.Clean(dir) {
		return errors.New("unexpected temp path")
	}
	return os.Remove(name)
}
