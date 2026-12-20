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

	if e.GOOS != "linux" {
		// It joins and reports, so LigaX can see it; training and serving here come later.
		add(Note, "On this system the program only reports; it takes no work yet.",
			"Use a Linux machine to train and serve; Windows and Mac follow in a later version.")
	}
	if err := writable(e.StateDir); err != nil {
		add(Stop, fmt.Sprintf("The program cannot write its folder %s.", e.StateDir),
			"Run it as the user who owns that folder, or set LIGAX_NODE_STATE to a folder that user can write.")
	}
	if _, err := policy.Load(e.PolicyPath); err != nil {
		add(Stop, "The policy file cannot be read: "+err.Error()+".",
			"Fix that line, or remove the file to have no limits.")
	}
	if e.GOOS == "linux" && !e.Exists("/run/systemd/system") {
		add(Note, "systemd is not running, so the program cannot start itself with the machine.",
			"Join with --no-service and start `ligax-node run` some other way.")
	}
	if _, err := e.LookPath("nvidia-smi"); err != nil {
		add(Note, "No NVIDIA GPU was found (nvidia-smi is missing).",
			"Install NVIDIA's driver for this GPU; this program never installs or changes it.")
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
