// Package policy reads the machine's own policy file. It belongs to the machine's administrator, can
// only restrict what LigaX may do here, and LigaX cannot change it. A file this program cannot read
// fully is an error, never "no limits": a typo must not open the machine up.
//
// The format is a strict subset of YAML, one "key: value" a line, so no YAML library is needed:
//
//	# what LigaX may do on this machine
//	no_training: true
//	no_chat: false
//	memory_cap_gb: 8
package policy

import (
	"bufio"
	"bytes"
	"errors"
	"fmt"
	"io"
	"io/fs"
	"math"
	"os"
	"runtime"
	"strconv"
	"strings"

	"github.com/ligaxai/ligax-node/protocol"
)

// Path is where the file lives. LIGAX_NODE_POLICY moves it (tests, and machines without /etc).
func Path() string {
	if p := os.Getenv("LIGAX_NODE_POLICY"); p != "" {
		return p
	}
	if runtime.GOOS == "windows" {
		return `C:\ProgramData\ligax-node\policy.yaml`
	}
	return "/etc/ligax-node/policy.yaml"
}

// maxFile keeps a mistaken path (a log, a disk image) from being read whole.
const maxFile = 64 << 10

// Error is a broken policy file. Reason is what may be sent to LigaX: the line and what is wrong,
// or that the file cannot be read, never the file's path (it can hold a person's user name).
type Error struct {
	Path   string
	Reason string
	Err    error
}

func (e *Error) Error() string { return "policy " + e.Path + ": " + e.Err.Error() }
func (e *Error) Unwrap() error { return e.Err }

// Load reads the file at path. No file: no limits (nil). A file that does not parse: an error that
// names the line.
func Load(path string) (*protocol.Limits, error) {
	f, err := os.Open(path)
	if errors.Is(err, fs.ErrNotExist) {
		return nil, nil
	}
	if err != nil {
		return nil, &Error{path, "the file cannot be opened", err}
	}
	defer f.Close()
	b, err := io.ReadAll(io.LimitReader(f, maxFile+1))
	if err != nil {
		return nil, &Error{path, "the file cannot be read", err}
	}
	if len(b) > maxFile {
		big := fmt.Errorf("larger than %d KiB", maxFile>>10)
		return nil, &Error{path, big.Error(), big}
	}
	lim, err := Parse(b)
	if err != nil {
		// Parse's own words name a line and a setting, never anything from outside the file's keys.
		return nil, &Error{path, err.Error(), err}
	}
	return lim, nil
}

// Parse reads the file's text. Every line is blank, a comment, or one known key; a key may appear
// once. An empty file, or one that only says false, means no limits (nil).
func Parse(text []byte) (*protocol.Limits, error) {
	var lim protocol.Limits
	seen := map[string]bool{}
	sc := bufio.NewScanner(bytes.NewReader(text))
	for n := 1; sc.Scan(); n++ {
		line := strings.TrimSpace(stripComment(sc.Text()))
		if line == "" {
			continue
		}
		key, value, ok := strings.Cut(line, ":")
		key, value = strings.TrimSpace(key), unquote(strings.TrimSpace(value))
		if !ok || key == "" || value == "" {
			return nil, fmt.Errorf("line %d: write it as key: value", n)
		}
		if seen[key] {
			return nil, fmt.Errorf("line %d: %s is set twice", n, key)
		}
		seen[key] = true
		switch key {
		case "no_training", "no_chat":
			on, err := boolean(value)
			if err != nil {
				return nil, fmt.Errorf("line %d: %s must be true or false", n, key)
			}
			if key == "no_training" {
				lim.NoTraining = on
			} else {
				lim.NoChat = on
			}
		case "memory_cap_gb":
			gb, err := strconv.ParseFloat(value, 64)
			// The cap is GiB; 4096 GiB is far past any machine and keeps the bytes in range.
			if err != nil || math.IsNaN(gb) || gb <= 0 || gb > 4096 {
				return nil, fmt.Errorf("line %d: memory_cap_gb must be a number of GiB above 0", n)
			}
			lim.MemoryCap = int64(gb * (1 << 30))
			if lim.MemoryCap < 1<<20 {
				// Rounded to nothing it would read as "no cap": the opposite of what was written.
				return nil, fmt.Errorf("line %d: memory_cap_gb is too small to run anything", n)
			}
		default:
			return nil, fmt.Errorf("line %d: %s is not a setting (no_training, no_chat, memory_cap_gb)", n, key)
		}
	}
	if err := sc.Err(); err != nil {
		return nil, err
	}
	if lim == (protocol.Limits{}) {
		return nil, nil
	}
	return &lim, nil
}

// stripComment drops a "#" comment that starts a line or follows a space, as YAML does.
func stripComment(s string) string {
	for i := 0; i < len(s); i++ {
		if s[i] == '#' && (i == 0 || s[i-1] == ' ' || s[i-1] == '\t') {
			return s[:i]
		}
	}
	return s
}

func unquote(s string) string {
	if len(s) >= 2 && (s[0] == '"' || s[0] == '\'') && s[len(s)-1] == s[0] {
		return s[1 : len(s)-1]
	}
	return s
}

// boolean takes YAML 1.2's true and false only: "yes", "on" and "1" are refused, not guessed.
func boolean(s string) (bool, error) {
	switch strings.ToLower(s) {
	case "true":
		return true, nil
	case "false":
		return false, nil
	}
	return false, errors.New("not a boolean")
}
