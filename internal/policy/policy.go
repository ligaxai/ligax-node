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
//	# other programs' model servers LigaX may show (never control), each by a local address
//	other_models: my-llm=http://127.0.0.1:8001/health, vision=http://127.0.0.1:8002/v1/models
//	# a second LigaX program on this machine (a dev one beside production) trains only when this one does not
//	box_train_lock: /var/lib/ligax-node-box/train.lock
//	# keep more of the memory free for the machine's own programs than LigaX's 20%
//	memory_reserve_pct: 30
package policy

import (
	"bufio"
	"bytes"
	"errors"
	"fmt"
	"io"
	"io/fs"
	"math"
	"net"
	"net/url"
	"os"
	"path/filepath"
	"regexp"
	"runtime"
	"strconv"
	"strings"

	"github.com/ligaxai/ligax-node/internal/boxlock"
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

// Other is another program's model server the administrator lists, so LigaX can show it and its
// health (wedge-machines-v1 `started_by_ligax: false`). LigaX never starts, stops or looks for one.
type Other struct {
	Name string
	URL  string // http on this machine only (a loopback address): it is asked "are you up?" and nothing else
}

// maxOthers keeps the line short and the health checks few.
const maxOthers = 8

// otherName is how a listed model is called: no slash, so it can never be taken for a model server LigaX
// started (those are named by their base's owner/name).
var otherName = regexp.MustCompile(`^[A-Za-z0-9][A-Za-z0-9._-]{0,63}$`)

// File is everything the policy file says.
type File struct {
	Limits *protocol.Limits // nil: no limits
	Others []Other
	// BoxTrainLock is the box-wide training lock (internal/boxlock): an absolute path every LigaX program on
	// this machine names, so two of them (a dev and a production one) never train at the same time. "": off.
	// Only the administrator's file sets it, never Wedge or the environment: what decides whether this
	// machine trains twice at once must not be steerable from outside it.
	BoxTrainLock string
	// ReservePct is the share of memory the memory guard keeps free for the machine's own programs, when the
	// administrator wants more than LigaX's own (guard.DefaultReservePct); 0: LigaX's own. Never less: the file
	// only restricts.
	ReservePct int
}

// Reserve bounds: never below LigaX's own reserve (the file only restricts), and never so high nothing runs.
const (
	minReservePct = 20 // guard.DefaultReservePct; not imported, so this package stays free of the guard's
	maxReservePct = 90
)

// Effective is the limits this machine works under now: the file's, and no training while the box training
// lock it names cannot be used (lockProblem says why, in words that may be sent to LigaX; "" when there is
// none). A lock this program cannot take would guard nothing, so it fails closed, like a broken file; chat is
// not locked, so it stays as the file says.
func (f *File) Effective() (lim *protocol.Limits, lockProblem string) {
	lim = f.Limits
	if f.BoxTrainLock == "" {
		return lim, ""
	}
	err := boxlock.Usable(f.BoxTrainLock)
	if err == nil {
		return lim, ""
	}
	lockProblem = "the file cannot be opened"
	var be *boxlock.Error
	if errors.As(err, &be) {
		lockProblem = be.Reason
	}
	l := protocol.Limits{NoTraining: true}
	if lim != nil {
		l = *lim
		l.NoTraining = true
	}
	return &l, lockProblem
}

// Load reads the file at path. No file: no limits (nil). A file that does not parse: an error that
// names the line.
func Load(path string) (*protocol.Limits, error) {
	lim, _, err := LoadAll(path)
	return lim, err
}

// LoadAll reads the file's limits and its other_models. No file: neither.
func LoadAll(path string) (*protocol.Limits, []Other, error) {
	f, err := LoadFile(path)
	if err != nil {
		return nil, nil, err
	}
	return f.Limits, f.Others, nil
}

// LoadFile reads the whole file. No file: an empty File, never nil.
func LoadFile(path string) (*File, error) {
	b, err := read(path)
	if err != nil {
		return nil, err
	}
	if b == nil {
		return &File{}, nil
	}
	f, err := ParseFile(b)
	if err != nil {
		// Parse's own words name a line and a setting, never anything from outside the file's keys.
		return nil, &Error{path, err.Error(), err}
	}
	return f, nil
}

// read is the file's bytes; nil and no error when there is no file.
func read(path string) ([]byte, error) {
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
	if b == nil {
		b = []byte{} // an empty file is a file: no limits, but not "no file"
	}
	return b, nil
}

// Parse reads the file's text. Every line is blank, a comment, or one known key; a key may appear
// once. An empty file, or one that only says false, means no limits (nil).
func Parse(text []byte) (*protocol.Limits, error) {
	lim, _, err := ParseAll(text)
	return lim, err
}

// ParseAll is Parse with the file's other_models. A wrong other_models line is an error like any
// other: the administrator meant something by it.
func ParseAll(text []byte) (*protocol.Limits, []Other, error) {
	f, err := ParseFile(text)
	if err != nil {
		return nil, nil, err
	}
	return f.Limits, f.Others, nil
}

// ParseFile reads the whole file's text.
func ParseFile(text []byte) (*File, error) {
	var lim protocol.Limits
	var others []Other
	lock := ""
	reserve := 0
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
		case "other_models":
			list, err := parseOthers(value)
			if err != nil {
				return nil, fmt.Errorf("line %d: other_models: %v", n, err)
			}
			others = list
		case "box_train_lock":
			p, err := lockPath(value)
			if err != nil {
				return nil, fmt.Errorf("line %d: box_train_lock: %v", n, err)
			}
			lock = p
		case "memory_reserve_pct":
			pct, err := strconv.Atoi(value)
			if err != nil || pct < minReservePct || pct > maxReservePct {
				return nil, fmt.Errorf("line %d: memory_reserve_pct must be a whole number from %d to %d", n,
					minReservePct, maxReservePct)
			}
			reserve = pct
		default:
			return nil, fmt.Errorf("line %d: %s is not a setting (no_training, no_chat, memory_cap_gb, other_models, "+
				"box_train_lock, memory_reserve_pct)", n, key)
		}
	}
	if err := sc.Err(); err != nil {
		return nil, err
	}
	f := &File{Others: others, BoxTrainLock: lock, ReservePct: reserve}
	if lim != (protocol.Limits{}) {
		f.Limits = &lim
	}
	return f, nil
}

// lockPath checks box_train_lock: an absolute path, written as its clean form, to a file (not a folder).
// Clean, so two programs that mean the same file cannot name it two ways and both believe they hold it;
// absolute, so it never depends on the folder a program was started in. Whether it is a link is checked
// when it is opened (internal/boxlock), since only then does it count.
func lockPath(value string) (string, error) {
	switch {
	case !filepath.IsAbs(value):
		return "", errors.New("must be an absolute path")
	case filepath.Clean(value) != value:
		return "", errors.New("write the path in its plain form (no .., no double or trailing separators)")
	case filepath.Dir(value) == value:
		return "", errors.New("must name a file, not the root folder")
	}
	return value, nil
}

// parseOthers reads "name=url, name=url". Each url is plain http to a loopback address written as one
// (127.0.0.1, ::1): the program asks it one question and never reaches past this machine, so no name
// is looked up and no other host can be named.
func parseOthers(value string) ([]Other, error) {
	var out []Other
	seen := map[string]bool{}
	for i, item := range strings.Split(value, ",") {
		n := i + 1 // said by position: an entry that does not parse is never echoed, and its text can hold a secret
		name, raw, ok := strings.Cut(strings.TrimSpace(item), "=")
		name, raw = strings.TrimSpace(name), strings.TrimSpace(raw)
		if !ok || name == "" || raw == "" {
			return nil, fmt.Errorf("entry %d: write each as name=http://127.0.0.1:port/path, separated by commas", n)
		}
		if !otherName.MatchString(name) {
			return nil, fmt.Errorf("entry %d: a name is letters, digits, dot, dash or underscore, up to 64", n)
		}
		if seen[name] {
			return nil, fmt.Errorf("%s is listed twice", name)
		}
		seen[name] = true
		u, err := url.Parse(raw)
		if err != nil || u.Scheme != "http" || u.User != nil || u.Host == "" {
			return nil, fmt.Errorf("%s: the address must be http://127.0.0.1:port/path", name)
		}
		if ip := net.ParseIP(u.Hostname()); ip == nil || !ip.IsLoopback() {
			return nil, fmt.Errorf("%s: the address must be on this machine (127.0.0.1 or ::1)", name)
		}
		out = append(out, Other{Name: name, URL: u.String()})
	}
	if len(out) > maxOthers {
		return nil, fmt.Errorf("at most %d models", maxOthers)
	}
	return out, nil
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
