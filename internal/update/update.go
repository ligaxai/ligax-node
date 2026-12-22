// Package update replaces the running program with a newer build the signed release list names (R6.2;
// docs/release-list.md, "The update order"), and goes back by itself when the new build does not prove
// healthy.
//
// The installed program is never overwritten. On Linux the system service may write only its state folder
// (ProtectSystem=strict), and a file replaced under a running program is a machine that may not start
// again. So a new build lives in the state folder, under programs/<version>/, and the installed program
// becomes the launcher: the first thing `run` does is look at program-current and, when it names a newer
// build whose hash still matches, exec it (launcher.go). Going back is deleting program-current: the next
// start runs the launcher's own build, which never went anywhere.
//
// What it keeps in the state folder, each file written whole (temp, then rename):
//
//	programs/<version>/ligax-node  a build that passed its download and `version` checks
//	update-pending                 an update switched to and not yet healthy: {order_id, from, to, at, starts, …}
//	program-current                the build the launcher runs: {version, sha256 of the file}
//	update-result                  an update that failed, for the next program to report: {order_id, to, code, …}
//	update-failed                  the same, for the heartbeat's `update`, for 24 hours
package update

import (
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"errors"
	"io"
	"io/fs"
	"os"
	"path/filepath"
	"regexp"
	"runtime"
	"strings"
	"time"
)

// The files and the folder this package keeps in the state folder.
const (
	ProgramsDir = "programs"
	PendingFile = "update-pending"
	CurrentFile = "program-current"
	ResultFile  = "update-result"
	FailedFile  = "update-failed"
)

// The launcher's two words to the build it starts. LIGAX_NODE_LAUNCHED says "you were launched: do not
// launch again"; LIGAX_NODE_LAUNCHER is the installed program's path, the one to exec to switch or go back.
const (
	EnvLaunched = "LIGAX_NODE_LAUNCHED"
	EnvLauncher = "LIGAX_NODE_LAUNCHER"
)

const (
	// HealthWithin is how long a new build has to prove healthy before it goes back by itself.
	HealthWithin = 10 * time.Minute
	// MaxStarts is how many times the launcher starts a build that has not proved healthy. A build that
	// crashes before its health check is restarted by the service; past this it goes back.
	MaxStarts = 3
	// FailedFor is how long the heartbeat says an update failed.
	FailedFor = 24 * time.Hour
	// ProbeWithin bounds `<new> version`: a build that cannot say its version in 10 s is not switched to.
	ProbeWithin = 10 * time.Second
	// maxProgram caps what is unpacked: a program is tens of MB, never this.
	maxProgram = 512 << 20
)

// The codes an update order is refused with, besides the release list's (release.List.CheckUpdate).
const (
	CodeFailed = "update_failed"
	CodeBusy   = "busy"
	// CodeNotInThisVersion: Windows, which has no exec; its service manager does the switch (lane 2).
	CodeNotInThisVersion = "not_in_this_version"
)

// Pending is update-pending: written by the build that switched, read by the launcher (Starts) and by the
// new build (its health check). Until and KeepPacks are this package's own: the order's expiry, for the
// order log of whichever build reports it, and the packs the switching build ran, kept on disk until the new
// one is healthy (docs/release-list.md, "Packs a machine no longer needs").
type Pending struct {
	OrderID   string    `json:"order_id"`
	From      string    `json:"from"`
	To        string    `json:"to"`
	At        time.Time `json:"at"`
	Starts    int       `json:"starts"`
	Until     time.Time `json:"until"`
	KeepPacks []string  `json:"keep_packs,omitempty"`
}

// Current is program-current: the build the launcher runs, by version and the SHA-256 of the file itself,
// so a file changed on disk since is never started.
type Current struct {
	Version string `json:"version"`
	SHA256  string `json:"sha256"`
}

// Result is update-result: an update that did not finish or went back. The program that runs next reports
// it `refused` with Code, logs the order as refused, then deletes the file.
type Result struct {
	OrderID string    `json:"order_id"`
	To      string    `json:"to"`
	Code    string    `json:"code"`
	Detail  string    `json:"detail"`
	At      time.Time `json:"at"`
	Until   time.Time `json:"until"`
}

// failed is update-failed: what the heartbeat says for FailedFor after an update failed.
type failed struct {
	To   string    `json:"to"`
	Code string    `json:"code"`
	At   time.Time `json:"at"`
}

// version is release.go's rule. A version read from a file becomes a folder name, so nothing else is.
var version = regexp.MustCompile(`^(0|[1-9][0-9]{0,5})\.(0|[1-9][0-9]{0,5})\.(0|[1-9][0-9]{0,5})$`)

// Files are what this package leaves in the state folder besides ProgramsDir, with the copy a write in
// progress makes: `uninstall` deletes them (Forget).
func Files() []string {
	var out []string
	for _, name := range []string{PendingFile, CurrentFile, ResultFile, FailedFile} {
		out = append(out, name, name+".tmp")
	}
	return out
}

// Forget deletes every build and file this package kept: `uninstall`, with the service already stopped.
func Forget(dir string) error {
	err := os.RemoveAll(filepath.Join(dir, ProgramsDir))
	for _, name := range Files() {
		if e := os.Remove(filepath.Join(dir, name)); e != nil && !errors.Is(e, fs.ErrNotExist) && err == nil {
			err = e
		}
	}
	return err
}

// exeName is the program's file name inside programs/<version>/, as the archive holds it.
func exeName() string {
	if runtime.GOOS == "windows" {
		return "ligax-node.exe"
	}
	return "ligax-node"
}

// ProgramPath is where a build of a version is kept.
func ProgramPath(dir, v string) string { return filepath.Join(dir, ProgramsDir, v, exeName()) }

// readJSON reads a file this package wrote. A file that is not there is (false, nil).
func readJSON(path string, v any) (bool, error) {
	b, err := os.ReadFile(path)
	if errors.Is(err, fs.ErrNotExist) {
		return false, nil
	}
	if err != nil {
		return true, err
	}
	return true, json.Unmarshal(b, v)
}

// writeJSON writes whole or not at all: a crash leaves the old file or the new one, never half of one.
func writeJSON(path string, v any) error {
	b, err := json.Marshal(v)
	if err != nil {
		return err
	}
	tmp := path + ".tmp"
	f, err := os.OpenFile(tmp, os.O_WRONLY|os.O_CREATE|os.O_TRUNC, 0o600)
	if err != nil {
		return err
	}
	if _, err := f.Write(b); err != nil {
		f.Close()
		return err
	}
	if err := f.Sync(); err != nil {
		f.Close()
		return err
	}
	if err := f.Close(); err != nil {
		return err
	}
	return os.Rename(tmp, path)
}

func remove(path string) error {
	if err := os.Remove(path); err != nil && !errors.Is(err, fs.ErrNotExist) {
		return err
	}
	return nil
}

func fileSHA(path string) (string, error) {
	f, err := os.Open(path)
	if err != nil {
		return "", err
	}
	defer f.Close()
	h := sha256.New()
	if _, err := io.Copy(h, f); err != nil {
		return "", err
	}
	return hex.EncodeToString(h.Sum(nil)), nil
}

// readPending is update-pending, nil when there is none or it cannot be read (a damaged one counts no
// starts and names no order, so it is as good as none; the next switch writes it whole again).
func readPending(dir string) *Pending {
	var p Pending
	if ok, err := readJSON(filepath.Join(dir, PendingFile), &p); !ok || err != nil || !version.MatchString(p.To) {
		return nil
	}
	return &p
}

// rollBack goes back to the launcher's own build: program-current first, so whatever happens next the
// launcher runs itself; then the result the next program reports, then the pending update. p is the update
// that failed (nil: a build with no order behind it, whose file changed on disk); to is the version that
// was being run.
func rollBack(dir string, p *Pending, to, detail string, now time.Time) error {
	err := remove(filepath.Join(dir, CurrentFile))
	if p != nil {
		r := Result{OrderID: p.OrderID, To: to, Code: CodeFailed, Detail: detail, At: now.UTC(), Until: p.Until}
		if e := writeJSON(filepath.Join(dir, ResultFile), r); e != nil && err == nil {
			err = e
		}
	}
	if e := writeJSON(filepath.Join(dir, FailedFile), failed{To: to, Code: CodeFailed, At: now.UTC()}); e != nil && err == nil {
		err = e
	}
	if e := remove(filepath.Join(dir, PendingFile)); e != nil && err == nil {
		err = e
	}
	return err
}

// prune removes every build under programs/ but keep's (a version, "" for none), and any download left
// half done. Only folders named like a version, or a version's .part, are touched.
func prune(dir, keep string) []string {
	entries, err := os.ReadDir(filepath.Join(dir, ProgramsDir))
	if err != nil {
		return nil
	}
	var gone []string
	for _, e := range entries {
		name := e.Name()
		if name == keep || !e.IsDir() || !version.MatchString(strings.TrimSuffix(name, ".part")) {
			continue
		}
		if os.RemoveAll(filepath.Join(dir, ProgramsDir, name)) == nil {
			gone = append(gone, name)
		}
	}
	return gone
}

// getenv and setenv work on an environment list, so the launcher passes on the rest as it came.
func getenv(env []string, key string) string {
	for i := len(env) - 1; i >= 0; i-- {
		if k, v, ok := strings.Cut(env[i], "="); ok && k == key {
			return v
		}
	}
	return ""
}

func setenv(env []string, key, value string) []string {
	out := unsetenv(env, key)
	if value != "" {
		out = append(out, key+"="+value)
	}
	return out
}

func unsetenv(env []string, key string) []string {
	out := make([]string, 0, len(env)+1)
	for _, kv := range env {
		if k, _, _ := strings.Cut(kv, "="); k != key {
			out = append(out, kv)
		}
	}
	return out
}
