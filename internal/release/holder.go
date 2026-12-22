package release

import (
	"bytes"
	"context"
	"crypto/ed25519"
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"io/fs"
	"net/http"
	"os"
	"path/filepath"
	"strconv"
	"strings"
	"sync"
	"time"

	"github.com/ligaxai/ligax-node/protocol"
)

// The two files at the release address.
const (
	ListFile = "release-list.json"
	SigFile  = "release-list.json.sig"
)

// What a machine keeps in its state folder: the list it took with its signature, in one file written whole,
// so a crash can never pair a list with another list's signature; and the serial, in a file of its own: the
// floor for the next list, never worked out again from the held list alone (docs/release-list.md).
const (
	HeldFile   = "release-list.held"
	SerialFile = "release-serial"
	// ReasonFile is why the last list fetched or read was refused, for `ligax-node check`, which runs as its
	// own process and cannot ask the service. Removed when a list is taken.
	ReasonFile = "release-reason"
)

// Files are what the release list leaves in the state folder, with the copy a write in progress makes.
// `leave` keeps them (the serial is the floor against an older list); `uninstall` deletes them.
func Files() []string {
	var out []string
	for _, name := range []string{HeldFile, SerialFile, ReasonFile} {
		out = append(out, name, name+".tmp")
	}
	return out
}

// held is HeldFile: the exact bytes of both files, base64url.
type held struct {
	List string `json:"list"`
	Sig  string `json:"sig"`
}

// Size caps on what the release address sends: a list is a few KB, a signature file a few hundred bytes.
const (
	maxList = 1 << 20
	maxSig  = 4 << 10
)

// Every is how often a machine fetches the list when nothing tells it to sooner.
const Every = 6 * time.Hour

// Holder keeps the list a machine took, fetches newer ones and says where the machine stands. Safe for use
// by the run loop and the heartbeat at once.
type Holder struct {
	Dir     string              // the state folder
	Keys    []ed25519.PublicKey // built into the program
	Version string              // this program's version
	// Address is the release address the two files are fetched from (built in). Fetch overrides how
	// (tests).
	Address string
	Fetch   func(ctx context.Context, name string, max int64) ([]byte, error)
	Now     func() time.Time
	// Took is called with each list taken, the held one at Open included: the run loop's packs and
	// storage come from it.
	Took func(*List)

	mu       sync.Mutex
	list     *List
	floor    int64
	problem  string // why the last fetch or the held files failed; "" when fine
	fetched  time.Time
	attempts int
	hinted   int64 // the highest hint already acted on: a hint is acted on once, never on every heartbeat
}

// refuse records why a list was refused, in memory and in ReasonFile. Called with mu held.
func (h *Holder) refuse(code string) {
	h.problem = code
	_ = writeFile(filepath.Join(h.Dir, ReasonFile), []byte(code+"\n"))
}

// Reason is why the last list fetched or read was refused, "" when none was: from memory in the service,
// from ReasonFile in another process (`ligax-node check`).
func (h *Holder) Reason() string {
	h.mu.Lock()
	defer h.mu.Unlock()
	if h.problem != "" {
		return h.problem
	}
	b, err := os.ReadFile(filepath.Join(h.Dir, ReasonFile))
	if err != nil {
		return ""
	}
	return strings.TrimSpace(string(b))
}

// Open reads the held list back. A list that has expired since is still read (Load): it names the packs
// the machine runs. With no list held the machine has none until the first fetch.
func (h *Holder) Open() error {
	h.mu.Lock()
	defer h.mu.Unlock()
	serial, serialErr := h.readSerial()
	raw, err := os.ReadFile(filepath.Join(h.Dir, HeldFile))
	if errors.Is(err, fs.ErrNotExist) {
		h.floor = serial
		return nil
	}
	if err != nil {
		return err
	}
	var hf held
	var list, sig []byte
	if err = protocol.DecodeStrict(raw, &hf); err == nil {
		if list, err = protocol.B64.DecodeString(hf.List); err == nil {
			sig, err = protocol.B64.DecodeString(hf.Sig)
		}
	}
	if err != nil {
		h.floor = serial
		h.refuse("release_list_unreadable")
		return fmt.Errorf("%s is damaged: %w", HeldFile, err)
	}
	l, err := Load(list, sig, h.Keys)
	if err != nil {
		// A held list that no longer checks out was changed on disk: take nothing from it. The next fetch
		// replaces it.
		h.floor = serial
		h.refuse(codeOf(err))
		return fmt.Errorf("the held release list: %w", err)
	}
	if l.Serial < serial {
		// An older list put back in place of the one taken: the serial file says so. Not used.
		h.floor = serial
		h.refuse("old_serial")
		return fmt.Errorf("the held release list (serial %d) is older than the one taken (%d)", l.Serial, serial)
	}
	h.list = l
	h.floor = max(serial, l.Serial)
	if serialErr != nil {
		// The serial file is gone or damaged while a list is held: the held serial is the floor, and it is
		// said, never read as 0 (docs/release-list.md, "What reads it").
		h.problem = "serial_missing"
	}
	if h.Took != nil {
		h.Took(l)
	}
	return nil
}

func (h *Holder) readSerial() (int64, error) {
	b, err := os.ReadFile(filepath.Join(h.Dir, SerialFile))
	if err != nil {
		return 0, err
	}
	n, err := strconv.ParseInt(strings.TrimSpace(string(b)), 10, 64)
	if err != nil || n < 0 {
		return 0, fmt.Errorf("%s is damaged", SerialFile)
	}
	return n, nil
}

// List is the list the machine holds, or nil.
func (h *Holder) List() *List {
	h.mu.Lock()
	defer h.mu.Unlock()
	return h.list
}

// Serial is the serial of the held list, for the heartbeat's list_serial; nil with none held.
func (h *Holder) Serial() *int64 {
	h.mu.Lock()
	defer h.mu.Unlock()
	if h.list == nil {
		return nil
	}
	s := h.list.Serial
	return &s
}

// Problem is the heartbeat's release_problem: where this program stands first (no_release_list,
// update_needed, release_list_stale: the three it refuses work for, so Wedge places nothing), then an
// expired list, then why the last fetch failed. "" when fine. With no list held it is always
// no_release_list, whatever the reason (Reason says it), so it agrees with Standing.
func (h *Holder) Problem() string {
	h.mu.Lock()
	defer h.mu.Unlock()
	now := h.now()
	if h.list == nil {
		return "no_release_list"
	}
	if err := h.list.Standing(h.Version, now); err != nil {
		return codeOf(err)
	}
	if h.list.Expired(now) {
		return "release_list_expired"
	}
	return h.problem
}

// Standing is the gate on new work: "" when this program may take it, else the code to refuse with.
// With no list held it refuses, so a release build never runs packs nobody signed.
func (h *Holder) Standing() string {
	h.mu.Lock()
	defer h.mu.Unlock()
	if h.list == nil {
		return "no_release_list"
	}
	if err := h.list.Standing(h.Version, h.now()); err != nil {
		return codeOf(err)
	}
	return ""
}

func (h *Holder) now() time.Time {
	if h.Now != nil {
		return h.Now()
	}
	return time.Now()
}

// Due says whether to fetch now: never fetched, Every has passed, or a heartbeat named a higher serial
// (hint, 0 when none). A failed fetch is tried again after a minute, doubling up to Every.
func (h *Holder) Due(hint int64) bool {
	h.mu.Lock()
	defer h.mu.Unlock()
	if h.fetched.IsZero() {
		return true
	}
	wait := Every
	if h.attempts > 0 {
		wait = min(time.Minute<<min(h.attempts-1, 9), Every)
	}
	if hint > h.floor && hint > h.hinted {
		h.hinted = hint
		return true
	}
	return h.now().Sub(h.fetched) >= wait
}

// Refresh fetches the list and takes it if it checks out and is newer. A list that fails leaves the
// machine on the one it has; the reason becomes Problem. A list the same as the held one is no problem.
func (h *Holder) Refresh(ctx context.Context) error {
	list, err := h.get(ctx, ListFile, maxList)
	var sig []byte
	if err == nil {
		sig, err = h.get(ctx, SigFile, maxSig)
	}
	h.mu.Lock()
	defer h.mu.Unlock()
	h.fetched = h.now()
	if err != nil {
		// Not reached: not a problem with any list, so Problem keeps saying what it said.
		h.attempts++
		return err
	}
	l, err := Verify(list, sig, h.Keys, h.now())
	if err == nil {
		err = l.Newer(h.floor)
		if err != nil && l.Serial == h.floor && (h.list == nil || h.list.Serial < l.Serial) {
			// The list at the floor, while the one held is gone, damaged or older: it is the list taken
			// before, so taking it again is no rollback.
			err = nil
		}
	}
	if err != nil {
		h.attempts++
		if codeOf(err) == "old_serial" && h.list != nil && l != nil && l.Serial == h.list.Serial {
			// The list it holds, fetched again. The serial file is put back if it went missing.
			if s, serr := h.readSerial(); serr != nil || s < l.Serial {
				if werr := writeFile(filepath.Join(h.Dir, SerialFile), []byte(strconv.FormatInt(l.Serial, 10)+"\n")); werr != nil {
					h.refuse("release_list_unwritable")
					return werr
				}
			}
			h.attempts, h.problem = 0, ""
			_ = os.Remove(filepath.Join(h.Dir, ReasonFile))
			return nil
		}
		h.refuse(codeOf(err))
		return err
	}
	// The list first, the serial after: a crash between leaves a held list above the serial file, and the
	// floor is the higher of the two.
	b, _ := json.Marshal(held{List: protocol.B64.EncodeToString(list), Sig: protocol.B64.EncodeToString(sig)})
	if err := writeFile(filepath.Join(h.Dir, HeldFile), b); err != nil {
		h.attempts++
		h.refuse("release_list_unwritable")
		return err
	}
	if err := writeFile(filepath.Join(h.Dir, SerialFile), []byte(strconv.FormatInt(l.Serial, 10)+"\n")); err != nil {
		h.attempts++
		h.refuse("release_list_unwritable")
		return err
	}
	_ = os.Remove(filepath.Join(h.Dir, ReasonFile))
	h.list, h.floor, h.problem, h.attempts = l, l.Serial, "", 0
	if h.Took != nil {
		h.Took(l)
	}
	return nil
}

func (h *Holder) get(ctx context.Context, name string, limit int64) ([]byte, error) {
	if h.Fetch != nil {
		return h.Fetch(ctx, name, limit)
	}
	return fetch(ctx, strings.TrimRight(h.Address, "/")+"/"+name, limit)
}

// Download fetches an archive that the held list names into dest: a native pack's (runs.Native's Download)
// or a program build's (a self-update, internal/update). From the release address, at most its listed
// size, checked by its listed hash, written to dest only when both hold. An archive the list does not name
// is never fetched.
func (h *Holder) Download(ctx context.Context, archive, sum, dest string) error {
	h.mu.Lock()
	l := h.list
	h.mu.Unlock()
	var p *Pack
	if l != nil && archive != "" {
		for i := range l.Packs {
			if l.Packs[i].Archive == archive && l.Packs[i].SHA256 == sum {
				p = &l.Packs[i]
				break
			}
		}
		for _, b := range l.Programs {
			if p == nil && b.Archive == archive && b.SHA256 == sum {
				p = &Pack{Archive: b.Archive, SHA256: b.SHA256, Size: b.Size}
			}
		}
	}
	if p == nil {
		return fmt.Errorf("%s is not in the release list this machine holds: %w", archive, ErrBadArchive)
	}
	part := dest + ".part"
	defer os.Remove(part)
	var body io.ReadCloser
	if h.Fetch != nil {
		b, err := h.Fetch(ctx, archive, p.Size)
		if err != nil {
			return err
		}
		body = io.NopCloser(bytes.NewReader(b))
	} else {
		url := strings.TrimRight(h.Address, "/") + "/" + archive
		if !strings.HasPrefix(url, "https://") {
			return fmt.Errorf("the release address must be https: %s", url)
		}
		req, err := http.NewRequestWithContext(ctx, http.MethodGet, url, nil)
		if err != nil {
			return err
		}
		ctx, cancel := context.WithCancel(ctx)
		defer cancel()
		req = req.WithContext(ctx)
		res, err := downloadClient.Do(req)
		if err != nil {
			return err
		}
		res.Body = &idleReader{ReadCloser: res.Body, cancel: cancel, timer: time.AfterFunc(idleLimit, cancel)}
		if res.StatusCode != http.StatusOK {
			res.Body.Close()
			return fmt.Errorf("%s: %s", url, res.Status)
		}
		body = res.Body
	}
	defer body.Close()
	f, err := os.OpenFile(part, os.O_WRONLY|os.O_CREATE|os.O_TRUNC, 0o600)
	if err != nil {
		return err
	}
	hash := sha256.New()
	n, err := io.Copy(io.MultiWriter(f, hash), io.LimitReader(body, p.Size+1))
	if cerr := f.Close(); err == nil {
		err = cerr
	}
	if err != nil {
		return err
	}
	if n != p.Size || hex.EncodeToString(hash.Sum(nil)) != p.SHA256 {
		return fmt.Errorf("%s is not the archive the release list names (size or sha256): %w", archive, ErrBadArchive)
	}
	return os.Rename(part, dest)
}

// ErrBadArchive is a download that arrived whole and is not what the list names (or the list names no such
// archive): trying again fetches the same wrong bytes. Any other Download error is the way there (the
// network, a server error, a stop), which a later try may get past.
var ErrBadArchive = errors.New("not the archive the release list names")

var httpClient = &http.Client{Timeout: 30 * time.Second}

// downloadClient has no overall timeout: a pack is many GB. It waits at most a minute for the answer's
// headers, and idleReader ends a download that sends nothing for idleLimit.
var downloadClient = &http.Client{Transport: &http.Transport{
	Proxy: http.ProxyFromEnvironment, ResponseHeaderTimeout: time.Minute, TLSHandshakeTimeout: 30 * time.Second,
}}

const idleLimit = 2 * time.Minute

// idleReader cancels its request when no byte has come for idleLimit, so a server that holds the
// connection open and sends nothing cannot keep a run (and the packs folder's lock) waiting.
type idleReader struct {
	io.ReadCloser
	cancel context.CancelFunc
	timer  *time.Timer
}

func (r *idleReader) Read(b []byte) (int, error) {
	n, err := r.ReadCloser.Read(b)
	if n > 0 {
		r.timer.Reset(idleLimit)
	}
	return n, err
}

func (r *idleReader) Close() error {
	r.timer.Stop()
	return r.ReadCloser.Close()
}

// fetch reads one public file over HTTPS, at most limit bytes. Nothing about where it came from is
// trusted: the signature is what is checked.
func fetch(ctx context.Context, url string, limit int64) ([]byte, error) {
	if !strings.HasPrefix(url, "https://") {
		return nil, fmt.Errorf("the release address must be https: %s", url)
	}
	req, err := http.NewRequestWithContext(ctx, http.MethodGet, url, nil)
	if err != nil {
		return nil, err
	}
	res, err := httpClient.Do(req)
	if err != nil {
		return nil, err
	}
	defer res.Body.Close()
	if res.StatusCode != http.StatusOK {
		return nil, fmt.Errorf("%s: %s", url, res.Status)
	}
	b, err := io.ReadAll(io.LimitReader(res.Body, limit+1))
	if err != nil {
		return nil, err
	}
	if int64(len(b)) > limit {
		return nil, fmt.Errorf("%s is larger than %d bytes", url, limit)
	}
	return b, nil
}

// writeFile writes whole or not at all.
func writeFile(path string, b []byte) error {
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

func codeOf(err error) string {
	var p *Problem
	if errors.As(err, &p) {
		return p.Code
	}
	var r *protocol.Refusal
	if errors.As(err, &r) {
		return "bad_list"
	}
	return "release_list_unreadable"
}

// Choose picks, per engine, the pack this machine runs from what PacksFor offers: the highest spec it
// speaks, then the build for its hardware. A Mac takes its own build (metal); elsewhere a machine with an
// NVIDIA GPU prefers a CUDA build and falls back to cpu; one without takes cpu only. An engine with no
// build for the machine is left out, so its work is refused (no_engine).
func Choose(packs []Pack, nvidia bool) map[string]Pack {
	out := map[string]Pack{}
	rank := func(p Pack) int {
		build := strings.TrimPrefix(p.Target, osArchOf(p.Target)+"-")
		switch {
		case strings.HasPrefix(p.Target, "darwin-"):
			return 2
		case strings.HasPrefix(build, "cuda") && nvidia:
			return 2
		case build == "cpu":
			return 1
		}
		return 0
	}
	for _, p := range packs {
		r := rank(p)
		if r == 0 {
			continue
		}
		cur, ok := out[p.Engine]
		if !ok || p.Spec > cur.Spec || (p.Spec == cur.Spec && r > rank(cur)) {
			out[p.Engine] = p
		}
	}
	return out
}

func osArchOf(target string) string {
	parts := strings.SplitN(target, "-", 3)
	if len(parts) < 2 {
		return target
	}
	return parts[0] + "-" + parts[1]
}
