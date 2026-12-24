// Package release reads the signed release list (docs/release-list.md): the only thing that tells a machine
// which program builds and engine packs it may run. The list is signed with the release key, which GitHub,
// CI and Wedge never hold, so whoever takes over one of them can stop updates but cannot choose, add or
// downgrade the code a machine runs. release.go checks a list; holder.go fetches, keeps and serves it, and
// fetches the pack archives it names.
package release

import (
	"crypto/ed25519"
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"errors"
	"fmt"
	"net/url"
	"path"
	"regexp"
	"strconv"
	"strings"
	"time"

	"github.com/ligaxai/ligax-node/protocol"
)

// Format is the list format this program reads. A program refuses any other, so a new format ships only
// after the programs that read it.
const Format = 1

// MaxKeys is how many release keys a build carries: the one in use and, during a rotation, the next.
const MaxKeys = 2

// MaxLife is the longest a list may be valid; Skew is the allowance for clocks either side.
const (
	MaxLife = 45 * 24 * time.Hour
	Skew    = 5 * time.Minute
	// MaxStale is how long after its list expired a machine still takes new work. Long enough that a late
	// signer is no outage; short enough that a machine that can no longer take any list (its key was rotated
	// away while it was off, or its fetch is blocked) does not run dropped code for good.
	MaxStale = 45 * 24 * time.Hour
)

// domain comes before the list's bytes in what is signed, so a signature made for anything else (an
// order, a package) can never pass as a list.
const domain = "ligax-release-list\x00"

// Problem says why a list was not taken. Code is stable; the text is for logs and `ligax-node check`.
type Problem struct {
	Code string
	Text string
}

func (p *Problem) Error() string { return p.Code + ": " + p.Text }

func problem(code, format string, a ...any) error {
	return &Problem{Code: code, Text: fmt.Sprintf(format, a...)}
}

// List is a release list that passed every check.
type List struct {
	Format    int              `json:"format"`
	Serial    int64            `json:"serial"`
	IssuedAt  time.Time        `json:"issued_at"`
	ExpiresAt time.Time        `json:"expires_at"`
	Programs  []Program        `json:"programs"`
	Supported []string         `json:"supported"`
	Packs     []Pack           `json:"packs"`
	Storage   protocol.Storage `json:"storage"`
}

// Program is one build of ligax-node.
type Program struct {
	Version string `json:"version"`
	Target  string `json:"target"` // GOOS-GOARCH
	Archive string `json:"archive"`
	SHA256  string `json:"sha256"`
	Size    int64  `json:"size"`
}

// Pack is one engine pack for one target: a native archive (Archive, SHA256, Size) or, on Linux, a
// container image by manifest digest (Image). Exactly one of the two.
type Pack struct {
	Engine  string `json:"engine"`
	Version string `json:"version"`
	Target  string `json:"target"` // GOOS-GOARCH, then the build: darwin-arm64-metal
	Spec    int    `json:"spec"`
	Archive string `json:"archive,omitempty"`
	SHA256  string `json:"sha256,omitempty"`
	Size    int64  `json:"size,omitempty"`
	Image   string `json:"image,omitempty"`
	// Pool marks a pack that came from the pool list (pool.go), never from the release list: its image is
	// pulled from the pool registry built into the program, with a short-lived token. Never in either list's
	// bytes.
	Pool bool `json:"-"`
}

// The two shapes a pack entry may have, decoded strictly so neither can carry the other's fields.
type nativePack struct {
	Engine  string `json:"engine"`
	Version string `json:"version"`
	Target  string `json:"target"`
	Spec    int    `json:"spec"`
	Archive string `json:"archive"`
	SHA256  string `json:"sha256"`
	Size    int64  `json:"size"`
}

type imagePack struct {
	Engine  string `json:"engine"`
	Version string `json:"version"`
	Target  string `json:"target"`
	Spec    int    `json:"spec"`
	Image   string `json:"image"`
}

// wire is the list as decoded: packs stay raw until their shape is known.
type wire struct {
	Format    int               `json:"format"`
	Serial    int64             `json:"serial"`
	IssuedAt  time.Time         `json:"issued_at"`
	ExpiresAt time.Time         `json:"expires_at"`
	Programs  []Program         `json:"programs"`
	Supported []string          `json:"supported"`
	Packs     []json.RawMessage `json:"packs"`
	Storage   protocol.Storage  `json:"storage"`
}

// sigFile is release-list.json.sig: one signature, or two while a key is being rotated, so a machine that
// carries only the old key keeps taking lists through the whole rotation.
type sigFile struct {
	Format int         `json:"format"`
	Sigs   []signature `json:"sigs"`
}

type signature struct {
	KeyID string `json:"key_id"`
	Sig   string `json:"sig"`
}

// KeyID names a release key: the first 8 bytes of its SHA-256, in hex. Worked out from the key, never
// chosen, so a signature cannot name one key and be checked against another.
func KeyID(pub ed25519.PublicKey) string {
	sum := sha256.Sum256(pub)
	return hex.EncodeToString(sum[:8])
}

// ParseKeys reads the keys a build carries: base64url public keys, comma-separated, one or two.
func ParseKeys(s string) ([]ed25519.PublicKey, error) {
	var keys []ed25519.PublicKey
	seen := map[string]bool{}
	for _, item := range strings.Split(s, ",") {
		item = strings.TrimSpace(item)
		if item == "" {
			continue
		}
		k, err := protocol.ParsePublicKey(item)
		if err != nil {
			return nil, fmt.Errorf("release key: %w", err)
		}
		if seen[KeyID(k)] {
			return nil, errors.New("release key: the same key twice")
		}
		seen[KeyID(k)] = true
		keys = append(keys, k)
	}
	if len(keys) == 0 {
		return nil, errors.New("this build has no release key")
	}
	if len(keys) > MaxKeys {
		return nil, fmt.Errorf("release key: at most %d", MaxKeys)
	}
	return keys, nil
}

// Sign makes release-list.json.sig for a list's exact bytes, with one key or, during a rotation, two. The
// signer does this with the offline keys; the program only verifies. Here for tests and the signer's reference.
func Sign(list []byte, keys ...ed25519.PrivateKey) []byte { return signWith(domain, list, keys...) }

// Message is the exact bytes the release key signs for a list: its domain, then the list's bytes. The
// release tool hands them to the KMS.
func Message(list []byte) []byte { return append([]byte(domain), list...) }

func signWith(dom string, list []byte, keys ...ed25519.PrivateKey) []byte {
	msg := append([]byte(dom), list...)
	f := sigFile{Format: Format}
	for _, k := range keys {
		f.Sigs = append(f.Sigs, signature{KeyID: KeyID(k.Public().(ed25519.PublicKey)),
			Sig: protocol.B64.EncodeToString(ed25519.Sign(k, msg))})
	}
	out, _ := json.Marshal(f)
	return out
}

// Load checks a list's signatures against the built-in keys and every rule in docs/release-list.md, but not
// the time. It is how a machine reads back the list it holds: one that has expired since still names the
// packs the machine runs (Expired says so, and CheckUpdate refuses). A new list is taken through Verify.
func Load(list, sig []byte, keys []ed25519.PublicKey) (*List, error) {
	if err := checkSigs(domain, list, sig, keys); err != nil {
		return nil, err
	}
	return parse(list)
}

// checkSigs checks a signature file over dom and the bytes: the release list's rules, shared with the pool
// list (pool.go), which is signed by the same keys under a domain of its own.
func checkSigs(dom string, list, sig []byte, keys []ed25519.PublicKey) error {
	var s sigFile
	if err := protocol.DecodeStrict(sig, &s); err != nil {
		return problem("bad_signature", "the signature file: %v", err)
	}
	if s.Format != Format {
		return problem("bad_signature", "signature format %d", s.Format)
	}
	if len(s.Sigs) == 0 || len(s.Sigs) > MaxKeys {
		return problem("bad_signature", "one or two signatures")
	}
	msg := append([]byte(dom), list...)
	good, seen := 0, map[string]bool{}
	for _, sg := range s.Sigs {
		if seen[sg.KeyID] {
			return problem("bad_signature", "key %q signs twice", sg.KeyID)
		}
		seen[sg.KeyID] = true
		var key ed25519.PublicKey
		for _, k := range keys {
			if KeyID(k) == sg.KeyID {
				key = k
			}
		}
		if key == nil {
			continue // a key this build does not carry: the next or the last one of a rotation
		}
		// A signature by a key this build trusts must hold, even when the other one does: a bad one means
		// the file was changed, and is never outvoted.
		raw, err := protocol.B64.DecodeString(sg.Sig)
		if err != nil || len(raw) != ed25519.SignatureSize || !ed25519.Verify(key, msg, raw) {
			return problem("bad_signature", "the signature by key %q does not match the list", sg.KeyID)
		}
		good++
	}
	if good == 0 {
		return problem("unknown_key", "signed only by keys this build does not carry")
	}
	return nil
}

// Verify is Load and the time: a list is taken only between issued_at and expires_at. It does not compare
// serials: the caller stores the highest it has taken, on its own, and refuses any list at or below it (Newer).
func Verify(list, sig []byte, keys []ed25519.PublicKey, now time.Time) (*List, error) {
	l, err := Load(list, sig, keys)
	if err != nil {
		return nil, err
	}
	if now.Add(Skew).Before(l.IssuedAt) {
		return nil, problem("not_yet_valid", "issued %s", l.IssuedAt.Format(time.RFC3339))
	}
	if l.Expired(now) {
		return nil, problem("release_list_expired", "expired %s", l.ExpiresAt.Format(time.RFC3339))
	}
	return l, nil
}

// Expired says whether the list's validity has ended, with the clock allowance.
func (l *List) Expired(now time.Time) bool { return !now.Add(-Skew).Before(l.ExpiresAt) }

// Standing is whether a program version may take new work under this list: only a supported one, and only
// while the list is not long past its expiry. The program checks this itself, so a Wedge that never sends
// `update` cannot keep it on a dropped version.
func (l *List) Standing(running string, now time.Time) error {
	if now.After(l.ExpiresAt.Add(MaxStale)) {
		return problem("release_list_stale", "the list this machine holds expired %s; it needs a fresh one",
			l.ExpiresAt.Format(time.RFC3339))
	}
	if !l.IsSupported(running) {
		return problem("update_needed", "%s is no longer supported; the current version is %s", running, l.Current())
	}
	return nil
}

// Newer says whether a list may replace the one a machine holds: its serial must be higher.
func (l *List) Newer(held int64) error {
	if l.Serial <= held {
		return problem("old_serial", "serial %d is not above %d", l.Serial, held)
	}
	return nil
}

var (
	version   = regexp.MustCompile(`^(0|[1-9][0-9]{0,5})\.(0|[1-9][0-9]{0,5})\.(0|[1-9][0-9]{0,5})$`)
	osArch    = regexp.MustCompile(`^(linux|darwin|windows)-(amd64|arm64)$`)
	packTgt   = regexp.MustCompile(`^(linux|darwin|windows)-(amd64|arm64)-[a-z0-9]{1,16}$`)
	engine    = regexp.MustCompile(`^[a-z][a-z0-9-]{0,31}$`)
	hex64     = regexp.MustCompile(`^[0-9a-f]{64}$`)
	digest    = regexp.MustCompile(`^sha256:[0-9a-f]{64}$`)
	host      = regexp.MustCompile(`^[a-z0-9]([a-z0-9-]*[a-z0-9])?(\.[a-z0-9]([a-z0-9-]*[a-z0-9])?)+$`)
	bucket    = regexp.MustCompile(`^[a-z0-9][a-z0-9._-]{1,61}[a-z0-9]$`)
	maxSerial = int64(1) << 53 // a JSON number every reader holds exactly
)

// Parse checks a list's rules without its signatures or dates: what the release tool runs on a list
// before it is signed, so a list a machine would refuse is never published.
func Parse(raw []byte) (*List, error) { return parse(raw) }

// parse decodes the list strictly and checks every rule that does not depend on the time.
func parse(raw []byte) (*List, error) {
	var w wire
	if err := protocol.DecodeStrict(raw, &w); err != nil {
		return nil, problem("bad_list", "%v", err)
	}
	bad := func(format string, a ...any) (*List, error) { return nil, problem("bad_list", format, a...) }
	if w.Format != Format {
		return nil, problem("unknown_format", "format %d; this program reads %d", w.Format, Format)
	}
	if w.Serial <= 0 || w.Serial > maxSerial {
		return bad("serial %d", w.Serial)
	}
	if _, off := w.IssuedAt.Zone(); off != 0 {
		return bad("issued_at is not UTC")
	}
	if _, off := w.ExpiresAt.Zone(); off != 0 {
		return bad("expires_at is not UTC")
	}
	if w.IssuedAt.IsZero() || !w.ExpiresAt.After(w.IssuedAt) || w.ExpiresAt.Sub(w.IssuedAt) > MaxLife {
		return bad("expires_at must be after issued_at and at most %d days later", int(MaxLife.Hours()/24))
	}
	l := &List{Format: w.Format, Serial: w.Serial, IssuedAt: w.IssuedAt, ExpiresAt: w.ExpiresAt,
		Programs: w.Programs, Supported: w.Supported, Storage: w.Storage}

	if len(l.Programs) == 0 {
		return bad("no program builds")
	}
	versions := map[string]bool{}
	builds := map[string]bool{}
	for _, p := range l.Programs {
		ext := ".tar.gz"
		if strings.HasPrefix(p.Target, "windows-") {
			ext = ".zip"
		}
		switch {
		case !version.MatchString(p.Version):
			return bad("program version %q", p.Version)
		case !osArch.MatchString(p.Target):
			return bad("program target %q", p.Target)
		case p.Archive != "ligax-node-"+p.Version+"-"+p.Target+ext:
			return bad("program archive %q is not ligax-node-%s-%s%s", p.Archive, p.Version, p.Target, ext)
		case !hex64.MatchString(p.SHA256) || p.Size <= 0:
			return bad("program %s %s: sha256 and size", p.Version, p.Target)
		case builds[p.Version+" "+p.Target]:
			return bad("program %s %s twice", p.Version, p.Target)
		}
		builds[p.Version+" "+p.Target] = true
		versions[p.Version] = true
	}
	// supported is exactly the versions with builds, newest first, at most three: the list offers no build
	// it does not support, so nothing can pick an older one, and a version pulled for a flaw leaves both.
	if len(l.Supported) == 0 || len(l.Supported) > 3 || len(l.Supported) != len(versions) {
		return bad("supported names every program version in the list, at most three")
	}
	for i, v := range l.Supported {
		if !versions[v] || (i > 0 && Compare(l.Supported[i-1], v) <= 0) {
			return bad("supported must name the program versions newest first, each once; %q is out of place", v)
		}
	}

	packs, archives := map[string]bool{}, map[string]bool{}
	for _, item := range w.Packs {
		var keys map[string]json.RawMessage
		if err := json.Unmarshal(item, &keys); err != nil {
			return bad("a pack is not an object")
		}
		var p Pack
		if _, isImage := keys["image"]; isImage {
			var err error
			if p, err = parseImage(item); err != nil {
				return nil, err
			}
		} else {
			var np nativePack
			if err := protocol.DecodeStrict(item, &np); err != nil {
				return bad("pack: %v", err)
			}
			p = Pack{Engine: np.Engine, Version: np.Version, Target: np.Target, Spec: np.Spec,
				Archive: np.Archive, SHA256: np.SHA256, Size: np.Size}
			ext := ".tar.gz"
			if strings.HasPrefix(p.Target, "windows-") {
				ext = ".zip"
			}
			if p.Archive != p.Engine+"-"+p.Version+"-"+p.Target+ext || !hex64.MatchString(p.SHA256) || p.Size <= 0 {
				return bad("pack %s %s: archive %s-%s-%s%s, sha256 and size", p.Engine, p.Target,
					p.Engine, p.Version, p.Target, ext)
			}
		}
		if err := checkPack(p); err != nil {
			return nil, err
		}
		if packs[fmt.Sprint(p.Engine, " ", p.Target, " ", p.Spec)] {
			return bad("pack %s %s spec %d twice", p.Engine, p.Target, p.Spec)
		}
		// One entry per engine, target and spec: while supported programs speak different specs, the list
		// carries a pack for each, so none of them is left without one.
		packs[fmt.Sprint(p.Engine, " ", p.Target, " ", p.Spec)] = true
		if p.Archive != "" {
			// One object per name at the release address: two packs cannot share one.
			if archives[p.Archive] {
				return bad("pack archive %s twice", p.Archive)
			}
			archives[p.Archive] = true
		}
		l.Packs = append(l.Packs, p)
	}

	for _, b := range l.Storage {
		if !host.MatchString(b.Host) || !bucket.MatchString(b.Name) {
			return bad("storage %s/%s", b.Host, b.Name)
		}
	}
	return l, nil
}

// parseImage reads an image pack entry strictly: it can carry no native pack's field, and its image is a
// Linux pack's manifest digest. Shared by the release list and the pool list (pool.go).
func parseImage(item json.RawMessage) (Pack, error) {
	var ip imagePack
	if err := protocol.DecodeStrict(item, &ip); err != nil {
		return Pack{}, problem("bad_list", "pack: %v", err)
	}
	p := Pack{Engine: ip.Engine, Version: ip.Version, Target: ip.Target, Spec: ip.Spec, Image: ip.Image}
	if !strings.HasPrefix(p.Target, "linux-") || !digest.MatchString(p.Image) {
		return Pack{}, problem("bad_list", "pack %s %s: an image is a Linux pack's manifest digest, sha256:<64 hex>",
			p.Engine, p.Target)
	}
	return p, nil
}

// checkPack is the rules every pack entry meets, whichever its shape and whichever list carries it.
func checkPack(p Pack) error {
	switch {
	case !engine.MatchString(p.Engine):
		return problem("bad_list", "pack engine %q", p.Engine)
	case !version.MatchString(p.Version):
		return problem("bad_list", "pack %s version %q", p.Engine, p.Version)
	case !packTgt.MatchString(p.Target):
		return problem("bad_list", "pack %s target %q", p.Engine, p.Target)
	case p.Spec < 1:
		return problem("bad_list", "pack %s spec %d", p.Engine, p.Spec)
	}
	return nil
}

// Current is the newest program version in the list.
func (l *List) Current() string {
	cur := ""
	for _, p := range l.Programs {
		if cur == "" || Compare(p.Version, cur) > 0 {
			cur = p.Version
		}
	}
	return cur
}

// IsSupported says whether Wedge still gives work to a program version (R6.3).
func (l *List) IsSupported(v string) bool {
	for _, s := range l.Supported {
		if s == v {
			return true
		}
	}
	return false
}

// Build is the program build for a version and target, if the list has one.
func (l *List) Build(version, target string) (Program, bool) {
	for _, p := range l.Programs {
		if p.Version == version && p.Target == target {
			return p, true
		}
	}
	return Program{}, false
}

// PacksFor are the packs built for a machine's GOOS-GOARCH that speak a spec this program speaks. Which
// build of an engine a machine uses (cpu, cuda13, metal) is the machine's choice, from its own hardware. Where
// one engine has packs for two specs, both are returned: the caller takes the highest it speaks.
func (l *List) PacksFor(target string, specs ...int) []Pack {
	var out []Pack
	for _, p := range l.Packs {
		if !strings.HasPrefix(p.Target, target+"-") {
			continue
		}
		for _, s := range specs {
			if p.Spec == s {
				out = append(out, p)
				break
			}
		}
	}
	return out
}

// Ref is how internal/runs names the pack: <archive>@sha256:<hex> for a native pack, and for an image the
// registry path built into the program, then its digest. The list never names a registry.
func (p Pack) Ref(registry string) string {
	if p.Image != "" {
		return registry + "/" + p.Engine + "@" + p.Image
	}
	return p.Archive + "@sha256:" + p.SHA256
}

// Compare orders two MAJOR.MINOR.PATCH versions: -1, 0 or 1. A version that does not parse sorts first,
// so it is never taken as newer.
func Compare(a, b string) int {
	pa, okA := parts(a)
	pb, okB := parts(b)
	switch {
	case !okA && !okB:
		return strings.Compare(a, b)
	case !okA:
		return -1
	case !okB:
		return 1
	}
	for i := range pa {
		if pa[i] != pb[i] {
			if pa[i] < pb[i] {
				return -1
			}
			return 1
		}
	}
	return 0
}

func parts(v string) ([3]int, bool) {
	var out [3]int
	m := version.FindStringSubmatch(v)
	if m == nil {
		return out, false
	}
	for i := range out {
		out[i], _ = strconv.Atoi(m[i+1])
	}
	return out, true
}

// CheckUpdate is the program's check of an `update` order against the list it holds: the hash and the
// archive's name come from the list, never from the order (docs/release-list.md, "The update order").
func (l *List) CheckUpdate(running, target string, u protocol.Update, now time.Time) (Program, error) {
	if l.Expired(now) {
		return Program{}, problem("release_list_expired", "the list this machine holds expired %s",
			l.ExpiresAt.Format(time.RFC3339))
	}
	b, ok := l.Build(u.Version, target)
	if !ok {
		return Program{}, problem("not_in_release_list", "no %s build of %s", target, u.Version)
	}
	// Never back to an older version, with one exception: a running version the list no longer supports (it
	// was pulled) may move to any supported one, or a pulled current version would leave its machines idle
	// until a newer one is built. Wedge cannot make the running version unsupported; only a signed list can.
	if Compare(u.Version, running) <= 0 && l.IsSupported(running) {
		return Program{}, problem("downgrade", "%s is not newer than %s", u.Version, running)
	}
	if !l.IsSupported(u.Version) {
		return Program{}, problem("not_in_release_list", "%s is not supported", u.Version)
	}
	// The link's path, not the whole link: a signed storage link carries its signature in the query.
	link, err := url.Parse(u.Link)
	if err != nil || path.Base(link.Path) != b.Archive || u.SHA256 != b.SHA256 {
		return Program{}, problem("mismatch", "the order's link or sha256 is not the list's %s", b.Archive)
	}
	return b, nil
}
