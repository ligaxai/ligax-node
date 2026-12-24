package protocol

import (
	"bytes"
	"crypto/ed25519"
	"encoding/json"
	"fmt"
	"io"
	"net/url"
	"path"
	"reflect"
	"regexp"
	"strings"
	"time"
)

// Signed is an order as it travels: the order's exact JSON bytes and their signature.
type Signed struct {
	Order string `json:"order"`
	Sig   string `json:"sig"`
}

// OrderVersion is the order format this program reads. Version 2 (M4) added `seq`, hashes for every
// file a run fetches, `prepare`, `adapter.delete`, and links scoped to a storage bucket.
const OrderVersion = 2

// Order is a checked order. Args is the action's own struct (see Actions).
type Order struct {
	V         int             `json:"v"`
	ID        string          `json:"id"`
	Seq       int64           `json:"seq"`
	MachineID string          `json:"machine_id"`
	Action    string          `json:"action"`
	IssuedAt  time.Time       `json:"issued_at"`
	ExpiresAt time.Time       `json:"expires_at"`
	RawArgs   json.RawMessage `json:"args"`
	Args      any             `json:"-"`
}

// MaxOrderLife is the longest an order may be valid for, and MaxSkew how far ahead of this machine's
// clock an order may say it was issued. A machine must remember the ids it carried out, across
// restarts, until each one's expires_at: that is what stops a replay.
const (
	MaxOrderLife = 10 * time.Minute
	MaxSkew      = 60 * time.Second
)

// Expect is what an order must match on this machine.
type Expect struct {
	MachineID string
	Now       time.Time
	// LastSeq is the highest seq this machine carried out. An order whose seq is not higher is refused
	// (old_seq), so an order kept back and sent later cannot undo a newer one.
	LastSeq int64
	// Storage is where links may point (R5.2): every link in an order must be https into one of these
	// buckets. Empty refuses every link.
	Storage Storage
}

// Bucket is one storage bucket a machine may read from and write to.
type Bucket struct {
	Host string `json:"host"`
	Name string `json:"name"`
}

// Storage is the list of buckets order links may point into: from the signed release list in a release build,
// written at join in a test build.
type Storage []Bucket

// File is one file a run fetches: its name on disk, where it comes from and its SHA-256.
type File struct {
	Name   string `json:"name"`
	Link   string `json:"link"`
	SHA256 string `json:"sha256"`
}

// Base names a base model at a pinned revision.
type Base struct {
	RepoID   string `json:"repo_id"`
	Revision string `json:"revision"`
}

// BaseFiles is a base with every file it needs, each checked by hash (R5.4).
type BaseFiles struct {
	RepoID   string `json:"repo_id"`
	Revision string `json:"revision"`
	Files    []File `json:"files"`
}

// FileLink is one file fetched by link and checked by hash.
type FileLink struct {
	Link   string `json:"link"`
	SHA256 string `json:"sha256"`
}

// TrainLinks are the run's data. Events and uploads go to Wedge, not to storage: the program sends
// reports to its own Wedge address and asks for upload links when it uploads (SPEC "Uploads").
type TrainLinks struct {
	Dataset FileLink  `json:"dataset"`
	HeldOut *FileLink `json:"held_out"` // may be null: no held-out set
}

type TrainStart struct {
	JobID   string `json:"job_id"`
	Attempt int    `json:"attempt"`
	Engine  string `json:"engine"`
	// Base is the base the run trains on, or null for a trainer that uses none (LightGBM in train-decision).
	// Only an explicit null means "no base": the field is still required, and a base sent empty
	// ({"repo_id":"","revision":"","files":[]}) is refused as before, so a signer that lost a base by mistake
	// is caught here instead of training base-free. Whether the method really needs no base is the pack's to
	// say: a base-using method sent null ends with the pack's base_missing.
	Base   *BaseFiles `json:"base"`
	Method string     `json:"method"`
	// Settings is the trainer's own keys: the one part not checked field by field (SPEC).
	Settings map[string]any `json:"settings"`
	Links    TrainLinks     `json:"links"`
}

type TrainStop struct {
	JobID   string `json:"job_id"`
	Attempt int    `json:"attempt"`
}

type ModelName struct {
	Name string `json:"name"`
}

// Prepare fetches and checks a base ahead of a run, a self-test or a model (R5.1 "prepare model").
type Prepare struct {
	Base BaseFiles `json:"base"`
}

// AdapterLoad puts a trained adapter on the machine's model server for its base (M5c). Every file is named with
// its hash, as a base's are (M5-D1): the machine fetches each, checks it, and keeps only what matches. Name is
// what a chat asks for (`model`), and the folder the files are kept in, so it is a plain name, never a path.
type AdapterLoad struct {
	Name   string `json:"name"`
	Base   Base   `json:"base"`
	Format string `json:"format"`
	Files  []File `json:"files"`
}

// Adapter formats (engine/SPEC.md "Adapter formats") and the files each one is: exactly these, no more.
const (
	FormatPEFT = "peft-safetensors"
	FormatMLX  = "mlx-lora"
	FormatGGUF = "gguf-lora"
)

// AdapterFiles is the file set of each format. gguf-lora is one file whose name ends in .gguf; "" stands for it.
var AdapterFiles = map[string][]string{
	FormatPEFT: {"adapter_config.json", "adapter_model.safetensors"},
	FormatMLX:  {"adapter_config.json", "adapters.safetensors"},
	FormatGGUF: {""},
}

// AdapterName is the rule for an adapter's name: a chat's `model`, and a folder name on the machine.
var AdapterName = regexp.MustCompile(`^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$`)

// ModelServe declares a model server for one base on this machine, with the memory it may take (M2 of the
// retire-old-worker lane): a machine runs several servers at once, one per base, each started and stopped by
// orders, and each refused when the servers' memory together would pass what the machine keeps for serving.
// MemoryBytes is the base's memory need, from Wedge's catalogue, and is what the server's pack is held to
// (memory_cap_bytes). BaseChat serves the base itself, by its repo id, with no adapter: the decisions writer.
// Sent again it changes the server in place; model.unserve ends it.
type ModelServe struct {
	Base        Base   `json:"base"`
	Engine      string `json:"engine"`
	MemoryBytes int64  `json:"memory_bytes"`
	BaseChat    bool   `json:"base_chat"`
}

// BuildStart merges a trained adapter into its base and exports the result, on a machine that trains (M3 of the
// retire-old-worker lane): what the old per-box worker's "Full" and "Compact" builds made. It is a run like a
// training: it takes the box training lock, fetches its base and adapter by hash, reports progress with its
// job_id and attempt, uploads through write-once links asked for at upload time, is stopped by train.stop, and
// ends with one last report. Kind is BuildMerged (16-bit safetensors, sharded) or BuildCompact (one GGUF file,
// q4_k_m). Adapter is the stored copy of the trained adapter, every file named with its hash.
type BuildStart struct {
	JobID   string       `json:"job_id"`
	Attempt int          `json:"attempt"`
	Engine  string       `json:"engine"`
	Kind    string       `json:"kind"`
	Base    BaseFiles    `json:"base"`
	Adapter BuildAdapter `json:"adapter"`
}

// BuildAdapter is the adapter a build merges: exactly its format's files, each with its hash.
type BuildAdapter struct {
	Format string `json:"format"`
	Files  []File `json:"files"`
}

// Build kinds: Wedge's own names for them (ligax-wedge platform-ft BUILD_KINDS).
const (
	BuildMerged  = "merged"
	BuildCompact = "compact"
)

// BuildKinds are the kinds a build.start may ask for.
var BuildKinds = map[string]bool{BuildMerged: true, BuildCompact: true}

type Update struct {
	Version string `json:"version"`
	Link    string `json:"link"`
	SHA256  string `json:"sha256"`
}

type Empty struct{}

// actions is the fixed list of what an order may ask. The program never runs a command it was sent.
// Unexported so nothing linked into the program can add one.
var actions = map[string]func() any{
	"train.start":    func() any { return &TrainStart{} },
	"train.stop":     func() any { return &TrainStop{} },
	"build.start":    func() any { return &BuildStart{} },
	"model.start":    func() any { return &ModelName{} },
	"model.stop":     func() any { return &ModelName{} },
	"model.restart":  func() any { return &ModelName{} },
	"model.serve":    func() any { return &ModelServe{} },
	"model.unserve":  func() any { return &ModelName{} },
	"adapter.load":   func() any { return &AdapterLoad{} },
	"adapter.unload": func() any { return &ModelName{} },
	"adapter.delete": func() any { return &ModelName{} },
	"prepare":        func() any { return &Prepare{} },
	"recheck":        func() any { return &Empty{} },
	"update":         func() any { return &Update{} },
	"remove":         func() any { return &Empty{} },
}

// Refusal says why an order was not carried out. Code is stable; the text is for logs.
type Refusal struct {
	Code string
	Text string
}

func (r *Refusal) Error() string { return r.Code + ": " + r.Text }

func refuse(code, format string, a ...any) error {
	return &Refusal{Code: code, Text: fmt.Sprintf(format, a...)}
}

// SignOrder signs an order's exact bytes. Wedge does this; the program only verifies.
func SignOrder(key ed25519.PrivateKey, order []byte) Signed {
	return Signed{Order: B64.EncodeToString(order), Sig: B64.EncodeToString(ed25519.Sign(key, order))}
}

// VerifyOrder checks a signed order for this machine and returns it with its args decoded. The bytes
// that were signed are the bytes that are read: nothing is re-encoded before the check. Every field is
// required, no other is allowed (names compared exactly), and the same key twice is refused (two
// parsers could keep different ones). Replays are the caller's to refuse, by id, until expires_at.
func VerifyOrder(orderKey ed25519.PublicKey, s Signed, want Expect) (*Order, error) {
	raw, err := B64.DecodeString(s.Order)
	if err != nil {
		return nil, refuse("bad_encoding", "order is not base64url")
	}
	sig, err := B64.DecodeString(s.Sig)
	if err != nil || len(sig) != ed25519.SignatureSize {
		return nil, refuse("bad_signature", "signature is not a base64url Ed25519 signature")
	}
	if len(orderKey) != ed25519.PublicKeySize || !ed25519.Verify(orderKey, raw, sig) {
		return nil, refuse("bad_signature", "signature does not match")
	}
	// The version is read before the strict decode, so an order of another version is refused as
	// bad_version, not as bad_order for a field this version does not know.
	var peek struct {
		V *int `json:"v"`
	}
	if err := json.Unmarshal(raw, &peek); err != nil {
		return nil, refuse("bad_order", "the order is not a JSON object")
	}
	if peek.V == nil || *peek.V != OrderVersion {
		return nil, refuse("bad_version", "order version is not %d", OrderVersion)
	}
	var o Order
	if err := strictDecode(raw, &o); err != nil {
		return nil, err
	}
	var times struct {
		IssuedAt  string `json:"issued_at"`
		ExpiresAt string `json:"expires_at"`
	}
	_ = json.Unmarshal(raw, &times) // already decoded strictly above
	switch {
	case !strings.HasSuffix(times.IssuedAt, "Z") || !strings.HasSuffix(times.ExpiresAt, "Z"):
		// Written as Z, never +00:00: every implementation reads the same bytes the same way.
		return nil, refuse("bad_order", "times must be in UTC, written with Z")
	case o.ID == "":
		return nil, refuse("bad_order", "empty id")
	case o.Seq < 1:
		return nil, refuse("bad_order", "seq must be 1 or more")
	case !utc(o.IssuedAt) || !utc(o.ExpiresAt):
		return nil, refuse("bad_order", "times must be in UTC")
	case o.MachineID != want.MachineID:
		return nil, refuse("wrong_machine", "order is for another machine")
	case o.Seq <= want.LastSeq:
		return nil, refuse("old_seq", "seq %d is not after %d", o.Seq, want.LastSeq)
	case !o.ExpiresAt.After(o.IssuedAt) || o.ExpiresAt.Sub(o.IssuedAt) > MaxOrderLife:
		return nil, refuse("bad_order", "order life must be over 0 and at most %s", MaxOrderLife)
	case o.IssuedAt.After(want.Now.Add(MaxSkew)):
		return nil, refuse("not_yet", "order issued in the future")
	case !want.Now.Before(o.ExpiresAt):
		return nil, refuse("expired", "order expired at %s", o.ExpiresAt.Format(time.RFC3339))
	}
	newArgs, ok := actions[o.Action]
	if !ok {
		return nil, refuse("unknown_action", "action %q is not one this program carries out", o.Action)
	}
	args := newArgs()
	if err := strictDecode(o.RawArgs, args); err != nil {
		return nil, err
	}
	if err := checkValues(args, want.Storage); err != nil {
		return nil, err
	}
	o.Args = args
	return &o, nil
}

func utc(t time.Time) bool {
	_, off := t.Zone()
	return off == 0
}

var (
	hex64    = regexp.MustCompile(`^[0-9a-f]{64}$`)
	fileName = regexp.MustCompile(`^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$`)
)

// fileKinds are the only files a base may hold: safetensors weights and plain text (R5.4). No
// pickled weights, nothing that runs code when it is read.
var fileKinds = []string{".safetensors", ".json", ".txt", ".model", ".jinja"}

// MaxBaseFiles caps the files of one base.
const MaxBaseFiles = 64

// CheckLink refuses a link that is not https into one of the storage buckets. Orders are checked with
// it, and so is every upload link Wedge answers with, which is not a signed order (SPEC "Uploads").
//
// Only path-style links are taken: https://<host>/<bucket>/<object>. A host serves every bucket in
// the world, so the bucket is what is checked; the path must be clean (no "..", "//" or escaped
// slashes) so that the bucket read here is the bucket the storage service reads.
func CheckLink(field, u string, storage Storage) error {
	p, err := url.Parse(u)
	if err != nil || p.Scheme != "https" || p.Host == "" || p.User != nil || p.Fragment != "" || p.Opaque != "" {
		return refuse("bad_link", "%s is not an https link", field)
	}
	if p.Port() != "" {
		return refuse("bad_link", "%s names a port", field)
	}
	esc := strings.ToLower(p.EscapedPath())
	if strings.Contains(esc, "%2f") || strings.Contains(esc, "%5c") || strings.Contains(p.Path, "\\") ||
		path.Clean(p.Path) != p.Path || !strings.HasPrefix(p.Path, "/") {
		return refuse("bad_link", "%s has a path that is not clean", field)
	}
	bucket, object, ok := strings.Cut(strings.TrimPrefix(p.Path, "/"), "/")
	if !ok || bucket == "" || object == "" {
		return refuse("bad_link", "%s does not name a bucket and an object", field)
	}
	for _, b := range storage {
		if p.Host == b.Host && bucket == b.Name {
			return nil
		}
	}
	return refuse("bad_link", "%s points at storage this program does not use", field)
}

// checkValues refuses values the types alone allow: empty names, attempts below 1, hashes that are
// not SHA-256, files a base may not hold, and links outside the storage list.
func checkValues(args any, storage Storage) error {
	link := func(field, u string) error { return CheckLink(field, u, storage) }
	nonEmpty := func(field, v string) error {
		if strings.TrimSpace(v) == "" {
			return refuse("bad_order", "%s is empty", field)
		}
		return nil
	}
	sum := func(field, v string) error {
		if !hex64.MatchString(v) {
			return refuse("bad_order", "%s is not a lowercase SHA-256", field)
		}
		return nil
	}
	fileLink := func(field string, f FileLink) []error {
		return []error{link(field+".link", f.Link), sum(field+".sha256", f.SHA256)}
	}
	base := func(b BaseFiles) []error {
		errs := []error{nonEmpty("base.repo_id", b.RepoID), nonEmpty("base.revision", b.Revision)}
		if len(b.Files) == 0 || len(b.Files) > MaxBaseFiles {
			return append(errs, refuse("bad_order", "base.files must hold 1 to %d files", MaxBaseFiles))
		}
		seen, weights := map[string]bool{}, false
		for _, f := range b.Files {
			if !fileName.MatchString(f.Name) || seen[f.Name] {
				errs = append(errs, refuse("bad_order", "base file name %q is not allowed or appears twice", f.Name))
				continue
			}
			seen[f.Name] = true
			kind := ""
			for _, k := range fileKinds {
				if strings.HasSuffix(f.Name, k) {
					kind = k
				}
			}
			if kind == "" {
				errs = append(errs, refuse("bad_order", "base file %q is not a kind a base may hold", f.Name))
			}
			weights = weights || kind == ".safetensors"
			errs = append(errs, link("base.files.link", f.Link), sum("base.files.sha256", f.SHA256))
		}
		if !weights {
			errs = append(errs, refuse("bad_order", "base has no safetensors weights"))
		}
		return errs
	}
	var errs []error
	switch a := args.(type) {
	case *TrainStart:
		errs = append(errs, nonEmpty("job_id", a.JobID), nonEmpty("engine", a.Engine), nonEmpty("method", a.Method))
		if a.Base != nil {
			errs = append(errs, base(*a.Base)...)
		}
		errs = append(errs, fileLink("links.dataset", a.Links.Dataset)...)
		if a.Links.HeldOut != nil {
			errs = append(errs, fileLink("links.held_out", *a.Links.HeldOut)...)
		}
		if a.Attempt < 1 {
			errs = append(errs, refuse("bad_order", "attempt must be 1 or more"))
		}
	case *TrainStop:
		errs = append(errs, nonEmpty("job_id", a.JobID))
		if a.Attempt < 1 {
			errs = append(errs, refuse("bad_order", "attempt must be 1 or more"))
		}
	case *Prepare:
		errs = append(errs, base(a.Base)...)
	case *ModelName:
		errs = append(errs, nonEmpty("name", a.Name))
	case *ModelServe:
		errs = append(errs, nonEmpty("base.repo_id", a.Base.RepoID), nonEmpty("base.revision", a.Base.Revision),
			nonEmpty("engine", a.Engine))
		if a.MemoryBytes < 1 {
			// A declared server always has its budget: one without is what adapter.load alone makes, and that
			// one takes the whole machine (SPEC "Several model servers").
			errs = append(errs, refuse("bad_order", "memory_bytes must be 1 or more"))
		}
	case *AdapterLoad:
		errs = append(errs, nonEmpty("base.repo_id", a.Base.RepoID), nonEmpty("base.revision", a.Base.Revision))
		if !AdapterName.MatchString(a.Name) {
			errs = append(errs, refuse("bad_order", "name %q is not a plain name", a.Name))
		}
		errs = append(errs, adapterFiles(a.Format, a.Files, link, sum)...)
	case *BuildStart:
		errs = append(errs, nonEmpty("job_id", a.JobID), nonEmpty("engine", a.Engine))
		if a.Attempt < 1 {
			errs = append(errs, refuse("bad_order", "attempt must be 1 or more"))
		}
		if !BuildKinds[a.Kind] {
			errs = append(errs, refuse("bad_order", "kind %q is not a build kind", a.Kind))
		}
		errs = append(errs, base(a.Base)...)
		if a.Adapter.Format != FormatPEFT {
			// A merge reads a PEFT adapter; a Mac's mlx-lora one is converted first (Wedge's format_not_buildable).
			errs = append(errs, refuse("bad_order", "a build merges a %s adapter", FormatPEFT))
		}
		errs = append(errs, adapterFiles(a.Adapter.Format, a.Adapter.Files, link, sum)...)
	case *Update:
		errs = append(errs, nonEmpty("version", a.Version), link("link", a.Link), sum("sha256", a.SHA256))
	}
	for _, e := range errs {
		if e != nil {
			return e
		}
	}
	return nil
}

// adapterFiles checks that files are exactly the file set of format, each linked into storage with its hash.
func adapterFiles(format string, files []File, link, sum func(field, v string) error) []error {
	var errs []error
	want, known := AdapterFiles[format]
	switch {
	case !known:
		return []error{refuse("bad_order", "format %q is not an adapter format", format)}
	case len(files) != len(want):
		return []error{refuse("bad_order", "a %s adapter is %d files", format, len(want))}
	}
	have := map[string]bool{}
	for _, f := range files {
		have[f.Name] = true
		errs = append(errs, link("files.link", f.Link), sum("files.sha256", f.SHA256))
	}
	for _, n := range want {
		if n == "" { // gguf-lora: one plain file name ending in .gguf
			f := files[0].Name
			if !fileName.MatchString(f) || !strings.HasSuffix(f, ".gguf") {
				errs = append(errs, refuse("bad_order", "a gguf-lora adapter is one .gguf file"))
			}
		} else if !have[n] {
			errs = append(errs, refuse("bad_order", "a %s adapter needs %s", format, n))
		}
	}
	return errs
}

// DecodeStrict is strictDecode for other signed documents (the release list): the same refusals, so
// two parsers can never read one set of bytes two ways. Its errors are Refusals with code bad_order.
func DecodeStrict(raw []byte, into any) error { return strictDecode(raw, into) }

// strictDecode refuses unknown fields, missing fields, wrong types and repeated keys, at every level
// of the struct, but not inside map-typed fields such as TrainStart.Settings.
func strictDecode(raw []byte, into any) error {
	if err := noRepeatedKeys(raw); err != nil {
		return err
	}
	if err := allPresent(raw, reflect.TypeOf(into), ""); err != nil {
		return err
	}
	d := json.NewDecoder(bytes.NewReader(raw))
	d.DisallowUnknownFields()
	if err := d.Decode(into); err != nil {
		return refuse("bad_order", "%v", err)
	}
	if _, err := d.Token(); err != io.EOF {
		return refuse("bad_order", "data after the order")
	}
	return nil
}

// allPresent checks that every field a struct names in JSON is in the object, recursing into nested
// structs and into each element of a slice of structs. A field may be null only when its Go type is a
// pointer (TrainLinks.HeldOut, TrainStart.Base).
func allPresent(raw []byte, t reflect.Type, at string) error {
	for t.Kind() == reflect.Pointer {
		t = t.Elem()
	}
	if t.Kind() == reflect.Slice && t.Elem().Kind() == reflect.Struct {
		var items []json.RawMessage
		if err := json.Unmarshal(raw, &items); err != nil {
			return refuse("bad_order", "%s is not a list", where(at))
		}
		for _, item := range items {
			if err := allPresent(item, t.Elem(), at); err != nil {
				return err
			}
		}
		return nil
	}
	if t.Kind() != reflect.Struct || t == reflect.TypeOf(time.Time{}) {
		return nil
	}
	var m map[string]json.RawMessage
	if err := json.Unmarshal(raw, &m); err != nil || m == nil {
		return refuse("bad_order", "%s is not a JSON object", where(at))
	}
	// Go's decoder matches names regardless of case, so "Action" would fill `action`. Every key must
	// be exactly one of the struct's names, byte for byte, or another parser could read the same
	// bytes differently.
	names := map[string]bool{}
	for i := 0; i < t.NumField(); i++ {
		if n, _, _ := strings.Cut(t.Field(i).Tag.Get("json"), ","); n != "" && n != "-" {
			names[n] = true
		}
	}
	for k := range m {
		if !names[k] {
			return refuse("bad_order", "unknown field %q", at+k)
		}
	}
	for i := 0; i < t.NumField(); i++ {
		f := t.Field(i)
		name, _, _ := strings.Cut(f.Tag.Get("json"), ",")
		if name == "" || name == "-" {
			continue
		}
		v, ok := m[name]
		if !ok {
			return refuse("bad_order", "missing field %q", at+name)
		}
		if string(v) == "null" {
			if f.Type.Kind() != reflect.Pointer {
				return refuse("bad_order", "field %q may not be null", at+name)
			}
			continue
		}
		if err := allPresent(v, f.Type, at+name+"."); err != nil {
			return err
		}
	}
	return nil
}

func where(at string) string {
	if at == "" {
		return "the order"
	}
	return strings.TrimSuffix(at, ".")
}

// noRepeatedKeys walks the JSON and refuses an object that names the same key twice, at any depth.
func noRepeatedKeys(raw []byte) error {
	d := json.NewDecoder(bytes.NewReader(raw))
	bad := refuse("bad_order", "not valid JSON")
	var walk func() error
	walk = func() error {
		t, err := d.Token()
		if err != nil {
			return bad
		}
		switch t {
		case json.Delim('{'):
			seen := map[string]bool{}
			for d.More() {
				k, err := d.Token()
				if err != nil {
					return bad
				}
				key := k.(string)
				if seen[key] {
					return refuse("bad_order", "key %q appears twice", key)
				}
				seen[key] = true
				if err := walk(); err != nil {
					return err
				}
			}
			if _, err := d.Token(); err != nil {
				return bad
			}
		case json.Delim('['):
			for d.More() {
				if err := walk(); err != nil {
					return err
				}
			}
			if _, err := d.Token(); err != nil {
				return bad
			}
		}
		return nil
	}
	return walk()
}
