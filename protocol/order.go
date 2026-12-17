package protocol

import (
	"bytes"
	"crypto/ed25519"
	"encoding/json"
	"fmt"
	"io"
	"net/url"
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

// Order is a checked order. Args is the action's own struct (see Actions).
type Order struct {
	V         int             `json:"v"`
	ID        string          `json:"id"`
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
	// LinkHost says whether a link may point at a host. Every link in an order must be https to a
	// host it allows (R5.2: downloads and uploads only from a fixed list of storage addresses).
	LinkHost func(host string) bool
}

type Base struct {
	RepoID   string `json:"repo_id"`
	Revision string `json:"revision"`
}

type TrainLinks struct {
	Dataset string  `json:"dataset"`
	HeldOut *string `json:"held_out"` // may be null: no held-out set
	Events  string  `json:"events"`
	Uploads string  `json:"uploads"`
}

type TrainStart struct {
	JobID   string `json:"job_id"`
	Attempt int    `json:"attempt"`
	Engine  string `json:"engine"`
	Base    Base   `json:"base"`
	Method  string `json:"method"`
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

type AdapterLoad struct {
	Name   string `json:"name"`
	Base   Base   `json:"base"`
	Format string `json:"format"`
	Link   string `json:"link"`
	SHA256 string `json:"sha256"`
}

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
	"model.start":    func() any { return &ModelName{} },
	"model.stop":     func() any { return &ModelName{} },
	"model.restart":  func() any { return &ModelName{} },
	"adapter.load":   func() any { return &AdapterLoad{} },
	"adapter.unload": func() any { return &ModelName{} },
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
	case o.V != 1:
		return nil, refuse("bad_version", "order version %d", o.V)
	case o.ID == "":
		return nil, refuse("bad_order", "empty id")
	case !utc(o.IssuedAt) || !utc(o.ExpiresAt):
		return nil, refuse("bad_order", "times must be in UTC")
	case o.MachineID != want.MachineID:
		return nil, refuse("wrong_machine", "order is for another machine")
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
	if err := checkValues(args, want.LinkHost); err != nil {
		return nil, err
	}
	o.Args = args
	return &o, nil
}

func utc(t time.Time) bool {
	_, off := t.Zone()
	return off == 0
}

var hex64 = regexp.MustCompile(`^[0-9a-f]{64}$`)

// checkValues refuses values the types alone allow: empty names, attempts below 1, hashes that are
// not SHA-256, and links that are not https to an allowed host.
func checkValues(args any, linkHost func(string) bool) error {
	link := func(field, u string) error {
		p, err := url.Parse(u)
		if err != nil || p.Scheme != "https" || p.Host == "" || p.User != nil {
			return refuse("bad_link", "%s is not an https link", field)
		}
		if linkHost == nil || !linkHost(p.Hostname()) {
			return refuse("bad_link", "%s points at a host this program does not use", field)
		}
		return nil
	}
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
	var errs []error
	switch a := args.(type) {
	case *TrainStart:
		errs = append(errs, nonEmpty("job_id", a.JobID), nonEmpty("engine", a.Engine),
			nonEmpty("base.repo_id", a.Base.RepoID), nonEmpty("base.revision", a.Base.Revision),
			nonEmpty("method", a.Method), link("links.dataset", a.Links.Dataset),
			link("links.events", a.Links.Events), link("links.uploads", a.Links.Uploads))
		if a.Links.HeldOut != nil {
			errs = append(errs, link("links.held_out", *a.Links.HeldOut))
		}
		if a.Attempt < 1 {
			errs = append(errs, refuse("bad_order", "attempt must be 1 or more"))
		}
	case *TrainStop:
		errs = append(errs, nonEmpty("job_id", a.JobID))
		if a.Attempt < 1 {
			errs = append(errs, refuse("bad_order", "attempt must be 1 or more"))
		}
	case *ModelName:
		errs = append(errs, nonEmpty("name", a.Name))
	case *AdapterLoad:
		errs = append(errs, nonEmpty("name", a.Name), nonEmpty("format", a.Format),
			nonEmpty("base.repo_id", a.Base.RepoID), nonEmpty("base.revision", a.Base.Revision),
			link("link", a.Link), sum("sha256", a.SHA256))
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
// structs. A field may be null only when its Go type is a pointer (TrainLinks.HeldOut).
func allPresent(raw []byte, t reflect.Type, at string) error {
	for t.Kind() == reflect.Pointer {
		t = t.Elem()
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
