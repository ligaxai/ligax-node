package release

import (
	"crypto/ed25519"
	"encoding/json"
	"fmt"
	"time"

	"github.com/ligaxai/ligax-node/protocol"
)

// The pool list (docs/release-list.md, "The pool list") names packs only LigaX's own machines run. It is a
// file of its own, not a field of the release list: pack entries there are decoded strictly, so a new field
// would make every program already installed, customers' included, refuse the whole release list. And no box
// carries a setting that makes it a pool box: Wedge serves the pool list only to machines LigaX owns, so every
// box's setup stays the same.

// poolDomain comes before the pool list's bytes in what is signed. It differs from the release list's, so a
// pool list never passes as a release list, nor a release list as a pool list, though the same keys sign both.
const poolDomain = "ligax-node pool list v1\n"

// PoolKind is the pool list's `kind`: one more guard, inside the signed bytes, against reading one list as the other.
const PoolKind = "pool"

// The pool list's two files, under PoolDir at the release address.
const (
	PoolDir      = "pool"
	PoolListFile = "pool-list.json"
	PoolSigFile  = "pool-list.json.sig"
)

// PoolList is a pool list that passed every check. Its packs are images only, each marked Pool.
type PoolList struct {
	Format    int       `json:"format"`
	Kind      string    `json:"kind"`
	Serial    int64     `json:"serial"`
	IssuedAt  time.Time `json:"issued_at"`
	ExpiresAt time.Time `json:"expires_at"`
	Packs     []Pack    `json:"packs"`
}

type poolWire struct {
	Format    int               `json:"format"`
	Kind      string            `json:"kind"`
	Serial    int64             `json:"serial"`
	IssuedAt  time.Time         `json:"issued_at"`
	ExpiresAt time.Time         `json:"expires_at"`
	Packs     []json.RawMessage `json:"packs"`
}

// SignPool makes pool-list.json.sig: the release list's signature file, over the pool domain. Here for tests
// and the signer's reference; the signer signs with the offline keys through PoolMessage.
func SignPool(list []byte, keys ...ed25519.PrivateKey) []byte {
	return signWith(poolDomain, list, keys...)
}

// PoolMessage is the exact bytes the release key signs for a pool list.
func PoolMessage(list []byte) []byte { return append([]byte(poolDomain), list...) }

// ParsePool checks a pool list's rules without its signatures or dates: what the release tool runs before
// signing one.
func ParsePool(raw []byte) (*PoolList, error) {
	var w poolWire
	if err := protocol.DecodeStrict(raw, &w); err != nil {
		return nil, problem("bad_list", "%v", err)
	}
	bad := func(format string, a ...any) (*PoolList, error) { return nil, problem("bad_list", format, a...) }
	if w.Format != Format {
		return nil, problem("unknown_format", "format %d; this program reads %d", w.Format, Format)
	}
	if w.Kind != PoolKind {
		return bad("kind %q is not %q", w.Kind, PoolKind)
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
	if len(w.Packs) == 0 {
		// An empty list says nothing a missing one does not: the publisher removes it instead.
		return bad("a pool list names at least one pack")
	}
	l := &PoolList{Format: w.Format, Kind: w.Kind, Serial: w.Serial, IssuedAt: w.IssuedAt, ExpiresAt: w.ExpiresAt}
	seen := map[string]bool{}
	for _, item := range w.Packs {
		var keys map[string]json.RawMessage
		if err := json.Unmarshal(item, &keys); err != nil {
			return bad("a pack is not an object")
		}
		// Images only: pool packs run on LigaX's own Linux boxes, from the pool registry. A native archive
		// would be fetched from the public release address, which is no pool at all.
		if _, isImage := keys["image"]; !isImage {
			return bad("a pool pack is an image: %s", item)
		}
		p, err := parseImage(item)
		if err != nil {
			return nil, err
		}
		if err := checkPack(p); err != nil {
			return nil, err
		}
		k := fmt.Sprint(p.Engine, " ", p.Target, " ", p.Spec)
		if seen[k] {
			return bad("pack %s %s spec %d twice", p.Engine, p.Target, p.Spec)
		}
		seen[k] = true
		p.Pool = true
		l.Packs = append(l.Packs, p)
	}
	return l, nil
}

// VerifyPool takes a pool list as a machine does: its signature by a built-in key over the pool domain, its
// rules, and its dates. There is no held copy to read back: a machine fetches it with each release list.
func VerifyPool(list, sig []byte, keys []ed25519.PublicKey, now time.Time) (*PoolList, error) {
	if err := checkSigs(poolDomain, list, sig, keys); err != nil {
		return nil, err
	}
	l, err := ParsePool(list)
	if err != nil {
		return nil, err
	}
	if now.Add(Skew).Before(l.IssuedAt) {
		return nil, problem("not_yet_valid", "issued %s", l.IssuedAt.Format(time.RFC3339))
	}
	if !now.Add(-Skew).Before(l.ExpiresAt) {
		return nil, problem("pool_list_expired", "expired %s", l.ExpiresAt.Format(time.RFC3339))
	}
	return l, nil
}

// PoolPacks are the pool packs a machine may join to the release list's: every one but those whose engine
// the release list also names (refused, by engine). A pool pack never replaces a release-list engine, so
// the pool channel can add an engine but never change which code runs one every machine has.
func PoolPacks(main *List, pool *PoolList) (packs []Pack, refused []string) {
	if main == nil || pool == nil {
		return nil, nil
	}
	named := map[string]bool{}
	for _, p := range main.Packs {
		named[p.Engine] = true
	}
	said := map[string]bool{}
	for _, p := range pool.Packs {
		if named[p.Engine] {
			if !said[p.Engine] {
				said[p.Engine] = true
				refused = append(refused, p.Engine)
			}
			continue
		}
		packs = append(packs, p)
	}
	return packs, refused
}
