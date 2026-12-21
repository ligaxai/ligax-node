// Package state is what the program keeps on its own disk: its key, the machine it joined as, the
// local pause, and its last status. Everything is readable by the program's own user only.
package state

import (
	"crypto/ed25519"
	"crypto/rand"
	"encoding/json"
	"errors"
	"fmt"
	"os"
	"path/filepath"
	"runtime"
	"time"

	"github.com/ligaxai/ligax-node/protocol"
)

const (
	keyFile     = "machine.key"
	machineFile = "machine.json"
	pausedFile  = "paused"
	statusFile  = "status.json"
	ordersFile  = "orders.json"
	LogFile     = "ligax-node.log"
)

// Dir is the program's folder. One program per user: a service installed as root keeps its state
// in /var/lib, a user's in their own state folder.
func Dir() (string, error) {
	if d := os.Getenv("LIGAX_NODE_STATE"); d != "" {
		return d, nil
	}
	if runtime.GOOS == "linux" && os.Geteuid() == 0 {
		return "/var/lib/ligax-node", nil
	}
	if runtime.GOOS == "windows" {
		// Always the machine's service (R6a.8): one folder for the machine, not one per user.
		return filepath.Join(programData(), "ligax-node"), nil
	}
	if d := os.Getenv("XDG_STATE_HOME"); d != "" {
		return filepath.Join(d, "ligax-node"), nil
	}
	home, err := os.UserHomeDir()
	if err != nil {
		return "", err
	}
	if runtime.GOOS == "darwin" {
		return filepath.Join(home, "Library", "Application Support", "ligax-node"), nil
	}
	return filepath.Join(home, ".local", "state", "ligax-node"), nil
}

// Machine is what Wedge said when this machine joined.
type Machine struct {
	Wedge     string `json:"wedge"`
	MachineID string `json:"machine_id"`
	MatchSalt string `json:"match_salt"`
	// MatchNonce is the match v3 nonce this machine committed to at join (SPEC "Identity"); empty for a
	// machine that joined with an older program. It goes when the machine is forgotten.
	MatchNonce string    `json:"match_nonce,omitempty"`
	OrderKey   string    `json:"order_key"` // pinned at join; no other key is ever trusted (SPEC "Joining")
	JoinedAt   time.Time `json:"joined_at"`
	// PollSeconds is how often to ask while waiting for approval, as Wedge said at join.
	PollSeconds int `json:"poll_seconds,omitempty"`
	// Storage is where order links may point, for a test build only: `join --storage` writes it. A release
	// build takes it from the signed release list (docs/release-list.md) and refuses the flag. Never from Wedge.
	Storage protocol.Storage `json:"storage,omitempty"`
	// Packs are the packs by digest, engine name to pack, for a test build only: `join --packs` writes them.
	// A release build takes them from the signed release list and refuses the flag.
	Packs map[string]string `json:"packs,omitempty"`
}

// OrderLog is what this machine carried out, kept across restarts (protocol v2): the highest seq,
// so an order held back and sent later cannot undo a newer one, and each id until it expires, so
// no order is carried out twice.
type OrderLog struct {
	LastSeq int64                `json:"last_seq"`
	Seen    map[string]time.Time `json:"seen"`
	// Refused are orders answered with a refusal, kept like Seen: one sent again (its refusal was not
	// heard) is refused again with the same code, never answered "done" and never dropped as old.
	Refused map[string]Refusal `json:"refused,omitempty"`
}

// Refusal is one refused order: its code, and when the order expires.
type Refusal struct {
	Code  string    `json:"code"`
	Until time.Time `json:"until"`
}

// Status is the run loop's last word, for `ligax-node status`.
type Status struct {
	State      string    `json:"state"` // waiting_approval, online, offline, removed
	At         time.Time `json:"at"`
	LastError  string    `json:"last_error,omitempty"`
	MatchCode  string    `json:"match_code,omitempty"`
	LastBeatAt time.Time `json:"last_beat_at,omitempty"`
}

type Store struct{ Dir string }

func Open(dir string) (*Store, error) {
	if err := mayOpen(); err != nil {
		return nil, err
	}
	if err := makeDir(dir); err != nil {
		return nil, err
	}
	// A folder made earlier with wider rights is narrowed: the key lives here.
	if err := os.Chmod(dir, 0o700); err != nil {
		return nil, err
	}
	if err := narrow(dir); err != nil {
		return nil, err
	}
	return &Store{Dir: dir}, nil
}

func (s *Store) path(name string) string { return filepath.Join(s.Dir, name) }

// Key returns the machine's key, making one on first use. Only the private seed is stored.
func (s *Store) Key() (ed25519.PrivateKey, error) {
	b, err := os.ReadFile(s.path(keyFile))
	if err == nil {
		if len(b) != ed25519.SeedSize {
			return nil, errors.New("the machine key file is damaged; run `ligax-node leave` and join again")
		}
		return ed25519.NewKeyFromSeed(b), nil
	}
	if !errors.Is(err, os.ErrNotExist) {
		return nil, err
	}
	seed := make([]byte, ed25519.SeedSize)
	if _, err := rand.Read(seed); err != nil {
		return nil, err
	}
	if err := writeFile(s.path(keyFile), seed); err != nil {
		return nil, err
	}
	return ed25519.NewKeyFromSeed(seed), nil
}

// LoadKey reads the key and never makes one: for a machine that has joined, a missing key is a
// fault to report, not a reason to start again with a key Wedge has never seen.
func (s *Store) LoadKey() (ed25519.PrivateKey, error) {
	b, err := os.ReadFile(s.path(keyFile))
	if errors.Is(err, os.ErrNotExist) {
		return nil, errors.New("this machine's key is missing; run `ligax-node leave` and join again")
	}
	if err != nil {
		return nil, err
	}
	if len(b) != ed25519.SeedSize {
		return nil, errors.New("the machine key file is damaged; run `ligax-node leave` and join again")
	}
	return ed25519.NewKeyFromSeed(b), nil
}

// DropKey deletes a key made for a join that did not finish, so the next try starts clean.
func (s *Store) DropKey() error {
	if err := os.Remove(s.path(keyFile)); err != nil && !errors.Is(err, os.ErrNotExist) {
		return err
	}
	return nil
}

// HasKey says whether a key exists, without making one.
func (s *Store) HasKey() bool {
	_, err := os.Stat(s.path(keyFile))
	return err == nil
}

func (s *Store) Machine() (*Machine, error) {
	var m Machine
	if err := s.readJSON(machineFile, &m); err != nil {
		return nil, err
	}
	return &m, nil
}

func (s *Store) SaveMachine(m Machine) error { return s.writeJSON(machineFile, m) }

func (s *Store) Paused() bool {
	_, err := os.Stat(s.path(pausedFile))
	return err == nil
}

func (s *Store) SetPaused(on bool) error {
	if on {
		return writeFile(s.path(pausedFile), []byte("paused\n"))
	}
	if err := os.Remove(s.path(pausedFile)); err != nil && !errors.Is(err, os.ErrNotExist) {
		return err
	}
	return nil
}

func (s *Store) Status() (*Status, error) {
	var st Status
	if err := s.readJSON(statusFile, &st); err != nil {
		return nil, err
	}
	return &st, nil
}

func (s *Store) SaveStatus(st Status) error { return s.writeJSON(statusFile, st) }

// Orders is the order log; a machine that never carried one out has an empty log.
func (s *Store) Orders() (OrderLog, error) {
	var l OrderLog
	if err := s.readJSON(ordersFile, &l); err != nil && !errors.Is(err, os.ErrNotExist) {
		return l, err
	}
	if l.Seen == nil {
		l.Seen = map[string]time.Time{}
	}
	if l.Refused == nil {
		l.Refused = map[string]Refusal{}
	}
	return l, nil
}

func (s *Store) SaveOrders(l OrderLog) error { return s.writeJSON(ordersFile, l) }

// Forget deletes the key and everything Wedge told this machine: after it, the machine can only
// join again with a new code. Used on `leave`, and when Wedge says the machine was removed.
func (s *Store) Forget() error {
	var first error
	// The machine first: a crash part way leaves a key with no machine (join again works), never a
	// machine with no key (every proof would fail).
	for _, name := range []string{machineFile, keyFile, pausedFile, statusFile, ordersFile} {
		// With the half-written copy writeFile may leave after a failed write or a crash: one of the key's
		// would keep the old key on disk after "this machine's key is deleted", and any of them would keep
		// `uninstall` from removing the folder (review, 2026-12-21).
		for _, file := range []string{name, name + ".tmp"} {
			if err := os.Remove(s.path(file)); err != nil && !errors.Is(err, os.ErrNotExist) && first == nil {
				first = err
			}
		}
	}
	return first
}

func (s *Store) readJSON(name string, v any) error {
	b, err := os.ReadFile(s.path(name))
	if err != nil {
		return err
	}
	if err := json.Unmarshal(b, v); err != nil {
		return fmt.Errorf("%s is damaged: %w", name, err)
	}
	return nil
}

func (s *Store) writeJSON(name string, v any) error {
	b, err := json.MarshalIndent(v, "", "  ")
	if err != nil {
		return err
	}
	return writeFile(s.path(name), append(b, '\n'))
}

// writeFile writes whole or not at all: a crash mid-write never leaves half a key.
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
