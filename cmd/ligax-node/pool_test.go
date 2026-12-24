package main

import (
	"bytes"
	"context"
	"crypto/ed25519"
	"io"
	"log/slog"
	"os"
	"strings"
	"testing"
	"time"

	"github.com/ligaxai/ligax-node/internal/release"
	"github.com/ligaxai/ligax-node/internal/runs"
	"github.com/ligaxai/ligax-node/protocol"
)

const (
	testPackRegistry = "registry.example.com/ligax"
	testPoolRegistry = "registry.example.com/ligax-pool"
)

func withRegistries(t *testing.T) {
	t.Helper()
	oldPack, oldPool := packRegistry, poolRegistry
	packRegistry, poolRegistry = testPackRegistry, testPoolRegistry
	t.Cleanup(func() { packRegistry, poolRegistry = oldPack, oldPool })
}

func lists(t *testing.T) (*release.List, *release.PoolList) {
	t.Helper()
	raw, _ := os.ReadFile("../../docs/release-list.example.json")
	main, err := release.Parse(raw)
	if err != nil {
		t.Fatal(err)
	}
	raw, _ = os.ReadFile("../../docs/pool-list.example.json")
	pool, err := release.ParsePool(raw)
	if err != nil {
		t.Fatal(err)
	}
	return main, pool
}

// Pool packs join the release list's in the per-engine choice, under the pool registry; a pool engine the
// release list names is refused, and the release list's pack for it stays.
func TestPoolPacksJoinTheChoice(t *testing.T) {
	withRegistries(t)
	main, pool := lists(t)
	pool.Packs = append(pool.Packs, release.Pack{Engine: "train-torch", Version: "9.0.0", Target: "linux-amd64-cuda13",
		Spec: 1, Image: "sha256:" + strings.Repeat("e", 64), Pool: true})
	var logs bytes.Buffer
	packs, keep, chosen := packsFor("linux-amd64", main, pool, true, true, slog.New(slog.NewTextHandler(&logs, nil)))
	if got := packs["train-decision"]; got != testPoolRegistry+"/train-decision@sha256:"+strings.Repeat("1", 64) {
		t.Fatalf("train-decision %q", got)
	}
	if got := packs["train-torch"]; !strings.HasPrefix(got, testPackRegistry+"/train-torch@") {
		t.Fatalf("train-torch %q: a pool pack replaced a release list engine", got)
	}
	if !strings.Contains(logs.String(), "engine=train-torch") {
		t.Fatalf("the refusal was not said: %s", logs.String())
	}
	found := false
	for _, c := range chosen {
		found = found || c.Engine == "train-decision"
	}
	if !found {
		t.Fatalf("the heartbeat's packs leave out the pool pack: %+v", chosen)
	}
	for _, k := range keep {
		if k == runs.KeepUnder(testPoolRegistry) {
			t.Fatal("pool images kept wholesale once the pool list is known")
		}
	}

	// Not known yet: everything under the pool registry is kept.
	_, keep, _ = packsFor("linux-amd64", main, nil, false, true, slog.New(slog.NewTextHandler(io.Discard, nil)))
	held := false
	for _, k := range keep {
		held = held || k == runs.KeepUnder(testPoolRegistry)
	}
	if !held {
		t.Fatal("pool images not kept before the pool list is known")
	}
	// Known, and none (404): no pool pack, nothing kept for the pool.
	packs, keep, _ = packsFor("linux-amd64", main, nil, true, true, slog.New(slog.NewTextHandler(io.Discard, nil)))
	if _, ok := packs["train-decision"]; ok {
		t.Fatal("a pool pack without a pool list")
	}
	for _, k := range keep {
		if strings.HasPrefix(k, testPoolRegistry) {
			t.Fatalf("kept %s", k)
		}
	}
}

// The pool channel end to end inside the program: a 404 leaves no pool pack and no log line; a pool list
// taken sets the packs again; the registry token is never in the log.
func TestThePoolChannelInTheProgram(t *testing.T) {
	withRegistries(t)
	oldKeys := releaseKeys
	pub, priv, _ := ed25519.GenerateKey(nil)
	releaseKeys = protocol.B64.EncodeToString(pub)
	defer func() { releaseKeys = oldKeys }()
	var logs bytes.Buffer
	log := slog.New(slog.NewTextHandler(&logs, nil))
	h := &release.Holder{Keys: []ed25519.PublicKey{pub}, Address: "https://wedge.example/releases"}
	pc, err := newPool(h, func(context.Context) (string, error) { return "access", nil },
		func(context.Context, string) (*protocol.PoolRegistryToken, error) {
			return &protocol.PoolRegistryToken{Registry: testPoolRegistry, Username: "oauth2accesstoken",
				Token: "secret-token-value", ExpiresAt: "2027-01-11T09:15:00Z"}, nil
		})
	if err != nil || pc == nil {
		t.Fatalf("%v, %v", pc, err)
	}
	poolRaw, _ := os.ReadFile("../../docs/pool-list.example.json")
	serve := false
	pc.list.Now = func() time.Time { return time.Date(2027, 1, 20, 0, 0, 0, 0, time.UTC) }
	pc.list.Fetch = func(_ context.Context, name string, _ int64) ([]byte, error) {
		if !serve {
			return nil, release.ErrNoPool
		}
		if name == release.PoolSigFile {
			return release.SignPool(poolRaw, priv), nil
		}
		return poolRaw, nil
	}
	// The holder holds the release list, so each change of the pool list sets the packs again (Took).
	mainRaw, _ := os.ReadFile("../../docs/release-list.example.json")
	h.Dir, h.Version, h.Now = t.TempDir(), "1.4.0", pc.list.Now
	h.Fetch = func(_ context.Context, name string, _ int64) ([]byte, error) {
		if name == release.SigFile {
			return release.Sign(mainRaw, priv), nil
		}
		return mainRaw, nil
	}
	var withPool []bool
	h.Took = func(*release.List) {
		l, _ := pc.list.List()
		withPool = append(withPool, l != nil)
	}
	if err := h.Refresh(context.Background()); err != nil {
		t.Fatal(err)
	}
	refreshPool(context.Background(), h, pc, log)
	if l, known := pc.list.List(); l != nil || !known || logs.Len() != 0 {
		t.Fatalf("404: list %v known %t, logs %q", l, known, logs.String())
	}
	serve = true
	refreshPool(context.Background(), h, pc, log)
	if l, _ := pc.list.List(); l == nil || !strings.Contains(logs.String(), "pool list taken") {
		t.Fatalf("not taken: %s", logs.String())
	}
	refreshPool(context.Background(), h, pc, log) // the same pool list: nothing to set again
	if len(withPool) != 3 || withPool[0] || withPool[1] || !withPool[2] {
		t.Fatalf("packs set %v", withPool)
	}
	cred, err := pc.cred(context.Background())
	if err != nil || cred.Token != "secret-token-value" || cred.Registry != testPoolRegistry {
		t.Fatalf("%+v, %v", cred, err)
	}
	if strings.Contains(logs.String(), "secret-token-value") || strings.Contains(logs.String(), "access") {
		t.Fatalf("a token in the log: %s", logs.String())
	}
}

func TestABadPoolRegistryIsRefused(t *testing.T) {
	withRegistries(t)
	h := &release.Holder{}
	for _, bad := range []string{"https://registry.example.com/x", "registry.example.com", "Registry.example.com/x",
		testPackRegistry} {
		poolRegistry = bad
		if _, err := newPool(h, nil, nil); err == nil {
			t.Errorf("%q taken", bad)
		}
	}
	poolRegistry = ""
	if pc, err := newPool(h, nil, nil); pc != nil || err != nil {
		t.Fatal("no pool registry must be no pool channel")
	}
	poolRegistry = testPoolRegistry
	if pc, err := newPool(nil, nil, nil); pc != nil || err != nil {
		t.Fatal("a build without a release list has no pool channel")
	}
}
