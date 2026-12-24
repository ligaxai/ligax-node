package release

import (
	"context"
	"crypto/ed25519"
	"encoding/json"
	"errors"
	"net/http"
	"net/http/httptest"
	"os"
	"strings"
	"testing"
	"time"
)

// The pool example in docs is the list every pool test starts from, so the doc cannot drift from what is checked.
func poolExample(t *testing.T) map[string]any {
	t.Helper()
	raw, err := os.ReadFile("../../docs/pool-list.example.json")
	if err != nil {
		t.Fatal(err)
	}
	var m map[string]any
	if err := json.Unmarshal(raw, &m); err != nil {
		t.Fatal(err)
	}
	return m
}

func TestTheExamplePoolListIsTaken(t *testing.T) {
	pub, priv := key(t)
	raw, _ := os.ReadFile("../../docs/pool-list.example.json")
	l, err := VerifyPool(raw, SignPool(raw, priv), []ed25519.PublicKey{pub}, during)
	if err != nil {
		t.Fatal(err)
	}
	if len(l.Packs) != 2 || !l.Packs[0].Pool || l.Packs[0].Engine != "train-decision" {
		t.Fatalf("packs %+v", l.Packs)
	}
	ref := l.Packs[0].Ref("registry.example/ligax-pool")
	if ref != "registry.example/ligax-pool/train-decision@sha256:"+strings.Repeat("1", 64) {
		t.Fatalf("ref %s", ref)
	}
}

// The same keys sign both lists, under different domains: neither list's signature passes for the other.
func TestAPoolSignatureNeverPassesAsAReleaseListsOrTheReverse(t *testing.T) {
	pub, priv := key(t)
	keys := []ed25519.PublicKey{pub}
	pool, _ := os.ReadFile("../../docs/pool-list.example.json")
	main, _ := os.ReadFile("../../docs/release-list.example.json")
	cases := []struct {
		name string
		run  func() error
	}{
		{"a release list signature over pool bytes", func() error {
			_, err := VerifyPool(pool, Sign(pool, priv), keys, during)
			return err
		}},
		{"a pool signature over release list bytes", func() error {
			_, err := Verify(main, SignPool(main, priv), keys, during)
			return err
		}},
		{"a pool list's own signature, read as a release list", func() error {
			_, err := Verify(pool, SignPool(pool, priv), keys, during)
			return err
		}},
	}
	for _, c := range cases {
		t.Run(c.name, func(t *testing.T) {
			if err := c.run(); code(err) != "bad_signature" {
				t.Fatalf("got %v, want bad_signature", err)
			}
		})
	}
}

func TestPoolListRules(t *testing.T) {
	pub, priv := key(t)
	img := func(engine, target string) map[string]any {
		return map[string]any{"engine": engine, "version": "0.1.0", "target": target, "spec": 1,
			"image": "sha256:" + strings.Repeat("a", 64)}
	}
	cases := []struct {
		name   string
		change func(m map[string]any)
		at     time.Time
		want   string
	}{
		{"expired", func(map[string]any) {}, time.Date(2027, 3, 1, 0, 0, 0, 0, time.UTC), "pool_list_expired"},
		{"not yet valid", func(map[string]any) {}, time.Date(2027, 1, 1, 0, 0, 0, 0, time.UTC), "not_yet_valid"},
		{"a native pack", func(m map[string]any) {
			m["packs"] = []any{map[string]any{"engine": "train-decision", "version": "0.1.0",
				"target": "darwin-arm64-metal", "spec": 1, "archive": "train-decision-0.1.0-darwin-arm64-metal.tar.gz",
				"sha256": strings.Repeat("b", 64), "size": 1}}
		}, during, "bad_list"},
		{"an image with a native field too", func(m map[string]any) {
			p := img("train-decision", "linux-amd64-cuda13")
			p["size"] = 1
			m["packs"] = []any{p}
		}, during, "bad_list"},
		{"an image for a Mac", func(m map[string]any) {
			m["packs"] = []any{img("train-decision", "darwin-arm64-metal")}
		}, during, "bad_list"},
		{"no packs", func(m map[string]any) { m["packs"] = []any{} }, during, "bad_list"},
		{"one engine twice for a target", func(m map[string]any) {
			m["packs"] = []any{img("train-decision", "linux-amd64-cuda13"), img("train-decision", "linux-amd64-cuda13")}
		}, during, "bad_list"},
		{"the wrong kind", func(m map[string]any) { m["kind"] = "release" }, during, "bad_list"},
		{"no kind", func(m map[string]any) { delete(m, "kind") }, during, "bad_list"},
		{"a field the format does not have", func(m map[string]any) { m["programs"] = []any{} }, during, "bad_list"},
		{"too long a life", func(m map[string]any) { m["expires_at"] = "2027-03-11T09:00:00Z" }, during, "bad_list"},
		{"format 2", func(m map[string]any) { m["format"] = 2 }, during, "unknown_format"},
	}
	for _, c := range cases {
		t.Run(c.name, func(t *testing.T) {
			m := poolExample(t)
			c.change(m)
			raw := marshal(t, m)
			_, err := VerifyPool(raw, SignPool(raw, priv), []ed25519.PublicKey{pub}, c.at)
			if code(err) != c.want {
				t.Fatalf("got %v, want %s", err, c.want)
			}
		})
	}
}

// A pool engine the release list also names is refused: the pool channel adds engines, never replaces one.
func TestAPoolEngineTheReleaseListNamesIsRefused(t *testing.T) {
	main, err := Parse(marshal(t, example(t)))
	if err != nil {
		t.Fatal(err)
	}
	m := poolExample(t)
	m["packs"] = append(m["packs"].([]any), map[string]any{"engine": "train-torch", "version": "9.0.0",
		"target": "linux-amd64-cuda13", "spec": 1, "image": "sha256:" + strings.Repeat("e", 64)})
	pool, err := ParsePool(marshal(t, m))
	if err != nil {
		t.Fatal(err)
	}
	packs, refused := PoolPacks(main, pool)
	if len(refused) != 1 || refused[0] != "train-torch" {
		t.Fatalf("refused %v", refused)
	}
	for _, p := range packs {
		if p.Engine != "train-decision" || !p.Pool {
			t.Fatalf("kept %+v", p)
		}
	}
	if len(packs) != 2 {
		t.Fatalf("kept %d packs", len(packs))
	}
}

func TestPoolRefresh(t *testing.T) {
	pub, priv := key(t)
	list, _ := os.ReadFile("../../docs/pool-list.example.json")
	files := map[string][]byte{PoolListFile: list, PoolSigFile: SignPool(list, priv)}
	var down error
	p := &Pool{Keys: []ed25519.PublicKey{pub}, Now: func() time.Time { return during },
		Fetch: func(_ context.Context, name string, _ int64) ([]byte, error) {
			if down != nil {
				return nil, down
			}
			b, ok := files[name]
			if !ok {
				return nil, ErrNoPool
			}
			return b, nil
		}}
	if l, known := p.List(); l != nil || known {
		t.Fatal("known before the first fetch")
	}
	if changed, err := p.Refresh(context.Background()); err != nil || !changed {
		t.Fatalf("changed %t, %v", changed, err)
	}
	if changed, err := p.Refresh(context.Background()); err != nil || changed {
		t.Fatalf("the same list again: changed %t, %v", changed, err)
	}
	// Unreachable: the list held stays.
	down = errors.New("connection refused")
	if _, err := p.Refresh(context.Background()); err == nil {
		t.Fatal("no error")
	}
	if l, known := p.List(); l == nil || !known {
		t.Fatal("the list was dropped on a failed fetch")
	}
	down = nil
	// A refused list leaves the one held.
	files[PoolSigFile] = Sign(list, priv)
	if _, err := p.Refresh(context.Background()); code(err) != "bad_signature" {
		t.Fatalf("got %v", err)
	}
	if l, _ := p.List(); l == nil {
		t.Fatal("the list was dropped for a bad one")
	}
	// 404: no pool packs, quietly.
	delete(files, PoolListFile)
	if changed, err := p.Refresh(context.Background()); err != nil || !changed {
		t.Fatalf("404: changed %t, %v", changed, err)
	}
	if l, known := p.List(); l != nil || !known {
		t.Fatal("404 must leave no pool list, known")
	}
}

// A held list that expires stops giving packs, whether or not the next fetch works: the expiry is the only bound
// on a list nobody renews.
func TestAHeldPoolListThatExpiresGivesNoPacks(t *testing.T) {
	pub, priv := key(t)
	list, _ := os.ReadFile("../../docs/pool-list.example.json")
	files := map[string][]byte{PoolListFile: list, PoolSigFile: SignPool(list, priv)}
	now := during
	var down error
	p := &Pool{Keys: []ed25519.PublicKey{pub}, Now: func() time.Time { return now },
		Fetch: func(_ context.Context, name string, _ int64) ([]byte, error) {
			if down != nil {
				return nil, down
			}
			return files[name], nil
		}}
	if _, err := p.Refresh(context.Background()); err != nil {
		t.Fatal(err)
	}
	main, err := Parse(marshal(t, example(t)))
	if err != nil {
		t.Fatal(err)
	}
	if pl, _ := p.List(); pl == nil {
		t.Fatal("no list held")
	} else if packs, _ := PoolPacks(main, pl); len(packs) == 0 {
		t.Fatal("the example pool list gives no packs")
	}
	// Past the expiry and the clock allowance, Wedge unreachable: no list, known, and the refresh says changed.
	now = time.Date(2027, 2, 10, 9, 0, 0, 0, time.UTC).Add(Skew)
	if pl, known := p.List(); pl != nil || !known {
		t.Fatal("an expired held list is still offered")
	}
	down = errors.New("connection refused")
	if changed, err := p.Refresh(context.Background()); err == nil || !changed {
		t.Fatalf("changed %t, %v", changed, err)
	}
	if packs, _ := PoolPacks(main, nil); len(packs) != 0 {
		t.Fatal("packs from no pool list")
	}
	// The same expired list served again is refused as expired, and nothing comes back.
	down = nil
	if _, err := p.Refresh(context.Background()); code(err) != "pool_list_expired" {
		t.Fatalf("got %v", err)
	}
	if pl, _ := p.List(); pl != nil {
		t.Fatal("an expired list came back")
	}
}

// The first answer a 404: known, and nothing else.
func TestNoPoolListIsQuietFromTheStart(t *testing.T) {
	p := &Pool{Fetch: func(context.Context, string, int64) ([]byte, error) { return nil, ErrNoPool }}
	changed, err := p.Refresh(context.Background())
	if err != nil || !changed {
		t.Fatalf("changed %t, %v", changed, err)
	}
	if l, known := p.List(); l != nil || !known {
		t.Fatal("no pool list, known")
	}
}

// A served list older than one taken since start is refused.
func TestAnOlderPoolListIsRefused(t *testing.T) {
	pub, priv := key(t)
	newer := poolExample(t)
	older := poolExample(t)
	older["serial"] = 5
	var serve []byte
	p := &Pool{Keys: []ed25519.PublicKey{pub}, Now: func() time.Time { return during },
		Fetch: func(_ context.Context, name string, _ int64) ([]byte, error) {
			if name == PoolSigFile {
				return SignPool(serve, priv), nil
			}
			return serve, nil
		}}
	serve = marshal(t, newer)
	if _, err := p.Refresh(context.Background()); err != nil {
		t.Fatal(err)
	}
	serve = marshal(t, older)
	if _, err := p.Refresh(context.Background()); code(err) != "old_serial" {
		t.Fatalf("got %v", err)
	}
}

// Over the wire: the pool list is asked for with the machine's token, under pool/, and a 404 is no pool list.
func TestThePoolListIsAskedForAsTheMachine(t *testing.T) {
	var asked []string
	srv := httptest.NewTLSServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		asked = append(asked, r.URL.Path+" "+r.Header.Get("Authorization"))
		http.NotFound(w, r)
	}))
	defer srv.Close()
	old := httpClient
	httpClient = srv.Client()
	defer func() { httpClient = old }()
	p := &Pool{Address: srv.URL + "/api/platform/machines/releases/",
		Token: func(context.Context) (string, error) { return "machine-token", nil }}
	changed, err := p.Refresh(context.Background())
	if err != nil || !changed {
		t.Fatalf("changed %t, %v", changed, err)
	}
	if len(asked) != 1 || asked[0] != "/api/platform/machines/releases/pool/pool-list.json Bearer machine-token" {
		t.Fatalf("asked %v", asked)
	}
	// No token (the machine is not approved): nothing is asked, and the machine knows nothing yet.
	q := &Pool{Address: srv.URL, Token: func(context.Context) (string, error) { return "", errors.New("waiting_approval") }}
	if _, err := q.Refresh(context.Background()); err == nil {
		t.Fatal("no error without a token")
	}
	if _, known := q.List(); known || len(asked) != 1 {
		t.Fatal("asked without a token")
	}
}

func TestAnExpiredPoolListIsDroppedBetweenFetches(t *testing.T) {
	pub, priv := key(t)
	list, _ := os.ReadFile("../../docs/pool-list.example.json")
	files := map[string][]byte{PoolListFile: list, PoolSigFile: SignPool(list, priv)}
	now := during
	p := &Pool{Keys: []ed25519.PublicKey{pub}, Now: func() time.Time { return now },
		Fetch: func(_ context.Context, name string, _ int64) ([]byte, error) { return files[name], nil }}
	if _, err := p.Refresh(context.Background()); err != nil {
		t.Fatal(err)
	}
	if p.DropExpired() {
		t.Fatal("a list inside its dates was dropped")
	}
	now = time.Date(2027, 2, 10, 9, 0, 0, 0, time.UTC).Add(Skew)
	if !p.DropExpired() {
		t.Fatal("an expired list was not dropped")
	}
	if p.DropExpired() {
		t.Fatal("dropped twice: the program would prune again every minute")
	}
	if pl, known := p.List(); pl != nil || !known {
		t.Fatal("after the drop: want no list, known")
	}
}
