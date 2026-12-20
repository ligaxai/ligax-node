package release

import (
	"crypto/ed25519"
	"encoding/json"
	"errors"
	"os"
	"strings"
	"testing"
	"time"

	"github.com/ligaxai/ligax-node/protocol"
)

// The example in docs is the list every test starts from, so the doc cannot drift from what is checked.
func example(t *testing.T) map[string]any {
	t.Helper()
	raw, err := os.ReadFile("../../docs/release-list.example.json")
	if err != nil {
		t.Fatal(err)
	}
	var m map[string]any
	if err := json.Unmarshal(raw, &m); err != nil {
		t.Fatal(err)
	}
	return m
}

func key(t *testing.T) (ed25519.PublicKey, ed25519.PrivateKey) {
	t.Helper()
	pub, priv, err := ed25519.GenerateKey(nil)
	if err != nil {
		t.Fatal(err)
	}
	return pub, priv
}

var during = time.Date(2027, 1, 20, 0, 0, 0, 0, time.UTC)

func marshal(t *testing.T, m map[string]any) []byte {
	t.Helper()
	b, err := json.Marshal(m)
	if err != nil {
		t.Fatal(err)
	}
	return b
}

func code(err error) string {
	var p *Problem
	if errors.As(err, &p) {
		return p.Code
	}
	return ""
}

func TestTheExampleListIsTaken(t *testing.T) {
	pub, priv := key(t)
	raw, _ := os.ReadFile("../../docs/release-list.example.json")
	l, err := Verify(raw, Sign(priv, raw), []ed25519.PublicKey{pub}, during)
	if err != nil {
		t.Fatal(err)
	}
	if l.Current() != "1.4.0" || !l.IsSupported("1.2.5") || l.IsSupported("1.1.0") {
		t.Fatalf("current %s, supported %v", l.Current(), l.Supported)
	}
	mac := l.PacksFor("darwin-arm64", 1)
	if len(mac) != 2 {
		t.Fatalf("a Mac gets train-mlx and serve-llamacpp, got %+v", mac)
	}
	for _, p := range mac {
		if p.Engine == "train-mlx" && p.Ref("") != "train-mlx-0.3.0-darwin-arm64-metal.tar.gz@sha256:"+strings.Repeat("f", 64) {
			t.Fatalf("native ref %s", p.Ref(""))
		}
	}
	for _, p := range l.PacksFor("linux-amd64", 1) {
		if p.Engine == "train-torch" && p.Ref("registry.example.com/ligax") != "registry.example.com/ligax/train-torch@sha256:"+strings.Repeat("d", 64) {
			t.Fatalf("image ref %s", p.Ref("registry.example.com/ligax"))
		}
	}
	if len(l.PacksFor("darwin-arm64", 2)) != 0 {
		t.Fatal("a pack was offered for a spec it does not speak")
	}
	if len(l.Storage) != 1 || l.Storage[0].Host != "storage.example.com" {
		t.Fatalf("storage %+v", l.Storage)
	}
}

func TestASignatureMustBeTheReleaseKeysOverTheExactBytes(t *testing.T) {
	pub, priv := key(t)
	other, otherPriv := key(t)
	raw := marshal(t, example(t))
	keys := []ed25519.PublicKey{pub}

	// One byte changed after signing: a space the JSON reader would not mind is still refused.
	if _, err := Verify(append(append([]byte{}, raw...), ' '), Sign(priv, raw), keys, during); code(err) != "bad_signature" {
		t.Fatalf("changed bytes: %v", err)
	}
	// Signed by a key this build does not carry.
	if _, err := Verify(raw, Sign(otherPriv, raw), keys, during); code(err) != "unknown_key" {
		t.Fatalf("other key: %v", err)
	}
	// A second built-in key is enough: rotation.
	if _, err := Verify(raw, Sign(otherPriv, raw), []ed25519.PublicKey{pub, other}, during); err != nil {
		t.Fatalf("second key: %v", err)
	}
	// A signature over the bytes alone (as for an order) is not one over the list.
	plain, _ := json.Marshal(sigFile{Format: 1, KeyID: KeyID(pub), Sig: protocol.B64.EncodeToString(ed25519.Sign(priv, raw))})
	if _, err := Verify(raw, plain, keys, during); code(err) != "bad_signature" {
		t.Fatalf("no domain: %v", err)
	}
	// A key id that names the right key over another key's signature.
	lie, _ := json.Marshal(sigFile{Format: 1, KeyID: KeyID(pub),
		Sig: protocol.B64.EncodeToString(ed25519.Sign(otherPriv, append([]byte(domain), raw...)))})
	if _, err := Verify(raw, lie, keys, during); code(err) != "bad_signature" {
		t.Fatalf("wrong key id: %v", err)
	}
	// The signature file itself is read strictly.
	var sf map[string]any
	_ = json.Unmarshal(Sign(priv, raw), &sf)
	sf["extra"] = 1
	if _, err := Verify(raw, marshal(t, sf), keys, during); code(err) != "bad_signature" {
		t.Fatalf("extra field in signature: %v", err)
	}
}

func TestAListIsTakenOnlyWhileValid(t *testing.T) {
	pub, priv := key(t)
	raw := marshal(t, example(t))
	keys := []ed25519.PublicKey{pub}
	for _, c := range []struct {
		at   time.Time
		want string
	}{
		{time.Date(2027, 1, 11, 8, 56, 0, 0, time.UTC), ""}, // within the clock allowance
		{time.Date(2027, 1, 11, 8, 50, 0, 0, time.UTC), "not_yet_valid"},
		{time.Date(2027, 2, 10, 9, 4, 0, 0, time.UTC), ""},
		{time.Date(2027, 2, 10, 9, 6, 0, 0, time.UTC), "release_list_expired"},
	} {
		if _, err := Verify(raw, Sign(priv, raw), keys, c.at); code(err) != c.want {
			t.Fatalf("at %s: %v, want %q", c.at, err, c.want)
		}
	}
}

func TestAnOlderListNeverReplacesANewerOne(t *testing.T) {
	pub, priv := key(t)
	raw := marshal(t, example(t))
	l, err := Verify(raw, Sign(priv, raw), []ed25519.PublicKey{pub}, during)
	if err != nil {
		t.Fatal(err)
	}
	if l.Newer(41) != nil || code(l.Newer(42)) != "old_serial" || code(l.Newer(43)) != "old_serial" {
		t.Fatal("serial")
	}
}

func TestEveryRuleOfTheListIsChecked(t *testing.T) {
	pub, priv := key(t)
	keys := []ed25519.PublicKey{pub}
	cases := map[string]func(m map[string]any){
		"unknown field":         func(m map[string]any) { m["rollout"] = "now" },
		"missing field":         func(m map[string]any) { delete(m, "storage") },
		"format 2":              func(m map[string]any) { m["format"] = 2 },
		"serial 0":              func(m map[string]any) { m["serial"] = 0 },
		"too long":              func(m map[string]any) { m["expires_at"] = "2027-02-26T09:00:01Z" },
		"ends before it starts": func(m map[string]any) { m["expires_at"] = "2027-01-10T09:00:00Z" },
		"not UTC":               func(m map[string]any) { m["issued_at"] = "2027-01-11T10:00:00+01:00" },
		"no programs":           func(m map[string]any) { m["programs"] = []any{} },
		"bad version": func(m map[string]any) {
			p := m["programs"].([]any)[0].(map[string]any)
			p["version"], p["archive"] = "1.04.0", "ligax-node-1.04.0-linux-amd64.tar.gz"
		},
		"wrong archive name": func(m map[string]any) {
			m["programs"].([]any)[0].(map[string]any)["archive"] = "other.tar.gz"
		},
		"windows tarball": func(m map[string]any) {
			for _, p := range m["programs"].([]any) {
				if p := p.(map[string]any); p["target"] == "windows-amd64" {
					p["archive"] = strings.Replace(p["archive"].(string), ".zip", ".tar.gz", 1)
				}
			}
		},
		"build twice": func(m map[string]any) {
			ps := m["programs"].([]any)
			m["programs"] = append(ps, ps[0])
		},
		"supported not built": func(m map[string]any) { m["supported"] = []any{"1.4.0", "1.1.0"} },
		"current unsupported": func(m map[string]any) { m["supported"] = []any{"1.3.2"} },
		"four supported":      func(m map[string]any) { m["supported"] = []any{"1.4.0", "1.3.2", "1.2.5", "1.4.0"} },
		"pack with both shapes": func(m map[string]any) {
			m["packs"].([]any)[0].(map[string]any)["archive"] = "x.tar.gz"
		},
		"image on a Mac": func(m map[string]any) {
			m["packs"] = append(m["packs"].([]any), map[string]any{"engine": "train-mlx", "version": "0.3.0",
				"target": "darwin-arm64-gpu", "spec": 1, "image": "sha256:" + strings.Repeat("a", 64)})
		},
		"image by tag": func(m map[string]any) {
			m["packs"].([]any)[0].(map[string]any)["image"] = "latest"
		},
		"pack twice": func(m map[string]any) {
			ps := m["packs"].([]any)
			m["packs"] = append(ps, ps[1])
		},
		"pack spec 0": func(m map[string]any) { m["packs"].([]any)[1].(map[string]any)["spec"] = 0 },
		"pack size 0": func(m map[string]any) { m["packs"].([]any)[1].(map[string]any)["size"] = 0 },
		"bad storage": func(m map[string]any) {
			m["storage"] = []any{map[string]any{"host": "localhost", "name": "runs"}}
		},
	}
	for name, change := range cases {
		m := example(t)
		change(m)
		raw := marshal(t, m)
		_, err := Verify(raw, Sign(priv, raw), keys, during)
		if err == nil {
			t.Errorf("%s: taken", name)
		}
		t.Logf("%s: %v", name, err)
	}
	// A repeated key is refused even where Go's reader would keep the last one.
	raw := marshal(t, example(t))
	twice := []byte(strings.Replace(string(raw), `"serial":42`, `"serial":42,"serial":43`, 1))
	if _, err := Verify(twice, Sign(priv, twice), keys, during); code(err) != "bad_list" {
		t.Fatalf("repeated key: %v", err)
	}
}

func TestAnUpdateTakesItsHashFromTheList(t *testing.T) {
	pub, priv := key(t)
	raw := marshal(t, example(t))
	l, err := Verify(raw, Sign(priv, raw), []ed25519.PublicKey{pub}, during)
	if err != nil {
		t.Fatal(err)
	}
	b, _ := l.Build("1.4.0", "darwin-arm64")
	good := protocol.Update{Version: "1.4.0", Link: "https://storage.example.com/example-runs/" + b.Archive, SHA256: b.SHA256}
	if got, err := l.CheckUpdate("1.3.2", "darwin-arm64", good, during); err != nil || got.Archive != b.Archive {
		t.Fatalf("good update: %v", err)
	}
	for name, c := range map[string]struct {
		running string
		u       protocol.Update
		at      time.Time
		want    string
	}{
		"not listed": {"1.3.2", protocol.Update{Version: "1.5.0", Link: good.Link, SHA256: good.SHA256}, during, "not_in_release_list"},
		"downgrade":  {"1.4.0", protocol.Update{Version: "1.3.2", Link: good.Link, SHA256: good.SHA256}, during, "downgrade"},
		"same":       {"1.4.0", good, during, "downgrade"},
		"other hash": {"1.3.2", protocol.Update{Version: "1.4.0", Link: good.Link, SHA256: strings.Repeat("0", 64)}, during, "mismatch"},
		"other file": {"1.3.2", protocol.Update{Version: "1.4.0", Link: "https://storage.example.com/example-runs/x.tar.gz", SHA256: good.SHA256}, during, "mismatch"},
		"expired":    {"1.3.2", good, time.Date(2027, 3, 1, 0, 0, 0, 0, time.UTC), "release_list_expired"},
	} {
		if _, err := l.CheckUpdate(c.running, "darwin-arm64", c.u, c.at); code(err) != c.want {
			t.Errorf("%s: %v, want %s", name, err, c.want)
		}
	}
}

func TestVersionsCompareAsNumbers(t *testing.T) {
	for _, c := range []struct {
		a, b string
		want int
	}{
		{"1.10.0", "1.9.9", 1}, {"1.4.0", "1.4.0", 0}, {"0.9.0", "1.0.0", -1}, {"dev", "0.0.1", -1}, {"1.0.0", "dev", 1},
	} {
		if got := Compare(c.a, c.b); got != c.want {
			t.Errorf("Compare(%s, %s) = %d", c.a, c.b, got)
		}
	}
}

func TestABuildCarriesOneOrTwoDifferentKeys(t *testing.T) {
	a, _ := key(t)
	b, _ := key(t)
	c, _ := key(t)
	enc := protocol.B64.EncodeToString
	if ks, err := ParseKeys(enc(a) + "," + enc(b)); err != nil || len(ks) != 2 {
		t.Fatalf("two keys: %v", err)
	}
	for name, s := range map[string]string{
		"none": "", "three": enc(a) + "," + enc(b) + "," + enc(c), "twice": enc(a) + "," + enc(a), "not a key": "abc",
	} {
		if _, err := ParseKeys(s); err == nil {
			t.Errorf("%s: taken", name)
		}
	}
}
