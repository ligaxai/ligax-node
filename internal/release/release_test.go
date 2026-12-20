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

func marshal(t *testing.T, m any) []byte {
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

// sigOver is a signature file made by hand, for the cases Sign would never make.
func sigOver(t *testing.T, sigs ...signature) []byte {
	return marshal(t, sigFile{Format: 1, Sigs: sigs})
}

func sigBy(id string, k ed25519.PrivateKey, msg []byte) signature {
	return signature{KeyID: id, Sig: protocol.B64.EncodeToString(ed25519.Sign(k, msg))}
}

func TestTheExampleListIsTaken(t *testing.T) {
	pub, priv := key(t)
	raw, _ := os.ReadFile("../../docs/release-list.example.json")
	l, err := Verify(raw, Sign(raw, priv), []ed25519.PublicKey{pub}, during)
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
	msg := append([]byte(domain), raw...)

	for name, c := range map[string]struct {
		list, sig []byte
		keys      []ed25519.PublicKey
		want      string
	}{
		// One byte changed after signing: a space the JSON reader would not mind is still refused.
		"changed bytes": {append(append([]byte{}, raw...), ' '), Sign(raw, priv), keys, "bad_signature"},
		"other key":     {raw, Sign(raw, otherPriv), keys, "unknown_key"},
		// A second built-in key is enough: the end of a rotation.
		"second built-in key": {raw, Sign(raw, otherPriv), []ed25519.PublicKey{pub, other}, ""},
		// During a rotation the list is signed by both, and a machine with only the old key takes it.
		"both keys, old machine": {raw, Sign(raw, priv, otherPriv), keys, ""},
		"both keys, new machine": {raw, Sign(raw, priv, otherPriv), []ed25519.PublicKey{other}, ""},
		// A signature over the bytes alone (as for an order) is not one over the list.
		"no domain": {raw, sigOver(t, sigBy(KeyID(pub), priv, raw)), keys, "bad_signature"},
		// The right key's id over another key's signature.
		"wrong key id": {raw, sigOver(t, sigBy(KeyID(pub), otherPriv, msg)), keys, "bad_signature"},
		// A bad signature by a trusted key is never outvoted by a good one.
		"one good, one bad": {raw, sigOver(t, sigBy(KeyID(pub), priv, msg), sigBy(KeyID(other), priv, msg)),
			[]ed25519.PublicKey{pub, other}, "bad_signature"},
		"same key twice": {raw, sigOver(t, sigBy(KeyID(pub), priv, msg), sigBy(KeyID(pub), priv, msg)), keys, "bad_signature"},
		"no signature":   {raw, sigOver(t), keys, "bad_signature"},
		"extra field":    {raw, []byte(strings.Replace(string(Sign(raw, priv)), `{"format":1`, `{"extra":1,"format":1`, 1)), keys, "bad_signature"},
	} {
		if _, err := Verify(c.list, c.sig, c.keys, during); code(err) != c.want {
			t.Errorf("%s: %v, want %q", name, err, c.want)
		}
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
		if _, err := Verify(raw, Sign(raw, priv), keys, c.at); code(err) != c.want {
			t.Fatalf("at %s: %v, want %q", c.at, err, c.want)
		}
	}
}

// A machine restarted after its list expired still reads it, so it keeps its packs; it installs nothing new.
func TestAHeldListThatExpiredStillNamesThePacksButNoUpdate(t *testing.T) {
	pub, priv := key(t)
	raw := marshal(t, example(t))
	later := time.Date(2027, 3, 1, 0, 0, 0, 0, time.UTC)
	l, err := Load(raw, Sign(raw, priv), []ed25519.PublicKey{pub})
	if err != nil {
		t.Fatal(err)
	}
	if !l.Expired(later) || len(l.PacksFor("darwin-arm64", 1)) != 2 {
		t.Fatal("the held list should be expired and still name its packs")
	}
	b, _ := l.Build("1.4.0", "darwin-arm64")
	u := protocol.Update{Version: "1.4.0", Link: "https://storage.example.com/example-runs/" + b.Archive, SHA256: b.SHA256}
	if _, err := l.CheckUpdate("1.3.2", "darwin-arm64", u, later); code(err) != "release_list_expired" {
		t.Fatalf("update on an expired list: %v", err)
	}
	// Load still checks the signature.
	if _, err := Load(append(raw, ' '), Sign(raw, priv), []ed25519.PublicKey{pub}); code(err) != "bad_signature" {
		t.Fatalf("changed held list: %v", err)
	}
}

func TestAnOlderListNeverReplacesANewerOne(t *testing.T) {
	pub, priv := key(t)
	raw := marshal(t, example(t))
	l, err := Verify(raw, Sign(raw, priv), []ed25519.PublicKey{pub}, during)
	if err != nil {
		t.Fatal(err)
	}
	if l.Newer(41) != nil || code(l.Newer(42)) != "old_serial" || code(l.Newer(43)) != "old_serial" {
		t.Fatal("serial")
	}
}

// The program holds itself to supported: a Wedge that never sends `update` cannot keep it on a dropped version.
func TestAProgramNoLongerSupportedTakesNoWork(t *testing.T) {
	pub, priv := key(t)
	raw := marshal(t, example(t))
	l, err := Verify(raw, Sign(raw, priv), []ed25519.PublicKey{pub}, during)
	if err != nil {
		t.Fatal(err)
	}
	if l.Standing("1.2.5", during) != nil || code(l.Standing("1.1.0", during)) != "update_needed" ||
		code(l.Standing("dev", during)) != "update_needed" {
		t.Fatal("standing")
	}
	// Past its expiry a held list still lets work run, for a while: then the machine needs a fresh list.
	if l.Standing("1.4.0", l.ExpiresAt.Add(MaxStale-time.Hour)) != nil ||
		code(l.Standing("1.4.0", l.ExpiresAt.Add(MaxStale+time.Hour))) != "release_list_stale" {
		t.Fatal("stale")
	}
}

// A pulled version leaves both lists; its machines may then move down to a supported one, and only then.
func TestAMachineOnAPulledVersionMayMoveBack(t *testing.T) {
	pub, priv := key(t)
	m := example(t)
	var kept []any
	for _, p := range m["programs"].([]any) {
		if p.(map[string]any)["version"] != "1.4.0" {
			kept = append(kept, p)
		}
	}
	m["programs"], m["supported"] = kept, []any{"1.3.2", "1.2.5"}
	raw := marshal(t, m)
	l, err := Verify(raw, Sign(raw, priv), []ed25519.PublicKey{pub}, during)
	if err != nil {
		t.Fatal(err)
	}
	b, _ := l.Build("1.3.2", "darwin-arm64")
	back := protocol.Update{Version: "1.3.2", Link: "https://storage.example.com/example-runs/" + b.Archive, SHA256: b.SHA256}
	if code(l.Standing("1.4.0", during)) != "update_needed" {
		t.Fatal("a pulled version still takes work")
	}
	if _, err := l.CheckUpdate("1.4.0", "darwin-arm64", back, during); err != nil {
		t.Fatalf("back from a pulled version: %v", err)
	}
	// A supported version is never moved back.
	b2, _ := l.Build("1.2.5", "darwin-arm64")
	down := protocol.Update{Version: "1.2.5", Link: "https://storage.example.com/example-runs/" + b2.Archive, SHA256: b2.SHA256}
	if _, err := l.CheckUpdate("1.3.2", "darwin-arm64", down, during); code(err) != "downgrade" {
		t.Fatalf("down from a supported version: %v", err)
	}
}

func TestEveryRuleOfTheListIsChecked(t *testing.T) {
	pub, priv := key(t)
	keys := []ed25519.PublicKey{pub}
	type rule struct {
		change func(m map[string]any)
		code   string
		says   string
	}
	program := func(m map[string]any, i int) map[string]any { return m["programs"].([]any)[i].(map[string]any) }
	pack := func(m map[string]any, i int) map[string]any { return m["packs"].([]any)[i].(map[string]any) }
	for name, c := range map[string]rule{
		"unknown field":         {func(m map[string]any) { m["rollout"] = "now" }, "bad_list", `unknown field "rollout"`},
		"missing field":         {func(m map[string]any) { delete(m, "storage") }, "bad_list", `missing field "storage"`},
		"format 2":              {func(m map[string]any) { m["format"] = 2 }, "unknown_format", "format 2"},
		"serial 0":              {func(m map[string]any) { m["serial"] = 0 }, "bad_list", "serial 0"},
		"too long":              {func(m map[string]any) { m["expires_at"] = "2027-02-26T09:00:01Z" }, "bad_list", "at most 45 days"},
		"ends before it starts": {func(m map[string]any) { m["expires_at"] = "2027-01-10T09:00:00Z" }, "bad_list", "after issued_at"},
		"not UTC":               {func(m map[string]any) { m["issued_at"] = "2027-01-11T10:00:00+01:00" }, "bad_list", "not UTC"},
		"no programs":           {func(m map[string]any) { m["programs"] = []any{} }, "bad_list", "no program builds"},
		"bad version": {func(m map[string]any) {
			program(m, 0)["version"], program(m, 0)["archive"] = "1.04.0", "ligax-node-1.04.0-linux-amd64.tar.gz"
		}, "bad_list", `program version "1.04.0"`},
		"wrong archive name": {func(m map[string]any) { program(m, 0)["archive"] = "other.tar.gz" }, "bad_list", `"other.tar.gz" is not`},
		"windows tarball": {func(m map[string]any) {
			for i := range m["programs"].([]any) {
				if p := program(m, i); p["target"] == "windows-amd64" {
					p["archive"] = strings.Replace(p["archive"].(string), ".zip", ".tar.gz", 1)
				}
			}
		}, "bad_list", "windows-amd64.zip"},
		"build twice": {func(m map[string]any) {
			m["programs"] = append(m["programs"].([]any), program(m, 0))
		}, "bad_list", "linux-amd64 twice"},
		"supported not built":    {func(m map[string]any) { m["supported"] = []any{"1.4.0", "1.3.2", "1.1.0"} }, "bad_list", `"1.1.0" is out of place`},
		"a build not supported":  {func(m map[string]any) { m["supported"] = []any{"1.4.0", "1.3.2"} }, "bad_list", "every program version"},
		"supported out of order": {func(m map[string]any) { m["supported"] = []any{"1.3.2", "1.4.0", "1.2.5"} }, "bad_list", `"1.4.0" is out of place`},
		"supported named twice":  {func(m map[string]any) { m["supported"] = []any{"1.4.0", "1.4.0", "1.2.5"} }, "bad_list", `"1.4.0" is out of place`},
		"four supported":         {func(m map[string]any) { m["supported"] = []any{"1.4.0", "1.3.2", "1.2.5", "1.2.4"} }, "bad_list", "at most three"},
		"pack with both shapes":  {func(m map[string]any) { pack(m, 0)["archive"] = "x.tar.gz" }, "bad_list", `unknown field "archive"`},
		"image by tag":           {func(m map[string]any) { pack(m, 0)["image"] = "latest" }, "bad_list", "manifest digest"},
		"pack twice":             {func(m map[string]any) { m["packs"] = append(m["packs"].([]any), pack(m, 1)) }, "bad_list", "spec 1 twice"},
		"archive twice": {func(m map[string]any) {
			p := map[string]any{}
			for k, v := range pack(m, 2) {
				p[k] = v
			}
			p["spec"], p["sha256"] = 2, strings.Repeat("9", 64)
			m["packs"] = append(m["packs"].([]any), p)
		}, "bad_list", "archive train-mlx-0.3.0-darwin-arm64-metal.tar.gz twice"},
		"pack spec 0":             {func(m map[string]any) { pack(m, 1)["spec"] = 0 }, "bad_list", "spec 0"},
		"pack size 0":             {func(m map[string]any) { pack(m, 1)["size"] = 0 }, "bad_list", "sha256 and size"},
		"pack archive of another": {func(m map[string]any) { pack(m, 1)["archive"] = "train-mlx-0.3.0-darwin-arm64-metal.tar.gz" }, "bad_list", "sha256 and size"},
		"bad storage": {func(m map[string]any) {
			m["storage"] = []any{map[string]any{"host": "localhost", "name": "runs"}}
		}, "bad_list", "storage localhost/runs"},
		"image on a Mac": {func(m map[string]any) {
			m["packs"] = append(m["packs"].([]any), map[string]any{"engine": "train-mlx", "version": "0.3.0",
				"target": "darwin-arm64-gpu", "spec": 1, "image": "sha256:" + strings.Repeat("a", 64)})
		}, "bad_list", "manifest digest"},
	} {
		m := example(t)
		c.change(m)
		raw := marshal(t, m)
		_, err := Verify(raw, Sign(raw, priv), keys, during)
		if code(err) != c.code || !strings.Contains(err.Error(), c.says) {
			t.Errorf("%s: %v, want %s saying %q", name, err, c.code, c.says)
		}
	}
	// A repeated key is refused even where Go's reader would keep the last one.
	raw := marshal(t, example(t))
	twice := []byte(strings.Replace(string(raw), `"serial":42`, `"serial":42,"serial":43`, 1))
	if _, err := Verify(twice, Sign(twice, priv), keys, during); code(err) != "bad_list" {
		t.Fatalf("repeated key: %v", err)
	}
	// Two packs of one engine for two specs are allowed: each supported program keeps one it speaks.
	m := example(t)
	p2 := map[string]any{}
	for k, v := range pack(m, 2) {
		p2[k] = v
	}
	p2["spec"], p2["version"], p2["archive"] = 2, "0.4.0", "train-mlx-0.4.0-darwin-arm64-metal.tar.gz"
	m["packs"] = append(m["packs"].([]any), p2)
	raw = marshal(t, m)
	l, err := Verify(raw, Sign(raw, priv), keys, during)
	if err != nil || len(l.PacksFor("darwin-arm64", 2)) != 1 || len(l.PacksFor("darwin-arm64", 1, 2)) != 3 {
		t.Fatalf("two specs: %v", err)
	}
}

func TestAnUpdateTakesItsHashFromTheList(t *testing.T) {
	pub, priv := key(t)
	raw := marshal(t, example(t))
	l, err := Verify(raw, Sign(raw, priv), []ed25519.PublicKey{pub}, during)
	if err != nil {
		t.Fatal(err)
	}
	b, _ := l.Build("1.4.0", "darwin-arm64")
	link := "https://storage.example.com/example-runs/releases/" + b.Archive
	good := protocol.Update{Version: "1.4.0", Link: link, SHA256: b.SHA256}
	if got, err := l.CheckUpdate("1.3.2", "darwin-arm64", good, during); err != nil || got.Archive != b.Archive {
		t.Fatalf("good update: %v", err)
	}
	// A signed storage link carries its signature in the query; the file is the same.
	signed := good
	signed.Link = link + "?X-Goog-Signature=ab&X-Goog-Expires=600"
	if _, err := l.CheckUpdate("1.3.2", "darwin-arm64", signed, during); err != nil {
		t.Fatalf("signed link: %v", err)
	}
	for name, c := range map[string]struct {
		running string
		u       protocol.Update
		at      time.Time
		want    string
	}{
		"not listed":    {"1.3.2", protocol.Update{Version: "1.5.0", Link: link, SHA256: b.SHA256}, during, "not_in_release_list"},
		"downgrade":     {"1.4.0", protocol.Update{Version: "1.3.2", Link: link, SHA256: b.SHA256}, during, "downgrade"},
		"same":          {"1.4.0", good, during, "downgrade"},
		"other hash":    {"1.3.2", protocol.Update{Version: "1.4.0", Link: link, SHA256: strings.Repeat("0", 64)}, during, "mismatch"},
		"other file":    {"1.3.2", protocol.Update{Version: "1.4.0", Link: "https://storage.example.com/example-runs/x.tar.gz", SHA256: b.SHA256}, during, "mismatch"},
		"name in query": {"1.3.2", protocol.Update{Version: "1.4.0", Link: "https://storage.example.com/example-runs/x.tar.gz?f=/" + b.Archive, SHA256: b.SHA256}, during, "mismatch"},
		"other target":  {"1.3.2", protocol.Update{Version: "1.4.0", Link: strings.Replace(link, "darwin", "linux", 1), SHA256: b.SHA256}, during, "mismatch"},
		"expired":       {"1.3.2", good, time.Date(2027, 3, 1, 0, 0, 0, 0, time.UTC), "release_list_expired"},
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
