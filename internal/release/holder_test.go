package release

import (
	"context"
	"crypto/ed25519"
	"crypto/sha256"
	"encoding/hex"
	"errors"
	"os"
	"path/filepath"
	"runtime"
	"strings"
	"testing"
	"time"
)

// address is a release address in memory: the files a test publishes, fetched by name.
type address struct {
	files map[string][]byte
	gets  int
}

func (a *address) fetch(_ context.Context, name string, limit int64) ([]byte, error) {
	a.gets++
	b, ok := a.files[name]
	if !ok {
		return nil, errors.New("404 " + name)
	}
	if int64(len(b)) > limit {
		return nil, errors.New("too large")
	}
	return b, nil
}

// publish signs a list made from the example, changed by edit, and puts both files at the address.
func (a *address) publish(t *testing.T, priv ed25519.PrivateKey, edit func(m map[string]any)) {
	t.Helper()
	m := example(t)
	if edit != nil {
		edit(m)
	}
	raw := marshal(t, m)
	a.files[ListFile], a.files[SigFile] = raw, Sign(raw, priv)
}

func serialAt(n int) func(m map[string]any) { return func(m map[string]any) { m["serial"] = n } }

type clock struct{ t time.Time }

func (c *clock) now() time.Time { return c.t }

func newHolder(t *testing.T, dir string, pub ed25519.PublicKey, a *address, c *clock) (*Holder, *[]int64) {
	var took []int64
	h := &Holder{Dir: dir, Keys: []ed25519.PublicKey{pub}, Version: "1.3.2", Fetch: a.fetch, Now: c.now,
		Took: func(l *List) { took = append(took, l.Serial) }}
	return h, &took
}

func TestAMachineTakesAListKeepsItAndReadsItBackAfterARestart(t *testing.T) {
	pub, priv := key(t)
	dir := t.TempDir()
	a := &address{files: map[string][]byte{}}
	c := &clock{during}
	h, took := newHolder(t, dir, pub, a, c)
	if err := h.Open(); err != nil {
		t.Fatal(err)
	}
	if h.Standing() != "no_release_list" || h.Problem() != "no_release_list" || h.Serial() != nil {
		t.Fatal("before any list a release build takes no work")
	}
	a.publish(t, priv, nil)
	if err := h.Refresh(context.Background()); err != nil {
		t.Fatal(err)
	}
	if h.Standing() != "" || h.Problem() != "" || *h.Serial() != 42 || len(*took) != 1 {
		t.Fatalf("standing %q problem %q took %v", h.Standing(), h.Problem(), *took)
	}
	// The same list again is no problem and takes nothing.
	if err := h.Refresh(context.Background()); err != nil || h.Problem() != "" || len(*took) != 1 {
		t.Fatalf("same list: %v %q", err, h.Problem())
	}

	// A restart reads it back, and gives it to the run loop again.
	h2, took2 := newHolder(t, dir, pub, a, c)
	if err := h2.Open(); err != nil || *h2.Serial() != 42 || len(*took2) != 1 {
		t.Fatalf("after a restart: %v", err)
	}
	// An older list is never taken, before or after a restart.
	a.publish(t, priv, serialAt(41))
	if err := h2.Refresh(context.Background()); codeOf(err) != "old_serial" || *h2.Serial() != 42 {
		t.Fatalf("older list: %v", err)
	}
	// A newer one is.
	a.publish(t, priv, serialAt(43))
	if err := h2.Refresh(context.Background()); err != nil || *h2.Serial() != 43 {
		t.Fatalf("newer list: %v", err)
	}
}

func TestAListThatDoesNotCheckOutLeavesTheMachineOnTheOneItHas(t *testing.T) {
	pub, priv := key(t)
	_, other := key(t)
	a := &address{files: map[string][]byte{}}
	c := &clock{during}
	h, _ := newHolder(t, t.TempDir(), pub, a, c)
	h.Open()
	a.publish(t, priv, nil)
	h.Refresh(context.Background())

	a.publish(t, other, serialAt(43))
	if err := h.Refresh(context.Background()); codeOf(err) != "unknown_key" || h.Problem() != "unknown_key" || *h.Serial() != 42 {
		t.Fatalf("other key: %v, problem %q", err, h.Problem())
	}
	a.publish(t, priv, serialAt(43))
	a.files[ListFile] = append(a.files[ListFile], ' ')
	if err := h.Refresh(context.Background()); codeOf(err) != "bad_signature" || *h.Serial() != 42 {
		t.Fatalf("changed list: %v", err)
	}
	// Not reached is not a problem with a list: the problem stays what it was.
	delete(a.files, ListFile)
	if err := h.Refresh(context.Background()); err == nil || h.Problem() != "bad_signature" {
		t.Fatalf("not reached: %v, %q", err, h.Problem())
	}
	if h.Standing() != "" {
		t.Fatal("a refused list stopped work under the one held")
	}
}

func TestAHeldListChangedOnDiskOrPutBackOlderIsNotUsed(t *testing.T) {
	pub, priv := key(t)
	dir := t.TempDir()
	a := &address{files: map[string][]byte{}}
	c := &clock{during}
	h, _ := newHolder(t, dir, pub, a, c)
	h.Open()
	a.publish(t, priv, serialAt(41))
	h.Refresh(context.Background())
	old, _ := os.ReadFile(filepath.Join(dir, HeldFile))
	a.publish(t, priv, nil)
	h.Refresh(context.Background())

	// The list taken before, signed and still valid, put back in place of the newer one.
	os.WriteFile(filepath.Join(dir, HeldFile), old, 0o600)
	h2, took := newHolder(t, dir, pub, a, c)
	if err := h2.Open(); err == nil || h2.Serial() != nil || len(*took) != 0 || h2.Problem() != "no_release_list" ||
		h2.Reason() != "old_serial" || h2.Standing() != "no_release_list" {
		t.Fatalf("older held list used: %v, problem %q reason %q", err, h2.Problem(), h2.Reason())
	}
	// The list taken before, fetched again, puts it right: taking the list at the floor is no rollback.
	if err := h2.Refresh(context.Background()); err != nil || h2.Serial() == nil || *h2.Serial() != 42 || h2.Reason() != "" {
		t.Fatalf("the same list again after an older one was put back: %v", err)
	}
	// And a held file changed by hand.
	held, _ := os.ReadFile(filepath.Join(dir, HeldFile))
	os.WriteFile(filepath.Join(dir, HeldFile), []byte(strings.Replace(string(held), `"list":"`, `"list":"e`, 1)), 0o600)
	h3, _ := newHolder(t, dir, pub, a, c)
	if err := h3.Open(); err == nil || h3.Serial() != nil {
		t.Fatalf("changed held list used: %v", err)
	}
	// The floor survives: an older list at the address is still refused.
	a.publish(t, priv, serialAt(41))
	if err := h3.Refresh(context.Background()); codeOf(err) != "old_serial" {
		t.Fatalf("older list after a damaged held one: %v", err)
	}
	// The list at the floor is taken again, so a damaged or deleted held file costs one fetch, not a week.
	a.publish(t, priv, nil)
	if err := h3.Refresh(context.Background()); err != nil || *h3.Serial() != 42 || h3.Standing() != "" {
		t.Fatalf("the same list after a damaged held one: %v", err)
	}
	os.Remove(filepath.Join(dir, HeldFile))
	h4, _ := newHolder(t, dir, pub, a, c)
	h4.Open()
	if err := h4.Refresh(context.Background()); err != nil || *h4.Serial() != 42 {
		t.Fatalf("the same list after the held file was deleted: %v", err)
	}
}

// With no list held the heartbeat always says no_release_list, so Wedge places nothing the machine would
// refuse; why the list was refused is kept for `ligax-node check`, which runs as another process.
func TestWithNoListTheHeartbeatAgreesWithTheGateAndCheckSaysWhy(t *testing.T) {
	pub, _ := key(t)
	_, other := key(t)
	dir := t.TempDir()
	a := &address{files: map[string][]byte{}}
	c := &clock{during}
	h, _ := newHolder(t, dir, pub, a, c)
	h.Open()
	a.publish(t, other, nil)
	if err := h.Refresh(context.Background()); codeOf(err) != "unknown_key" {
		t.Fatal(err)
	}
	if h.Problem() != h.Standing() || h.Problem() != "no_release_list" || h.Reason() != "unknown_key" {
		t.Fatalf("problem %q standing %q reason %q", h.Problem(), h.Standing(), h.Reason())
	}
	check, _ := newHolder(t, dir, pub, a, c)
	check.Open()
	if check.Reason() != "unknown_key" {
		t.Fatalf("check reads %q", check.Reason())
	}
}

func TestTheSerialFileGoneIsSaidAndTheHeldSerialIsTheFloor(t *testing.T) {
	pub, priv := key(t)
	dir := t.TempDir()
	a := &address{files: map[string][]byte{}}
	c := &clock{during}
	h, _ := newHolder(t, dir, pub, a, c)
	h.Open()
	a.publish(t, priv, nil)
	h.Refresh(context.Background())
	os.Remove(filepath.Join(dir, SerialFile))

	h2, _ := newHolder(t, dir, pub, a, c)
	if err := h2.Open(); err != nil || h2.Problem() != "serial_missing" || h2.Standing() != "" {
		t.Fatalf("serial file gone: %v, %q", err, h2.Problem())
	}
	a.publish(t, priv, serialAt(41))
	if err := h2.Refresh(context.Background()); codeOf(err) != "old_serial" {
		t.Fatalf("an older list was taken with the serial file gone: %v", err)
	}
	// The same list fetched again puts the serial file back.
	a.publish(t, priv, nil)
	if err := h2.Refresh(context.Background()); err != nil || h2.Problem() != "" {
		t.Fatalf("the same list: %v, %q", err, h2.Problem())
	}
	if s, err := h2.readSerial(); err != nil || s != 42 {
		t.Fatalf("serial file not put back: %d %v", s, err)
	}
	a.publish(t, priv, serialAt(43))
	if err := h2.Refresh(context.Background()); err != nil || h2.Problem() != "" {
		t.Fatalf("a newer list puts it right: %v, %q", err, h2.Problem())
	}
}

// Past its expiry the held list still names the packs, through a restart; work stops only once it is stale.
func TestAnExpiredListKeepsTheMachineWorkingUntilItIsStale(t *testing.T) {
	pub, priv := key(t)
	dir := t.TempDir()
	a := &address{files: map[string][]byte{}}
	c := &clock{during}
	h, _ := newHolder(t, dir, pub, a, c)
	h.Open()
	a.publish(t, priv, nil)
	h.Refresh(context.Background())

	c.t = time.Date(2027, 3, 1, 0, 0, 0, 0, time.UTC)
	h2, took := newHolder(t, dir, pub, a, c)
	if err := h2.Open(); err != nil || len(*took) != 1 || h2.Standing() != "" || h2.Problem() != "release_list_expired" {
		t.Fatalf("expired: %v, standing %q, problem %q", err, h2.Standing(), h2.Problem())
	}
	// The same (expired) list at the address is refused, and the machine keeps the one it has.
	if err := h2.Refresh(context.Background()); codeOf(err) != "release_list_expired" || h2.Standing() != "" {
		t.Fatalf("refresh of an expired list: %v", err)
	}
	c.t = time.Date(2027, 4, 1, 0, 0, 0, 0, time.UTC)
	if h2.Standing() != "release_list_stale" || h2.Problem() != "release_list_stale" {
		t.Fatalf("stale: %q", h2.Standing())
	}
}

func TestAVersionDroppedFromTheListTakesNoWork(t *testing.T) {
	pub, priv := key(t)
	a := &address{files: map[string][]byte{}}
	c := &clock{during}
	h, _ := newHolder(t, t.TempDir(), pub, a, c)
	h.Version = "1.1.0"
	h.Open()
	a.publish(t, priv, nil)
	h.Refresh(context.Background())
	if h.Standing() != "update_needed" || h.Problem() != "update_needed" {
		t.Fatalf("%q", h.Standing())
	}
}

func TestAFetchIsDueAtStartOnAHintAndEverySixHours(t *testing.T) {
	pub, priv := key(t)
	a := &address{files: map[string][]byte{}}
	c := &clock{during}
	h, _ := newHolder(t, t.TempDir(), pub, a, c)
	h.Open()
	if !h.Due(0) {
		t.Fatal("not due at start")
	}
	a.publish(t, priv, nil)
	h.Refresh(context.Background())
	if h.Due(0) || h.Due(42) || !h.Due(43) {
		t.Fatal("a hint at or below the held serial is not a reason; one above is")
	}
	c.t = c.t.Add(Every)
	if !h.Due(0) {
		t.Fatal("not due after six hours")
	}
	h.Refresh(context.Background())
	// A hint above what the address serves is acted on once, never on every heartbeat.
	if !h.Due(50) {
		t.Fatal("a new hint")
	}
	h.Refresh(context.Background()) // serves 42 again
	for i := 0; i < 3; i++ {
		if h.Due(50) {
			t.Fatal("the same hint fetched again")
		}
	}
	if a.gets != 6 {
		t.Fatalf("%d fetches", a.gets)
	}
	// A failed fetch waits a minute, then longer.
	delete(a.files, ListFile)
	h.Refresh(context.Background())
	if h.Due(0) || h.Due(50) {
		t.Fatal("a failed fetch is tried again at once")
	}
	c.t = c.t.Add(time.Minute)
	if !h.Due(0) {
		t.Fatal("not tried again after a minute")
	}
}

// A list that cannot be saved is said, and tried again soon.
func TestAListThatCannotBeSavedIsSaid(t *testing.T) {
	if runtime.GOOS == "windows" || os.Geteuid() == 0 {
		t.Skip("unix permissions")
	}
	pub, priv := key(t)
	dir := t.TempDir()
	a := &address{files: map[string][]byte{}}
	c := &clock{during}
	h, _ := newHolder(t, dir, pub, a, c)
	h.Open()
	a.publish(t, priv, nil)
	os.Chmod(dir, 0o500)
	defer os.Chmod(dir, 0o700)
	if err := h.Refresh(context.Background()); err == nil || h.Reason() != "release_list_unwritable" || h.Serial() != nil {
		t.Fatalf("%v %q", err, h.Reason())
	}
	c.t = c.t.Add(time.Minute)
	if !h.Due(0) {
		t.Fatal("not tried again soon")
	}
}

func TestAPackArchiveIsDownloadedOnlyAsTheListNamesIt(t *testing.T) {
	pub, priv := key(t)
	a := &address{files: map[string][]byte{}}
	c := &clock{during}
	dir := t.TempDir()
	h, _ := newHolder(t, dir, pub, a, c)
	h.Open()
	body := []byte("the train-mlx pack")
	sum := sha256.Sum256(body)
	name := "train-mlx-0.3.0-darwin-arm64-metal.tar.gz"
	a.publish(t, priv, func(m map[string]any) {
		for _, p := range m["packs"].([]any) {
			if p := p.(map[string]any); p["archive"] == name {
				p["sha256"], p["size"] = hex.EncodeToString(sum[:]), len(body)
			}
		}
	})
	h.Refresh(context.Background())
	dest := filepath.Join(dir, name)

	a.files[name] = append([]byte("x"), body[1:]...) // same size, other bytes
	want := hex.EncodeToString(sum[:])
	if err := h.Download(context.Background(), name, want, dest); err == nil {
		t.Fatal("an archive with the wrong hash was kept")
	}
	if _, err := os.Stat(dest); err == nil {
		t.Fatal("a wrong archive was left in place")
	}
	a.files[name] = append(body, '!')
	if err := h.Download(context.Background(), name, want, dest); err == nil {
		t.Fatal("a larger archive was kept")
	}
	if err := h.Download(context.Background(), "other-1.0.0-darwin-arm64-metal.tar.gz", want, dest); err == nil {
		t.Fatal("an archive the list does not name was fetched")
	}
	a.files[name] = body
	if err := h.Download(context.Background(), name, strings.Repeat("0", 64), dest); err == nil {
		t.Fatal("an archive was fetched for a hash the list does not name")
	}
	if err := h.Download(context.Background(), name, want, dest); err != nil {
		t.Fatal(err)
	}
	if got, _ := os.ReadFile(dest); string(got) != string(body) {
		t.Fatal("archive")
	}
	if _, err := os.Stat(dest + ".part"); err == nil {
		t.Fatal("the part file was left")
	}
}

func TestAMachineChoosesTheBuildForItsHardware(t *testing.T) {
	pub, priv := key(t)
	raw := marshal(t, example(t))
	l, err := Verify(raw, Sign(raw, priv), []ed25519.PublicKey{pub}, during)
	if err != nil {
		t.Fatal(err)
	}
	targets := func(m map[string]Pack) map[string]string {
		out := map[string]string{}
		for e, p := range m {
			out[e] = p.Target
		}
		return out
	}
	for name, c := range map[string]struct {
		system string
		nvidia bool
		want   map[string]string
	}{
		"Mac": {"darwin-arm64", false, map[string]string{"train-mlx": "darwin-arm64-metal", "serve-llamacpp": "darwin-arm64-metal"}},
		"Windows with NVIDIA": {"windows-amd64", true, map[string]string{
			"train-torch": "windows-amd64-cuda13", "serve-llamacpp": "windows-amd64-cuda12"}},
		// No GPU: no trainer (it is CUDA only), and the CPU server.
		"Windows without a GPU": {"windows-amd64", false, map[string]string{"serve-llamacpp": "windows-amd64-cpu"}},
		"Linux with NVIDIA": {"linux-amd64", true, map[string]string{
			"train-torch": "linux-amd64-cuda13", "serve-llamacpp": "linux-amd64-cuda12"}},
		"Linux arm": {"linux-arm64", false, map[string]string{"serve-llamacpp": "linux-arm64-cpu"}},
	} {
		got := targets(Choose(l.PacksFor(c.system, 1), c.nvidia))
		if len(got) != len(c.want) {
			t.Errorf("%s: %v", name, got)
			continue
		}
		for e, tg := range c.want {
			if got[e] != tg {
				t.Errorf("%s: %s = %s, want %s", name, e, got[e], tg)
			}
		}
	}
	// The highest spec the program speaks wins.
	two := append([]Pack{}, l.PacksFor("darwin-arm64", 1)...)
	for _, p := range l.PacksFor("darwin-arm64", 1) {
		p.Spec = 2
		p.Version = "0.4.0"
		two = append(two, p)
	}
	if got := Choose(two, false)["train-mlx"]; got.Spec != 2 {
		t.Fatalf("spec %d", got.Spec)
	}
}

// A self-update fetches its program build the same way: by the list's name, size and hash, never the order's.
func TestAProgramArchiveIsDownloadedOnlyAsTheListNamesIt(t *testing.T) {
	pub, priv := key(t)
	a := &address{files: map[string][]byte{}}
	dir := t.TempDir()
	h, _ := newHolder(t, dir, pub, a, &clock{during})
	h.Open()
	body := []byte("ligax-node 1.4.0")
	sum := sha256.Sum256(body)
	name := "ligax-node-1.4.0-linux-amd64.tar.gz"
	a.publish(t, priv, func(m map[string]any) {
		for _, p := range m["programs"].([]any) {
			if p := p.(map[string]any); p["archive"] == name {
				p["sha256"], p["size"] = hex.EncodeToString(sum[:]), len(body)
			}
		}
	})
	if err := h.Refresh(context.Background()); err != nil {
		t.Fatal(err)
	}
	dest := filepath.Join(dir, name)
	want := hex.EncodeToString(sum[:])
	a.files[name] = append(body, '!')
	if err := h.Download(context.Background(), name, want, dest); err == nil {
		t.Fatal("a larger program archive was kept")
	}
	a.files[name] = body
	if err := h.Download(context.Background(), name, strings.Repeat("a", 64), dest); err == nil {
		t.Fatal("a program archive was fetched for a hash the list does not name")
	}
	if err := h.Download(context.Background(), name, want, dest); err != nil {
		t.Fatal(err)
	}
	if got, _ := os.ReadFile(dest); string(got) != string(body) {
		t.Fatal("archive")
	}
}
