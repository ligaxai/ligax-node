package runs

import (
	"context"
	"errors"
	"os"
	"path/filepath"
	"runtime"
	"sort"
	"strings"
	"testing"

	"github.com/ligaxai/ligax-node/protocol"
)

func pruneItems(name string) []item {
	return []item{
		{name: name + "/pack.json", body: packJSONFor(name, hereTarget, "run")},
		{name: name + "/run", body: "x"},
	}
}

// Packs the list no longer names are removed, sealed folders too; what it names, what a run uses, and
// anything that is not a pack stay.
func TestPacksNoLongerInTheListAreRemoved(t *testing.T) {
	n := newNative(t)
	keep := placed(t, n, "train-x-1.tar.gz", tarGz(t, pruneItems("train-x")))
	used := placed(t, n, "train-y-1.tar.gz", tarGz(t, pruneItems("train-y")))
	gone := placed(t, n, "train-z-1.tar.gz", tarGz(t, pruneItems("train-z")))
	for _, ref := range []string{keep, used, gone} {
		if err := n.Pull(context.Background(), ref); err != nil {
			t.Fatal(err)
		}
	}
	others := []string{"run-j-1-1.pid", "train-w-1.tar.gz.part", "notes.txt"}
	for _, o := range others {
		os.WriteFile(filepath.Join(n.Dir, o), []byte("x"), 0o600)
	}
	removed := n.Prune(context.Background(), map[string]bool{keep: true, used: true})
	sort.Strings(removed)
	sum := gone[strings.Index(gone, ":")+1:]
	if strings.Join(removed, " ") != sum+" train-z-1.tar.gz" {
		t.Fatalf("removed %v", removed)
	}
	for _, ref := range []string{keep, used} {
		if err := n.Pull(context.Background(), ref); err != nil {
			t.Fatalf("%s was harmed: %v", ref, err)
		}
	}
	for _, p := range []string{"train-z-1.tar.gz", sum, sum + ".manifest"} {
		if _, err := os.Lstat(filepath.Join(n.Dir, p)); err == nil {
			t.Fatalf("%s is still there", p)
		}
	}
	for _, o := range others {
		if _, err := os.Stat(filepath.Join(n.Dir, o)); err != nil {
			t.Fatalf("%s was removed", o)
		}
	}
}

// A pack the machine lacks is fetched through Download, then checked by hash like any other.
func TestAMissingArchiveIsDownloadedThenChecked(t *testing.T) {
	src := newNative(t)
	ref := placed(t, src, "train-x-1.tar.gz", tarGz(t, pruneItems("train-x")))
	body, _ := os.ReadFile(filepath.Join(src.Dir, "train-x-1.tar.gz"))

	n := newNative(t)
	var asked []string
	n.Download = func(_ context.Context, archive, _, dest string) error {
		asked = append(asked, archive)
		return os.WriteFile(dest, body, 0o600)
	}
	if err := n.Pull(context.Background(), ref); err != nil || len(asked) != 1 || asked[0] != "train-x-1.tar.gz" {
		t.Fatalf("pull: %v, asked %v", err, asked)
	}
	if err := n.Pull(context.Background(), ref); err != nil || len(asked) != 1 {
		t.Fatal("an archive already there was fetched again")
	}

	// What a download leaves that is not the listed archive is refused by its hash.
	bad := newNative(t)
	bad.Download = func(_ context.Context, _, _, dest string) error { return os.WriteFile(dest, []byte("other"), 0o600) }
	if err := bad.Pull(context.Background(), ref); err == nil {
		t.Fatal("a wrong download was unpacked")
	}
	// An archive already there that is not the one named is fetched once more, not failed on for good.
	stale := newNative(t)
	os.MkdirAll(stale.Dir, 0o700)
	os.WriteFile(filepath.Join(stale.Dir, "train-x-1.tar.gz"), []byte("an older copy"), 0o600)
	stale.Download = func(_ context.Context, _, _, dest string) error { return os.WriteFile(dest, body, 0o600) }
	if err := stale.Pull(context.Background(), ref); err != nil {
		t.Fatalf("a wrong archive already there: %v", err)
	}
	failed := newNative(t)
	failed.Download = func(context.Context, string, string, string) error { return errors.New("offline") }
	if err := failed.Pull(context.Background(), ref); err == nil || !strings.Contains(err.Error(), "offline") {
		t.Fatalf("failed download: %v", err)
	}
}

// The release list's gate comes before anything else, and a new list's packs and storage replace the old.
func TestTheReleaseListGatesWorkAndSetsThePacks(t *testing.T) {
	r := newRig(t, "wait")
	stale := r.manager(t, t.TempDir())
	stale.Standing = func() string { return "update_needed" }
	if c := stale.Start(context.Background(), "o", r.order); c != "update_needed" {
		t.Fatalf("standing: %q", c)
	}
	m := r.manager(t, t.TempDir())
	m.Standing = func() string { return "" }
	m.SetRelease(map[string]string{}, protocol.Storage{{Host: "example.com", Name: "other"}})
	if c := m.Start(context.Background(), "o", r.order); c != CodeNoEngine {
		t.Fatalf("no pack for the engine in the list: %q", c)
	}
	if s := m.CurrentStorage(); len(s) != 1 || s[0].Name != "other" {
		t.Fatalf("storage %v", s)
	}
}

// Docker images under LigaX's registry path that the list no longer names are removed, an engine the list
// dropped included; the person's own images, and anything outside that path, never are.
func TestOnlyLigaXImagesTheListNoLongerNamesAreRemoved(t *testing.T) {
	if runtime.GOOS == "windows" {
		t.Skip("a shell script stands in for docker")
	}
	dir := t.TempDir()
	h := func(c string) string { return "@sha256:" + strings.Repeat(c, 64) }
	reg := "registry.example.com/ligax"
	images := []string{
		reg + "/train-torch" + h("a"),                          // kept
		reg + "/train-torch" + h("b"),                          // an older one: removed
		reg + "/serve-old" + h("c"),                            // an engine the list dropped: removed
		reg + "/x/nested" + h("d"),                             // not directly under the path: left
		"registry.example.com/ligaxother/train-torch" + h("e"), // a look-alike path: left
		"docker.io/library/postgres" + h("f"),                  // the person's own: left
		"<none>@<none>",
	}
	log := filepath.Join(dir, "rm.log")
	script := "#!/bin/sh\nif [ \"$1 $2\" = \"image ls\" ]; then\n" +
		"printf '%s\\n' " + strings.Join(quoteAll(images), " ") + "\nexit 0\nfi\n" +
		"if [ \"$1 $2\" = \"image rm\" ]; then echo \"$3\" >> " + log + "; exit 0; fi\nexit 1\n"
	bin := filepath.Join(dir, "docker")
	os.WriteFile(bin, []byte(script), 0o700)

	d := Docker{Binary: bin, Registry: reg}
	gone := d.Prune(context.Background(), map[string]bool{images[0]: true})
	sort.Strings(gone)
	want := []string{images[2], images[1]}
	sort.Strings(want)
	if strings.Join(gone, " ") != strings.Join(want, " ") {
		t.Fatalf("removed %v", gone)
	}
	if got := (Docker{Binary: bin}).Prune(context.Background(), nil); got != nil {
		t.Fatalf("no registry, yet removed %v", got)
	}
}

func quoteAll(s []string) []string {
	out := make([]string, len(s))
	for i, v := range s {
		out[i] = "'" + v + "'"
	}
	return out
}

// While the program is being replaced, no new work is taken: a run, a base download, an adapter or a model
// server started now would be cut off by the switch.
func TestNothingNewIsTakenWhileTheProgramUpdates(t *testing.T) {
	r := newRig(t, "wait")
	m := r.manager(t, t.TempDir())
	updating := true
	m.Updating = func() bool { return updating }
	if c := m.Start(context.Background(), "o", r.order); c != CodeBusy {
		t.Fatalf("train.start: %q", c)
	}
	if c := m.Prepare(context.Background(), protocol.Prepare{Base: *r.order.Base}); c != CodeBusy {
		t.Fatalf("prepare: %q", c)
	}
	if c := m.LoadRefusal(protocol.AdapterLoad{Name: "a"}); c != CodeBusy {
		t.Fatalf("adapter.load: %q", c)
	}
	if c := m.ModelAction("model.start", "o/m"); c != CodeBusy {
		t.Fatalf("model.start: %q", c)
	}
	if c := m.ModelAction("model.stop", "o/m"); c == CodeBusy {
		t.Fatal("a stop was refused busy")
	}
	updating = false
	if c := m.Start(context.Background(), "o", r.order); c == CodeBusy {
		t.Fatal("refused once the update was over")
	}
	m.Stop("o-stop", r.order.JobID, r.order.Attempt)
	m.Wait()
}

func TestBusyCountsARunInHand(t *testing.T) {
	r := newRig(t, "wait")
	if r.m.Busy() {
		t.Fatal("busy with nothing")
	}
	if c := r.m.Start(context.Background(), "o-1", r.order); c != "" {
		t.Fatal(c)
	}
	if !r.m.Busy() {
		t.Fatal("a run is not busy")
	}
	r.m.Stop("o-2", r.order.JobID, r.order.Attempt)
	r.m.Wait()
}
