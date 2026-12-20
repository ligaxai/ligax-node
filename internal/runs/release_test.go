package runs

import (
	"context"
	"errors"
	"os"
	"path/filepath"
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
	n.Download = func(_ context.Context, archive, dest string) error {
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
	bad.Download = func(_ context.Context, _, dest string) error { return os.WriteFile(dest, []byte("other"), 0o600) }
	if err := bad.Pull(context.Background(), ref); err == nil {
		t.Fatal("a wrong download was unpacked")
	}
	failed := newNative(t)
	failed.Download = func(context.Context, string, string) error { return errors.New("offline") }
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
