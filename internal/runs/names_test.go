package runs

import (
	"os"
	"path/filepath"
	"strings"
	"testing"
)

// Two programs on one machine share the Docker daemon (D14): their container names must differ, and
// each program's must stay the same across restarts so it can find and remove its own leftovers.
func TestContainerNamesAreThisProgramsOwn(t *testing.T) {
	dev, prod := &Manager{Dir: "/home/a/.local/state/ligax-node"}, &Manager{Dir: "/var/lib/ligax-node"}
	if dev.ownName("ligax-serve") == prod.ownName("ligax-serve") {
		t.Fatal("two programs got the same model server name")
	}
	again := &Manager{Dir: "/home/a/.local/state/ligax-node/"}
	if dev.ownName("ligax-serve") != again.ownName("ligax-serve") {
		t.Fatal("the same folder gave two names")
	}
	if n := dev.ownName("ligax-selftest-serve-vllm"); !strings.HasPrefix(n, "ligax-selftest-serve-vllm-") || len(n) != len("ligax-selftest-serve-vllm-")+8 {
		t.Fatalf("name %q", n)
	}
}

type ownedRemover struct {
	fakeNames
	asked []string
}

type fakeNames struct{}

func (fakeNames) Command(string, string, []Mount) ([]string, error) { return nil, nil }
func (fakeNames) Remove(string)                                     {}

func (o *ownedRemover) RemoveOwned(name, dir string) { o.asked = append(o.asked, name+" "+dir) }

func TestLegacyNameIsRemovedOnlyAsThisProgramsOwn(t *testing.T) {
	l := &ownedRemover{}
	m := &Manager{Dir: "/var/lib/ligax-node", Launcher: l}
	m.removeLegacy("ligax-serve")
	if len(l.asked) != 1 || l.asked[0] != "ligax-serve /var/lib/ligax-node" {
		t.Fatalf("asked %q", l.asked)
	}
	(&Manager{Dir: "/x", Launcher: fakeNames{}}).removeLegacy("ligax-serve") // a launcher without it: nothing
}

func TestMountsInside(t *testing.T) {
	for _, c := range []struct {
		sources, dir string
		want         bool
	}{
		{"/var/lib/ligax-node/bases/b-1\n/var/lib/ligax-node/models/serve\n", "/var/lib/ligax-node", true},
		{"/var/lib/ligax-node\n", "/var/lib/ligax-node/", true},
		{"/home/a/.local/state/ligax-node/models/serve\n", "/var/lib/ligax-node", false},
		{"/var/lib/ligax-node-box/train.lock\n", "/var/lib/ligax-node", false}, // a sibling, not inside
		{"", "/var/lib/ligax-node", false},
	} {
		if got := mountsInside(c.sources, c.dir); got != c.want {
			t.Errorf("mountsInside(%q, %q) = %v", c.sources, c.dir, got)
		}
	}
}

// A Mac's packs are found by pid files in the program's own folder: the old fixed name is this program's,
// and a pack left under it by a killed older build is forgotten at start.
func TestNativeRemovesItsLegacyName(t *testing.T) {
	n := &Native{Dir: t.TempDir()}
	p := pidPath(n.Dir, "ligax-selftest-train-mlx")
	if err := os.WriteFile(p, []byte("x"), 0o600); err != nil { // not a process record: nothing is killed
		t.Fatal(err)
	}
	(&Manager{Dir: filepath.Join(n.Dir, "state"), Launcher: n}).removeLegacy("ligax-selftest-train-mlx")
	if _, err := os.Stat(p); !os.IsNotExist(err) {
		t.Fatalf("the old pid file is still there: %v", err)
	}
}
