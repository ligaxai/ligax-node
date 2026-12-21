package service

import (
	"errors"
	"os"
	"strings"
	"testing"
)

// fakeFS is a made-up file system: path → facts, links → where they lead.
func fakeFS(facts map[string]pathFacts, links map[string]string) chainFS {
	return chainFS{
		Lstat: func(p string) (pathFacts, error) {
			f, ok := facts[p]
			if !ok {
				return pathFacts{}, os.ErrNotExist
			}
			return f, nil
		},
		Resolve: func(p string) (string, error) {
			if to, ok := links[p]; ok {
				return to, nil
			}
			return "", errors.New("not a link: " + p)
		},
		Group: func(gid uint32) string { return map[uint32]string{0: "root", 50: "staff", 100: "users"}[gid] },
	}
}

func dir(uid, gid uint32, perm os.FileMode) pathFacts {
	return pathFacts{UID: uid, GID: gid, Mode: os.ModeDir | perm}
}
func link(uid uint32) pathFacts { return pathFacts{UID: uid, Mode: os.ModeSymlink | 0o777} }

func rootChain() map[string]pathFacts {
	return map[string]pathFacts{"/": dir(0, 0, 0o755), "/usr": dir(0, 0, 0o755), "/usr/local": dir(0, 0, 0o755),
		"/usr/local/lib": dir(0, 0, 0o755), "/usr/local/lib/ligax-node": dir(0, 0, 0o755)}
}

const bin = "/usr/local/lib/ligax-node"

func TestBinProblemAcceptsRootOnlyFolders(t *testing.T) {
	if err := fakeFS(rootChain(), nil).binProblem(bin); err != nil {
		t.Fatalf("a root-only chain was refused: %v", err)
	}
	// Not made yet: only the folders above it are checked, before root writes anything.
	fresh := rootChain()
	delete(fresh, bin)
	if err := fakeFS(fresh, nil).binProblem(bin); err != nil {
		t.Fatalf("a folder not made yet was refused: %v", err)
	}
	// Debian: /usr/local and /usr/local/lib are root:staff 2775, and staff is root's equal there.
	debian := rootChain()
	debian["/usr/local"], debian["/usr/local/lib"] = dir(0, 50, os.ModeSetgid|0o775), dir(0, 50, os.ModeSetgid|0o775)
	if err := fakeFS(debian, nil).binProblem(bin); err != nil {
		t.Fatalf("Debian's root:staff 2775 was refused: %v", err)
	}
	// OSTree (Fedora Silverblue, CoreOS): /usr/local is root's link to /var/usrlocal.
	ostree := rootChain()
	ostree["/usr/local"] = link(0)
	ostree["/var"], ostree["/var/usrlocal"] = dir(0, 0, 0o755), dir(0, 0, 0o755)
	if err := fakeFS(ostree, map[string]string{"/usr/local": "/var/usrlocal"}).binProblem(bin); err != nil {
		t.Fatalf("OSTree's root-owned /usr/local link was refused: %v", err)
	}
}

func TestBinProblemRefusesWhatAUserCouldChange(t *testing.T) {
	cases := map[string]struct {
		change func(map[string]pathFacts, map[string]string)
		want   string
	}{
		"a user owns /usr/local": {func(m map[string]pathFacts, _ map[string]string) { m["/usr/local"] = dir(501, 20, 0o755) },
			"/usr/local can be changed"},
		"a parent any user may write": {func(m map[string]pathFacts, _ map[string]string) { m["/usr/local/lib"] = dir(0, 0, 0o777) },
			"/usr/local/lib can be changed"},
		"a parent another group may write": {func(m map[string]pathFacts, _ map[string]string) { m["/usr/local/lib"] = dir(0, 100, 0o775) },
			"/usr/local/lib can be changed"},
		"the folder itself is a link, even root's": {func(m map[string]pathFacts, _ map[string]string) { m[bin] = link(0) },
			"is a link"},
		"the folder is a user's": {func(m map[string]pathFacts, _ map[string]string) { m[bin] = dir(501, 20, 0o755) },
			"can be changed"},
		"a parent is a user's link": {func(m map[string]pathFacts, l map[string]string) {
			m["/usr/local"] = link(501)
			l["/usr/local"] = "/home/someone/local"
		}, "link another user than root made"},
		"a root link that leads somewhere a user owns": {func(m map[string]pathFacts, l map[string]string) {
			m["/usr/local"] = link(0)
			l["/usr/local"] = "/home/someone"
			m["/home"], m["/home/someone"] = dir(0, 0, 0o755), dir(501, 20, 0o755)
		}, "/home/someone can be changed"},
	}
	for name, c := range cases {
		m, l := rootChain(), map[string]string{}
		c.change(m, l)
		err := fakeFS(m, l).binProblem(bin)
		if err == nil || !strings.Contains(err.Error(), c.want) {
			t.Errorf("%s: got %v, want an error saying %q", name, err, c.want)
		}
	}
}

func TestChainProblemStopsAtALinkLoop(t *testing.T) {
	m := rootChain()
	m["/usr/local"] = link(0)
	err := fakeFS(m, map[string]string{"/usr/local": "/usr/local"}).binProblem(bin)
	if err == nil || !strings.Contains(err.Error(), "too many links") {
		t.Fatalf("got %v, want a refusal for a link loop", err)
	}
}
