package service

import (
	"errors"
	"os"
	"strings"
	"testing"
)

func owners(m map[string][2]uint32) fileOwner {
	return func(p string) (uint32, os.FileMode, error) {
		v, ok := m[p]
		if !ok {
			return 0, 0, errors.New("no such folder: " + p)
		}
		mode := os.FileMode(v[1]) | os.ModeDir
		if v[1] == 0 {
			mode = os.ModeSymlink | 0o777
		}
		return v[0], mode, nil
	}
}

func TestChainProblemAcceptsOnlyARootOnlyChain(t *testing.T) {
	good := map[string][2]uint32{"/": {0, 0o755}, "/usr": {0, 0o755}, "/usr/local": {0, 0o755},
		"/usr/local/lib": {0, 0o755}, "/usr/local/lib/ligax-node": {0, 0o755}}
	if err := chainProblem("/usr/local/lib/ligax-node", owners(good)); err != nil {
		t.Fatalf("a root-only chain was refused: %v", err)
	}
	for name, change := range map[string]struct {
		path string
		v    [2]uint32
		want string
	}{
		"a user owns /usr/local":       {"/usr/local", [2]uint32{501, 0o755}, "another user"},
		"the folder is group-writable": {"/usr/local/lib/ligax-node", [2]uint32{0, 0o775}, "written by other users"},
		"a parent is world-writable":   {"/usr/local/lib", [2]uint32{0, 0o777}, "written by other users"},
		"the folder is a link":         {"/usr/local/lib/ligax-node", [2]uint32{0, 0}, "is a link"},
	} {
		m := map[string][2]uint32{}
		for k, v := range good {
			m[k] = v
		}
		m[change.path] = change.v
		err := chainProblem("/usr/local/lib/ligax-node", owners(m))
		if err == nil || !strings.Contains(err.Error(), change.want) {
			t.Errorf("%s: got %v, want an error saying %q", name, err, change.want)
		}
	}
}
