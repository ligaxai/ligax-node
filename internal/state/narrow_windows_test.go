//go:build windows

package state

import (
	"os"
	"path/filepath"
	"strings"
	"testing"

	"golang.org/x/sys/windows"
)

// The key's folder grants nothing to Users or Everyone, inherited or not, and a file written into
// it after narrowing gets the same rights.
func TestNarrowedFolderHidesTheKey(t *testing.T) {
	dir := filepath.Join(t.TempDir(), "ligax-node")
	if _, err := Open(dir); err != nil {
		t.Skipf("needs an administrator to narrow: %v", err)
	}
	key := filepath.Join(dir, "machine.key")
	if err := os.WriteFile(key, []byte("x"), 0o600); err != nil {
		t.Fatal(err)
	}
	for _, p := range []string{dir, key} {
		sd, err := windows.GetNamedSecurityInfo(p, windows.SE_FILE_OBJECT, windows.DACL_SECURITY_INFORMATION)
		if err != nil {
			t.Fatal(err)
		}
		s := sd.String()
		for _, who := range []string{";;;BU)", ";;;WD)", ";;;AU)"} {
			if strings.Contains(s, who) {
				t.Fatalf("%s grants %s: %s", p, who, s)
			}
		}
		if o, err := ownerOf(p); p == dir && (err != nil || !o.IsWellKnown(windows.WinBuiltinAdministratorsSid)) {
			t.Fatalf("%s is owned by %v, want Administrators", p, o)
		}
		if !strings.Contains(s, ";;;SY)") || !strings.Contains(s, ";;;BA)") {
			t.Fatalf("%s lost SYSTEM or Administrators: %s", p, s)
		}
	}
}
