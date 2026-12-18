//go:build windows

package state

import (
	"os"
	"os/exec"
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

// A folder someone else owns, perhaps holding a key they planted, is refused rather than taken over.
func TestForeignFolderIsRefused(t *testing.T) {
	if !windows.GetCurrentProcessToken().IsElevated() {
		t.Skip("needs an administrator")
	}
	if err := enable("SeRestorePrivilege"); err != nil {
		t.Skipf("cannot set another owner here: %v", err)
	}
	dir := filepath.Join(t.TempDir(), "ligax-node")
	if err := os.Mkdir(dir, 0o700); err != nil {
		t.Fatal(err)
	}
	everyone, _ := windows.CreateWellKnownSid(windows.WinWorldSid)
	if err := windows.SetNamedSecurityInfo(dir, windows.SE_FILE_OBJECT, windows.OWNER_SECURITY_INFORMATION,
		everyone, nil, nil, nil); err != nil {
		t.Skipf("cannot set another owner here: %v", err)
	}
	if _, err := Open(dir); err == nil || !strings.Contains(err.Error(), "belongs to another account") {
		t.Fatalf("a foreign folder must be refused, got %v", err)
	}
	if o, _ := ownerOf(dir); !o.IsWellKnown(windows.WinWorldSid) {
		t.Fatal("the folder was taken over")
	}
}

func enable(name string) error {
	var tok windows.Token
	if err := windows.OpenProcessToken(windows.CurrentProcess(), windows.TOKEN_ADJUST_PRIVILEGES|windows.TOKEN_QUERY, &tok); err != nil {
		return err
	}
	defer tok.Close()
	var luid windows.LUID
	p, _ := windows.UTF16PtrFromString(name)
	if err := windows.LookupPrivilegeValue(nil, p, &luid); err != nil {
		return err
	}
	tp := windows.Tokenprivileges{PrivilegeCount: 1}
	tp.Privileges[0] = windows.LUIDAndAttributes{Luid: luid, Attributes: windows.SE_PRIVILEGE_ENABLED}
	return windows.AdjustTokenPrivileges(tok, false, &tp, 0, nil, nil)
}

// A junction at the folder's path is refused, even to a folder SYSTEM or an administrator owns: the key
// would be read from, and the rights put on, wherever it points.
func TestJunctionIsRefused(t *testing.T) {
	if !windows.GetCurrentProcessToken().IsElevated() {
		t.Skip("needs an administrator")
	}
	target := t.TempDir()
	if err := os.WriteFile(filepath.Join(target, "machine.key"), make([]byte, 32), 0o600); err != nil {
		t.Fatal(err)
	}
	link := filepath.Join(t.TempDir(), "ligax-node")
	if out, err := exec.Command("cmd", "/c", "mklink", "/J", link, target).CombinedOutput(); err != nil {
		t.Skipf("mklink: %v %s", err, out)
	}
	if _, err := Open(link); err == nil || !strings.Contains(err.Error(), "is a link") {
		t.Fatalf("a junction must be refused, got %v", err)
	}
}
