//go:build windows

package state

import (
	"errors"
	"fmt"
	"os"
	"path/filepath"
	"unsafe"

	"golang.org/x/sys/windows"
)

// ServiceAccount is the Windows service's own virtual account (internal/service).
const ServiceAccount = `NT SERVICE\ligax-node`

func programData() string {
	if d := os.Getenv("ProgramData"); d != "" {
		return d
	}
	return `C:\ProgramData`
}

var errAdmin = errors.New("run PowerShell as administrator: this machine's LigaX folder is for administrators and the service only")

// mayOpen lets only an administrator, the service's account or SYSTEM near the folder. Anyone else
// could create it first in C:\ProgramData (Users may) and, as its owner, rewrite its rights later.
func mayOpen() error {
	if windows.GetCurrentProcessToken().IsElevated() {
		return nil
	}
	if trusted(currentUser()) {
		return nil
	}
	return errAdmin
}

func currentUser() *windows.SID {
	u, err := windows.GetCurrentProcessToken().GetTokenUser()
	if err != nil {
		return nil
	}
	return u.User.Sid
}

// trusted is who may own the folder: SYSTEM, Administrators, or the service's account.
func trusted(sid *windows.SID) bool {
	if sid == nil {
		return false
	}
	if sid.IsWellKnown(windows.WinLocalSystemSid) || sid.IsWellKnown(windows.WinBuiltinAdministratorsSid) {
		return true
	}
	svc, _, _, err := windows.LookupSID("", ServiceAccount)
	return err == nil && sid.Equals(svc)
}

// rights is the folder's ACL: SYSTEM, Administrators and the service's account, nothing inherited, so
// the Users rights that C:\ProgramData hands down never reach the key. The service's account exists
// only once the service is installed; Install opens the store again to add it.
func rights() string {
	sddl := "D:P(A;OICI;FA;;;SY)(A;OICI;FA;;;BA)"
	if sid, _, _, err := windows.LookupSID("", ServiceAccount); err == nil {
		sddl += "(A;OICI;FA;;;" + sid.String() + ")"
	}
	return sddl
}

// makeDir creates the folder with its owner (Administrators) and rights already set, in one call:
// created first and secured after, a standard user could put a file in it in between (C:\ProgramData
// lets Users create files in new folders) and keep that file as its owner.
func makeDir(dir string) error {
	if _, err := os.Stat(dir); err == nil {
		return nil
	}
	if err := os.MkdirAll(filepath.Dir(dir), 0o755); err != nil {
		return err
	}
	sddl := rights()
	if windows.GetCurrentProcessToken().IsElevated() {
		sddl = "O:BA" + sddl
	}
	sd, err := windows.SecurityDescriptorFromString(sddl)
	if err != nil {
		return err
	}
	p, err := windows.UTF16PtrFromString(dir)
	if err != nil {
		return err
	}
	sa := &windows.SecurityAttributes{SecurityDescriptor: sd}
	sa.Length = uint32(unsafe.Sizeof(*sa))
	if err := windows.CreateDirectory(p, sa); err != nil && !errors.Is(err, windows.ERROR_ALREADY_EXISTS) {
		return err
	}
	return nil
}

// narrow keeps the rights in place on every open. A folder that already exists is trusted only if its
// owner is SYSTEM, Administrators, the service's account or this administrator: anyone else may have
// left a key in it, and an owner can always change the rights back. It is refused, not taken over.
func narrow(dir string) error {
	cur, err := ownerOf(dir)
	if err != nil {
		return err
	}
	elevated := windows.GetCurrentProcessToken().IsElevated()
	if !trusted(cur) && !(elevated && cur.Equals(currentUser())) {
		return fmt.Errorf("%s belongs to another account: delete the folder, then join again as administrator", dir)
	}
	sd, err := windows.SecurityDescriptorFromString(rights())
	if err != nil {
		return err
	}
	dacl, _, err := sd.DACL()
	if err != nil {
		return err
	}
	info := windows.SECURITY_INFORMATION(windows.DACL_SECURITY_INFORMATION | windows.PROTECTED_DACL_SECURITY_INFORMATION)
	var owner *windows.SID
	if elevated {
		if owner, err = windows.CreateWellKnownSid(windows.WinBuiltinAdministratorsSid); err != nil {
			return err
		}
		info |= windows.OWNER_SECURITY_INFORMATION
	}
	if err := windows.SetNamedSecurityInfo(dir, windows.SE_FILE_OBJECT, info, owner, nil, dacl, nil); err != nil {
		return fmt.Errorf("securing %s: %w", dir, err)
	}
	return nil
}

func ownerOf(path string) (*windows.SID, error) {
	sd, err := windows.GetNamedSecurityInfo(path, windows.SE_FILE_OBJECT, windows.OWNER_SECURITY_INFORMATION)
	if err != nil {
		return nil, err
	}
	o, _, err := sd.Owner()
	return o, err
}
