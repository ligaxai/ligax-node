//go:build windows

package state

import (
	"errors"
	"fmt"
	"os"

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

// narrow gives the folder, and through inheritance every file in it (the machine key included), rights
// of its own: SYSTEM, Administrators and the service's account, nothing inherited, so the Users read
// that C:\ProgramData hands down never reaches the key. An administrator also makes Administrators its
// owner, since an owner can always change the rights back. A folder owned by anyone else that cannot be
// taken over is refused. The service's account exists only once the service is installed; Install opens
// the store again to add it.
func narrow(dir string) error {
	sddl := "D:P(A;OICI;FA;;;SY)(A;OICI;FA;;;BA)"
	if sid, _, _, err := windows.LookupSID("", ServiceAccount); err == nil {
		sddl += "(A;OICI;FA;;;" + sid.String() + ")"
	}
	sd, err := windows.SecurityDescriptorFromString(sddl)
	if err != nil {
		return err
	}
	dacl, _, err := sd.DACL()
	if err != nil {
		return err
	}
	info := windows.SECURITY_INFORMATION(windows.DACL_SECURITY_INFORMATION | windows.PROTECTED_DACL_SECURITY_INFORMATION)
	var owner *windows.SID
	if windows.GetCurrentProcessToken().IsElevated() {
		if owner, err = windows.CreateWellKnownSid(windows.WinBuiltinAdministratorsSid); err != nil {
			return err
		}
		info |= windows.OWNER_SECURITY_INFORMATION
	}
	err = windows.SetNamedSecurityInfo(dir, windows.SE_FILE_OBJECT, info, owner, nil, dacl, nil)
	if cur, oerr := ownerOf(dir); oerr != nil || !trusted(cur) {
		return fmt.Errorf("%s belongs to another account: delete the folder, then join again as administrator", dir)
	}
	if err != nil {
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
