//go:build windows

package state

import (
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

// narrow gives the folder, and through inheritance every file in it (the machine key included), an
// ACL of its own: SYSTEM, Administrators and the service's account, nothing inherited, so the
// Users read that C:\ProgramData hands down never reaches the key. The service's account exists
// only once the service is installed; Install opens the store again to add it.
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
	err = windows.SetNamedSecurityInfo(dir, windows.SE_FILE_OBJECT,
		windows.DACL_SECURITY_INFORMATION|windows.PROTECTED_DACL_SECURITY_INFORMATION, nil, nil, dacl, nil)
	if err != nil {
		return fmt.Errorf("securing %s (run PowerShell as administrator): %w", dir, err)
	}
	return nil
}
