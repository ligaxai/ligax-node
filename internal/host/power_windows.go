package host

import "unsafe"

// OnMains says whether Windows runs on mains power now (GetSystemPowerStatus): nil when it cannot tell.
func OnMains() *bool {
	var s struct {
		ACLineStatus, BatteryFlag, BatteryLifePercent, SystemStatusFlag byte
		BatteryLifeTime, BatteryFullLifeTime                            uint32
	}
	if procGetSystemPowerStatus.Find() != nil {
		return nil
	}
	if r, _, _ := procGetSystemPowerStatus.Call(uintptr(unsafe.Pointer(&s))); r == 0 {
		return nil
	}
	switch s.ACLineStatus {
	case 0:
		return ptr(false)
	case 1:
		return ptr(true)
	}
	return nil
}
