package host

import (
	"errors"
	"runtime"

	"golang.org/x/sys/windows"
)

var (
	kernel32                    = windows.NewLazySystemDLL("kernel32.dll")
	procSetThreadExecutionState = kernel32.NewProc("SetThreadExecutionState")
	procGetSystemPowerStatus    = kernel32.NewProc("GetSystemPowerStatus")
)

const (
	esContinuous     = 0x80000000
	esSystemRequired = 0x00000001
)

// hold asks Windows not to sleep for lack of anyone at it (ES_SYSTEM_REQUIRED; the lid, the power button and Start >
// Sleep still sleep it). The request belongs to the thread that made it, so one thread is kept for it until released;
// it ends with this program in any case.
func hold(string) (func(), error) {
	if err := procSetThreadExecutionState.Find(); err != nil {
		return nil, err
	}
	started, release, done := make(chan error), make(chan struct{}), make(chan struct{})
	go func() {
		runtime.LockOSThread()
		defer runtime.UnlockOSThread()
		defer close(done)
		if r, _, _ := procSetThreadExecutionState.Call(esContinuous | esSystemRequired); r == 0 {
			started <- errors.New("SetThreadExecutionState refused")
			return
		}
		started <- nil
		<-release
		procSetThreadExecutionState.Call(esContinuous)
	}()
	if err := <-started; err != nil {
		return nil, err
	}
	return func() { close(release); <-done }, nil
}
