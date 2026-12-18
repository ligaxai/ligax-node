package host

import (
	"errors"
	"os"
	"path/filepath"
	"testing"
)

func TestHoldsAreCountedSoTheMachineStaysAwakeWhileAnyIsHeld(t *testing.T) {
	starts, stops := 0, 0
	holdFn = func(string) (func(), error) { starts++; return func() { stops++ }, nil }
	t.Cleanup(func() { holdFn = hold })
	a, _ := KeepAwake("run")
	b, _ := KeepAwake("serve")
	a()
	a() // a second release of the same hold changes nothing
	if starts != 1 || stops != 0 {
		t.Fatalf("starts %d stops %d while one hold is left", starts, stops)
	}
	b()
	if stops != 1 {
		t.Fatalf("stops %d after the last release", stops)
	}
	c, _ := KeepAwake("again")
	c()
	if starts != 2 || stops != 2 {
		t.Fatalf("starts %d stops %d", starts, stops)
	}
}

func TestAHoldThatCannotBeTakenIsSaidAndHoldsNothing(t *testing.T) {
	holdFn = func(string) (func(), error) { return nil, errors.New("no inhibitor") }
	t.Cleanup(func() { holdFn = hold })
	release, err := KeepAwake("run")
	if err == nil {
		t.Fatal("no error")
	}
	release()
	if awake.held != 0 {
		t.Fatalf("held %d", awake.held)
	}
}

func TestMainsIsReadFromThePowerSupplies(t *testing.T) {
	supply := func(root, name string, files map[string]string) {
		d := filepath.Join(root, name)
		os.MkdirAll(d, 0o700)
		for f, v := range files {
			os.WriteFile(filepath.Join(d, f), []byte(v+"\n"), 0o600)
		}
	}
	desktop := t.TempDir()
	if got := onMains(desktop); got == nil || !*got {
		t.Fatal("a machine with no battery runs on mains")
	}
	laptop := t.TempDir()
	supply(laptop, "BAT0", map[string]string{"type": "Battery", "scope": "System"})
	supply(laptop, "AC", map[string]string{"type": "Mains", "online": "0"})
	if got := onMains(laptop); got == nil || *got {
		t.Fatal("a laptop unplugged is on battery")
	}
	supply(laptop, "ucsi-source-psy-1", map[string]string{"type": "USB", "online": "0"})
	supply(laptop, "tcpm-source-psy-1", map[string]string{"type": "USB", "online": "2"}) // a PPS charger
	if got := onMains(laptop); got == nil || !*got {
		t.Fatal("a laptop charging over USB-C is on mains")
	}
	unknown := t.TempDir()
	supply(unknown, "BAT0", map[string]string{"type": "Battery"})
	if onMains(unknown) != nil {
		t.Fatal("a battery and no readable supply is not known")
	}
	mouse := t.TempDir()
	supply(mouse, "hid-mouse-battery", map[string]string{"type": "Battery", "scope": "Device"})
	if got := onMains(mouse); got == nil || !*got {
		t.Fatal("a mouse's battery made a desktop a laptop")
	}
}

func TestThePowerSourceIsReadFromPmset(t *testing.T) {
	ac := "Now drawing from 'AC Power'\n -InternalBattery-0 (id=1)\t80%; charged; 0:00 remaining present: true\n"
	batt := "Now drawing from 'Battery Power'\n -InternalBattery-0 (id=1)\t60%; discharging\n"
	if got := pmsetSource(ac); got == nil || !*got {
		t.Fatal("AC")
	}
	if got := pmsetSource(batt); got == nil || *got {
		t.Fatal("battery")
	}
	if pmsetSource("") != nil {
		t.Fatal("nothing read is not known")
	}
}
