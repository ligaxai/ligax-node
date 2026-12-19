package host

import (
	"os"
	"path/filepath"
	"strings"
)

// Reading the power source, apart from the system calls so every system's tests read the same shapes.

// onMains reads Linux's power supplies under root.
func onMains(root string) *bool {
	dirs, _ := filepath.Glob(filepath.Join(root, "*"))
	battery, mains, readable := false, false, false
	for _, d := range dirs {
		typ := read1(filepath.Join(d, "type"))
		switch typ {
		case "Battery":
			if read1(filepath.Join(d, "scope")) != "Device" { // a mouse's battery is not the machine's
				battery = true
			}
		case "Mains", "USB", "USB_C", "USB_PD", "Wireless":
			// 1 is online; 2 is a USB-C programmable charger (tcpm), online too; 0 is not.
			switch v := read1(filepath.Join(d, "online")); {
			case v == "0":
				readable = true
			case v != "":
				mains, readable = true, true
			}
		}
	}
	switch {
	case !battery || mains:
		return ptr(true)
	case readable:
		return ptr(false)
	}
	return nil
}

func read1(path string) string {
	b, err := os.ReadFile(path)
	if err != nil {
		return ""
	}
	return strings.TrimSpace(string(b))
}

// pmsetSource reads `pmset -g batt`.
func pmsetSource(out string) *bool {
	switch {
	case strings.Contains(out, "'AC Power'"):
		return ptr(true)
	case strings.Contains(out, "'Battery Power'"):
		return ptr(false)
	}
	return nil
}
