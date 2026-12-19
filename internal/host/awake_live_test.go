package host

import (
	"os"
	"os/exec"
	"strconv"
	"strings"
	"testing"
)

// On a real machine (LIGAX_LIVE_AWAKE=1): the hold shows in the system's own list, and is gone once released.
func TestTheHoldIsRealOnThisMachine(t *testing.T) {
	if os.Getenv("LIGAX_LIVE_AWAKE") == "" {
		t.Skip("set LIGAX_LIVE_AWAKE=1 to take a real hold")
	}
	list := func() string {
		var out []byte
		switch {
		case fileExists("/usr/bin/pmset"):
			out, _ = exec.Command("/usr/bin/pmset", "-g", "assertions").Output()
		default:
			out, _ = exec.Command("systemd-inhibit", "--list").Output()
		}
		return string(out)
	}
	mark := "caffeinate"
	if !fileExists("/usr/bin/pmset") {
		mark = "LigaX"
	}
	release, err := KeepAwake("LigaX live check " + strconv.Itoa(os.Getpid()))
	if err != nil {
		t.Fatal(err)
	}
	if !strings.Contains(list(), mark) {
		release()
		t.Fatalf("no hold listed:\n%s", list())
	}
	release()
	if strings.Contains(list(), mark) {
		t.Fatalf("hold still listed after release:\n%s", list())
	}
}

func fileExists(p string) bool { _, err := os.Stat(p); return err == nil }
