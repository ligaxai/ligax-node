//go:build darwin

package service

import (
	"os"
	"os/exec"
	"path/filepath"
	"strconv"
	"strings"
	"testing"
)

type calls [][]string

func (c *calls) run(name string, args ...string) error {
	*c = append(*c, append([]string{name}, args...))
	return nil
}

func TestLaunchAgentInstallAndUninstall(t *testing.T) {
	var got calls
	s := &Service{Exe: "/Applications/Lig&X/ligax-node", StateDir: "/Users/a/Library/Application Support/ligax-node",
		AgentDir: t.TempDir(), UID: 501, Run: got.run}
	if err := s.Install(); err != nil {
		t.Fatal(err)
	}
	b, err := os.ReadFile(filepath.Join(s.AgentDir, Label+".plist"))
	if err != nil {
		t.Fatal(err)
	}
	plist := string(b)
	for _, want := range []string{"<string>/Applications/Lig&amp;X/ligax-node</string>", "<string>run</string>",
		"<key>RunAtLoad</key>\n\t<true/>", "<key>SuccessfulExit</key>\n\t\t<false/>",
		"<string>/Users/a/Library/Application Support/ligax-node</string>"} {
		if !strings.Contains(plist, want) {
			t.Fatalf("plist lacks %q:\n%s", want, plist)
		}
	}
	// plutil is on every Mac: the file must be a valid property list.
	if out, err := exec.Command("plutil", "-lint", filepath.Join(s.AgentDir, Label+".plist")).CombinedOutput(); err != nil {
		t.Fatalf("plutil: %s", out)
	}
	if len(got) != 2 || got[1][1] != "bootstrap" || got[1][2] != "gui/501" {
		t.Fatalf("launchctl calls: %v", got)
	}

	got = nil
	if err := s.Uninstall(); err != nil {
		t.Fatal(err)
	}
	if s.Installed() || len(got) != 1 || got[0][1] != "bootout" || got[0][2] != "gui/501/"+Label {
		t.Fatalf("uninstall: installed=%v calls=%v", s.Installed(), got)
	}
}

func TestInstallRefusesSudo(t *testing.T) {
	if os.Geteuid() != 0 {
		t.Skip("only meaningful as root")
	}
	if err := (&Service{AgentDir: t.TempDir(), Run: (&calls{}).run}).Install(); err == nil {
		t.Fatal("a LaunchAgent must not be installed as root")
	}
}

// A removed machine unloads its own LaunchAgent only when launchd started it; a run started by hand
// in a terminal is left alone.
func TestRemovedUnloadsOnlyUnderLaunchd(t *testing.T) {
	var got calls
	launchctl = got.run
	t.Cleanup(func() { launchctl = command })

	t.Setenv("XPC_SERVICE_NAME", "")
	Removed()
	if len(got) != 0 {
		t.Fatalf("a hand-started run must not touch launchd: %v", got)
	}
	t.Setenv("XPC_SERVICE_NAME", Label)
	Removed()
	if len(got) != 1 || got[0][1] != "bootout" || got[0][2] != "gui/"+strconv.Itoa(os.Getuid())+"/"+Label {
		t.Fatalf("calls: %v", got)
	}
}
