//go:build darwin

package service

import (
	"errors"
	"fmt"
	"os"
	"os/exec"
	"path/filepath"
	"strconv"
	"strings"
)

// Label is the LaunchAgent's name. launchd puts it in XPC_SERVICE_NAME of the program it starts.
const Label = "ai.ligax.node"

// Service is a LaunchAgent: it starts when the person signs in and needs no administrator (R6a.8).
// Starting at boot, before anyone signs in, waits until the GPU is proven to work there.
type Service struct {
	System   bool // always false on a Mac
	Exe      string
	StateDir string
	AgentDir string // ~/Library/LaunchAgents
	UID      int
	Run      Runner
}

func Default(stateDir string) (*Service, error) {
	exe, err := os.Executable()
	if err != nil {
		return nil, err
	}
	if exe, err = filepath.EvalSymlinks(exe); err != nil {
		return nil, err
	}
	home, err := os.UserHomeDir()
	if err != nil {
		return nil, err
	}
	return &Service{Exe: exe, StateDir: stateDir, AgentDir: filepath.Join(home, "Library", "LaunchAgents"),
		UID: os.Getuid(), Run: command}, nil
}

func (s *Service) path() string   { return filepath.Join(s.AgentDir, Label+".plist") }
func (s *Service) domain() string { return "gui/" + strconv.Itoa(s.UID) }

// Plist is the LaunchAgent. KeepAlive restarts it after a crash or an error exit; a removed machine
// unloads itself first (Removed), because launchd cannot be told to skip one exit status.
func (s *Service) Plist() string {
	return `<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0">
<dict>
	<key>Label</key>
	<string>` + Label + `</string>
	<key>ProgramArguments</key>
	<array>
		<string>` + xmlEscape(s.Exe) + `</string>
		<string>run</string>
	</array>
	<key>EnvironmentVariables</key>
	<dict>
		<key>LIGAX_NODE_STATE</key>
		<string>` + xmlEscape(s.StateDir) + `</string>
	</dict>
	<key>RunAtLoad</key>
	<true/>
	<key>KeepAlive</key>
	<dict>
		<key>SuccessfulExit</key>
		<false/>
	</dict>
	<key>ThrottleInterval</key>
	<integer>10</integer>
	<key>ProcessType</key>
	<string>Standard</string>
	<key>Umask</key>
	<integer>63</integer>
	<key>StandardOutPath</key>
	<string>/dev/null</string>
	<key>StandardErrorPath</key>
	<string>/dev/null</string>
</dict>
</plist>
`
}

func xmlEscape(s string) string {
	return strings.NewReplacer("&", "&amp;", "<", "&lt;", ">", "&gt;", `"`, "&quot;", "'", "&apos;").Replace(s)
}

// Install writes the LaunchAgent and starts it, as the person (never with sudo: a LaunchAgent
// written by root would run as root at the person's next sign-in).
func (s *Service) Install() error {
	if os.Geteuid() == 0 {
		return errors.New("on a Mac, join as yourself, without sudo")
	}
	if strings.ContainsAny(s.Exe+s.StateDir, "\n\r") {
		return errors.New("the program's path holds a line break")
	}
	if err := os.MkdirAll(s.AgentDir, 0o755); err != nil {
		return err
	}
	if err := os.WriteFile(s.path(), []byte(s.Plist()), 0o644); err != nil {
		return err
	}
	_ = s.Run("launchctl", "bootout", s.domain()+"/"+Label) // an older one, if any
	return s.Run("launchctl", "bootstrap", s.domain(), s.path())
}

// Restart picks up a new join.
func (s *Service) Restart() error {
	return s.Run("launchctl", "kickstart", "-k", s.domain()+"/"+Label)
}

func (s *Service) Installed() bool {
	_, err := os.Stat(s.path())
	return err == nil
}

// Uninstall stops the agent and removes it. It leaves the machine's state to `leave`.
func (s *Service) Uninstall() error {
	if !s.Installed() {
		return nil
	}
	_ = s.Run("launchctl", "bootout", s.domain()+"/"+Label) // fails only if it is not running
	if err := os.Remove(s.path()); err != nil && !errors.Is(err, os.ErrNotExist) {
		return err
	}
	return nil
}

func (s *Service) Note() string {
	return "Started. It runs while you are signed in to this Mac, and starts again when you sign in."
}

// launchctl runs launchctl for Removed; tests replace it.
var launchctl Runner = command

// Removed unloads the LaunchAgent when launchd started this program, so KeepAlive does not start a
// removed machine again. The key and state are already gone (agent.removed). bootout ends this
// process, so it is the last thing done; the exit after it is for a run started by hand.
func Removed() {
	if os.Getenv("XPC_SERVICE_NAME") != Label {
		return
	}
	_ = launchctl("launchctl", "bootout", "gui/"+strconv.Itoa(os.Getuid())+"/"+Label)
}

func command(name string, args ...string) error {
	out, err := exec.Command(name, args...).CombinedOutput()
	if err != nil {
		return fmt.Errorf("%s %s: %w: %s", name, strings.Join(args, " "), err, strings.TrimSpace(string(out)))
	}
	return nil
}

// Preflight has nothing to check on a Mac: the program stays in the folder of the person who joined.
func (s *Service) Preflight() error { return nil }
