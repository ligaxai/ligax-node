//go:build linux

package service

import (
	"os"
	"path/filepath"
	"runtime"
	"strings"
	"testing"
)

func TestInstallWritesTheUnitAndStartsIt(t *testing.T) {
	var calls []string
	s := &Service{Exe: "/opt/ligax node/ligax-node", StateDir: "/home/a/.local/state/ligax-node",
		UnitDir: t.TempDir(), Run: func(n string, a ...string) error {
			calls = append(calls, n+" "+strings.Join(a, " "))
			return nil
		}}
	if err := s.Install(); err != nil {
		t.Fatal(err)
	}
	b, _ := os.ReadFile(filepath.Join(s.UnitDir, "ligax-node.service"))
	unit := string(b)
	for _, want := range []string{`ExecStart="/opt/ligax node/ligax-node" run`, "WantedBy=default.target",
		"RestartPreventExitStatus=3", `Environment="LIGAX_NODE_STATE=/home/a/.local/state/ligax-node"`} {
		if !strings.Contains(unit, want) {
			t.Errorf("unit lacks %q:\n%s", want, unit)
		}
	}
	// A user service gets no private /tmp: it would put the service in a user namespace that cannot connect
	// to the model server's socket, so every chat failed (2026-12-23).
	if strings.Contains(unit, "PrivateTmp") {
		t.Errorf("a user service must not set PrivateTmp:\n%s", unit)
	}
	if strings.Join(calls, ";") != "systemctl --user daemon-reload;systemctl --user enable --now ligax-node.service" {
		t.Fatalf("calls = %q", calls)
	}

	calls = nil
	if err := s.Uninstall(); err != nil || s.Installed() {
		t.Fatalf("uninstall: %v", err)
	}
	if strings.Join(calls, ";") != "systemctl --user disable --now ligax-node.service;systemctl --user daemon-reload" {
		t.Fatalf("calls = %q", calls)
	}
	calls = nil
	if err := s.Uninstall(); err != nil || calls != nil {
		t.Fatal("a second uninstall must do nothing")
	}
}

func TestASystemServiceRunsARootOwnedCopy(t *testing.T) {
	if runtime.GOOS == "windows" {
		t.Skip("systemd units are Linux only; Windows paths and file modes do not apply")
	}
	src := filepath.Join(t.TempDir(), "ligax-node")
	os.WriteFile(src, []byte("program"), 0o777)
	s := &Service{System: true, Exe: src, StateDir: "/var/lib/ligax-node", UnitDir: t.TempDir(),
		BinDir: filepath.Join(t.TempDir(), "lib"), Run: func(string, ...string) error { return nil }}
	if err := s.Install(); err != nil {
		t.Fatal(err)
	}
	copied := filepath.Join(s.BinDir, "ligax-node")
	b, _ := os.ReadFile(filepath.Join(s.UnitDir, "ligax-node.service"))
	unit := string(b)
	if !strings.Contains(unit, `ExecStart="`+copied+`" run`) || !strings.Contains(unit, "ProtectSystem=strict") ||
		!strings.Contains(unit, `ReadWritePaths="/var/lib/ligax-node"`) || !strings.Contains(unit, "PrivateTmp=yes") {
		t.Fatal(unit)
	}
	if fi, err := os.Stat(copied); err != nil || fi.Mode().Perm() != 0o755 {
		t.Fatalf("copy: %v %v", fi, err)
	}
	if err := s.Uninstall(); err != nil {
		t.Fatal(err)
	}
	if _, err := os.Stat(copied); err == nil {
		t.Fatal("copy left behind")
	}
}

func TestSystemServiceAndQuoting(t *testing.T) {
	s := &Service{System: true, Exe: `/a/$b%c"d`, UnitDir: t.TempDir(), Run: func(string, ...string) error { return nil }}
	unit := s.Unit()
	if !strings.Contains(unit, `ExecStart="/a/$$b%%c\"d" run`) || !strings.Contains(unit, "WantedBy=multi-user.target") {
		t.Fatal(unit)
	}
	s.System = false // the copy step is tested above; this checks the line-break guard
	s.Exe = "/a\nExecStartPre=/bin/evil"
	if s.Install() == nil {
		t.Fatal("a path with a line break was written into the unit")
	}
}
