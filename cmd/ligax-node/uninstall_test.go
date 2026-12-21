package main

import (
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/ligaxai/ligax-node/internal/release"
	"github.com/ligaxai/ligax-node/internal/state"
)

// A machine that took a release list and then left still holds the list, its serial and its log. Uninstall
// must take all of them and the folder: a Mac said "still holds files this program did not make" for the
// list it had itself taken (live pass, 2026-12-21).
func TestUninstallRemovesTheReleaseListItHeld(t *testing.T) {
	dir := filepath.Join(t.TempDir(), "ligax-node")
	if err := os.Mkdir(dir, 0o700); err != nil {
		t.Fatal(err)
	}
	for _, name := range []string{state.LogFile, release.HeldFile, release.SerialFile, release.ReasonFile} {
		if err := os.WriteFile(filepath.Join(dir, name), []byte("x"), 0o600); err != nil {
			t.Fatal(err)
		}
	}
	if err := removeOwnFiles(dir); err != nil {
		t.Fatalf("uninstall refused its own files: %v", err)
	}
	if _, err := os.Stat(dir); !os.IsNotExist(err) {
		t.Fatalf("the state folder is still there: %v", err)
	}
}

// Anything the program did not make stays, and so does the folder: uninstall never deletes a person's files.
func TestUninstallKeepsAFileItDidNotMake(t *testing.T) {
	dir := filepath.Join(t.TempDir(), "ligax-node")
	if err := os.Mkdir(dir, 0o700); err != nil {
		t.Fatal(err)
	}
	for _, name := range []string{release.HeldFile, "notes.txt"} {
		if err := os.WriteFile(filepath.Join(dir, name), []byte("x"), 0o600); err != nil {
			t.Fatal(err)
		}
	}
	err := removeOwnFiles(dir)
	if err == nil || !strings.Contains(err.Error(), "did not make") {
		t.Fatalf("want the folder kept for a file the program did not make, got %v", err)
	}
	if _, err := os.Stat(filepath.Join(dir, "notes.txt")); err != nil {
		t.Fatalf("a person's file was touched: %v", err)
	}
	if _, err := os.Stat(filepath.Join(dir, release.HeldFile)); !os.IsNotExist(err) {
		t.Fatalf("the program's own file was kept: %v", err)
	}
}
