package main

import (
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/ligaxai/ligax-node/internal/release"
	"github.com/ligaxai/ligax-node/internal/runs"
	"github.com/ligaxai/ligax-node/internal/state"
	"github.com/ligaxai/ligax-node/internal/update"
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

// A machine that updated itself keeps builds and update files in its state folder: uninstall takes them too.
func TestUninstallRemovesTheBuildsAnUpdateKept(t *testing.T) {
	dir := filepath.Join(t.TempDir(), "ligax-node")
	prog := update.ProgramPath(dir, "1.4.0")
	if err := os.MkdirAll(filepath.Dir(prog), 0o700); err != nil {
		t.Fatal(err)
	}
	os.WriteFile(prog, []byte("x"), 0o755)
	for _, name := range []string{state.LogFile, update.CurrentFile, update.PendingFile, update.ResultFile, update.FailedFile} {
		os.WriteFile(filepath.Join(dir, name), []byte("{}"), 0o600)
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

// The real order uninstall runs, on a folder filled by the program's own writers: the machine's files,
// a half-written status left by a failed write, the release list's files, and the runs/bases/packs
// folders. Nothing may be left. The state files come from their real writers, so a new one fails here;
// the release list's and the log's are named from their own lists (release.Files, state.LogFile).
func TestUninstallLeavesNothingTheProgramWrote(t *testing.T) {
	dir := filepath.Join(t.TempDir(), "ligax-node")
	store, err := state.Open(dir)
	if err != nil {
		t.Fatal(err)
	}
	if _, err := store.Key(); err != nil {
		t.Fatal(err)
	}
	if err := store.SaveMachine(state.Machine{}); err != nil {
		t.Fatal(err)
	}
	if err := store.SaveStatus(state.Status{}); err != nil {
		t.Fatal(err)
	}
	if err := store.SaveOrders(state.OrderLog{}); err != nil {
		t.Fatal(err)
	}
	if err := store.SetPaused(true); err != nil {
		t.Fatal(err)
	}
	extra := append([]string{"status.json.tmp", "machine.key.tmp", state.LogFile}, release.Files()...)
	for _, name := range extra {
		if err := os.WriteFile(filepath.Join(dir, name), []byte("x"), 0o600); err != nil {
			t.Fatal(err)
		}
	}
	for _, sub := range []string{"runs", "bases", "models", "packs"} {
		if err := os.MkdirAll(filepath.Join(dir, sub, "x"), 0o700); err != nil {
			t.Fatal(err)
		}
	}

	if err := store.Forget(); err != nil {
		t.Fatal(err)
	}
	if _, err := os.Stat(filepath.Join(dir, "machine.key.tmp")); !os.IsNotExist(err) {
		t.Fatalf("leave kept a half-written key: %v", err)
	}
	runs.ForgetFiles(dir, true)
	if err := removeOwnFiles(dir); err != nil {
		left, _ := os.ReadDir(dir)
		var names []string
		for _, e := range left {
			names = append(names, e.Name())
		}
		t.Fatalf("uninstall left %v: %v", names, err)
	}
}

// A machine LigaX already removed is not told LigaX shows it offline until someone removes it: no one can
// (live pass, 2026-12-22). Any other state, or none, keeps that sentence.
func TestLeftWordsForAMachineAlreadyRemoved(t *testing.T) {
	if got := leftWords(&state.Status{State: "removed"}); !strings.Contains(got, "already removed") || strings.Contains(got, "until someone") {
		t.Fatalf("removed: %q", got)
	}
	for _, st := range []*state.Status{nil, {State: "online"}, {State: "offline"}, {State: "waiting_approval"}} {
		if got := leftWords(st); !strings.Contains(got, "until someone removes it there") {
			t.Fatalf("%+v: %q", st, got)
		}
	}
}
