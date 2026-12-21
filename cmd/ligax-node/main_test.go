package main

import (
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/ligaxai/ligax-node/internal/release"
	"github.com/ligaxai/ligax-node/internal/state"
	"github.com/ligaxai/ligax-node/protocol"
)

func TestStorageIsReadAsHostAndBucket(t *testing.T) {
	got, err := parseStorage(" storage.googleapis.com/ligax-runs , storage.googleapis.com/ligax-bases ,")
	if err != nil || len(got) != 2 || got[1].Name != "ligax-bases" || got[0].Host != "storage.googleapis.com" {
		t.Fatalf("got %v, %v", got, err)
	}
	for _, bad := range []string{"ligax-runs", "https://storage.googleapis.com/b", "storage.googleapis.com/B", "storage.googleapis.com/a/b", "host/bucket"} {
		if _, err := parseStorage(bad); err == nil {
			t.Errorf("%q was accepted", bad)
		}
	}
	if got, err := parseStorage(""); err != nil || len(got) != 0 {
		t.Fatalf("empty: %v, %v", got, err)
	}
}

func TestTheOrderKeyComesWithTheProgramNotFromWedge(t *testing.T) {
	if _, err := parseOrderKey(" "); err == nil {
		t.Fatal("a build with no order key joined")
	}
	if _, err := parseOrderKey("not a key"); err == nil {
		t.Fatal("a damaged order key was accepted")
	}
	mine := "5ReO5xJdi8wCIrrXIEyEFnuM8qEwBlQRJTK1yFhcTQw"
	pinned, err := parseOrderKey(mine)
	if err != nil {
		t.Fatal(err)
	}
	if !sameOrderKey(mine, pinned) {
		t.Fatal("the pinned key was refused")
	}
	for _, other := range []string{"", "x", "Ka0DT2u8x7SpV3yUa4vRhG_kL0J5k0zUcl3gk4JeKfA"} {
		if sameOrderKey(other, pinned) {
			t.Errorf("Wedge's %q was taken over the pinned key", other)
		}
	}
}

// A release build takes its packs and storage from the signed list only: the test flags are refused.
func TestAReleaseBuildRefusesPacksAndStorageFlags(t *testing.T) {
	old := releaseKeys
	releaseKeys = "x"
	defer func() { releaseKeys = old }()
	for _, flag := range []string{"--packs=train-torch=sha256:" + strings.Repeat("a", 64), "--storage=example.com/runs"} {
		err := join([]string{"ABCD-EFGH", "--wedge", "https://wedge.example.com", flag})
		if err == nil || !strings.Contains(err.Error(), "signed release list") {
			t.Fatalf("%s: %v", flag, err)
		}
	}
}

// A build with release keys but no address could never take a list: it refuses to start.
func TestAReleaseBuildNeedsItsAddress(t *testing.T) {
	oldKeys, oldAddr := releaseKeys, releaseAddress
	defer func() { releaseKeys, releaseAddress = oldKeys, oldAddr }()
	releaseKeys, releaseAddress = "", ""
	if h, err := newHolder(t.TempDir()); h != nil || err != nil {
		t.Fatalf("a test build: %v", err)
	}
	pub := make([]byte, 32)
	pub[0] = 1
	releaseKeys = protocol.B64.EncodeToString(pub)
	if _, err := newHolder(t.TempDir()); err == nil || !strings.Contains(err.Error(), "no release address") {
		t.Fatalf("no address: %v", err)
	}
	releaseAddress = "https://releases.example.com/ligax"
	if h, err := newHolder(t.TempDir()); h == nil || err != nil {
		t.Fatalf("a release build: %v", err)
	}
}

// With no list held, check says so, and gives the last refusal in words true of a machine that holds none.
func TestCheckWithNoListHeldDoesNotSpeakOfAListOnTheMachine(t *testing.T) {
	oldKeys, oldAddr := releaseKeys, releaseAddress
	defer func() { releaseKeys, releaseAddress = oldKeys, oldAddr }()
	pub := make([]byte, 32)
	pub[0] = 1
	releaseKeys, releaseAddress = protocol.B64.EncodeToString(pub), "https://releases.example.com/ligax"
	dir := t.TempDir()
	if got := releaseCheck(dir); got != nil {
		t.Fatalf("before join: %v", got)
	}
	if err := (&state.Store{Dir: dir}).SaveMachine(state.Machine{MachineID: "m1"}); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(dir, release.ReasonFile), []byte("release_list_expired\n"), 0o600); err != nil {
		t.Fatal(err)
	}
	got := releaseCheck(dir)
	if len(got) != 2 || !strings.HasSuffix(got[0], "(no_release_list)") || got[1] != heldNoneFixes["release_list_expired"]+" (release_list_expired)" {
		t.Fatalf("got %q", got)
	}
}

func TestOnlyABuildWithoutReleaseKeysTakesTestRelays(t *testing.T) {
	oldKeys, oldHosts := releaseKeys, relayHosts
	defer func() { releaseKeys, relayHosts = oldKeys, oldHosts }()
	relayHosts = "relay-a.example,relay-b.example"
	t.Setenv(testRelayHosts, "relay.test")
	releaseKeys = "x"
	if got := strings.Join(relayList(), ","); got != "relay-a.example,relay-b.example" {
		t.Fatalf("release build = %s", got)
	}
	releaseKeys = ""
	if got := strings.Join(relayList(), ","); got != "relay-a.example,relay-b.example,relay.test" {
		t.Fatalf("test build = %s", got)
	}
}
