package main

import "testing"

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
