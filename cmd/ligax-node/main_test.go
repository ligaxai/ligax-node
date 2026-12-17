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
