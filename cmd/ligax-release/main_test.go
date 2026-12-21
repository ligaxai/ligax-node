package main

import (
	"bytes"
	"crypto/ed25519"
	"crypto/rand"
	"crypto/sha256"
	"encoding/hex"
	"os"
	"path/filepath"
	"strings"
	"testing"
	"time"

	"github.com/ligaxai/ligax-node/internal/release"
	"github.com/ligaxai/ligax-node/protocol"
)

// A release made with this tool is taken by the machine's own reader, signed by a key the tool never held.
func TestARoundTripIsTakenByTheMachinesReader(t *testing.T) {
	dir := t.TempDir()
	bin := filepath.Join(dir, "bin")
	if err := os.WriteFile(bin, []byte("program"), 0o755); err != nil {
		t.Fatal(err)
	}
	out := filepath.Join(dir, "out")
	if err := os.Mkdir(out, 0o755); err != nil {
		t.Fatal(err)
	}
	for _, tg := range []string{"linux-amd64", "darwin-arm64", "windows-amd64"} {
		if err := pack([]string{"-version", "0.1.0", "-target", tg, "-bin", bin, "-out", out}); err != nil {
			t.Fatal(err)
		}
	}
	// Packing again makes the same bytes: an archive's hash names its build, not when it was packed.
	first, _ := os.ReadFile(filepath.Join(out, "ligax-node-0.1.0-linux-amd64.tar.gz"))
	if err := pack([]string{"-version", "0.1.0", "-target", "linux-amd64", "-bin", bin, "-out", out}); err != nil {
		t.Fatal(err)
	}
	again, _ := os.ReadFile(filepath.Join(out, "ligax-node-0.1.0-linux-amd64.tar.gz"))
	if !bytes.Equal(first, again) {
		t.Fatal("packing the same program twice made different archives")
	}
	native := []byte("a pack")
	if err := os.WriteFile(filepath.Join(out, "train-mlx-0.3.0-darwin-arm64-metal.tar.gz"), native, 0o644); err != nil {
		t.Fatal(err)
	}
	packs := filepath.Join(dir, "packs.json")
	if err := os.WriteFile(packs, []byte(`[
	  {"engine":"train-mlx","version":"0.3.0","target":"darwin-arm64-metal","spec":1,"archive":"train-mlx-0.3.0-darwin-arm64-metal.tar.gz"},
	  {"engine":"train-torch","version":"0.5.1","target":"linux-amd64-cuda13","spec":1,"image":"sha256:`+strings.Repeat("a", 64)+`"}
	]`), 0o644); err != nil {
		t.Fatal(err)
	}

	now := time.Date(2027, 1, 11, 9, 0, 0, 0, time.UTC)
	var listed bytes.Buffer
	if err := list([]string{"-dir", out, "-serial", "42", "-packs", packs,
		"-storage", "storage.googleapis.com/runs,storage.googleapis.com/bases"}, &listed, now); err != nil {
		t.Fatal(err)
	}
	listPath := filepath.Join(dir, "release-list.json")
	if err := os.WriteFile(listPath, listed.Bytes(), 0o644); err != nil {
		t.Fatal(err)
	}

	// The KMS's part: sign msg's bytes with the private half, which the tool never sees.
	pub, priv, _ := ed25519.GenerateKey(rand.Reader)
	var m bytes.Buffer
	if err := msg([]string{"-list", listPath}, &m); err != nil {
		t.Fatal(err)
	}
	raw := filepath.Join(dir, "sig.bin")
	if err := os.WriteFile(raw, ed25519.Sign(priv, m.Bytes()), 0o600); err != nil {
		t.Fatal(err)
	}
	key := protocol.B64.EncodeToString(pub)
	var sigOut bytes.Buffer
	if err := sig([]string{"-list", listPath, "-key", key, "-raw", raw}, &sigOut); err != nil {
		t.Fatal(err)
	}

	l, err := release.Verify(listed.Bytes(), sigOut.Bytes(), []ed25519.PublicKey{pub}, now.Add(time.Hour))
	if err != nil {
		t.Fatal(err)
	}
	if l.Serial != 42 || l.Current() != "0.1.0" || len(l.Programs) != 3 || len(l.Packs) != 2 || len(l.Storage) != 2 {
		t.Fatalf("list %+v", l)
	}
	sum := sha256.Sum256(native)
	for _, p := range l.Packs {
		if p.Engine == "train-mlx" && (p.SHA256 != hex.EncodeToString(sum[:]) || p.Size != int64(len(native))) {
			t.Fatalf("the native pack's hash and size are not the file's: %+v", p)
		}
	}
	if b, ok := l.Build("0.1.0", "windows-amd64"); !ok || b.Archive != "ligax-node-0.1.0-windows-amd64.zip" {
		t.Fatalf("windows build %+v", b)
	}

	// A signature by another key, or over other bytes, is never wrapped.
	_, other, _ := ed25519.GenerateKey(rand.Reader)
	if err := os.WriteFile(raw, ed25519.Sign(other, m.Bytes()), 0o600); err != nil {
		t.Fatal(err)
	}
	if err := sig([]string{"-list", listPath, "-key", key, "-raw", raw}, &bytes.Buffer{}); err == nil {
		t.Fatal("a signature by another key was wrapped")
	}
}

// Four program versions in the folder: a list supports three, so the tool refuses rather than drop one.
func TestMoreThanThreeVersionsIsRefused(t *testing.T) {
	dir := t.TempDir()
	for _, v := range []string{"0.1.0", "0.2.0", "0.3.0", "0.4.0"} {
		if err := os.WriteFile(filepath.Join(dir, "ligax-node-"+v+"-linux-amd64.tar.gz"), []byte(v), 0o644); err != nil {
			t.Fatal(err)
		}
	}
	err := list([]string{"-dir", dir, "-serial", "1"}, &bytes.Buffer{}, time.Now())
	if err == nil || !strings.Contains(err.Error(), "three at most") {
		t.Fatalf("err %v", err)
	}
}
