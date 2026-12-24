package runs

import (
	"context"
	"encoding/base64"
	"errors"
	"os"
	"path/filepath"
	"runtime"
	"sort"
	"strings"
	"testing"
)

const poolReg = "registry.example.com/ligax-pool"

// fakeDocker is a shell script standing in for docker: `image inspect` fails (nothing pulled yet), and a
// `--config DIR pull` records DIR and its config.json in seen, then exits with code.
func fakeDocker(t *testing.T, code int, echo bool) (bin, seen string) {
	t.Helper()
	if runtime.GOOS == "windows" {
		t.Skip("a shell script stands in for docker")
	}
	dir := t.TempDir()
	seen = filepath.Join(dir, "seen")
	echoLine := ""
	if echo {
		echoLine = "cat \"$2/config.json\" >&2; echo \"$@\" >&2\n"
	}
	script := "#!/bin/sh\nif [ \"$1 $2\" = \"image inspect\" ]; then exit 1; fi\n" +
		"if [ \"$1\" = \"--config\" ] && [ \"$3\" = \"pull\" ]; then\n" +
		"echo \"$2\" > " + seen + "\nls -ld \"$2\" | cut -c1-10 >> " + seen + "\ncat \"$2/config.json\" >> " + seen + "\n" +
		echoLine + "exit " + string(rune('0'+code)) + "\nfi\nexit 1\n"
	bin = filepath.Join(dir, "docker")
	if err := os.WriteFile(bin, []byte(script), 0o700); err != nil {
		t.Fatal(err)
	}
	return bin, seen
}

func image(reg string) string { return reg + "/train-decision@sha256:" + strings.Repeat("a", 64) }

// A pool image is pulled with Wedge's token in a Docker config of its own, private, and gone after the pull.
func TestAPoolImageIsPulledWithAPrivateConfigThatIsDeletedAfter(t *testing.T) {
	bin, seen := fakeDocker(t, 0, false)
	state := t.TempDir()
	d := Docker{Binary: bin, PoolRegistry: poolReg, StateDir: state,
		PoolCredential: func(context.Context) (RegistryCredential, error) {
			return RegistryCredential{Registry: poolReg, Username: "oauth2accesstoken", Token: "tok"}, nil
		}}
	if err := d.Pull(context.Background(), image(poolReg)); err != nil {
		t.Fatal(err)
	}
	b, err := os.ReadFile(seen)
	if err != nil {
		t.Fatal("docker pull was never run with --config")
	}
	lines := strings.SplitN(string(b), "\n", 3)
	cfg := lines[0]
	if filepath.Dir(cfg) != state {
		t.Fatalf("the config folder %s is not in the state folder", cfg)
	}
	if lines[1] != "drwx------" {
		t.Fatalf("the config folder's mode is %s", lines[1])
	}
	auth := base64.StdEncoding.EncodeToString([]byte("oauth2accesstoken:tok"))
	if !strings.Contains(lines[2], `"registry.example.com"`) || !strings.Contains(lines[2], auth) {
		t.Fatalf("config %s", lines[2])
	}
	if _, err := os.Stat(cfg); !errors.Is(err, os.ErrNotExist) {
		t.Fatal("the config folder was left after the pull")
	}
}

// A failed pull leaves no config folder either, and its error never carries the token.
func TestAFailedPoolPullKeepsTheTokenOutOfItsError(t *testing.T) {
	bin, seen := fakeDocker(t, 1, true)
	state := t.TempDir()
	d := Docker{Binary: bin, PoolRegistry: poolReg, StateDir: state,
		PoolCredential: func(context.Context) (RegistryCredential, error) {
			return RegistryCredential{Registry: poolReg, Username: "oauth2accesstoken", Token: "secret-token-value"}, nil
		}}
	err := d.Pull(context.Background(), image(poolReg))
	if err == nil {
		t.Fatal("no error")
	}
	auth := base64.StdEncoding.EncodeToString([]byte("oauth2accesstoken:secret-token-value"))
	if strings.Contains(err.Error(), "secret-token-value") || strings.Contains(err.Error(), auth) {
		t.Fatalf("the token is in the error: %v", err)
	}
	b, _ := os.ReadFile(seen)
	cfg, _, _ := strings.Cut(string(b), "\n")
	if _, err := os.Stat(cfg); !errors.Is(err, os.ErrNotExist) {
		t.Fatal("the config folder was left after a failed pull")
	}
	if entries, _ := os.ReadDir(state); len(entries) != 0 {
		t.Fatalf("left in the state folder: %v", entries)
	}
}

func TestAPoolPullIsRefusedWithoutTheRightToken(t *testing.T) {
	cases := []struct {
		name string
		cred RegistryCredential
		err  error
	}{
		{"a token for another registry", RegistryCredential{Registry: "elsewhere.example/ligax-pool",
			Username: "oauth2accesstoken", Token: "tok"}, nil},
		{"a token for a look-alike path", RegistryCredential{Registry: poolReg + "x",
			Username: "oauth2accesstoken", Token: "tok"}, nil},
		{"no token", RegistryCredential{Registry: poolReg, Username: "oauth2accesstoken"}, nil},
		{"Wedge says no", RegistryCredential{}, errors.New("http_404")},
	}
	for _, c := range cases {
		t.Run(c.name, func(t *testing.T) {
			bin, seen := fakeDocker(t, 0, false)
			state := t.TempDir()
			d := Docker{Binary: bin, PoolRegistry: poolReg, StateDir: state,
				PoolCredential: func(context.Context) (RegistryCredential, error) { return c.cred, c.err }}
			if err := d.Pull(context.Background(), image(poolReg)); err == nil {
				t.Fatal("pulled")
			}
			if _, err := os.Stat(seen); err == nil {
				t.Fatal("docker pull ran")
			}
			if entries, _ := os.ReadDir(state); len(entries) != 0 {
				t.Fatalf("left in the state folder: %v", entries)
			}
		})
	}
}

// Images under the pool registry are pruned like the release list's, except while the machine has not yet
// heard whether it has a pool list (KeepUnder).
func TestPoolImagesArePrunedOnlyUnderThePoolRegistry(t *testing.T) {
	if runtime.GOOS == "windows" {
		t.Skip("a shell script stands in for docker")
	}
	dir := t.TempDir()
	h := func(c string) string { return "@sha256:" + strings.Repeat(c, 64) }
	reg := "registry.example.com/ligax"
	images := []string{
		reg + "/train-torch" + h("a"),         // kept
		poolReg + "/train-decision" + h("b"),  // kept
		poolReg + "/train-decision" + h("c"),  // an older one: removed
		poolReg + "/x/nested" + h("d"),        // not directly under the path: left
		"docker.io/library/postgres" + h("f"), // the person's own: left
	}
	log := filepath.Join(dir, "rm.log")
	script := "#!/bin/sh\nif [ \"$1 $2\" = \"image ls\" ]; then\n" +
		"printf '%s\\n' " + strings.Join(quoteAll(images), " ") + "\nexit 0\nfi\n" +
		"if [ \"$1 $2\" = \"image rm\" ]; then echo \"$3\" >> " + log + "; exit 0; fi\nexit 1\n"
	bin := filepath.Join(dir, "docker")
	os.WriteFile(bin, []byte(script), 0o700)
	d := Docker{Binary: bin, Registry: reg, PoolRegistry: poolReg}
	gone := d.Prune(context.Background(), map[string]bool{images[0]: true, images[1]: true})
	sort.Strings(gone)
	if strings.Join(gone, " ") != images[2] {
		t.Fatalf("removed %v", gone)
	}
	gone = d.Prune(context.Background(), map[string]bool{images[0]: true, KeepUnder(poolReg): true})
	if len(gone) != 0 {
		t.Fatalf("removed %v while the pool list is not known", gone)
	}
}

// A pull cut short by a crash leaves its token folder; the next start removes every one, and nothing else.
func TestLeftoverPoolPullFoldersAreRemovedAtStart(t *testing.T) {
	state := t.TempDir()
	for _, name := range []string{"pool-docker-111", "pool-docker-222"} {
		if err := os.MkdirAll(filepath.Join(state, name), 0o700); err != nil {
			t.Fatal(err)
		}
		if err := os.WriteFile(filepath.Join(state, name, "config.json"), []byte(`{"auths":{}}`), 0o600); err != nil {
			t.Fatal(err)
		}
	}
	keep := filepath.Join(state, "packs")
	if err := os.MkdirAll(keep, 0o700); err != nil {
		t.Fatal(err)
	}
	n, err := SweepPoolConfigs(state)
	if err != nil || n != 2 {
		t.Fatalf("removed %d, %v", n, err)
	}
	if left, _ := filepath.Glob(filepath.Join(state, "pool-docker-*")); len(left) != 0 {
		t.Fatalf("left %v", left)
	}
	if _, err := os.Stat(keep); err != nil {
		t.Fatal("removed a folder that is not a pool pull's")
	}
	if n, err := SweepPoolConfigs(""); n != 0 || err != nil {
		t.Fatalf("no state folder: %d, %v", n, err)
	}
}
