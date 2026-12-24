package runs

import (
	"context"
	"encoding/base64"
	"encoding/json"
	"errors"
	"fmt"
	"os"
	"os/exec"
	"path/filepath"
	"strings"
)

// RegistryCredential is a short-lived token that reads the pool registry (docs/release-list.md, "The pool
// list"), as Wedge gave it. It is used for one pull and dropped: never logged, written only to a private
// folder that is deleted after the pull, never kept.
type RegistryCredential struct {
	Registry string
	Username string
	Token    string
}

// KeepUnder is a keep entry that tells Docker.Prune to leave every image under registry alone: given for the
// pool registry until the machine has heard whether it has a pool list, so a restart does not remove pool
// images it is about to be told to run again. It can never be an image's name.
func KeepUnder(registry string) string { return registry + "/*" }

// isPool says whether image is pulled from the pool registry.
func (d Docker) isPool(image string) bool {
	return d.PoolRegistry != "" && strings.HasPrefix(image, d.PoolRegistry+"/")
}

// poolConfigPrefix names the private Docker config folders pullPool makes in the state folder.
const poolConfigPrefix = "pool-docker-"

// SweepPoolConfigs removes pool pull configs a previous run of this program left behind: a pull cut short by
// a kill, an out-of-memory stop or a power cut skips the deferred removal, and would leave a registry token
// on disk. Called at start, before any pull, so it can never remove a folder a pull is using. It returns how
// many it removed.
func SweepPoolConfigs(stateDir string) (int, error) {
	if stateDir == "" {
		return 0, nil
	}
	left, err := filepath.Glob(filepath.Join(stateDir, poolConfigPrefix+"*"))
	if err != nil {
		return 0, err
	}
	n := 0
	for _, dir := range left {
		if err := os.RemoveAll(dir); err != nil {
			return n, err
		}
		n++
	}
	return n, nil
}

// pullPool pulls a pool image with a token from Wedge, in a Docker client config of its own: a folder in the
// state folder, 0700, deleted after the pull. Never the person's or root's own config, which this program has
// no business reading or changing, and which would keep the token after the pull.
func (d Docker) pullPool(ctx context.Context, image string) error {
	if d.PoolCredential == nil || d.StateDir == "" {
		return errors.New("this program cannot pull pool images here")
	}
	cred, err := d.PoolCredential(ctx)
	if err != nil {
		return fmt.Errorf("no token for the pool registry: %w", err)
	}
	// The token must be for the registry built into the program: an answer naming another one is refused, so
	// Wedge cannot send this machine's pulls (and the token) anywhere else.
	if cred.Registry != d.PoolRegistry {
		return fmt.Errorf("the registry token is for %q, not this program's pool registry", cred.Registry)
	}
	if cred.Username == "" || cred.Token == "" || strings.ContainsAny(cred.Username, ":\n") {
		return errors.New("the registry token answer is incomplete")
	}
	dir, err := os.MkdirTemp(d.StateDir, poolConfigPrefix)
	if err != nil {
		return err
	}
	defer os.RemoveAll(dir)
	if err := os.Chmod(dir, 0o700); err != nil {
		return err
	}
	host, _, _ := strings.Cut(d.PoolRegistry, "/")
	auth := base64.StdEncoding.EncodeToString([]byte(cred.Username + ":" + cred.Token))
	conf, _ := json.Marshal(map[string]any{"auths": map[string]any{host: map[string]string{"auth": auth}}})
	if err := os.WriteFile(filepath.Join(dir, "config.json"), conf, 0o600); err != nil {
		return err
	}
	out, err := exec.CommandContext(ctx, d.bin(), "--config", dir, "pull", "--quiet", image).CombinedOutput()
	if err != nil {
		// Docker's own words, with the token taken out should any part of it echo it back.
		msg := strings.NewReplacer(cred.Token, "[token]", auth, "[token]").Replace(string(out))
		return fmt.Errorf("pulling the pool image failed: %s", tail(msg, 200))
	}
	return nil
}
