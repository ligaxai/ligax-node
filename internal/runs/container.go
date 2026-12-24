package runs

import (
	"context"
	"errors"
	"fmt"
	"io/fs"
	"os"
	"os/exec"
	"path/filepath"
	"regexp"
	"strconv"
	"strings"
	"time"
)

// imageRef is a pack image by digest only (M4-D1): a tag can be moved to other code, a digest cannot.
// A bare image id (sha256:<hex>, the hash of the image's config and so of its layers) is as fixed; it
// names an image already on this machine, for test machines; a release build's packs come from the release list.
var imageRef = regexp.MustCompile(`^([a-z0-9][a-z0-9._/:-]{0,254}@)?sha256:[0-9a-f]{64}$`)

// CheckImage says whether ref may name a pack image.
func CheckImage(ref string) error {
	if !imageRef.MatchString(ref) {
		return errors.New("a pack image must be named by digest: <registry>/<path>@sha256:<64 hex>, or sha256:<64 hex>")
	}
	return nil
}

// Mount is a host folder the pack sees at the same path, read-only unless Write.
type Mount struct {
	Path  string
	Write bool
}

// Launcher turns a pack image into the command that runs it, and removes what is left of a run.
type Launcher interface {
	Command(image, name string, mounts []Mount) ([]string, error)
	Remove(name string)
}

// PackUser is the user a pack runs as when the program itself runs as root (a system-wide install): never
// root, and no user the machine has (the program's own folders are given to it, nothing else).
const PackUser = 10001

// packUser is who a pack runs as, given who the program runs as: the same user, unless that is root.
func packUser(uid, gid int) (int, int) {
	if uid == 0 {
		return PackUser, PackUser
	}
	if gid == 0 {
		gid = uid
	}
	return uid, gid
}

// Docker runs a pack the way engine/SPEC.md and R5.5 ask: as this program's own user, never root; a
// read-only root; no network; no capabilities and no way to gain any; no Docker socket; only the
// run's own folders, the base read-only. /tmp is a tmpfs that cannot run code; Triton gets its own
// small tmpfs that can, because it compiles its kernels there.
type Docker struct {
	// Binary is the docker client, "docker" unless set.
	Binary string
	// GPUs adds --gpus all; off on a machine with no NVIDIA GPU, where Docker would refuse the flag.
	GPUs bool
	UID  int
	GID  int
	// Registry is LigaX's registry path built into the program (release builds); Prune removes only images
	// directly under it. Empty: Prune removes nothing.
	Registry string
	// PoolRegistry is the pool registry path built into the program (docs/release-list.md, "The pool list"):
	// images under it are pulled with a token from PoolCredential, in a Docker config made for the pull under
	// StateDir. Prune removes images directly under it too. Empty: there are no pool images.
	PoolRegistry   string
	PoolCredential func(ctx context.Context) (RegistryCredential, error)
	StateDir       string
}

func (d Docker) bin() string {
	if d.Binary == "" {
		return "docker"
	}
	return d.Binary
}

func (d Docker) Command(image, name string, mounts []Mount) ([]string, error) {
	return d.command(image, name, mounts, "1g", nil)
}

// command is a pack's `docker run`: cache is the size of the folder compiled kernels are written to, extra
// what one kind of pack needs besides.
func (d Docker) command(image, name string, mounts []Mount, cache string, extra []string) ([]string, error) {
	if err := CheckImage(image); err != nil {
		return nil, err
	}
	if d.UID <= 0 || d.GID <= 0 {
		return nil, errors.New("a pack never runs as root")
	}
	cmd := []string{d.bin(), "run", "-i", "--rm", "--name", name, "--pull", "never",
		"--user", strconv.Itoa(d.UID) + ":" + strconv.Itoa(d.GID),
		"--read-only", "--network", "none", "--cap-drop", "ALL", "--security-opt", "no-new-privileges",
		"--pids-limit", "4096", "--ipc", "private",
		"--tmpfs", "/tmp:rw,noexec,nosuid,size=4g",
		"--tmpfs", "/var/cache/triton:rw,exec,nosuid,mode=1777,size=" + cache,
	}
	cmd = append(cmd, extra...)
	if d.GPUs {
		cmd = append(cmd, "--gpus", "all")
	}
	for _, m := range mounts {
		if !safePath(m.Path) {
			return nil, fmt.Errorf("a pack folder path holds a character Docker reads specially: %q", m.Path)
		}
		v := m.Path + ":" + m.Path + ":ro"
		if m.Write {
			v = m.Path + ":" + m.Path + ":rw"
		}
		cmd = append(cmd, "-v", v)
	}
	return append(cmd, image), nil
}

// ServeCommand is Command for a model server: vLLM's processes talk through shared memory, which Docker caps at
// 64 MB, and its compiled kernels need more room than a trainer's. Still no network: it answers on a Unix
// socket in a folder mounted for it.
func (d Docker) ServeCommand(image, name string, mounts []Mount) ([]string, error) {
	return d.command(image, name, mounts, "4g", []string{"--shm-size", "2g"})
}

// Prepare gives a run's folders to the pack's user when that is not the program's own (the program runs as
// root): the folders are the program's, 0700, and the pack could not read them otherwise. Links are
// changed themselves, never followed.
func (d Docker) Prepare(mounts []Mount) error {
	if os.Geteuid() != 0 || d.UID == 0 {
		return nil
	}
	for _, m := range mounts {
		err := filepath.WalkDir(m.Path, func(p string, _ fs.DirEntry, err error) error {
			if err != nil {
				return err
			}
			return os.Lchown(p, d.UID, d.GID)
		})
		if err != nil {
			return err
		}
	}
	return nil
}

// Remove takes away the run's container if it outlived its client: the engine kills the docker client,
// and a killed client leaves its container running.
func (d Docker) Remove(name string) {
	ctx, cancel := context.WithTimeout(context.Background(), 30*time.Second)
	defer cancel()
	_ = exec.CommandContext(ctx, d.bin(), "rm", "-f", name).Run()
}

// RemoveOwned takes away the container called name only if it mounts something inside dir: a container
// another LigaX program on this machine started (it mounts its own state folder) is left alone. Used for
// the names every program shared before 0.1.11 (Manager.removeLegacy).
func (d Docker) RemoveOwned(name, dir string) {
	ctx, cancel := context.WithTimeout(context.Background(), 30*time.Second)
	defer cancel()
	out, err := exec.CommandContext(ctx, d.bin(), "inspect", "--type", "container", "-f",
		"{{range .Mounts}}{{println .Source}}{{end}}", name).Output()
	if err != nil {
		return // no such container
	}
	if !mountsInside(string(out), dir) {
		return
	}
	_ = exec.CommandContext(ctx, d.bin(), "rm", "-f", name).Run()
}

// mountsInside says whether any line of sources (one mount source a line) is dir or inside it.
func mountsInside(sources, dir string) bool {
	dir = filepath.Clean(dir)
	for _, src := range strings.Split(sources, "\n") {
		src = strings.TrimSpace(src)
		if src == "" {
			continue
		}
		if src = filepath.Clean(src); src == dir || strings.HasPrefix(src, dir+string(filepath.Separator)) {
			return true
		}
	}
	return false
}

// Pull fetches a pack image by digest ahead of a run. The run itself never pulls (--pull never), so the
// code that runs is exactly what was pulled by digest.
func (d Docker) Pull(ctx context.Context, image string) error {
	if err := CheckImage(image); err != nil {
		return err
	}
	if exec.CommandContext(ctx, d.bin(), "image", "inspect", image).Run() == nil {
		return nil
	}
	if d.isPool(image) {
		return d.pullPool(ctx, image)
	}
	out, err := exec.CommandContext(ctx, d.bin(), "pull", "--quiet", image).CombinedOutput()
	if err != nil {
		return fmt.Errorf("pulling the pack image failed: %s", tail(string(out), 200))
	}
	return nil
}

// safePath keeps -v's own separators out of a path: the program's folders never hold them.
func safePath(p string) bool {
	if p == "" || p[0] != '/' {
		return false
	}
	for _, c := range p {
		if c == ':' || c == ',' || c < ' ' {
			return false
		}
	}
	return true
}

func tail(s string, n int) string {
	if len(s) > n {
		return s[len(s)-n:]
	}
	return s
}
