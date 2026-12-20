package runs

import (
	"context"
	"os"

	"github.com/ligaxai/ligax-node/internal/host"
)

// NewLauncher runs packs in Docker containers, with the GPUs when the machine has NVIDIA ones.
func NewLauncher(ctx context.Context, _ string) Launcher {
	uid, gid := packUser(os.Getuid(), os.Getgid())
	return Docker{GPUs: len(host.GPUs(ctx)) > 0, UID: uid, GID: gid}
}

// CheckRef says whether ref may name a pack on this system: an image by digest.
func CheckRef(ref string) error { return CheckImage(ref) }
