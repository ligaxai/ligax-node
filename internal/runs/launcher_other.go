//go:build !linux

package runs

import "context"

// NewLauncher runs packs natively on a Mac or Windows (M9): from release archives in the state folder's
// packs/, without containers.
func NewLauncher(_ context.Context, stateDir string) Launcher { return NewNative(stateDir) }

// CheckRef says whether ref may name a pack on this system: a release archive by hash.
func CheckRef(ref string) error { return CheckPack(ref) }
