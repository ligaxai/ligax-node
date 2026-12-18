//go:build !linux

package runs

import "context"

// NewLauncher: on Windows and Mac packs run natively (lane 2's M8/M9), not in containers. Until that is
// wired here, every train.start is refused as no_engine and Wedge places the run elsewhere.
func NewLauncher(context.Context) Launcher { return nil }
