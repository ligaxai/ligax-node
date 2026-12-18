package host

import (
	"context"
	"os/exec"
	"time"
)

// OnMains says whether the Mac runs on mains power now (pmset's power source): nil when it cannot tell.
func OnMains() *bool {
	ctx, cancel := context.WithTimeout(context.Background(), 5*time.Second)
	defer cancel()
	out, err := exec.CommandContext(ctx, "/usr/bin/pmset", "-g", "batt").Output()
	if err != nil {
		return nil
	}
	return pmsetSource(string(out))
}
