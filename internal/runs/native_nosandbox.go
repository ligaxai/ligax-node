//go:build !darwin && !windows

package runs

// confine has nothing to apply here: Linux runs packs in containers, not through pack-exec.
func confine(_ string, _, _ []string, _ Serving, _ string, cmd []string) ([]string, error) {
	return cmd, nil
}
