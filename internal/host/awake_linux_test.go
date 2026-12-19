package host

import (
	"os"
	"path/filepath"
	"strings"
	"testing"
)

// A systemd-inhibit that logind refuses exits at once: the hold is reported not taken, never counted.
func TestARefusedInhibitorIsReportedNotTaken(t *testing.T) {
	dir := t.TempDir()
	fake := filepath.Join(dir, "systemd-inhibit")
	if err := os.WriteFile(fake, []byte("#!/bin/sh\necho 'Failed to inhibit: Access denied' >&2\nexit 1\n"), 0o700); err != nil {
		t.Fatal(err)
	}
	t.Setenv("PATH", dir)
	if _, err := hold("test"); err == nil || !strings.Contains(err.Error(), "Access denied") || !strings.Contains(err.Error(), "system-wide") {
		t.Fatalf("err = %v", err)
	}
}
