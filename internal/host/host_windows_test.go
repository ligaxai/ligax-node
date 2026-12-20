package host

import (
	"context"
	"os"
	"strings"
	"testing"
)

// A Windows machine reports its memory, free disk and Windows, so the memory guard, the self-test's cap and
// the machine page all have figures (they had none before).
func TestAWindowsMachineReadsItself(t *testing.T) {
	total, avail, ok := Meminfo()
	if !ok || total < 1<<30 || avail == 0 || avail > total {
		t.Fatalf("memory: %d of %d, %v", avail, total, ok)
	}
	if d := DiskFree(os.TempDir()); d == nil || *d == 0 {
		t.Fatal("no free disk read")
	}
	if s := System(context.Background()); !strings.HasPrefix(s.OSName, "Windows ") {
		t.Fatalf("system: %+v", s)
	}
	if r := Read(context.Background(), os.TempDir()); r.MemoryTotal == nil || r.DiskFree == nil {
		t.Fatalf("reading: %+v", r)
	}
}
