package host

import (
	"context"
	"os"
	"strings"
	"testing"
)

// A Mac reports its memory, free disk, chip and laptop-or-not, so the memory guard, the self-test's cap and
// the machine page all have figures (they had none before).
func TestAMacReadsItself(t *testing.T) {
	total, avail, ok := Meminfo()
	if !ok || total < 1<<30 || avail == 0 || avail > total {
		t.Fatalf("memory: %d of %d, %v", avail, total, ok)
	}
	if d := DiskFree(os.TempDir()); d == nil || *d == 0 {
		t.Fatal("no free disk read")
	}
	s := System(context.Background())
	if !strings.HasPrefix(s.OSName, "macOS ") || s.GPU == "" || s.SharedMemory == nil || !*s.SharedMemory || s.IsLaptop == nil {
		t.Fatalf("system: %+v", s)
	}
	r := Read(context.Background(), os.TempDir())
	if r.MemoryTotal == nil || r.MemorySource == nil || *r.MemorySource != "host" || r.DiskFree == nil {
		t.Fatalf("reading: %+v", r)
	}
}
