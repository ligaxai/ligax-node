package runs

import (
	"runtime"
	"testing"
)

func TestInBackgroundRunsFOnceAndWaitsForIt(t *testing.T) {
	ran := 0
	inBackground(func() { ran++ })
	if ran != 1 {
		t.Fatalf("ran %d times, want once", ran)
	}
}

// Only the helper's thread is lowered: the caller, which goes on to start the self-test, keeps its own.
func TestInBackgroundLowersOnlyItsOwnThread(t *testing.T) {
	runtime.LockOSThread() // read this goroutine's own thread before and after
	defer runtime.UnlockOSThread()
	before, ok := threadPriority()
	if !ok {
		t.Skip("no per-thread priority here")
	}
	var inside int
	inBackground(func() { inside, _ = threadPriority() })
	after, _ := threadPriority()
	if inside == before {
		t.Fatalf("the helper's thread was not lowered: %d inside, %d outside", inside, before)
	}
	if after != before {
		t.Fatalf("the caller's thread changed: %d before, %d after", before, after)
	}
}
