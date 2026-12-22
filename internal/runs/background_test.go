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

// The lowered thread belongs to a helper goroutine that ends with f: the caller, which goes on to start
// the self-test, is never put on it.
func TestInBackgroundsHelperEnds(t *testing.T) {
	before := runtime.NumGoroutine()
	inBackground(func() {})
	if after := runtime.NumGoroutine(); after > before {
		t.Fatalf("goroutines %d after, %d before: the helper did not end", after, before)
	}
}
