package host

import (
	"runtime"
	"testing"
)

func TestLoadIsReadWhereTheSystemHasOne(t *testing.T) {
	l := Load()
	if runtime.GOOS != "darwin" && runtime.GOOS != "linux" {
		if l != nil {
			t.Fatalf("load %v on %s, want none", *l, runtime.GOOS)
		}
		return
	}
	if l == nil {
		t.Fatal("no load read")
	}
	if *l < 0 || *l > 1000 {
		t.Fatalf("load per processor %v is not a load", *l)
	}
	t.Logf("load per processor: %.2f", *l)
}
