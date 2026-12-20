//go:build !windows

package engine

import (
	"context"
	"syscall"
	"testing"
	"time"
)

// Kill ends the pack and what it started at once, with no stop line and no grace; once the pack has ended
// it does nothing.
func TestKillEndsThePackAndItsChildrenAtOnce(t *testing.T) {
	// Ignores the stop line and SIGTERM, as a hung trainer would; its child is a data loader.
	p := Pack{Command: []string{"/bin/sh", "-c", "trap '' TERM; sleep 60 & wait; :"}}
	r, err := p.Start(context.Background(), "train", map[string]any{"v": 1})
	if err != nil {
		t.Fatal(err)
	}
	r.Discard()
	pid := r.cmd.Process.Pid
	time.Sleep(100 * time.Millisecond)
	began := time.Now()
	r.Kill()
	done := make(chan Event, 1)
	go func() { done <- r.Final() }()
	select {
	case e := <-done:
		if e.Code != CodeCrashed {
			t.Fatalf("final %+v", e)
		}
	case <-time.After(10 * time.Second):
		t.Fatal("the pack outlived Kill")
	}
	if time.Since(began) > 5*time.Second {
		t.Fatal("Kill waited for a grace period")
	}
	if err := syscall.Kill(-pid, 0); err == nil {
		t.Fatal("the pack's child outlived Kill")
	}
	r.Kill() // ended: nothing to do, and the pid may belong to someone else now
}
