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
	if !groupGone(pid) {
		t.Fatal("the pack's child outlived Kill")
	}
	r.Kill() // ended: nothing to do, and the pid may belong to someone else now
}

// groupGone waits for a killed process group to be gone. A killed child is a zombie until its new parent
// reaps it (on Linux, init or a subreaper, in its own time), and a signal to a zombie's group still
// succeeds, so one look straight after the kill can see a group that is already dead.
func groupGone(pgid int) bool {
	for i := 0; i < 250; i++ {
		if syscall.Kill(-pgid, 0) != nil {
			return true
		}
		time.Sleep(20 * time.Millisecond)
	}
	return false
}

// A pack that ends normally leaves nothing behind: a child it started in the background, with its output
// closed, is ended with it (on Windows the job does this).
func TestAChildLeftByAPackThatEndedIsEnded(t *testing.T) {
	p := Pack{Command: []string{"/bin/sh", "-c",
		`sleep 60 >/dev/null 2>&1 </dev/null & echo $! ; echo '{"t":"result","ok":true}'`}}
	r, err := p.Start(context.Background(), "train", map[string]any{"v": 1})
	if err != nil {
		t.Fatal(err)
	}
	r.Discard()
	pid := r.cmd.Process.Pid
	done := make(chan Event, 1)
	go func() { done <- r.Final() }()
	select {
	case <-done:
	case <-time.After(10 * time.Second):
		t.Fatal("the pack did not end")
	}
	<-r.exited
	if !groupGone(pid) {
		t.Fatal("a child of the pack outlived it")
	}
}
