//go:build !windows

package engine

import (
	"context"
	"os"
	"runtime"
	"strings"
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
// closed, is ended with it (on Windows the job does this). The pack reads its request first, as every pack
// does: one that ends before the request is written fails Start with a broken pipe.
func TestAChildLeftByAPackThatEndedIsEnded(t *testing.T) {
	p := Pack{Command: []string{"/bin/sh", "-c",
		`read -r _; sleep 60 >/dev/null 2>&1 </dev/null & echo $! ; echo '{"t":"result","ok":true}'`}}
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

// Kill also ends a child that left the pack's process group (setsid): the group kill alone would miss it.
// Only a Mac looks for such children; elsewhere a pack is a container.
func TestKillEndsAChildThatLeftTheGroup(t *testing.T) {
	if runtime.GOOS != "darwin" {
		t.Skip("a Mac's: elsewhere packs are containers")
	}
	// perl's setsid is on every Mac; the child prints its pid, then waits.
	p := Pack{Command: []string{"/usr/bin/perl", "-e",
		`if (my $p = fork) { print "$p\n"; $| = 1; sleep 60 } else { require POSIX; POSIX::setsid(); sleep 60 }`}}
	r, err := p.Start(context.Background(), "train", map[string]any{"v": 1})
	if err != nil {
		t.Fatal(err)
	}
	r.Discard()
	time.Sleep(300 * time.Millisecond)
	child := 0
	for _, d := range descendants(r.Pid()) {
		child = d
	}
	if child == 0 {
		t.Fatal("the child was not found")
	}
	r.Kill()
	<-r.exited
	for i := 0; i < 250 && syscall.Kill(child, 0) == nil; i++ {
		time.Sleep(20 * time.Millisecond)
	}
	if syscall.Kill(child, 0) == nil {
		syscall.Kill(child, syscall.SIGKILL)
		t.Fatal("a child that left the group outlived Kill")
	}
}

// A listener is handed down only on Windows: set anywhere else, Start refuses rather than start a pack
// that would bind its own port, and still closes it.
func TestAListenerIsRefusedOffWindows(t *testing.T) {
	r, w, err := os.Pipe()
	if err != nil {
		t.Fatal(err)
	}
	defer r.Close()
	_, err = Pack{Command: []string{"/bin/sh", "-c", "read -r _"}, Listener: w}.Start(context.Background(), "serve", map[string]any{"v": 1})
	if err == nil || !strings.Contains(err.Error(), "only on Windows") {
		t.Fatalf("started: %v", err)
	}
	if _, err := w.Write([]byte("x")); err == nil {
		t.Fatal("the listener was left open")
	}
}
