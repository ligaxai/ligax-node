//go:build windows

package main

import (
	"testing"
	"time"

	"golang.org/x/sys/windows/svc"

	"github.com/ligaxai/ligax-node/internal/agent"
	"github.com/ligaxai/ligax-node/internal/service"
)

func execute(t *testing.T, run func() error, send ...svc.Cmd) (bool, uint32) {
	t.Helper()
	req := make(chan svc.ChangeRequest, len(send))
	status := make(chan svc.Status, 8)
	go func() {
		for range status {
		}
	}()
	for _, c := range send {
		req <- svc.ChangeRequest{Cmd: c}
	}
	type out struct {
		specific bool
		code     uint32
	}
	done := make(chan out, 1)
	go func() { s, c := (&handler{run: run}).Execute(nil, req, status); done <- out{s, c} }()
	select {
	case o := <-done:
		return o.specific, o.code
	case <-time.After(10 * time.Second):
		t.Fatal("Execute never returned")
		return false, 0
	}
}

// Removed reports its own stop with exit code 3, so the crash-only recovery does not restart it;
// a Stop from the service manager cancels run's context and ends cleanly. (Removed runs first: the
// stop cancels the one service context for good.)
func TestServiceHandler(t *testing.T) {
	if specific, code := execute(t, func() error { return agent.ErrRemoved }); !specific || code != service.ExitRemoved {
		t.Fatalf("removed: %v %d", specific, code)
	}
	waitForStop := func() error { <-runContext().Done(); return nil }
	if specific, code := execute(t, waitForStop, svc.Stop); specific || code != 0 {
		t.Fatalf("stop: %v %d", specific, code)
	}
}
