//go:build windows

package main

import (
	"context"
	"errors"
	"fmt"
	"os"

	"golang.org/x/sys/windows/svc"

	"github.com/ligaxai/ligax-node/internal/agent"
	"github.com/ligaxai/ligax-node/internal/service"
)

// The service manager stops a service with a control request, not a signal: Stop and Shutdown cancel
// this context, which `run` uses as SIGTERM's.
var serviceCtx, stopService = context.WithCancel(context.Background())

func runContext() context.Context { return serviceCtx }

// runService runs `run` under the service manager when it started us, and as it is otherwise.
func runService(run func() error) error {
	inService, err := svc.IsWindowsService()
	if err != nil || !inService {
		return run()
	}
	h := &handler{run: run}
	if err := svc.Run(service.Name, h); err != nil {
		return err
	}
	return h.err
}

type handler struct {
	run func() error
	err error
}

func (h *handler) Execute(_ []string, req <-chan svc.ChangeRequest, status chan<- svc.Status) (bool, uint32) {
	status <- svc.Status{State: svc.StartPending}
	done := make(chan error, 1)
	go func() { done <- h.run() }()
	status <- svc.Status{State: svc.Running, Accepts: svc.AcceptStop | svc.AcceptShutdown}
	for {
		select {
		case err := <-done:
			h.err = err
			switch {
			case errors.Is(err, agent.ErrRemoved):
				// A stop we report, with our own exit code: not a crash, so no restart.
				return true, service.ExitRemoved
			case err != nil && serviceCtx.Err() == nil:
				// Like systemd's Restart=on-failure: end without reporting a stop, which the
				// service manager treats as a crash and restarts after its delay.
				fmt.Fprintln(os.Stderr, "ligax-node:", err)
				os.Exit(1)
			}
			return false, 0
		case c := <-req:
			switch c.Cmd {
			case svc.Interrogate:
				status <- c.CurrentStatus
			case svc.Stop, svc.Shutdown:
				// Packs get their 30 s to stop (engine/SPEC.md); the hint says so.
				status <- svc.Status{State: svc.StopPending, WaitHint: 35_000}
				stopService()
			}
		}
	}
}
