//go:build !windows

package main

import "context"

// runService runs `run` as it is: on Unix a service is told to stop by a signal.
func runService(run func() error) error { return run() }

func runContext() context.Context { return context.Background() }
