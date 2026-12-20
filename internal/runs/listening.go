package runs

import (
	"context"
	"fmt"
	"time"
)

// listener is one listening TCP socket: its local address (no brackets; "*" or "0.0.0.0" for every address),
// port, and the process holding it.
type listener struct {
	addr string
	port int
	pid  int
}

// CheckListening checks that a serving pack listens on the loopback only: on each of ports' non-zero ports
// there is a listener, every listener there is on 127.0.0.1 (IPv4 loopback only: not every address, not
// ::1), and every one is held by root, the pack's own process (engine.Run.Pid), or a process it started.
// It looks by port, not by the pack's processes, so a child that left the pack's process group is still
// seen; a listener whose parent chain does not reach root (another program that took the port first, or a
// child whose parent has exited) fails it. On a Mac this is what holds the pack to 127.0.0.1: the sandbox
// pins the ports but cannot pin the address (native_darwin.go). Not used on Linux, where a pack serves from
// a container whose port is published on 127.0.0.1 only.
func CheckListening(root int, ports Ports) error {
	if err := ports.check(); err != nil {
		return err
	}
	if ports.Front == 0 && ports.Inner == 0 {
		return fmt.Errorf("no port to check")
	}
	ls, err := listeners(ports)
	if err != nil {
		return fmt.Errorf("the pack's ports cannot be read: %w", err)
	}
	return judge(root, ports, ls, parentOf)
}

// judge is CheckListening's rule, apart from how listeners and parents are read.
func judge(root int, ports Ports, ls []listener, parent func(int) (int, bool)) error {
	seen := map[int]bool{}
	for _, l := range ls {
		if l.port != ports.Front && l.port != ports.Inner {
			continue
		}
		if l.addr != "127.0.0.1" {
			return fmt.Errorf("port %d is open on %s, not only on 127.0.0.1", l.port, l.addr)
		}
		if !descends(l.pid, root, parent) {
			return fmt.Errorf("port %d is held by process %d, which is not the pack's", l.port, l.pid)
		}
		seen[l.port] = true
	}
	for _, p := range []int{ports.Front, ports.Inner} {
		if p != 0 && !seen[p] {
			return fmt.Errorf("nothing listens on port %d", p)
		}
	}
	return nil
}

// descends says whether pid is root or was started by it, following parents up to the first process.
func descends(pid, root int, parent func(int) (int, bool)) bool {
	for i := 0; i < 64 && pid > 1; i++ {
		if pid == root {
			return true
		}
		p, ok := parent(pid)
		if !ok || p == pid {
			return false
		}
		pid = p
	}
	return false
}

// WatchListening runs CheckListening every interval until ctx ends, and calls bad once with the first
// failure, then returns: the caller ends the pack (engine.Run.Kill). It does not check at once; the caller
// checks before it trusts the pack (a model is ready only once CheckListening passes) and then starts this.
func WatchListening(ctx context.Context, root int, ports Ports, every time.Duration, bad func(error)) {
	t := time.NewTicker(every)
	defer t.Stop()
	for {
		select {
		case <-ctx.Done():
			return
		case <-t.C:
			if err := CheckListening(root, ports); err != nil {
				if ctx.Err() == nil {
					bad(err)
				}
				return
			}
		}
	}
}
