package runs

import (
	"context"
	"fmt"
	"os"
	"time"
)

// listener is one listening TCP socket: its local address (no brackets; "*" or "0.0.0.0" for every address),
// port, and the process holding it.
type listener struct {
	addr string
	port int
	pid  int
}

// CheckListening checks that a serving pack answers on the loopback only: on port there is a listener, and
// every listener there is on 127.0.0.1 (IPv4 loopback only: not every address, not ::1) and held by root, the
// pack's own process (engine.Run.Pid), a process it started, or this program (on Windows the program opens
// the port and hands it down, and the system names the process that opened a socket as its holder). It looks by port, not by the pack's
// processes, so a child that left the pack's process group is still seen; a listener whose parent chain does
// not reach root (another program that took the port first, or a child whose parent has exited) fails it.
// On a Mac and on Windows the pack binds nothing and the port was opened on 127.0.0.1 for it (ServeCommand,
// OpenServePort), so it is a second look; on Windows, with no sandbox (R6a.7), it is what sees a port a pack
// opened anyway. Not
// used on Linux, where a pack serves from a container whose port is published on 127.0.0.1 only.
func CheckListening(root, port int) error { return checkListening(root, os.Getpid(), port) }

func checkListening(root, self, port int) error {
	if port < 1024 || port > 65535 {
		return fmt.Errorf("port %d is not a user port", port)
	}
	ls, err := listeners(port)
	if err != nil {
		return fmt.Errorf("the pack's port cannot be read: %w", err)
	}
	return judge(root, self, port, ls, parentOf)
}

// judge is CheckListening's rule, apart from how listeners and parents are read.
func judge(root, self, port int, ls []listener, parent func(int) (int, bool)) error {
	seen := false
	for _, l := range ls {
		if l.port != port {
			continue
		}
		if l.addr != "127.0.0.1" {
			return fmt.Errorf("port %d is open on %s, not only on 127.0.0.1", l.port, l.addr)
		}
		if l.pid != self && !descends(l.pid, root, parent) {
			return fmt.Errorf("port %d is held by process %d, which is not the pack's", l.port, l.pid)
		}
		seen = true
	}
	if !seen {
		return fmt.Errorf("nothing listens on port %d", port)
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
// Cancel ctx before stopping the pack: a server closes its port as it starts to let answers finish, which the
// watch would take for a failure, and its kill would cut those answers off.
func WatchListening(ctx context.Context, root, port int, every time.Duration, bad func(error)) {
	t := time.NewTicker(every)
	defer t.Stop()
	for {
		select {
		case <-ctx.Done():
			return
		case <-t.C:
			if err := CheckListening(root, port); err != nil {
				if ctx.Err() == nil {
					bad(err)
				}
				return
			}
		}
	}
}
