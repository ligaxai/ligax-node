//go:build darwin || windows

package runs

import (
	"context"
	"net"
	"os"
	"os/exec"
	"runtime"
	"strconv"
	"strings"
	"testing"
	"time"
)

func listenOn(t *testing.T, addr string) int {
	t.Helper()
	ln, err := net.Listen("tcp", addr)
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { ln.Close() })
	return ln.Addr().(*net.TCPAddr).Port
}

// Against the machine's real sockets: this test's own process plays the pack.
func TestTheListeningCheckReadsTheMachinesSockets(t *testing.T) {
	front := listenOn(t, "127.0.0.1:0")
	if err := CheckListening(os.Getpid(), Ports{Front: front}); err != nil {
		t.Fatal(err)
	}
	wild := listenOn(t, "0.0.0.0:0")
	if err := CheckListening(os.Getpid(), Ports{Front: front, Inner: wild}); err == nil ||
		!strings.Contains(err.Error(), "not only on 127.0.0.1") {
		t.Fatalf("a listener on every address passed: %v", err)
	}
	// A port nobody listens on fails it.
	ln, _ := net.Listen("tcp", "127.0.0.1:0")
	gone := ln.Addr().(*net.TCPAddr).Port
	ln.Close()
	if err := CheckListening(os.Getpid(), Ports{Front: gone}); err == nil || !strings.Contains(err.Error(), "nothing listens") {
		t.Fatalf("an empty port passed: %v", err)
	}
	// A process that is not this one's ancestor does not own this test's port.
	sleeper := exec.Command("sleep", "30")
	if runtime.GOOS == "windows" {
		sleeper = exec.Command("ping", "-n", "30", "127.0.0.1")
	}
	if err := sleeper.Start(); err != nil {
		t.Fatal(err)
	}
	defer func() { sleeper.Process.Kill(); sleeper.Wait() }()
	if err := CheckListening(sleeper.Process.Pid, Ports{Front: front}); err == nil ||
		!strings.Contains(err.Error(), "not the pack's") {
		t.Fatalf("a port held by another process passed: %v", err)
	}
}

// The watch keeps checking while the pack serves, and says so once when a listener opens on every address.
func TestTheWatchCatchesAListenerOpenedLater(t *testing.T) {
	front := listenOn(t, "127.0.0.1:0")
	ln, _ := net.Listen("tcp", "127.0.0.1:0")
	inner := ln.Addr().(*net.TCPAddr).Port
	ln.Close()
	listenOn(t, "127.0.0.1:"+strconv.Itoa(inner))
	ctx, cancel := context.WithCancel(context.Background())
	defer cancel()
	bad := make(chan error, 2)
	go WatchListening(ctx, os.Getpid(), Ports{Front: front, Inner: inner}, 50*time.Millisecond, func(err error) { bad <- err })
	select {
	case err := <-bad:
		t.Fatalf("a good pack was ended: %v", err)
	case <-time.After(300 * time.Millisecond):
	}
	listenOn(t, "0.0.0.0:"+strconv.Itoa(front)) // as a pack would, after its first check
	select {
	case err := <-bad:
		if !strings.Contains(err.Error(), "not only on 127.0.0.1") {
			t.Fatal(err)
		}
	case <-time.After(5 * time.Second):
		t.Fatal("the watch missed a listener on every address")
	}
}
