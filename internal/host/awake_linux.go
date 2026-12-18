package host

import (
	"bytes"
	"fmt"
	"os/exec"
	"strings"
	"syscall"
	"time"
)

// hold takes a logind block inhibitor, as systemd-inhibit does, for as long as its child runs. The child reads its
// standard input, which only this program holds: it ends when released, and by itself when this program dies (the
// pipe closes), so a hold is never left behind. Pdeathsig is only a second guard.
//
// What is blocked depends on the machine. A machine with no battery (a desktop, a LigaX box) blocks sleep as well as
// idle: GNOME's idle suspend goes through logind's sleep, not its idle. A person's suspend from the desktop still
// works there; `systemctl suspend` then needs -i. A laptop blocks only idle, so every sleep a person chooses works
// (R3.4a), and closing the lid always sleeps (logind's LidSwitchIgnoreInhibited=yes).
func hold(why string) (func(), error) {
	inhibit, err := exec.LookPath("systemd-inhibit")
	if err != nil {
		return nil, err
	}
	what := "idle:sleep"
	if hasBattery() {
		what = "idle"
	}
	cmd := exec.Command(inhibit, "--what="+what, "--mode=block", "--who=LigaX", "--why="+why, "cat")
	cmd.SysProcAttr = &syscall.SysProcAttr{Pdeathsig: syscall.SIGKILL}
	var stderr bytes.Buffer
	cmd.Stderr = &limited{buf: &stderr, max: 1024}
	in, err := cmd.StdinPipe()
	if err != nil {
		return nil, err
	}
	if err := cmd.Start(); err != nil {
		return nil, err
	}
	done := make(chan struct{})
	go func() { _ = cmd.Wait(); close(done) }()
	// systemd-inhibit that logind refuses (no system bus, polkit says no) exits at once: that is a hold not taken.
	select {
	case <-done:
		return nil, fmt.Errorf("systemd-inhibit: %s", strings.TrimSpace(stderr.String()))
	case <-time.After(inhibitSettle):
	}
	return func() {
		_ = in.Close()
		<-done
	}, nil
}

// inhibitSettle is how long a refused systemd-inhibit takes, at most, to exit.
var inhibitSettle = 500 * time.Millisecond

type limited struct {
	buf *bytes.Buffer
	max int
}

func (l *limited) Write(p []byte) (int, error) {
	if room := l.max - l.buf.Len(); room > 0 {
		l.buf.Write(p[:min(len(p), room)])
	}
	return len(p), nil
}
