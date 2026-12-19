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
// GNOME's and KDE's idle suspend goes through logind's sleep, not its idle, so sleep is what keeps a machine awake. It
// is blocked on a machine on mains: a desktop, a LigaX box, a laptop plugged in (where training runs, R3.4a). A person's
// suspend from the desktop still works there; `systemctl suspend` then needs -i. A laptop on battery (or that cannot
// tell) blocks idle only, which a desktop's idle suspend does not honour: it sleeps, and the run goes on when it wakes
// (R3.4a, R1.10). Closing the lid always sleeps (logind's LidSwitchIgnoreInhibited=yes). Mains is read when the hold is
// taken; a laptop unplugged later keeps it until the run ends or the mains-only rule stops it.
func hold(why string) (func(), error) {
	inhibit, err := exec.LookPath("systemd-inhibit")
	if err != nil {
		return nil, err
	}
	what := "idle:sleep"
	if m := OnMains(); m == nil || !*m {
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
		msg := strings.TrimSpace(stderr.String())
		if strings.Contains(msg, "Access denied") {
			// polkit gives a sleep block to a local desktop session or root, not to a program installed for one
			// user (a user service is in no session): say what would let it, not only that it failed.
			return nil, fmt.Errorf("systemd-inhibit: %s: a program installed for one user cannot keep this machine "+
				"awake; install it system-wide (sudo) for that", msg)
		}
		return nil, fmt.Errorf("systemd-inhibit: %s", msg)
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
