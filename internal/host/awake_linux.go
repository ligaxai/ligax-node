package host

import (
	"os/exec"
	"syscall"
)

// hold takes a logind block inhibitor on idle and sleep, as systemd-inhibit does, for as long as its child runs. The
// child reads its standard input, which only this program holds: it ends when released, and by itself when this
// program dies, so a hold is never left behind. logind's lid switch ignores inhibitors by default
// (LidSwitchIgnoreInhibited=yes), so closing a laptop still sleeps it.
func hold(why string) (func(), error) {
	inhibit, err := exec.LookPath("systemd-inhibit")
	if err != nil {
		return nil, err
	}
	cmd := exec.Command(inhibit, "--what=idle:sleep", "--mode=block", "--who=LigaX", "--why="+why, "cat")
	cmd.SysProcAttr = &syscall.SysProcAttr{Pdeathsig: syscall.SIGKILL}
	in, err := cmd.StdinPipe()
	if err != nil {
		return nil, err
	}
	if err := cmd.Start(); err != nil {
		return nil, err
	}
	done := make(chan struct{})
	go func() { _ = cmd.Wait(); close(done) }()
	return func() {
		_ = in.Close()
		<-done
	}, nil
}
