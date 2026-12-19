package host

import (
	"os"
	"os/exec"
	"strconv"
)

// hold runs caffeinate -i (no idle system sleep; a closed lid still sleeps the Mac) until released, and -w ties it to
// this program, so it ends by itself if this program dies.
func hold(string) (func(), error) {
	cmd := exec.Command("/usr/bin/caffeinate", "-i", "-w", strconv.Itoa(os.Getpid()))
	if err := cmd.Start(); err != nil {
		return nil, err
	}
	done := make(chan struct{})
	go func() { _ = cmd.Wait(); close(done) }()
	return func() {
		_ = cmd.Process.Kill()
		<-done
	}, nil
}
