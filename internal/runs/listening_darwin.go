package runs

import (
	"bufio"
	"bytes"
	"context"
	"errors"
	"os/exec"
	"strconv"
	"strings"
	"time"

	"golang.org/x/sys/unix"
)

// lsofWait is how long lsof may take; slower is a failure, never a pass.
const lsofWait = time.Second

// listeners asks lsof for the TCP sockets listening on the ports, of every process this user can see (a
// pack runs as the same user). lsof's machine-readable output (-F) is a p line per process, then an n line
// per socket: n127.0.0.1:9412, n*:9412, n[::1]:9412.
func listeners(ports Ports) ([]listener, error) {
	var list []string
	for _, p := range []int{ports.Front, ports.Inner} {
		if p != 0 {
			list = append(list, strconv.Itoa(p))
		}
	}
	ctx, cancel := context.WithTimeout(context.Background(), lsofWait)
	defer cancel()
	cmd := exec.CommandContext(ctx, "/usr/sbin/lsof", "-nP", "-iTCP:"+strings.Join(list, ","), "-sTCP:LISTEN", "-Fpn")
	var out, errb bytes.Buffer
	cmd.Stdout, cmd.Stderr = &out, &errb
	err := cmd.Run()
	if ctx.Err() != nil {
		return nil, errors.New("lsof took too long")
	}
	if err != nil {
		// lsof exits 1 having found nothing, with nothing written; anything else is a failure.
		var ee *exec.ExitError
		if !errors.As(err, &ee) || ee.ExitCode() != 1 || out.Len() != 0 || errb.Len() != 0 {
			return nil, err
		}
		return nil, nil
	}
	return parseLsof(out.Bytes())
}

func parseLsof(b []byte) ([]listener, error) {
	var ls []listener
	pid := 0
	sc := bufio.NewScanner(bytes.NewReader(b))
	for sc.Scan() {
		line := sc.Text()
		if line == "" {
			continue
		}
		switch line[0] {
		case 'p':
			n, err := strconv.Atoi(line[1:])
			if err != nil {
				return nil, errors.New("lsof's output cannot be read")
			}
			pid = n
		case 'n':
			i := strings.LastIndexByte(line, ':')
			if pid == 0 || i < 1 {
				return nil, errors.New("lsof's output cannot be read")
			}
			port, err := strconv.Atoi(line[i+1:])
			if err != nil {
				return nil, errors.New("lsof's output cannot be read")
			}
			addr := strings.TrimSuffix(strings.TrimPrefix(line[1:i], "["), "]")
			ls = append(ls, listener{addr: addr, port: port, pid: pid})
		}
	}
	return ls, sc.Err()
}

// parentOf is a process's parent, from the kernel's own record.
func parentOf(pid int) (int, bool) {
	k, err := unix.SysctlKinfoProc("kern.proc.pid", pid)
	if err != nil || k.Proc.P_pid != int32(pid) {
		return 0, false
	}
	return int(k.Eproc.Ppid), true
}
