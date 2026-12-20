//go:build !windows

package runs

import (
	"errors"
	"fmt"
	"os"
	"path/filepath"
	"strconv"
	"strings"
	"syscall"
)

// killRecorded ends a pack whose pid file a program that was killed left behind: its whole process group,
// and only while that pid still has the start time written (a pid is reused once its process ends). A
// missing or damaged file is nothing to kill; so is any pid under 2, which kill reads as "every process".
func killRecorded(pidFile string) {
	b, err := os.ReadFile(pidFile)
	if err != nil {
		return
	}
	f := strings.Fields(string(b))
	if len(f) != 2 {
		return
	}
	pid, err1 := strconv.Atoi(f[0])
	start, err2 := strconv.ParseInt(f[1], 10, 64)
	if err1 != nil || err2 != nil || pid < 2 || start <= 0 {
		return
	}
	if s, ok := procStart(pid); !ok || s != start {
		return
	}
	if pg, err := syscall.Getpgid(pid); err == nil && pg == pid {
		_ = syscall.Kill(-pid, syscall.SIGKILL) // pack-exec was its group's leader: the group is the pack's
	}
	_ = syscall.Kill(pid, syscall.SIGKILL)
}

// PackExec is the hidden `ligax-node pack-exec <packs folder> <run name> [--read P]… [--write P]… [--serve PORT] [--inner] --
// <command…>` a Mac's packs start through (Native.Exe). It writes its own pid and start time to
// <packs folder>/run-<name>.pid, then becomes the pack, confined on a Mac to the folders named (confine):
// the same process, so the engine's process group, stop line and kill reach the pack as before. It writes
// nowhere but a fresh run-<name>.pid in the program's own packs folder, and a pack whose pid could not be
// written, or that could not be confined, never runs.
func PackExec(args []string) error {
	usage := errors.New("usage: ligax-node pack-exec <packs folder> <run name> [--read P]… [--write P]… " +
		"[--serve PORT] [--inner] -- <command…>")
	if len(args) < 4 {
		return usage
	}
	dir, name := args[0], args[1]
	var reads, writes, cmd []string
	var serving Serving
	for i := 2; i < len(args); i++ {
		switch a := args[i]; {
		case a == "--":
			cmd = args[i+1:]
		case (a == "--read" || a == "--write") && i+1 < len(args) && filepath.IsAbs(args[i+1]):
			if a == "--read" {
				reads = append(reads, args[i+1])
			} else {
				writes = append(writes, args[i+1])
			}
			i++
			continue
		case a == "--serve" && i+1 < len(args):
			n, err := strconv.Atoi(args[i+1])
			if err != nil || n == 0 {
				return usage
			}
			serving.Port = n
			i++
			continue
		case a == "--inner":
			serving.Inner = true
			continue
		default:
			return usage
		}
		break
	}
	if len(cmd) == 0 {
		return usage
	}
	if err := packsFolder(dir); err != nil {
		return err
	}
	if !runName.MatchString(name) {
		return fmt.Errorf("not a run name: %q", name)
	}
	if !filepath.IsAbs(cmd[0]) {
		return errors.New("a pack's command must be a full path")
	}
	if err := serving.check(); err != nil {
		return err
	}
	env := os.Environ()
	var err error
	var front int // the socket pack-exec opens for the pack: the pack binds nothing itself
	if serving.Port != 0 {
		if front, err = listenLoopback(serving.Port); err != nil {
			return err
		}
		env = append(env, "LIGAX_LISTEN_FD="+strconv.Itoa(front))
	}
	var sock string
	if serving.Inner {
		// In the temp folder, which the pack may write, under a short name: a Unix socket's path has a
		// limit of about 100 bytes. Named for this process, so two packs never share one.
		tmp, err := filepath.EvalSymlinks(os.TempDir())
		if err != nil {
			return err
		}
		sock = filepath.Join(tmp, "ligax-"+strconv.Itoa(os.Getpid())+".sock")
		_ = os.Remove(sock)
		env = append(env, "LIGAX_INNER_SOCKET="+sock)
	}
	run, err := confine(dir, reads, writes, serving, sock, cmd)
	if err != nil {
		return err
	}
	start, ok := procStart(os.Getpid())
	if !ok {
		return errors.New("this process's start time cannot be read")
	}
	p := pidPath(dir, name)
	tmp, err := os.CreateTemp(dir, ".run-*.tmp")
	if err != nil {
		return err
	}
	_, err = fmt.Fprintf(tmp, "%d %d\n", os.Getpid(), start)
	if cerr := tmp.Close(); err == nil {
		err = cerr
	}
	if err == nil {
		err = os.Rename(tmp.Name(), p)
	}
	if err != nil {
		_ = os.Remove(tmp.Name())
		return fmt.Errorf("the pack's pid could not be kept: %w", err)
	}
	// The pack starts in its run's output folder (or /), never in a folder its sandbox closes: a library
	// asking for the current folder would fail there.
	wd := "/"
	if len(writes) > 0 {
		wd = writes[0]
	}
	if err = os.Chdir(wd); err == nil {
		err = syscall.Exec(run[0], run, env)
	}
	_ = os.Remove(p)
	return err
}

// packsFolder is where PackExec may write: a real folder named packs (not a link), the program's user's
// own and closed to everyone else, inside the program's state folder (it holds the machine's key).
func packsFolder(dir string) error {
	bad := errors.New("pack-exec writes only in the program's own packs folder")
	if !filepath.IsAbs(dir) || filepath.Base(dir) != "packs" || filepath.Clean(dir) != dir {
		return bad
	}
	fi, err := os.Lstat(dir)
	if err != nil || !fi.IsDir() || fi.Mode().Perm()&0o077 != 0 {
		return bad
	}
	if st, ok := fi.Sys().(*syscall.Stat_t); !ok || int(st.Uid) != os.Geteuid() {
		return bad
	}
	if _, err := os.Lstat(filepath.Join(filepath.Dir(dir), "machine.key")); err != nil {
		return bad
	}
	return nil
}

// listenLoopback opens 127.0.0.1:port to pass to a serving pack: a plain socket, kept open across exec, and
// never handed to this program's own network poller, which owns other descriptors of this process. It is the
// only listening socket a pack on a Mac gets (ServeCommand).
func listenLoopback(port int) (int, error) {
	fd, err := syscall.Socket(syscall.AF_INET, syscall.SOCK_STREAM, 0)
	if err != nil {
		return 0, err
	}
	// As Go's own listeners: a port just let go by an earlier server is still taken until its last
	// connections time out.
	_ = syscall.SetsockoptInt(fd, syscall.SOL_SOCKET, syscall.SO_REUSEADDR, 1)
	if err = syscall.Bind(fd, &syscall.SockaddrInet4{Port: port, Addr: [4]byte{127, 0, 0, 1}}); err == nil {
		err = syscall.Listen(fd, syscall.SOMAXCONN)
	}
	if err != nil {
		syscall.Close(fd)
		return 0, fmt.Errorf("port %d cannot be opened on 127.0.0.1: %w", port, err)
	}
	return fd, nil
}
