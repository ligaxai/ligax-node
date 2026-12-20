package runs

import (
	"errors"
	"fmt"
	"os"
	"path/filepath"
	"strconv"
)

// sandboxExec applies a sandbox profile to a command, then runs it in the same process (sandbox_init and
// exec), so the pid pack-exec recorded stays the pack's.
const sandboxExec = "/usr/bin/sandbox-exec"

// packProfile is what a native pack may do on a Mac. Later rules win. Everything is allowed but:
//   - any network, which a trainer never needs (R5.5: the program brings the data in);
//   - every system service (mach-lookup) but the Metal shader compiler, which MLX and llama.cpp need on a GPU.
//     Services run outside the sandbox, so one that makes requests is a way out: review showed a background
//     download (nsurlsessiond) and name lookups (mDNSResponder) carrying data off the machine. Denying all and
//     allowing one closes the ones nobody has found yet too;
//   - starting anything outside the sandbox: LaunchServices (`open`) and Apple events start a program through
//     launchd, not as the pack's child, so it would run with the person's full rights (seen in review: an app
//     written to the temp folder and opened read the machine's key);
//   - writing anywhere but the temp folder, the standard streams and the run's output folder;
//   - reading the person's home folder or the program's state folder (the machine's key, its trusted order
//     key, other runs) beyond the pack and the run's own folders.
//
// The folders come in as parameters, never pasted into the profile.
const packProfile = `(version 1)
(allow default)
(deny network*)
(deny mach-lookup)
(allow mach-lookup (global-name "com.apple.MTLCompilerService"))
(deny lsopen)
(deny appleevent-send)
(deny process-exec (literal "/usr/bin/open") (literal "/usr/bin/osascript") (literal "/bin/launchctl")
  (literal "/usr/bin/launchctl"))
(deny file-write* (subpath "/"))
(allow file-write* (literal "/dev/null") (literal "/dev/zero") (literal "/dev/tty") (literal "/dev/dtracehelper")
  (literal "/dev/stdout") (literal "/dev/stderr") (regex #"^/dev/fd/[0-9]+$")
  (subpath (param "TMP")))
(deny file-read* file-write* (subpath (param "HOME")))
(deny file-read* file-write* (subpath (param "STATE")))
`

// confine runs cmd inside the pack sandbox, which may read the folders in reads and read and write those in
// writes (their contents: a write folder itself cannot be moved or replaced, so the program never reads
// through a link put in its place). A serving pack may take connections on serving.Port, on the socket
// pack-exec opened for it, and bind and connect to the Unix socket sock, nothing else: it binds no TCP port
// at all, since the sandbox can pin a port but not its address. A Mac without sandbox-exec runs no pack: it is
// never started unconfined.
func confine(packs string, reads, writes []string, serving Serving, sock string, cmd []string) ([]string, error) {
	if fi, err := os.Stat(sandboxExec); err != nil || !fi.Mode().IsRegular() {
		return nil, errors.New("this Mac has no " + sandboxExec + ": a pack never runs without its sandbox")
	}
	// The sandbox matches real paths: /var is /private/var, and a link would otherwise slip past a rule.
	real := func(p string) (string, error) {
		r, err := filepath.EvalSymlinks(p)
		if err != nil {
			return "", fmt.Errorf("the pack's folder %s: %w", p, err)
		}
		return r, nil
	}
	state, err := real(filepath.Dir(packs))
	if err != nil {
		return nil, err
	}
	tmp, err := real(os.TempDir())
	if err != nil {
		return nil, err
	}
	home, err := os.UserHomeDir()
	if err == nil {
		home, err = real(home)
	}
	if err != nil {
		return nil, errors.New("the home folder cannot be found, so it cannot be closed to the pack")
	}
	profile := packProfile
	args := []string{sandboxExec, "-D", "STATE=" + state, "-D", "TMP=" + tmp, "-D", "HOME=" + home}
	if serving.Port != 0 {
		// network-inbound alone would also allow a bind, on any address: denied after it.
		args = append(args, "-D", "FRONT=localhost:"+strconv.Itoa(serving.Port))
		profile += `(allow network-inbound (local tcp (param "FRONT")))` + "\n" + "(deny network-bind)\n"
	}
	if sock != "" {
		args = append(args, "-D", "SOCK="+sock)
		profile += `(allow network-bind network-inbound (local unix-socket (path-literal (param "SOCK"))))` + "\n"
		profile += `(allow network-outbound (remote unix-socket (path-literal (param "SOCK"))))` + "\n"
	}
	// The folders above each allowed one may be looked up, never listed or read: a pack resolving its own path
	// (a shell's `cd`, Python finding its prefix) stats every parent, and the state folder above the packs is
	// closed to it. `literal`, so only each folder's own stat shows (its size, link count and times, which hint
	// at how many entries it has and when they changed); its entries are never listed, read or stat'd.
	above := map[string]bool{}
	n := 0
	for _, list := range [][]string{reads, writes} {
		for _, p := range list {
			r, err := real(p)
			if err != nil {
				return nil, err
			}
			for d := filepath.Dir(r); d != "/" && d != "." && !above[d]; d = filepath.Dir(d) {
				above[d] = true
				key := "U" + strconv.Itoa(n)
				n++
				args = append(args, "-D", key+"="+d)
				profile += `(allow file-read-metadata (literal (param "` + key + `")))` + "\n"
			}
		}
	}
	for i, list := range [][]string{reads, writes} {
		rule := "(allow file-read*"
		if i == 1 {
			rule = "(allow file-read* file-write*"
		}
		for j, p := range list {
			r, err := real(p)
			if err != nil {
				return nil, err
			}
			key := "F" + strconv.Itoa(i) + "_" + strconv.Itoa(j)
			args = append(args, "-D", key+"="+r)
			profile += rule + ` (subpath (param "` + key + `")))` + "\n"
			if i == 1 {
				profile += `(deny file-write* (literal (param "` + key + `")))` + "\n"
			}
		}
	}
	return append(append(args, "-p", profile), cmd...), nil
}
