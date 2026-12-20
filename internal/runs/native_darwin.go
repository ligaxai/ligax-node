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
//   - any network, which a trainer never needs (R5.5: the program brings the data in), and name lookups,
//     which would carry data out as DNS queries;
//   - starting anything outside the sandbox: LaunchServices (`open`) and Apple events start a program through
//     launchd, not as the pack's child, so it would run with the person's full rights (seen in review: an app
//     written to the temp folder and opened read the machine's key);
//   - writing anywhere but the temp folder, the pack's own output and standard streams, and the run's output
//     folder;
//   - reading the person's home folder or the program's state folder (the machine's key, its trusted order
//     key, other runs) beyond the pack and the run's own folders.
//
// The folders come in as parameters, never pasted into the profile.
const packProfile = `(version 1)
(allow default)
(deny network*)
(deny mach-lookup (global-name "com.apple.dnssd.service") (global-name "com.apple.mDNSResponder"))
(deny lsopen)
(deny appleevent-send)
(deny process-exec (literal "/usr/bin/open") (literal "/usr/bin/osascript") (literal "/usr/bin/launchctl"))
(deny file-write* (subpath "/"))
(allow file-write* (literal "/dev/null") (literal "/dev/zero") (literal "/dev/tty") (literal "/dev/dtracehelper")
  (literal "/dev/stdout") (literal "/dev/stderr") (regex #"^/dev/fd/[0-9]+$")
  (subpath (param "TMP")))
(deny file-read* file-write* (subpath (param "HOME")))
(deny file-read* file-write* (subpath (param "STATE")))
`

// confine runs cmd inside the pack sandbox, which may read the folders in reads and read and write those in
// writes (their contents: a write folder itself cannot be moved or replaced, so the program never reads
// through a link put in its place). A Mac without sandbox-exec runs no pack: it is never started unconfined.
func confine(packs string, reads, writes []string, cmd []string) ([]string, error) {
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
