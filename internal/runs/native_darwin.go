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

// packProfile is what a native pack may do on a Mac. Later rules win. Everything is allowed but: any
// network, which a trainer never needs (R5.5: the program brings the data in); writing anywhere but the
// temp folder and the run's output folder; and reading the person's home folder or the program's state
// folder (the machine's key, its trusted order key, other runs) beyond the pack and the run's own folders.
// The folders come in as parameters, never pasted into the profile.
const packProfile = `(version 1)
(allow default)
(deny network*)
(deny file-write* (subpath "/"))
(allow file-write* (literal "/dev/null") (literal "/dev/zero") (literal "/dev/tty") (literal "/dev/dtracehelper")
  (subpath (param "TMP")))
(deny file-read* file-write* (subpath (param "HOME")))
(deny file-read* file-write* (subpath (param "STATE")))
`

// confine runs cmd inside the pack sandbox, which may read the folders in reads and read and write those in
// writes, and, with listen, accept connections on 127.0.0.1. A Mac without sandbox-exec runs no pack: it is never started unconfined.
func confine(packs string, reads, writes []string, listen bool, cmd []string) ([]string, error) {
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
	if listen {
		// A model server listens on the loopback only, for the program; it still reaches nothing itself.
		profile += "(allow network-bind network-inbound (local ip \"localhost:*\"))\n"
	}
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
		}
	}
	return append(append(args, "-p", profile), cmd...), nil
}
