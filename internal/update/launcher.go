package update

import (
	"errors"
	"fmt"
	"io"
	"path/filepath"
	"syscall"
	"time"

	"github.com/ligaxai/ligax-node/internal/release"
)

// Launcher is the installed program's first step in `run`, before it opens anything: start the newer build
// program-current names, or run itself. It never refuses to run: whatever is wrong with the new build, the
// launcher's own build runs, so a failed update can never leave a machine that does not start.
type Launcher struct {
	Dir     string   // the state folder
	Version string   // the launcher's own version
	Self    string   // the launcher's own path: the build it starts execs it to switch or go back
	Args    []string // os.Args; the build started gets the same ones
	Env     []string // os.Environ()
	GOOS    string
	// Root: this program runs as root (euid 0). It then starts only a build only root can change.
	Root bool
	// Exec replaces this process (syscall.Exec); it returns only when it failed. Tests set it.
	Exec func(path string, argv, env []string) error
	// Lstat reads a path's owner and mode for the root check; tests set it.
	Lstat func(path string) (Facts, error)
	Now   func() time.Time
	Say   io.Writer // what it did, for the service's log (journald's; a Mac's goes nowhere): the log file is not open yet
}

// Launch starts the build program-current names when it should, and then does not return. It returns when
// this program should run itself: it was launched already, there is no newer build, or the newer build
// failed a check (then it went back, and the next program to talk to Wedge says so).
func (l *Launcher) Launch() {
	if getenv(l.Env, EnvLaunched) == "1" {
		return
	}
	if l.Root && l.GOOS == "darwin" && getenv(l.Env, "LIGAX_NODE_STATE") == "" {
		// state.Open refuses this too: a Mac's program is the person's own, and root would read their folder.
		return
	}
	// Twice at most: going back may point program-current at the build that ran before, which is then
	// started; a second failure deletes it, and this program runs itself.
	for range 2 {
		if !l.once() {
			return
		}
	}
}

// once is one look at program-current. It returns true when it went back and should look again.
func (l *Launcher) once() bool {
	var cur Current
	ok, err := readJSON(filepath.Join(l.Dir, CurrentFile), &cur)
	if !ok {
		return false
	}
	p := readPending(l.Dir)
	if err != nil || !version.MatchString(cur.Version) {
		return l.back(p, cur.Version, "program-current cannot be read")
	}
	if p != nil && p.To != cur.Version {
		p = nil // an update to another version: not this build's to count or report
	}
	if release.Compare(cur.Version, l.Version) <= 0 {
		// A program as new or newer was installed by hand since: it wins, and the kept build is forgotten.
		// A pending update to it is left for the program that runs to settle (Updater.Open).
		l.say("program-current names %s, not newer than this program (%s): running this one", cur.Version, l.Version)
		_ = remove(filepath.Join(l.Dir, CurrentFile))
		return false
	}
	path := ProgramPath(l.Dir, cur.Version)
	if l.Root {
		lstat := l.Lstat
		if lstat == nil {
			lstat = lstatFacts
		}
		programs := filepath.Join(l.Dir, ProgramsDir)
		if err := rootSafe(lstat, l.Dir, programs, filepath.Dir(path), path); err != nil {
			return l.back(p, cur.Version, "the kept build is not safe to run as root: "+err.Error())
		}
	}
	if sum, err := fileSHA(path); err != nil || sum != cur.SHA256 {
		return l.back(p, cur.Version, "the kept build is missing or changed on disk")
	}
	if p != nil {
		// Counted before it starts, so a build that kills the machine's service before it can write anything
		// still runs out of starts.
		p.Starts++
		if p.Starts > MaxStarts {
			return l.back(p, cur.Version, fmt.Sprintf("it started %d times without passing its health check", MaxStarts))
		}
		if err := writeJSON(filepath.Join(l.Dir, PendingFile), p); err != nil {
			// A start that cannot be counted could repeat for ever.
			return l.back(p, cur.Version, "its starts could not be counted: "+err.Error())
		}
	}
	env := setenv(setenv(l.Env, EnvLaunched, "1"), EnvLauncher, l.Self)
	argv := append([]string{path}, l.Args[1:]...)
	l.say("starting ligax-node %s", cur.Version)
	if err = l.Exec(path, argv, env); err == nil {
		return false // only a stand-in for exec returns: a real one replaced this process
	}
	return l.back(p, cur.Version, "it could not be started: "+err.Error())
}

func (l *Launcher) back(p *Pending, to, detail string) bool {
	l.say("ligax-node %s is not run: %s; going back", to, detail)
	if err := rollBack(l.Dir, p, to, detail, l.now()); err != nil {
		l.say("going back: %v", err)
	}
	return true
}

func (l *Launcher) now() time.Time {
	if l.Now != nil {
		return l.Now()
	}
	return time.Now()
}

func (l *Launcher) say(format string, a ...any) {
	if l.Say != nil {
		fmt.Fprintf(l.Say, "ligax-node: "+format+"\n", a...)
	}
}

// ErrNoLauncher: a launched build going back that cannot trust the launcher it was given. It exits with an
// error instead, so the service manager starts the installed program; a program a person ran by hand stops,
// and they start it again.
var ErrNoLauncher = errors.New("going back needs the installed program, and the one this build was given is not the recorded one or not root's alone; exiting so it is started")

// ExecLauncher replaces this process with the installed program, same arguments, to switch to a new build or
// go back from one. LIGAX_NODE_LAUNCHED is taken out, so the launcher looks at program-current again. dir and
// v (the state folder, this build's version) say whether this is a going back. Returns only on failure.
func ExecLauncher(self, recorded, dir, v string, root bool, args, env []string) error {
	path, err := execTarget(self, recorded, dir, v, root, lstatFacts, env)
	if err != nil {
		return err
	}
	argv := append([]string{path}, args[1:]...)
	return syscall.Exec(path, argv, unsetenv(env, EnvLaunched))
}

// execTarget is the program ExecLauncher execs. A launched build whose launcher is refused (launcherFor)
// execs itself only for a switch forward, where it is the build that ran and starts the new one as the
// launcher would. Going back (program-current gone, or naming an older build than this one), executing itself
// would only run the build that failed again: it returns ErrNoLauncher.
func execTarget(self, recorded, dir, v string, root bool, lstat func(string) (Facts, error), env []string) (string, error) {
	path, refused := launcherFor(self, recorded, root, lstat, env)
	if !refused {
		return path, nil
	}
	var cur Current
	if ok, err := readJSON(filepath.Join(dir, CurrentFile), &cur); ok && err == nil && version.MatchString(cur.Version) &&
		release.Compare(cur.Version, v) > 0 {
		return self, nil // forward: this build, as launcher, starts the newer one program-current names
	}
	return "", ErrNoLauncher
}

// launcherFor is the program to exec, and whether a launched build's launcher was refused. A launched build
// takes the launcher its environment names only when it is the one recorded in update-pending at the switch,
// and, as root, only when root alone can change it and its folder: the environment is otherwise nobody's
// word. A program that was not launched is its own launcher.
func launcherFor(self, recorded string, root bool, lstat func(string) (Facts, error), env []string) (string, bool) {
	named := getenv(env, EnvLauncher)
	if getenv(env, EnvLaunched) != "1" {
		return self, false
	}
	if named == "" || named != recorded {
		return self, true
	}
	if root && rootSafe(lstat, filepath.Dir(named), named) != nil {
		return self, true
	}
	return named, false
}
