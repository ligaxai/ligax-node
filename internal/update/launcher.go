package update

import (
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
	// Exec replaces this process (syscall.Exec); it returns only when it failed. Tests set it.
	Exec func(path string, argv, env []string) error
	Now  func() time.Time
	Say  io.Writer // what it did, for the service's log (journald, launchd's): the log file is not open yet
}

// Launch starts the build program-current names when it should, and then does not return. It returns when
// this program should run itself: it was launched already, there is no newer build, or the newer build
// failed a check (then it went back, and the next program to talk to Wedge says so).
func (l *Launcher) Launch() {
	if getenv(l.Env, EnvLaunched) == "1" {
		return
	}
	var cur Current
	ok, err := readJSON(filepath.Join(l.Dir, CurrentFile), &cur)
	if !ok {
		return
	}
	p := readPending(l.Dir)
	if err != nil || !version.MatchString(cur.Version) {
		l.back(p, cur.Version, "program-current cannot be read")
		return
	}
	if p != nil && p.To != cur.Version {
		p = nil // an update to another version: not this build's to count or report
	}
	if release.Compare(cur.Version, l.Version) <= 0 {
		// A program as new or newer was installed by hand since: it wins, and the kept build is forgotten.
		// A pending update to it is left for the program that runs to settle (Updater.Open).
		l.say("program-current names %s, not newer than this program (%s): running this one", cur.Version, l.Version)
		_ = remove(filepath.Join(l.Dir, CurrentFile))
		return
	}
	path := ProgramPath(l.Dir, cur.Version)
	if sum, err := fileSHA(path); err != nil || sum != cur.SHA256 {
		l.back(p, cur.Version, "the kept build is missing or changed on disk")
		return
	}
	if p != nil {
		// Counted before it starts, so a build that kills the machine's service before it can write anything
		// still runs out of starts.
		p.Starts++
		if p.Starts > MaxStarts {
			l.back(p, cur.Version, fmt.Sprintf("it started %d times without passing its health check", MaxStarts))
			return
		}
		if err := writeJSON(filepath.Join(l.Dir, PendingFile), p); err != nil {
			// A start that cannot be counted could repeat for ever.
			l.back(p, cur.Version, "its starts could not be counted: "+err.Error())
			return
		}
	}
	env := setenv(setenv(l.Env, EnvLaunched, "1"), EnvLauncher, l.Self)
	argv := append([]string{path}, l.Args[1:]...)
	l.say("starting ligax-node %s", cur.Version)
	if err = l.Exec(path, argv, env); err == nil {
		return // only a stand-in for exec returns: a real one replaced this process
	}
	l.back(p, cur.Version, "it could not be started: "+err.Error())
}

func (l *Launcher) back(p *Pending, to, detail string) {
	l.say("going back to ligax-node %s: %s %s", l.Version, to, detail)
	if err := rollBack(l.Dir, p, to, detail, l.now()); err != nil {
		l.say("going back: %v", err)
	}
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

// ExecLauncher replaces this process with the installed program, same arguments, to switch to a new build or
// go back from one. The launcher is the path the launcher gave a launched build, or this program itself.
// LIGAX_NODE_LAUNCHED is taken out, so the launcher looks at program-current again. Returns only on failure.
func ExecLauncher(self string, args, env []string) error {
	path := self
	if getenv(env, EnvLaunched) == "1" && getenv(env, EnvLauncher) != "" {
		path = getenv(env, EnvLauncher)
	}
	argv := append([]string{path}, args[1:]...)
	return syscall.Exec(path, argv, unsetenv(env, EnvLaunched))
}
