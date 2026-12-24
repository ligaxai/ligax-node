// ligax-node lets this machine train and serve models for LigaX. Set-up asks for one thing, the join
// code; everything else is detected or comes from LigaX (R1.6).
package main

import (
	"bufio"
	"context"
	"crypto/ed25519"
	"errors"
	"flag"
	"fmt"
	"io"
	"log/slog"
	"net/http"
	"os"
	"os/exec"
	"os/signal"
	"os/user"
	"path/filepath"
	"regexp"
	"runtime"
	"sort"
	"strings"
	"sync"
	"syscall"
	"time"

	"github.com/ligaxai/ligax-node/internal/agent"
	"github.com/ligaxai/ligax-node/internal/boxlock"
	"github.com/ligaxai/ligax-node/internal/check"
	"github.com/ligaxai/ligax-node/internal/guard"
	"github.com/ligaxai/ligax-node/internal/host"
	"github.com/ligaxai/ligax-node/internal/policy"
	"github.com/ligaxai/ligax-node/internal/relay"
	"github.com/ligaxai/ligax-node/internal/release"
	"github.com/ligaxai/ligax-node/internal/runs"
	"github.com/ligaxai/ligax-node/internal/service"
	"github.com/ligaxai/ligax-node/internal/state"
	"github.com/ligaxai/ligax-node/internal/update"
	"github.com/ligaxai/ligax-node/internal/wedge"
	"github.com/ligaxai/ligax-node/protocol"
)

// Set by release builds: -ldflags "-X main.version=… -X main.defaultWedge=https://…
// -X main.defaultStorage=host/bucket,… -X main.defaultOrderKey=<base64url> -X main.defaultPacks=engine=image,…"
// A release build also sets release.go's releaseKeys, releaseAddress and packRegistry; it then takes its packs
// and storage from the signed release list (docs/release-list.md), and defaultStorage and defaultPacks stay empty.
// It may also set poolRegistry, and then asks for the pool list too (docs/release-list.md, "The pool list").
//
// The order key is the public half of the key only LigaX's signer holds. It comes with the program, never
// from Wedge's join answer: a taken-over Wedge could otherwise hand a joining machine its own key and sign
// orders itself, and the match code, which covers the machine's key only, would not show it.
var (
	version         = "dev"
	defaultWedge    = ""
	defaultStorage  = ""
	defaultOrderKey = ""
	defaultPacks    = ""
)

const usage = `ligax-node lets this machine train and serve models for LigaX.

  ligax-node join <code>   join LigaX with a code from the LigaX screen, and start
  ligax-node check         what stands in the way, one line per problem with its fix
  ligax-node status        whether this machine is waiting, online or offline
  ligax-node pause         stop taking new work here (running work finishes)
  ligax-node resume        take work again
  ligax-node logs          the program's recent log
  ligax-node leave         stop, and delete this machine's key
  ligax-node uninstall     leave, and remove the service and the program's folder
  ligax-node version
`

func main() {
	if len(os.Args) < 2 {
		fmt.Fprint(os.Stderr, usage)
		os.Exit(2)
	}
	cmd, args := os.Args[1], os.Args[2:]
	var err error
	switch cmd {
	case "pack-exec":
		// Not for people: how a Mac's packs start (runs.PackExec). On success it never returns.
		err = runs.PackExec(args)
	case "join":
		err = join(args)
	case "run":
		// The installed program first starts the newer build an update left, if there is one (M8); it
		// returns when this build should run itself.
		launch()
		err = runService(run)
		if errors.Is(err, errSwitch) {
			// The run has stopped as on SIGTERM: the installed program now starts the new build, or the
			// one this build goes back to.
			dir, _ := state.Dir()
			err = update.ExecLauncher(selfPath(), switchTo, dir, version, os.Geteuid() == 0, os.Args, os.Environ())
		}
	case "check":
		err = checkCmd(args)
	case "status":
		err = status()
	case "pause", "resume":
		err = pause(cmd == "pause")
	case "logs":
		err = logs()
	case "leave":
		err = leave(false)
	case "uninstall":
		err = leave(true)
	case "version", "--version":
		// The first line is all an update's own check of a new build reads: keep it this shape.
		fmt.Println("ligax-node", version)
		if r := runningVersion(); r != "" {
			fmt.Printf("installed %s, running %s (updated by LigaX)\n", version, r)
		}
	case "help", "-h", "--help":
		fmt.Print(usage)
	default:
		fmt.Fprintf(os.Stderr, "ligax-node: %q is not a command\n\n%s", cmd, usage)
		os.Exit(2)
	}
	if errors.Is(err, agent.ErrRemoved) {
		service.Removed()
		os.Exit(service.ExitRemoved)
	}
	if err != nil {
		fmt.Fprintln(os.Stderr, "ligax-node:", err)
		os.Exit(1)
	}
}

// open finds the program's folder for `cmd`. A machine joined with sudo keeps its state where only
// root can write; run as anyone else, a command would act on an empty folder of its own and say it
// worked, so it is refused with the way to run it.
func open(cmd string) (*state.Store, error) {
	dir, err := state.Dir()
	if err != nil {
		return nil, err
	}
	if runtime.GOOS == "linux" && os.Geteuid() != 0 && os.Getenv("LIGAX_NODE_STATE") == "" {
		_, mine := os.Stat(filepath.Join(dir, "machine.json"))
		_, root := os.Stat(filepath.Join(service.SystemState, "machine.json"))
		_, unit := os.Stat(service.SystemUnit)
		if mine != nil && (root == nil || unit == nil) {
			return nil, fmt.Errorf("this machine's service runs as root: run `sudo ligax-node %s`", cmd)
		}
	}
	return state.Open(dir)
}

func join(args []string) error {
	fs := flag.NewFlagSet("join", flag.ContinueOnError)
	base := fs.String("wedge", defaultWedge, "LigaX's address (for testing)")
	name := fs.String("name", "", "the name LigaX shows (default: the host name)")
	noService := fs.Bool("no-service", false, "do not install a service; start `ligax-node run` yourself")
	storage := fs.String("storage", defaultStorage, "buckets order links may point into, host/bucket,… (for testing)")
	orderKey := fs.String("order-key", defaultOrderKey, "LigaX's order key, base64url (for testing)")
	packList := fs.String("packs", defaultPacks, "packs by digest, engine=image,… (engine=archive@sha256:… on a Mac or Windows; for testing)")
	code, rest := "", args
	if len(rest) > 0 && !strings.HasPrefix(rest[0], "-") {
		code, rest = rest[0], rest[1:]
	}
	if err := fs.Parse(rest); err != nil {
		return err
	}
	if code == "" && fs.NArg() == 1 {
		code = fs.Arg(0)
	}
	if code == "" {
		// Asked for, not taken from the command line, when not given: it stays out of shell history.
		fmt.Print("Join code: ")
		line, _ := bufio.NewReader(os.Stdin).ReadString('\n')
		code = strings.TrimSpace(line)
	}
	if code == "" || *base == "" {
		return errors.New("usage: ligax-node join <code> (and --wedge <address> on a build without one)")
	}
	if usesReleaseList() && (*storage != "" || *packList != "") {
		// A release build takes both from LigaX's signed release list, never from a flag.
		return errors.New("this build takes its packs and storage from LigaX's signed release list: --packs and --storage are for test builds")
	}
	if usesReleaseList() && (*base != defaultWedge || *orderKey != defaultOrderKey) {
		// Nor its Wedge and order key: a command someone was talked into running must not point LigaX's
		// own signed program at another service and another key (security review 2026-12-21).
		return errors.New("this build talks only to the LigaX it was built for: --wedge and --order-key are for test builds")
	}
	buckets, err := parseStorage(*storage)
	if err != nil {
		return err
	}
	pinned, err := parseOrderKey(*orderKey)
	if err != nil {
		return err
	}
	packs, err := parsePacks(*packList)
	if err != nil {
		return err
	}
	store, err := open("join")
	if err != nil {
		return err
	}
	if _, err := store.Machine(); err == nil {
		return errors.New("this machine has joined already; run `ligax-node leave` first to join again")
	}
	client, err := wedge.New(*base, version)
	if err != nil {
		return err
	}
	// One signal context from here to the end: Ctrl-C, a closed terminal (SIGHUP) or a stop during the
	// join request or the wait ends this function normally, so what the join made is cleaned up.
	sig, stopSig := signal.NotifyContext(context.Background(), os.Interrupt, syscall.SIGTERM, syscall.SIGHUP)
	defer stopSig()
	ctx, cancel := context.WithTimeout(sig, 2*time.Minute)
	defer cancel()

	// The service is checked before LigaX is asked: a machine whose program could not be kept safely
	// is refused here, never after a person approved it.
	svc, svcErr := service.Default(store.Dir)
	if !*noService && svcErr != nil && !errors.Is(svcErr, service.ErrUnsupported) {
		return svcErr // known now: never join a machine nothing could start
	}
	if !*noService && svcErr == nil {
		if err := svc.Preflight(); err != nil {
			return err
		}
	}

	problems := check.Run(ctx, checkEnv(store.Dir, client.Base))
	for _, p := range problems {
		fmt.Println("-", p)
	}
	if check.Stops(problems) {
		return errors.New("fix the problems above, then join again")
	}

	fresh := !store.HasKey()
	key, err := store.Key()
	if err != nil {
		return err
	}
	joined := false
	defer func() {
		// A join that did not finish leaves no key behind: if Wedge kept it (an answer lost on the
		// way), the next try with a new code and a new key is not refused as already joined.
		if !joined && fresh {
			store.DropKey()
		}
	}()
	if *name == "" {
		*name, _ = os.Hostname()
	}
	pub := key.Public().(ed25519.PublicKey)
	matchNonce, commit, err := newMatch()
	if err != nil {
		return err
	}
	answer, err := client.Join(ctx, protocol.JoinRequest{
		JoinCode: code, PublicKey: protocol.B64.EncodeToString(pub), Name: *name, System: host.System(ctx),
		MatchCommit: commit,
	})
	switch wedge.Code(err) {
	case protocol.CodeJoinCodeInvalid:
		return errors.New("that join code is wrong, used or older than an hour; make a new one on the LigaX screen")
	case protocol.CodeVersionTooOld:
		return errors.New("this version is too old to join; install the latest ligax-node")
	case protocol.CodeAlreadyJoined:
		return errors.New("LigaX already has this machine's key from an earlier try; run `ligax-node leave`, then join with a new code")
	}
	if err != nil {
		return err
	}
	match, err := shownMatch(pub, answer, matchNonce)
	if err != nil {
		return err
	}
	if !sameOrderKey(answer.OrderKey, pinned) {
		return errors.New("LigaX answered with an order key this program does not know; nothing was saved. " +
			"Install ligax-node from LigaX's screen and join again")
	}
	if err := store.SaveMachine(state.Machine{Wedge: client.Base, MachineID: answer.MachineID,
		MatchSalt: answer.MatchSalt, MatchNonce: protocol.B64.EncodeToString(matchNonce), OrderKey: protocol.B64.EncodeToString(pinned), JoinedAt: time.Now().UTC(),
		PollSeconds: answer.PollSeconds, Storage: buckets, Packs: packs}); err != nil {
		return err
	}
	joined = true
	client.RevealMatch(protocol.B64.EncodeToString(matchNonce)) // the salt is in: now it may be revealed
	store.SaveStatus(state.Status{State: "waiting_approval", At: time.Now().UTC(), MatchCode: match})
	fmt.Println("\nJoined. Waiting for approval.")
	showMatch(os.Stdout, match, boldTerminal())

	if *noService || errors.Is(svcErr, service.ErrUnsupported) {
		fmt.Println("\nStart it with: ligax-node run")
		return nil
	}
	if svcErr != nil {
		return svcErr
	}

	// The service is installed only once a person approves: a machine that is rejected, or never
	// approved, is left with nothing of LigaX's on it (see awaitApproval).
	fmt.Println("\nWaiting for approval on the LigaX screen. Nothing is installed until then. Press Ctrl-C to stop.")
	wait, cancelWait := context.WithTimeout(sig, approveWithin)
	defer cancelWait()
	machineID := answer.MachineID
	outcome := awaitApproval(wait, func(ctx context.Context) error {
		_, err := client.Token(ctx, machineID, key)
		return err
	}, pollEvery(answer.PollSeconds), sleepCtx)
	install, err := settle(outcome, func() error { return withdraw(client, machineID, key) }, func() { unjoin(store) })
	if !install {
		return err
	}
	fmt.Println("Approved. This machine is now part of LigaX.")
	if err := svc.Install(); err != nil {
		// Approved, but nothing runs: deleted rather than left with a key no service uses. On Linux and
		// Windows the program ran from the install command's temporary folder, gone by now.
		unjoin(store)
		return fmt.Errorf("approved, but the service could not be installed (%w). "+
			"Remove the machine on the LigaX screen, then run the install command again", err)
	}
	fmt.Println(svc.Note())
	return nil
}

func run() error {
	// A build an update switched to, before its health check: anything that would end it here, before it
	// has talked to Wedge, is a failed update and goes back. Stopping as removed would turn the service off
	// on a machine nobody removed; only a removal Wedge confirms is final.
	dir, _ := state.Dir()
	checking := dir != "" && update.Checking(dir, version, os.Environ())
	fail := func(err error, removed bool) error {
		if checking {
			if l, ok := update.GoBack(dir, version, "it could not start: "+err.Error(), time.Now()); ok {
				fmt.Fprintln(os.Stderr, "ligax-node: this update could not start, going back:", err)
				switchTo = l
				return errSwitch
			}
		}
		fmt.Fprintln(os.Stderr, "ligax-node:", err)
		if removed {
			return agent.ErrRemoved
		}
		return err
	}
	store, err := open("run")
	if err != nil {
		return fail(err, false)
	}
	m, err := store.Machine()
	if errors.Is(err, os.ErrNotExist) {
		// Exits as removed, so a service left enabled after a removal does not restart forever.
		return fail(errors.New("this machine has not joined; run `ligax-node join <code>`"), true)
	}
	if err != nil {
		return fail(err, false)
	}
	key, err := store.LoadKey()
	if err != nil {
		// Nothing a restart can mend: stop as removed, so the service does not loop.
		return fail(err, true)
	}
	st, _ := store.Status()
	client, err := runClient(m, st)
	if err != nil {
		return fail(err, false)
	}
	logFile := &rotating{path: filepath.Join(store.Dir, state.LogFile)}
	defer logFile.Close()
	log := slog.New(slog.NewTextHandler(everyWriter{logFile, os.Stderr}, nil))
	log.Info("started", "version", version, "machine_id", m.MachineID)

	sigCtx, stop := signal.NotifyContext(runContext(), os.Interrupt, syscall.SIGTERM)
	defer stop()
	// An update ends the run the way a stop does, then the program is replaced (errSwitch).
	ctx, restart := context.WithCancel(sigCtx)
	defer restart()
	mgr := &runs.Manager{
		Dir: store.Dir, Storage: m.Storage, Packs: m.Packs, Launcher: runs.NewLauncher(ctx, store.Dir), Wedge: client,
		Token: func(ctx context.Context) (string, error) { return client.Token(ctx, m.MachineID, key) },
		Log:   log, Memory: host.Meminfo, Free: host.DiskFree, ReservePct: guard.DefaultReservePct,
		Limits: func() *protocol.Limits {
			f, err := policy.LoadFile(policy.Path())
			if err != nil {
				return &protocol.Limits{NoTraining: true, NoChat: true} // broken: allow nothing (R1.7)
			}
			l, _ := f.Effective() // no training while the box lock it names cannot be used (D14)
			return l
		},
		// The administrator's reserve, when the policy file keeps more than LigaX's own: read at each use, like the
		// limits; a broken file keeps LigaX's own (and allows no work anyway: Limits above).
		Reserve: func() int {
			f, err := policy.LoadFile(policy.Path())
			if err != nil {
				return 0
			}
			return f.ReservePct
		},
		// Read from the policy file at each take, never from Wedge or the environment (D14).
		TrainLock: &boxlock.Lock{Path: func() (string, error) {
			f, err := policy.LoadFile(policy.Path())
			if err != nil {
				return "", err
			}
			return f.BoxTrainLock, nil
		}},
		Paused:    store.Paused,
		KeepAwake: host.KeepAwake,
		OnMains:   host.OnMains,
		CPULoad:   host.Load,
		Version:   version,
		Hardware: func(ctx context.Context) (string, bool) {
			gpus, ok := host.ReadGPUs(ctx)
			var names []string
			for _, g := range gpus {
				mem := uint64(0)
				if g.MemoryTotal != nil {
					mem = *g.MemoryTotal >> 30 // whole GB (host.GPU holds bytes)
				}
				names = append(names, fmt.Sprintf("%s:%d", g.Name, mem))
			}
			if chip := host.Chip(); chip != "" {
				names = append(names, chip+":0") // a Mac's GPU is its chip, sharing the machine's memory
			}
			sort.Strings(names) // a second GPU changed or added changes the key, whatever its slot
			total := uint64(0)
			if t, _, ok := host.Meminfo(); ok {
				total = t >> 30 // whole GB: free memory moves, the total does not
			}
			return fmt.Sprintf("%s|%d", strings.Join(names, ","), total), ok
		},
	}
	a := &agent.Agent{Store: store, Client: client, Key: key, Machine: *m, Log: log, Out: os.Stdout,
		PolicyPath: policy.Path(), Runs: mgr, OnMains: host.OnMains}
	// The self-test waits for the workspace's word, which reaches the machine in Wedge's heartbeat answer
	// (M7d `may_test`); the agent is made after the manager, so this is set here.
	mgr.MayTest = a.MayTest
	// Chats come down these sockets and go to the model server on its local chat route only (M5c); the
	// sockets also make the machine present and let a removal cut it off (4001 → the next token request is
	// refused as removed).
	rc := &relay.Client{Machine: m.MachineID, Allowed: relay.HostList(relayList()), Log: log,
		Cut: client.Forget, Chat: mgr}
	rc.Start(ctx)
	defer rc.Stop()
	a.Relay = rc
	h, err := newHolder(store.Dir)
	if err != nil {
		return fail(err, false)
	}
	upd := &update.Updater{Dir: store.Dir, Version: version, Target: runtime.GOOS + "-" + runtime.GOARCH,
		GOOS: runtime.GOOS, Busy: mgr.Busy, Packs: mgr.PackRefs, Self: selfPath(), Log: log,
		Restart: func() {
			restart()
			// A run that does not end in a minute is not waited for: exiting with an error has the service
			// manager start the installed program, which starts the right build.
			time.AfterFunc(switchWithin, func() {
				log.Error("the program did not stop to switch in time; exiting")
				os.Exit(1)
			})
		}}
	mgr.Updating = upd.Updating
	if h != nil {
		upd.List, upd.Download = h.List, h.Download
		upd.OnHealthy = func() {
			// The packs kept for going back are no longer needed: prune against the list as it is.
			if l := h.List(); l != nil && h.Took != nil {
				h.Took(l)
			}
		}
		pool, err := newPool(h, mgr.Token, client.PoolRegistryToken)
		if err != nil {
			return fail(err, false)
		}
		chosen := wireRelease(ctx, h, pool, mgr, upd, log)
		a.Packs = chosen.Load
		if err := h.Open(); err != nil {
			log.Warn("the held release list was not used", "error", err.Error())
		}
		hints := make(chan int64, 1)
		go releaseLoop(ctx, h, pool, hints, log)
		a.Release, a.Storage = h, mgr.CurrentStorage
		a.Hint = func(serial int64) {
			select {
			case hints <- serial:
			default:
			}
		}
	}
	upd.Open(ctx)
	a.Update = upd
	mgr.Resume(ctx)
	mgr.ServeResume(ctx) // the model server comes back with what it served (M5-D7)
	go mgr.Send(ctx)
	err = a.Run(ctx)
	// Told to stop, or the agent itself ended (the machine was removed, or it failed): the run saves a
	// checkpoint and waits on disk for the next start. Its context is ended here so Wait cannot hang.
	told := sigCtx.Err() != nil
	stop()
	mgr.StopServing()
	mgr.Wait()
	if told {
		log.Info("stopped")
		return nil
	}
	if upd.Restarting() {
		log.Info("stopped to switch the program")
		switchTo = upd.Launcher()
		return errSwitch
	}
	return err
}

// switchWithin is how long a run has to end once an update asked it to.
const switchWithin = time.Minute

// switchTo is the installed program as update-pending recorded it, for update.ExecLauncher after errSwitch.
var switchTo string

// selfPath is this program's own file, links followed.
func selfPath() string {
	self, err := os.Executable()
	if err != nil {
		return ""
	}
	if real, err := filepath.EvalSymlinks(self); err == nil {
		return real
	}
	return self
}

// runningVersion is the build the installed program starts instead of itself, "" when it runs itself: for
// `version` and `status`, since a person runs the installed program and would otherwise read its version.
func runningVersion() string {
	dirs := []string{}
	if d, err := state.Dir(); err == nil {
		dirs = append(dirs, d)
	}
	if runtime.GOOS == "linux" && os.Getenv("LIGAX_NODE_STATE") == "" {
		dirs = append(dirs, service.SystemState) // the system service's, read as another user
	}
	for _, d := range dirs {
		if r := update.Running(d, version); r != "" {
			return r
		}
	}
	return ""
}

// errSwitch ends `run` so the program can exec the installed program (update.ExecLauncher) once every
// deferred clean-up has run: the log file closed, the relay sockets shut.
var errSwitch = errors.New("switching the program")

// launch is the installed program's first step (update.Launcher): it execs the newer build program-current
// names, and returns when this build should run itself. Windows has no exec; it never has a newer build.
func launch() {
	if runtime.GOOS == "windows" {
		return
	}
	dir, err := state.Dir()
	if err != nil {
		return
	}
	self := selfPath()
	if self == "" {
		return
	}
	(&update.Launcher{Dir: dir, Version: version, Self: self, Args: os.Args, Env: os.Environ(), GOOS: runtime.GOOS,
		Root: os.Geteuid() == 0, Exec: syscall.Exec, Say: os.Stderr}).Launch()
}

// maxLog keeps one old log beside the current one, so the folder never grows without end.
const maxLog = 10 << 20

// rotating is the log file. Past maxLog it becomes .1 (replacing the older one) and a new file
// starts, checked as it writes, so a service that runs for months stays within two files.
type rotating struct {
	mu   sync.Mutex
	path string
	f    *os.File
	size int64
}

func (r *rotating) Write(b []byte) (int, error) {
	r.mu.Lock()
	defer r.mu.Unlock()
	if r.f != nil && r.size+int64(len(b)) > maxLog {
		r.f.Close()
		r.f = nil
		os.Rename(r.path, r.path+".1")
	}
	if r.f == nil {
		f, err := os.OpenFile(r.path, os.O_WRONLY|os.O_CREATE|os.O_APPEND, 0o600)
		if err != nil {
			return 0, err
		}
		fi, err := f.Stat()
		if err != nil {
			f.Close()
			return 0, err
		}
		r.f, r.size = f, fi.Size()
	}
	n, err := r.f.Write(b)
	r.size += int64(n)
	return n, err
}

func (r *rotating) Close() error {
	r.mu.Lock()
	defer r.mu.Unlock()
	if r.f == nil {
		return nil
	}
	return r.f.Close()
}

func checkEnv(dir, base string) check.Env {
	e := check.Env{GOOS: runtime.GOOS, StateDir: dir, PolicyPath: policy.Path(), LookPath: exec.LookPath,
		Exists: func(p string) bool { _, err := os.Stat(p); return err == nil }}
	if total, _, ok := host.Meminfo(); ok {
		e.Memory = total
	}
	e.DiskFree = host.Read(context.Background(), dir).DiskFree
	e.Driver = host.DriverVersion(context.Background())
	if base != "" {
		e.Reach = func(ctx context.Context) error {
			// Any answer at all, even "not found", proves the address and its certificate.
			req, err := http.NewRequestWithContext(ctx, http.MethodGet, base+"/machines/agent/v1/join", nil)
			if err != nil {
				return err
			}
			res, err := (&http.Client{Timeout: 15 * time.Second}).Do(req)
			if err != nil {
				return err
			}
			res.Body.Close()
			return nil
		}
	}
	return e
}

func checkCmd(args []string) error {
	fs := flag.NewFlagSet("check", flag.ContinueOnError)
	base := fs.String("wedge", defaultWedge, "LigaX's address")
	if err := fs.Parse(args); err != nil {
		return err
	}
	dir, err := state.Dir()
	if err != nil {
		return err
	}
	if *base != "" {
		if _, err := wedge.New(*base, version); err != nil {
			return err
		}
	}
	env := checkEnv(dir, strings.TrimRight(*base, "/"))
	problems := check.Run(context.Background(), env)
	release := releaseCheck(dir)
	for _, line := range release {
		fmt.Println("- Release list:", line)
	}
	if len(problems) == 0 && len(release) == 0 {
		fmt.Println("No problems found.")
		return nil
	}
	for _, p := range problems {
		fmt.Println("-", p)
	}
	offerInstall(check.Needs(env))
	if check.Stops(problems) {
		return errors.New("this machine cannot join until the problems above are fixed")
	}
	return nil
}

// offerInstall offers what `check` can install (R1.8): it prints the exact commands, asks, and runs them as
// root only on a yes typed at a terminal. Not at a terminal, it only prints them.
func offerInstall(n check.Need) {
	if !n.Any() {
		return
	}
	if !n.Docker && otherDocker() {
		fmt.Println("\nThis machine's docker is a snap or podman, which these steps cannot set up for NVIDIA's toolkit. Follow", check.Guides)
		return
	}
	f, err := os.Open("/etc/os-release")
	if err != nil {
		fmt.Println("\nTo install them, follow", check.Guides)
		return
	}
	osr := check.OSRelease(f)
	f.Close()
	who := ""
	if u, err := user.Current(); err == nil {
		who = u.Username
	}
	script, err := check.Script(n, osr, who)
	manual := "" // an unusual directory name: the group change is left to the person, by hand
	if errors.Is(err, check.ErrUserName) {
		manual = "sudo usermod -aG docker '" + strings.ReplaceAll(who, "'", `'\''`) + "'"
		who = ""
		script, err = check.Script(n, osr, who)
	}
	if err != nil {
		fmt.Println("\nThis program has no install steps for this Linux. Follow", check.Guides)
		return
	}
	group := n.Docker && who != "" && who != "root"
	fmt.Println("\nThese commands would install them (as root):")
	for _, l := range strings.Split(strings.TrimRight(script, "\n"), "\n") {
		fmt.Println("    " + l)
	}
	if manual != "" {
		fmt.Println("Then add this user to the docker group yourself:\n    " + manual)
	}
	if !check.IsTerminal(os.Stdin) {
		fmt.Println("Run `ligax-node check` in a terminal to be asked, or run them yourself.")
		return
	}
	asRoot := os.Geteuid() == 0
	if !check.Ask(os.Stdin, os.Stdout, check.Question(n, runningContainers(n), asRoot, group)) {
		fmt.Println("Nothing was installed.")
		return
	}
	cmd := exec.Command("sh", "-c", script)
	if !asRoot {
		cmd = exec.Command("sudo", "sh", "-c", script)
	}
	cmd.Stdin, cmd.Stdout, cmd.Stderr = os.Stdin, os.Stdout, os.Stderr
	if err := cmd.Run(); err != nil {
		fmt.Println("The install did not finish:", err.Error()+". Nothing else was changed by this program; the output above says where it stopped.")
		return
	}
	switch {
	case manual != "":
		fmt.Println("Installed. Add this user to the docker group (" + manual + "), log out and in again, then run `ligax-node check` again.")
	case group:
		fmt.Println("Installed. Log out and in again so the docker group applies, then run `ligax-node check` again.")
	default:
		fmt.Println("Installed. Run `ligax-node check` again.")
	}
}

// runningContainers is how many containers run now, 0 when Docker is not installed, -1 when it does not
// answer within a few seconds or this user may not ask it: the question then still says Docker restarts.
func runningContainers(n check.Need) int {
	if n.Docker {
		return 0
	}
	ctx, cancel := context.WithTimeout(context.Background(), 5*time.Second)
	defer cancel()
	out, err := exec.CommandContext(ctx, "docker", "ps", "-q").Output()
	if err != nil {
		return -1
	}
	return len(strings.Fields(string(out)))
}

// otherDocker says whether the installed docker is a snap or podman's (check.OtherDocker).
func otherDocker() bool {
	p, err := exec.LookPath("docker")
	if err != nil {
		return false
	}
	real, err := filepath.EvalSymlinks(p)
	if err != nil {
		real = p
	}
	ctx, cancel := context.WithTimeout(context.Background(), 5*time.Second)
	defer cancel()
	out, _ := exec.CommandContext(ctx, "docker", "--version").Output()
	return check.OtherDocker(p, real, string(out))
}

func status() error {
	store, err := open("status")
	if err != nil {
		return err
	}
	m, err := store.Machine()
	if errors.Is(err, os.ErrNotExist) {
		if st, err := store.Status(); err == nil && st.State == "removed" {
			fmt.Println("Removed from LigaX, and this machine's key was deleted. Join again with a new code to add it back.")
			return nil
		}
		fmt.Println("Not joined. Run `ligax-node join <code>`.")
		return nil
	}
	if err != nil {
		return err
	}
	st, err := store.Status()
	if err != nil {
		st = &state.Status{State: "not started"}
	}
	words := map[string]string{"waiting_approval": "Waiting for approval", "online": "Online",
		"offline": "Offline: LigaX cannot be reached", "removed": "Removed from LigaX"}
	say := words[st.State]
	if say == "" {
		say = "Not started: run `ligax-node run`, or join again to install the service"
	}
	fmt.Println(say)
	if st.MatchCode != "" {
		fmt.Println("Match code:", st.MatchCode)
	}
	fmt.Println("Machine:", m.MachineID)
	if r := update.Running(store.Dir, version); r != "" {
		fmt.Printf("Program: installed %s, running %s (updated by LigaX)\n", version, r)
	}
	if !st.LastBeatAt.IsZero() {
		fmt.Println("Last heard by LigaX:", st.LastBeatAt.Local().Format(time.RFC1123))
	}
	if st.LastError != "" {
		fmt.Println("Last problem:", st.LastError)
	}
	if store.Paused() {
		fmt.Println("Paused on this machine: no new work is taken. `ligax-node resume` takes work again.")
	}
	if f, err := policy.LoadFile(policy.Path()); err != nil {
		fmt.Println("Policy file:", err, "— LigaX is allowed nothing until it is fixed.")
	} else if lim, problem := f.Effective(); lim != nil || f.BoxTrainLock != "" {
		switch {
		case problem != "":
			fmt.Println("Box training lock:", problem, "— LigaX trains nothing here until it is fixed.")
		case f.BoxTrainLock != "":
			fmt.Println("Box training lock: on — this program trains only while no other LigaX program here does.")
		}
		if lim == nil {
			return nil
		}
		fmt.Printf("Limited by this machine's policy: no training %t, no chat %t", lim.NoTraining, lim.NoChat)
		if lim.MemoryCap > 0 {
			fmt.Printf(", memory cap %.1f GiB", float64(lim.MemoryCap)/(1<<30))
		}
		fmt.Println()
	}
	return nil
}

func pause(on bool) error {
	cmd := "resume"
	if on {
		cmd = "pause"
	}
	store, err := open(cmd)
	if err != nil {
		return err
	}
	if _, err := store.Machine(); err != nil {
		return errors.New("this machine has not joined, so there is nothing to " + cmd)
	}
	if err := store.SetPaused(on); err != nil {
		return err
	}
	if on {
		fmt.Println("Paused. Work already running finishes; no new work is taken. LigaX shows this machine as paused.")
	} else {
		fmt.Println("Resumed. This machine takes work again.")
	}
	return nil
}

func logs() error {
	store, err := open("logs")
	if err != nil {
		return err
	}
	f, err := os.Open(filepath.Join(store.Dir, state.LogFile))
	if errors.Is(err, os.ErrNotExist) {
		fmt.Println("No log yet.")
		return nil
	}
	if err != nil {
		return err
	}
	defer f.Close()
	// The last 200 lines; the file is at most maxLog.
	var lines []string
	sc := bufio.NewScanner(f)
	sc.Buffer(make([]byte, 64<<10), 1<<20)
	for sc.Scan() {
		if lines = append(lines, sc.Text()); len(lines) > 200 {
			lines = lines[1:]
		}
	}
	fmt.Println(strings.Join(lines, "\n"))
	return sc.Err()
}

// leftWords is what `leave` says once the key is gone. A machine LigaX removed already (its last status
// says so) is not on any screen to remove (live pass, 2026-12-22); any other is shown offline until a
// manager removes it.
func leftWords(st *state.Status) string {
	if st != nil && st.State == "removed" {
		return "Left. LigaX had already removed this machine, and its key is deleted."
	}
	return "Left. This machine's key is deleted; LigaX shows it offline until someone removes it there."
}

func leave(uninstall bool) error {
	cmd := "leave"
	if uninstall {
		cmd = "uninstall"
	}
	store, err := open(cmd)
	if err != nil {
		return err
	}
	if svc, err := service.Default(store.Dir); err == nil {
		if err := svc.Uninstall(); err != nil {
			return err
		}
	} else if !errors.Is(err, service.ErrUnsupported) {
		return err
	}
	// Read before Forget deletes it: a machine LigaX already removed is not left waiting there.
	st, _ := store.Status()
	if err := store.Forget(); err != nil {
		return err
	}
	runs.ForgetFiles(store.Dir, uninstall) // the service is stopped: no run is using them
	fmt.Println(leftWords(st))
	if !uninstall {
		return nil
	}
	if err := removeOwnFiles(store.Dir); err != nil {
		return err
	}
	exe, _ := os.Executable()
	home, _ := os.UserHomeDir()
	if isInstalledProgram(runtime.GOOS, home, exe) {
		// Where the Mac command put it: nothing else uses it, so it goes too, and nothing is left to find.
		removeInstalledProgram()
		fmt.Println("Uninstalled. The program and its files are deleted.")
		return nil
	}
	fmt.Println("Uninstalled. Delete the program itself:", exe)
	return nil
}

// ownFiles are what this program leaves in its state folder once `leave` has run: its log, and the
// release list it holds. `leave` keeps the list, whose serial is the floor that stops an older list being
// taken; `uninstall` takes the program off, so it goes too. Missing one here made `uninstall` refuse the
// folder as holding "files this program did not make" (live pass, a Mac, 2026-12-21).
// Each package names its own files, so a file one adds later is not missed here.
var ownFiles = append(append([]string{state.LogFile, state.LogFile + ".1"}, release.Files()...), update.Files()...)

// removeOwnFiles deletes ownFiles from dir, then dir itself, which must then be empty: anything else in it
// is not this program's to delete.
func removeOwnFiles(dir string) error {
	if err := update.Forget(dir); err != nil {
		return err
	}
	for _, name := range ownFiles {
		if err := os.Remove(filepath.Join(dir, name)); err != nil && !errors.Is(err, os.ErrNotExist) {
			return err
		}
	}
	if err := os.Remove(dir); err != nil && !errors.Is(err, os.ErrNotExist) {
		return fmt.Errorf("the folder %s still holds files this program did not make: %w", dir, err)
	}
	return nil
}

// parsePacks reads `engine=pack,…`: on Linux each pack an image by digest, on a Mac or Windows a release
// archive by hash (runs.CheckRef), so a machine is never given a pack it cannot run.
func parsePacks(text string) (map[string]string, error) {
	out := map[string]string{}
	for _, item := range strings.Split(text, ",") {
		item = strings.TrimSpace(item)
		if item == "" {
			continue
		}
		name, image, ok := strings.Cut(item, "=")
		if !ok || name == "" {
			return nil, fmt.Errorf("--packs: %q is not engine=image", item)
		}
		if err := runs.CheckRef(image); err != nil {
			return nil, fmt.Errorf("--packs %s: %w", name, err)
		}
		out[name] = image
	}
	return out, nil
}

// parseStorage reads `host/bucket,host/bucket`. An empty list is allowed: every order with a link is
// then refused, which is right for a machine that only serves what is already on it.
func parseStorage(text string) (protocol.Storage, error) {
	var out protocol.Storage
	for _, item := range strings.Split(text, ",") {
		item = strings.TrimSpace(item)
		if item == "" {
			continue
		}
		host, bucket, ok := strings.Cut(item, "/")
		if !ok || !storageHost.MatchString(host) || !bucketName.MatchString(bucket) {
			return nil, fmt.Errorf("--storage: %q is not host/bucket", item)
		}
		out = append(out, protocol.Bucket{Host: host, Name: bucket})
	}
	return out, nil
}

var (
	storageHost = regexp.MustCompile(`^[a-z0-9]([a-z0-9-]*[a-z0-9])?(\.[a-z0-9]([a-z0-9-]*[a-z0-9])?)+$`)
	bucketName  = regexp.MustCompile(`^[a-z0-9][a-z0-9._-]{1,61}[a-z0-9]$`)
)

// parseOrderKey reads the order key this program trusts. A program without one does not join: it would
// have to take Wedge's word for it.
func parseOrderKey(s string) (ed25519.PublicKey, error) {
	if strings.TrimSpace(s) == "" {
		return nil, errors.New("this build has no LigaX order key; install ligax-node from LigaX's screen (or pass --order-key for testing)")
	}
	k, err := protocol.ParsePublicKey(strings.TrimSpace(s))
	if err != nil {
		return nil, fmt.Errorf("--order-key: %w", err)
	}
	return k, nil
}

// sameOrderKey says whether Wedge's answer names the key this program already trusts.
func sameOrderKey(answer string, pinned ed25519.PublicKey) bool {
	k, err := protocol.ParsePublicKey(answer)
	return err == nil && k.Equal(pinned)
}

// everyWriter writes each line to every writer, whatever the others do: io.MultiWriter stops at the
// first that fails, so a full disk would silence journald, and a Windows service (no stderr) the file.
type everyWriter []io.Writer

func (ws everyWriter) Write(b []byte) (int, error) {
	for _, w := range ws {
		_, _ = w.Write(b)
	}
	return len(b), nil
}
