package main

import (
	"context"
	"crypto/ed25519"
	"crypto/rand"
	"errors"
	"fmt"
	"io"
	"os"
	"path/filepath"
	"runtime"
	"strings"
	"time"

	"github.com/ligaxai/ligax-node/internal/runs"
	"github.com/ligaxai/ligax-node/internal/state"
	"github.com/ligaxai/ligax-node/internal/wedge"
	"github.com/ligaxai/ligax-node/protocol"
)

// approveWithin is how long `join` waits for a person to approve the machine: Wedge drops a machine
// still waiting after an hour (APPROVE_WITHIN), so waiting longer could only end in a refusal.
const approveWithin = time.Hour

// decision is how the wait for approval ended.
type decision int

const (
	approved    decision = iota
	rejected             // "Not this one" on the LigaX screen, or the machine was removed while waiting
	revealWrong          // Wedge says the nonce does not open this machine's commit: it removed the machine
	stopped              // Ctrl-C, or the program was told to stop
	timedOut             // nobody decided within approveWithin
)

// awaitApproval asks Wedge for a token until it gives one (approved) or refuses the machine for good.
//
// **Nothing is installed before a person approves** (owner, live pass on a Mac 2026-12-21). `join` used to
// install the service straight after joining and leave it to wait. Wedge gave that service nothing before
// approval (INDEX rule 6), but a rejected machine still had a program set to start at every sign-in until
// it heard the answer, and the person at the machine was told "Started" before anyone had said yes.
// A token is the only thing a waiting machine can ask for, so it is also how it hears the decision.
// A lost connection or a server error is not a decision: the wait goes on, so a blip does not throw away
// a join the person is about to approve.
func awaitApproval(ctx context.Context, token func(context.Context) error, every time.Duration,
	sleep func(context.Context, time.Duration) error) decision {
	for {
		err := token(ctx)
		switch wedge.Code(err) {
		case "":
			if err == nil {
				return approved
			}
		case protocol.CodeRejected, protocol.CodeRemoved:
			return rejected
		case protocol.CodeMatchRevealWrong:
			return revealWrong // never retried: the nonce is the one saved at join, and a retry would not change it
		}
		if err := sleep(ctx, every); err != nil {
			if errors.Is(ctx.Err(), context.DeadlineExceeded) {
				return timedOut
			}
			return stopped
		}
	}
}

// settle decides what a wait leaves behind. It says whether to install the service; otherwise the
// sentence join ends with. A refused machine is deleted. One stopped or out of time is withdrawn first,
// while its key exists to sign that, so an approval cannot land on a machine that has gone; if a person
// approved it at that very moment (409 approved), they did say yes, so it is installed. Any other
// answer, or none (a Wedge without the route, no connection), deletes it anyway: Wedge drops a waiting
// machine within the hour.
func settle(outcome decision, withdraw func() error, forget func()) (install bool, err error) {
	switch outcome {
	case approved:
		return true, nil
	case rejected:
		forget()
		return false, errors.New("this machine was not approved on the LigaX screen. Nothing was installed, and the files the join made are deleted")
	case revealWrong:
		forget()
		return false, errors.New("LigaX could not check this machine's match code, so it removed the machine. Nothing was installed, " +
			"and the files the join made are deleted. Make a new command on the LigaX screen to try again")
	}
	if wedge.Code(withdraw()) == protocol.CodeApproved {
		return true, nil
	}
	forget()
	if outcome == timedOut {
		return false, errors.New("nobody approved this machine within an hour. Nothing was installed, and the files the join made are deleted. " +
			"Make a new command on the LigaX screen to try again")
	}
	return false, errors.New("stopped before approval. Nothing was installed, and the files the join made are deleted")
}

// pollEvery is the wait between asks: Wedge's own poll time, kept between 2 and 30 seconds so the
// terminal answers soon after the click and a bad value cannot hammer Wedge or stall the wait.
func pollEvery(seconds int) time.Duration {
	if seconds <= 0 {
		return 5 * time.Second
	}
	return min(max(time.Duration(seconds)*time.Second, 2*time.Second), 30*time.Second)
}

// withdrawWait bounds the withdraw: it runs after Ctrl-C, when the person expects the program to end now.
const withdrawWait = 3 * time.Second

// withdraw takes back a waiting machine's join at Wedge (SPEC "Withdraw"). Its own context, not the
// wait's, which Ctrl-C or the hour has already ended.
func withdraw(client interface {
	Withdraw(context.Context, string, ed25519.PrivateKey) error
}, machineID string, key ed25519.PrivateKey) error {
	ctx, cancel := context.WithTimeout(context.Background(), withdrawWait)
	defer cancel()
	return client.Withdraw(ctx, machineID, key)
}

// sleepCtx waits d, or returns ctx's error as soon as ctx ends.
func sleepCtx(ctx context.Context, d time.Duration) error {
	t := time.NewTimer(d)
	defer t.Stop()
	select {
	case <-ctx.Done():
		return ctx.Err()
	case <-t.C:
		return nil
	}
}

// showMatch prints the match code so it cannot be missed among the other lines: on its own, between two
// rules, and bold where the terminal shows bold (live pass 2026-12-21: the code was hard to find). The LigaX
// screen does not show the code: a manager types it there (owner's decision, 2026-12-22), so only someone who
// can see this terminal can approve this machine.
func showMatch(w io.Writer, code string, bold bool) {
	on, off := "", ""
	if bold {
		on, off = "\x1b[1m", "\x1b[0m"
	}
	rule := strings.Repeat("=", len(code)+18)
	fmt.Fprintf(w, "\n  %s\n    Match code:   %s%s%s\n  %s\n\n", rule, on, code, off, rule)
	fmt.Fprintln(w, "To approve this machine, a manager of the workspace types this code on the LigaX screen.")
	fmt.Fprintln(w, "Nothing is installed until then. Press Ctrl-C to stop, or choose \"Not this one\" there.")
}

// boldTerminal says whether stdout is a terminal that shows bold. Windows PowerShell's console prints the
// escape codes as text unless asked otherwise, so it gets the rules alone; so does output into a file or a
// pipe, and anyone who sets NO_COLOR.
func boldTerminal() bool {
	if runtime.GOOS == "windows" || os.Getenv("NO_COLOR") != "" || os.Getenv("TERM") == "dumb" {
		return false
	}
	info, err := os.Stdout.Stat()
	return err == nil && info.Mode()&os.ModeCharDevice != 0
}

// unjoin deletes everything a join that was not approved left behind: the machine's key and state, any
// files of its own in the state folder, and the program itself where the Mac command put it. Each step is
// local and quick, so it finishes even when Ctrl-C has also stopped the install script around it. Errors
// are not returned: the person is already being told the join ended, and what is left is said instead.
func unjoin(store *state.Store) {
	if err := store.Forget(); err != nil {
		fmt.Fprintln(os.Stderr, "ligax-node: could not delete the machine key:", err)
	}
	runs.ForgetFiles(store.Dir, true)
	_ = removeOwnFiles(store.Dir) // a folder holding someone else's files is left, as `uninstall` leaves it
	removeInstalledProgram()
}

// removeInstalledProgram deletes this program when it runs from the folder the Mac command installs it in,
// then that folder and its parent if they are empty. On Linux and Windows the install command runs it from
// a temporary folder it deletes itself, and the service copies it into place only once approved.
func removeInstalledProgram() {
	exe, err := os.Executable()
	if err != nil {
		return
	}
	home, _ := os.UserHomeDir()
	if !isInstalledProgram(runtime.GOOS, home, exe) {
		return
	}
	if err := os.Remove(exe); err != nil {
		fmt.Fprintln(os.Stderr, "ligax-node: could not delete the program:", exe)
		return
	}
	bin := filepath.Dir(exe)
	_ = os.Remove(bin)               // only when empty
	_ = os.Remove(filepath.Dir(bin)) // the LigaX folder, only when empty
}

// isInstalledProgram says whether exe is the program the Mac install command put in place, which only
// this program would delete: never a copy someone built or keeps elsewhere.
func isInstalledProgram(goos, home, exe string) bool {
	if goos != "darwin" || home == "" {
		return false
	}
	return filepath.Clean(exe) == macProgramPath(home)
}

// macProgramPath is where install/machine.sh puts the program on a Mac.
func macProgramPath(home string) string {
	return filepath.Join(home, "Library", "Application Support", "LigaX", "bin", "ligax-node")
}

// newMatch makes this join attempt's match v3 nonce and its commit (SPEC "Identity"). A fresh nonce for
// every run of join, never reused: a join that fails leaves it unsaved, and the next try makes another, so
// one revealed nonce never meets a second salt.
func newMatch() (nonce []byte, commit string, err error) {
	nonce = make([]byte, protocol.MatchNonceSize)
	if _, err := rand.Read(nonce); err != nil {
		return nil, "", err
	}
	commit, err = protocol.MatchCommit(nonce)
	return nonce, commit, err
}

// shownMatch is the code join prints: always v3, from this machine's key and nonce and the salt in the
// answer. This program sent a commit, so it never falls back to v2, whatever the answer holds: a
// match_code in it is Wedge's and is never read. Otherwise a taken-over Wedge could answer as an older one
// and bring the 2^40 collision back.
func shownMatch(pub ed25519.PublicKey, answer *protocol.JoinAnswer, nonce []byte) (string, error) {
	salt, err := protocol.B64.DecodeString(answer.MatchSalt)
	if err != nil {
		return "", errors.New("LigaX's answer held a damaged match salt")
	}
	return protocol.MatchCodeV3(pub, salt, nonce)
}

// runClient is the Wedge client `run` starts with. A machine that has never had a heartbeat in was never
// approved: it may still be waiting, so its first token requests reveal the match v3 nonce it saved at join
// (a `--no-service` join, or a restart while it waits). One that has beaten was approved, and its nonce is
// spent: not sent again. The nonce itself stays in machine.json, since without it the waiting code would
// be worked out as v2 (SPEC "Identity", rule 1).
func runClient(m *state.Machine, st *state.Status) (*wedge.Client, error) {
	client, err := wedge.New(m.Wedge, version)
	if err != nil {
		return nil, err
	}
	// Only a beat since this join counts: a status left from an earlier membership never stops a new
	// machine revealing. A missing or wiped beat time reveals again, which Wedge ignores once approved.
	if m.MatchNonce != "" && (st == nil || !st.LastBeatAt.After(m.JoinedAt)) {
		client.RevealMatch(m.MatchNonce)
	}
	return client, nil
}
