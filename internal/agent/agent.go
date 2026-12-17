// Package agent is the program's run loop: wait for approval, then tell Wedge how the machine is
// every 20 seconds and take its signed orders. It keeps going through a lost connection (R1.9) and
// stops for good only when Wedge says the machine was removed or rejected.
//
// This version carries out no order yet: each one is checked against the key pinned at join and
// then refused as "not in this version". Training and serving come with the packs (M4, M5).
package agent

import (
	"context"
	"crypto/ed25519"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"log/slog"
	"math/rand/v2"
	"time"

	"github.com/ligaxai/ligax-node/internal/host"
	"github.com/ligaxai/ligax-node/internal/policy"
	"github.com/ligaxai/ligax-node/internal/state"
	"github.com/ligaxai/ligax-node/internal/wedge"
	"github.com/ligaxai/ligax-node/protocol"
)

// ErrRemoved ends the run: the machine was removed or rejected, and its key is gone.
var ErrRemoved = errors.New("this machine was removed from LigaX; join again with a new code to add it back")

const (
	defaultPoll  = 10 * time.Second
	defaultBeat  = 20 * time.Second
	shortestWait = 5 * time.Second
	longestWait  = 2 * time.Minute
	// Offline, the wait doubles from this up to longestWait, with jitter so many machines that lost
	// the same network do not all come back in the same second.
	firstBackoff = 2 * time.Second
)

type Agent struct {
	Store   *state.Store
	Client  *wedge.Client
	Key     ed25519.PrivateKey
	Machine state.Machine
	Log     *slog.Logger
	// Out gets the lines a person at the machine reads: the match code while waiting.
	Out        io.Writer
	PolicyPath string
	// Read takes a reading; host.Read unless a test sets it.
	Read func(ctx context.Context) host.Readings
	// Sleep waits, or returns early when ctx ends; tests make it instant.
	Sleep func(ctx context.Context, d time.Duration) error

	window  host.Window
	status  state.Status
	printed string
	refused bool // the last heartbeat's token was refused
}

// Run returns ErrRemoved, or ctx's error when the program is told to stop.
func (a *Agent) Run(ctx context.Context) error {
	if a.Sleep == nil {
		a.Sleep = sleep
	}
	if a.Read == nil {
		a.Read = func(ctx context.Context) host.Readings { return host.Read(ctx, a.Store.Dir) }
	}
	orderKey, err := protocol.ParsePublicKey(a.Machine.OrderKey)
	if err != nil {
		return fmt.Errorf("the order key kept at join is damaged (%w); run `ligax-node leave` and join again", err)
	}
	backoff := firstBackoff
	wait := time.Duration(0)
	for {
		if err := a.Sleep(ctx, wait); err != nil {
			return err
		}
		next, err := a.step(ctx, orderKey)
		switch {
		case errors.Is(err, ErrRemoved):
			return err
		case ctx.Err() != nil:
			return ctx.Err()
		case err != nil && wedge.Unreachable(err):
			// No answer, or no answer from Wedge itself (a 5xx page from what sits in front of it).
			// Keep the jobs going and try again.
			a.save("offline", err)
			wait, backoff = jitter(backoff), min(backoff*2, longestWait)
		case err != nil:
			// Wedge refused something it should not have: say so, and try again later.
			a.save(a.status.State, err)
			wait, backoff = jitter(backoff), min(backoff*2, longestWait)
		default:
			wait, backoff = next, firstBackoff
		}
	}
}

// step asks for a token, and with one sends a heartbeat. It returns how long to wait.
func (a *Agent) step(ctx context.Context, orderKey ed25519.PublicKey) (time.Duration, error) {
	token, err := a.Client.Token(ctx, a.Machine.MachineID, a.Key)
	switch wedge.Code(err) {
	case "":
	case protocol.CodeWaitingApproval:
		a.waiting()
		return clamp(time.Duration(a.Machine.PollSeconds)*time.Second, defaultPoll), nil
	case protocol.CodeRejected, protocol.CodeRemoved:
		return 0, a.removed(wedge.Code(err))
	}
	if err != nil {
		return 0, err
	}
	if a.printed != "" {
		fmt.Fprintln(a.Out, "Approved. This machine is now part of LigaX.")
		a.printed = ""
	}

	hb := a.heartbeat(ctx)
	answer, err := a.Client.Heartbeat(ctx, token, hb)
	switch wedge.Code(err) {
	case "":
	case protocol.CodeTokenInvalid:
		a.Client.Forget()
		if a.refused {
			// A fresh token refused too (two revisions holding different secrets): wait, don't spin.
			return 0, err
		}
		a.refused = true
		return 0, nil // a new one on the next step, at once
	case protocol.CodeRemoved:
		return 0, a.removed(protocol.CodeRemoved)
	}
	if err != nil {
		return 0, err
	}
	a.refused = false
	a.status.LastBeatAt = time.Now().UTC()
	a.save("online", nil)
	a.orders(orderKey, answer.Orders)
	every := clamp(time.Duration(answer.NextSeconds)*time.Second, defaultBeat)
	a.window.Every(every)
	return every, nil
}

func (a *Agent) heartbeat(ctx context.Context) protocol.Heartbeat {
	r := a.Read(ctx)
	a.window.Add(time.Now(), &r)
	limits, err := policy.Load(a.PolicyPath)
	if err != nil {
		// Broken: allow nothing, and say why on the screen (R1.7). Never "no limits".
		a.Log.Error("policy file", "error", err.Error())
		why := "the file cannot be read"
		var pe *policy.Error
		if errors.As(err, &pe) {
			why = pe.Reason
		}
		fault := "This machine's policy file cannot be read: " + why
		if f := []rune(fault); len(f) > 200 {
			fault = string(f[:200])
		}
		r.Fault = &fault
		limits = &protocol.Limits{NoTraining: true, NoChat: true}
	}
	readings, _ := json.Marshal(r)
	return protocol.Heartbeat{
		Readings: readings,
		Models:   json.RawMessage("[]"),
		Bases:    json.RawMessage("[]"),
		SelfTest: json.RawMessage("null"),
		Running:  []protocol.Running{},
		Paused:   a.Store.Paused(),
		Limits:   limits,
	}
}

// waiting prints the match code the machine works out from its own key, never Wedge's copy.
func (a *Agent) waiting() {
	salt, err := protocol.B64.DecodeString(a.Machine.MatchSalt)
	code := "—"
	if err == nil {
		if c, err := protocol.MatchCode(a.Key.Public().(ed25519.PublicKey), salt); err == nil {
			code = c
		}
	}
	a.status.MatchCode = code
	a.save("waiting_approval", nil)
	if a.printed != code {
		fmt.Fprintf(a.Out, "Waiting for approval. The person approving should see this code: %s\n", code)
		a.printed = code
	}
}

func (a *Agent) removed(code string) error {
	a.Log.Warn("machine left LigaX", "reason", code)
	if err := a.Store.Forget(); err != nil {
		a.Log.Error("could not delete the machine key", "error", err.Error())
	}
	a.save("removed", nil)
	fmt.Fprintln(a.Out, ErrRemoved.Error())
	return ErrRemoved
}

// orders checks each order. None is carried out in this version; a forged one is logged as such.
func (a *Agent) orders(key ed25519.PublicKey, signed []protocol.Signed) {
	if len(signed) == 0 {
		return
	}
	now, ok := a.Client.OrderNow()
	if !ok {
		// Wedge's clock and this machine's are far apart: expiry cannot be judged by either alone,
		// and trusting Wedge's would let whoever answers for it bring old orders back to life.
		a.Log.Warn("orders refused: this machine's clock is far from LigaX's; set its time (NTP)",
			"orders", len(signed))
		return
	}
	for _, s := range signed {
		o, err := protocol.VerifyOrder(key, s, protocol.Expect{
			// No storage list and no carried-out seq yet: orders are only checked until M4c runs them.
			MachineID: a.Machine.MachineID, Now: now,
		})
		if err != nil {
			a.Log.Warn("order refused", "error", err.Error())
			continue
		}
		a.Log.Info("order refused: not carried out by this version", "order_id", o.ID, "action", o.Action)
	}
}

func (a *Agent) save(st string, err error) {
	a.status.State, a.status.At, a.status.LastError = st, time.Now().UTC(), ""
	if err != nil {
		a.status.LastError = err.Error()
		a.Log.Warn("wedge", "state", st, "error", err.Error())
	}
	if st != "waiting_approval" {
		a.status.MatchCode = ""
	}
	if e := a.Store.SaveStatus(a.status); e != nil {
		a.Log.Error("could not save status", "error", e.Error())
	}
}

func clamp(d, def time.Duration) time.Duration {
	if d <= 0 {
		return def
	}
	return max(shortestWait, min(d, longestWait))
}

func jitter(d time.Duration) time.Duration {
	return d/2 + rand.N(d/2+1)
}

func sleep(ctx context.Context, d time.Duration) error {
	if d <= 0 {
		return ctx.Err()
	}
	t := time.NewTimer(d)
	defer t.Stop()
	select {
	case <-ctx.Done():
		return ctx.Err()
	case <-t.C:
		return nil
	}
}
