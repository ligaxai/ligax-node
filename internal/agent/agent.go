// Package agent is the program's run loop: wait for approval, then tell Wedge how the machine is
// every 20 seconds and take its signed orders. It keeps going through a lost connection (R1.9) and
// stops for good only when Wedge says the machine was removed or rejected.
//
// Orders are checked against the key pinned at join, the storage list and the order log (protocol
// v2). This version carries out `recheck`, `remove`, `train.start` and `train.stop` (M4c, through
// Runs); every other action is reported refused as "not in this version". After each heartbeat it hands the
// relay client (M5b) the relays and relay token Wedge gave; serving a model for chat comes with M5c. An
// `update` goes to internal/update (M8), which replaces the program and reports the order once it is settled.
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
	"sync/atomic"
	"time"

	"github.com/ligaxai/ligax-node/internal/host"
	"github.com/ligaxai/ligax-node/internal/others"
	"github.com/ligaxai/ligax-node/internal/policy"
	"github.com/ligaxai/ligax-node/internal/relay"
	"github.com/ligaxai/ligax-node/internal/runs"
	"github.com/ligaxai/ligax-node/internal/state"
	"github.com/ligaxai/ligax-node/internal/update"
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
	// Runs carries out training orders. Nil: they are refused as not in this version.
	Runs *runs.Manager
	// OnMains reads the power source for the heartbeat (host.OnMains). Nil: not reported.
	OnMains func() *bool
	// Release is the release list the program holds (release.Holder), for the heartbeat's list_serial and
	// release_problem. Nil: a build that uses no list, and neither is sent.
	Release interface {
		Serial() *int64
		Problem() string
	}
	// Hint hears the release_serial in Wedge's answer, so the list is fetched sooner. Nil: not heard.
	Hint func(serial int64)
	// Storage is where order links may point now (runs.Manager.CurrentStorage, from the release list).
	// Nil: the storage kept at join.
	Storage func() protocol.Storage
	// Relay keeps the sockets chats come down (M5b). Each heartbeat hands it the relays and relay
	// token Wedge gave, and whether chat is allowed. Nil: no sockets.
	Relay interface{ Update(relay.State) }
	// Update carries out `update` orders and is a new build's health check (internal/update). Nil: they are
	// refused as not in this version.
	Update Updater
	// Packs are the packs the release list gives this machine, for the heartbeat's `packs` (R1.4). Nil: a
	// build that uses no list, and it is left out.
	Packs func() []protocol.PackChoice

	window  host.Window
	status  state.Status
	printed string
	refused bool // the last heartbeat's token was refused
	// mayTest is Wedge's last word on the self-test (M7d): 0 no answer since the program started, 1
	// allowed, 2 held. No answer is held, not allowed: an update restarts the program, and the re-test it
	// owes must wait for the workspace's word, which lives only at Wedge. An answer without the field
	// (a Wedge from before M7d) allows, so the test waits one heartbeat at most.
	mayTest atomic.Int32
}

// Updater is what the agent needs of update.Updater.
type Updater interface {
	Refusal(u protocol.Update) string
	Start(orderID string, until time.Time, u protocol.Update)
	Outcome(orderID string, u protocol.Update) (state, code string)
	Healthy() string
	Results() []update.Result
	Reported(orderID string)
	State() *protocol.UpdateState
}

// MayTest reports Wedge's last word on whether this machine may run its own self-test: false until
// the first answer since start, and while the workspace has not allowed its check or has withdrawn
// it. runs.Manager.MayTest reads it.
func (a *Agent) MayTest() bool { return a.mayTest.Load() == 1 }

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
	case protocol.CodeRejected, protocol.CodeRemoved, protocol.CodeMatchRevealWrong:
		// A wrong reveal: Wedge removed the machine, and the saved nonce cannot change, so no retry.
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
	if answer.MayTest == nil || *answer.MayTest {
		a.mayTest.Store(1)
	} else {
		a.mayTest.Store(2) // kept until an answer says otherwise
	}
	if answer.ReleaseSerial != nil && a.Hint != nil {
		a.Hint(*answer.ReleaseSerial)
	}
	a.status.LastBeatAt = time.Now().UTC()
	a.save("online", nil)
	if a.Relay != nil {
		relays, rt := a.Client.Relay()
		a.Relay.Update(relay.State{Relays: relays, Token: rt,
			NoChat: hb.Limits != nil && hb.Limits.NoChat, Paused: hb.Paused})
	}
	a.updates(ctx, token)
	if err := a.orders(ctx, token, orderKey, answer.Orders); err != nil {
		return 0, err
	}
	every := clamp(time.Duration(answer.NextSeconds)*time.Second, defaultBeat)
	a.window.Every(every)
	return every, nil
}

func (a *Agent) heartbeat(ctx context.Context) protocol.Heartbeat {
	r := a.Read(ctx)
	a.window.Add(time.Now(), &r)
	var limits *protocol.Limits
	var listed []policy.Other
	file, err := policy.LoadFile(a.PolicyPath)
	if err == nil {
		var problem string
		limits, problem = file.Effective()
		listed = file.Others
		if problem != "" {
			// The box training lock the administrator named cannot be used: no training (Effective), and the
			// screen says why. Chat goes on: answering is not locked (D14).
			a.Log.Error("box training lock", "problem", problem)
			fault := "This machine's box training lock cannot be used: " + problem
			if f := []rune(fault); len(f) > 200 {
				fault = string(f[:200])
			}
			r.Fault = &fault
		}
	} else {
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
	bases, selfTest, models := json.RawMessage("[]"), json.RawMessage("null"), json.RawMessage("[]")
	fetching := json.RawMessage("null")
	reserve, serveMem, engines := 0, (*protocol.ServeMemory)(nil), []protocol.EngineUse(nil)
	if a.Runs != nil {
		a.Runs.Due(ctx)      // owed after joining, an update, a new base or a recheck; returns at once
		a.Runs.ServePolicy() // the policy file now says no chat, or allows it again
		bases, selfTest, models = a.Runs.Bases(), a.Runs.SelfTestReport(), a.Runs.Models()
		fetching = a.Runs.FetchingReport()
		reserve, serveMem, engines = a.Runs.MemoryReservePct(), a.Runs.ServeMemory(), a.Runs.Engines()
	}
	// Other programs' model servers the administrator lists: shown with their health, never controlled.
	models = others.Append(models, listed, others.Check(ctx, listed))
	var serial *int64
	problem := ""
	if a.Release != nil {
		serial, problem = a.Release.Serial(), a.Release.Problem()
	}
	var upd *protocol.UpdateState
	if a.Update != nil {
		upd = a.Update.State()
	}
	var packs []protocol.PackChoice
	if a.Packs != nil {
		packs = a.Packs()
	}
	return protocol.Heartbeat{
		Readings:       readings,
		Models:         models,
		Bases:          bases,
		SelfTest:       selfTest,
		Fetching:       fetching,
		Running:        a.running(),
		Paused:         a.Store.Paused(),
		Limits:         limits,
		OnMains:        a.onMains(),
		ListSerial:     serial,
		ReleaseProblem: problem,
		Update:         upd,
		Packs:          packs,
		// What Wedge used to assume (M3b): the guard's reserve, the room for model servers, what each pack does.
		MemoryReservePct: reserve,
		ServeMemory:      serveMem,
		Engines:          engines,
	}
}

func (a *Agent) storage() protocol.Storage {
	if a.Storage != nil {
		return a.Storage()
	}
	return a.Machine.Storage
}

func (a *Agent) onMains() *bool {
	if a.OnMains == nil {
		return nil
	}
	return a.OnMains()
}

func (a *Agent) running() []protocol.Running {
	if a.Runs == nil {
		return []protocol.Running{}
	}
	return a.Runs.Running()
}

// waiting prints the match code the machine works out from its own key, never Wedge's copy.
func (a *Agent) waiting() {
	salt, err := protocol.B64.DecodeString(a.Machine.MatchSalt)
	code := "—"
	if err == nil {
		if c, err := a.matchCode(salt); err == nil {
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

// matchCode is v3 for a machine that committed at join, from the nonce it saved; v2 only for one that
// joined with an older program and never sent a commit. Chosen from this machine's own state, never from
// anything Wedge says, so Wedge cannot make it fall back.
func (a *Agent) matchCode(salt []byte) (string, error) {
	pub := a.Key.Public().(ed25519.PublicKey)
	if a.Machine.MatchNonce == "" {
		return protocol.MatchCode(pub, salt)
	}
	nonce, err := protocol.B64.DecodeString(a.Machine.MatchNonce)
	if err != nil {
		return "", err
	}
	return protocol.MatchCodeV3(pub, salt, nonce)
}

func (a *Agent) removed(code string) error {
	a.Log.Warn("machine left LigaX", "reason", code)
	if a.Relay != nil {
		a.Relay.Update(relay.State{}) // every socket closed: no chat reaches a removed machine
	}
	if a.Runs != nil {
		a.Runs.Forget() // stops the run and deletes LigaX's files: data, checkpoints, bases
	}
	if err := a.Store.Forget(); err != nil {
		a.Log.Error("could not delete the machine key", "error", err.Error())
	}
	a.save("removed", nil)
	fmt.Fprintln(a.Out, ErrRemoved.Error())
	return ErrRemoved
}

// orders checks each order and carries out what this version can. A carried-out order is written
// to the log before it is acted on, so a crash part way never does it twice. Only `remove` ends the
// run (ErrRemoved).
func (a *Agent) orders(ctx context.Context, token string, key ed25519.PublicKey, signed []protocol.Signed) error {
	if len(signed) == 0 {
		return nil
	}
	now, ok := a.Client.OrderNow()
	if !ok {
		// Wedge's clock and this machine's are far apart: expiry cannot be judged by either alone,
		// and trusting Wedge's would let whoever answers for it bring old orders back to life.
		a.Log.Warn("orders refused: this machine's clock is far from LigaX's; set its time (NTP)",
			"orders", len(signed))
		return nil
	}
	log, err := a.Store.Orders()
	if err != nil {
		// A damaged log cannot say what was carried out: do nothing rather than risk a replay.
		a.Log.Error("orders refused: the order log cannot be read", "error", err.Error())
		return nil
	}
	for id, until := range log.Seen {
		if now.After(until) {
			delete(log.Seen, id)
		}
	}
	for id, r := range log.Refused {
		if now.After(r.Until) {
			delete(log.Refused, id)
		}
	}
	for _, s := range signed {
		// Checked in full first; `seq` against the log after, so an order carried out whose report
		// was lost is reported done again instead of refused as old.
		o, err := protocol.VerifyOrder(key, s, protocol.Expect{
			MachineID: a.Machine.MachineID, Now: now, Storage: a.storage(),
		})
		if err != nil {
			// Not reported: an order that does not check out may not be Wedge's at all.
			a.Log.Warn("order refused", "error", err.Error())
			continue
		}
		if _, done := log.Seen[o.ID]; done {
			if o.Action == "update" && a.Update != nil {
				// Done only once this program is that version: an update that failed, or was cut short
				// before it could say so, is refused, never reported done.
				switch st, code := a.Update.Outcome(o.ID, *o.Args.(*protocol.Update)); st {
				case "":
					// Still under way, or being checked: its report comes when it is settled.
				case protocol.ReportDone:
					a.report(ctx, token, protocol.Report{OrderID: o.ID, State: protocol.ReportDone})
				default:
					delete(log.Seen, o.ID)
					a.refuse(ctx, token, &log, o, code)
				}
				continue
			}
			if o.Action == "adapter.delete" && a.Runs != nil {
				// Its report is `deleted`, sent once the files are gone; a crash part way left them. Deleting
				// again is safe, and reports `deleted` again.
				a.Runs.Delete(o.ID, o.Args.(*protocol.ModelName).Name)
				continue
			}
			a.report(ctx, token, protocol.Report{OrderID: o.ID, State: protocol.ReportDone})
			continue
		}
		if r, refused := log.Refused[o.ID]; refused {
			a.report(ctx, token, protocol.Report{OrderID: o.ID, State: protocol.ReportRefused, Code: r.Code})
			continue
		}
		if o.Seq <= log.LastSeq {
			a.Log.Warn("order refused", "error", "old_seq", "order_id", o.ID, "seq", o.Seq)
			continue
		}
		switch o.Action {
		case "recheck", "remove":
		case "update":
			if a.Update != nil {
				break
			}
			a.Log.Info("order refused: not carried out by this version", "order_id", o.ID, "action", o.Action)
			a.report(ctx, token, protocol.Report{
				OrderID: o.ID, State: protocol.ReportRefused, Code: protocol.CodeNotInThisVersion,
			})
			continue
		case "train.start", "train.stop", "build.start", "prepare", "adapter.load", "adapter.unload", "adapter.delete",
			"model.start", "model.stop", "model.restart", "model.serve", "model.unserve":
			if a.Runs != nil {
				break
			}
			fallthrough
		default:
			a.Log.Info("order refused: not carried out by this version", "order_id", o.ID, "action", o.Action)
			a.report(ctx, token, protocol.Report{
				OrderID: o.ID, State: protocol.ReportRefused, Code: protocol.CodeNotInThisVersion,
			})
			continue
		}
		// Checked before the order is logged as carried out: a refusal is logged as one, so an order sent
		// again (its refusal was not heard) is refused again, never answered "done".
		code := ""
		switch o.Action {
		case "train.start":
			code = a.Runs.Refusal(*o.Args.(*protocol.TrainStart))
		case "build.start":
			code = a.Runs.BuildRefusal(*o.Args.(*protocol.BuildStart))
		case "adapter.load":
			code = a.Runs.LoadRefusal(*o.Args.(*protocol.AdapterLoad))
		case "update":
			code = a.Update.Refusal(*o.Args.(*protocol.Update))
			if code == update.CodeBusy {
				// Not logged: Wedge may send this order again once the machine is idle, or a new one.
				a.Log.Info("order refused for now", "order_id", o.ID, "action", o.Action, "code", code)
				a.report(ctx, token, protocol.Report{OrderID: o.ID, State: protocol.ReportRefused, Code: code})
				continue
			}
		}
		if code != "" {
			a.refuse(ctx, token, &log, o, code)
			continue
		}
		log.LastSeq, log.Seen[o.ID] = o.Seq, o.ExpiresAt
		if err := a.Store.SaveOrders(log); err != nil {
			a.Log.Error("order not carried out: the order log cannot be written", "error", err.Error())
			return nil
		}
		a.Log.Info("order carried out", "order_id", o.ID, "action", o.Action, "seq", o.Seq)
		switch o.Action {
		case "train.start":
			// Taken: the run's first report carries the order's id. Refused: Wedge places it elsewhere.
			if code := a.Runs.Start(ctx, o.ID, *o.Args.(*protocol.TrainStart)); code != "" {
				delete(log.Seen, o.ID)
				a.refuse(ctx, token, &log, o, code)
			}
			continue
		case "build.start":
			// As train.start: taken by the build's first report, or refused so Wedge places it elsewhere (M3).
			if code := a.Runs.StartBuild(ctx, o.ID, *o.Args.(*protocol.BuildStart)); code != "" {
				delete(log.Seen, o.ID)
				a.refuse(ctx, token, &log, o, code)
			}
			continue
		case "train.stop":
			s := o.Args.(*protocol.TrainStop)
			a.Runs.Stop(o.ID, s.JobID, s.Attempt)
			continue
		case "prepare":
			// Done once taken: the heartbeat's `bases` says when the base has arrived. Refused (a run or
			// another base is in hand): Wedge sends it again later.
			if code := a.Runs.Prepare(ctx, *o.Args.(*protocol.Prepare)); code != "" {
				delete(log.Seen, o.ID)
				a.refuse(ctx, token, &log, o, code)
				continue
			}
		case "update":
			// Reported once settled: `done` by the new build after its health check, or `refused
			// update_failed` by whichever build runs after a failure (updates).
			a.Update.Start(o.ID, o.ExpiresAt, *o.Args.(*protocol.Update))
			continue
		case "recheck":
			if a.Runs != nil {
				a.Runs.Recheck(ctx)
			}
		case "adapter.load":
			// Done once taken, as prepare: the heartbeat's models[] says when the server holds it.
			a.Runs.Load(*o.Args.(*protocol.AdapterLoad))
		case "adapter.unload":
			a.Runs.Unload(o.Args.(*protocol.ModelName).Name)
		case "adapter.delete":
			// Reported `deleted` by the manager once the files are gone (R5.6), not `done` now.
			a.Runs.Delete(o.ID, o.Args.(*protocol.ModelName).Name)
			continue
		case "model.start", "model.stop", "model.restart":
			if code := a.Runs.ModelAction(o.Action, o.Args.(*protocol.ModelName).Name); code != "" {
				delete(log.Seen, o.ID)
				a.refuse(ctx, token, &log, o, code)
				continue
			}
		case "model.serve":
			// Done once declared: the heartbeat's models[] says when the server runs (M2, several servers).
			if code := a.Runs.ModelServe(*o.Args.(*protocol.ModelServe)); code != "" {
				delete(log.Seen, o.ID)
				a.refuse(ctx, token, &log, o, code)
				continue
			}
		case "model.unserve":
			if code := a.Runs.Unserve(o.Args.(*protocol.ModelName).Name); code != "" {
				delete(log.Seen, o.ID)
				a.refuse(ctx, token, &log, o, code)
				continue
			}
		}
		a.report(ctx, token, protocol.Report{OrderID: o.ID, State: protocol.ReportDone})
		if o.Action == "remove" {
			return a.removed(protocol.CodeRemoved)
		}
		// recheck: the next heartbeat carries fresh readings, and the self-test runs again.
	}
	return nil
}

// updates settles self-updates after a heartbeat Wedge answered: a new build that passes its health check
// reports its order done; an update that failed, here or before a going back, is logged as refused and
// reported so, and its result deleted once Wedge took the report.
func (a *Agent) updates(ctx context.Context, token string) {
	if a.Update == nil {
		return
	}
	if id := a.Update.Healthy(); id != "" {
		a.report(ctx, token, protocol.Report{OrderID: id, State: protocol.ReportDone})
	}
	results := a.Update.Results()
	if len(results) == 0 {
		return
	}
	log, err := a.Store.Orders()
	if err != nil {
		a.Log.Error("update result not reported: the order log cannot be read", "error", err.Error())
		return
	}
	for _, r := range results {
		delete(log.Seen, r.OrderID)
		until := r.Until
		if until.IsZero() {
			until = time.Now().Add(time.Hour)
		}
		log.Refused[r.OrderID] = state.Refusal{Code: r.Code, Until: until}
	}
	// Logged before it is reported, so an order sent again is refused again whatever becomes of the report.
	if err := a.Store.SaveOrders(log); err != nil {
		a.Log.Error("update result not reported: the order log cannot be written", "error", err.Error())
		return
	}
	for _, r := range results {
		a.Log.Info("update failed", "order_id", r.OrderID, "to", r.To, "code", r.Code, "detail", r.Detail)
		rep := protocol.Report{OrderID: r.OrderID, State: protocol.ReportRefused, Code: r.Code}
		if err := a.Client.Report(ctx, token, rep); err != nil {
			a.Log.Warn("report not sent", "order_id", r.OrderID, "error", err.Error())
			continue // the result stays, and is reported after the next heartbeat
		}
		a.Update.Reported(r.OrderID)
	}
}

// refuse logs an order (a train.start or a prepare) as refused with its code, then reports it so.
func (a *Agent) refuse(ctx context.Context, token string, log *state.OrderLog, o *protocol.Order, code string) {
	log.LastSeq = max(log.LastSeq, o.Seq)
	log.Refused[o.ID] = state.Refusal{Code: code, Until: o.ExpiresAt}
	if err := a.Store.SaveOrders(*log); err != nil {
		a.Log.Error("refusal not logged", "order_id", o.ID, "error", err.Error())
	}
	a.Log.Info("order refused", "order_id", o.ID, "action", o.Action, "code", code)
	a.report(ctx, token, protocol.Report{OrderID: o.ID, State: protocol.ReportRefused, Code: code})
}

// report sends one report; one that fails is logged, and Wedge sends the order again until it
// expires, which this machine then reports as done from its log.
func (a *Agent) report(ctx context.Context, token string, r protocol.Report) {
	if err := a.Client.Report(ctx, token, r); err != nil {
		a.Log.Warn("report not sent", "order_id", r.OrderID, "error", err.Error())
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
