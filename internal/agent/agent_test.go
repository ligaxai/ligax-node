package agent

import (
	"bytes"
	"context"
	"crypto/ed25519"
	"crypto/rand"
	"encoding/json"
	"errors"
	"fmt"
	"log/slog"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"strings"
	"sync"
	"testing"
	"time"

	"github.com/ligaxai/ligax-node/internal/host"
	"github.com/ligaxai/ligax-node/internal/relay"
	"github.com/ligaxai/ligax-node/internal/runs"
	"github.com/ligaxai/ligax-node/internal/state"
	"github.com/ligaxai/ligax-node/internal/wedge"
	"github.com/ligaxai/ligax-node/protocol"
)

// fakeWedge answers the three agent routes the way Wedge does, and records the heartbeats.
type fakeWedge struct {
	mu        sync.Mutex
	state     string // waiting_approval, approved, removed
	beats     []protocol.Heartbeat
	reports   []protocol.Report
	orderKey  ed25519.PrivateKey
	orders    []protocol.Signed
	badTokens int    // answer this many heartbeats with token_invalid
	down      bool   // answer everything with a 503 page, as a load balancer does
	release   *int64 // the release_serial the heartbeat answer names; nil: left out
	mayTest   *bool  // the may_test the heartbeat answer names; nil: left out
}

func (f *fakeWedge) ServeHTTP(w http.ResponseWriter, r *http.Request) {
	f.mu.Lock()
	defer f.mu.Unlock()
	if f.down {
		w.WriteHeader(503)
		w.Write([]byte("<html>Service Unavailable</html>"))
		return
	}
	refuse := func(status int, code string) {
		w.WriteHeader(status)
		json.NewEncoder(w).Encode(map[string]any{"error": map[string]string{"code": code, "message": code}})
	}
	switch r.URL.Path {
	case "/machines/agent/v1/token":
		switch f.state {
		case "waiting_approval":
			refuse(403, "waiting_approval")
		case "removed":
			refuse(403, "removed")
		case "reveal_wrong":
			refuse(422, protocol.CodeMatchRevealWrong)
		default:
			json.NewEncoder(w).Encode(protocol.TokenAnswer{Protocol: 1, AccessToken: "a", RelayToken: "r",
				Relays: []string{"wss://relay-a.test"}, ExpiresIn: 3600, Now: time.Now().UTC().Format(time.RFC3339)})
		}
	case "/machines/agent/v1/heartbeat":
		if f.state == "removed" {
			refuse(403, "removed")
			return
		}
		if f.badTokens > 0 {
			f.badTokens--
			refuse(401, "token_invalid")
			return
		}
		var hb protocol.Heartbeat
		json.NewDecoder(r.Body).Decode(&hb)
		f.beats = append(f.beats, hb)
		json.NewEncoder(w).Encode(protocol.HeartbeatAnswer{Protocol: 1, Orders: f.orders, NextSeconds: 20,
			ReleaseSerial: f.release, MayTest: f.mayTest})
		f.orders = nil
	case "/machines/agent/v1/report":
		var rep protocol.Report
		json.NewDecoder(r.Body).Decode(&rep)
		f.reports = append(f.reports, rep)
		w.Write([]byte(`{"protocol":1}`))
	default:
		http.NotFound(w, r)
	}
}

func (f *fakeWedge) set(s string) { f.mu.Lock(); f.state = s; f.mu.Unlock() }

type rig struct {
	t     *testing.T
	wedge *fakeWedge
	agent *Agent
	out   *bytes.Buffer
	log   *bytes.Buffer
	steps int
}

func newRig(t *testing.T) *rig {
	_, orderKey, _ := ed25519.GenerateKey(rand.Reader)
	fw := &fakeWedge{state: "waiting_approval", orderKey: orderKey}
	srv := httptest.NewServer(fw)
	t.Cleanup(srv.Close)
	store, err := state.Open(t.TempDir())
	if err != nil {
		t.Fatal(err)
	}
	key, _ := store.Key()
	client, _ := wedge.New(srv.URL, "0.1.0")
	salt := make([]byte, 16)
	rand.Read(salt)
	m := state.Machine{Wedge: srv.URL, MachineID: "m-1", MatchSalt: protocol.B64.EncodeToString(salt),
		OrderKey: protocol.B64.EncodeToString(orderKey.Public().(ed25519.PublicKey))}
	store.SaveMachine(m)
	r := &rig{t: t, wedge: fw, out: &bytes.Buffer{}, log: &bytes.Buffer{}}
	free := uint64(10 << 30)
	r.agent = &Agent{
		Store: store, Client: client, Key: key, Machine: m, Out: r.out,
		Log:        slog.New(slog.NewTextHandler(r.log, nil)),
		PolicyPath: filepath.Join(t.TempDir(), "policy.yaml"),
		Read:       func(context.Context) host.Readings { return host.Readings{MemoryFree: &free} },
	}
	return r
}

// run takes `steps` turns of the loop, then stops it.
func (r *rig) run(steps int) error {
	ctx, cancel := context.WithCancel(context.Background())
	defer cancel()
	n := 0
	r.agent.Sleep = func(ctx context.Context, d time.Duration) error {
		if n++; n > steps {
			cancel()
			return ctx.Err()
		}
		return nil
	}
	return r.agent.Run(ctx)
}

func TestWaitsWithItsOwnMatchCodeThenBeats(t *testing.T) {
	r := newRig(t)
	if err := r.run(3); !errors.Is(err, context.Canceled) {
		t.Fatal(err)
	}
	salt, _ := protocol.B64.DecodeString(r.agent.Machine.MatchSalt)
	code, _ := protocol.MatchCode(r.agent.Key.Public().(ed25519.PublicKey), salt)
	if strings.Count(r.out.String(), code) != 1 {
		t.Fatalf("code printed: %q", r.out.String())
	}
	st, _ := r.agent.Store.Status()
	if st.State != "waiting_approval" || st.MatchCode != code {
		t.Fatalf("status = %+v", st)
	}

	r.wedge.set("approved")
	r.run(2)
	if len(r.wedge.beats) != 2 || !strings.Contains(r.out.String(), "Approved") {
		t.Fatalf("beats = %d, out = %q", len(r.wedge.beats), r.out.String())
	}
	hb := r.wedge.beats[0]
	var readings map[string]any
	json.Unmarshal(hb.Readings, &readings)
	if hb.Protocol != 1 || hb.Version != "0.1.0" || hb.Limits != nil || hb.Paused ||
		readings["memory_free"] != float64(10<<30) || readings["gpu_use_pct"] != nil {
		t.Fatalf("heartbeat = %+v %v", hb, readings)
	}
	if _, ok := readings["spare_seconds"]; !ok {
		t.Fatal("window readings missing")
	}
	st, _ = r.agent.Store.Status()
	if st.State != "online" || st.MatchCode != "" || st.LastBeatAt.IsZero() {
		t.Fatalf("status = %+v", st)
	}
}

func TestPauseAndPolicyGoInTheHeartbeat(t *testing.T) {
	r := newRig(t)
	r.wedge.set("approved")
	r.agent.Store.SetPaused(true)
	os.WriteFile(r.agent.PolicyPath, []byte("no_chat: true\nmemory_cap_gb: 2\n"), 0o600)
	r.run(1)
	hb := r.wedge.beats[0]
	if !hb.Paused || hb.Limits == nil || !hb.Limits.NoChat || hb.Limits.NoTraining || hb.Limits.MemoryCap != 2<<30 {
		t.Fatalf("heartbeat = %+v %+v", hb, hb.Limits)
	}
}

type relays struct{ got []relay.State }

func (r *relays) Update(st relay.State) { r.got = append(r.got, st) }

func TestTheRelaysHearTheTokenAndWhetherChatIsAllowedAndCloseOnRemoval(t *testing.T) {
	r := newRig(t)
	rec := &relays{}
	r.agent.Relay = rec
	r.wedge.set("approved")
	r.agent.Store.SetPaused(true)
	os.WriteFile(r.agent.PolicyPath, []byte("no_chat: true\n"), 0o600)
	r.run(1)
	if len(rec.got) != 1 {
		t.Fatalf("updates = %+v", rec.got)
	}
	st := rec.got[0]
	if st.Token != "r" || len(st.Relays) != 1 || st.Relays[0] != "wss://relay-a.test" || !st.NoChat || !st.Paused {
		t.Fatalf("state = %+v", st)
	}
	r.wedge.set("removed")
	if err := r.run(2); !errors.Is(err, ErrRemoved) {
		t.Fatalf("err = %v", err)
	}
	if last := rec.got[len(rec.got)-1]; last.Token != "" || len(last.Relays) != 0 {
		t.Fatalf("a removed machine kept its relays: %+v", last)
	}
}

func TestBrokenPolicyRefusesEverythingAndSaysWhy(t *testing.T) {
	r := newRig(t)
	r.wedge.set("approved")
	os.WriteFile(r.agent.PolicyPath, []byte("no_trainng: true\n"), 0o600)
	r.run(1)
	hb := r.wedge.beats[0]
	var readings map[string]any
	json.Unmarshal(hb.Readings, &readings)
	if hb.Limits == nil || !hb.Limits.NoChat || !hb.Limits.NoTraining ||
		!strings.Contains(readings["fault"].(string), "policy file cannot be read: line 1:") ||
		strings.Contains(readings["fault"].(string), r.agent.PolicyPath) {
		t.Fatalf("heartbeat = %+v %v", hb.Limits, readings["fault"])
	}
}

func TestRemovedDeletesTheKeyAndStops(t *testing.T) {
	r := newRig(t)
	r.wedge.set("removed")
	if err := r.run(5); !errors.Is(err, ErrRemoved) {
		t.Fatalf("err = %v", err)
	}
	if r.agent.Store.HasKey() {
		t.Fatal("key kept")
	}
	if _, err := r.agent.Store.Machine(); err == nil {
		t.Fatal("machine kept")
	}
	st, _ := r.agent.Store.Status()
	if st.State != "removed" {
		t.Fatalf("status = %+v", st)
	}
}

func TestATokenRefusedIsReplacedAtOnce(t *testing.T) {
	r := newRig(t)
	r.wedge.set("approved")
	r.wedge.badTokens = 1
	r.run(2)
	if len(r.wedge.beats) != 1 {
		t.Fatalf("beats = %d", len(r.wedge.beats))
	}
}

func TestOfflineKeepsTryingAndSaysSo(t *testing.T) {
	r := newRig(t)
	client, _ := wedge.New("http://127.0.0.1:1", "0.1.0") // nothing listens
	r.agent.Client = client
	var waits []time.Duration
	ctx, cancel := context.WithCancel(context.Background())
	r.agent.Sleep = func(ctx context.Context, d time.Duration) error {
		if waits = append(waits, d); len(waits) > 4 {
			cancel()
			return ctx.Err()
		}
		return nil
	}
	r.agent.Run(ctx)
	st, _ := r.agent.Store.Status()
	if st.State != "offline" || st.LastError == "" {
		t.Fatalf("status = %+v", st)
	}
	if waits[1] <= 0 || waits[4] < waits[1] || waits[4] > longestWait {
		t.Fatalf("waits = %v", waits)
	}
}

// order signs one format 2 order for m-1, valid for five minutes.
func (r *rig) order(id string, seq int64, action, args string) protocol.Signed {
	now := time.Now().UTC()
	body := fmt.Sprintf(`{"v":2,"id":%q,"seq":%d,"machine_id":"m-1","action":%q,"issued_at":%q,"expires_at":%q,"args":%s}`,
		id, seq, action, now.Format("2006-01-02T15:04:05Z"), now.Add(5*time.Minute).Format("2006-01-02T15:04:05Z"), args)
	return protocol.SignOrder(r.wedge.orderKey, []byte(body))
}

func (r *rig) reports() []string {
	r.wedge.mu.Lock()
	defer r.wedge.mu.Unlock()
	var out []string
	for _, rep := range r.wedge.reports {
		out = append(out, rep.OrderID+":"+rep.State+":"+rep.Code)
	}
	return out
}

func TestOrdersAreCarriedOutOnceAndReported(t *testing.T) {
	r := newRig(t)
	r.wedge.set("approved")
	_, forger, _ := ed25519.GenerateKey(rand.Reader)
	recheck := r.order("o-1", 1, "recheck", "{}")
	forged := protocol.SignOrder(forger, []byte(`{"v":2}`))
	r.wedge.orders = []protocol.Signed{recheck, forged, r.order("o-2", 2, "adapter.delete", `{"name":"a"}`)}
	r.run(1)
	// The same order again, as Wedge sends one whose report it did not get: done, not twice.
	r.wedge.orders = []protocol.Signed{recheck}
	r.run(1)
	want := []string{"o-1:done:", "o-2:refused:not_in_this_version", "o-1:done:"}
	if got := r.reports(); strings.Join(got, ",") != strings.Join(want, ",") {
		t.Fatalf("reports = %v", got)
	}
	if strings.Count(r.log.String(), "order carried out") != 1 || !strings.Contains(r.log.String(), "bad_signature") {
		t.Fatalf("log = %s", r.log.String())
	}
}

func TestAnOlderSeqIsRefusedAfterARestart(t *testing.T) {
	r := newRig(t)
	r.wedge.set("approved")
	r.wedge.orders = []protocol.Signed{r.order("o-5", 5, "recheck", "{}")}
	r.run(1)
	// A new program over the same folder, as after a restart.
	old := r.agent
	r.agent = &Agent{Store: old.Store, Client: old.Client, Key: old.Key, Machine: old.Machine, Out: old.Out,
		Log: old.Log, PolicyPath: old.PolicyPath, Read: old.Read}
	r.wedge.orders = []protocol.Signed{r.order("o-4", 4, "recheck", "{}")}
	r.run(1)
	if got := r.reports(); len(got) != 1 || got[0] != "o-5:done:" {
		t.Fatalf("reports = %v", got)
	}
	if !strings.Contains(r.log.String(), "old_seq") {
		t.Fatalf("log = %s", r.log.String())
	}
}

func TestALinkOutsideTheStorageListIsRefused(t *testing.T) {
	r := newRig(t)
	r.wedge.set("approved")
	r.agent.Machine.Storage = protocol.Storage{{Host: "storage.googleapis.com", Name: "ligax-runs"}}
	base := `{"base":{"repo_id":"o/m","revision":"` + strings.Repeat("a", 40) + `","files":[{"name":"m.safetensors","link":"https://storage.googleapis.com/elsewhere/m.safetensors","sha256":"` + strings.Repeat("1", 64) + `"}]}}`
	r.wedge.orders = []protocol.Signed{r.order("o-1", 1, "prepare", base)}
	r.run(1)
	if len(r.reports()) != 0 || !strings.Contains(r.log.String(), "bad_link") {
		t.Fatalf("reports = %v, log = %s", r.reports(), r.log.String())
	}
}

func TestARemoveOrderDeletesTheKeyAndStops(t *testing.T) {
	r := newRig(t)
	r.wedge.set("approved")
	r.wedge.orders = []protocol.Signed{r.order("o-1", 1, "remove", "{}")}
	if err := r.run(3); !errors.Is(err, ErrRemoved) {
		t.Fatalf("err = %v", err)
	}
	if r.agent.Store.HasKey() {
		t.Fatal("the key is still there")
	}
	if got := r.reports(); len(got) != 1 || got[0] != "o-1:done:" {
		t.Fatalf("reports = %v", got)
	}
}

func TestTokensRefusedAgainAndAgainWaitInsteadOfSpinning(t *testing.T) {
	r := newRig(t)
	r.wedge.set("approved")
	r.wedge.badTokens = 1000
	var waits []time.Duration
	ctx, cancel := context.WithCancel(context.Background())
	r.agent.Sleep = func(ctx context.Context, d time.Duration) error {
		if waits = append(waits, d); len(waits) > 6 {
			cancel()
			return ctx.Err()
		}
		return nil
	}
	r.agent.Run(ctx)
	zero := 0
	for _, d := range waits[1:] {
		if d == 0 {
			zero++
		}
	}
	if zero > 3 || waits[len(waits)-1] == 0 {
		t.Fatalf("waits = %v", waits)
	}
}

func TestAServerErrorPageMeansOffline(t *testing.T) {
	r := newRig(t)
	r.wedge.set("approved")
	r.run(1)
	r.wedge.mu.Lock()
	r.wedge.down = true
	r.wedge.mu.Unlock()
	r.agent.Client.Forget()
	r.run(1)
	st, _ := r.agent.Store.Status()
	if st.State != "offline" {
		t.Fatalf("status = %+v", st)
	}
}

func TestTrainOrdersGoToTheRunsAndARefusalSaysWhy(t *testing.T) {
	r := newRig(t)
	r.wedge.set("approved")
	r.agent.Machine.Storage = protocol.Storage{{Host: "storage.googleapis.com", Name: "ligax-runs"}}
	// A machine whose program carries out runs but has no trainer for this engine: refused by name, so
	// Wedge places the run elsewhere at once.
	r.agent.Runs = &runs.Manager{Dir: r.agent.Store.Dir, Log: r.agent.Log, Storage: r.agent.Machine.Storage}
	link := func(n string) string { return "https://storage.googleapis.com/ligax-runs/" + n }
	sum := strings.Repeat("1", 64)
	start := `{"job_id":"j-1","attempt":1,"engine":"train-torch","base":{"repo_id":"o/m","revision":"r",` +
		`"files":[{"name":"m.safetensors","link":"` + link("m") + `","sha256":"` + sum + `"}]},"method":"lora",` +
		`"settings":{},"links":{"dataset":{"link":"` + link("d") + `","sha256":"` + sum + `"},"held_out":null}}`
	r.wedge.orders = []protocol.Signed{r.order("o-1", 1, "train.start", start)}
	r.run(1)
	if got := r.reports(); len(got) != 1 || got[0] != "o-1:refused:"+runs.CodeNoEngine {
		t.Fatalf("reports = %v", got)
	}
	// Wedge did not hear the refusal and sends the order again: refused again, never "done" from the log.
	// Even after a later order was carried out (its seq is past the start's).
	r.wedge.orders = []protocol.Signed{r.order("o-5", 5, "recheck", "{}"), r.order("o-1", 1, "train.start", start)}
	r.run(1)
	if got := r.reports(); len(got) != 3 || got[2] != "o-1:refused:"+runs.CodeNoEngine {
		t.Fatalf("reports = %v", got)
	}
	// Without Runs (an older build), training is not in this version.
	r.agent.Runs = nil
	r.wedge.orders = []protocol.Signed{r.order("o-2", 6, "train.stop", `{"job_id":"j-1","attempt":1}`)}
	r.run(1)
	if got := r.reports(); len(got) != 4 || got[3] != "o-2:refused:not_in_this_version" {
		t.Fatalf("reports = %v", got)
	}
}

// The power source goes in the heartbeat when the machine can tell, so Wedge places no run on a laptop
// on battery (R3.4a); a machine that cannot tell leaves it out.
func TestThePowerSourceGoesInTheHeartbeat(t *testing.T) {
	r := newRig(t)
	r.wedge.set("approved")
	r.run(1)
	if hb := r.wedge.beats[0]; hb.OnMains != nil {
		t.Fatalf("on_mains sent with no reading: %v", *hb.OnMains)
	}
	off := false
	r.agent.OnMains = func() *bool { return &off }
	r.run(1)
	if hb := r.wedge.beats[1]; hb.OnMains == nil || *hb.OnMains {
		t.Fatalf("on_mains = %v", hb.OnMains)
	}
}

// A start refused on battery is refused again when Wedge, not having heard, sends the same order again:
// like every refusal it is held until the order expires (its seq is spent; plugged in, Wedge makes a new one).
func TestARefusalOnBatteryIsRefusedAgainNeverDropped(t *testing.T) {
	r := newRig(t)
	r.wedge.set("approved")
	r.agent.Machine.Storage = protocol.Storage{{Host: "storage.googleapis.com", Name: "ligax-runs"}}
	off := false
	r.agent.Runs = &runs.Manager{Dir: r.agent.Store.Dir, Log: r.agent.Log, Storage: r.agent.Machine.Storage,
		Launcher: runs.NewNative(r.agent.Store.Dir), Packs: map[string]string{"train-torch": "x"},
		OnMains: func() *bool { return &off }}
	link := func(n string) string { return "https://storage.googleapis.com/ligax-runs/" + n }
	sum := strings.Repeat("1", 64)
	start := `{"job_id":"j-1","attempt":1,"engine":"train-torch","base":{"repo_id":"o/m","revision":"r",` +
		`"files":[{"name":"m.safetensors","link":"` + link("m") + `","sha256":"` + sum + `"}]},"method":"lora",` +
		`"settings":{},"links":{"dataset":{"link":"` + link("d") + `","sha256":"` + sum + `"},"held_out":null}}`
	r.wedge.orders = []protocol.Signed{r.order("o-1", 1, "train.start", start)}
	r.run(1)
	// Wedge did not hear the refusal; the machine is plugged in and the same order comes again.
	off = true
	r.wedge.orders = []protocol.Signed{r.order("o-1", 1, "train.start", start)}
	r.run(1)
	want := "o-1:refused:" + runs.CodeOnBattery
	if got := r.reports(); len(got) != 2 || got[0] != want || got[1] != want {
		t.Fatalf("reports = %v", got)
	}
}

type fakeRelease struct {
	serial  *int64
	problem string
}

func (f fakeRelease) Serial() *int64  { return f.serial }
func (f fakeRelease) Problem() string { return f.problem }

// The heartbeat says which release list the machine holds and where it stands, and Wedge's release_serial
// is passed on as a hint. A build that uses no list sends neither field.
func TestTheHeartbeatCarriesTheReleaseListAndPassesOnTheHint(t *testing.T) {
	r := newRig(t)
	r.wedge.set("approved")
	r.run(1)
	raw, _ := json.Marshal(r.wedge.beats[0])
	if strings.Contains(string(raw), "list_serial") || strings.Contains(string(raw), "release_problem") {
		t.Fatalf("a build without a list sent release fields: %s", raw)
	}

	r = newRig(t)
	r.wedge.set("approved")
	held, wedgeHas := int64(41), int64(42)
	r.wedge.release = &wedgeHas
	var heard []int64
	r.agent.Release = fakeRelease{serial: &held, problem: "update_needed"}
	r.agent.Hint = func(s int64) { heard = append(heard, s) }
	r.run(1)
	hb := r.wedge.beats[0]
	if hb.ListSerial == nil || *hb.ListSerial != 41 || hb.ReleaseProblem != "update_needed" {
		t.Fatalf("heartbeat = %+v", hb)
	}
	if len(heard) != 1 || heard[0] != 42 {
		t.Fatalf("hint = %v", heard)
	}
}

// Wedge's may_test is kept until an answer says otherwise. Before the first answer since start the test
// is held (an update restarts the program, and its re-test waits for the workspace's word); an answer
// without the field, from a Wedge before M7d, allows (M7d).
func TestMayTestKeepsWedgesLastWordAndHoldsUntilTheFirstAnswer(t *testing.T) {
	r := newRig(t)
	r.wedge.set("approved")
	if r.agent.MayTest() {
		t.Fatal("allowed before any answer")
	}
	no, yes := false, true
	set := func(v *bool) {
		r.wedge.mu.Lock()
		r.wedge.mayTest = v
		r.wedge.mu.Unlock()
	}
	set(&no)
	r.run(1)
	if r.agent.MayTest() {
		t.Fatal("may_test false was not kept")
	}
	set(&yes)
	r.run(1)
	if !r.agent.MayTest() {
		t.Fatal("may_test true did not lift the hold")
	}
	set(&no)
	r.run(1)
	set(nil)
	r.run(1)
	if !r.agent.MayTest() {
		t.Fatal("an answer without may_test (a Wedge before M7d) did not allow")
	}
}

// Orders are checked against the storage list as it is now (from the release list), not as it was at join.
func TestOrdersAreCheckedAgainstTheStorageListAsItIsNow(t *testing.T) {
	r := newRig(t)
	r.wedge.set("approved")
	r.agent.Machine.Storage = protocol.Storage{{Host: "storage.googleapis.com", Name: "old-runs"}}
	r.agent.Storage = func() protocol.Storage {
		return protocol.Storage{{Host: "storage.googleapis.com", Name: "ligax-runs"}}
	}
	link := func(bucket string) string {
		return `{"base":{"repo_id":"o/m","revision":"` + strings.Repeat("a", 40) + `","files":[{"name":"m.safetensors","link":"https://storage.googleapis.com/` + bucket + `/m.safetensors","sha256":"` + strings.Repeat("1", 64) + `"}]}}`
	}
	r.wedge.orders = []protocol.Signed{r.order("o-1", 1, "prepare", link("old-runs")), r.order("o-2", 2, "prepare", link("ligax-runs"))}
	r.run(1)
	reps := r.reports()
	if len(reps) != 1 || !strings.HasPrefix(reps[0], "o-2:") || !strings.Contains(r.log.String(), "bad_link") {
		t.Fatalf("reports = %+v, log = %s", reps, r.log.String())
	}
}

func TestServingOrdersGoToTheRunsAndADeleteIsReportedDeletedEvenSentAgain(t *testing.T) {
	r := newRig(t)
	r.wedge.set("approved")
	r.agent.Machine.Storage = protocol.Storage{{Host: "storage.googleapis.com", Name: "ligax-runs"}}
	r.agent.Runs = &runs.Manager{Dir: r.agent.Store.Dir, Log: r.agent.Log, Storage: r.agent.Machine.Storage,
		Wedge: r.agent.Client, Token: func(context.Context) (string, error) { return "t", nil }}
	link := func(n string) string { return "https://storage.googleapis.com/ligax-runs/" + n }
	sum := strings.Repeat("1", 64)
	load := `{"name":"m-1","base":{"repo_id":"o/m","revision":"r"},"format":"peft-safetensors","files":[` +
		`{"name":"adapter_config.json","link":"` + link("c") + `","sha256":"` + sum + `"},` +
		`{"name":"adapter_model.safetensors","link":"` + link("w") + `","sha256":"` + sum + `"}]}`
	r.wedge.orders = []protocol.Signed{
		r.order("o-1", 1, "adapter.load", load), // no serving pack on this machine
		r.order("o-2", 2, "model.stop", `{"name":"o/m"}`),
		r.order("o-3", 3, "adapter.delete", `{"name":"m-1"}`),
	}
	r.run(1)
	deleted := func(n int) bool {
		for _, rep := range r.reports() {
			if rep == "o-3:deleted:" {
				n--
			}
		}
		return n <= 0
	}
	deadline := time.Now().Add(10 * time.Second)
	for !deleted(1) && time.Now().Before(deadline) {
		r.agent.Runs.Send(timeoutCtx(200 * time.Millisecond))
	}
	got := r.reports()
	if len(got) < 3 || got[0] != "o-1:refused:"+runs.CodeNoEngine || got[1] != "o-2:refused:"+runs.CodeNoSuchModel {
		t.Fatalf("reports = %v", got)
	}
	if !deleted(1) {
		t.Fatalf("no deleted report: %v", got)
	}
	// Sent again (the report was not heard): deleted again, never "done".
	r.wedge.orders = []protocol.Signed{r.order("o-3", 3, "adapter.delete", `{"name":"m-1"}`)}
	r.run(1)
	deadline = time.Now().Add(10 * time.Second)
	for !deleted(2) && time.Now().Before(deadline) {
		r.agent.Runs.Send(timeoutCtx(200 * time.Millisecond))
	}
	if !deleted(2) {
		t.Fatalf("sent again: %v", r.reports())
	}
	for _, rep := range r.reports() {
		if rep == "o-3:done:" {
			t.Fatalf("a delete answered done: %v", r.reports())
		}
	}
}

func timeoutCtx(d time.Duration) context.Context {
	ctx, cancel := context.WithTimeout(context.Background(), d)
	_ = cancel // ends with its timeout
	return ctx
}

// A machine that committed at join shows the v3 code from the nonce it saved, never the v2 one.
func TestAMachineThatCommittedWaitsWithItsV3Code(t *testing.T) {
	r := newRig(t)
	nonce := make([]byte, protocol.MatchNonceSize)
	rand.Read(nonce)
	r.agent.Machine.MatchNonce = protocol.B64.EncodeToString(nonce)
	if err := r.run(2); !errors.Is(err, context.Canceled) {
		t.Fatal(err)
	}
	salt, _ := protocol.B64.DecodeString(r.agent.Machine.MatchSalt)
	pub := r.agent.Key.Public().(ed25519.PublicKey)
	v3, _ := protocol.MatchCodeV3(pub, salt, nonce)
	v2, _ := protocol.MatchCode(pub, salt)
	if !strings.Contains(r.out.String(), v3) || strings.Contains(r.out.String(), v2) {
		t.Fatalf("printed %q; want the v3 code %s and never the v2 one", r.out.String(), v3)
	}
	if st, _ := r.agent.Store.Status(); st.MatchCode != v3 {
		t.Fatalf("status code %q, want %s", st.MatchCode, v3)
	}
}

// Match v3 rule (d): a wrong reveal removes the machine here too: key and nonce deleted, the loop ends.
func TestAWrongRevealDeletesTheKeyAndStops(t *testing.T) {
	r := newRig(t)
	r.wedge.set("reveal_wrong")
	if err := r.run(5); !errors.Is(err, ErrRemoved) {
		t.Fatalf("err = %v", err)
	}
	if r.agent.Store.HasKey() {
		t.Fatal("key kept")
	}
	if _, err := r.agent.Store.Machine(); err == nil {
		t.Fatal("machine (and its nonce) kept")
	}
}
