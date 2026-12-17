package agent

import (
	"bytes"
	"context"
	"crypto/ed25519"
	"crypto/rand"
	"encoding/json"
	"errors"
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
	"github.com/ligaxai/ligax-node/internal/state"
	"github.com/ligaxai/ligax-node/internal/wedge"
	"github.com/ligaxai/ligax-node/protocol"
)

// fakeWedge answers the three agent routes the way Wedge does, and records the heartbeats.
type fakeWedge struct {
	mu        sync.Mutex
	state     string // waiting_approval, approved, removed
	beats     []protocol.Heartbeat
	orderKey  ed25519.PrivateKey
	orders    []protocol.Signed
	badTokens int  // answer this many heartbeats with token_invalid
	down      bool // answer everything with a 503 page, as a load balancer does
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
		default:
			json.NewEncoder(w).Encode(protocol.TokenAnswer{Protocol: 1, AccessToken: "a", RelayToken: "r",
				ExpiresIn: 3600, Now: time.Now().UTC().Format(time.RFC3339)})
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
		json.NewEncoder(w).Encode(protocol.HeartbeatAnswer{Protocol: 1, Orders: f.orders, NextSeconds: 20})
		f.orders = nil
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

func TestOrdersAreCheckedButNotCarriedOut(t *testing.T) {
	r := newRig(t)
	r.wedge.set("approved")
	now := time.Now().UTC()
	order := `{"v":2,"id":"o-1","seq":1,"machine_id":"m-1","action":"recheck","issued_at":"` +
		now.Format("2006-01-02T15:04:05Z") + `","expires_at":"` + now.Add(5*time.Minute).Format("2006-01-02T15:04:05Z") + `","args":{}}`
	_, forger, _ := ed25519.GenerateKey(rand.Reader)
	r.wedge.orders = []protocol.Signed{
		protocol.SignOrder(r.wedge.orderKey, []byte(order)),
		protocol.SignOrder(forger, []byte(order)),
	}
	r.run(1)
	log := r.log.String()
	if !strings.Contains(log, "not carried out by this version") || !strings.Contains(log, "bad_signature") {
		t.Fatalf("log = %s", log)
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
