package main

import (
	"bytes"
	"context"
	"crypto/ed25519"
	"encoding/json"
	"errors"
	"net/http"
	"net/http/httptest"
	"strings"
	"testing"
	"time"

	"github.com/ligaxai/ligax-node/internal/state"
	"github.com/ligaxai/ligax-node/internal/wedge"
	"github.com/ligaxai/ligax-node/protocol"
)

// answers plays Wedge's token answers in order, then keeps giving the last one.
func answers(errs ...error) (func(context.Context) error, *int) {
	asked := 0
	return func(context.Context) error {
		e := errs[min(asked, len(errs)-1)]
		asked++
		return e
	}, &asked
}

func refused(code string) error { return &wedge.Error{Status: 403, Code: code} }

func noSleep(ctx context.Context, _ time.Duration) error { return ctx.Err() }

func TestAwaitApprovalWaitsThroughBlipsUntilApproved(t *testing.T) {
	token, asked := answers(refused(protocol.CodeWaitingApproval), errors.New("connection reset"),
		&wedge.Error{Status: 503, Code: "http_503"}, nil)
	if got := awaitApproval(context.Background(), token, time.Second, noSleep); got != approved {
		t.Fatalf("got %v, want approved", got)
	}
	if *asked != 4 {
		t.Fatalf("asked %d times, want 4: a lost connection or a 5xx is not a decision", *asked)
	}
}

func TestAwaitApprovalStopsAtRejectionOrRemoval(t *testing.T) {
	for _, code := range []string{protocol.CodeRejected, protocol.CodeRemoved} {
		token, _ := answers(refused(protocol.CodeWaitingApproval), refused(code))
		if got := awaitApproval(context.Background(), token, time.Second, noSleep); got != rejected {
			t.Fatalf("%s: got %v, want rejected", code, got)
		}
	}
}

func TestAwaitApprovalTellsCtrlCFromTheHourRunningOut(t *testing.T) {
	waiting, _ := answers(refused(protocol.CodeWaitingApproval))

	stop, cancel := context.WithCancel(context.Background())
	cancel()
	if got := awaitApproval(stop, waiting, time.Second, noSleep); got != stopped {
		t.Fatalf("cancelled: got %v, want stopped", got)
	}

	late, cancel2 := context.WithTimeout(context.Background(), time.Nanosecond)
	defer cancel2()
	<-late.Done()
	if got := awaitApproval(late, waiting, time.Second, noSleep); got != timedOut {
		t.Fatalf("deadline: got %v, want timedOut", got)
	}
}

func TestPollEveryStaysInBounds(t *testing.T) {
	for seconds, want := range map[int]time.Duration{0: 5 * time.Second, -3: 5 * time.Second, 1: 2 * time.Second,
		10: 10 * time.Second, 3600: 30 * time.Second} {
		if got := pollEvery(seconds); got != want {
			t.Errorf("pollEvery(%d) = %v, want %v", seconds, got, want)
		}
	}
}

func TestShowMatchStandsOutAndIsBoldOnlyOnATerminal(t *testing.T) {
	var plain, bold bytes.Buffer
	showMatch(&plain, "4LTV-WZQE-UOQH-YLPM", false)
	showMatch(&bold, "4LTV-WZQE-UOQH-YLPM", true)
	if !strings.Contains(plain.String(), "Match code:   4LTV-WZQE-UOQH-YLPM\n") || strings.Contains(plain.String(), "\x1b") {
		t.Fatalf("plain output should hold the code on its own line and no escape codes:\n%s", plain.String())
	}
	if !strings.Contains(bold.String(), "\x1b[1m4LTV-WZQE-UOQH-YLPM\x1b[0m") {
		t.Fatalf("terminal output should show the code bold:\n%q", bold.String())
	}
	if !strings.Contains(plain.String(), "=====") || !strings.Contains(plain.String(), "types this code on the LigaX screen") {
		t.Fatalf("the code should sit between rules, with where to type it:\n%s", plain.String())
	}
}

func TestOnlyTheMacInstalledProgramIsEverDeleted(t *testing.T) {
	home := "/Users/someone"
	cases := []struct {
		goos, exe string
		want      bool
	}{
		{"darwin", home + "/Library/Application Support/LigaX/bin/ligax-node", true},
		{"darwin", home + "/Library/Application Support/LigaX/bin/../bin/ligax-node", true},
		{"darwin", home + "/Downloads/ligax-node", false},
		{"darwin", "/usr/local/bin/ligax-node", false},
		{"linux", home + "/Library/Application Support/LigaX/bin/ligax-node", false},
		{"windows", `C:\Program Files\LigaX\ligax-node\ligax-node.exe`, false},
	}
	for _, c := range cases {
		if got := isInstalledProgram(c.goos, home, c.exe); got != c.want {
			t.Errorf("isInstalledProgram(%s, %s) = %v, want %v", c.goos, c.exe, got, c.want)
		}
	}
	if isInstalledProgram("darwin", "", "/Library/Application Support/LigaX/bin/ligax-node") {
		t.Error("with no home folder known, nothing is deleted")
	}
}

func TestSettleKeepsOnlyWhatAPersonApproved(t *testing.T) {
	cases := []struct {
		name        string
		outcome     decision
		withdrawErr error
		install     bool
		forgot      bool
		said        string
	}{
		{"approved", approved, nil, true, false, ""},
		{"rejected", rejected, nil, false, true, "not approved on the LigaX screen"},
		{"Ctrl-C, withdrawn", stopped, nil, false, true, "stopped before approval"},
		{"Ctrl-C, approved that moment", stopped, &wedge.Error{Status: 409, Code: protocol.CodeApproved}, true, false, ""},
		{"Ctrl-C, Wedge has no route", stopped, &wedge.Error{Status: 404, Code: "http_404"}, false, true, "stopped before approval"},
		{"Ctrl-C, no connection", stopped, errors.New("dial tcp: timeout"), false, true, "stopped before approval"},
		{"the hour ran out", timedOut, nil, false, true, "within an hour"},
		{"the hour ran out, approved that moment", timedOut, &wedge.Error{Status: 409, Code: protocol.CodeApproved}, true, false, ""},
		{"a wrong reveal", revealWrong, nil, false, true, "could not check this machine's match code"},
	}
	for _, c := range cases {
		forgot, asked := false, false
		install, err := settle(c.outcome, func() error { asked = true; return c.withdrawErr }, func() { forgot = true })
		if install != c.install || forgot != c.forgot {
			t.Errorf("%s: install=%v forgot=%v, want %v %v", c.name, install, forgot, c.install, c.forgot)
		}
		if c.said != "" && (err == nil || !strings.Contains(err.Error(), c.said)) {
			t.Errorf("%s: said %v, want %q", c.name, err, c.said)
		}
		if c.install && err != nil {
			t.Errorf("%s: an installed machine ends with no error, got %v", c.name, err)
		}
		if asked != (c.outcome == stopped || c.outcome == timedOut) {
			t.Errorf("%s: withdraw asked=%v; only a machine that stopped waiting withdraws", c.name, asked)
		}
	}
}

// Match v3 rule (d): a wrong reveal ends the wait at once, never asked again; settle then deletes the key
// and nonce without a withdraw (Wedge removed the machine already).
func TestAWrongRevealEndsTheWaitWithoutRetrying(t *testing.T) {
	wrong := &wedge.Error{Status: 422, Code: protocol.CodeMatchRevealWrong}
	token, asked := answers(refused(protocol.CodeWaitingApproval), wrong, nil)
	if got := awaitApproval(context.Background(), token, time.Second, noSleep); got != revealWrong {
		t.Fatalf("got %v, want revealWrong", got)
	}
	if *asked != 2 {
		t.Fatalf("asked %d times, want 2: nothing is asked after a wrong reveal", *asked)
	}
}

// Match v3 rule (b): every join attempt has a nonce of its own, of the full size, and its commit opens
// with it alone.
func TestEveryJoinAttemptHasAFreshNonce(t *testing.T) {
	seen := map[string]bool{}
	for range 50 {
		nonce, commit, err := newMatch()
		if err != nil || len(nonce) != protocol.MatchNonceSize {
			t.Fatalf("nonce %d bytes, %v", len(nonce), err)
		}
		if want, _ := protocol.MatchCommit(nonce); commit != want {
			t.Fatal("the commit is not this nonce's")
		}
		if seen[string(nonce)] {
			t.Fatal("a nonce came twice")
		}
		seen[string(nonce)] = true
	}
}

// Match v3 rule (a): what join prints is the v3 code from this machine's own nonce, whatever the answer
// holds, including a match_code a v2 Wedge (or a taken-over one acting as v2) would send.
func TestJoinShowsTheV3CodeWhateverTheAnswerHolds(t *testing.T) {
	pub := ed25519.NewKeyFromSeed(make([]byte, 32)).Public().(ed25519.PublicKey)
	nonce, _, _ := newMatch()
	salt := []byte("0123456789abcdef")
	v2, _ := protocol.MatchCode(pub, salt)
	v3, _ := protocol.MatchCodeV3(pub, salt, nonce)
	for _, wedgeCode := range []string{"", v2, v3, "AAAA-AAAA-AAAA-AAAA"} {
		got, err := shownMatch(pub, &protocol.JoinAnswer{MatchSalt: protocol.B64.EncodeToString(salt), MatchCode: wedgeCode}, nonce)
		if err != nil || got != v3 {
			t.Fatalf("answer with match_code %q: shown %q, %v; want the v3 code %q", wedgeCode, got, err, v3)
		}
	}
	if _, err := shownMatch(pub, &protocol.JoinAnswer{MatchSalt: "!!"}, nonce); err == nil {
		t.Fatal("a damaged salt made a code")
	}
}

// `run` reveals the nonce saved at join while the machine may still wait (a --no-service join, a restart
// before approval), and never for one that has beaten: its code is spent.
func TestRunRevealsTheSavedNonceOnlyBeforeApproval(t *testing.T) {
	_, key, _ := ed25519.GenerateKey(nil)
	joined := time.Now().Add(-time.Minute)
	cases := []struct {
		name string
		st   *state.Status
		want any
	}{
		{"no status yet", nil, "saved-nonce"},
		{"waiting", &state.Status{State: "waiting_approval"}, "saved-nonce"},
		{"approved before, now offline", &state.Status{State: "offline", LastBeatAt: time.Now()}, nil},
		{"approved, online", &state.Status{State: "online", LastBeatAt: time.Now()}, nil},
		{"a beat from an earlier membership", &state.Status{State: "removed", LastBeatAt: joined.Add(-time.Hour)}, "saved-nonce"},
	}
	for _, c := range cases {
		var got map[string]any
		srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			_ = json.NewDecoder(r.Body).Decode(&got)
			w.WriteHeader(403)
			_, _ = w.Write([]byte(`{"error":{"code":"waiting_approval","message":"m"}}`))
		}))
		client, err := runClient(&state.Machine{Wedge: srv.URL, MatchNonce: "saved-nonce", JoinedAt: joined}, c.st)
		if err != nil {
			t.Fatal(err)
		}
		_, _ = client.Token(context.Background(), "m-1", key)
		srv.Close()
		if got["match_nonce"] != c.want {
			t.Errorf("%s: match_nonce %v, want %v", c.name, got["match_nonce"], c.want)
		}
	}
	// A machine an older program joined has no nonce: nothing is revealed.
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		var body map[string]any
		_ = json.NewDecoder(r.Body).Decode(&body)
		if _, has := body["match_nonce"]; has {
			t.Error("a machine without a nonce revealed one")
		}
		w.WriteHeader(403)
	}))
	defer srv.Close()
	client, _ := runClient(&state.Machine{Wedge: srv.URL}, nil)
	_, _ = client.Token(context.Background(), "m-1", key)
}
