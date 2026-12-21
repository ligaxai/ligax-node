package wedge

import (
	"context"
	"crypto/ed25519"
	"encoding/json"
	"net/http"
	"net/http/httptest"
	"sync"
	"testing"
	"time"

	"github.com/ligaxai/ligax-node/protocol"
)

// Match v3 rule (c): the nonce is never in the join request, only in token requests made after
// RevealMatch, and no longer once a token is granted. A withdraw never carries it.
func TestTheMatchNonceTravelsOnlyInTokenRequestsWhileWaiting(t *testing.T) {
	_, key, _ := ed25519.GenerateKey(nil)
	var (
		mu       sync.Mutex
		bodies   = map[string][]map[string]any{}
		approved bool
	)
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		var body map[string]any
		_ = json.NewDecoder(r.Body).Decode(&body)
		mu.Lock()
		bodies[r.URL.Path] = append(bodies[r.URL.Path], body)
		ok := approved
		mu.Unlock()
		w.Header().Set("Content-Type", "application/json")
		switch r.URL.Path {
		case "/machines/agent/v1/join":
			_, _ = w.Write([]byte(`{"machine_id":"m-1","match_salt":"MDEyMzQ1Njc4OWFiY2RlZg","match_code":"AAAA-AAAA-AAAA-AAAA","order_key":"k","poll_seconds":5}`))
		case "/machines/agent/v1/token":
			if !ok {
				w.WriteHeader(403)
				_, _ = w.Write([]byte(`{"error":{"code":"waiting_approval","message":"m"}}`))
				return
			}
			_, _ = w.Write([]byte(`{"access_token":"t","expires_in":60,"now":"` + time.Now().UTC().Format(time.RFC3339) + `"}`))
		case "/machines/agent/v1/withdraw":
			_, _ = w.Write([]byte(`{"machine_id":"m-1","state":"withdrawn"}`))
		}
	}))
	defer srv.Close()
	cl, err := New(srv.URL, "0.1.3")
	if err != nil {
		t.Fatal(err)
	}
	ctx := context.Background()
	if _, err := cl.Join(ctx, protocol.JoinRequest{JoinCode: "c", MatchCommit: "commit"}); err != nil {
		t.Fatal(err)
	}
	_, _ = cl.Token(ctx, "m-1", key) // before the reveal is set
	cl.RevealMatch("the-nonce")
	_, _ = cl.Token(ctx, "m-1", key) // waiting: carries it
	_, _ = cl.Token(ctx, "m-1", key) // still waiting: still carries it
	_ = cl.Withdraw(ctx, "m-1", key)
	mu.Lock()
	approved = true
	mu.Unlock()
	if _, err := cl.Token(ctx, "m-1", key); err != nil { // approved: carries it, and is granted
		t.Fatal(err)
	}
	cl.Forget()
	_, _ = cl.Token(ctx, "m-1", key) // after approval: no more

	join := bodies["/machines/agent/v1/join"][0]
	if join["match_commit"] != "commit" {
		t.Errorf("join body %v: want match_commit", join)
	}
	if _, has := join["match_nonce"]; has {
		t.Error("the join request carried the nonce")
	}
	want := []any{nil, "the-nonce", "the-nonce", "the-nonce", nil}
	tokens := bodies["/machines/agent/v1/token"]
	if len(tokens) != len(want) {
		t.Fatalf("%d token requests, want %d", len(tokens), len(want))
	}
	for i, w := range want {
		if got := tokens[i]["match_nonce"]; got != w {
			t.Errorf("token request %d: match_nonce %v, want %v", i, got, w)
		}
	}
	if _, has := bodies["/machines/agent/v1/withdraw"][0]["match_nonce"]; has {
		t.Error("the withdraw carried the nonce")
	}
}
