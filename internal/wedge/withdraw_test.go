package wedge

import (
	"context"
	"crypto/ed25519"
	"encoding/json"
	"net/http"
	"net/http/httptest"
	"testing"
	"time"

	"github.com/ligaxai/ligax-node/protocol"
)

func TestWithdrawSignsItsOwnProofAndReadsWedgesAnswers(t *testing.T) {
	pub, key, _ := ed25519.GenerateKey(nil)
	cases := []struct {
		status   int
		code     string
		wantNil  bool
		wantCode string
	}{
		{200, "", true, ""},
		{403, protocol.CodeRemoved, true, ""},  // already gone: what a withdraw is for
		{403, protocol.CodeRejected, true, ""}, // reserved, treated as removed
		{409, protocol.CodeApproved, false, protocol.CodeApproved},
		{404, "", false, "http_404"},
	}
	for _, c := range cases {
		srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			if r.URL.Path != "/machines/agent/v1/withdraw" {
				t.Errorf("path %s", r.URL.Path)
			}
			var req protocol.TokenRequest
			_ = json.NewDecoder(r.Body).Decode(&req)
			proof, _ := protocol.WithdrawProof(req.MachineID, req.At, req.Nonce)
			sig, _ := protocol.B64.DecodeString(req.Signature)
			if !ed25519.Verify(pub, proof, sig) {
				t.Error("the request is not signed over the withdraw proof")
			}
			if token, _ := protocol.TokenProof(req.MachineID, req.At, req.Nonce); ed25519.Verify(pub, token, sig) {
				t.Error("a withdraw signature verifies as a token proof")
			}
			w.Header().Set("Content-Type", "application/json")
			w.WriteHeader(c.status)
			if c.code != "" {
				_, _ = w.Write([]byte(`{"error":{"code":"` + c.code + `","message":"m"}}`))
			} else if c.status == 200 {
				_, _ = w.Write([]byte(`{"machine_id":"m-1","state":"withdrawn"}`))
			}
		}))
		cl, err := New(srv.URL, "0.1.2")
		if err != nil {
			t.Fatal(err)
		}
		err = cl.Withdraw(context.Background(), "m-1", key)
		if c.wantNil && err != nil {
			t.Errorf("%d %s: got %v, want nil", c.status, c.code, err)
		}
		if !c.wantNil && Code(err) != c.wantCode {
			t.Errorf("%d %s: got code %q, want %q", c.status, c.code, Code(err), c.wantCode)
		}
		srv.Close()
	}
}

func TestWithdrawGivesUpWhenItsContextEnds(t *testing.T) {
	_, key, _ := ed25519.GenerateKey(nil)
	release := make(chan struct{})
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		select { // a Wedge that never answers, until the test ends
		case <-r.Context().Done():
		case <-release:
		}
	}))
	defer srv.Close()
	defer close(release)
	cl, _ := New(srv.URL, "0.1.2")
	ctx, cancel := context.WithTimeout(context.Background(), 100*time.Millisecond)
	defer cancel()
	start := time.Now()
	if err := cl.Withdraw(ctx, "m-1", key); err == nil || Code(err) == protocol.CodeApproved {
		t.Fatalf("a Wedge that never answers: got %v, want a plain error (the join is then deleted)", err)
	}
	if time.Since(start) > 2*time.Second {
		t.Fatal("the withdraw did not give up when its context ended")
	}
}
