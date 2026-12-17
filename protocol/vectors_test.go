package protocol

import (
	"crypto/ed25519"
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"errors"
	"flag"
	"os"
	"path/filepath"
	"testing"
	"time"
)

// go test ./protocol -update rewrites testdata/vectors from fixed seeds. Wedge's tests read the same
// files, so a change here is a protocol change: say so in the PR.
var update = flag.Bool("update", false, "rewrite the test vectors")

func key(name string) ed25519.PrivateKey {
	seed := sha256.Sum256([]byte("ligax-node test vector key: " + name))
	return ed25519.NewKeyFromSeed(seed[:])
}

type identityVector struct {
	Seed      string `json:"seed_hex"`
	PublicKey string `json:"public_key"`
	MatchCode string `json:"match_code"`
}

type tokenVector struct {
	Seed      string `json:"seed_hex"`
	MachineID string `json:"machine_id"`
	At        string `json:"at"`
	Nonce     string `json:"nonce"`
	Message   string `json:"message"`
	Signature string `json:"signature"`
}

type orderCase struct {
	Name      string `json:"name"`
	Signed    Signed `json:"signed"`
	MachineID string `json:"machine_id"`
	Now       string `json:"now"`
	// Expect is "ok" or the refusal code.
	Expect string `json:"expect"`
	Action string `json:"action,omitempty"`
}

type orderVectors struct {
	OrderKey string      `json:"order_key"`
	Cases    []orderCase `json:"cases"`
}

const (
	machine = "m-7f3c2a"
	now     = "2026-12-17T10:01:00Z"
	issued  = `"issued_at":"2026-12-17T10:00:00Z","expires_at":"2026-12-17T10:05:00Z"`
)

func order(action, args string) string {
	return `{"v":1,"id":"o-1","machine_id":"` + machine + `","action":"` + action + `",` + issued + `,"args":` + args + `}`
}

const trainArgs = `{"job_id":"j-1","attempt":2,"engine":"train-torch","base":{"repo_id":"Qwen/Qwen3-4B","revision":"1cfa9a7208912126459214e8b04321603b3df60c"},"method":"lora","settings":{"epochs":2,"learning_rate":0.0002},"links":{"dataset":"https://example.invalid/d","held_out":"https://example.invalid/h","events":"https://example.invalid/e","uploads":"https://example.invalid/u"}}`

func buildOrders() orderVectors {
	wedge, other := key("wedge order key"), key("someone else")
	sign := func(b string) Signed { return SignOrder(wedge, []byte(b)) }
	tampered := sign(order("recheck", `{}`))
	tampered.Order = B64.EncodeToString([]byte(order("remove", `{}`)))
	c := func(name string, s Signed, expect, action string) orderCase {
		return orderCase{Name: name, Signed: s, MachineID: machine, Now: now, Expect: expect, Action: action}
	}
	wrongMachine := c("for another machine", sign(order("recheck", `{}`)), "wrong_machine", "")
	wrongMachine.MachineID = "m-other"
	expired := c("expired", sign(order("recheck", `{}`)), "expired", "")
	expired.Now = "2026-12-17T10:05:00Z"
	return orderVectors{
		OrderKey: B64.EncodeToString(wedge.Public().(ed25519.PublicKey)),
		Cases: []orderCase{
			c("train.start", sign(order("train.start", trainArgs)), "ok", "train.start"),
			c("held_out may be null", sign(order("train.start", `{"job_id":"j-1","attempt":1,"engine":"train-torch","base":{"repo_id":"Qwen/Qwen3-4B","revision":"r"},"method":"lora","settings":{"any_trainer_key":true},"links":{"dataset":"https://example.invalid/d","held_out":null,"events":"https://example.invalid/e","uploads":"https://example.invalid/u"}}`)), "ok", "train.start"),
			c("recheck", sign(order("recheck", `{}`)), "ok", "recheck"),
			c("model.stop", sign(order("model.stop", `{"name":"qwen3-4b-lora"}`)), "ok", "model.stop"),
			c("update", sign(order("update", `{"version":"0.2.0","link":"https://example.invalid/u","sha256":"`+hex.EncodeToString(make([]byte, 32))+`"}`)), "ok", "update"),
			c("bytes changed after signing", tampered, "bad_signature", ""),
			c("signed by another key", SignOrder(other, []byte(order("recheck", `{}`))), "bad_signature", ""),
			c("unknown field in the order", sign(`{"v":1,"id":"o-1","machine_id":"`+machine+`","action":"recheck",`+issued+`,"args":{},"run_as":"root"}`), "bad_order", ""),
			c("unknown field inside args", sign(order("model.stop", `{"name":"x","shell":"rm"}`)), "bad_order", ""),
			c("unknown field nested in args", sign(order("adapter.load", `{"name":"a","base":{"repo_id":"Qwen/Qwen3-4B","revision":"r","x":1},"format":"peft-safetensors","link":"https://example.invalid/a"}`)), "bad_order", ""),
			c("nested field missing", sign(order("adapter.load", `{"name":"a","base":{"repo_id":"Qwen/Qwen3-4B"},"format":"peft-safetensors","link":"https://example.invalid/a"}`)), "bad_order", ""),
			c("args missing", sign(`{"v":1,"id":"o-1","machine_id":"`+machine+`","action":"recheck",`+issued+`}`), "bad_order", ""),
			c("args null", sign(order("recheck", `null`)), "bad_order", ""),
			c("same key twice", sign(`{"v":1,"id":"o-1","machine_id":"m-other","machine_id":"`+machine+`","action":"recheck",`+issued+`,"args":{}}`), "bad_order", ""),
			c("wrong type", sign(order("train.stop", `{"job_id":"j-1","attempt":"2"}`)), "bad_order", ""),
			wrongMachine,
			expired,
			c("valid for too long", sign(`{"v":1,"id":"o-1","machine_id":"`+machine+`","action":"recheck","issued_at":"2026-12-17T10:00:00Z","expires_at":"2026-12-17T10:10:01Z","args":{}}`), "bad_order", ""),
			c("unknown action", sign(order("shell.run", `{}`)), "unknown_action", ""),
			c("version 2", sign(`{"v":2,"id":"o-1","machine_id":"`+machine+`","action":"recheck",`+issued+`,"args":{}}`), "bad_version", ""),
		},
	}
}

func buildIdentity() []identityVector {
	var out []identityVector
	for _, n := range []string{"machine a", "machine b", "machine c"} {
		k := key(n)
		pub := k.Public().(ed25519.PublicKey)
		code, _ := MatchCode(pub)
		out = append(out, identityVector{Seed: hex.EncodeToString(k.Seed()), PublicKey: B64.EncodeToString(pub), MatchCode: code})
	}
	return out
}

func buildToken() tokenVector {
	k := key("machine a")
	nonce := B64.EncodeToString(make([]byte, 16))
	msg, _ := TokenProof(machine, "2026-12-17T10:00:00Z", nonce)
	return tokenVector{Seed: hex.EncodeToString(k.Seed()), MachineID: machine, At: "2026-12-17T10:00:00Z", Nonce: nonce,
		Message: string(msg), Signature: B64.EncodeToString(ed25519.Sign(k, msg))}
}

func golden(t *testing.T, name string, built any, into any) {
	t.Helper()
	path := filepath.Join("testdata", "vectors", name)
	if *update {
		b, _ := json.MarshalIndent(built, "", "  ")
		if err := os.WriteFile(path, append(b, '\n'), 0o644); err != nil {
			t.Fatal(err)
		}
	}
	b, err := os.ReadFile(path)
	if err != nil {
		t.Fatalf("%v (run: go test ./protocol -update)", err)
	}
	if err := json.Unmarshal(b, into); err != nil {
		t.Fatal(err)
	}
}

func TestIdentityVectors(t *testing.T) {
	var vs []identityVector
	golden(t, "identity.json", buildIdentity(), &vs)
	for _, v := range vs {
		seed, _ := hex.DecodeString(v.Seed)
		pub := ed25519.NewKeyFromSeed(seed).Public().(ed25519.PublicKey)
		if B64.EncodeToString(pub) != v.PublicKey {
			t.Fatalf("public key for seed %s", v.Seed)
		}
		parsed, err := ParsePublicKey(v.PublicKey)
		if err != nil {
			t.Fatal(err)
		}
		if code, _ := MatchCode(parsed); code != v.MatchCode {
			t.Fatalf("match code = %s, want %s", code, v.MatchCode)
		}
	}
}

func TestTokenVector(t *testing.T) {
	var v tokenVector
	golden(t, "token.json", buildToken(), &v)
	msg, err := TokenProof(v.MachineID, v.At, v.Nonce)
	if err != nil || string(msg) != v.Message {
		t.Fatalf("message = %q, want %q", msg, v.Message)
	}
	seed, _ := hex.DecodeString(v.Seed)
	sig, _ := B64.DecodeString(v.Signature)
	if !ed25519.Verify(ed25519.NewKeyFromSeed(seed).Public().(ed25519.PublicKey), msg, sig) {
		t.Fatal("signature does not verify")
	}
	if _, err := TokenProof("m\nx", v.At, v.Nonce); err == nil {
		t.Fatal("a line break in a part must be refused")
	}
}

func TestOrderVectors(t *testing.T) {
	var vs orderVectors
	golden(t, "orders.json", buildOrders(), &vs)
	pub, err := ParsePublicKey(vs.OrderKey)
	if err != nil {
		t.Fatal(err)
	}
	for _, c := range vs.Cases {
		t.Run(c.Name, func(t *testing.T) {
			at, _ := time.Parse(time.RFC3339, c.Now)
			o, err := VerifyOrder(pub, c.Signed, c.MachineID, at)
			if c.Expect == "ok" {
				if err != nil {
					t.Fatalf("refused: %v", err)
				}
				if o.Action != c.Action || o.Args == nil {
					t.Fatalf("order = %+v", o)
				}
				return
			}
			var r *Refusal
			if !errors.As(err, &r) || r.Code != c.Expect {
				t.Fatalf("err = %v, want refusal %s", err, c.Expect)
			}
		})
	}
}

func TestMatchCodeRefusesWrongSize(t *testing.T) {
	if _, err := MatchCode(make([]byte, 31)); err == nil {
		t.Fatal("31-byte key accepted")
	}
	if _, err := ParsePublicKey(B64.EncodeToString(make([]byte, 33))); err == nil {
		t.Fatal("33-byte key accepted")
	}
}

func TestTrainStartArgsAreReadable(t *testing.T) {
	var vs orderVectors
	golden(t, "orders.json", buildOrders(), &vs)
	pub, _ := ParsePublicKey(vs.OrderKey)
	at, _ := time.Parse(time.RFC3339, now)
	o, err := VerifyOrder(pub, vs.Cases[0].Signed, machine, at)
	if err != nil {
		t.Fatal(err)
	}
	a := o.Args.(*TrainStart)
	if a.Attempt != 2 || a.Base.RepoID != "Qwen/Qwen3-4B" || a.Links.HeldOut == nil || a.Settings["epochs"] != float64(2) {
		t.Fatalf("args = %+v", a)
	}
}
