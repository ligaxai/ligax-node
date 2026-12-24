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
	"strings"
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
	MatchSalt string `json:"match_salt"`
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
	// LastSeq is the highest seq the machine carried out before this order.
	LastSeq int64 `json:"last_seq"`
	// Expect is "ok" or the refusal code.
	Expect string `json:"expect"`
	Action string `json:"action,omitempty"`
}

type orderVectors struct {
	OrderKey string `json:"order_key"`
	// Storage is the only place links may point at in these cases.
	Storage Storage     `json:"storage"`
	Cases   []orderCase `json:"cases"`
}

type linkCase struct {
	Link   string `json:"link"`
	Expect string `json:"expect"` // "ok" or "bad_link"
}

type linkVectors struct {
	Storage Storage    `json:"storage"`
	Cases   []linkCase `json:"cases"`
}

const (
	machine = "m-7f3c2a"
	now     = "2026-12-17T10:01:00Z"
	issued  = `"issued_at":"2026-12-17T10:00:00Z","expires_at":"2026-12-17T10:05:00Z"`
)

func orderSeq(seq int, action, args string) string {
	return `{"v":2,"id":"o-1","seq":` + itoa(seq) + `,"machine_id":"` + machine + `","action":"` + action + `",` + issued + `,"args":` + args + `}`
}

func order(action, args string) string { return orderSeq(7, action, args) }

func itoa(n int) string { b, _ := json.Marshal(n); return string(b) }

const sha = "0000000000000000000000000000000000000000000000000000000000000000"

// The vectors' storage: one bucket on one host.
var vectorStorage = Storage{{Host: "storage.example.invalid", Name: "ligax-runs"}}

const st = "https://storage.example.invalid/ligax-runs/"

func file(name string) string {
	return `{"name":"` + name + `","link":"` + st + `bases/q/` + name + `","sha256":"` + sha + `"}`
}

func base(files ...string) string {
	return `{"repo_id":"Qwen/Qwen3-4B","revision":"1cfa9a7208912126459214e8b04321603b3df60c","files":[` + strings.Join(files, ",") + `]}`
}

var goodBase = base(file("model.safetensors"), file("config.json"), file("tokenizer.json"))

func train(b, links string) string {
	return `{"job_id":"j-1","attempt":2,"engine":"train-torch","base":` + b + `,"method":"lora","settings":{"epochs":2,"learning_rate":0.0002},"links":` + links + `}`
}

var goodLinks = `{"dataset":{"link":"` + st + `runs/j-1/train.jsonl","sha256":"` + sha + `"},"held_out":{"link":"` + st + `runs/j-1/held.jsonl","sha256":"` + sha + `"}}`

// baseFree is a train.start's args for train-decision's LightGBM trainer with this base (null: it uses none).
func baseFree(b string) string {
	return `{"job_id":"j-1","attempt":1,"engine":"train-decision","base":` + b + `,"method":"lightgbm","settings":{},"links":{"dataset":{"link":"` + st + `runs/j-1/bundle.jsonl","sha256":"` + sha + `"},"held_out":null}}`
}

// build is a build.start's args with this adapter.
func build(kind, adapter string) string {
	return `{"job_id":"j-1.build-` + kind + `","attempt":1,"engine":"train-torch","kind":"` + kind + `","base":` + goodBase + `,"adapter":` + adapter + `}`
}

func vAdapter(format string, names ...string) string {
	var fs []string
	for _, n := range names {
		fs = append(fs, `{"name":"`+n+`","link":"`+st+`adapters/j-1/`+n+`","sha256":"`+sha+`"}`)
	}
	return `{"format":"` + format + `","files":[` + strings.Join(fs, ",") + `]}`
}

func buildOrders() orderVectors {
	wedge, other := key("wedge order key"), key("someone else")
	sign := func(b string) Signed { return SignOrder(wedge, []byte(b)) }
	tampered := sign(order("recheck", `{}`))
	tampered.Order = B64.EncodeToString([]byte(order("remove", `{}`)))
	c := func(name string, s Signed, expect, action string) orderCase {
		return orderCase{Name: name, Signed: s, MachineID: machine, Now: now, LastSeq: 6, Expect: expect, Action: action}
	}
	wrongMachine := c("for another machine", sign(order("recheck", `{}`)), "wrong_machine", "")
	wrongMachine.MachineID = "m-other"
	expired := c("expired", sign(order("recheck", `{}`)), "expired", "")
	expired.Now = "2026-12-17T10:05:00Z"
	sameSeq := c("seq already carried out", sign(order("recheck", `{}`)), "old_seq", "")
	sameSeq.LastSeq = 7
	adapter := func(link, hash string) string {
		return `{"name":"a","base":{"repo_id":"Qwen/Qwen3-4B","revision":"r"},"format":"peft-safetensors","files":[` +
			`{"name":"adapter_config.json","link":"` + link + `/adapter_config.json","sha256":"` + hash + `"},` +
			`{"name":"adapter_model.safetensors","link":"` + link + `/adapter_model.safetensors","sha256":"` + hash + `"}]}`
	}
	files := func(fmt string, names ...string) string {
		var fs []string
		for _, n := range names {
			fs = append(fs, `{"name":"`+n+`","link":"`+st+`adapters/a/`+n+`","sha256":"`+sha+`"}`)
		}
		return `{"name":"a","base":{"repo_id":"Qwen/Qwen3-4B","revision":"r"},"format":"` + fmt + `","files":[` + strings.Join(fs, ",") + `]}`
	}
	return orderVectors{
		OrderKey: B64.EncodeToString(wedge.Public().(ed25519.PublicKey)),
		Storage:  vectorStorage,
		Cases: []orderCase{
			c("train.start", sign(order("train.start", train(goodBase, goodLinks))), "ok", "train.start"),
			c("held_out may be null", sign(order("train.start", `{"job_id":"j-1","attempt":1,"engine":"train-torch","base":`+goodBase+`,"method":"lora","settings":{"any_trainer_key":true},"links":{"dataset":{"link":"`+st+`runs/j-1/train.jsonl","sha256":"`+sha+`"},"held_out":null}}`)), "ok", "train.start"),
			c("prepare", sign(order("prepare", `{"base":`+goodBase+`}`)), "ok", "prepare"),
			c("adapter.delete", sign(order("adapter.delete", `{"name":"qwen3-4b-lora"}`)), "ok", "adapter.delete"),
			c("recheck", sign(order("recheck", `{}`)), "ok", "recheck"),
			c("model.stop", sign(order("model.stop", `{"name":"qwen3-4b-lora"}`)), "ok", "model.stop"),
			c("update", sign(order("update", `{"version":"0.2.0","link":"`+st+`releases/0.2.0","sha256":"`+hex.EncodeToString(make([]byte, 32))+`"}`)), "ok", "update"),
			c("adapter.load", sign(order("adapter.load", adapter(st+"adapters/a", sha))), "ok", "adapter.load"),
			c("model.serve", sign(order("model.serve", `{"base":{"repo_id":"Qwen/Qwen3-4B-Instruct-2507","revision":"r"},"engine":"serve-vllm","memory_bytes":17179869184,"base_chat":true}`)), "ok", "model.serve"),
			c("model.serve without memory_bytes", sign(order("model.serve", `{"base":{"repo_id":"Qwen/Qwen3-4B","revision":"r"},"engine":"serve-vllm","base_chat":false}`)), "bad_order", ""),
			c("model.serve memory_bytes 0", sign(order("model.serve", `{"base":{"repo_id":"Qwen/Qwen3-4B","revision":"r"},"engine":"serve-vllm","memory_bytes":0,"base_chat":false}`)), "bad_order", ""),
			c("model.serve without an engine", sign(order("model.serve", `{"base":{"repo_id":"Qwen/Qwen3-4B","revision":"r"},"engine":"","memory_bytes":1,"base_chat":false}`)), "bad_order", ""),
			c("model.serve base_chat as a string", sign(order("model.serve", `{"base":{"repo_id":"Qwen/Qwen3-4B","revision":"r"},"engine":"serve-vllm","memory_bytes":1,"base_chat":"yes"}`)), "bad_order", ""),
			c("model.unserve", sign(order("model.unserve", `{"name":"Qwen/Qwen3-4B"}`)), "ok", "model.unserve"),
			c("build.start merged", sign(order("build.start", build("merged", vAdapter("peft-safetensors", "adapter_config.json", "adapter_model.safetensors")))), "ok", "build.start"),
			c("build.start compact", sign(order("build.start", build("compact", vAdapter("peft-safetensors", "adapter_config.json", "adapter_model.safetensors")))), "ok", "build.start"),
			c("build.start unknown kind", sign(order("build.start", build("full", vAdapter("peft-safetensors", "adapter_config.json", "adapter_model.safetensors")))), "bad_order", ""),
			c("build.start of an mlx-lora adapter", sign(order("build.start", build("merged", vAdapter("mlx-lora", "adapter_config.json", "adapters.safetensors")))), "bad_order", ""),
			c("build.start adapter missing a file", sign(order("build.start", build("merged", vAdapter("peft-safetensors", "adapter_config.json")))), "bad_order", ""),
			c("build.start adapter in another bucket", sign(order("build.start", build("merged", strings.ReplaceAll(vAdapter("peft-safetensors", "adapter_config.json", "adapter_model.safetensors"), "ligax-runs", "attacker")))), "bad_link", ""),
			c("build.start attempt 0", sign(order("build.start", strings.Replace(build("merged", vAdapter("peft-safetensors", "adapter_config.json", "adapter_model.safetensors")), `"attempt":1`, `"attempt":0`, 1))), "bad_order", ""),
			c("build.start without an adapter", sign(order("build.start", `{"job_id":"j-1.build-merged","attempt":1,"engine":"train-torch","kind":"merged","base":`+goodBase+`}`)), "bad_order", ""),
			c("bytes changed after signing", tampered, "bad_signature", ""),
			c("signed by another key", SignOrder(other, []byte(order("recheck", `{}`))), "bad_signature", ""),
			c("version 1 (an M3 order)", sign(`{"v":1,"id":"o-1","machine_id":"`+machine+`","action":"recheck",`+issued+`,"args":{}}`), "bad_version", ""),
			c("version 3", sign(`{"v":3,"id":"o-1","seq":7,"machine_id":"`+machine+`","action":"recheck",`+issued+`,"args":{},"later":1}`), "bad_version", ""),
			c("no version", sign(`{"id":"o-1","seq":7,"machine_id":"`+machine+`","action":"recheck",`+issued+`,"args":{}}`), "bad_version", ""),
			c("seq missing", sign(`{"v":2,"id":"o-1","machine_id":"`+machine+`","action":"recheck",`+issued+`,"args":{}}`), "bad_order", ""),
			c("seq 0", sign(orderSeq(0, "recheck", `{}`)), "bad_order", ""),
			sameSeq,
			c("seq lower than carried out", sign(orderSeq(3, "recheck", `{}`)), "old_seq", ""),
			c("unknown field in the order", sign(`{"v":2,"id":"o-1","seq":7,"machine_id":"`+machine+`","action":"recheck",`+issued+`,"args":{},"run_as":"root"}`), "bad_order", ""),
			c("unknown field inside args", sign(order("model.stop", `{"name":"x","shell":"rm"}`)), "bad_order", ""),
			c("unknown field nested in args", sign(order("adapter.load", `{"name":"a","base":{"repo_id":"Qwen/Qwen3-4B","revision":"r","x":1},"format":"gguf-lora","files":[{"name":"a.gguf","link":"`+st+`adapters/a","sha256":"`+sha+`"}]}`)), "bad_order", ""),
			c("unknown field in a base file", sign(order("prepare", `{"base":`+base(`{"name":"model.safetensors","link":"`+st+`b/m","sha256":"`+sha+`","run":"x"}`)+`}`)), "bad_order", ""),
			c("base file field missing", sign(order("prepare", `{"base":`+base(`{"name":"model.safetensors","link":"`+st+`b/m"}`)+`}`)), "bad_order", ""),
			c("a key in other letters (base file)", sign(order("prepare", `{"base":`+base(`{"name":"model.safetensors","Name":"x.bin","link":"`+st+`b/m","sha256":"`+sha+`"}`)+`}`)), "bad_order", ""),
			c("nested field missing", sign(order("adapter.load", `{"name":"a","base":{"repo_id":"Qwen/Qwen3-4B"},"format":"gguf-lora","files":[{"name":"a.gguf","link":"`+st+`adapters/a","sha256":"`+sha+`"}]}`)), "bad_order", ""),
			c("adapter.load without a hash", sign(order("adapter.load", adapter(st+"adapters/a", ""))), "bad_order", ""),
			c("adapter.load gguf-lora", sign(order("adapter.load", files("gguf-lora", "a.gguf"))), "ok", "adapter.load"),
			c("adapter.load mlx-lora", sign(order("adapter.load", files("mlx-lora", "adapters.safetensors", "adapter_config.json"))), "ok", "adapter.load"),
			c("adapter.load missing a file", sign(order("adapter.load", files("peft-safetensors", "adapter_config.json"))), "bad_order", ""),
			c("adapter.load with a file not its format's", sign(order("adapter.load", files("peft-safetensors", "adapter_config.json", "adapters.safetensors"))), "bad_order", ""),
			c("adapter.load with an extra file", sign(order("adapter.load", files("peft-safetensors", "adapter_config.json", "adapter_model.safetensors", "x.py"))), "bad_order", ""),
			c("adapter.load gguf-lora not a .gguf", sign(order("adapter.load", files("gguf-lora", "a.bin"))), "bad_order", ""),
			c("adapter.load unknown format", sign(order("adapter.load", files("pickle", "a.bin"))), "bad_order", ""),
			c("adapter.load name is a path", sign(order("adapter.load", strings.Replace(files("gguf-lora", "a.gguf"), `"name":"a",`, `"name":"../a",`, 1))), "bad_order", ""),
			c("dataset without a hash", sign(order("train.start", train(goodBase, `{"dataset":{"link":"`+st+`runs/j-1/train.jsonl","sha256":""},"held_out":null}`))), "bad_order", ""),
			c("pickled weights in a base", sign(order("prepare", `{"base":`+base(file("pytorch_model.bin"), file("config.json"))+`}`)), "bad_order", ""),
			c("a base with no safetensors", sign(order("prepare", `{"base":`+base(file("config.json"))+`}`)), "bad_order", ""),
			c("a base with no files", sign(order("prepare", `{"base":`+base()+`}`)), "bad_order", ""),
			c("a base file name with a path", sign(order("prepare", `{"base":`+base(file("model.safetensors"), `{"name":"../x.json","link":"`+st+`b/x","sha256":"`+sha+`"}`)+`}`)), "bad_order", ""),
			c("a base file twice", sign(order("prepare", `{"base":`+base(file("model.safetensors"), file("model.safetensors"))+`}`)), "bad_order", ""),
			c("a key in other letters (top)", sign(`{"v":2,"id":"o-1","seq":7,"machine_id":"`+machine+`","action":"recheck","Action":"remove",`+issued+`,"args":{}}`), "bad_order", ""),
			c("a key in other letters (machine)", sign(`{"v":2,"id":"o-1","seq":7,"machine_id":"m-other","MACHINE_ID":"`+machine+`","action":"recheck",`+issued+`,"args":{}}`), "bad_order", ""),
			c("a key in other letters (args)", sign(order("train.stop", `{"job_id":"j-1","attempt":2,"Attempt":3}`)), "bad_order", ""),
			c("a key in other letters (nested)", sign(order("adapter.load", `{"name":"a","base":{"repo_id":"Qwen/Qwen3-4B","revision":"r","Revision":"x"},"format":"gguf-lora","files":[{"name":"a.gguf","link":"`+st+`adapters/a","sha256":"`+sha+`"}]}`)), "bad_order", ""),
			c("time not in UTC", sign(`{"v":2,"id":"o-1","seq":7,"machine_id":"`+machine+`","action":"recheck","issued_at":"2026-12-17T19:00:00+09:00","expires_at":"2026-12-17T19:05:00+09:00","args":{}}`), "bad_order", ""),
			c("offset written +00:00, not Z", sign(`{"v":2,"id":"o-1","seq":7,"machine_id":"`+machine+`","action":"recheck","issued_at":"2026-12-17T10:00:00+00:00","expires_at":"2026-12-17T10:05:00Z","args":{}}`), "bad_order", ""),
			c("issued in the future", sign(`{"v":2,"id":"o-1","seq":7,"machine_id":"`+machine+`","action":"recheck","issued_at":"2030-01-01T00:00:00Z","expires_at":"2030-01-01T00:05:00Z","args":{}}`), "not_yet", ""),
			c("http link", sign(order("update", `{"version":"0.2.0","link":"http://storage.example.invalid/ligax-runs/u","sha256":"`+sha+`"}`)), "bad_link", ""),
			c("link to another bucket on the same host", sign(order("adapter.load", adapter("https://storage.example.invalid/attacker/a", sha))), "bad_link", ""),
			c("dataset in another bucket", sign(order("train.start", train(goodBase, `{"dataset":{"link":"https://storage.example.invalid/attacker/d","sha256":"`+sha+`"},"held_out":null}`))), "bad_link", ""),
			c("base file in another bucket", sign(order("prepare", `{"base":`+base(`{"name":"model.safetensors","link":"https://storage.example.invalid/attacker/m","sha256":"`+sha+`"}`)+`}`)), "bad_link", ""),
			c("attempt 0", sign(order("train.stop", `{"job_id":"j-1","attempt":0}`)), "bad_order", ""),
			c("empty job id", sign(order("train.stop", `{"job_id":"","attempt":1}`)), "bad_order", ""),
			c("args missing", sign(`{"v":2,"id":"o-1","seq":7,"machine_id":"`+machine+`","action":"recheck",`+issued+`}`), "bad_order", ""),
			c("args null", sign(order("recheck", `null`)), "bad_order", ""),
			c("same key twice", sign(`{"v":2,"id":"o-1","seq":7,"machine_id":"m-other","machine_id":"`+machine+`","action":"recheck",`+issued+`,"args":{}}`), "bad_order", ""),
			c("wrong type", sign(order("train.stop", `{"job_id":"j-1","attempt":"2"}`)), "bad_order", ""),
			wrongMachine,
			expired,
			c("valid for too long", sign(`{"v":2,"id":"o-1","seq":7,"machine_id":"`+machine+`","action":"recheck","issued_at":"2026-12-17T10:00:00Z","expires_at":"2026-12-17T10:10:01Z","args":{}}`), "bad_order", ""),
			c("unknown action", sign(order("shell.run", `{}`)), "unknown_action", ""),
			// A trainer that uses no base (LightGBM in train-decision) is sent "base": null, and only an explicit null
			// means that: the field missing, or a base sent empty, is still refused, and so is null anywhere else.
			c("train.start base null (a base-free trainer)", sign(order("train.start", baseFree(`null`))), "ok", "train.start"),
			c("train.start base field missing", sign(order("train.start", strings.Replace(baseFree(`null`), `"base":null,`, ``, 1))), "bad_order", ""),
			c("train.start base empty, not null", sign(order("train.start", baseFree(`{"repo_id":"","revision":"","files":[]}`))), "bad_order", ""),
			c("train.start base a string", sign(order("train.start", baseFree(`""`))), "bad_order", ""),
			c("prepare base null", sign(order("prepare", `{"base":null}`)), "bad_order", ""),
			c("build.start base null", sign(order("build.start", strings.Replace(build("merged", vAdapter("peft-safetensors", "adapter_config.json", "adapter_model.safetensors")), `"base":`+goodBase, `"base":null`, 1))), "bad_order", ""),
		},
	}
}

func buildLinks() linkVectors {
	ok := func(u string) linkCase { return linkCase{Link: u, Expect: "ok"} }
	bad := func(u string) linkCase { return linkCase{Link: u, Expect: "bad_link"} }
	return linkVectors{Storage: vectorStorage, Cases: []linkCase{
		ok(st + "runs/j-1/adapter_model.safetensors?X-Goog-Signature=ab"),
		ok(st + "runs/j-1/file%20name.json"),
		bad("http://storage.example.invalid/ligax-runs/a"),
		bad("https://storage.example.invalid/attacker/a"),
		bad("https://storage.example.invalid/ligax-runs"),
		bad("https://storage.example.invalid/ligax-runs/"),
		bad("https://storage.example.invalid//ligax-runs/a"),
		bad("https://storage.example.invalid/ligax-runs/../attacker/a"),
		bad("https://storage.example.invalid/ligax-runs/x/../../attacker/a"),
		bad("https://storage.example.invalid/ligax-runs%2Fa"),
		bad("https://storage.example.invalid/attacker%2F..%2Fligax-runs/a"),
		bad("https://ligax-runs.storage.example.invalid/a"),
		bad("https://storage.example.invalid:8443/ligax-runs/a"),
		bad("https://user@storage.example.invalid/ligax-runs/a"),
		bad("https://storage.example.invalid/ligax-runs/a#frag"),
		bad("https://STORAGE.example.invalid/ligax-runs/a"),
		bad("https://storage.example.invalid/LIGAX-RUNS/a"),
		bad("https://storage.example.invalid/ligax-runs/a/./b"),
	}}
}

func buildIdentity() []identityVector {
	var out []identityVector
	for _, n := range []string{"machine a", "machine b", "machine c"} {
		k := key(n)
		pub := k.Public().(ed25519.PublicKey)
		salt := sha256.Sum256([]byte("salt for " + n))
		code, _ := MatchCode(pub, salt[:16])
		out = append(out, identityVector{Seed: hex.EncodeToString(k.Seed()), PublicKey: B64.EncodeToString(pub),
			MatchSalt: B64.EncodeToString(salt[:16]), MatchCode: code})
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

func buildWithdraw() tokenVector {
	k := key("machine a")
	nonce := B64.EncodeToString(make([]byte, 16))
	msg, _ := WithdrawProof(machine, "2026-12-17T10:00:00Z", nonce)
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
		salt, _ := B64.DecodeString(v.MatchSalt)
		if code, _ := MatchCode(parsed, salt); code != v.MatchCode {
			t.Fatalf("match code = %s, want %s", code, v.MatchCode)
		}
		other := append([]byte{}, salt...)
		other[0] ^= 1
		if code, _ := MatchCode(parsed, other); code == v.MatchCode {
			t.Fatal("the salt does not change the code")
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

func expect(m string, at time.Time, last int64, storage Storage) Expect {
	return Expect{MachineID: m, Now: at, LastSeq: last, Storage: storage}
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
			o, err := VerifyOrder(pub, c.Signed, expect(c.MachineID, at, c.LastSeq, vs.Storage))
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
	if _, err := MatchCode(make([]byte, 31), make([]byte, 16)); err == nil {
		t.Fatal("31-byte key accepted")
	}
	if _, err := MatchCode(make([]byte, 32), make([]byte, 15)); err == nil {
		t.Fatal("15-byte salt accepted")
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
	o, err := VerifyOrder(pub, vs.Cases[0].Signed, expect(machine, at, 6, vs.Storage))
	if err != nil {
		t.Fatal(err)
	}
	a := o.Args.(*TrainStart)
	if a.Attempt != 2 || a.Base.RepoID != "Qwen/Qwen3-4B" || len(a.Base.Files) != 3 || a.Links.HeldOut == nil ||
		a.Links.Dataset.SHA256 != sha || a.Settings["epochs"] != float64(2) || o.Seq != 7 {
		t.Fatalf("order = %+v, args = %+v", o, a)
	}
}

// A base-free train.start reads as no base at all, not as an empty one a run would fetch into a folder.
func TestABaseFreeTrainStartHasNoBase(t *testing.T) {
	var vs orderVectors
	golden(t, "orders.json", buildOrders(), &vs)
	pub, _ := ParsePublicKey(vs.OrderKey)
	at, _ := time.Parse(time.RFC3339, now)
	for _, c := range vs.Cases {
		if c.Name != "train.start base null (a base-free trainer)" {
			continue
		}
		o, err := VerifyOrder(pub, c.Signed, expect(machine, at, 6, vs.Storage))
		if err != nil {
			t.Fatal(err)
		}
		if a := o.Args.(*TrainStart); a.Base != nil || a.Method != "lightgbm" || a.Engine != "train-decision" {
			t.Fatalf("args = %+v", a)
		}
		return
	}
	t.Fatal("no base-free case in orders.json")
}

func TestLinkVectors(t *testing.T) {
	var vs linkVectors
	golden(t, "links.json", buildLinks(), &vs)
	for _, c := range vs.Cases {
		err := CheckLink("link", c.Link, vs.Storage)
		var r *Refusal
		switch {
		case c.Expect == "ok" && err != nil:
			t.Errorf("%s refused: %v", c.Link, err)
		case c.Expect != "ok" && (!errors.As(err, &r) || r.Code != c.Expect):
			t.Errorf("%s: err = %v, want %s", c.Link, err, c.Expect)
		}
	}
	if CheckLink("link", st+"a", nil) == nil {
		t.Error("an empty storage list allowed a link")
	}
}

func TestWithdrawVector(t *testing.T) {
	var v tokenVector
	golden(t, "withdraw.json", buildWithdraw(), &v)
	msg, err := WithdrawProof(v.MachineID, v.At, v.Nonce)
	if err != nil || string(msg) != v.Message {
		t.Fatalf("message = %q, want %q", msg, v.Message)
	}
	seed, _ := hex.DecodeString(v.Seed)
	sig, _ := B64.DecodeString(v.Signature)
	pub := ed25519.NewKeyFromSeed(seed).Public().(ed25519.PublicKey)
	if !ed25519.Verify(pub, msg, sig) {
		t.Fatal("the vector's signature does not verify")
	}
	// A token proof is never a withdraw proof, and the other way round.
	token, _ := TokenProof(v.MachineID, v.At, v.Nonce)
	if ed25519.Verify(pub, token, sig) {
		t.Fatal("a withdraw signature verifies as a token proof")
	}
	if _, err := WithdrawProof(v.MachineID, "2026-12-17T10:00:00Z\nx", v.Nonce); err == nil {
		t.Fatal("a part with a line break was accepted")
	}
}

// TestMatchV3Vector reads match-v3.json as Wedge wrote it (lane 1, services/platform-ft/tests/vectors): the
// file is not rebuilt by -update, so both sides are held to the same bytes.
func TestMatchV3Vector(t *testing.T) {
	b, err := os.ReadFile(filepath.Join("testdata", "vectors", "match-v3.json"))
	if err != nil {
		t.Fatal(err)
	}
	var v struct {
		Seed      string `json:"seed_hex"`
		PublicKey string `json:"public_key"`
		Salt      string `json:"match_salt"`
		Nonce     string `json:"match_nonce"`
		CommitHex string `json:"commit_message_hex"`
		Commit    string `json:"match_commit"`
		CodeV2    string `json:"match_code_v2"`
		CodeV3    string `json:"match_code_v3"`
	}
	if err := json.Unmarshal(b, &v); err != nil {
		t.Fatal(err)
	}
	seed, _ := hex.DecodeString(v.Seed)
	pub := ed25519.NewKeyFromSeed(seed).Public().(ed25519.PublicKey)
	if B64.EncodeToString(pub) != v.PublicKey {
		t.Fatal("public key does not match the seed")
	}
	salt, _ := B64.DecodeString(v.Salt)
	nonce, _ := B64.DecodeString(v.Nonce)
	msg, _ := hex.DecodeString(v.CommitHex)
	if want := append([]byte("ligax-node match commit v3\n"), nonce...); string(msg) != string(want) {
		t.Fatal("the commit's message is not the label then the nonce")
	}
	if c, err := MatchCommit(nonce); err != nil || c != v.Commit {
		t.Fatalf("commit = %q, %v; want %q", c, err, v.Commit)
	}
	if c, err := MatchCodeV3(pub, salt, nonce); err != nil || c != v.CodeV3 {
		t.Fatalf("v3 code = %q, %v; want %q", c, err, v.CodeV3)
	}
	if c, err := MatchCode(pub, salt); err != nil || c != v.CodeV2 {
		t.Fatalf("v2 code = %q, %v; want %q", c, err, v.CodeV2)
	}
	if _, err := MatchCommit(nonce[:31]); err == nil {
		t.Fatal("a short nonce was committed to")
	}
	if _, err := MatchCodeV3(pub, salt, append(nonce, 0)); err == nil {
		t.Fatal("a long nonce made a code")
	}
}
