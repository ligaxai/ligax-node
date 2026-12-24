package runs

import (
	"context"
	"encoding/json"
	"os"
	"path/filepath"
	"testing"

	"github.com/ligaxai/ligax-node/protocol"
)

// The decisions writer: a second base, served by itself with no adapter.
var writer = protocol.Base{RepoID: "Qwen/Qwen3-4B-Instruct-2507", Revision: "w"}

// holdAll puts every base on the machine as fetched ones are.
func (r *serveRig) holdAll(t *testing.T, bases ...protocol.Base) {
	t.Helper()
	var list []heldBase
	for _, b := range bases {
		if err := os.MkdirAll(r.m.baseDir(b.RepoID, b.Revision), 0o700); err != nil {
			t.Fatal(err)
		}
		list = append(list, heldBase{RepoID: b.RepoID, Revision: b.Revision, ParamsB: 4})
	}
	if err := writeJSON(r.m.basesPath(), list); err != nil {
		t.Fatal(err)
	}
}

// row is one server's row in the heartbeat's models.
func (r *serveRig) row(t *testing.T, repo string) map[string]any {
	t.Helper()
	var rows []map[string]any
	if err := json.Unmarshal(r.m.Models(), &rows); err != nil {
		t.Fatal(err)
	}
	for _, row := range rows {
		if row["name"] == repo {
			return row
		}
	}
	return nil
}

// up waits until the base's server says running.
func (r *serveRig) up(t *testing.T, repo string) {
	t.Helper()
	until(t, r.m, repo+" running", func() bool { row := r.row(t, repo); return row != nil && row["state"] == "running" })
}

// sentCap is the memory_cap_bytes the base's pack was last started with.
func (r *serveRig) sentCap(t *testing.T, repo string) float64 {
	t.Helper()
	b, err := os.ReadFile(filepath.Join(r.sock, serverKey(repo), "request.json"))
	if err != nil {
		t.Fatal(err)
	}
	var req struct {
		Cap float64 `json:"memory_cap_bytes"`
	}
	_ = json.Unmarshal(b, &req)
	return req.Cap
}

func serve(base protocol.Base, gib int64, baseChat bool) protocol.ModelServe {
	return protocol.ModelServe{Base: base, Engine: "serve-vllm", MemoryBytes: gib << 30, BaseChat: baseChat}
}

// Two bases served at once, each by its own server held to its own budget; chats go to the server that
// serves their model, and stopping one leaves the other answering.
func TestTwoBasesAreServedAtOnceAndChatsGoToTheirOwnServer(t *testing.T) {
	r := newServeRig(t)
	r.holdAll(t, r.base, writer)
	if code := r.m.ModelServe(serve(r.base, 20, false)); code != "" {
		t.Fatalf("declare the adapter base: %s", code)
	}
	if code := r.m.ModelServe(serve(writer, 16, true)); code != "" {
		t.Fatalf("declare the writer: %s", code)
	}
	r.up(t, writer.RepoID) // the writer runs with no adapter: base_chat
	if row := r.row(t, r.base.RepoID); row["state"] != "idle" {
		t.Fatalf("a declared server with nothing to serve runs nothing: %v", row)
	}
	if _, _, err := r.chat(context.Background(), r.base.RepoID); refusal(err) != "not_serving" {
		t.Fatalf("a base with no adapter and no base_chat answered: %v", err)
	}
	r.m.Load(r.adapter("m-1"))
	r.running2(t, r.base.RepoID, "m-1")

	for _, model := range []string{"m-1", r.base.RepoID, writer.RepoID} {
		if parts, _, err := r.chat(context.Background(), model); err != nil || len(parts) != 4 {
			t.Fatalf("chat for %s: %v %q", model, err, parts)
		}
	}
	if got := r.sentCap(t, writer.RepoID); got != float64(16<<30) {
		t.Fatalf("the writer's pack cap = %v, want its budget", got)
	}
	if got := r.sentCap(t, r.base.RepoID); got != float64(20<<30) {
		t.Fatalf("the adapter server's pack cap = %v, want its budget", got)
	}
	if row := r.row(t, writer.RepoID); row["engine"] != "serve-vllm" || row["base_chat"] != true || row["memory_bytes"] != float64(16<<30) {
		t.Fatalf("the writer's row: %v", row)
	}
	if got := r.m.ServeInUse(); len(got) != 1 || got[0] != vllmPack {
		t.Fatalf("in use: %v (one pack, kept once)", got)
	}

	starts := r.l.starts()
	if code := r.m.ModelAction("model.stop", writer.RepoID); code != "" {
		t.Fatal(code)
	}
	until(t, r.m, "the writer stopped", func() bool { return r.row(t, writer.RepoID)["state"] == "stopped" })
	if _, _, err := r.chat(context.Background(), "m-1"); err != nil {
		t.Fatalf("the other server stopped with it: %v", err)
	}
	if r.l.starts() != starts {
		t.Fatal("stopping one server restarted another")
	}

	// The program starts again: both come back as they were, the writer still stopped.
	r.m.StopServing()
	m2 := r.manager(r.m.Dir)
	ctx, cancel := context.WithCancel(context.Background())
	defer func() { cancel(); m2.StopServing() }()
	m2.ServeResume(ctx)
	r.m = m2
	r.running2(t, r.base.RepoID, "m-1")
	if row := r.row(t, writer.RepoID); row["state"] != "stopped" || row["base_chat"] != true {
		t.Fatalf("the writer after a restart: %v", row)
	}
}

// running2 waits until one base's server runs exactly these adapters.
func (r *serveRig) running2(t *testing.T, repo string, names ...string) {
	t.Helper()
	until(t, r.m, repo+" running its adapters", func() bool {
		row := r.row(t, repo)
		if row == nil || row["state"] != "running" {
			return false
		}
		got, _ := row["adapters"].([]any)
		if len(got) != len(names) {
			return false
		}
		for i, n := range names {
			if got[i] != n {
				return false
			}
		}
		return true
	})
}

// Every way a model.serve is refused, by its code, and that a refusal changes nothing.
func TestAModelServeIsRefusedByNameWhenItCannotBeServedHere(t *testing.T) {
	other := protocol.Base{RepoID: r0, Revision: "x"}
	cases := []struct {
		name  string
		setup func(r *serveRig)
		order protocol.ModelServe
		want  string
	}{
		{"fits", nil, serve(writer, 16, true), ""},
		{"base not held", nil, serve(other, 1, false), CodeBaseMissing},
		{"no serve pack for that engine", nil, protocol.ModelServe{Base: writer, Engine: "serve-other", MemoryBytes: 1}, CodeNoEngine},
		{"a trainer is not a server", func(r *serveRig) { r.m.Packs["train-torch"] = vllmPack },
			protocol.ModelServe{Base: writer, Engine: "train-torch", MemoryBytes: 1}, CodeNoEngine},
		{"more than the machine keeps for serving", nil, serve(writer, 76, true), CodeNoMemory},
		{"budgets together too much", func(r *serveRig) { r.mustServe(t, serve(r.base, 40, false)) }, serve(writer, 40, true), CodeNoMemory},
		{"budgets together fit", func(r *serveRig) { r.mustServe(t, serve(r.base, 40, false)) }, serve(writer, 35, true), ""},
		{"the policy's cap is the room", func(r *serveRig) {
			r.m.Limits = func() *protocol.Limits { return &protocol.Limits{MemoryCap: 8 << 30} }
		}, serve(writer, 9, true), CodeNoMemory},
		{"a server made by a load takes the whole machine", func(r *serveRig) {
			r.m.Load(r.adapter("m-1"))
			r.running(t, "m-1")
		}, serve(writer, 1, true), CodeOtherBase},
		{"another revision of a served base", func(r *serveRig) { r.mustServe(t, serve(writer, 4, true)) },
			serve(protocol.Base{RepoID: writer.RepoID, Revision: "w2"}, 4, true), CodeOtherBase},
		{"no chat", func(r *serveRig) { r.m.Limits = func() *protocol.Limits { return &protocol.Limits{NoChat: true} } }, serve(writer, 1, true), CodeNoChat},
		{"paused", func(r *serveRig) { r.m.Paused = func() bool { return true } }, serve(writer, 1, true), CodePaused},
		{"barred by the list", func(r *serveRig) { r.m.Standing = func() string { return "update_needed" } }, serve(writer, 1, true), "update_needed"},
	}
	for _, c := range cases {
		t.Run(c.name, func(t *testing.T) {
			r := newServeRig(t)
			r.holdAll(t, r.base, writer, protocol.Base{RepoID: writer.RepoID, Revision: "w2"})
			if c.setup != nil {
				c.setup(r)
			}
			before := len(r.saved())
			if got := r.m.ModelServe(c.order); got != c.want {
				t.Fatalf("got %q, want %q", got, c.want)
			}
			if c.want != "" && len(r.saved()) != before {
				t.Fatalf("a refused model.serve changed the list: %+v", r.saved())
			}
		})
	}
}

const r0 = "Qwen/Qwen3-14B"

func (r *serveRig) mustServe(t *testing.T, a protocol.ModelServe) {
	t.Helper()
	if code := r.m.ModelServe(a); code != "" {
		t.Fatalf("model.serve %s: %s", a.Base.RepoID, code)
	}
}

// A load for another base beside declared servers goes to its own server only when that base was declared:
// an undeclared one would take the whole machine, which a one-server Wedge's load still gets alone.
func TestALoadBesideDeclaredServersNeedsItsBaseDeclared(t *testing.T) {
	r := newServeRig(t)
	r.holdAll(t, r.base, writer)
	r.mustServe(t, serve(writer, 16, true))
	r.up(t, writer.RepoID)
	if code := r.m.LoadRefusal(r.adapter("m-1")); code != CodeOtherBase {
		t.Fatalf("an undeclared base beside a declared one: %q", code)
	}
	r.mustServe(t, serve(r.base, 20, false))
	if code := r.m.LoadRefusal(r.adapter("m-1")); code != "" {
		t.Fatalf("a declared base: %q", code)
	}
	// The same adapter name on another base: a chat names it alone, so it is one server's.
	r.m.Load(r.adapter("m-1"))
	r.running2(t, r.base.RepoID, "m-1")
	dup := r.adapter("m-1")
	dup.Base = writer
	if code := r.m.LoadRefusal(dup); code != CodeOtherBase {
		t.Fatalf("one name on two servers: %q", code)
	}

	// model.serve again with the same values restarts nothing; a new budget restarts that server alone.
	starts := r.l.starts()
	r.mustServe(t, serve(writer, 16, true))
	r.mustServe(t, serve(r.base, 20, false))
	if r.l.starts() != starts {
		t.Fatal("an unchanged model.serve restarted a server")
	}
	r.mustServe(t, serve(writer, 12, true))
	until(t, r.m, "the writer on its new budget", func() bool {
		return r.l.starts() == starts+1 && r.row(t, writer.RepoID)["state"] == "running"
	})
	if got := r.sentCap(t, writer.RepoID); got != float64(12<<30) {
		t.Fatalf("cap after the change: %v", got)
	}
	// base_chat off with no adapter: the writer has nothing left to serve and stops; its place is kept.
	r.mustServe(t, serve(writer, 12, false))
	until(t, r.m, "the writer idle", func() bool { return r.row(t, writer.RepoID)["state"] == "idle" })
	if _, _, err := r.chat(context.Background(), writer.RepoID); refusal(err) != "not_serving" {
		t.Fatalf("the base answered with base_chat off: %v", err)
	}
}

// model.unserve stops and forgets a server, declared or made by loads, and keeps its adapters' files.
func TestUnserveStopsAndForgetsAServerAndKeepsItsFiles(t *testing.T) {
	r := newServeRig(t)
	r.holdAll(t, r.base, writer)
	if code := r.m.Unserve(writer.RepoID); code != CodeNoSuchModel {
		t.Fatalf("unserve of nothing: %q", code)
	}
	r.mustServe(t, serve(writer, 16, true))
	r.mustServe(t, serve(r.base, 20, false))
	r.m.Load(r.adapter("m-1"))
	r.running2(t, r.base.RepoID, "m-1")
	r.up(t, writer.RepoID)

	if code := r.m.Unserve(r.base.RepoID); code != "" {
		t.Fatal(code)
	}
	until(t, r.m, "the adapter server gone", func() bool { return r.row(t, r.base.RepoID) == nil })
	if _, _, err := r.chat(context.Background(), "m-1"); refusal(err) != "not_serving" {
		t.Fatalf("an unserved adapter answered: %v", err)
	}
	if !exists(filepath.Join(r.m.adapterDir("m-1"), "adapter_model.safetensors")) {
		t.Fatal("unserve deleted the adapter's files")
	}
	if _, _, err := r.chat(context.Background(), writer.RepoID); err != nil {
		t.Fatalf("the other server went too: %v", err)
	}
	if sets := r.saved(); len(sets) != 1 || sets[0].Base != writer {
		t.Fatalf("list after unserve: %+v", sets)
	}
	// Its place is free again: a declaration that did not fit beside it now does.
	if code := r.m.ModelServe(serve(r.base, 55, false)); code != "" {
		t.Fatalf("the freed budget: %q", code)
	}
}

// A machine updated from the one-server program keeps serving what it served: models/set.json is folded into
// models/sets.json at the first start, and the old file goes.
func TestTheOneServerListIsFoldedInOnTheFirstStart(t *testing.T) {
	r := newServeRig(t)
	r.m.Load(r.adapter("m-1"))
	r.running(t, "m-1")
	r.m.StopServing()
	sets := r.saved()
	if len(sets) != 1 {
		t.Fatalf("list: %+v", sets)
	}
	b, _ := json.Marshal(sets[0])
	if err := os.WriteFile(r.m.legacySetPath(), b, 0o600); err != nil {
		t.Fatal(err)
	}
	if err := os.Remove(r.m.setsPath()); err != nil {
		t.Fatal(err)
	}
	m2 := r.manager(r.m.Dir)
	ctx, cancel := context.WithCancel(context.Background())
	defer func() { cancel(); m2.StopServing() }()
	m2.ServeResume(ctx)
	r.m = m2
	r.running(t, "m-1")
	m2.Unload("m-1") // any change writes the new list
	until(t, r.m, "the old list gone", func() bool { return !exists(r.m.legacySetPath()) })
}
