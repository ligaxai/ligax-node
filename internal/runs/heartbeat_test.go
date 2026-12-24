package runs

import (
	"reflect"
	"testing"

	"github.com/ligaxai/ligax-node/protocol"
)

func TestTheReserveIsThePolicysWhenItKeepsMoreElseLigaXsOwn(t *testing.T) {
	cases := []struct {
		name    string
		fixed   int
		policy  func() int
		want    int
		capWant int64 // idleCap on 100 GiB: the reserve plus 5% stays free
	}{
		{"LigaX's own", 0, nil, 20, 75 << 30},
		{"the policy keeps more", 20, func() int { return 30 }, 30, 65 << 30},
		{"the policy says nothing", 20, func() int { return 0 }, 20, 75 << 30},
		{"a nonsense fixed value", 150, nil, 20, 75 << 30},
	}
	for _, c := range cases {
		t.Run(c.name, func(t *testing.T) {
			m := &Manager{ReservePct: c.fixed, Reserve: c.policy,
				Memory: func() (uint64, uint64, bool) { return 100 << 30, 80 << 30, true }}
			if got := m.MemoryReservePct(); got != c.want {
				t.Fatalf("reserve = %d, want %d", got, c.want)
			}
			if got := m.idleCap(); got != c.capWant {
				t.Fatalf("room = %d GiB, want %d", got>>30, c.capWant>>30)
			}
			if g := m.guardFor(&active{}); g == nil || g.ReservePct != c.want {
				t.Fatalf("the guard keeps %+v", g)
			}
		})
	}
}

func TestTheHeartbeatSaysWhatEachPackDoesHere(t *testing.T) {
	packs := map[string]string{"train-torch": "t", "serve-vllm": "s", "train-decision": "d", "serve-llamacpp": "l"}
	cases := []struct {
		name     string
		launcher Launcher
		want     []protocol.EngineUse
	}{
		{"no launcher: nothing runs here", nil, nil},
		{"a launcher that trains only (a Mac today)", &fakeLauncher{}, []protocol.EngineUse{
			{Engine: "train-decision", Kind: "train", Builds: []string{}},
			{Engine: "train-torch", Kind: "train", Builds: []string{"merged"}},
		}},
		{"a launcher that serves (Linux)", &serveLauncherFake{}, []protocol.EngineUse{
			{Engine: "serve-llamacpp", Kind: "serve", Serves: nil},
			{Engine: "serve-vllm", Kind: "serve", Serves: []string{"peft-safetensors"}, ServesBase: true},
			{Engine: "train-decision", Kind: "train", Builds: []string{}},
			{Engine: "train-torch", Kind: "train", Builds: []string{"merged"}},
		}},
	}
	for _, c := range cases {
		t.Run(c.name, func(t *testing.T) {
			m := &Manager{Packs: packs, Launcher: c.launcher}
			got := m.Engines()
			for i := range got { // nil and empty say the same on the wire (omitempty)
				if len(got[i].Builds) == 0 && got[i].Kind == "train" {
					got[i].Builds = []string{}
				}
			}
			if !reflect.DeepEqual(got, c.want) {
				t.Fatalf("engines:\n%+v\nwant\n%+v", got, c.want)
			}
		})
	}
}

// serve_memory says the room and what declared servers take of it, stopped ones too, and that a server made
// by a load alone has the machine to itself.
func TestServeMemoryCountsDeclaredBudgetsAndSaysWhenOneServerHasTheMachine(t *testing.T) {
	r := newServeRig(t)
	r.holdAll(t, r.base, writer)
	if got := r.m.ServeMemory(); got == nil || got.RoomBytes != 75<<30 || got.CommittedBytes != 0 || got.Exclusive {
		t.Fatalf("empty: %+v", got)
	}
	r.mustServe(t, serve(writer, 16, true))
	r.mustServe(t, serve(r.base, 20, false))
	if code := r.m.ModelAction("model.stop", writer.RepoID); code != "" {
		t.Fatal(code)
	}
	if got := r.m.ServeMemory(); got.CommittedBytes != 36<<30 || got.Exclusive {
		t.Fatalf("declared: %+v", got)
	}
	r.m.Unserve(writer.RepoID)
	r.m.Unserve(r.base.RepoID)
	until(t, r.m, "nothing served", func() bool { return len(r.saved()) == 0 })
	r.m.Load(r.adapter("m-1"))
	r.running(t, "m-1")
	if got := r.m.ServeMemory(); got.CommittedBytes != 0 || !got.Exclusive {
		t.Fatalf("a load alone: %+v", got)
	}
	r.m.Memory = func() (uint64, uint64, bool) { return 0, 0, false }
	if got := r.m.ServeMemory(); got != nil {
		t.Fatalf("memory unreadable: %+v", got)
	}
}
