package runs

// What the heartbeat says about this machine that Wedge used to assume (M3b of the retire-old-worker lane): the
// memory guard's reserve, the room kept for model servers, and what each pack does here. Additive fields: a Wedge
// that does not read them is unchanged, and one that does stops hard-coding 0.25 and the serve pack's name.

import (
	"sort"
	"strings"

	"github.com/ligaxai/ligax-node/internal/guard"
	"github.com/ligaxai/ligax-node/protocol"
)

// reservePct is the guard's reserve now: the policy file's when it keeps more, else ReservePct, else the default.
func (m *Manager) reservePct() int {
	pct := m.ReservePct
	if m.Reserve != nil {
		if p := m.Reserve(); p > 0 {
			pct = p
		}
	}
	if pct <= 0 || pct >= 100 {
		return guard.DefaultReservePct
	}
	return pct
}

// MemoryReservePct is the heartbeat's memory_reserve_pct.
func (m *Manager) MemoryReservePct() int { return m.reservePct() }

// ServeMemory is the heartbeat's serve_memory; nil when memory cannot be read (no room is worked out then, and
// one server at a time is all that is taken: placeRefusal).
func (m *Manager) ServeMemory() *protocol.ServeMemory {
	room := m.idleCap()
	if room <= 0 {
		return nil
	}
	s := m.sv()
	s.mu.Lock()
	defer s.mu.Unlock()
	out := &protocol.ServeMemory{RoomBytes: room}
	for _, b := range s.servers {
		switch {
		case b.set == nil:
		case b.set.declared():
			out.CommittedBytes += b.set.MemoryBytes
		default:
			out.Exclusive = true
		}
	}
	return out
}

// Engines is the heartbeat's engines: each pack this machine has, and what it does here. A serve pack is listed
// only where the machine serves (a launcher that runs servers); a trainer wherever packs run.
func (m *Manager) Engines() []protocol.EngineUse {
	if m.Launcher == nil {
		return nil
	}
	_, serves := m.Launcher.(serveLauncher)
	formats := map[string][]string{}
	for f, eng := range serveEngine {
		formats[eng] = append(formats[eng], f)
	}
	var out []protocol.EngineUse
	for _, eng := range sortedKeys(m.packs()) {
		switch {
		case strings.HasPrefix(eng, "serve-") && serves:
			f := append([]string(nil), formats[eng]...)
			sort.Strings(f)
			out = append(out, protocol.EngineUse{Engine: eng, Kind: "serve", Serves: f, ServesBase: baseEngines[eng]})
		case strings.HasPrefix(eng, "train-"):
			out = append(out, protocol.EngineUse{Engine: eng, Kind: "train", Builds: append([]string(nil), buildKinds[eng]...)})
		}
	}
	return out
}
