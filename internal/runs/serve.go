package runs

// Serving (M5c): the machine's model servers for chats that come down the relay. Since the retire-old-worker
// lane's M2 a machine runs several at once, one per base (by repo id), each holding every adapter loaded for its
// base (vLLM serves many LoRAs on one base). The pack keeps no route that loads an adapter (R3.2,
// engine/SPEC.md), so a load or an unload changes that base's set and restarts that server alone (M5-D2): its
// new chats wait while it drains and starts again, answers in flight finish first, and the other servers are
// not touched.
//
// A server made by adapter.load alone (a Wedge that knows one server) has no memory budget: it takes the whole
// machine, as before, so any other base is refused `other_base`. A server declared by model.serve carries its
// budget (the base's memory need, from Wedge's catalogue): its pack is held to it, and a declaration is refused
// `no_memory` when the budgets together would pass what the machine keeps for serving (idleCap: its memory less
// the guard's reserve, and no more than its policy's cap). A declared server lives until model.unserve; one made
// by a load lives while it has adapters.
//
// What the machine serves is kept on disk (models/sets.json, which replaced the one-server models/set.json:
// read once and folded in), so after a crash, a restart of the program or a reboot the servers come back with
// the same adapters without anyone acting (M5-D7, AT-8).
//
// On Linux each pack is a container with no network: it answers on a Unix socket in a folder mounted for it
// alone, and the program talks to that socket only, on the one chat route.

import (
	"bufio"
	"context"
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"net"
	"net/http"
	"os"
	"path/filepath"
	"slices"
	"sort"
	"strings"
	"sync"
	"time"

	"github.com/ligaxai/ligax-node/engine"
	"github.com/ligaxai/ligax-node/protocol"
)

// Codes a refused adapter.load, adapter.*, model.* or model.serve is reported with.
const (
	CodeNoChat      = "no_chat"      // the machine's own policy allows no chat
	CodeBaseMissing = "base_missing" // the base is not on this machine: Wedge sends `prepare` first
	// CodeOtherBase: a server that takes the whole machine (made by adapter.load, with no budget) is in the way,
	// or would be; or this machine serves another revision of the same base (servers are kept by repo id, which
	// is what a chat names).
	CodeOtherBase   = "other_base"
	CodeNoSuchModel = "no_such_model" // model.* for a server this machine does not run
	// CodeNoMemory: the declared servers' budgets together would pass what this machine keeps for serving.
	CodeNoMemory = "no_memory"
)

// serveEngine is the pack that serves each adapter format here. Mac and CPU machines serve GGUF through
// serve-llamacpp once Wedge converts adapters for them (M5f); until then only peft-safetensors is served, on
// Linux with NVIDIA (M5-D1).
var serveEngine = map[string]string{protocol.FormatPEFT: "serve-vllm"}

// baseEngines are the serve packs that serve a base with no adapter at all (model.serve base_chat): vLLM answers
// to the base's repo id whether or not it holds LoRAs.
var baseEngines = map[string]bool{"serve-vllm": true}

const (
	// serveReadyWait is how long a server has to say ready: vLLM reads the base and profiles the GPU, which
	// on a large base takes minutes.
	serveReadyWait = 20 * time.Minute
	// drainWait is how long answers in flight get to finish before a restart, as long as a pack gets to stop.
	drainWait = engine.StopGrace
	// restartMin and restartMax bound the wait before a server that ended by itself is started again.
	restartMin = 10 * time.Second
	restartMax = 5 * time.Minute
	// maxChatLine is the longest line read from the model server's answer.
	maxChatLine = 4 << 20
)

// ChatWait is how long a chat waits for the server to be ready (starting, or restarting for a load), and
// WaitEvery how often it tells the relay meanwhile that it is alive: well inside the relay's 5 minutes of
// silence. Variables for tests.
var (
	ChatWait  = 10 * time.Minute
	WaitEvery = 30 * time.Second
)

// modelSet is what one server serves, kept across restarts.
type modelSet struct {
	Base     protocol.Base `json:"base"`
	Engine   string        `json:"engine"`
	Adapters []setAdapter  `json:"adapters"`
	// Stopped: model.stop. It stays stopped across restarts until model.start.
	Stopped bool `json:"stopped,omitempty"`
	// MemoryBytes is the budget model.serve gave; 0 for a server made by adapter.load alone, which takes the
	// whole machine as a one-server program's did.
	MemoryBytes int64 `json:"memory_bytes,omitempty"`
	// BaseChat: the base answers chats by its repo id with no adapter loaded (model.serve base_chat).
	BaseChat bool `json:"base_chat,omitempty"`
}

type setAdapter struct {
	Name   string          `json:"name"`
	Format string          `json:"format"`
	Files  []protocol.File `json:"files"` // names and hashes; links are dropped, they expire
}

func (s *modelSet) has(name string) bool {
	for _, a := range s.Adapters {
		if a.Name == name {
			return true
		}
	}
	return false
}

// declared: model.serve made it, and only model.unserve ends it.
func (s *modelSet) declared() bool { return s.MemoryBytes > 0 }

// serves says whether a server should run for this set: it has adapters, or its base answers by itself. A set
// with neither is a declared server waiting for its first adapter, and runs nothing.
func (s *modelSet) serves() bool { return len(s.Adapters) > 0 || s.BaseChat }

// answers says whether a chat may name this model: one of its adapters, or its base by repo id while it serves
// any adapter or base chat is on (the pack's router answers to both). The base is what a version is compared
// with in an evaluation; without base_chat a server runs only for adapters, so the base alone is never
// started for a chat.
func (s *modelSet) answers(name string) bool {
	return s.has(name) || (name != "" && name == s.Base.RepoID && s.serves())
}

// modelServer is one start of a serving pack.
type modelServer struct {
	run      *engine.Run
	ref      string // the pack, kept by Prune while it runs
	name     string // its container
	names    map[string]bool
	baseChat bool          // started with base_chat: the base answers with no adapter
	ready    chan struct{} // closed once the pack said ready
	done     chan struct{} // closed once it ended
	client   *http.Client  // to its socket
}

// answers says whether this start of the server takes a chat for model (base is its set's repo id).
func (ms *modelServer) answers(model, base string) bool {
	return ms.names[model] || (model == base && (len(ms.names) > 0 || ms.baseChat))
}

// serveLauncher is a launcher that can run a model server: Docker on Linux. A Mac's and a Windows machine's
// native packs serve from stage 3 (lane 2), once Wedge converts adapters to GGUF (M5f).
type serveLauncher interface {
	ServeCommand(image, name string, mounts []Mount) ([]string, error)
}

// baseServer is one base's server: what should run, and what runs.
type baseServer struct {
	set      *modelSet    // what should run; nil: nothing (the entry goes once cur is gone too)
	cur      *modelServer // what runs, or is starting
	draining bool         // a restart is coming: its new chats wait
	inflight int
	crashes  int
}

// serving is the Manager's serving state. One lock (mu) for all servers, and one change at a time (opMu)
// across all of them: a load for one base waits while another's server starts. Simple and safe; starts are
// rare and every chat on a running server goes on meanwhile.
type serving struct {
	mu       sync.Mutex
	servers  map[string]*baseServer // by base repo id: what a chat and model.* name
	idle     *sync.Cond             // signalled when any server's inflight drops
	changed  chan struct{}
	ctx      context.Context       // the program's, from ServeResume
	opMu     sync.Mutex            // one change at a time: a load's fetch and restart, an unload, a delete
	pending  map[protocol.Base]int // loads taken and not yet in a set, by base
	deleting map[string]bool       // adapter.delete orders being carried out
	closed   bool                  // StopServing ran: the program is stopping or the machine left
	// heldFor is why no server runs though one is set: "no_chat" (this machine's policy) or "barred" (the
	// release list allows this program no work); "" when nothing holds it. Set by apply and ServePolicy, which
	// read the policy and the list outside s.mu; Models reports it, so "starting" is never said of a hold.
	heldFor string
}

// get is the base's server entry, made when missing; s.mu is held.
func (s *serving) get(repo string) *baseServer {
	b := s.servers[repo]
	if b == nil {
		b = &baseServer{}
		s.servers[repo] = b
	}
	return b
}

// setOf is the base's set, nil when none; s.mu is held.
func (s *serving) setOf(repo string) *modelSet {
	if b := s.servers[repo]; b != nil {
		return b.set
	}
	return nil
}

// tidy drops an entry with nothing set and nothing running; s.mu is held.
func (s *serving) tidy(repo string) {
	if b := s.servers[repo]; b != nil && b.set == nil && b.cur == nil && b.inflight == 0 {
		delete(s.servers, repo)
	}
}

// holder is the base whose set holds the adapter name, "" when none; s.mu is held.
func (s *serving) holder(name string) string {
	for repo, b := range s.servers {
		if b.set != nil && b.set.has(name) {
			return repo
		}
	}
	return ""
}

// inflight is every server's chats being answered; s.mu is held.
func (s *serving) inflight() int {
	n := 0
	for _, b := range s.servers {
		n += b.inflight
	}
	return n
}

func (m *Manager) modelsDir() string { return filepath.Join(m.Dir, "models") }
func (m *Manager) setsPath() string  { return filepath.Join(m.modelsDir(), "sets.json") }

// legacySetPath is the one-server program's list (before M2): read once, folded into sets.json, then deleted.
func (m *Manager) legacySetPath() string { return filepath.Join(m.modelsDir(), "set.json") }
func (m *Manager) adapterDir(n string) string {
	return filepath.Join(m.modelsDir(), "adapters", n)
}

func (m *Manager) socketDir() string {
	if m.SocketDir != "" {
		return m.SocketDir
	}
	return filepath.Join(m.modelsDir(), "serve")
}

// serverKey names a base's socket folder and container: a short hash of its repo id, so nothing from an order
// becomes a path or a container name.
func serverKey(repo string) string {
	h := sha256.Sum256([]byte(repo))
	return hex.EncodeToString(h[:4])
}

func (m *Manager) sv() *serving {
	m.init() // the outbox, the HTTP client and Sleep, whichever is called first
	m.smOnce.Do(func() {
		m.srv = &serving{servers: map[string]*baseServer{}, changed: make(chan struct{}),
			pending: map[protocol.Base]int{}, deleting: map[string]bool{}}
		m.srv.idle = sync.NewCond(&m.srv.mu)
		var sets []modelSet
		if b, err := os.ReadFile(m.setsPath()); err == nil {
			_ = json.Unmarshal(b, &sets)
		} else if b, err := os.ReadFile(m.legacySetPath()); err == nil {
			var one modelSet
			if json.Unmarshal(b, &one) == nil {
				sets = []modelSet{one}
			}
		}
		for i := range sets {
			if set := sets[i]; set.Base.RepoID != "" && m.srv.servers[set.Base.RepoID] == nil {
				m.srv.servers[set.Base.RepoID] = &baseServer{set: &set}
			}
		}
	})
	return m.srv
}

// notify wakes chats waiting for a server; s.mu is held.
func (s *serving) notify() {
	close(s.changed)
	s.changed = make(chan struct{})
}

// ServeResume starts the model servers with what the machine served before it stopped (M5-D7). ctx is the
// program's: the servers end with it.
func (m *Manager) ServeResume(ctx context.Context) {
	s := m.sv()
	s.mu.Lock()
	s.ctx = ctx
	var repos []string
	for repo, b := range s.servers {
		if b.set != nil && !b.set.Stopped && b.set.serves() {
			repos = append(repos, repo)
		}
	}
	s.mu.Unlock()
	sort.Strings(repos)
	if len(repos) == 0 {
		return
	}
	go func() {
		s.opMu.Lock()
		defer s.opMu.Unlock()
		for _, repo := range repos {
			m.reconcile(repo)
		}
	}()
}

// common is what refuses any serving order before its own checks: an update under way, no chat, paused, the
// release list. "" when none does.
func (m *Manager) serveCommon() string {
	if m.updating() {
		return CodeBusy
	}
	if l := m.limits(); l != nil && l.NoChat {
		return CodeNoChat
	}
	if m.Paused != nil && m.Paused() {
		return CodePaused
	}
	if m.Standing != nil {
		if code := m.Standing(); code != "" {
			return code
		}
	}
	return ""
}

// holds says whether the base arrived whole on this machine.
func (m *Manager) holds(b protocol.Base) bool {
	for _, h := range m.held() {
		if h.RepoID == b.RepoID && h.Revision == b.Revision {
			return true
		}
	}
	return false
}

// placeRefusal says whether a server for base may sit beside the others; budget is its memory budget (0: one
// made by adapter.load alone, which takes the whole machine). s.mu is held. "" when it may.
func (m *Manager) placeRefusal(base protocol.Base, budget int64) string {
	s := m.srv
	committed := budget
	for repo, b := range s.servers {
		if b.set == nil {
			continue
		}
		if repo == base.RepoID {
			if b.set.Base.Revision != base.Revision {
				return CodeOtherBase // a chat names the repo id: two revisions at once could not be told apart
			}
			continue
		}
		if budget == 0 || !b.set.declared() {
			return CodeOtherBase // one of the two takes the whole machine
		}
		committed += b.set.MemoryBytes
	}
	for p := range s.pending { // a load still fetching names the base it is about to serve
		if p.RepoID == base.RepoID {
			if p != base {
				return CodeOtherBase
			}
			continue
		}
		if other := s.setOf(p.RepoID); budget == 0 || other == nil || !other.declared() {
			return CodeOtherBase
		}
	}
	if budget == 0 {
		return ""
	}
	// Budgets are counted whether or not their servers run now: a stopped server keeps its place, so model.start
	// never finds its memory taken.
	room := m.idleCap()
	if room <= 0 {
		// Memory cannot be read (or nothing is left above the reserve): one server at a time, as before M2.
		for repo, b := range s.servers {
			if repo != base.RepoID && b.set != nil {
				return CodeNoMemory
			}
		}
		return ""
	}
	if committed > room {
		return CodeNoMemory
	}
	return ""
}

// LoadRefusal checks an adapter.load before it is logged as carried out: "" when it can be taken.
func (m *Manager) LoadRefusal(a protocol.AdapterLoad) string {
	if code := m.serveCommon(); code != "" {
		return code
	}
	eng := serveEngine[a.Format]
	if _, ok := m.Launcher.(serveLauncher); !ok || eng == "" || m.pack(eng) == "" {
		return CodeNoEngine
	}
	if !m.holds(a.Base) {
		return CodeBaseMissing
	}
	s := m.sv()
	s.mu.Lock()
	defer s.mu.Unlock()
	return m.loadPlace(a, eng)
}

// loadPlace is LoadRefusal's part under s.mu: the base's server takes the adapter's format, the name is not
// another base's adapter, and the server may sit beside the others.
func (m *Manager) loadPlace(a protocol.AdapterLoad, eng string) string {
	s := m.srv
	set := s.setOf(a.Base.RepoID)
	if set != nil && set.declared() && set.Engine != eng {
		return CodeNoEngine // declared for a pack that does not serve this format
	}
	if h := s.holder(a.Name); h != "" && h != a.Base.RepoID {
		return CodeOtherBase // a chat names an adapter alone: one name, one server
	}
	budget := int64(0)
	if set != nil {
		budget = set.MemoryBytes
	}
	return m.placeRefusal(a.Base, budget)
}

func (m *Manager) limits() *protocol.Limits {
	if m.Limits == nil {
		return nil
	}
	return m.Limits()
}

// Load fetches an adapter's files, checks each by hash, adds it to its base's set and restarts that server with
// it. Taken once LoadRefusal passed: the heartbeat's models[] says when it is loaded. An adapter the server
// cannot start with is taken out again, and the server comes back with what it had: one bad adapter never takes
// the others down.
func (m *Manager) Load(a protocol.AdapterLoad) {
	s := m.sv()
	s.mu.Lock()
	s.pending[a.Base]++
	s.mu.Unlock()
	repo := a.Base.RepoID
	go func() {
		defer func() {
			s.mu.Lock()
			if s.pending[a.Base]--; s.pending[a.Base] <= 0 {
				delete(s.pending, a.Base)
			}
			s.mu.Unlock()
		}()
		s.opMu.Lock()
		defer s.opMu.Unlock()
		want := make([]protocol.File, 0, len(a.Files))
		for _, file := range a.Files {
			want = append(want, protocol.File{Name: file.Name, SHA256: file.SHA256})
		}
		s.mu.Lock()
		s.pending[a.Base]-- // not counted against itself
		code := m.loadPlace(a, serveEngine[a.Format])
		s.pending[a.Base]++
		// A name in the set with other files: fetching would write over the files the server has open, and a
		// restart would serve them unchecked. Names are Wedge's model versions: unloaded or deleted first.
		renamed := false
		if set := s.setOf(repo); set != nil {
			for _, x := range set.Adapters {
				renamed = renamed || x.Name == a.Name && !slices.Equal(x.Files, want)
			}
		}
		s.mu.Unlock()
		if code != "" {
			m.Log.Warn("adapter not loaded: it cannot be served beside what this machine serves", "adapter", a.Name, "code", code)
			return
		}
		if renamed {
			m.Log.Warn("adapter not loaded: one of that name is loaded with other files", "adapter", a.Name)
			return
		}
		ctx := m.serveCtx()
		dir := m.adapterDir(a.Name)
		if err := os.MkdirAll(dir, 0o700); err != nil {
			m.Log.Error("adapter folder", "error", err.Error())
			return
		}
		f := &fetcher{HTTP: m.HTTP, Free: m.Free, Sleep: m.Sleep}
		files := make([]protocol.File, 0, len(a.Files))
		for _, file := range a.Files {
			if err := f.fetch(ctx, file.Link, file.SHA256, filepath.Join(dir, file.Name)); err != nil {
				m.Log.Warn("adapter not fetched", "adapter", a.Name, "error", scrub(err))
				s.mu.Lock()
				held := s.holder(a.Name) != "" // its files matched (renamed above): kept
				s.mu.Unlock()
				if !held {
					_ = os.RemoveAll(dir) // nothing half-fetched is left behind
				}
				return
			}
			files = append(files, protocol.File{Name: file.Name, SHA256: file.SHA256})
		}
		if err := checkAdapter(dir, a.Format); err != nil {
			m.Log.Warn("adapter not loaded: the model server cannot serve it", "adapter", a.Name, "error", err.Error())
			_ = os.RemoveAll(dir)
			return
		}
		s.mu.Lock()
		if s.closed { // left meanwhile: its files go with the rest
			s.mu.Unlock()
			_ = os.RemoveAll(dir)
			return
		}
		if s.servesNow(repo, a.Name, files) {
			s.mu.Unlock()
			return // loaded already, with these files: nothing to restart
		}
		var prev *modelSet
		set := modelSet{Base: a.Base, Engine: serveEngine[a.Format]}
		if cur := s.setOf(repo); cur != nil {
			cp := *cur
			cp.Adapters = append([]setAdapter(nil), cur.Adapters...)
			prev = &cp
			set = cp
			set.Adapters = append([]setAdapter(nil), cp.Adapters...)
		}
		kept := []setAdapter{}
		for _, x := range set.Adapters {
			if x.Name != a.Name {
				kept = append(kept, x)
			}
		}
		set.Adapters = append(kept, setAdapter{Name: a.Name, Format: a.Format, Files: files})
		err := m.saveSet(repo, &set)
		s.mu.Unlock()
		if err != nil {
			m.Log.Error("models list not written", "error", err.Error())
			return
		}
		m.Log.Info("adapter loading", "adapter", a.Name, "base", repo)
		if m.apply(repo) {
			return
		}
		// The server did not come up with it: back to what it served before, without this adapter.
		m.Log.Warn("adapter not loaded: the model server could not start with it", "adapter", a.Name)
		// From the set as it is now, not as it was: an order taken meanwhile (model.stop) stands.
		had := prev != nil && prev.has(a.Name)
		s.mu.Lock()
		closed := s.closed
		var back *modelSet
		if cur := s.setOf(repo); cur != nil {
			cp := *cur
			cp.Adapters = nil
			for _, x := range cur.Adapters {
				if x.Name != a.Name || had {
					cp.Adapters = append(cp.Adapters, x)
				}
			}
			back = &cp
		}
		err = m.saveSet(repo, back)
		s.mu.Unlock()
		if err != nil {
			m.Log.Error("models list not written", "error", err.Error())
		}
		if !had {
			_ = os.RemoveAll(dir)
		}
		if !closed {
			m.reconcile(repo)
		}
	}()
}

// servesNow says whether the base's server is up (or starting) with name loaded from exactly these files; s.mu
// is held.
func (s *serving) servesNow(repo, name string, files []protocol.File) bool {
	b := s.servers[repo]
	if b == nil || b.set == nil || b.set.Stopped || b.cur == nil || b.draining || !b.cur.names[name] {
		return false
	}
	for _, a := range b.set.Adapters {
		if a.Name == name {
			return slices.Equal(a.Files, files)
		}
	}
	return false
}

// maxLoRARank is the largest rank vLLM serves (its --max-lora-rank choices end there).
const maxLoRARank = 512

// checkAdapter reads the adapter's config: a plain PEFT LoRA vLLM serves, so the shared server is never
// restarted with something it would refuse at start.
func checkAdapter(dir, format string) error {
	if format != protocol.FormatPEFT {
		return nil
	}
	b, err := os.ReadFile(filepath.Join(dir, "adapter_config.json"))
	if err != nil {
		return err
	}
	var c struct {
		PeftType string `json:"peft_type"`
		R        int    `json:"r"`
		UseDoRA  bool   `json:"use_dora"`
	}
	if err := json.Unmarshal(b, &c); err != nil {
		return errors.New("adapter_config.json is not JSON")
	}
	switch {
	case c.PeftType != "LORA" || c.R <= 0:
		return errors.New("adapter_config.json is not a LoRA")
	case c.R > maxLoRARank:
		return fmt.Errorf("a LoRA rank of %d is more than vLLM serves", c.R)
	case c.UseDoRA:
		return errors.New("a DoRA adapter is not served")
	}
	return nil
}

// Unload takes an adapter off its server; its files stay, so a load of the same files fetches nothing.
// Done when taken: models[] says when the server runs without it.
func (m *Manager) Unload(name string) {
	go func() {
		s := m.sv()
		s.opMu.Lock()
		defer s.opMu.Unlock()
		if repo := m.drop(name); repo != "" {
			m.reconcile(repo)
		}
	}()
}

// Delete takes an adapter off its server, deletes its files, and reports `deleted` with the order's id once
// they are gone (R5.6): as soon as the server that held them has ended, before the rest come back. Deleting
// what this machine does not hold is deleted already. The same order again while it is carried out is
// skipped: its report is on its way.
func (m *Manager) Delete(orderID, name string) {
	s := m.sv()
	s.mu.Lock()
	if s.deleting[orderID] {
		s.mu.Unlock()
		return
	}
	s.deleting[orderID] = true
	s.mu.Unlock()
	go func() {
		defer func() {
			s.mu.Lock()
			delete(s.deleting, orderID)
			s.mu.Unlock()
		}()
		s.opMu.Lock()
		defer s.opMu.Unlock()
		repo := m.drop(name)
		if repo != "" {
			m.stopCurrent(repo) // its files are open while the server runs
		}
		if protocol.AdapterName.MatchString(name) {
			if err := os.RemoveAll(m.adapterDir(name)); err != nil {
				m.Log.Error("adapter files not deleted", "adapter", name, "error", err.Error())
				if repo != "" {
					m.reconcile(repo)
				}
				return // not reported: Wedge sends the order again
			}
		}
		m.Log.Info("adapter deleted", "adapter", name)
		m.box.add(protocol.Report{OrderID: orderID, State: protocol.ReportDeleted})
		m.poke()
		if repo != "" {
			m.reconcile(repo) // the adapters that stay come back
		}
	}()
}

// drop removes an adapter from its base's set; the base's repo id when it was there, else "".
func (m *Manager) drop(name string) string {
	s := m.sv()
	s.mu.Lock()
	defer s.mu.Unlock()
	repo := s.holder(name)
	if repo == "" {
		return ""
	}
	cur := s.setOf(repo)
	set := *cur
	set.Adapters = nil
	for _, a := range cur.Adapters {
		if a.Name != name {
			set.Adapters = append(set.Adapters, a)
		}
	}
	if err := m.saveSet(repo, &set); err != nil {
		m.Log.Error("models list not written", "error", err.Error())
	}
	return repo
}

// ModelAction carries out model.start, model.stop and model.restart for the server named by its base's
// repo id. "" when done, else the refusal's code. A start of a server that runs, or a stop of one that is
// stopped, changes nothing.
func (m *Manager) ModelAction(action, name string) string {
	if action != "model.stop" && m.updating() {
		return CodeBusy // a server started now would be cut off by the switch
	}
	s := m.sv()
	standing := ""
	if action != "model.stop" && m.Standing != nil {
		standing = m.Standing() // before s.mu: see apply
	}
	s.mu.Lock()
	b := s.servers[name]
	if b == nil || b.set == nil {
		s.mu.Unlock()
		return CodeNoSuchModel
	}
	if action != "model.stop" {
		if l := m.limits(); l != nil && l.NoChat {
			s.mu.Unlock()
			return CodeNoChat
		}
		if standing != "" {
			s.mu.Unlock()
			return standing // a start the list does not allow is refused, not taken and left undone
		}
	}
	stopped := action == "model.stop"
	if action != "model.restart" && b.set.Stopped == stopped && (stopped == (b.cur == nil)) {
		s.mu.Unlock()
		return ""
	}
	set := *b.set
	set.Stopped = stopped
	err := m.saveSet(name, &set)
	b.crashes = 0 // asked for by name: tried at once, not after the last wait
	s.mu.Unlock()
	if err != nil {
		m.Log.Error("models list not written", "error", err.Error())
	}
	go func() {
		s.opMu.Lock()
		defer s.opMu.Unlock()
		m.reconcile(name)
	}()
	return ""
}

// ModelServe carries out model.serve: declares (or changes) the server for a base, with its memory budget and
// whether the base itself answers. "" when done, else the refusal's code. Sent again unchanged it restarts
// nothing; a new budget or pack restarts that server alone. A server stopped by model.stop stays stopped.
func (m *Manager) ModelServe(a protocol.ModelServe) string {
	if code := m.serveCommon(); code != "" {
		return code
	}
	if _, ok := m.Launcher.(serveLauncher); !ok || !strings.HasPrefix(a.Engine, "serve-") || m.pack(a.Engine) == "" ||
		(a.BaseChat && !baseEngines[a.Engine]) {
		return CodeNoEngine
	}
	if !m.holds(a.Base) {
		return CodeBaseMissing
	}
	s := m.sv()
	s.mu.Lock()
	if s.closed {
		s.mu.Unlock()
		return CodeBusy
	}
	if code := m.placeRefusal(a.Base, a.MemoryBytes); code != "" {
		s.mu.Unlock()
		return code
	}
	repo := a.Base.RepoID
	set := modelSet{Base: a.Base, Engine: a.Engine}
	cur := s.setOf(repo)
	if cur != nil {
		set = *cur
		set.Adapters = append([]setAdapter(nil), cur.Adapters...)
		for _, x := range cur.Adapters {
			if serveEngine[x.Format] != a.Engine {
				s.mu.Unlock()
				return CodeNoEngine // an adapter it holds is not one that pack serves
			}
		}
	}
	restart := cur == nil || cur.MemoryBytes != a.MemoryBytes || cur.Engine != a.Engine || cur.serves() != (len(set.Adapters) > 0 || a.BaseChat)
	set.Engine, set.MemoryBytes, set.BaseChat = a.Engine, a.MemoryBytes, a.BaseChat
	err := m.saveSet(repo, &set)
	if err == nil && !restart {
		if b := s.servers[repo]; b.cur != nil {
			b.cur.baseChat = set.BaseChat // only who may be named changes: the pack answers to its base already
		}
		s.notify()
	}
	s.mu.Unlock()
	if err != nil {
		m.Log.Error("models list not written", "error", err.Error())
		return CodeBusy
	}
	m.Log.Info("model server declared", "base", repo, "engine", a.Engine, "memory_bytes", a.MemoryBytes, "base_chat", a.BaseChat)
	if restart {
		go func() {
			s.opMu.Lock()
			defer s.opMu.Unlock()
			m.reconcile(repo)
		}()
	}
	return ""
}

// Unserve carries out model.unserve: the base's server is stopped and forgotten, declared or not. Its adapters'
// files stay, as for an unload. "" when done; no_such_model for a base this machine does not serve.
func (m *Manager) Unserve(name string) string {
	s := m.sv()
	s.mu.Lock()
	if s.setOf(name) == nil {
		s.mu.Unlock()
		return CodeNoSuchModel
	}
	err := m.saveSet(name, nil)
	s.mu.Unlock()
	if err != nil {
		m.Log.Error("models list not written", "error", err.Error())
	}
	go func() {
		s.opMu.Lock()
		defer s.opMu.Unlock()
		m.reconcile(name) // nothing set: drained and stopped
	}()
	return ""
}

// saveSet makes set the base's current set (nil, or one with nothing to keep: none) and writes every set; s.mu
// is held.
func (m *Manager) saveSet(repo string, set *modelSet) error {
	s := m.srv
	if set != nil && len(set.Adapters) == 0 && !set.declared() {
		set = nil // made by loads alone: it goes with its last adapter
	}
	if set == nil {
		if b := s.servers[repo]; b != nil {
			b.set = nil
		}
		s.tidy(repo)
	} else {
		s.get(repo).set = set
	}
	if err := os.MkdirAll(m.modelsDir(), 0o700); err != nil {
		return err
	}
	var all []modelSet
	for _, b := range s.servers {
		if b.set != nil {
			all = append(all, *b.set)
		}
	}
	sort.Slice(all, func(i, j int) bool { return all[i].Base.RepoID < all[j].Base.RepoID })
	var err error
	if len(all) == 0 {
		err = os.Remove(m.setsPath())
		if errors.Is(err, os.ErrNotExist) {
			err = nil
		}
	} else {
		err = writeJSON(m.setsPath(), all)
	}
	if err == nil {
		// Folded into sets.json: an older list left would come back if sets.json were ever lost.
		if e := os.Remove(m.legacySetPath()); e != nil && !errors.Is(e, os.ErrNotExist) {
			err = e
		}
	}
	return err
}

func (m *Manager) serveCtx() context.Context {
	s := m.sv()
	s.mu.Lock()
	defer s.mu.Unlock()
	if s.ctx == nil {
		return context.Background()
	}
	return s.ctx
}

// reconcile is apply, and a server that did not come up is tried again after a wait. opMu is held.
func (m *Manager) reconcile(repo string) {
	if m.apply(repo) {
		return
	}
	s := m.sv()
	s.mu.Lock()
	set := s.setOf(repo)
	s.mu.Unlock()
	if set != nil {
		m.later(set)
	}
}

// apply makes what runs for one base match its set: drain and stop its server, then start it with the set,
// unless the set is gone, empty, stopped, or the machine's policy allows no chat. False when a server should
// run and did not come up. opMu is held.
func (m *Manager) apply(repo string) bool {
	m.stopCurrent(repo)
	s := m.sv()
	// Asked before s.mu: Standing takes the holder's lock, which a list being taken holds while it takes
	// rmu, and Prune holds rmu while it takes s.mu. Nothing reads another lock while s.mu is held.
	barred := m.barred()
	s.mu.Lock()
	b := s.servers[repo]
	var set *modelSet
	if b != nil {
		set = b.set
	}
	run := set != nil && !set.Stopped && set.serves() && !s.closed
	withheld := barred
	noChat := false
	if l := m.limits(); l != nil && l.NoChat {
		withheld, noChat = true, true
	}
	s.heldFor = heldReason(noChat, barred)
	if withheld && b != nil {
		// Started again by ServePolicy once the policy and the list allow it; a crash count left from
		// before would keep it from ever doing so (it waits for crashes == 0, which only a start resets).
		run = false
		b.crashes = 0
	}
	if !run {
		s.tidy(repo)
		s.notify()
		s.mu.Unlock()
		return true
	}
	cp := *set
	cp.Adapters = append([]setAdapter(nil), set.Adapters...)
	s.mu.Unlock()
	return m.startServer(&cp)
}

// stopCurrent drains one base's server (its new chats wait, answers in flight get drainWait) and stops it.
// opMu is held.
func (m *Manager) stopCurrent(repo string) {
	s := m.sv()
	s.mu.Lock()
	b := s.servers[repo]
	var old *modelServer
	if b != nil {
		old = b.cur
	}
	if old != nil {
		b.draining = true
		deadline := time.Now().Add(drainWait)
		go func() { // the Cond has no timeout: wake it at the deadline
			time.Sleep(drainWait)
			s.mu.Lock()
			s.idle.Broadcast()
			s.mu.Unlock()
		}()
		for b.inflight > 0 && time.Now().Before(deadline) {
			s.idle.Wait()
		}
		b.cur = nil
	}
	s.mu.Unlock()
	if old != nil {
		m.stopServer(old)
	}
	s.mu.Lock()
	if b != nil {
		b.draining = false
	}
	s.tidy(repo)
	s.notify()
	s.mu.Unlock()
}

func (m *Manager) stopServer(ms *modelServer) {
	ms.run.Stop()
	<-ms.done
	m.Launcher.Remove(ms.name)
}

// startServer starts the pack for set and waits for it to say ready: true once it did. A server that ends by
// itself afterwards is started again (ended).
func (m *Manager) startServer(set *modelSet) bool {
	s := m.sv()
	repo := set.Base.RepoID
	ctx := m.serveCtx()
	if ctx.Err() != nil {
		return true // the program is stopping: nothing to try again
	}
	ref := m.pack(set.Engine)
	sl, ok := m.Launcher.(serveLauncher)
	if ref == "" || !ok {
		m.Log.Warn("model not started: no pack for its engine here", "engine", set.Engine)
		return false
	}
	if puller, ok := m.Launcher.(interface {
		Pull(context.Context, string) error
	}); ok && strings.Contains(ref, "@") {
		if err := puller.Pull(ctx, ref); err != nil {
			m.Log.Warn("model not started: pack image", "engine", set.Engine, "error", err.Error())
			return false
		}
	}
	key := serverKey(repo)
	sock := filepath.Join(m.socketDir(), key) // a folder per server: each pack writes only its own
	_ = os.RemoveAll(sock)                    // a socket left by a server that was killed
	if err := os.MkdirAll(sock, 0o700); err != nil {
		m.Log.Error("socket folder", "error", err.Error())
		return false
	}
	base := m.baseDir(set.Base.RepoID, set.Base.Revision)
	mounts := []Mount{{Path: base}, {Path: sock, Write: true}}
	adapters := []map[string]any{}
	names := map[string]bool{}
	var missing []string
	for _, a := range set.Adapters {
		dir := m.adapterDir(a.Name)
		if !m.filesHeld(dir, a.Files) {
			// Deleted by hand, or a disk fault: dropped from the set, so it is not tried again for ever.
			// Wedge sees it gone from models[] and loads it again (M5e).
			m.Log.Warn("adapter dropped: its files are not all here", "adapter", a.Name)
			missing = append(missing, a.Name)
			continue
		}
		mounts = append(mounts, Mount{Path: dir})
		adapters = append(adapters, map[string]any{"name": a.Name, "format": a.Format, "dir": dir})
		names[a.Name] = true
	}
	for _, n := range missing {
		m.drop(n)
	}
	if len(adapters) == 0 && !set.BaseChat {
		return true // nothing left to serve
	}
	name := m.ownName("ligax-serve") + "-" + key
	m.removeLegacy("ligax-serve")
	// The one-server program's container (before M2) under this program's own name: after an update it may
	// still hold the GPU's memory. Only ever this program's own (ownName hashes its state folder).
	m.Launcher.Remove(m.ownName("ligax-serve"))
	m.Launcher.Remove(name)
	cmd, err := sl.ServeCommand(ref, name, mounts)
	if err == nil {
		if p, ok := m.Launcher.(interface{ Prepare([]Mount) error }); ok {
			err = p.Prepare(mounts)
		}
	}
	if err != nil {
		m.Log.Error("model not started: pack command", "error", err.Error())
		return false
	}
	socket := filepath.Join(sock, "chat.sock")
	req := map[string]any{"v": 1, "base": map[string]any{"repo_id": set.Base.RepoID, "revision": set.Base.Revision,
		"path": base}, "adapters": adapters, "socket": socket}
	// A declared server is held to its own budget, so the servers beside it keep theirs; one made by a load alone
	// takes what the machine has free, as before M2.
	if set.MemoryBytes > 0 {
		req["memory_cap_bytes"] = set.MemoryBytes
	} else if c := m.memoryCap(); c > 0 {
		req["memory_cap_bytes"] = c
	}
	run, err := engine.Pack{Command: cmd}.Start(ctx, "serve", req)
	if err != nil {
		m.Log.Error("model not started", "error", err.Error())
		return false
	}
	ms := &modelServer{run: run, ref: ref, name: name, names: names, baseChat: set.BaseChat,
		ready: make(chan struct{}), done: make(chan struct{}), client: socketClient(socket)}
	s.mu.Lock()
	s.get(repo).cur = ms
	s.notify()
	s.mu.Unlock()
	m.Log.Info("model starting", "base", repo, "adapters", len(names), "base_chat", set.BaseChat)
	go func() {
		<-run.Done()
		close(ms.done)
	}()
	timer := time.NewTimer(serveReadyWait)
	defer timer.Stop()
	for {
		select {
		case e, ok := <-run.Events():
			if !ok {
				// Ended before it was ready: the caller decides (a load takes its adapter out again; anything
				// else is tried again after a wait).
				<-ms.done
				f := run.Final()
				s.mu.Lock()
				b := s.servers[repo]
				ours := b != nil && b.cur == ms // else it was stopped (StopServing): not a failed start
				if ours {
					b.cur = nil
					s.tidy(repo)
					s.notify()
				}
				s.mu.Unlock()
				m.Launcher.Remove(name)
				m.Log.Warn("model did not start", "base", repo, "end", f.T, "code", f.Code,
					"stderr_tail", tail(run.Log(), 2048))
				return ctx.Err() != nil || !ours
			}
			if e.T == "ready" {
				run.Discard()
				s.mu.Lock()
				if b := s.servers[repo]; b != nil {
					b.crashes = 0
				}
				close(ms.ready)
				s.notify()
				s.mu.Unlock()
				m.Log.Info("model ready", "base", repo, "adapters", len(names))
				go m.ended(ms, set)
				return true
			}
		case <-timer.C:
			m.Log.Warn("model did not say ready in time; stopped", "base", repo)
			run.Stop()
		}
	}
}

// ended waits for a server that was ready to end. One that is still current ended by itself (it crashed, or
// was killed for memory): it is started again after a wait that grows with each crash in a row.
func (m *Manager) ended(ms *modelServer, set *modelSet) {
	s := m.sv()
	repo := set.Base.RepoID
	<-ms.done
	f := ms.run.Final()
	s.mu.Lock()
	b := s.servers[repo]
	current := b != nil && b.cur == ms
	if current {
		b.cur = nil
		s.notify()
	}
	s.mu.Unlock()
	if !current || m.serveCtx().Err() != nil {
		return
	}
	m.Launcher.Remove(ms.name)
	// The pack's standard error holds no prompt or answer (SPEC rule): its end says why it failed.
	m.Log.Warn("model ended by itself", "base", repo, "end", f.T, "code", f.Code,
		"stderr_tail", tail(ms.run.Log(), 2048))
	m.later(set)
}

// later starts the base's server again after a wait, unless its set changed meanwhile.
func (m *Manager) later(set *modelSet) {
	s := m.sv()
	repo := set.Base.RepoID
	s.mu.Lock()
	b := s.get(repo)
	b.crashes++
	wait := restartMin << min(b.crashes-1, 5)
	s.mu.Unlock()
	wait = min(wait, restartMax)
	go func() {
		if m.sleep(m.serveCtx(), wait) != nil {
			return
		}
		s.opMu.Lock()
		defer s.opMu.Unlock()
		s.mu.Lock()
		b := s.servers[repo]
		same := b != nil && b.cur == nil && b.set != nil && b.set.Base == set.Base && !b.set.Stopped
		s.mu.Unlock()
		if same {
			m.reconcile(repo)
		}
	}()
}

func (m *Manager) sleep(ctx context.Context, d time.Duration) error {
	if m.Sleep != nil {
		return m.Sleep(ctx, d)
	}
	return sleep(ctx, d)
}

// filesHeld says whether every file is in dir with its hash's marker.
func (m *Manager) filesHeld(dir string, files []protocol.File) bool {
	for _, f := range files {
		if ok, _ := hasMarker(filepath.Join(dir, f.Name), f.SHA256); !ok {
			return false
		}
	}
	return len(files) > 0
}

// ServePolicy follows the machine's policy file and its release list, read each heartbeat. No chat, or a
// list that no longer lets this program take work (update_needed, an expired list: Standing), stops every
// server; allowed again, each starts, when it should run and nothing else is starting it. A server whose pack
// the list no longer names (pulled, or replaced by a fixed one) is restarted with the list's: the signed list
// is the only remote fix for a pack, so it must take effect on what already runs, not only on what starts.
func (m *Manager) ServePolicy() {
	s := m.sv()
	noChat := false
	if l := m.limits(); l != nil {
		noChat = l.NoChat
	}
	barred := m.barred()
	type look struct{ repo, engine, ref string }
	var act []string
	var running []look
	s.mu.Lock()
	s.heldFor = heldReason(noChat, barred)
	for repo, b := range s.servers {
		stop := (noChat || barred) && b.cur != nil
		start := !noChat && !barred && b.cur == nil && s.ctx != nil && b.crashes == 0 &&
			b.set != nil && !b.set.Stopped && b.set.serves()
		if stop || start {
			act = append(act, repo)
			continue
		}
		// What the pack is compared with is copied here and compared after the unlock: m.pack takes rmu, and
		// Prune holds rmu while it takes s.mu (ServeInUse). Both locks at once, in this order, would hang both.
		if b.cur != nil && !b.draining && b.set != nil {
			running = append(running, look{repo, b.set.Engine, b.cur.ref})
		}
	}
	s.mu.Unlock()
	for _, r := range running {
		if m.pack(r.engine) != r.ref {
			m.Log.Warn("model server restarting: the release list names another pack", "engine", r.engine, "base", r.repo)
			act = append(act, r.repo)
		}
	}
	if len(act) == 0 {
		return
	}
	sort.Strings(act)
	go func() {
		if !s.opMu.TryLock() {
			return // a change is being made; the next heartbeat looks again
		}
		defer s.opMu.Unlock()
		for _, repo := range act {
			m.reconcile(repo)
		}
	}()
}

// barred says the release list no longer lets this program take work (Standing): no server runs then.
func (m *Manager) barred() bool {
	return m.Standing != nil && m.Standing() != ""
}

// ServeInUse are the packs the model servers run: Prune keeps them.
func (m *Manager) ServeInUse() []string {
	s := m.sv()
	s.mu.Lock()
	defer s.mu.Unlock()
	var out []string
	for _, b := range s.servers {
		if b.cur != nil && !slices.Contains(out, b.cur.ref) {
			out = append(out, b.cur.ref)
		}
	}
	sort.Strings(out)
	return out
}

// serverIdle says no model server runs or is meant to: no set, only stopped or empty ones, or no chat allowed.
// A server between a crash and its restart is meant to run: a self-test then would take the GPU from it.
func (m *Manager) serverIdle() bool {
	s := m.sv()
	s.mu.Lock()
	defer s.mu.Unlock()
	meant := false
	for _, b := range s.servers {
		if b.cur != nil {
			return false
		}
		meant = meant || (b.set != nil && !b.set.Stopped && b.set.serves())
	}
	if s.closed || !meant {
		return true
	}
	l := m.limits()
	return l != nil && l.NoChat
}

// StopServing ends every model server: the program is stopping, or the machine is leaving.
func (m *Manager) StopServing() {
	s := m.sv()
	s.mu.Lock()
	var cur []*modelServer
	for _, b := range s.servers {
		if b.cur != nil {
			cur = append(cur, b.cur)
			b.cur = nil
		}
	}
	s.closed = true // the program is stopping or the machine is leaving: nothing starts again
	s.notify()
	s.mu.Unlock()
	for _, ms := range cur {
		m.stopServer(ms)
	}
}

// Models is the heartbeat's `models`: one row per server, with its state and its adapters
// (wedge-machines-v1), and since M2 its `engine`, `base_chat` and, for a declared server, `memory_bytes`.
// A one-server Wedge reads the same row it always did.
func (m *Manager) Models() json.RawMessage {
	s := m.sv()
	s.mu.Lock()
	defer s.mu.Unlock()
	rows := []map[string]any{}
	repos := make([]string, 0, len(s.servers))
	for repo, b := range s.servers {
		if b.set != nil {
			repos = append(repos, repo)
		}
	}
	sort.Strings(repos)
	for _, repo := range repos {
		b := s.servers[repo]
		set := b.set
		var state any // null: starting, or between starts (never a hold: that is "held")
		var adapters []string
		heldFor := ""
		switch {
		case set.Stopped:
			state = "stopped"
		case !set.serves():
			state = "idle" // declared, and waiting for its first adapter: nothing to start
		case s.heldFor != "" && (b.cur == nil || b.draining):
			// Also while a running server drains after a hold began: new chats are already refused (review nit).
			// Held, not starting: it starts again only once the policy or the list allows it (ServePolicy).
			state, heldFor = "held", s.heldFor
		case b.cur != nil:
			select {
			case <-b.cur.ready:
				state = "running"
				for _, a := range set.Adapters {
					if b.cur.names[a.Name] {
						adapters = append(adapters, a.Name)
					}
				}
			default:
			}
		case b.crashes > 0:
			state = "unreachable"
		}
		if adapters == nil {
			adapters = []string{}
		}
		sort.Strings(adapters)
		row := map[string]any{
			"name": set.Base.RepoID, "kind": "lora_server", "base_repo": set.Base.RepoID,
			"revision": set.Base.Revision, "state": state, "started_by_ligax": true, "adapters": adapters,
			"requests_running": b.inflight, "engine": set.Engine, "base_chat": set.BaseChat,
		}
		if set.MemoryBytes > 0 {
			row["memory_bytes"] = set.MemoryBytes
		}
		if heldFor != "" {
			row["held_for"] = heldFor // only with "held": absent otherwise (wedge-machines-v1)
		}
		rows = append(rows, row)
	}
	b, _ := json.Marshal(rows)
	return b
}

// heldReason names what holds a set server back. The machine's own policy first: it is the owner's choice and
// outlasts an update, so it is what a person must change.
func heldReason(noChat, barred bool) string {
	switch {
	case noChat:
		return "no_chat"
	case barred:
		return "barred"
	}
	return ""
}

// Refused is a chat refused before any part of its answer, with the relay's code (relay.Refused's twin, so
// this package does not import the relay's).
type Refused struct{ Code string }

func (r *Refused) Error() string { return r.Code }

// Refusal is the code the relay is told (relay.Refusal).
func (r *Refused) Refusal() string { return r.Code }

// Chat answers one chat through the server that serves its model (relay.Chatter): an adapter by its name, a
// base by its repo id. Only the chat route is ever called, with the body as it came; the answer goes back line
// by line, as the server wrote it. A chat that comes while its server starts or restarts waits up to ChatWait.
func (m *Manager) Chat(ctx context.Context, body json.RawMessage, send func(data string) error) error {
	model, ok := chatModel(body)
	if !ok {
		return &Refused{Code: "bad_request"}
	}
	s := m.sv()
	wait := time.NewTimer(ChatWait)
	defer wait.Stop()
	keep := time.NewTicker(WaitEvery)
	defer keep.Stop()
	var ms *modelServer
	var b *baseServer
	for {
		// Asked before s.mu, each time round: see apply.
		if m.barred() {
			return &Refused{Code: "not_serving"} // a pulled program answers nothing (Standing)
		}
		s.mu.Lock()
		if l := m.limits(); l != nil && l.NoChat {
			s.mu.Unlock()
			return &Refused{Code: CodeNoChat}
		}
		b = nil
		repo := ""
		for r, x := range s.servers {
			if x.set != nil && !x.set.Stopped && x.set.answers(model) {
				b, repo = x, r
				break // an adapter name is on one server only (loadPlace), and a repo id is one entry
			}
		}
		if b == nil {
			s.mu.Unlock()
			return &Refused{Code: "not_serving"}
		}
		if cur := b.cur; cur != nil && !b.draining {
			select {
			case <-cur.ready:
				if cur.answers(model, repo) {
					ms = cur
				}
			default:
			}
		}
		if ms != nil {
			break
		}
		ch := s.changed
		s.mu.Unlock()
		select {
		case <-ch:
		case <-keep.C:
			if err := send(""); err != nil { // a wait frame: the relay hears the chat is alive
				return err
			}
		case <-ctx.Done():
			return ctx.Err()
		case <-wait.C:
			return &Refused{Code: "not_serving"}
		}
	}
	b.inflight++
	s.mu.Unlock()
	defer func() {
		s.mu.Lock()
		b.inflight--
		s.idle.Broadcast()
		s.mu.Unlock()
	}()
	return chatThrough(ctx, ms.client, body, send)
}

// chatModel reads the exact key "model", as the model server does. A body with another key that differs
// only in case is refused: Go's decoder would match it too, so the check and the server could read two models.
func chatModel(body json.RawMessage) (string, bool) {
	var keys map[string]json.RawMessage
	if json.Unmarshal(body, &keys) != nil {
		return "", false
	}
	n := 0
	for k := range keys {
		if strings.EqualFold(k, "model") {
			n++
		}
	}
	var model string
	if n != 1 || json.Unmarshal(keys["model"], &model) != nil || model == "" {
		return "", false
	}
	return model, true
}

// chatThrough posts the chat to the server's chat route and sends its answer one server-sent event at a time
// (its lines up to the blank line that ends it), newlines kept: a part is whole lines, so it is always valid
// text (a byte cut could split a character), and the caller can pass each event on whole.
func chatThrough(ctx context.Context, c *http.Client, body json.RawMessage, send func(string) error) error {
	req, err := http.NewRequestWithContext(ctx, http.MethodPost, "http://model/v1/chat/completions",
		strings.NewReader(string(body)))
	if err != nil {
		return err
	}
	req.Header.Set("Content-Type", "application/json")
	res, err := c.Do(req)
	if err != nil {
		return err
	}
	defer res.Body.Close()
	if res.StatusCode != http.StatusOK {
		// The body may repeat the prompt: never logged, never sent on.
		_, _ = io.Copy(io.Discard, io.LimitReader(res.Body, 1<<20))
		return fmt.Errorf("the model server answered %d", res.StatusCode)
	}
	r := bufio.NewReaderSize(res.Body, 64<<10)
	var event strings.Builder
	for {
		line, err := r.ReadString('\n')
		event.WriteString(line)
		if event.Len() > maxChatLine {
			return errors.New("an answer event is too long")
		}
		if (line == "\n" || line == "\r\n" || err != nil) && event.Len() > 0 {
			if e := send(event.String()); e != nil {
				return e
			}
			event.Reset()
		}
		if err == io.EOF {
			return nil
		}
		if err != nil {
			return err
		}
	}
}

// socketClient talks HTTP to the model server's Unix socket and nowhere else, whatever the URL says.
func socketClient(path string) *http.Client {
	return &http.Client{Transport: &http.Transport{
		DialContext: func(ctx context.Context, _, _ string) (net.Conn, error) {
			var d net.Dialer
			return d.DialContext(ctx, "unix", path)
		},
		DisableCompression:    true,
		ResponseHeaderTimeout: 10 * time.Minute, // a long prompt is read before the first word
		MaxIdleConns:          16,
		IdleConnTimeout:       90 * time.Second,
	}}
}
