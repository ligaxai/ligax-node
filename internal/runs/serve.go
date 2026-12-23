package runs

// Serving (M5c): the machine's model server for chats that come down the relay. One server at a time, for one
// base, holding every adapter loaded for it (vLLM serves many LoRAs on one base). The pack keeps no route that
// loads an adapter (R3.2, engine/SPEC.md), so a load or an unload changes the set and restarts the pack with it
// (M5-D2): new chats wait while it drains and starts again, and answers in flight finish first.
//
// What the machine serves is kept on disk (models/set.json), so after a crash, a restart of the program or a
// reboot the server comes back with the same adapters without anyone acting (M5-D7, AT-8).
//
// On Linux the pack is a container with no network: it answers on a Unix socket in a folder mounted for it,
// and the program talks to that socket only, on the one chat route.

import (
	"bufio"
	"context"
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

// Codes a refused adapter.load, adapter.* or model.* is reported with.
const (
	CodeNoChat      = "no_chat"       // the machine's own policy allows no chat
	CodeBaseMissing = "base_missing"  // the base is not on this machine: Wedge sends `prepare` first
	CodeOtherBase   = "other_base"    // this machine serves another base; one server at a time
	CodeNoSuchModel = "no_such_model" // model.* for a server this machine does not run
)

// serveEngine is the pack that serves each adapter format here. Mac and CPU machines serve GGUF through
// serve-llamacpp once Wedge converts adapters for them (M5f); until then only peft-safetensors is served, on
// Linux with NVIDIA (M5-D1).
var serveEngine = map[string]string{protocol.FormatPEFT: "serve-vllm"}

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

// modelSet is what the machine serves, kept across restarts.
type modelSet struct {
	Base     protocol.Base `json:"base"`
	Engine   string        `json:"engine"`
	Adapters []setAdapter  `json:"adapters"`
	// Stopped: model.stop. It stays stopped across restarts until model.start.
	Stopped bool `json:"stopped,omitempty"`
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

// answers says whether a chat may name this model: one of its adapters, or its base by repo id while it
// serves any adapter (the pack's router answers to both). The base is what a version is compared with in
// an evaluation, and a server runs only for adapters, so the base alone is never started for a chat.
func (s *modelSet) answers(name string) bool {
	return s.has(name) || (name != "" && name == s.Base.RepoID && len(s.Adapters) > 0)
}

// modelServer is one start of the serving pack.
type modelServer struct {
	run    *engine.Run
	ref    string // the pack, kept by Prune while it runs
	name   string // its container
	names  map[string]bool
	ready  chan struct{} // closed once the pack said ready
	done   chan struct{} // closed once it ended
	client *http.Client  // to its socket
}

// serveLauncher is a launcher that can run a model server: Docker on Linux. A Mac's and a Windows machine's
// native packs serve from stage 3 (lane 2), once Wedge converts adapters to GGUF (M5f).
type serveLauncher interface {
	ServeCommand(image, name string, mounts []Mount) ([]string, error)
}

// serving is the Manager's serving state.
type serving struct {
	mu       sync.Mutex
	set      *modelSet    // what should run; nil: nothing
	cur      *modelServer // what runs, or is starting
	draining bool         // a restart is coming: new chats wait
	inflight int
	idle     *sync.Cond // signalled when inflight drops
	changed  chan struct{}
	crashes  int
	ctx      context.Context       // the program's, from ServeResume
	opMu     sync.Mutex            // one change at a time: a load's fetch and restart, an unload, a delete
	pending  map[protocol.Base]int // loads taken and not yet in the set, by base
	deleting map[string]bool       // adapter.delete orders being carried out
	closed   bool                  // StopServing ran: the program is stopping or the machine left
	// heldFor is why no server runs though one is set: "no_chat" (this machine's policy) or "barred" (the
	// release list allows this program no work); "" when nothing holds it. Set by apply and ServePolicy, which
	// read the policy and the list outside s.mu; Models reports it, so "starting" is never said of a hold.
	heldFor string
}

func (m *Manager) modelsDir() string { return filepath.Join(m.Dir, "models") }
func (m *Manager) setPath() string   { return filepath.Join(m.modelsDir(), "set.json") }
func (m *Manager) adapterDir(n string) string {
	return filepath.Join(m.modelsDir(), "adapters", n)
}

func (m *Manager) socketDir() string {
	if m.SocketDir != "" {
		return m.SocketDir
	}
	return filepath.Join(m.modelsDir(), "serve")
}

func (m *Manager) sv() *serving {
	m.init() // the outbox, the HTTP client and Sleep, whichever is called first
	m.smOnce.Do(func() {
		m.srv = &serving{changed: make(chan struct{}), pending: map[protocol.Base]int{}, deleting: map[string]bool{}}
		m.srv.idle = sync.NewCond(&m.srv.mu)
		var s modelSet
		if b, err := os.ReadFile(m.setPath()); err == nil && json.Unmarshal(b, &s) == nil && s.Base.RepoID != "" {
			m.srv.set = &s
		}
	})
	return m.srv
}

// notify wakes chats waiting for the server; s.mu is held.
func (s *serving) notify() {
	close(s.changed)
	s.changed = make(chan struct{})
}

// ServeResume starts the model server with what the machine served before it stopped (M5-D7). ctx is the
// program's: the server ends with it.
func (m *Manager) ServeResume(ctx context.Context) {
	s := m.sv()
	s.mu.Lock()
	s.ctx = ctx
	set := s.set
	s.mu.Unlock()
	if set == nil || set.Stopped || len(set.Adapters) == 0 {
		return
	}
	go func() {
		s.opMu.Lock()
		defer s.opMu.Unlock()
		m.reconcile()
	}()
}

// LoadRefusal checks an adapter.load before it is logged as carried out: "" when it can be taken.
func (m *Manager) LoadRefusal(a protocol.AdapterLoad) string {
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
	eng := serveEngine[a.Format]
	if _, ok := m.Launcher.(serveLauncher); !ok || eng == "" || m.pack(eng) == "" {
		return CodeNoEngine
	}
	held := false
	for _, h := range m.held() {
		held = held || (h.RepoID == a.Base.RepoID && h.Revision == a.Base.Revision)
	}
	if !held {
		return CodeBaseMissing
	}
	s := m.sv()
	s.mu.Lock()
	defer s.mu.Unlock()
	if s.set != nil && len(s.set.Adapters) > 0 && s.set.Base != a.Base {
		return CodeOtherBase
	}
	for b := range s.pending { // a load still fetching names the base this machine is about to serve
		if b != a.Base {
			return CodeOtherBase
		}
	}
	return ""
}

func (m *Manager) limits() *protocol.Limits {
	if m.Limits == nil {
		return nil
	}
	return m.Limits()
}

// Load fetches an adapter's files, checks each by hash, adds it to what the machine serves and restarts the
// server with it. Taken once LoadRefusal passed: the heartbeat's models[] says when it is loaded. An adapter
// the server cannot start with is taken out again, and the server comes back with what it had: one bad
// adapter never takes the others down.
func (m *Manager) Load(a protocol.AdapterLoad) {
	s := m.sv()
	s.mu.Lock()
	s.pending[a.Base]++
	s.mu.Unlock()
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
		other := s.set != nil && len(s.set.Adapters) > 0 && s.set.Base != a.Base
		// A name in the set with other files: fetching would write over the files the server has open, and a
		// restart would serve them unchecked. Names are Wedge's model versions: unloaded or deleted first.
		renamed := false
		if s.set != nil {
			for _, x := range s.set.Adapters {
				renamed = renamed || x.Name == a.Name && !slices.Equal(x.Files, want)
			}
		}
		s.mu.Unlock()
		if other {
			m.Log.Warn("adapter not loaded: this machine serves another base", "adapter", a.Name)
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
				held := s.set != nil && s.set.has(a.Name) // its files matched (renamed above): kept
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
		if s.serves(a.Name, files) {
			s.mu.Unlock()
			return // loaded already, with these files: nothing to restart
		}
		var prev *modelSet
		set := modelSet{Base: a.Base, Engine: serveEngine[a.Format]}
		if s.set != nil {
			cp := *s.set
			cp.Adapters = append([]setAdapter(nil), s.set.Adapters...)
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
		err := m.saveSet(&set)
		s.mu.Unlock()
		if err != nil {
			m.Log.Error("models list not written", "error", err.Error())
			return
		}
		m.Log.Info("adapter loading", "adapter", a.Name, "base", a.Base.RepoID)
		if m.apply() {
			return
		}
		// The server did not come up with it: back to what it served before, without this adapter.
		m.Log.Warn("adapter not loaded: the model server could not start with it", "adapter", a.Name)
		// From the set as it is now, not as it was: an order taken meanwhile (model.stop) stands.
		had := prev != nil && prev.has(a.Name)
		s.mu.Lock()
		closed := s.closed
		back := modelSet{}
		if s.set != nil {
			back = *s.set
			back.Adapters = nil
			for _, x := range s.set.Adapters {
				if x.Name != a.Name || had {
					back.Adapters = append(back.Adapters, x)
				}
			}
		}
		err = m.saveSet(&back)
		s.mu.Unlock()
		if err != nil {
			m.Log.Error("models list not written", "error", err.Error())
		}
		if !had {
			_ = os.RemoveAll(dir)
		}
		if !closed {
			m.reconcile()
		}
	}()
}

// serves says whether the server is up (or starting) with name loaded from exactly these files; s.mu is held.
func (s *serving) serves(name string, files []protocol.File) bool {
	if s.set == nil || s.set.Stopped || s.cur == nil || s.draining || !s.cur.names[name] {
		return false
	}
	for _, a := range s.set.Adapters {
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

// Unload takes an adapter off the server; its files stay, so a load of the same files fetches nothing.
// Done when taken: models[] says when the server runs without it.
func (m *Manager) Unload(name string) {
	go func() {
		s := m.sv()
		s.opMu.Lock()
		defer s.opMu.Unlock()
		if m.drop(name) {
			m.reconcile()
		}
	}()
}

// Delete takes an adapter off the server, deletes its files, and reports `deleted` with the order's id once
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
		held := m.drop(name)
		if held {
			m.stopCurrent() // its files are open while the server runs
		}
		if protocol.AdapterName.MatchString(name) {
			if err := os.RemoveAll(m.adapterDir(name)); err != nil {
				m.Log.Error("adapter files not deleted", "adapter", name, "error", err.Error())
				if held {
					m.reconcile()
				}
				return // not reported: Wedge sends the order again
			}
		}
		m.Log.Info("adapter deleted", "adapter", name)
		m.box.add(protocol.Report{OrderID: orderID, State: protocol.ReportDeleted})
		m.poke()
		if held {
			m.reconcile() // the adapters that stay come back
		}
	}()
}

// drop removes an adapter from the set; true when it was there.
func (m *Manager) drop(name string) bool {
	s := m.sv()
	s.mu.Lock()
	defer s.mu.Unlock()
	if s.set == nil || !s.set.has(name) {
		return false
	}
	set := *s.set
	set.Adapters = nil
	for _, a := range s.set.Adapters {
		if a.Name != name {
			set.Adapters = append(set.Adapters, a)
		}
	}
	if err := m.saveSet(&set); err != nil {
		m.Log.Error("models list not written", "error", err.Error())
	}
	return true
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
	if s.set == nil || s.set.Base.RepoID != name {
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
	if action != "model.restart" && s.set.Stopped == stopped && (stopped == (s.cur == nil)) {
		s.mu.Unlock()
		return ""
	}
	set := *s.set
	set.Stopped = stopped
	err := m.saveSet(&set)
	s.crashes = 0 // asked for by name: tried at once, not after the last wait
	s.mu.Unlock()
	if err != nil {
		m.Log.Error("models list not written", "error", err.Error())
	}
	go func() {
		s.opMu.Lock()
		defer s.opMu.Unlock()
		m.reconcile()
	}()
	return ""
}

// saveSet writes set and makes it current; s.mu is held.
func (m *Manager) saveSet(set *modelSet) error {
	s := m.srv
	if err := os.MkdirAll(m.modelsDir(), 0o700); err != nil {
		return err
	}
	if len(set.Adapters) == 0 {
		s.set = nil
		err := os.Remove(m.setPath())
		if errors.Is(err, os.ErrNotExist) {
			err = nil
		}
		return err
	}
	if err := writeJSON(m.setPath(), set); err != nil {
		return err
	}
	s.set = set
	return nil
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
func (m *Manager) reconcile() {
	if m.apply() {
		return
	}
	s := m.sv()
	s.mu.Lock()
	set := s.set
	s.mu.Unlock()
	if set != nil {
		m.later(set)
	}
}

// apply makes what runs match the set: drain and stop the server, then start it with the set, unless the set
// is empty, stopped, or the machine's policy allows no chat. False when a server should run and did not come
// up. opMu is held.
func (m *Manager) apply() bool {
	m.stopCurrent()
	s := m.sv()
	// Asked before s.mu: Standing takes the holder's lock, which a list being taken holds while it takes
	// rmu, and Prune holds rmu while it takes s.mu. Nothing reads another lock while s.mu is held.
	barred := m.barred()
	s.mu.Lock()
	set := s.set
	run := set != nil && !set.Stopped && len(set.Adapters) > 0 && !s.closed
	withheld := barred
	noChat := false
	if l := m.limits(); l != nil && l.NoChat {
		withheld, noChat = true, true
	}
	s.heldFor = heldReason(noChat, barred)
	if withheld {
		// Started again by ServePolicy once the policy and the list allow it; a crash count left from
		// before would keep it from ever doing so (it waits for crashes == 0, which only a start resets).
		run = false
		s.crashes = 0
	}
	if !run {
		s.notify()
		s.mu.Unlock()
		return true
	}
	cp := *set
	cp.Adapters = append([]setAdapter(nil), set.Adapters...)
	s.mu.Unlock()
	return m.startServer(&cp)
}

// stopCurrent drains the server (new chats wait, answers in flight get drainWait) and stops it. opMu is held.
func (m *Manager) stopCurrent() {
	s := m.sv()
	s.mu.Lock()
	old := s.cur
	if old != nil {
		s.draining = true
		deadline := time.Now().Add(drainWait)
		go func() { // the Cond has no timeout: wake it at the deadline
			time.Sleep(drainWait)
			s.mu.Lock()
			s.idle.Broadcast()
			s.mu.Unlock()
		}()
		for s.inflight > 0 && time.Now().Before(deadline) {
			s.idle.Wait()
		}
		s.cur = nil
	}
	s.mu.Unlock()
	if old != nil {
		m.stopServer(old)
	}
	s.mu.Lock()
	s.draining = false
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
	sock := m.socketDir()
	_ = os.RemoveAll(sock) // a socket left by a server that was killed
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
	if len(adapters) == 0 {
		return true // nothing left to serve
	}
	name := m.ownName("ligax-serve")
	m.removeLegacy("ligax-serve")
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
	if c := m.memoryCap(); c > 0 {
		req["memory_cap_bytes"] = c
	}
	run, err := engine.Pack{Command: cmd}.Start(ctx, "serve", req)
	if err != nil {
		m.Log.Error("model not started", "error", err.Error())
		return false
	}
	ms := &modelServer{run: run, ref: ref, name: name, names: names, ready: make(chan struct{}),
		done: make(chan struct{}), client: socketClient(socket)}
	s.mu.Lock()
	s.cur = ms
	s.notify()
	s.mu.Unlock()
	m.Log.Info("model starting", "base", set.Base.RepoID, "adapters", len(names))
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
				ours := s.cur == ms // else it was stopped (StopServing): not a failed start
				if ours {
					s.cur = nil
					s.notify()
				}
				s.mu.Unlock()
				m.Launcher.Remove(name)
				m.Log.Warn("model did not start", "base", set.Base.RepoID, "end", f.T, "code", f.Code,
					"stderr_tail", tail(run.Log(), 2048))
				return ctx.Err() != nil || !ours
			}
			if e.T == "ready" {
				run.Discard()
				s.mu.Lock()
				s.crashes = 0
				close(ms.ready)
				s.notify()
				s.mu.Unlock()
				m.Log.Info("model ready", "base", set.Base.RepoID, "adapters", len(names))
				go m.ended(ms, set)
				return true
			}
		case <-timer.C:
			m.Log.Warn("model did not say ready in time; stopped", "base", set.Base.RepoID)
			run.Stop()
		}
	}
}

// ended waits for a server that was ready to end. One that is still current ended by itself (it crashed, or
// was killed for memory): it is started again after a wait that grows with each crash in a row.
func (m *Manager) ended(ms *modelServer, set *modelSet) {
	s := m.sv()
	<-ms.done
	f := ms.run.Final()
	s.mu.Lock()
	current := s.cur == ms
	if current {
		s.cur = nil
		s.notify()
	}
	s.mu.Unlock()
	if !current || m.serveCtx().Err() != nil {
		return
	}
	m.Launcher.Remove(ms.name)
	// The pack's standard error holds no prompt or answer (SPEC rule): its end says why it failed.
	m.Log.Warn("model ended by itself", "base", set.Base.RepoID, "end", f.T, "code", f.Code,
		"stderr_tail", tail(ms.run.Log(), 2048))
	m.later(set)
}

// later starts the server again after a wait, unless the set changed meanwhile.
func (m *Manager) later(set *modelSet) {
	s := m.sv()
	s.mu.Lock()
	s.crashes++
	wait := restartMin << min(s.crashes-1, 5)
	s.mu.Unlock()
	wait = min(wait, restartMax)
	go func() {
		if m.sleep(m.serveCtx(), wait) != nil {
			return
		}
		s.opMu.Lock()
		defer s.opMu.Unlock()
		s.mu.Lock()
		same := s.cur == nil && s.set != nil && s.set.Base == set.Base && !s.set.Stopped
		s.mu.Unlock()
		if same {
			m.reconcile()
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
// list that no longer lets this program take work (update_needed, an expired list: Standing), stops the
// server; allowed again, it starts, when it should run and nothing else is starting it. A server whose pack
// the list no longer names (pulled, or replaced by a fixed one) is restarted with the list's: the signed list
// is the only remote fix for a pack, so it must take effect on what already runs, not only on what starts.
func (m *Manager) ServePolicy() {
	s := m.sv()
	noChat := false
	if l := m.limits(); l != nil {
		noChat = l.NoChat
	}
	barred := m.barred()
	s.mu.Lock()
	s.heldFor = heldReason(noChat, barred)
	stop := (noChat || barred) && s.cur != nil
	start := !noChat && !barred && s.cur == nil && s.ctx != nil && s.crashes == 0 &&
		s.set != nil && !s.set.Stopped && len(s.set.Adapters) > 0
	// What the pack is compared with is copied here and compared after the unlock: m.pack takes rmu, and
	// Prune holds rmu while it takes s.mu (ServeInUse). Both locks at once, in this order, would hang both.
	engine, ref := "", ""
	running := !stop && s.cur != nil && !s.draining && s.set != nil
	if running {
		engine, ref = s.set.Engine, s.cur.ref
	}
	s.mu.Unlock()
	swap := running && m.pack(engine) != ref
	if !stop && !start && !swap {
		return
	}
	if swap {
		m.Log.Warn("model server restarting: the release list names another pack", "engine", engine)
	}
	go func() {
		if !s.opMu.TryLock() {
			return // a change is being made; the next heartbeat looks again
		}
		defer s.opMu.Unlock()
		m.reconcile()
	}()
}

// barred says the release list no longer lets this program take work (Standing): no server runs then.
func (m *Manager) barred() bool {
	return m.Standing != nil && m.Standing() != ""
}

// ServeInUse is the pack the model server runs: Prune keeps it.
func (m *Manager) ServeInUse() []string {
	s := m.sv()
	s.mu.Lock()
	defer s.mu.Unlock()
	if s.cur == nil {
		return nil
	}
	return []string{s.cur.ref}
}

// serverIdle says no model server runs or is meant to: no set, a stopped or empty one, or no chat allowed.
// A server between a crash and its restart is meant to run: a self-test then would take the GPU from it.
func (m *Manager) serverIdle() bool {
	s := m.sv()
	s.mu.Lock()
	defer s.mu.Unlock()
	if s.cur != nil {
		return false
	}
	if s.closed || s.set == nil || s.set.Stopped || len(s.set.Adapters) == 0 {
		return true
	}
	l := m.limits()
	return l != nil && l.NoChat
}

// StopServing ends the model server: the program is stopping, or the machine is leaving.
func (m *Manager) StopServing() {
	s := m.sv()
	s.mu.Lock()
	cur := s.cur
	s.cur = nil
	s.closed = true // the program is stopping or the machine is leaving: nothing starts again
	s.notify()
	s.mu.Unlock()
	if cur != nil {
		m.stopServer(cur)
	}
}

// Models is the heartbeat's `models`: the server, its state and its adapters (wedge-machines-v1).
func (m *Manager) Models() json.RawMessage {
	s := m.sv()
	s.mu.Lock()
	defer s.mu.Unlock()
	if s.set == nil {
		return json.RawMessage("[]")
	}
	var state any // null: starting, or between starts (never a hold: that is "held")
	var adapters []string
	heldFor := ""
	switch {
	case s.set.Stopped:
		state = "stopped"
	case s.heldFor != "" && (s.cur == nil || s.draining):
		// Also while a running server drains after a hold began: new chats are already refused (review nit).
		// Held, not starting: it starts again only once the policy or the list allows it (ServePolicy).
		state, heldFor = "held", s.heldFor
	case s.cur != nil:
		select {
		case <-s.cur.ready:
			state = "running"
			for _, a := range s.set.Adapters {
				if s.cur.names[a.Name] {
					adapters = append(adapters, a.Name)
				}
			}
		default:
		}
	case s.crashes > 0:
		state = "unreachable"
	}
	if adapters == nil {
		adapters = []string{}
	}
	sort.Strings(adapters)
	row := map[string]any{
		"name": s.set.Base.RepoID, "kind": "lora_server", "base_repo": s.set.Base.RepoID,
		"revision": s.set.Base.Revision, "state": state, "started_by_ligax": true, "adapters": adapters,
		"requests_running": s.inflight,
	}
	if heldFor != "" {
		row["held_for"] = heldFor // only with "held": absent otherwise (wedge-machines-v1)
	}
	b, _ := json.Marshal([]map[string]any{row})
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

// Chat answers one chat through the model server (relay.Chatter). Only the chat route is ever called, with
// the body as it came; the answer goes back line by line, as the server wrote it. A chat that comes while the
// server starts or restarts waits up to ChatWait.
func (m *Manager) Chat(ctx context.Context, body json.RawMessage, send func(data string) error) error {
	model, ok := chatModel(body)
	if !ok {
		return &Refused{Code: "bad_request"}
	}
	req := struct{ Model string }{model}
	s := m.sv()
	wait := time.NewTimer(ChatWait)
	defer wait.Stop()
	keep := time.NewTicker(WaitEvery)
	defer keep.Stop()
	var ms *modelServer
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
		if s.set == nil || s.set.Stopped || !s.set.answers(req.Model) {
			s.mu.Unlock()
			return &Refused{Code: "not_serving"}
		}
		if cur := s.cur; cur != nil && !s.draining {
			select {
			case <-cur.ready:
				if cur.names[req.Model] || (req.Model == s.set.Base.RepoID && len(cur.names) > 0) {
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
	s.inflight++
	s.mu.Unlock()
	defer func() {
		s.mu.Lock()
		s.inflight--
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
