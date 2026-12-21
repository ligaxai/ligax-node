// Package relay keeps this machine's sockets to LigaX's chat relays (protocol SPEC "Chat relays").
//
// Chats reach a machine only this way: the machine opens a WebSocket to each relay Wedge names and
// keeps it, so nothing on the customer's network has to accept a connection. A relay hands a chat
// down a socket; the answer goes back, part by part, on that same socket, which is kept open until
// the answer ends. The relay reads each socket on its own, so parts sent on two open sockets could
// reach the caller out of order. Only when the socket closes do the remaining parts move to the
// newest socket to the same relay instance; and the machine closes a socket itself, cleanly, before
// the relay's host would cut it, so nothing sent before the move is lost.
//
// What this package will not do:
//   - connect anywhere but a relay on the list built into the program (`Allowed`), whatever Wedge says;
//   - pass a chat anywhere but the local model server's chat route (`Chatter`);
//   - log or keep a prompt or an answer: logs carry ids, sizes and times only;
//   - answer while the machine's own policy says `no_chat`, or while someone at the machine paused it;
//   - reconnect after a relay closed a socket with 4001 (the machine was removed) until Wedge hands
//     out a new relay token, which it never does for a removed machine (R2.3).
package relay

import (
	"context"
	"encoding/json"
	"errors"
	"log/slog"
	"math/rand/v2"
	"net/http"
	"net/url"
	"strings"
	"sync"
	"time"

	"github.com/coder/websocket"
)

const (
	// RenewEvery opens a new socket to each relay this often, before the old one is closed. A relay's
	// host replaces instances at any time; a short life keeps a socket to an old instance short (SPEC).
	RenewEvery = 10 * time.Minute
	// CloseRemoved is the close code a relay uses for a machine that was removed.
	CloseRemoved = 4001
	// MaxChats is how many chats this machine answers at once; one more is refused as `busy`.
	MaxChats = 16
	// The relay limits a chat's body; this is only the socket's own guard, with room for the JSON
	// around a body near the relay's limit (an escaped `<` is six bytes).
	maxFrame = 8 << 20
	// A socket is closed by the machine at this age even with an answer on it, once a newer socket
	// to the same instance exists: the relay's host cuts any request at 60 minutes without a word, and
	// parts written just before that cut would be lost.
	retireAfter = 50 * time.Minute
	// A socket that lived less than this before the relay asked for another, or before it closed, was
	// likely opened on an instance being replaced: the next try waits, with backoff, instead of
	// spinning through handshakes.
	settled = 30 * time.Second
	// How long an answer's part waits for a socket to its relay instance before the chat is given up.
	partPatience = 30 * time.Second
	helloWait    = 10 * time.Second
	firstBackoff = time.Second
	maxBackoff   = 30 * time.Second
)

// The `error` codes a machine sends. A code, never a message: the prompt or the model's words never
// travel in one.
const (
	CodeNotServing = "not_serving" // this machine runs no model for chat
	CodeNoChat     = "no_chat"     // the machine's own policy file says no_chat
	CodePaused     = "machine_paused"
	CodeBusy       = "busy"
	CodeModel      = "model_error" // the local model server failed the chat
	CodeBadRequest = "bad_request" // the chat's body names no model
)

// Frame is one JSON text message on a socket.
type Frame struct {
	T    string          `json:"t"`
	ID   string          `json:"id,omitempty"`
	Body json.RawMessage `json:"body,omitempty"`
	Data string          `json:"data,omitempty"`
	Msg  string          `json:"msg,omitempty"`
}

// Chatter answers one chat through the machine's local model server, calling send for each part of
// the answer in order. Its error is never sent on: the relay gets CodeModel, unless it is a Refusal
// and nothing was sent yet, when the relay gets the refusal's code. send("") is no part: it sends a
// `wait` frame, which keeps the relay from ending the chat as silent while the model server starts.
type Chatter interface {
	Chat(ctx context.Context, body json.RawMessage, send func(data string) error) error
}

// Refusal is a chat the Chatter refused before any part: not_serving (no such model here, or it did not
// come up in time), no_chat, or bad_request (a body with no model).
type Refusal interface{ Refusal() string }

// refusals are the codes a Chatter's refusal may carry; any other is sent as CodeModel.
var refusals = map[string]bool{CodeNotServing: true, CodeNoChat: true, CodeBadRequest: true}

// State is what the run loop knows after each heartbeat.
type State struct {
	Relays []string // from Wedge's token answer
	Token  string   // the relay token, never the access token
	NoChat bool     // the policy file's no_chat, or a policy file that cannot be read
	Paused bool     // paused by someone at the machine
}

// Client holds a link to each relay. Update starts and stops links; nothing runs before Start.
type Client struct {
	Machine string
	// Allowed says whether an address is a relay this program may connect to: the built-in list.
	Allowed func(u *url.URL) bool
	// Chat answers chats. Nil: every chat is refused as not_serving (this version serves no model).
	Chat Chatter
	// Cut is called when a relay closed a socket with 4001. The run loop then asks Wedge for a token,
	// is told `removed`, and stops.
	Cut func()
	Log *slog.Logger
	// Renew overrides RenewEvery, for tests.
	Renew time.Duration
	// HTTP dials the sockets. Nil: http.DefaultClient.
	HTTP *http.Client

	mu    sync.Mutex
	ctx   context.Context
	st    State
	links map[string]*link
	chats int // in flight, across every link
}

// Start gives the client the context its links live in. Links end when it ends.
func (c *Client) Start(ctx context.Context) {
	c.mu.Lock()
	defer c.mu.Unlock()
	c.ctx = ctx
	if c.links == nil {
		c.links = map[string]*link{}
	}
}

// Update takes the run loop's latest state: links open to relays newly named, close to relays no
// longer named, and a new token wakes a link that was waiting for one.
func (c *Client) Update(st State) {
	want := map[string]bool{}
	for _, raw := range st.Relays {
		if u, ok := c.address(raw); ok {
			want[u] = true
		} else {
			c.Log.Warn("relay address not on the built-in list; ignored", "host", hostOf(raw))
		}
	}
	if st.Token == "" {
		want = map[string]bool{}
	}
	c.mu.Lock()
	if c.ctx == nil {
		c.mu.Unlock()
		return
	}
	newToken := st.Token != c.st.Token
	c.st = st
	var gone []*link
	for u, l := range c.links {
		if !want[u] {
			gone = append(gone, l)
			delete(c.links, u)
		} else if newToken {
			l.poke()
		}
	}
	for u := range want {
		if c.links[u] == nil {
			l := newLink(c, u)
			c.links[u] = l
			go l.run()
		}
	}
	c.mu.Unlock()
	for _, l := range gone {
		l.stop()
	}
}

// Stop closes every link, for a removed machine or a program that is stopping.
func (c *Client) Stop() { c.Update(State{}) }

// Connected is how many relays this machine holds at least one socket to.
func (c *Client) Connected() int {
	c.mu.Lock()
	links := make([]*link, 0, len(c.links))
	for _, l := range c.links {
		links = append(links, l)
	}
	c.mu.Unlock()
	n := 0
	for _, l := range links {
		if l.open() > 0 {
			n++
		}
	}
	return n
}

func (c *Client) state() State {
	c.mu.Lock()
	defer c.mu.Unlock()
	return c.st
}

// address is the socket URL of a relay, or false when it is not one this program may use.
func (c *Client) address(raw string) (string, bool) {
	u, err := url.Parse(strings.TrimRight(raw, "/"))
	if err != nil || u.Host == "" || u.User != nil || u.RawQuery != "" || u.Fragment != "" ||
		(u.Path != "" && u.Path != "/") || c.Allowed == nil || !c.Allowed(u) {
		return "", false
	}
	return u.Scheme + "://" + u.Host + "/v1/machine?machine=" + url.QueryEscape(c.Machine), true
}

// take reserves a place for one chat, or says why there is none.
func (c *Client) take() string {
	c.mu.Lock()
	defer c.mu.Unlock()
	switch {
	case c.st.NoChat:
		return CodeNoChat
	case c.st.Paused:
		return CodePaused
	case c.Chat == nil:
		return CodeNotServing
	case c.chats >= MaxChats:
		return CodeBusy
	}
	c.chats++
	return ""
}

func (c *Client) done() {
	c.mu.Lock()
	c.chats--
	c.mu.Unlock()
}

// HostList is an Allowed for a list of host names: wss:// to one of them, nothing else.
func HostList(hosts []string) func(u *url.URL) bool {
	set := map[string]bool{}
	for _, h := range hosts {
		if h = strings.ToLower(strings.TrimSpace(h)); h != "" {
			set[h] = true
		}
	}
	return func(u *url.URL) bool {
		return u.Scheme == "wss" && (u.Port() == "" || u.Port() == "443") && set[strings.ToLower(u.Hostname())]
	}
}

// sock is one WebSocket to one relay instance.
type sock struct {
	ws       *websocket.Conn
	instance string
	users    int // chats answering on it; counted under link.mu
	opened   time.Time
	mu       sync.Mutex // one writer at a time
}

func (s *sock) send(ctx context.Context, f Frame) error {
	b, err := json.Marshal(f)
	if err != nil {
		return err
	}
	ctx, cancel := context.WithTimeout(ctx, 10*time.Second)
	defer cancel()
	s.mu.Lock()
	defer s.mu.Unlock()
	return s.ws.Write(ctx, websocket.MessageText, b)
}

// link is everything this machine holds for one relay address.
type link struct {
	c      *Client
	url    string
	ctx    context.Context
	cancel context.CancelFunc
	wake   chan struct{}

	mu      sync.Mutex
	socks   []*sock // oldest first
	chats   map[string]context.CancelFunc
	cutWith string // the token a relay cut this machine under; no socket until another
	stopped bool   // set by stop: no socket is opened or kept after it
}

func newLink(c *Client, u string) *link {
	ctx, cancel := context.WithCancel(c.ctx)
	return &link{c: c, url: u, ctx: ctx, cancel: cancel, wake: make(chan struct{}, 1),
		chats: map[string]context.CancelFunc{}}
}

func (l *link) poke() {
	select {
	case l.wake <- struct{}{}:
	default:
	}
}

// stop ends the link's chats at once and closes its sockets cleanly, then ends its context. The
// order matters: a socket whose read is cancelled is dropped without a close frame, and the relay
// would then wait 45 s to call the machine offline instead of knowing now. Closing waits for the
// relay's answer, so it runs apart from the caller (the run loop).
func (l *link) stop() {
	l.mu.Lock()
	l.stopped = true
	socks := l.socks
	l.socks = nil
	for _, stop := range l.chats {
		stop()
	}
	l.mu.Unlock()
	go func() {
		defer l.cancel()
		var wg sync.WaitGroup
		for _, s := range socks {
			wg.Add(1)
			go func() {
				defer wg.Done()
				_ = s.ws.Close(websocket.StatusNormalClosure, "not a relay of this machine now")
			}()
		}
		wg.Wait()
	}()
}

func (l *link) open() int {
	l.mu.Lock()
	defer l.mu.Unlock()
	return len(l.socks)
}

// run keeps a socket open, opening the next one every Renew before the old one goes, and at once
// when the last one closed or the relay asked for a new one.
func (l *link) run() {
	renew := l.c.Renew
	if renew <= 0 {
		renew = RenewEvery
	}
	backoff := firstBackoff
	for {
		wait := renew
		var openedAt time.Time
		if err := l.dial(); err != nil {
			if l.ctx.Err() != nil || errors.Is(err, context.Canceled) {
				return
			}
			if !errors.Is(err, errCut) {
				l.c.Log.Warn("relay connection failed", "relay", hostOf(l.url), "error", err.Error())
			}
			wait, backoff = jitter(backoff), min(backoff*2, maxBackoff)
		} else {
			openedAt = time.Now()
		}
		t := time.NewTimer(wait)
		select {
		case <-l.ctx.Done():
			t.Stop()
			return
		case <-t.C:
			if !openedAt.IsZero() {
				backoff = firstBackoff // a socket that lived a whole renewal settled
			}
			continue
		case <-l.wake:
			t.Stop()
		}
		if openedAt.IsZero() || time.Since(openedAt) >= settled {
			if !openedAt.IsZero() {
				backoff = firstBackoff
			}
			continue
		}
		// Asked for another socket soon after this one opened: a draining instance does that to every
		// new socket until traffic moves, and every machine hears it at once. Wait, with backoff.
		pause := jitter(backoff)
		backoff = min(backoff*2, maxBackoff)
		p := time.NewTimer(pause)
		select {
		case <-l.ctx.Done():
			p.Stop()
			return
		case <-p.C:
		}
	}
}

var errCut = errors.New("cut by a relay; waiting for a new token")

func (l *link) dial() error {
	token := l.c.state().Token
	l.mu.Lock()
	cut, stopped := l.cutWith != "" && l.cutWith == token, l.stopped
	l.mu.Unlock()
	if stopped {
		return context.Canceled
	}
	if cut || token == "" {
		return errCut
	}
	ctx, cancel := context.WithTimeout(l.ctx, 20*time.Second)
	defer cancel()
	ws, resp, err := websocket.Dial(ctx, l.url, &websocket.DialOptions{
		HTTPClient: l.c.HTTP,
		HTTPHeader: http.Header{"Authorization": {"Bearer " + token}},
	})
	if resp != nil && resp.Body != nil {
		resp.Body.Close()
	}
	if err != nil {
		return err
	}
	ws.SetReadLimit(maxFrame)
	hctx, hcancel := context.WithTimeout(l.ctx, helloWait)
	_, b, err := ws.Read(hctx)
	hcancel()
	var hello Frame
	if err != nil || json.Unmarshal(b, &hello) != nil || hello.T != "hello" || hello.Msg == "" {
		_ = ws.Close(websocket.StatusPolicyViolation, "no hello")
		return errors.New("the relay sent no hello")
	}
	s := &sock{ws: ws, instance: hello.Msg, opened: time.Now()}
	l.mu.Lock()
	if l.stopped || l.ctx.Err() != nil {
		l.mu.Unlock()
		_ = ws.Close(websocket.StatusNormalClosure, "stopping")
		return l.ctx.Err()
	}
	l.socks = append(l.socks, s)
	l.mu.Unlock()
	go l.read(s)
	l.tidy()
	return nil
}

// tidy closes every socket that is neither the newest nor still carrying a chat's answer. An
// answer stays on one socket while that socket lives: the relay reads each socket on its own, so
// parts sent on two sockets could reach the caller out of order (SPEC: "finish answers in flight
// on this one").
func (l *link) tidy() {
	l.mu.Lock()
	var keep, closing []*sock
	for i, s := range l.socks {
		if i == len(l.socks)-1 || (s.users > 0 && !(time.Since(s.opened) > retireAfter && l.newerTo(i))) {
			keep = append(keep, s)
		} else {
			closing = append(closing, s)
		}
	}
	l.socks = keep
	l.mu.Unlock()
	for _, s := range closing {
		// Under the write lock: a part being sent waits for the close handshake, which ends only after
		// the relay read every frame before it, so the part that then moves cannot overtake one sent
		// here. Close waits at most about 10 s (5 s to write the close frame, 5 s for the reply), well
		// inside partPatience.
		s.mu.Lock()
		_ = s.ws.Close(websocket.StatusNormalClosure, "replaced")
		s.mu.Unlock()
	}
}

// newerTo says whether a socket after index i goes to the same instance. Called with mu held.
func (l *link) newerTo(i int) bool {
	for _, t := range l.socks[i+1:] {
		if t.instance == l.socks[i].instance {
			return true
		}
	}
	return false
}

func (l *link) drop(s *sock) int {
	l.mu.Lock()
	defer l.mu.Unlock()
	for i, x := range l.socks {
		if x == s {
			l.socks = append(l.socks[:i], l.socks[i+1:]...)
			break
		}
	}
	return len(l.socks)
}

func (l *link) read(s *sock) {
	for {
		_, b, err := s.ws.Read(l.ctx)
		if err != nil {
			removed := websocket.CloseStatus(err) == CloseRemoved
			l.mu.Lock()
			if removed {
				// Recorded with the drop, so no renewal can dial with the cut token in between.
				l.cutWith = l.c.state().Token
			}
			l.mu.Unlock()
			left := l.drop(s)
			if removed {
				l.c.Log.Warn("a relay says this machine was removed", "relay", hostOf(l.url))
				if l.c.Cut != nil {
					l.c.Cut()
				}
				return
			}
			if left == 0 && l.ctx.Err() == nil {
				l.poke()
			}
			return
		}
		var f Frame
		if json.Unmarshal(b, &f) != nil {
			continue
		}
		switch f.T {
		case "reconnect":
			l.poke() // run waits first when this socket had only just opened
		case "cancel":
			l.mu.Lock()
			if stop := l.chats[f.ID]; stop != nil {
				stop()
			}
			l.mu.Unlock()
		case "chat":
			if f.ID == "" || len(f.ID) > 128 {
				continue
			}
			l.start(s, f)
		}
	}
}

// start answers one chat on the socket it came on, or refuses it at once with a code.
func (l *link) start(on *sock, f Frame) {
	if why := l.c.take(); why != "" {
		// Through answer.part, so a refusal read on a socket being closed still reaches the relay;
		// otherwise the caller waits five minutes for nothing.
		_ = (&answer{l: l, on: on}).part(l.ctx, Frame{T: "error", ID: f.ID, Msg: why})
		return
	}
	ctx, stop := context.WithCancel(l.ctx)
	l.mu.Lock()
	if l.chats[f.ID] != nil {
		// The same id twice: the relay never does this; answer the first only.
		l.mu.Unlock()
		stop()
		l.c.done()
		return
	}
	l.chats[f.ID] = stop
	on.users++
	l.mu.Unlock()
	a := &answer{l: l, on: on, counted: true}
	go func() {
		started, parts := time.Now(), 0
		defer func() {
			stop()
			l.mu.Lock()
			delete(l.chats, f.ID)
			a.on.users--
			l.mu.Unlock()
			l.c.done()
			l.tidy()
		}()
		err := l.c.Chat.Chat(ctx, f.Body, func(data string) error {
			if data == "" {
				return a.part(ctx, Frame{T: "wait", ID: f.ID})
			}
			parts++
			return a.part(ctx, Frame{T: "chunk", ID: f.ID, Data: data})
		})
		switch {
		case ctx.Err() != nil:
			// Cancelled by the relay, or the link stopped: the relay already ended the chat.
			l.c.Log.Info("chat stopped", "chat", f.ID, "parts", parts)
		case err != nil:
			code := CodeModel
			var r Refusal
			if parts == 0 && errors.As(err, &r) && refusals[r.Refusal()] {
				code = r.Refusal()
			}
			l.c.Log.Warn("chat failed", "chat", f.ID, "parts", parts, "code", code)
			_ = a.part(l.ctx, Frame{T: "error", ID: f.ID, Msg: code})
		default:
			if a.part(ctx, Frame{T: "end", ID: f.ID}) == nil {
				l.c.Log.Info("chat answered", "chat", f.ID, "parts", parts,
					"ms", time.Since(started).Milliseconds())
			}
		}
	}()
}

var errNoSocket = errors.New("no socket to the chat's relay instance")

// answer is where one chat's parts go: the socket it is on.
type answer struct {
	l       *link
	on      *sock // counted in on.users while the chat runs
	counted bool  // a refusal is one frame and is not counted
}

// part sends one frame on the chat's socket. Only when that socket is gone does the answer move,
// to the newest socket to the same relay instance, waiting up to partPatience for one: nothing
// sent on a closed socket can arrive after what is sent on the next.
func (a *answer) part(ctx context.Context, f Frame) error {
	deadline := time.Now().Add(partPatience)
	for {
		if err := a.on.send(ctx, f); err == nil {
			return nil
		}
		if ctx.Err() != nil {
			return ctx.Err()
		}
		if next := a.l.move(a.on, a.counted); next != nil {
			a.on = next
			continue
		}
		if time.Now().After(deadline) {
			return errNoSocket
		}
		t := time.NewTimer(500 * time.Millisecond)
		select {
		case <-ctx.Done():
			t.Stop()
			return ctx.Err()
		case <-t.C:
		}
	}
}

// move hands a chat from a socket that failed to the newest open socket to the same instance, or
// returns nil when there is none yet.
func (l *link) move(from *sock, counted bool) *sock {
	l.mu.Lock()
	defer l.mu.Unlock()
	for i := len(l.socks) - 1; i >= 0; i-- {
		if s := l.socks[i]; s != from && s.instance == from.instance {
			if counted {
				from.users--
				s.users++
			}
			return s
		}
	}
	return nil
}

func hostOf(raw string) string {
	if u, err := url.Parse(raw); err == nil && u.Host != "" {
		return u.Hostname()
	}
	return "?"
}

func jitter(d time.Duration) time.Duration {
	return d/2 + rand.N(d/2+1)
}
