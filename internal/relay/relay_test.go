package relay

import (
	"context"
	"encoding/json"
	"errors"
	"io"
	"log/slog"
	"net/http"
	"net/http/httptest"
	"net/url"
	"strings"
	"sync"
	"sync/atomic"
	"testing"
	"time"

	"github.com/coder/websocket"
)

// fakeRelay stands in for one relay instance: it checks the token, says hello, and hands each
// socket to the test.
type fakeRelay struct {
	srv      *httptest.Server
	instance string
	token    atomic.Value
	socks    chan *websocket.Conn
	dials    atomic.Int32
	machine  atomic.Value
}

func newRelay(t *testing.T, instance, token string) *fakeRelay {
	r := &fakeRelay{instance: instance, socks: make(chan *websocket.Conn, 16)}
	r.token.Store(token)
	r.srv = httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, q *http.Request) {
		r.dials.Add(1)
		if q.Header.Get("Authorization") != "Bearer "+r.token.Load().(string) || q.URL.Path != "/v1/machine" {
			http.Error(w, "no", http.StatusUnauthorized)
			return
		}
		r.machine.Store(q.URL.Query().Get("machine"))
		ws, err := websocket.Accept(w, q, nil)
		if err != nil {
			return
		}
		send(t, ws, Frame{T: "hello", Msg: r.instance})
		r.socks <- ws
		<-q.Context().Done()
	}))
	t.Cleanup(r.srv.Close)
	return r
}

func (r *fakeRelay) addr() string { return strings.Replace(r.srv.URL, "http://", "ws://", 1) }

func (r *fakeRelay) next(t *testing.T) *websocket.Conn {
	t.Helper()
	select {
	case ws := <-r.socks:
		return ws
	case <-time.After(5 * time.Second):
		t.Fatal("the machine opened no socket")
		return nil
	}
}

func (r *fakeRelay) none(t *testing.T, d time.Duration) {
	t.Helper()
	select {
	case <-r.socks:
		t.Fatal("the machine opened a socket it should not have")
	case <-time.After(d):
	}
}

// connected waits until the machine holds the socket (the hello was read), not only opened it.
func connected(t *testing.T, c *Client) {
	t.Helper()
	deadline := time.Now().Add(3 * time.Second)
	for c.Connected() == 0 {
		if time.Now().After(deadline) {
			t.Fatal("never connected")
		}
		time.Sleep(5 * time.Millisecond)
	}
}

func send(t *testing.T, ws *websocket.Conn, f Frame) {
	b, _ := json.Marshal(f)
	ctx, cancel := context.WithTimeout(context.Background(), 5*time.Second)
	defer cancel()
	if err := ws.Write(ctx, websocket.MessageText, b); err != nil {
		t.Logf("write: %v", err)
	}
}

func recv(t *testing.T, ws *websocket.Conn) Frame {
	t.Helper()
	ctx, cancel := context.WithTimeout(context.Background(), 5*time.Second)
	defer cancel()
	_, b, err := ws.Read(ctx)
	if err != nil {
		t.Fatalf("read: %v", err)
	}
	var f Frame
	if err := json.Unmarshal(b, &f); err != nil {
		t.Fatal(err)
	}
	return f
}

// words answers with each word of the request's "say", waiting gap between them, until cancelled.
type words struct {
	gap     time.Duration
	stopped atomic.Int32
	fail    bool
}

func (w *words) Chat(ctx context.Context, body json.RawMessage, sendPart func(string) error) error {
	var req struct{ Say string }
	_ = json.Unmarshal(body, &req)
	if w.fail {
		return errors.New("the model server failed: it should never reach the relay")
	}
	for _, word := range strings.Fields(req.Say) {
		select {
		case <-ctx.Done():
			w.stopped.Add(1)
			return ctx.Err()
		case <-time.After(w.gap):
		}
		if err := sendPart(word); err != nil {
			return err
		}
	}
	return nil
}

func client(t *testing.T, chat Chatter) *Client {
	c := &Client{
		Machine: "machine-7",
		Allowed: func(u *url.URL) bool { return u.Scheme == "ws" && u.Hostname() == "127.0.0.1" },
		Chat:    chat,
		Log:     slog.New(slog.NewTextHandler(io.Discard, nil)),
	}
	ctx, cancel := context.WithCancel(context.Background())
	t.Cleanup(func() { c.Stop(); cancel() })
	c.Start(ctx)
	return c
}

func TestAChatIsAnsweredPartByPartOnTheSocketItCameFrom(t *testing.T) {
	r := newRelay(t, "rev-1", "relay-tok")
	c := client(t, &words{})
	c.Update(State{Relays: []string{r.addr()}, Token: "relay-tok"})
	ws := r.next(t)
	if got := r.machine.Load(); got != "machine-7" {
		t.Fatalf("machine = %v", got)
	}
	send(t, ws, Frame{T: "chat", ID: "c1", Body: json.RawMessage(`{"say":"one two three"}`)})
	var got []string
	for {
		f := recv(t, ws)
		if f.ID != "c1" {
			t.Fatalf("frame for another chat: %+v", f)
		}
		if f.T == "end" {
			break
		}
		if f.T != "chunk" {
			t.Fatalf("frame = %+v", f)
		}
		got = append(got, f.Data)
	}
	if strings.Join(got, " ") != "one two three" {
		t.Fatalf("answer = %v", got)
	}
	if c.Connected() != 1 {
		t.Fatalf("connected = %d", c.Connected())
	}
}

func TestAChatIsRefusedWithACodeWhenTheMachineMayNotAnswer(t *testing.T) {
	for _, tc := range []struct {
		name string
		chat Chatter
		st   State
		code string
	}{
		{"no model", nil, State{}, CodeNotServing},
		{"policy says no_chat", &words{}, State{NoChat: true}, CodeNoChat},
		{"paused at the machine", &words{}, State{Paused: true}, CodePaused},
		{"the model fails", &words{fail: true}, State{}, CodeModel},
	} {
		t.Run(tc.name, func(t *testing.T) {
			r := newRelay(t, "rev-1", "relay-tok")
			c := client(t, tc.chat)
			tc.st.Relays, tc.st.Token = []string{r.addr()}, "relay-tok"
			c.Update(tc.st)
			ws := r.next(t)
			send(t, ws, Frame{T: "chat", ID: "c1", Body: json.RawMessage(`{"say":"secret words"}`)})
			f := recv(t, ws)
			if f.T != "error" || f.ID != "c1" || f.Msg != tc.code {
				t.Fatalf("frame = %+v, want error %s", f, tc.code)
			}
			if strings.Contains(f.Msg, "secret") || f.Data != "" {
				t.Fatal("the prompt went back in an error")
			}
		})
	}
}

func TestOnlyARelayOnTheBuiltInListIsDialled(t *testing.T) {
	r := newRelay(t, "rev-1", "relay-tok")
	c := client(t, &words{})
	c.Allowed = func(*url.URL) bool { return false }
	c.Update(State{Relays: []string{r.addr(), "wss://relay.example/v1/x", "not a url"}, Token: "relay-tok"})
	r.none(t, 300*time.Millisecond)
	if r.dials.Load() != 0 {
		t.Fatal("dialled a relay that is not on the list")
	}
}

func TestHostListTakesOnlyWssToANamedHost(t *testing.T) {
	ok := HostList([]string{"Relay-A.example", " "})
	for raw, want := range map[string]bool{
		"wss://relay-a.example":      true,
		"wss://RELAY-A.example":      true,
		"ws://relay-a.example":       false,
		"https://relay-a.example":    false,
		"wss://relay-a.example:8443": false,
		"wss://relay-a.example:443":  true,
		"wss://relay-b.example":      false,
		"wss://relay-a.example.evil": false,
		"wss://":                     false,
	} {
		u, _ := url.Parse(raw)
		if ok(u) != want {
			t.Errorf("%s: %v", raw, !want)
		}
	}
}

func TestA4001StopsTheLinkUntilWedgeHandsOutANewToken(t *testing.T) {
	r := newRelay(t, "rev-1", "relay-tok")
	var cuts atomic.Int32
	c := client(t, &words{})
	c.Renew = 50 * time.Millisecond
	c.Cut = func() { cuts.Add(1) }
	c.Update(State{Relays: []string{r.addr()}, Token: "relay-tok"})
	ws := r.next(t)
	_ = ws.Close(CloseRemoved, "removed")
	r.none(t, 400*time.Millisecond) // eight renewals' worth: none tried with the cut token
	if cuts.Load() != 1 {
		t.Fatalf("cut called %d times", cuts.Load())
	}
	r.token.Store("relay-tok-2") // a machine that was not removed after all gets a new token
	c.Update(State{Relays: []string{r.addr()}, Token: "relay-tok-2"})
	r.next(t)
}

func TestASocketIsRenewedWhileAnAnswerStaysWholeOnTheSocketItCameOn(t *testing.T) {
	r := newRelay(t, "rev-1", "relay-tok")
	c := client(t, &words{gap: 40 * time.Millisecond})
	c.Renew = 100 * time.Millisecond
	c.Update(State{Relays: []string{r.addr()}, Token: "relay-tok"})
	first := r.next(t)
	send(t, first, Frame{T: "chat", ID: "c1",
		Body: json.RawMessage(`{"say":"a b c d e f g h i j k l m n o"}`)})
	// Read every frame on whichever socket it arrives; the answer must be whole and in order.
	frames := make(chan Frame, 64)
	var wg sync.WaitGroup
	var onOthers atomic.Int32
	read := func(ws *websocket.Conn) {
		defer wg.Done()
		for {
			_, b, err := ws.Read(context.Background())
			if err != nil {
				return
			}
			var f Frame
			_ = json.Unmarshal(b, &f)
			if ws != first {
				onOthers.Add(1)
			}
			frames <- f
		}
	}
	wg.Add(1)
	go read(first)
	// Renewals keep coming every 100 ms: read every socket the machine opens.
	stop := make(chan struct{})
	defer close(stop)
	opened := atomic.Int32{}
	go func() {
		for {
			select {
			case ws := <-r.socks:
				opened.Add(1)
				wg.Add(1)
				go read(ws)
			case <-stop:
				return
			}
		}
	}()
	var got []string
	deadline := time.After(5 * time.Second)
	for done := false; !done; {
		select {
		case f := <-frames:
			switch f.T {
			case "chunk":
				got = append(got, f.Data)
			case "end":
				done = true
			default:
				t.Fatalf("frame = %+v", f)
			}
		case <-deadline:
			t.Fatalf("no end; got %v", got)
		}
	}
	if strings.Join(got, "") != "abcdefghijklmno" {
		t.Fatalf("answer = %v", got)
	}
	if opened.Load() < 2 {
		t.Fatalf("only %d renewals while answering", opened.Load())
	}
	if onOthers.Load() != 0 {
		t.Fatalf("%d parts went on a newer socket while the first was open", onOthers.Load())
	}
}

func TestWhenTheChatsSocketClosesTheRestOfTheAnswerMovesToANewerOne(t *testing.T) {
	r := newRelay(t, "rev-1", "relay-tok")
	// Slow enough to outlast the pause before a socket asked for this soon after the last one.
	c := client(t, &words{gap: 400 * time.Millisecond})
	c.Update(State{Relays: []string{r.addr()}, Token: "relay-tok"})
	first := r.next(t)
	connected(t, c)
	send(t, first, Frame{T: "chat", ID: "c1", Body: json.RawMessage(`{"say":"a b c d e f g h"}`)})
	if f := recv(t, first); f.T != "chunk" || f.Data != "a" {
		t.Fatalf("frame = %+v", f)
	}
	// A newer socket to the same instance, then the chat's own socket goes.
	c.mu.Lock()
	l := c.links[firstLink(c)]
	c.mu.Unlock()
	l.poke()
	second := r.next(t)
	_ = first.Close(websocket.StatusGoingAway, "gone")
	var got []string
	for {
		f := recv(t, second)
		if f.T == "end" {
			break
		}
		if f.T != "chunk" {
			t.Fatalf("frame = %+v", f)
		}
		got = append(got, f.Data)
	}
	// Words written into the closing socket may be lost with it; what moved is in order and ends it.
	if len(got) == 0 || got[len(got)-1] != "h" || !strings.Contains("bcdefgh", strings.Join(got, "")) {
		t.Fatalf("moved = %v", got)
	}
}

func firstLink(c *Client) string {
	for u := range c.links {
		return u
	}
	return ""
}

// The relay says hello, then at once asks for another socket, as an instance being replaced
// does until traffic moves.
func TestARelayAskingEveryNewSocketToReconnectIsNotHammered(t *testing.T) {
	var dials atomic.Int32
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, q *http.Request) {
		dials.Add(1)
		ws, err := websocket.Accept(w, q, nil)
		if err != nil {
			return
		}
		send(t, ws, Frame{T: "hello", Msg: "draining"})
		send(t, ws, Frame{T: "reconnect"})
		<-q.Context().Done()
	}))
	t.Cleanup(srv.Close)
	c := client(t, &words{})
	c.Update(State{Relays: []string{strings.Replace(srv.URL, "http://", "ws://", 1)}, Token: "relay-tok"})
	time.Sleep(1500 * time.Millisecond)
	// Waits of 0.5–1 s, then 1–2 s: two or three dials, never a spin of hundreds.
	if n := dials.Load(); n > 4 {
		t.Fatalf("%d dials in 1.5 s", n)
	}
}

func TestACancelStopsTheChat(t *testing.T) {
	r := newRelay(t, "rev-1", "relay-tok")
	w := &words{gap: 50 * time.Millisecond}
	c := client(t, w)
	c.Update(State{Relays: []string{r.addr()}, Token: "relay-tok"})
	ws := r.next(t)
	send(t, ws, Frame{T: "chat", ID: "c1", Body: json.RawMessage(`{"say":"a b c d e f g h i j"}`)})
	if f := recv(t, ws); f.T != "chunk" {
		t.Fatalf("frame = %+v", f)
	}
	send(t, ws, Frame{T: "cancel", ID: "c1"})
	deadline := time.Now().Add(2 * time.Second)
	for w.stopped.Load() == 0 && time.Now().Before(deadline) {
		time.Sleep(10 * time.Millisecond)
	}
	if w.stopped.Load() != 1 {
		t.Fatal("the chat went on after cancel")
	}
}

func TestNoTokenOrNoRelaysClosesEverySocket(t *testing.T) {
	r := newRelay(t, "rev-1", "relay-tok")
	c := client(t, &words{})
	c.Update(State{Relays: []string{r.addr()}, Token: "relay-tok"})
	ws := r.next(t)
	connected(t, c)
	c.Update(State{Relays: []string{r.addr()}})
	ctx, cancel := context.WithTimeout(context.Background(), 3*time.Second)
	defer cancel()
	if _, _, err := ws.Read(ctx); websocket.CloseStatus(err) != websocket.StatusNormalClosure {
		t.Fatalf("socket not closed: %v", err)
	}
	if c.Connected() != 0 {
		t.Fatal("still connected")
	}
}

// refusing waits (sending wait frames), then refuses with code, or with code after one word.
type refusing struct {
	code      string
	afterWord bool
}

type refused string

func (r refused) Error() string   { return string(r) }
func (r refused) Refusal() string { return string(r) }

func (r *refusing) Chat(ctx context.Context, body json.RawMessage, sendPart func(string) error) error {
	for i := 0; i < 2; i++ {
		if err := sendPart(""); err != nil { // the model server is starting
			return err
		}
	}
	if r.afterWord {
		if err := sendPart("one"); err != nil {
			return err
		}
	}
	return refused(r.code)
}

func TestWaitFramesKeepAChatAliveAndARefusalCarriesItsOwnCode(t *testing.T) {
	for _, tc := range []struct {
		name  string
		chat  *refusing
		parts int
		code  string
	}{
		{"not served here", &refusing{code: CodeNotServing}, 0, CodeNotServing},
		{"a body with no model", &refusing{code: CodeBadRequest}, 0, CodeBadRequest},
		{"a code the relay does not know", &refusing{code: "weird"}, 0, CodeModel},
		{"after a word it is the model's failure", &refusing{code: CodeNotServing, afterWord: true}, 1, CodeModel},
	} {
		t.Run(tc.name, func(t *testing.T) {
			r := newRelay(t, "rev-1", "relay-tok")
			c := client(t, tc.chat)
			c.Update(State{Relays: []string{r.addr()}, Token: "relay-tok"})
			ws := r.next(t)
			send(t, ws, Frame{T: "chat", ID: "c1", Body: json.RawMessage(`{"model":"m"}`)})
			waits, parts := 0, 0
			for {
				f := recv(t, ws)
				switch f.T {
				case "wait":
					if f.ID != "c1" || f.Data != "" {
						t.Fatalf("wait frame = %+v", f)
					}
					waits++
					continue
				case "chunk":
					parts++
					continue
				}
				if f.T != "error" || f.Msg != tc.code {
					t.Fatalf("frame = %+v, want error %s", f, tc.code)
				}
				break
			}
			if waits != 2 || parts != tc.parts {
				t.Fatalf("waits %d, parts %d", waits, parts)
			}
		})
	}
}
