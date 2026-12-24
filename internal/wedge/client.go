// Package wedge calls LigaX's service: join, token and heartbeat (protocol v1). Every call is made by
// the machine; nothing here listens.
package wedge

import (
	"bytes"
	"context"
	"crypto/ed25519"
	"crypto/rand"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"net/http"
	"net/url"
	"strings"
	"sync"
	"time"

	"github.com/ligaxai/ligax-node/protocol"
)

const maxAnswer = 1 << 20

// Error is a refusal from Wedge. Code is what to act on; Message is for people.
type Error struct {
	Status  int
	Code    string
	Message string
}

func (e *Error) Error() string {
	if e.Message != "" {
		return e.Message
	}
	return fmt.Sprintf("Wedge answered %d %s", e.Status, e.Code)
}

// Code returns the refusal code of err, or "" when it is not a refusal (a lost connection).
func Code(err error) string {
	var e *Error
	if errors.As(err, &e) {
		return e.Code
	}
	return ""
}

// Unreachable says whether err means Wedge did not answer as itself: no connection, or a server
// error. Such a machine is offline; a refusal with Wedge's own code is not.
func Unreachable(err error) bool {
	var e *Error
	if !errors.As(err, &e) {
		return true
	}
	return e.Status >= 500 || strings.HasPrefix(e.Code, "http_")
}

type Client struct {
	Base    string // e.g. https://…/api/platform
	HTTP    *http.Client
	Version string

	mu      sync.Mutex
	token   string
	expires time.Time
	offset  time.Duration // Wedge's clock minus ours
	// From the Date header of Wedge's last answer: used when a proof was refused as off the clock.
	dateOffset time.Duration
	relays     []string
	relayT     string
	// matchNonce is revealed in each token request until one is granted (match v3, SPEC "Identity").
	matchNonce string
}

// RevealMatch has every token request carry the match v3 nonce until a token is granted: Wedge takes the
// first, and ignores the rest. Set only once the join answer with the salt is in (SPEC "Identity": the
// nonce is never in the join request), from what this machine itself saved, never from Wedge.
func (c *Client) RevealMatch(nonce string) {
	c.mu.Lock()
	c.matchNonce = nonce
	c.mu.Unlock()
}

func New(base, version string) (*Client, error) {
	u, err := url.Parse(base)
	if err != nil || u.Scheme != "https" || u.Host == "" {
		// Plain http only to this machine itself, for tests and a laptop's own Wedge.
		if err != nil || u.Scheme != "http" || (u.Hostname() != "127.0.0.1" && u.Hostname() != "localhost") {
			return nil, errors.New("the Wedge address must be https://")
		}
	}
	return &Client{
		Base:    strings.TrimRight(base, "/"),
		HTTP:    &http.Client{Timeout: 30 * time.Second},
		Version: version,
	}, nil
}

// Now is Wedge's time as best known: orders are checked against it, so a machine whose own clock
// is wrong neither refuses every order nor accepts expired ones (SPEC "Access token").
func (c *Client) Now() time.Time {
	c.mu.Lock()
	defer c.mu.Unlock()
	return time.Now().Add(c.offset).UTC()
}

// MaxOrderOffset is how far Wedge's clock may be from this machine's and still be used to judge an
// order's expiry. Past it, orders wait for the machine's clock to be set: an answer that moved
// Wedge's time back by a day must not make yesterday's orders valid again.
const MaxOrderOffset = 5 * time.Minute

// OrderNow is the time orders are checked against, and false when the two clocks are too far apart.
func (c *Client) OrderNow() (time.Time, bool) {
	c.mu.Lock()
	off := c.offset
	c.mu.Unlock()
	if off > MaxOrderOffset || off < -MaxOrderOffset {
		return time.Time{}, false
	}
	return time.Now().Add(off).UTC(), true
}

// maxMessage keeps a refusal's text to a line: it is logged and shown, and a broken or hostile
// answer must not fill the disk.
const maxMessage = 300

func (c *Client) post(ctx context.Context, path, bearer string, in, out any) error {
	body, err := json.Marshal(in)
	if err != nil {
		return err
	}
	req, err := http.NewRequestWithContext(ctx, http.MethodPost, c.Base+path, bytes.NewReader(body))
	if err != nil {
		return err
	}
	req.Header.Set("Content-Type", "application/json")
	req.Header.Set("User-Agent", "ligax-node/"+c.Version)
	if bearer != "" {
		req.Header.Set("Authorization", "Bearer "+bearer)
	}
	sent := time.Now()
	res, err := c.HTTP.Do(req)
	if err != nil {
		return err
	}
	defer res.Body.Close()
	if d, err := http.ParseTime(res.Header.Get("Date")); err == nil {
		// To the second only, so kept as a fallback: a token answer's `now` replaces it.
		c.mu.Lock()
		c.dateOffset = d.Sub(sent.Add(time.Since(sent) / 2))
		c.mu.Unlock()
	}
	b, err := io.ReadAll(io.LimitReader(res.Body, maxAnswer))
	if err != nil {
		return err
	}
	if res.StatusCode >= 300 {
		var e protocol.ErrorBody
		if json.Unmarshal(b, &e) == nil && e.Error.Code != "" {
			return &Error{Status: res.StatusCode, Code: short(e.Error.Code, 64), Message: short(e.Error.Message, maxMessage)}
		}
		return &Error{Status: res.StatusCode, Code: fmt.Sprintf("http_%d", res.StatusCode)}
	}
	if out == nil {
		return nil
	}
	return json.Unmarshal(b, out)
}

func (c *Client) Join(ctx context.Context, req protocol.JoinRequest) (*protocol.JoinAnswer, error) {
	req.Protocol, req.Version = 1, c.Version
	var a protocol.JoinAnswer
	if err := c.post(ctx, "/machines/agent/v1/join", "", req, &a); err != nil {
		return nil, err
	}
	if a.MachineID == "" || a.MatchSalt == "" || a.OrderKey == "" {
		return nil, errors.New("Wedge's answer to the join is missing fields")
	}
	return &a, nil
}

// Token returns a live access token, asking for a new one when the old one has under five minutes
// left. A waiting machine gets a refusal with code waiting_approval.
func (c *Client) Token(ctx context.Context, machineID string, key ed25519.PrivateKey) (string, error) {
	t, err := c.token1(ctx, machineID, key)
	if Code(err) == protocol.CodeClockSkew {
		// This machine's clock is off: take Wedge's from its answer and prove once more.
		c.mu.Lock()
		c.offset = c.dateOffset
		c.mu.Unlock()
		return c.token1(ctx, machineID, key)
	}
	return t, err
}

// Withdraw takes back the join of a machine still waiting for approval (SPEC "Withdraw"). It returns
// nil when Wedge no longer lists it as waiting (withdrawn, or already removed), and an error carrying
// CodeApproved when it was approved first.
func (c *Client) Withdraw(ctx context.Context, machineID string, key ed25519.PrivateKey) error {
	nonce := make([]byte, 16)
	if _, err := rand.Read(nonce); err != nil {
		return err
	}
	at := c.Now().Format("2006-01-02T15:04:05Z")
	n := protocol.B64.EncodeToString(nonce)
	proof, err := protocol.WithdrawProof(machineID, at, n)
	if err != nil {
		return err
	}
	req := protocol.TokenRequest{
		Protocol: 1, MachineID: machineID, At: at, Nonce: n,
		Signature: protocol.B64.EncodeToString(ed25519.Sign(key, proof)),
	}
	err = c.post(ctx, "/machines/agent/v1/withdraw", "", req, nil)
	if Code(err) == protocol.CodeRemoved || Code(err) == protocol.CodeRejected {
		return nil // already gone: what the withdraw was for
	}
	return err
}

func (c *Client) token1(ctx context.Context, machineID string, key ed25519.PrivateKey) (string, error) {
	c.mu.Lock()
	if c.token != "" && time.Until(c.expires) > 5*time.Minute {
		t := c.token
		c.mu.Unlock()
		return t, nil
	}
	reveal := c.matchNonce
	c.mu.Unlock()
	nonce := make([]byte, 16)
	if _, err := rand.Read(nonce); err != nil {
		return "", err
	}
	at := c.Now().Format("2006-01-02T15:04:05Z")
	n := protocol.B64.EncodeToString(nonce)
	proof, err := protocol.TokenProof(machineID, at, n)
	if err != nil {
		return "", err
	}
	req := protocol.TokenRequest{
		Protocol: 1, MachineID: machineID, At: at, Nonce: n,
		Signature:  protocol.B64.EncodeToString(ed25519.Sign(key, proof)),
		MatchNonce: reveal,
	}
	var a protocol.TokenAnswer
	sent := time.Now()
	if err := c.post(ctx, "/machines/agent/v1/token", "", req, &a); err != nil {
		return "", err
	}
	if a.AccessToken == "" || a.ExpiresIn <= 0 {
		return "", errors.New("Wedge's token answer is missing fields")
	}
	life := time.Duration(min(a.ExpiresIn, 3600)) * time.Second
	c.mu.Lock()
	defer c.mu.Unlock()
	if now, err := time.Parse(time.RFC3339, a.Now); err == nil {
		// Half the round trip is the best guess of when Wedge read its clock.
		c.offset = now.Sub(sent.Add(time.Since(sent) / 2))
	}
	c.token, c.expires, c.relays, c.relayT = a.AccessToken, sent.Add(life), a.Relays, a.RelayToken
	c.matchNonce = "" // approved: the code is spent, and nothing after this needs the nonce
	return c.token, nil
}

// Relay is the relay addresses and relay token from Wedge's last token answer. The relay token is
// minted with the access token and lives as long, so it is renewed whenever Token renews.
func (c *Client) Relay() ([]string, string) {
	c.mu.Lock()
	defer c.mu.Unlock()
	return append([]string(nil), c.relays...), c.relayT
}

// Forget drops the token, after Wedge refused it.
func (c *Client) Forget() {
	c.mu.Lock()
	c.token = ""
	c.mu.Unlock()
}

func (c *Client) Heartbeat(ctx context.Context, token string, hb protocol.Heartbeat) (*protocol.HeartbeatAnswer, error) {
	hb.Protocol, hb.Version = 1, c.Version
	var a protocol.HeartbeatAnswer
	if err := c.post(ctx, "/machines/agent/v1/heartbeat", token, hb, &a); err != nil {
		return nil, err
	}
	return &a, nil
}

// Report sends one report. Wedge's answer has nothing in it this program needs.
func (c *Client) Report(ctx context.Context, token string, r protocol.Report) error {
	r.Protocol = 1
	var a struct{}
	return c.post(ctx, "/machines/agent/v1/report", token, r, &a)
}

// Uploads asks for a link per file of a finished run. Every link is still checked against the bucket
// list by the caller: this answer is not signed.
func (c *Client) Uploads(ctx context.Context, token string, r protocol.UploadRequest) (*protocol.UploadAnswer, error) {
	r.Protocol = 1
	var a protocol.UploadAnswer
	if err := c.post(ctx, "/machines/agent/v1/uploads", token, r, &a); err != nil {
		return nil, err
	}
	return &a, nil
}

// PoolRegistryToken asks for a token that reads the pool registry (SPEC "Pool channel"). Wedge answers 404
// to a machine LigaX does not own, and when the pool channel is off. The answer is checked for its fields
// here; which registry it is for is checked by the caller, against the one built into the program. No error
// from here carries the token.
func (c *Client) PoolRegistryToken(ctx context.Context, token string) (*protocol.PoolRegistryToken, error) {
	var a protocol.PoolRegistryToken
	if err := c.post(ctx, "/machines/agent/v1/pool/registry-token", token, map[string]int{"protocol": 1}, &a); err != nil {
		return nil, err
	}
	if a.Registry == "" || a.Username == "" || a.Token == "" {
		return nil, errors.New("Wedge's registry token answer is missing fields")
	}
	if _, err := time.Parse(time.RFC3339, a.ExpiresAt); err != nil {
		return nil, errors.New("Wedge's registry token answer has no readable expires_at")
	}
	return &a, nil
}

func short(s string, n int) string {
	if r := []rune(s); len(r) > n {
		return string(r[:n]) + "…"
	}
	return s
}
