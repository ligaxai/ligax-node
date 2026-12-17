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
			return &Error{Status: res.StatusCode, Code: e.Error.Code, Message: e.Error.Message}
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
	if Code(err) == "clock_skew" {
		// This machine's clock is off: take Wedge's from its answer and prove once more.
		c.mu.Lock()
		c.offset = c.dateOffset
		c.mu.Unlock()
		return c.token1(ctx, machineID, key)
	}
	return t, err
}

func (c *Client) token1(ctx context.Context, machineID string, key ed25519.PrivateKey) (string, error) {
	c.mu.Lock()
	if c.token != "" && time.Until(c.expires) > 5*time.Minute {
		t := c.token
		c.mu.Unlock()
		return t, nil
	}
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
		Signature: protocol.B64.EncodeToString(ed25519.Sign(key, proof)),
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
	return c.token, nil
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
