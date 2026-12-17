package protocol

import "encoding/json"

// These are read loosely: an unknown field is ignored (SPEC "Rules" 2). Only orders are strict.

type System struct {
	OS           string `json:"os"`
	OSName       string `json:"os_name"` // what a person reads: "Ubuntu 24.04", "macOS 15.2", "Windows 11"
	Arch         string `json:"arch"`
	GPU          string `json:"gpu,omitempty"`
	SharedMemory *bool  `json:"shared_memory"`
	IsLaptop     *bool  `json:"is_laptop"`
}

type JoinRequest struct {
	Protocol  int    `json:"protocol"`
	JoinCode  string `json:"join_code"`
	PublicKey string `json:"public_key"`
	Version   string `json:"version"`
	Name      string `json:"name"`
	System    System `json:"system"`
}

type JoinAnswer struct {
	Protocol  int    `json:"protocol"`
	MachineID string `json:"machine_id"`
	// MatchSalt is base64url, at least 16 bytes, made by Wedge after it stored the public key.
	MatchSalt   string `json:"match_salt"`
	MatchCode   string `json:"match_code"`
	State       string `json:"state"`
	OrderKey    string `json:"order_key"`
	PollSeconds int    `json:"poll_seconds"`
}

type TokenRequest struct {
	Protocol  int    `json:"protocol"`
	MachineID string `json:"machine_id"`
	At        string `json:"at"`
	Nonce     string `json:"nonce"`
	Signature string `json:"signature"`
}

type TokenAnswer struct {
	Protocol int `json:"protocol"`
	// AccessToken is for Wedge only; RelayToken for the relays only, so a relay cannot act as the
	// machine towards Wedge.
	AccessToken string   `json:"access_token"`
	RelayToken  string   `json:"relay_token"`
	ExpiresIn   int      `json:"expires_in"`
	Relays      []string `json:"relays"`
	// Now is Wedge's clock. The machine checks order times against it, not only its own clock.
	Now string `json:"now"`
}

// MaxTokenSeconds is the longest an access token may last (R2.2).
const MaxTokenSeconds = 3600

type Running struct {
	OrderID  string `json:"order_id"`
	Attempt  int    `json:"attempt"`
	State    string `json:"state"`
	Progress int    `json:"progress"`
}

// Heartbeat's readings, models, bases and self_test keep the shapes of Wedge's machines contract
// (wedge-machines-v1); they pass through this program as JSON.
type Heartbeat struct {
	Protocol int             `json:"protocol"`
	Version  string          `json:"version"`
	Readings json.RawMessage `json:"readings"`
	Models   json.RawMessage `json:"models"`
	Bases    json.RawMessage `json:"bases"`
	SelfTest json.RawMessage `json:"self_test"`
	Running  []Running       `json:"running"`
	// Paused is true when someone paused LigaX's work on the machine itself (ligax-node pause).
	Paused bool `json:"paused"`
	// Limits are what the machine's own policy file allows; null means no limits.
	Limits *Limits `json:"limits"`
}

// Report tells Wedge what became of an order, or how a run is going (SPEC "Reports"). An order that
// is not a run's carries only OrderID, State (`done` or `refused`) and, when refused, Code.
type Report struct {
	Protocol int    `json:"protocol"`
	OrderID  string `json:"order_id,omitempty"`
	State    string `json:"state"`
	Code     string `json:"code,omitempty"`
	Message  string `json:"message,omitempty"`
}

// ReportRefused is the state of an order that was checked and not carried out, and
// CodeNotInThisVersion the code for an action this version does not carry out yet.
const (
	ReportDone           = "done"
	ReportRefused        = "refused"
	CodeNotInThisVersion = "not_in_this_version"
)

type Limits struct {
	NoTraining bool  `json:"no_training"`
	NoChat     bool  `json:"no_chat"`
	MemoryCap  int64 `json:"memory_cap_bytes,omitempty"`
}

type HeartbeatAnswer struct {
	Protocol    int      `json:"protocol"`
	Orders      []Signed `json:"orders"`
	NextSeconds int      `json:"next_seconds"`
}

// ErrorBody is every error, from Wedge and from the relays. Retry false means do not try again.
type ErrorBody struct {
	Error struct {
		Code    string `json:"code"`
		Message string `json:"message"`
		Retry   *bool  `json:"retry,omitempty"`
	} `json:"error"`
}

// Error codes a machine acts on.
const (
	CodeJoinCodeInvalid   = "join_code_invalid"
	CodeVersionTooOld     = "version_too_old"
	CodeWaitingApproval   = "waiting_approval"
	CodeRejected          = "rejected"
	CodeRemoved           = "removed"
	CodeAttemptSuperseded = "attempt_superseded"
	CodeMachineOffline    = "machine_offline"
	CodeRelayDraining     = "relay_draining"
	CodeAlreadyJoined     = "already_joined"
	CodeClockSkew         = "clock_skew"
	CodeBadProof          = "bad_proof"
	CodeTokenInvalid      = "token_invalid"
)

// Frame is one message on a relay socket (SPEC "Chat relays").
type Frame struct {
	T    string          `json:"t"`
	ID   string          `json:"id,omitempty"`
	Data string          `json:"data,omitempty"`
	Body json.RawMessage `json:"body,omitempty"`
	Msg  string          `json:"msg,omitempty"`
}

const (
	FrameHello     = "hello"
	FrameChat      = "chat"
	FrameChunk     = "chunk"
	FrameEnd       = "end"
	FrameError     = "error"
	FrameReconnect = "reconnect"
	FrameCancel    = "cancel"
	// CloseRemoved is the WebSocket close code a relay uses when the machine was removed (R2.3).
	CloseRemoved = 4001
)
