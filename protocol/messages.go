package protocol

import "encoding/json"

// These are read loosely: an unknown field is ignored (SPEC "Rules" 2). Only orders are strict.

type System struct {
	OS     string `json:"os"`
	OSName string `json:"os_name"` // what a person reads: "Ubuntu 24.04", "macOS 15.2", "Windows 11"
	Arch   string `json:"arch"`
	GPU    string `json:"gpu,omitempty"`
	// GPUDriver is the NVIDIA driver version ("580.95.05"); left out without one. Wedge tells a person
	// before anything is downloaded that a driver older than the packs need cannot run them (M7d).
	GPUDriver    string `json:"gpu_driver,omitempty"`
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
	// MatchCommit is MatchCommit(nonce) (match v3). The nonce itself is never sent here: only in a token
	// request, after the join answer with the salt has come back (SPEC "Identity").
	MatchCommit string `json:"match_commit,omitempty"`
}

type JoinAnswer struct {
	Protocol  int    `json:"protocol"`
	MachineID string `json:"machine_id"`
	// MatchSalt is base64url, at least 16 bytes, made by Wedge after it stored the public key.
	MatchSalt string `json:"match_salt"`
	// MatchCode is Wedge's copy, sent to a machine that joined without a commit. This program never reads
	// it: it shows the code it works out itself, and never a v2 one after sending a commit (SPEC "Identity").
	MatchCode   string `json:"match_code,omitempty"`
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
	// MatchNonce is the nonce of the match v3 commit, sent while the machine waits for approval; Wedge
	// takes the first one and ignores the rest. Not signed: the commit already binds it.
	MatchNonce string `json:"match_nonce,omitempty"`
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
	// Fetching is the base download going now, with its progress, or null (M7d).
	Fetching json.RawMessage `json:"fetching"`
	Running  []Running       `json:"running"`
	// Paused is true when someone paused LigaX's work on the machine itself (ligax-node pause).
	Paused bool `json:"paused"`
	// Limits are what the machine's own policy file allows; null means no limits.
	Limits *Limits `json:"limits"`
	// OnMains says whether the machine runs on mains power; left out when it cannot tell (a desktop, mostly).
	// Wedge places no run on a machine on battery (R3.4a).
	OnMains *bool `json:"on_mains,omitempty"`
	// ListSerial is the serial of the release list the machine holds (docs/release-list.md); left out when it
	// holds none. ReleaseProblem says why the machine cannot use a list, or takes no new work under it
	// (update_needed, release_list_stale, release_list_expired, no_release_list, a check's code); left out
	// when there is none, or the program uses no list (a test build).
	ListSerial     *int64 `json:"list_serial,omitempty"`
	ReleaseProblem string `json:"release_problem,omitempty"`
	// Update is a self-update under way, or one that failed in the last 24 hours (docs/release-list.md, "The
	// update order"); left out otherwise.
	Update *UpdateState `json:"update,omitempty"`
	// Packs are the engine packs the release list gives this machine, one per engine (release.Choose): what
	// Wedge's engine ↔ hardware table is checked against (R1.4). Left out by a build that uses no list.
	Packs []PackChoice `json:"packs,omitempty"`
	// MemoryReservePct is the share of the machine's memory its guard keeps free for everyone else (internal/guard:
	// 20 unless the machine's policy file keeps more): what a training here may never take, and what the room for
	// model servers is worked out from. Left out by a program before 0.2 (Wedge then assumes the old 20).
	MemoryReservePct int `json:"memory_reserve_pct,omitempty"`
	// ServeMemory is the room this machine keeps for model servers and what declared servers take of it (M2,
	// model.serve): Wedge declares a server only where its memory need fits. Left out when memory cannot be read.
	ServeMemory *ServeMemory `json:"serve_memory,omitempty"`
	// Engines say what each pack on this machine does here: which adapter formats a serve pack serves, whether
	// it serves a base alone, and what a trainer builds. Wedge reads these instead of naming packs itself.
	// Left out when the machine has no pack it can use.
	Engines []EngineUse `json:"engines,omitempty"`
}

// ServeMemory is the heartbeat's serve_memory: RoomBytes is the machine's memory less the guard's reserve and a
// margin, within its policy's cap (what every declared server's budget together may come to); CommittedBytes is
// what the declared servers' budgets come to now, stopped ones included (they keep their place).
type ServeMemory struct {
	RoomBytes      int64 `json:"room_bytes"`
	CommittedBytes int64 `json:"committed_bytes"`
	// Exclusive: a server made by adapter.load alone (no budget) runs here and takes the whole machine, so no
	// other base is served beside it until it is unserved or declared with model.serve.
	Exclusive bool `json:"exclusive,omitempty"`
}

// EngineUse is one engine's line in the heartbeat's engines.
type EngineUse struct {
	Engine string `json:"engine"`
	Kind   string `json:"kind"` // "train" or "serve"
	// Serves are the adapter formats a serve pack serves here (adapter.load), and ServesBase whether it serves a
	// base with no adapter (model.serve base_chat). Serve engines are listed only where the machine serves.
	Serves     []string `json:"serves,omitempty"`
	ServesBase bool     `json:"serves_base,omitempty"`
	// Builds are the build.start kinds a trainer makes here ("merged", "compact").
	Builds []string `json:"builds,omitempty"`
}

// UpdateState is the heartbeat's `update`. While one is under way: To, State (downloading, switching,
// checking) and Since. For 24 hours after one failed: To, State "failed", Code and At.
type UpdateState struct {
	To    string `json:"to"`
	State string `json:"state"`
	Since string `json:"since,omitempty"`
	Code  string `json:"code,omitempty"`
	At    string `json:"at,omitempty"`
}

// The states an UpdateState may carry.
const (
	UpdateDownloading = "downloading"
	UpdateSwitching   = "switching"
	UpdateChecking    = "checking"
	UpdateFailed      = "failed"
)

// PackChoice names one pack the machine runs, as the release list names it.
type PackChoice struct {
	Engine  string `json:"engine"`
	Version string `json:"version"`
	Target  string `json:"target"`
}

// Report tells Wedge what became of an order, or how a run is going (SPEC "Reports"). An order that
// is not a run's carries only OrderID, State (`done` or `refused`) and, when refused, Code. A run's
// report carries JobID and Attempt, and the rest as the run has them.
type Report struct {
	Protocol int            `json:"protocol"`
	OrderID  string         `json:"order_id,omitempty"`
	JobID    string         `json:"job_id,omitempty"`
	Attempt  int            `json:"attempt,omitempty"`
	State    string         `json:"state"`
	Progress *int           `json:"progress,omitempty"`
	Code     string         `json:"code,omitempty"`
	Message  string         `json:"message,omitempty"`
	Metrics  []Metric       `json:"metrics,omitempty"`
	Usage    *Usage         `json:"usage,omitempty"`
	Adapter  *AdapterReport `json:"adapter,omitempty"`
	// Output names the files a finished build stored (build.start), for Wedge to check against storage as it
	// checks a run's adapter. Set only with `done`, on a build's last report; never with Adapter.
	Output *OutputReport `json:"output,omitempty"`
}

// OutputReport is a finished build's files: Kind as the order asked, Format what the files are
// (OutputMerged for merged, OutputGGUF for compact).
type OutputReport struct {
	Kind   string        `json:"kind"`
	Format string        `json:"format"`
	Files  []PlannedFile `json:"files"`
}

// Output formats a build stores, by kind.
const (
	OutputMerged = "merged-safetensors" // a Hugging Face folder: safetensors shards, config and tokenizer
	OutputGGUF   = "gguf"               // one GGUF file, q4_k_m
)

// OutputFormat is the format each build kind stores.
var OutputFormat = map[string]string{BuildMerged: OutputMerged, BuildCompact: OutputGGUF}

// Metric is one point of a run's curve; a field the trainer did not give is left out.
type Metric struct {
	Step         int      `json:"step"`
	Loss         *float64 `json:"loss,omitempty"`
	EvalLoss     *float64 `json:"eval_loss,omitempty"`
	LearningRate *float64 `json:"learning_rate,omitempty"`
	Epoch        *float64 `json:"epoch,omitempty"`
}

// Usage only ever grows within a run: Wedge keeps the largest it was told.
type Usage struct {
	GPUSeconds    float64 `json:"gpu_seconds"`
	TrainedTokens *int64  `json:"trained_tokens,omitempty"`
}

// AdapterReport names the files a finished run stored, for Wedge to check against storage (R5.5a).
type AdapterReport struct {
	Format string        `json:"format"`
	Files  []PlannedFile `json:"files"`
}

// PlannedFile is one file to upload, or one uploaded.
type PlannedFile struct {
	Name   string `json:"name"`
	Size   int64  `json:"size"`
	SHA256 string `json:"sha256"`
}

// Run states a report may carry (SPEC "Reports").
const (
	RunPreparing = "preparing"
	RunTraining  = "training"
	RunSaving    = "saving"
	// RunBuilding is a build's state while its pack merges or converts (build.start); a training never says it.
	RunBuilding  = "building"
	RunUploading = "uploading"
	RunDone      = "done"
	RunFailed    = "failed"
	RunStopped   = "stopped"
)

// UploadRequest asks for one link per file of a finished run (SPEC "Uploads").
type UploadRequest struct {
	Protocol int           `json:"protocol"`
	JobID    string        `json:"job_id"`
	Attempt  int           `json:"attempt"`
	Files    []PlannedFile `json:"files"`
}

// UploadLink is a PUT link for one file, with the headers it was signed for, sent exactly as given.
type UploadLink struct {
	Name    string            `json:"name"`
	Link    string            `json:"link"`
	Headers map[string]string `json:"headers"`
}

type UploadAnswer struct {
	Protocol  int          `json:"protocol"`
	Links     []UploadLink `json:"links"`
	ExpiresAt string       `json:"expires_at"`
}

// PoolRegistryToken is Wedge's answer to `POST …/agent/v1/pool/registry-token` (SPEC "Pool channel"): a
// short-lived token that reads the pool registry only, given only to machines LigaX owns. The program checks
// Registry against the pool registry built into it, uses the token for one pull, and never logs or keeps it.
type PoolRegistryToken struct {
	Registry  string `json:"registry"`
	Username  string `json:"username"`
	Token     string `json:"token"`
	ExpiresAt string `json:"expires_at"`
}

// ReportRefused is the state of an order that was checked and not carried out, and
// CodeNotInThisVersion the code for an action this version does not carry out yet.
const (
	ReportDone           = "done"
	ReportRefused        = "refused"
	ReportDeleted        = "deleted" // adapter.delete: its files are gone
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
	// ReleaseSerial is the highest release-list serial Wedge holds. A hint only: a machine below it fetches
	// the list from the release address and checks it itself. Left out by a Wedge that does not send it.
	ReleaseSerial *int64 `json:"release_serial,omitempty"`
	// MayTest says whether the machine may run its own self-test now (M7d). A workspace's machine is
	// tested only after a person in that workspace allows it, and Wedge's consent otherwise reaches the
	// machine only as a download order: without this a re-test after an update would run unasked. Nil
	// from a Wedge that does not send it, which the program reads as allowed, as before; until the first
	// answer since it started, the program reads held.
	MayTest *bool `json:"may_test,omitempty"`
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
	CodeApproved          = "approved" // a withdraw that came too late: the machine was approved
	CodeAttemptSuperseded = "attempt_superseded"
	CodeMachineOffline    = "machine_offline"
	CodeRelayDraining     = "relay_draining"
	CodeAlreadyJoined     = "already_joined"
	// CodeMatchRevealWrong: the nonce sent does not open the commit sent at join. Wedge removes the machine;
	// it deletes its key and does not try again.
	CodeMatchRevealWrong = "match_reveal_wrong"
	CodeClockSkew        = "clock_skew"
	CodeBadProof         = "bad_proof"
	CodeTokenInvalid     = "token_invalid"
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
