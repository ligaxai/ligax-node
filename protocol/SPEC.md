# ligax-node protocol, version 1

How a machine running `ligax-node` talks to Wedge (LigaX's fine-tuning and serving service), and to the two chat
relays. The Go package in this folder implements it; [`testdata/vectors/`](testdata/vectors/) holds byte-exact
examples that every implementation (this program, Wedge) must pass.

Every connection is opened **by the machine**. A machine never listens on a public port.

## Rules that apply to every message

1. **Each side states its protocol version.** Requests carry `"protocol": 1`. An answer from a newer Wedge keeps
   version 1 shapes for a version 1 machine.
2. **Unknown fields are ignored, never refused**, in both directions, so either side can add a field without
   breaking the other.
3. **Except inside a signed order.** An order is checked field by field; an unknown field, a missing field or a
   wrong type means the order is refused. The bytes that were signed are the bytes that are read: an order is never
   re-encoded before it is checked.
4. **Errors** are `{"error": {"code": "…", "message": "…"}}`. `message` is for people and may change; act on `code`.
5. **Prompts and answers are never logged or stored** by the program or the relays. Logs carry ids, sizes and times.
6. Times are RFC 3339 in UTC. Sizes are bytes. Base64 is base64url **without** padding (RFC 4648 §5).

## Identity

- The machine makes its own **Ed25519** key pair on first start and keeps the private half on its disk, readable
  by the program's own user only. Wedge keeps only the public half.
- **Match code.** People compare a short code on the screen with the one the machine prints, before they approve
  it. It is made from the public key, so a different machine cannot show the same code:

  `match_code = first 8 characters of base32(SHA-256(public key))`, upper case, RFC 4648 alphabet, shown as
  `ABCD-EFGH`. The 32 raw key bytes are hashed, not their base64 text.

- **Join code.** Made by Wedge, shown once, works once, lasts an hour, stored only as a hash. To the machine it is
  an opaque string of at most 128 characters. It only lets a machine *ask*: nothing is sent to a machine until a
  person approves it.

## Joining

`POST {wedge}/machines/agent/v1/join`

```json
{"protocol": 1, "join_code": "…", "public_key": "<base64url, 32 bytes>", "version": "0.1.0",
 "name": "workstation-7", "system": {"os": "linux", "arch": "arm64", "gpu": "…", "shared_memory": true,
 "is_laptop": false}}
```

`201` → `{"machine_id": "…", "match_code": "ABCD-EFGH", "state": "waiting_approval", "order_key": "<base64url>",
"poll_seconds": 10}`

`order_key` is Wedge's public key for signed orders. The machine pins it at join and uses no other.

Refusals: `join_code_invalid` (wrong, used or expired: one code, so a guesser learns nothing), `version_too_old`.

## Access token

`POST {wedge}/machines/agent/v1/token`

```json
{"protocol": 1, "machine_id": "…", "at": "2026-12-17T10:00:00Z", "nonce": "<base64url, 16 bytes>",
 "signature": "<base64url>"}
```

The signature is Ed25519 over the UTF-8 bytes of

```
ligax-node token v1
<machine_id>
<at>
<nonce>
```

(four lines joined by `\n`, no trailing newline). Wedge refuses an `at` more than 60 s from its clock and a nonce it
has seen in the last 10 minutes.

`200` → `{"access_token": "…", "expires_in": 3600, "relays": ["wss://…", "wss://…"]}`. `expires_in` is never more
than 3600. The token goes in `Authorization: Bearer` on everything below.

Refusals (`403`): `waiting_approval` (ask again after `poll_seconds`), `rejected`, `removed`. After `rejected` or
`removed` the machine stops asking and deletes its key.

## Heartbeat

`POST {wedge}/machines/agent/v1/heartbeat`, every 20 s.

```json
{"protocol": 1, "version": "0.1.0", "readings": {…}, "models": […], "bases": […], "self_test": {…} | null,
 "running": [{"order_id": "…", "attempt": 1, "state": "training", "progress": 42}]}
```

`readings`, `models`, `bases` and `self_test` have the shapes of the same fields in Wedge's machines contract
(`wedge-machines-v1`). `200` → `{"orders": [SignedOrder], "next_seconds": 20}`.

## Signed orders

Wedge tells a machine to do something only through a signed order. The program carries out a **fixed list of
actions**; it never runs a command it was sent.

```json
{"order": "<base64url of the order's exact JSON bytes>", "sig": "<base64url Ed25519 signature of those bytes>"}
```

The order itself, every field required, no others allowed:

| Field | Type | Meaning |
|---|---|---|
| `v` | int | `1` |
| `id` | string | unique; the machine refuses an id it has already carried out |
| `machine_id` | string | must be this machine |
| `action` | string | one of the actions below |
| `issued_at`, `expires_at` | time | refused after `expires_at`, or if `expires_at` is more than 10 minutes after `issued_at` |
| `args` | object | the action's own fields, checked as strictly as the order |

| `action` | `args` |
|---|---|
| `train.start` | `{"job_id", "attempt", "engine", "base": {"repo_id", "revision"}, "method", "settings": {…}, "links": {"dataset", "held_out", "events", "uploads"}}` |
| `train.stop` | `{"job_id", "attempt"}` |
| `model.start`, `model.stop`, `model.restart` | `{"name"}` |
| `adapter.load` | `{"name", "base": {"repo_id", "revision"}, "format", "link"}` |
| `adapter.unload` | `{"name"}` |
| `recheck` | `{}` |
| `update` | `{"version", "link", "sha256"}`. The download is also checked against the release signature (M8) |
| `remove` | `{}`. The machine stops everything, deletes its key and LigaX's files, and stops asking |

`attempt` rises every time Wedge hands a run to another machine. Reports and uploads carry it, so a machine that
lost a run cannot overwrite newer work.

`settings` inside `train.start` is the one place that is not checked field by field: its keys are the trainer's
(`epochs`, `learning_rate`, …) and the engine refuses what it does not know.

## Reports

`POST {wedge}/machines/agent/v1/report` `{"protocol": 1, "order_id", "attempt", "state", "progress", "message",
"metrics": […], "usage": {…}}`. `409 attempt_superseded` means the run moved: stop it and delete its files.

## Chat relays

The machine keeps a WebSocket to **each** relay in `relays`, at `GET {relay}/v1/machine?machine=<machine_id>` with
the access token. Frames are JSON text messages:

| `t` | From | Fields | Meaning |
|---|---|---|---|
| `hello` | relay | `msg`: the relay instance's revision | first frame on every socket |
| `chat` | relay | `id`, `body` | a chat request, passed through unchanged, for the local model server's chat route only |
| `chunk` | machine | `id`, `data` | part of the answer, in order |
| `end` | machine | `id` | the answer is complete |
| `error` | machine | `id`, `msg` | the answer failed; `msg` is a code, never the prompt |
| `reconnect` | relay | | this instance is being replaced: open a new socket, finish answers in flight on this one |

- A chat's answer goes back to the **same relay revision** the chat came from, on the newest socket to it. Chunks
  may move to a newer socket mid-answer; the relay matches them by `id`.
- Sockets are renewed before the relay's 60-minute limit, the new one opened before the old one is closed.
- A relay answers a caller with `503 {"code": "machine_offline" | "relay_draining", "retry": false}` at once.
  `retry: false` is the point: the engine would otherwise retry three times with waits.

## Versioning

A change that an older peer could misread is a new version (`/v2/…`, `"protocol": 2`, `"v": 2`); both versions are
served until no machine on the old one is left. Adding an optional field is not a new version, except inside a
signed order, where it is.
