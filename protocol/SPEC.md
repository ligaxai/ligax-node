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
3. **Except inside a signed order.** An order is checked field by field; an unknown field, a missing field, a
   wrong type or the same key twice means the order is refused. Keys are compared **exactly**, byte for byte and
   case-sensitively: `Action` is an unknown field, not `action`. The bytes that were signed are the bytes that are
   read: an order is never re-encoded before it is checked.
4. **Errors** are `{"error": {"code": "…", "message": "…"}}`. `message` is for people and may change; act on `code`.
5. **Prompts and answers are never logged or stored** by the program or the relays. Logs carry ids, sizes and times.
6. Times are RFC 3339 in UTC (`Z`); inside an order, another offset is refused. Sizes are bytes. Base64 is base64url **without** padding (RFC 4648 §5).

## Identity

- The machine makes its own **Ed25519** key pair on first start and keeps the private half on its disk, readable
  by the program's own user only. Wedge keeps only the public half.
- **Match code.** The machine prints a short code; a workspace manager types it on the LigaX screen to approve
  the machine (the screen never shows it), and Wedge and the signer each work it out again and compare. It is made
  from the public key, so a different machine cannot show the same code. This program uses **match v3**:

  ```
  match_commit = base64url-nopad(SHA-256("ligax-node match commit v3\n" ‖ nonce))
  match_code   = first 16 characters of base32(SHA-256("ligax-node match v3\n" ‖ salt ‖ nonce ‖ public key))
  ```

  Upper case, RFC 4648 alphabet, shown as `ABCD-EFGH-JKLM-NPQR`. `nonce` is 32 random bytes the machine makes for
  this join; `salt` is at least 16 random bytes Wedge makes **after** it has stored the key and the commit from the
  join request; the 32 raw key bytes are hashed, not their base64 text. Sixteen characters (80 bits). The commit
  fixes the nonce before the machine knows the salt, and Wedge chooses the salt before it knows the nonce, so
  neither can steer the code: a taken-over Wedge cannot pick the salt for a key of its own to collide with the
  real machine's code, which under v2 needed only about 2^40 hashes. Vector: `testdata/vectors/match-v3.json`
  (Wedge's tests read the same file).

  **Rules for the machine.** v3 is only safe if the machine keeps all four:
  1. **No downgrade.** A program that sent `match_commit` always prints the v3 code and never a v2 one, whatever
     the answer holds: it never reads the answer's `match_code`, and never retries a failed join without a commit.
  2. **Fresh nonce.** A new nonce for every join attempt, never reused once revealed, including after
     `already_joined` or with a new key.
  3. **Order.** `match_nonce` is sent only in a token request after the join answer with the salt has arrived,
     never in the join request.
  4. **Wrong reveal.** On `422 match_reveal_wrong` the machine deletes its key and nonce and does not try again.

  `WEDGE_MATCH_COMMIT_REQUIRED=true` makes an honest Wedge refuse a join without a commit (`400
  version_too_old`). It is no defence against a taken-over Wedge, which can simply accept an old program's v2
  join: that protection comes when 0.1.x leaves the signed release list's `supported`.

  v2 (`"ligax-node match v2\n" ‖ salt ‖ public key`, no nonce) is what programs before match v3 join with; this
  program shows it only for a machine that such a program joined, from its own saved state. Format 1 (`match v1`,
  eight characters) is gone with order format 1.

- **Join code.** Made by Wedge from at least 128 random bits, shown once, works once, lasts an hour, stored only
  as a hash. To the machine it is an opaque string of at most 128 characters. Wedge limits how often join and
  token requests may be tried. It only lets a machine *ask*: nothing is sent to a machine until a
  person approves it.

## Joining

`POST {wedge}/machines/agent/v1/join`

```json
{"protocol": 1, "join_code": "…", "public_key": "<base64url, 32 bytes>", "version": "0.1.3",
 "name": "workstation-7", "system": {"os": "linux", "os_name": "Ubuntu 24.04", "arch": "arm64", "gpu": "…",
 "gpu_driver": "580.95.05", "shared_memory": true, "is_laptop": false}, "match_commit": "<base64url, 32 bytes>"}
```

`201` → `{"protocol": 1, "machine_id": "…", "match_salt": "<base64url>", "state": "waiting_approval",
"order_key": "<base64url>", "poll_seconds": 10}`. A join without `match_commit` (an older program) also gets
`"match_code"`, Wedge's v2 copy. `system.gpu_driver` is the NVIDIA driver version, left out when there is no
NVIDIA GPU or it cannot be read.

The machine works the match code out itself from `match_salt` and its own nonce and prints its own, never one from
the answer: a code copied from the answer would prove nothing, and reading it would let Wedge choose v2 (rule 1
above).

`order_key` is the public half of the key only LigaX's signer holds. The program **comes with** this key (set in
the build; the signed release list from M8) and checks that the answer names the same key. An answer with another
key ends the join and nothing is saved: the order key is never taken from Wedge, or a taken-over Wedge could hand a
joining machine its own key and sign orders without the signer. The match code covers the machine's key only, so
it would not show such a swap. The machine uses no other key.

Refusals: `join_code_invalid` (`403`; wrong, used or expired: one code, so a guesser learns nothing),
`version_too_old` (`400`), `already_joined` (`409`: Wedge already holds this public key, from an earlier try whose
answer was lost; the person makes a new code, and the machine joins with a new key: `ligax-node leave`, then `join`). A waiting machine asks for a token again
after `poll_seconds`, which it keeps from this answer.

## Access token

`POST {wedge}/machines/agent/v1/token`

```json
{"protocol": 1, "machine_id": "…", "at": "2026-12-17T10:00:00Z", "nonce": "<base64url, 16 bytes>",
 "signature": "<base64url>", "match_nonce": "<base64url, 32 bytes>"}
```

`match_nonce` is the match v3 nonce, sent by a machine that committed at join, in every token request while it
waits and not after a token is granted, nor after a restart of a machine that has sent a heartbeat. Wedge checks the first one against the commit and ignores the rest. It is
not covered by the signature: the commit already binds it. Before Wedge has it, no code exists, and an approval
is refused `409 match_not_ready`.

The signature is Ed25519 over the UTF-8 bytes of

```
ligax-node token v1
<machine_id>
<at>
<nonce>
```

(four lines joined by `\n`, no trailing newline). Wedge refuses an `at` more than 60 s from its clock and a nonce it
has seen in the last 10 minutes.

`200` → `{"protocol": 1, "access_token": "…", "relay_token": "…", "expires_in": 3600, "relays": ["wss://…",
"wss://…"], "now": "2026-12-17T10:00:01Z"}`. `expires_in` is never more than 3600.

- `access_token` is for Wedge only, `relay_token` for the relays only, so a relay cannot act as the machine
  towards Wedge.
- Every relay address is `wss://` to a host on the list built into the program; others are ignored.
- `now` is Wedge's clock. The machine keeps the difference from its own and checks order times against
  Wedge's time, so a machine whose clock is wrong neither refuses every order nor accepts expired ones.

Refusals:

| Status | `code` | The machine |
|---|---|---|
| `403` | `waiting_approval` | asks again after `poll_seconds` |
| `422` | `match_reveal_wrong` | the nonce does not open the commit; Wedge has removed the machine. Deletes its key and nonce and does not try again |
| `403` | `removed` | stops asking and deletes its key. A rejected machine gets `removed` too; `rejected` is reserved and is treated the same |
| `401` | `clock_skew` | takes Wedge's time from the answer's `Date` header and proves once more |
| `401` | `bad_proof` | unreadable proof, wrong signature or a nonce already used: waits and tries again |

The machine checks order times against Wedge's clock only while it is within 5 minutes of its own. Past that it
refuses orders and reports the clock, so an answer that moved Wedge's time cannot make expired orders valid again.

## Withdraw

`POST {wedge}/machines/agent/v1/withdraw`, by a machine still waiting for approval that stops waiting
(`join` was stopped, or nobody approved it in time). It has the token request's body, signed over

```
ligax-node withdraw v1
<machine_id>
<at>
<nonce>
```

with the same clock and nonce rules. A token proof is refused here and a withdraw proof at `/token`.

| Status | `code` | The machine |
|---|---|---|
| `200` | | `{"machine_id": "…", "state": "withdrawn"}`: Wedge no longer lists it as waiting, and an approval cannot land. It deletes its key |
| `409` | `approved` | it was approved first, even in the same moment: it keeps its key and says so; it is removed with `uninstall` |
| `403` | `removed` | already rejected, expired or removed: it deletes its key |
| `401` | `bad_proof` / `clock_skew` | as for a token |

The machine sends it once, best effort, with a short wait (3 s): without an answer it deletes its key anyway, and
Wedge drops a machine still waiting after an hour.

## Heartbeat

`POST {wedge}/machines/agent/v1/heartbeat`, every `next_seconds` (20), with `Authorization: Bearer <access_token>`.

```json
{"protocol": 1, "version": "0.1.0", "readings": {…}, "models": […], "bases": […], "self_test": {…} | null,
 "running": [{"order_id": "…", "attempt": 1, "state": "training", "progress": 42}],
 "paused": false, "limits": {"no_training": false, "no_chat": false, "memory_cap_bytes": 8589934592} | null,
 "on_mains": true, "list_serial": 42, "release_problem": "update_needed",
 "fetching": {"repo_id": "…", "revision": "…", "bytes_done": 1048576, "bytes_total": 3758096384} | null,
 "update": {"to": "0.1.7", "state": "downloading", "since": "2027-01-20T12:00:00Z"},
 "packs": [{"engine": "train-torch", "version": "0.5.1", "target": "linux-amd64-cuda13"}]}
```

`readings`, `models`, `bases` and `self_test` have the shapes of the same fields in Wedge's machines contract
(`wedge-machines-v1`). `paused` is true when someone paused LigaX's work on the machine itself; `limits` is what
the machine's own policy file allows (`null`: no limits; `memory_cap_bytes` left out: no cap). Wedge sends no order the limits refuse.
`no_training` is also true while the box training lock the policy file names cannot be used (README, "Two LigaX
programs on one machine"); the readings' `fault` then says why, as for a policy file that cannot be read.
`on_mains` says whether the machine runs on mains power, and is left out when the machine cannot tell (most
desktops): a laptop trains only plugged in (R3.4a), so Wedge places no run on a machine with `on_mains: false`.
`list_serial` is the serial of the release list the machine holds, and `release_problem` why it cannot use a
list or takes no new work under it (`update_needed`, `release_list_stale`, `release_list_expired`,
`no_release_list`, or why the last list it fetched was refused); each is left out when there is nothing to say,
and both are left out by a test build that uses no list ([`docs/release-list.md`](../docs/release-list.md)). Wedge
places no run on a machine whose `release_problem` is `update_needed`, `release_list_stale` or `no_release_list`:
the machine would refuse it.
`fetching` is the base download under way (always sent, `null` when none): bytes so far and the base's whole
size, `bytes_total` `null` while it is being sized or when storage does not say.
`update` (optional, from 0.1.6) is a self-update ([`docs/release-list.md`](../docs/release-list.md), "How a
machine updates itself"): `{"to", "state", "since"}` while one is under way, `state` being `downloading`
(download, unpack and the new build's own check), `switching` (moving to it) or `checking` (the new build, until
its health check passes); or `{"to", "state": "failed", "code", "at"}` for 24 hours after one failed or went
back with `update_failed` (a failed download is not shown). Left out otherwise. `packs` (optional) are the engine packs the release list gives this machine, one per
engine, as the list names them (R1.4's engine ↔ hardware table is checked against them); left out by a build
that uses no list, or when the list gives this machine none. Both are new optional fields: a Wedge that does not
read them ignores them.
`200` → `{"protocol": 1, "orders": [SignedOrder], "next_seconds": 20, "release_serial": 42, "may_test": true}`. `release_serial`
(optional) is the highest list serial Wedge holds: a machine below it fetches the list sooner. It is a hint;
the machine takes only a list it fetched from the release address and checked itself. `may_test` (optional)
says whether the machine may run its own self-test: a workspace's machine is tested only once a person in that
workspace allows it. The machine keeps the last value; until its first answer since it started it runs no
self-test, and an answer without the field allows (a Wedge that does not send it).

Refusals: `401 token_invalid` (ask for a new token once; if the new one is refused too, wait as for an unreachable
Wedge), `403 removed` (as for a token). On every route: `422 invalid` (a body Wedge cannot read) and
`429 too_many_requests` (wait and try again). Any `5xx`, or an answer without this error shape, means Wedge was not
reached: the machine keeps its work going and tries again later.

## Signed orders

Wedge tells a machine to do something only through a signed order. The program carries out a **fixed list of
actions**; it never runs a command it was sent.

```json
{"order": "<base64url of the order's exact JSON bytes>", "sig": "<base64url Ed25519 signature of those bytes>"}
```

The order itself, every field required, no others allowed:

| Field | Type | Meaning |
|---|---|---|
| `v` | int | `2`, the order format (M4). Read before anything else: another number is refused as `bad_version` |
| `id` | string | unique; the machine refuses an id it has already carried out, and remembers ids, across restarts, until their `expires_at` |
| `seq` | int | 1 or more, rising for each order made for this machine. The machine keeps the highest `seq` it carried out, across restarts, and refuses one that is not higher (`old_seq`); Wedge hands orders out in `seq` order and makes a refused one again with a new number |
| `machine_id` | string | must be this machine |
| `action` | string | one of the actions below |
| `issued_at`, `expires_at` | time | refused after `expires_at`; if `expires_at` is more than 10 minutes after `issued_at`; or if `issued_at` is more than 60 s ahead of Wedge's time (`not_yet`) |
| `args` | object | the action's own fields, checked as strictly as the order |

| `action` | `args` |
|---|---|
| `train.start` | `{"job_id", "attempt", "engine", "base": Base, "method", "settings": {…}, "links": {"dataset": FileLink, "held_out": FileLink \| null}}` |
| `train.stop` | `{"job_id", "attempt"}` |
| `prepare` | `{"base": Base}`: fetch and check a base ahead of a run, a self-test or a model |
| `model.start`, `model.stop`, `model.restart` | `{"name"}` |
| `adapter.load` | `{"name", "base": {"repo_id", "revision"}, "format", "files": [{"name", "link", "sha256"}]}`: exactly the files of its format (`peft-safetensors`: `adapter_config.json`, `adapter_model.safetensors`; `mlx-lora`: `adapter_config.json`, `adapters.safetensors`; `gguf-lora`: one `.gguf` file). `name` is what a chat asks for (`model`): letters, digits, `.`, `_`, `-`, at most 128 |
| `adapter.unload` | `{"name"}` |
| `adapter.delete` | `{"name"}`: unload it if loaded, delete its files, and report `deleted` |
| `recheck` | `{}` |
| `update` | `{"version", "link", "sha256"}`. Checked against the signed release list: the hash and archive name come from it, and the archive is fetched from the release address, never from `link` ([`docs/release-list.md`](../docs/release-list.md), "The `update` order"). Carried out from 0.1.6, not on Windows |
| `remove` | `{}`. The machine stops everything, deletes its key and LigaX's files, and stops asking |

`Base` is `{"repo_id", "revision", "files": [{"name", "link", "sha256"}]}`: 1 to 64 files, each name a plain
file name (letters, digits, `.`, `_`, `-`; no path) ending in `.safetensors`, `.json`, `.txt`, `.model` or
`.jinja`, no name twice, and at least one `.safetensors` file. No pickled weights (R5.4). `FileLink` is
`{"link", "sha256"}`. A run's events and uploads go to Wedge, not to storage (Reports, Uploads below).

`attempt` rises every time Wedge hands a run to another machine. Reports and uploads carry it, so a machine that
lost a run cannot overwrite newer work.

**Values are checked too:** names and ids are not empty, `attempt` is 1 or more, every `sha256` is 64
lowercase hex, and every link points into a bucket on the list built into the program (`bad_link`
otherwise): the program fetches and sends files only from and to LigaX's own storage. A downloaded file whose
hash differs is deleted.

**A link names a bucket, not only a host.** A storage host serves every bucket in the world, so the list is
(host, bucket) pairs, and a link is taken only in path form, `https://<host>/<bucket>/<object>`:

- `https`, no user, no port, no fragment, and the host and the bucket exactly as listed (case counts);
- the path is clean: no `..`, `.` or empty segment, no escaped `/` or `\`, so the bucket read here is the
  bucket the storage service reads;
- a bucket name alone, with no object, is refused;
- the bucket's own host form (`<bucket>.<host>`) is refused.

`testdata/vectors/links.json` holds cases for both sides. The list is never taken from Wedge: a release build takes
it from the signed release list ([`docs/release-list.md`](../docs/release-list.md)), and a test build from
`join --storage host/bucket,…`. A machine with an empty list
refuses every order with a link.

Refusal codes: `bad_encoding`, `bad_signature`, `bad_order`, `bad_version`, `wrong_machine`, `old_seq`,
`not_yet`, `expired`, `unknown_action`, `bad_link`. An M3 program (format 1) refuses every format 2 order as
`bad_order`: it meets `seq` before it reads `v`. Such a machine must be installed again.

`settings` inside `train.start` is the one place that is not checked field by field: its keys are the trainer's
(`epochs`, `learning_rate`, …) and the engine refuses what it does not know.

## Reports

`POST {wedge}/machines/agent/v1/report`, with the access token:

```json
{"protocol": 1, "order_id": "…", "job_id": "j-1", "attempt": 2, "state": "training", "progress": 42,
 "message": "…", "metrics": [{"step": 10, "loss": 1.9}], "usage": {"gpu_seconds": 512},
 "adapter": {"format": "peft-safetensors", "files": [{"name", "size", "sha256"}]} | null}
```

`state` is one of `preparing`, `training`, `saving`, `uploading`, `done`, `failed`, `stopped`, and for
`adapter.delete` `deleted`. An `update` is reported once it is settled: `done` by the new build when its health
check passes, or `refused` with `update_failed` (the build failed: Wedge does not retry that version there by
itself) or `update_download_failed` (it never reached the build: Wedge may try again with a new order after an
hour or more) by whichever build runs after it failed or went back. Before
that it may be refused with the release list's codes (`not_in_release_list`, `downgrade`,
`release_list_expired`, `mismatch`, `no_release_list`), `not_in_this_version` (Windows, and 0.1.5 and older), or
`busy` (work is under way; this one alone is not logged, so the same order may be sent again later). An order that is not a run's is reported as `{"protocol": 1, "order_id", "state": "done"}`,
or `"state": "refused"` with a `code` when it checked out but is not carried out (`not_in_this_version` for an action
this version does not do yet). An order that fails its checks is not reported: it may not be Wedge's. Wedge hands out
an order until it is reported or expires; one carried out whose report was lost is reported `done` again, from the
machine's log, never carried out twice. `adapter` is set only with `done`, after the upload: Wedge then checks the stored
files against it (R5.5a) before it accepts the run. `409 attempt_superseded` means the run moved: stop it and
delete its files. Reports that could not be sent are kept and sent in order when Wedge is back (R1.9).

A `train.start` is taken by the run's first report (`preparing`, with the order's `order_id`), or refused with a
code Wedge reads as "place it elsewhere": `busy` (a run is already here, or another LigaX program on the
machine is training or has its turn under the box training lock), `no_engine` (no pack for that engine on
this machine), `no_training` (the machine's own policy), `paused`, `on_battery` (a backstop to `on_mains`: once the
machine reports `on_mains` again, Wedge makes a new order), or the release list's `no_release_list`, `update_needed`
and `release_list_stale` (a backstop to the heartbeat's `release_problem`, which already says them). A refusal is decided before the order is
written to the order log, so an order sent again after a refusal Wedge did not hear is refused again. A
`train.stop` for the run is carried out by the run's own last report (`stopped`, or `failed` if it failed first),
which carries the stop order's `order_id` and is sent only once the trainer has ended and its container is gone; a
`train.stop` for a run this machine does not hold is answered with that run's `stopped` at once, so a cancel never
waits on a machine that has nothing. A run's files (data, checkpoints, adapter) are deleted once Wedge took its
last report, or answered it `attempt_superseded` (R5.6); bases stay for the next run, and go with everything else
on `remove`. A run the program had to leave (it was stopped or restarted) goes on from its last checkpoint at the
next start, without reporting its order again; one that had trained but not yet stored its adapter only stores it.
The memory guard does not wait for the trainer to save: it removes the container at once, and the run fails
`runaway`. A machine that goes on battery during training (two readings 30 s apart) asks the trainer to stop, and the run
ends `failed` with code `interrupted`, which Wedge starts again like any interrupted run, as a new attempt from the
start (the attempt's files, its checkpoint too, are deleted as for any last report).

## Uploads

Upload links are asked for when a run uploads, never carried in its order: a link made when a run is handed
out would expire before a real run ends.

`POST {wedge}/machines/agent/v1/uploads`, with the access token:
`{"protocol": 1, "job_id", "attempt", "files": [{"name", "size", "sha256"}]}` →
`200 {"protocol": 1, "links": [{"name", "link", "headers"}], "expires_at"}`, one link per file, for a `PUT` of
exactly that file with `Content-Type: application/octet-stream` and every header in `headers`, sent exactly as
given: the link is signed for them, and storage refuses an upload without them. They make each file writable
once (`x-goog-if-generation-match: 0`), so nothing stored can be replaced before or after Wedge checks it, and cap
its length (`x-goog-content-length-range`). Each attempt uploads into its own folder, so a machine whose attempt
was replaced cannot touch the next one's files. A file stored once cannot be sent again: a failed check fails the
run. `409 attempt_superseded` as for reports; `422 invalid` for a file the format does not have or one over
its size limit.

The program checks every link in the answer against the same bucket list as order links (`bad_link`): the answer
is not a signed order, so this is what keeps a run's files from being sent anywhere else.

## Pool channel

Packs only LigaX's own machines run (first: `train-decision`) come in the pool list
([`docs/release-list.md`](../docs/release-list.md), "The pool list"), and their images from the pool registry. A build
asks for either only when it carries a pool registry (`-X main.poolRegistry=<host>/<path>`); a build without one
never does. Both routes are gated the same way: Wedge answers `200` only to a machine it knows, approved and not
removed, whose owner is LigaX, and `404` to everyone else, never `403`, so a customer's machine learns nothing from
the answer. `404` also when the channel is not configured or nothing is published.

`GET {release address}/pool/pool-list.json` and `GET {release address}/pool/pool-list.json.sig`, with the access
token, are the pool list's two files, byte for byte. The machine checks them itself (the signature, its rules and
dates); Wedge never signs or edits them.

`POST {wedge}/machines/agent/v1/pool/registry-token`, with the access token: `{"protocol": 1}` →
`200 {"registry": "<host>/<path>", "username": "oauth2accesstoken", "token": "…", "expires_at": "<RFC 3339>"}`,
a token that reads only the pool registry, for at most 15 minutes. The machine refuses an answer whose `registry`
is not the pool registry built into it, uses the token for one pull in a Docker client config of its own (a
folder in its state folder, `0700`, deleted after the pull) and never logs or keeps it. Neither side writes the
token to a log, a store or an order.

## Chat relays

The machine keeps a WebSocket to **each** relay in `relays`, at `GET {relay}/v1/machine?machine=<machine_id>` with
`relay_token`, never the access token. Frames are JSON text messages:

| `t` | From | Fields | Meaning |
|---|---|---|---|
| `hello` | relay | `msg`: this relay **instance's** id | first frame on every socket |
| `chat` | relay | `id`, `body` | a chat request, passed through unchanged, for the local model server's chat route only |
| `chunk` | machine | `id`, `data` | part of the answer, in order |
| `end` | machine | `id` | the answer is complete |
| `error` | machine | `id`, `msg` | the answer failed; `msg` is a code, never the prompt |
| `cancel` | relay | `id` | the caller went away or the chat failed: stop working on it |
| `reconnect` | relay | | this instance is being replaced: open a new socket, finish answers in flight on this one |

- A chat's answer goes back to the **same relay instance** the chat came from, on the newest socket to it. Chunks
  may move to a newer socket mid-answer; the relay matches them by `id`.
- Sockets are renewed every **10 minutes**, the new one opened before the old one is closed. The relay's host may
  replace an instance at any time and run old and new side by side; a chat reaching the one without the machine's
  socket is refused at once. Renewing often keeps that window short.
- **The caller tries the other relay** (the caller is Wedge's chat client, from M5; the engine and the platform
  only ever call Wedge, and see one answer or one error) when one refuses a chat before any words (`503`, `machine_offline` or
  `relay_draining`): it is safe, as nothing was answered. Only when both refuse is the machine offline. Seen in the
  P0 trial: one chat in 62 reached a freshly started instance.
- A relay answers a caller with `503 {"error": {"code": "machine_offline" | "relay_draining", "message": "…",
  "retry": false}}` at once. `retry: false` is the point: the engine would otherwise retry three times with waits.
- A chat that cannot be answered in full ends with an SSE `event: error`, never with words missing:
  `machine_offline` (no socket from the machine for 45 s), `no_answer` (5 minutes with nothing), `too_long`
  (58 minutes: the relay's host cuts any request at 60), `caller_too_slow`, `relay_stopping`. The machine then
  gets `cancel` for that chat.
- A relay closes the socket of a machine that was removed with close code `4001`; the machine then asks for a
  token, gets `removed`, and stops (R2.3).
- The machine's `error` codes: `not_serving` (it runs no model for chat), `no_chat` (its own policy file says
  so, or cannot be read), `machine_paused` (paused at the machine), `busy` (16 chats already answering),
  `model_error` (the local model server failed it), `bad_request` (the body names no `model`). Each is sent
  before any `chunk`, except `model_error`, which may follow some. `not_serving` also ends a chat for a model
  this machine does not serve, or whose server did not come up within 10 minutes.
- While its model server starts or restarts (a load restarts it), the machine holds a chat and sends
  `{"t": "wait", "id"}` every 30 s. The relay only resets its 5 minutes of silence and passes nothing on: the
  caller already gets the relay's keep-alives.
- A `chunk`'s `data` is whole lines of the model server's answer (its server-sent events), newlines kept.
- An answer stays on the socket its chat came on while that socket is open, which is kept until the answer
  ends; only when it closes do the remaining parts move to the newest socket to the same instance. The relay
  reads each socket on its own, so parts on two open sockets could reach the caller out of order.
- The relay addresses come from Wedge, but the program connects only to hosts built into it
  (`-X main.relayHosts=…`); a build without release keys also takes `LIGAX_TEST_RELAY_HOSTS`.
- A machine connects only with `relay_token`. A relay that receives a frame for a chat it does not hold, or from a
  machine the chat was not sent to, drops it.

## Versioning

A change that an older peer could misread is a new version (`/v2/…`, `"protocol": 2`, `"v": 2`); both versions are
served until no machine on the old one is left. Adding an optional field is not a new version, except inside a
signed order, where it is.

Order format 2 replaced format 1 without serving both: no Wedge sent an order in format 1 and only test
machines ran it, so they are installed again.
