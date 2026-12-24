# The release list, format 1 (draft)

The release list is the only thing that tells a machine which code it may run: the program's own builds and the
engine packs' exact hashes. It is signed with the **release key**, which GitHub, CI and Wedge never hold (lane 1
R6.1). Someone who takes over the repository, the build or Wedge can then stop updates, but cannot choose, add or
downgrade the code a machine runs.

Status: format 1, drafted by lane 2 and accepted by lane 1 on 2026-12-20 (lane 1 builds the signer, CI and Wedge
side in its M8). A change to a field from here on is a new `format`.

[`release-list.example.json`](release-list.example.json) is a full example.

## Two files

| File | What it is |
|---|---|
| `release-list.json` | The list. Its exact bytes are what is signed; nothing re-encodes it before checking |
| `release-list.json.sig` | `{"format": 1, "sigs": [{"key_id": "<16 hex>", "sig": "<base64url, no padding>"}]}`: one signature, or two during a key rotation |

The signature is Ed25519 over `ligax-release-list\x00` followed by the list's bytes. The prefix keeps a signature
made for something else (an order, a package) from ever passing as a list. `key_id` is the first 8 bytes of the
SHA-256 of the 32-byte public key, in hex. It is worked out from the key, never chosen, so a signature cannot name
one key and be checked against another.

**Keys.** Release builds carry up to two public keys (`-X main.releaseKeys=<base64url>,<base64url>`), and the
chat relays' host names (`-X main.relayHosts=<host>,<host>`; protocol SPEC "Chat relays"). A list is
taken when at least one of its signatures is by a built-in key and checks out. A signature by a key the build does
not carry is passed over; a signature by a key it does carry that does not check out refuses the whole list, even
when the other one holds, because it means the file was changed. The private keys stay offline or in a KMS key
only the signer can use. The order key cannot sign a list, and Wedge's answers cannot supply a hash.

**Rotation.** 1) Release a program that carries the old key and the new one. 2) From then on the signer signs every
list with **both** keys, so a machine that carries only the old key keeps taking lists. 3) Once every supported
version carries both keys (R6.3: three releases), sign with the new key only, and drop the old key from the next
release. A machine still on a build with only the old key after step 3 can take no list again. If it was off while
its version left `supported`, the list it holds still names that version, so it keeps working only until that
list is `MaxStale` (45 days) past its expiry; then it stops with `release_list_stale`. It is put right by
installing again from LigaX's screen.

Self-updates add one more thing to wait for before step 3. A machine that updated itself still has the program
it was **installed** with as its launcher, and going back can always land on that program. So drop the old key
only once most machines' installed programs carry both keys, not just the builds they run. A machine whose
installed program carries only the old key keeps working on the builds it updated to. But it can go back only to a
build it updated to before, never to the installed program: that program can take no list any more. If no such
build is left to go back to, the machine needs installing again from LigaX's screen.

**A leaked key.** Whoever holds a leaked key can sign a list naming any code, with a serial above every real one,
and every machine whose build trusts that key would take it. Nothing in the list can undo that. What limits it: the
list still has to be fetched from the release address (the thief also needs to write there, or to be on the
machine's network path), and LigaX releases at once a program signed with the other key that drops the leaked one,
then tells customers to update. This is why the keys stay offline or in a KMS key the signer alone can use: a leak
is the event to prevent; recovering from one is slow.

**Why a list is not taken** (`internal/release`, shown by `ligax-node check`):

| Code | When |
|---|---|
| `bad_signature` | the signature file is malformed, or a signature by a built-in key does not match the list's bytes |
| `unknown_key` | no signature is by one of the build's keys |
| `unknown_format` | `format` is not one this program reads |
| `bad_list` | any rule below is broken |
| `not_yet_valid`, `release_list_expired` | the time is outside `issued_at` … `expires_at` |
| `old_serial` | the serial is not above the highest the machine has taken |

## The list

```json
{
  "format": 1,
  "serial": 42,
  "issued_at": "2027-01-11T09:00:00Z",
  "expires_at": "2027-02-10T09:00:00Z",
  "programs": [ … ],
  "supported": ["1.4.0", "1.3.2", "1.2.5"],
  "packs": [ … ],
  "storage": [ … ]
}
```

| Field | Rule |
|---|---|
| `format` | `1`. A program refuses a format it does not know, so a new one ships after the programs that read it |
| `serial` | A whole number above 0, at most 2^53. The program stores the highest serial it has taken, in its own file (never worked out again from the list it holds), and refuses any list below it, or at it unless that is the list it last took and lost from disk. Two lists never share a serial |
| `issued_at`, `expires_at` | RFC 3339, UTC. `expires_at` is after `issued_at` and at most 45 days later. A list is taken only between the two, with 5 minutes' allowance for clocks |
| `programs` | Each program build this list offers, below. The newest version is the current one |
| `supported` | Every version in `programs`, newest first, at most three: the current one and the two before it (R6.3). The list offers no build it does not support, so a version pulled for a flaw leaves both fields. A program not in `supported` takes no new work (below) |
| `packs` | Each engine pack, below |
| `storage` | Where order links may point: `{"host", "name"}` buckets, `protocol.Storage`'s shape (it moves here from the build flags and `join --storage`). A new LigaX bucket therefore needs a fresh signed list before machines accept links to it: changing Wedge's config is not enough |

Every field is required. An unknown field, a repeated key or a wrong type is refused, at every level, like an order.

**A program build:**

```json
{"version": "1.4.0", "target": "linux-amd64",
 "archive": "ligax-node-1.4.0-linux-amd64.tar.gz", "sha256": "<64 hex>", "size": 18350112}
```

`target` is `<GOOS>-<GOARCH>`. `archive` is `ligax-node-<version>-<target>.tar.gz`, or `.zip` for Windows. One
entry per version and target.

**A pack:**

```json
{"engine": "train-mlx", "version": "0.3.0", "target": "darwin-arm64-metal", "spec": 1,
 "archive": "train-mlx-0.3.0-darwin-arm64-metal.tar.gz", "sha256": "<64 hex>", "size": 412316860}
```

```json
{"engine": "train-torch", "version": "0.5.1", "target": "linux-amd64-cuda13", "spec": 1,
 "image": "sha256:<64 hex>"}
```

A `cuda…` build names the CUDA major version the pack is built with (`train-torch` ships CUDA 13.2), not the
oldest a machine may have: a CUDA 13 pack needs NVIDIA driver 580 or newer, which `ligax-node check` names.

`spec` is the `engine/SPEC.md` version the pack speaks; a program uses only packs whose spec it speaks. A native
pack (a Mac, Windows) has `archive`, `sha256` and `size`, and its name follows `native.go`'s rule. A container pack
(Linux) has `image`: the manifest digest only. The registry path is built into the program, so the list cannot
point a machine at another registry.

One entry per engine, target and spec, and no two entries name the same `archive` (a machine keeps an archive under
its name, so one name must mean one set of bytes; a list that repeats one is refused `bad_list`). While the supported programs speak different specs, the list carries a pack
for each spec any of them speaks, so none of them is left without one; a program takes the highest spec it speaks.

## What reads it, and when

**Where it lives.** The release bucket's only writer is the release signer: no CI or GitHub identity can write
it, and Wedge only reads it. LigaX's organisation enforces public access prevention on every bucket, so the
bucket is private and the **release address is Wedge's** `https://<wedge>/api/platform/machines/releases`
(lane 1 M8, 2026-12-21): the two list files are answered byte for byte, and an archive as a 10-minute signed
storage link. Machines already reach Wedge and storage, so this adds no host to a firewall list.
CI keeps each native pack it built and checked as a workflow artifact (never on a pull request); the signer
downloads those into the folder `release/publish.sh` reads, hashes them again, builds the list, signs it with the release key held in a KMS
(which GitHub, CI and Wedge cannot use), and writes both files. The address is built into the program and set in
Wedge's config. Nothing at that address is trusted for being there:
every reader checks the signature itself. The signer issues a fresh list about once a week, with a new serial and
dates, so the 45-day expiry leaves several missed runs of slack. Both list objects are served with
`Cache-Control: no-store`, so a cache in between never hands a machine an older list than the one published (it
would be refused as old, but the machine would wait 6 hours to see the new one).

Native pack archives are published at the same address, under their archive names. The program fetches one only
when the list it holds names it and the machine lacks it, reads at most its listed `size`, and keeps it only when
its SHA-256 is the listed one (`release.Holder.Download`, called from `runs.Native.Pull`); then it is checked and
unpacked as any pack. Linux image packs are pulled by digest from the registry built into the program.

**The program** fetches the list:
- at start;
- when a heartbeat answer names a higher `release_serial` (a hint only: Wedge cannot make a machine take a list it
  could not fetch and check itself). Each hinted serial is acted on once, so a Wedge that keeps naming a serial the
  address does not have yet cannot make the machine fetch on every heartbeat;
- after a failed fetch, again after 1 minute, doubling up to 6 hours;
- and at least once every 6 hours.

It keeps the last list it took with its signature in one file, `release-list.held` (written whole, so a list is
never paired with another list's signature), and the highest serial it has taken in `release-serial`. The floor for
the next list is the higher of the two; a held list with the serial file missing is reported (`serial_missing`),
never read as serial 0, and the next fetch of that same list writes the serial file again. A held list older than
the serial file (an older list put back) is not used. A machine whose held file was lost or damaged takes the list
at the address again even when its serial equals the serial file's, because that is the list it last took. When a
list cannot be saved, the machine keeps the list it had, says `release_list_unwritable`, and tries again on the
backoff above. At every
start it checks the held list's signatures and rules again, but not its dates (`release.Load`): a list that has
expired since still names the packs the machine runs. From the list it takes:
- the packs for its own system: per engine, the highest spec it speaks, then the build for its hardware (a Mac its
  own build; elsewhere a CUDA build when it has an NVIDIA GPU, else `cpu`; an engine with no build for it is left
  out, so its work is refused `no_engine`) (`release.Choose`);
- the storage list.

A release build (one with release keys built in) takes both only from the list and refuses `join --packs` and
`--storage`. A build without keys uses no list: its packs and storage come from those flags, for test machines.
Until a release build holds a list it takes no work (`no_release_list`).

After it takes a list, it removes the pack archives, unpacked packs and images the list no longer names for its
system, except the one a run is using (`runs.Manager.Prune`).

A list that fails any check leaves the machine on the list it had, and `ligax-node check` says why: the program
writes the last refusal to `release-reason` in the state folder, and check (a separate process) reads it there.
While a machine holds no list, its heartbeat says only `no_release_list`, the same code its refusals give, and
check adds the reason the last list fetched was refused.

**A program no longer supported.** When the list a machine holds does not name the running version in `supported`,
the program takes no new work and says `update_needed` in its heartbeat and in `ligax-node check` (running work
finishes). It checks this itself, so a Wedge that never sends `update` cannot keep a machine on a dropped version.

**An expired list.** When the list a machine holds expires, it keeps running the packs it has, through restarts too,
because stopping every customer's work when the signer is late would turn a missed signing into an outage. It installs
nothing new (no update, no new pack) until it holds a fresh list. `ligax-node check` and the heartbeat say
`release_list_expired`, so Wedge shows it. Packs the held list names can still be fetched: they are the same signed
code. That lasts 45 days past the expiry (`MaxStale`); after that the machine takes no new work
(`release_list_stale`), because it may by then run a version long dropped.

**Serving follows the list too.** Training work already running finishes as above, but the model server is
different, because it runs for as long as the machine is connected. When the program may take no work
(any code it reports for that: `update_needed`, `release_list_stale`, `no_release_list`), the server stops and chats are refused with `not_serving`. It also
fetches and self-tests no base, and refuses a `model.start` or `model.restart`. Once a list allows work again, the server
starts by itself. While the server runs, a list that names a different pack for its engine (one pulled, or
replaced by a fixed one) restarts the server on that pack. The signed list is the only remote fix for a pack,
so it applies to what is already running, not only to what starts next (`runs.Manager.ServePolicy`).

**What the heartbeat says.** `list_serial` (the held list's serial) and `release_problem`: `update_needed`,
`release_list_stale`, `release_list_expired`, `no_release_list`, `serial_missing`, `release_list_unwritable`, or why
the last list fetched was refused (the codes above). A machine refuses a `train.start` with `update_needed`,
`release_list_stale` or `no_release_list`, so Wedge places no run on
a machine whose `release_problem` is `update_needed`, `release_list_stale` or `no_release_list`.

**Wedge** reads the same two files from the same address, checks them with the same public keys, and keeps the
highest serial. It uses the list for:
- `supported` and "Update needed" (R6.3);
- the `update` order, which it sends only for a version in `supported`;
- the version and serial each machine reports in its heartbeat.

Wedge's engine ↔ hardware table (R1.4) can only switch a pairing **off** for a pack the list names. A pairing that is
not in the list cannot be switched on.

## The `update` order

Today `update` carries `version`, `link` and `sha256`. With the list, the program takes the hash and the archive's
name from the list, never from the order. It refuses the order with:

| Code | When |
|---|---|
| `not_in_release_list` | the version has no build for this target, or is not supported |
| `downgrade` | the version is not newer than the running one, while the running one is supported. A running version the list no longer supports (it was pulled) may move to any supported one, lower too, or pulling the current version would leave its machines idle until a newer one is built |
| `release_list_expired` | the list the machine holds has expired |
| `mismatch` | the last part of the order's `link` path is not the list's archive name (the query, where a signed storage link keeps its signature, is not read), or its `sha256` differs |

Format 1 keeps `link` and `sha256` in the order so the protocol does not change. Protocol v3 can drop them.
The order's `link` is only checked (it must name the list's archive); the program downloads the archive from
the release address, as it does a native pack (`release.Holder.Download`), reading at most the listed size and
keeping it only when its SHA-256 is the listed one. The link must still point into a bucket in the list's
`storage` (every order link does), so from 0.1.6 `release/publish.sh` adds the release bucket to it.

Two more refusals are the program's own:

| Code | When |
|---|---|
| `busy` | a run, a base download, a self-test, a chat being answered, or another update is under way. Not logged as refused: Wedge may send the same order again later, or a new one |

An update the program took ends in one of two failure codes, both reported `refused` and logged as refused for
that order:

| Code | When | Wedge |
|---|---|---|
| `update_download_failed` | the update never reached the build: the download broke (network, a server error, no data for 2 minutes), a stop cut it short, or the machine stayed busy until the order expired | may try again, with a new order, after an hour or more |
| `update_failed` | the build itself failed: the archive is not the listed one, it is not the one program file, its own check failed, the switch failed, it failed its health check, or it ran out of starts | does not send that version to that machine again by itself; a person may |
| `not_in_this_version` | Windows, which has no exec (lane 2's service manager will do the switch), and a test build that holds no list |

**0.1.6 is the first version that updates itself.** 0.1.5 and older refuse every `update` order
(`not_in_this_version`), so they move to 0.1.6 by hand, once: either remove the machine and run the install
command from LigaX's screen again (a new join and approval), or keep it and put the 0.1.6 program, checked
against the list's SHA-256, in place of the installed one, then restart its service. From 0.1.6 on, nobody
needs to be at the machine.

### How a machine updates itself (R6.2)

The installed program is never overwritten. On Linux the system service may write only its state folder
(`ProtectSystem=strict`), and a file replaced under a running program could leave a machine that does not start.
So a new build lives in the state folder, and the installed program becomes the **launcher**
(`internal/update`):

1. **Download** the archive into `programs/<version>.part/`, unpack its one file (`ligax-node`, nothing else),
   mode 0755; folders 0700.
2. **Check** it runs here: `<new> version`, within 10 seconds, must print `ligax-node <version>` as its first
   line. Otherwise the order fails `update_failed` and nothing changes.
3. **Wait for an idle machine.** From the moment the order is taken, the program takes no new work (`train.start`,
   `prepare`, `adapter.load`, `model.start` and `model.restart` are refused `busy`, and no self-test starts). Work
   that began before, a chat say, is waited for, until the order expires; then it gives up
   (`update_download_failed`) with nothing switched.
4. **Switch on disk**: rename the folder to `programs/<version>/`, write `update-pending`
   (`{order_id, from, to, at, starts: 0, prev, launcher, keep_packs}`), then `program-current`
   (`{version, sha256}` of the program file). `prev` is the build that switched when it was itself a kept build
   (the one to go back to), and `launcher` the installed program's path. Each file is written whole (temp, then
   rename): until `program-current` is, the old build is what runs.
5. **Restart**: the run stops as it does for a service stop (a run left saves a checkpoint), then the program
   execs the launcher (the installed program) with the same arguments. A run that has not stopped within a
   minute is not waited for: the program exits with an error, and the service manager starts the launcher. No
   service manager is needed otherwise, so a machine whose program was started by hand updates the same way.

The launcher is the first thing `run` does, before it opens anything. When `program-current` names a version
newer than its own whose file still has the listed SHA-256, it counts the start in `update-pending` and execs
that build with `LIGAX_NODE_LAUNCHED=1` and `LIGAX_NODE_LAUNCHER` set to its own path. A `program-current`
not newer than the launcher (a newer program was installed by hand) is deleted, and the launcher runs itself.

**Running as root** (a Linux system service), the launcher starts a kept build only when the state folder,
`programs/`, the build's folder and the file are each root's, not a link, and writable by nobody else; anything
else would let another user swap the build and be root at the next start. A Mac's program never runs as root
(without `LIGAX_NODE_STATE` it launches nothing). A launched build execs the launcher its environment names only
when it is the path `update-pending` recorded at the switch (and, as root, only when root alone can change it).
Otherwise, switching forward, it execs itself, which then starts the new build as the launcher would; going back,
it exits with an error rather than run the failed build again, and the service manager (systemd, launchd) starts
the installed program. A program a person ran by hand then simply stops, and the person starts it again.

**Health check.** The new build is healthy once Wedge has answered one of its heartbeats (2xx) and the list it
holds supports its version. It then reports the order `done`, deletes `update-pending`, and removes every other
build under `programs/`.

**Going back.** Local, needing no order, and not a downgrade: the machine goes back to the build that ran before
the switch, which it kept. `program-current` is pointed at `prev` when that build's file still has its hash (the
launcher then starts it), and deleted otherwise (the launcher's own build runs: it never went anywhere). So
1.2.5 installed, updated to 1.3.2, then to a 1.4.0 that fails, lands on 1.3.2, and `programs/1.3.2/` is kept
while the update is pending. `update-result` is written (`{order_id, to, code: "update_failed", detail}`) and
`update-pending` removed, when:
- the new build is not healthy within 10 minutes of starting (it then execs the launcher);
- it has been started 3 times without passing its health check (it crashed, or the machine restarted);
- its file's SHA-256 no longer matches, it cannot be started, or, as root, it is not root's alone;
- it cannot read the machine's state when it starts (its key, `machine.json`): a new build that cannot is a
  failed update, not a removed machine, so it goes back rather than stop as removed. Only a removal Wedge
  confirms ends a machine for good.

From 0.1.11 a program's model server and self-test containers carry a short hash of its state folder in their
names (two programs on one machine share Docker). A build from 0.1.11 on removes, at start, a container of its own
left under the older fixed name `ligax-serve`; an older build gone back to cannot do the reverse. So after a machine
goes back from 0.1.11 or later to an older build **because the new one crashed or was killed** (a clean stop ends its
server first), remove by hand any `ligax-serve-<hash>` container that mounts this program's state folder
(`docker inspect --type container -f '{{range .Mounts}}{{println .Source}}{{end}}' <name>`), or the old build's
model server may not find room on the GPU.

The packs kept for going back (`keep_packs`) are those of the build that switched, which is the build gone back
to: `prev`, or the launcher's own build when `prev` is empty.

A program stopped between the two writes of step 4 leaves `update-pending` with `program-current` still naming
the build that ran: that build starts again, records the update as failed, and leaves `program-current` alone.

The launcher on a Mac writes to nowhere (launchd keeps no output), so the next program writes why the last update
failed into its own log file, once, with an order behind it or not.

The program that runs next reports the order `refused` with the result's code, logs it as refused (so the same
order sent again is refused again, never reported done), and deletes `update-result`. An `update` order the log
says was carried out is answered from `update-result` first; with none, `done` only by a program of that version,
and otherwise `update_download_failed` (a stop cut it short before it could say why). Nothing is answered while
the program is about to be replaced.

`ligax-node version` and `status` say `installed <x>, running <y>` when the installed program starts a newer
kept build.

While an update is under way, and for 24 hours after one failed with `update_failed`, the heartbeat says so
(`update`, protocol SPEC "Heartbeat"). A download that failed shows nothing: a new order tries again.

## The pool list

Some packs run only on LigaX's own machines (the first is `train-decision`, the decision trainer). They come in a
second list, `pool-list.json`, with its signature `pool-list.json.sig`, under `pool/` at the release address
(stored by the signer next to the release list, in the same bucket). [`pool-list.example.json`](pool-list.example.json)
is a full example.

**Why a list of its own.** Pack entries in the release list are decoded strictly, so a new field there would make
every program already installed, customers' included, refuse the whole list. And no box carries a setting that
makes it a pool box: every box's setup stays the same, and Wedge decides which machines get the pool list.

```json
{"format": 1, "kind": "pool", "serial": 1736586000,
 "issued_at": "2027-01-11T09:00:00Z", "expires_at": "2027-02-10T09:00:00Z",
 "packs": [{"engine": "train-decision", "version": "0.1.0", "target": "linux-amd64-cuda13", "spec": 1,
            "image": "sha256:<64 hex>"}]}
```

- Decoded strictly, like the release list. `kind` is `pool`.
- `packs`: image packs only, with the release list's rules for them (Linux targets, `image` the manifest digest);
  at least one; one entry per engine, target and spec. A native archive is refused: it would be fetched from the
  release address, which is no pool.
- The release list's date rules: `expires_at` after `issued_at`, at most 45 days later.
- `.sig` has the release list's signature file shape, signed by the **same release keys**, but over
  `ligax-node pool list v1\n` followed by the list's bytes. The domain differs from the release list's, so a pool
  list never passes as a release list, nor the reverse.

**Who gets it.** The program asks for both files as the machine, with its Wedge access token (protocol SPEC, "Pool
channel"). Wedge answers them only to a machine LigaX owns, approved and not removed, and `404` to every other
machine, never `403`. A machine reads `404` as "no pool list": normal, and not logged.

**What the program does with it.** Only a build with a pool registry built in (`-X main.poolRegistry=<host>/<path>`,
`LIGAX_POOL_REGISTRY` in `release/build.sh`) asks at all. LigaX may build one program for every machine with it:
the server's gate is the boundary either way. Each time the program fetches the release list it fetches the pool
list too, and:
- checks its signature with the built-in release keys and the pool domain, its rules and its dates; a list that
  fails leaves the machine on the pool list it had, and is logged, until that list's expiry: from then (checked
  every minute) it gives no packs and its images are pruned. It keeps the pool list in memory only, asks again
  at every start, and refuses one whose serial is below the last it took since it started;
- refuses a pool pack whose engine the release list also names (logged): the pool channel can add an engine, never
  change which code runs one every machine has;
- adds the rest to the release list's packs in the per-engine choice (`release.Choose`), each image named
  `<pool registry>/<engine>@<digest>`. The heartbeat's `packs` then includes them, so Wedge can place pool work.

**Pulling a pool image.** Before a pull, the program asks Wedge for a short-lived token that reads only the pool
registry (protocol SPEC, "Pool channel"), refuses it unless its `registry` is the one built in, and pulls with a
Docker client config made for that pull: a `0700` folder in the state folder, deleted when the pull ends, never
the person's or root's own config. The token is never logged or kept. The run itself never pulls (`--pull never`),
as for any pack.

**Clean-up.** Pool images are pruned as release-list images are, by digest, and only directly under the pool
registry's path. Until the machine has heard whether it has a pool list (after a start), pool images are kept, so a
restart does not remove what it is about to run again. After a `404`, or once the held pool list expires, every pool image is removed.

**Publishing.** `release/publish-pool.sh pool-packs.json` builds the list (`ligax-release pool`), has the release
key sign `ligax-release msg -pool`'s bytes in the KMS, wraps the signature (`ligax-release sig -pool`), checks it as
a machine would (`ligax-release verify -pool`), and writes the signature, then the list, under `pool/` with
`Cache-Control: no-store`. The serial is the time in seconds. The pool images are pushed to the pool registry by
digest before. To take every pool pack away, the signer removes both objects; machines then get `404`.

## Rollout is outside the signed bytes, on purpose

R6.2 sends each release to LigaX's boxes first and to customers a week later, and lets an operator hold or speed
up a release. That is Wedge's choice of **when** to send an `update` order, and it is advisory: it is not in the
signed list.

The reason: holding or speeding up a release must not need the offline key. The bound is the signed list, checked on
the machine:
- the program updates only to a version in `supported` and newer than the one it runs;
- every build in the list is LigaX-signed code;
- a program whose own version is not in `supported` takes no new work.

So the most a taken-over Wedge can do with rollout is send a customer a signed release a week early, or hold one
back until that version leaves `supported`. From then on the machine stops taking work and says `update_needed`;
it does not keep running dropped code for customers. To make the machine update by itself in that case, the
program can fetch `Current()` from the release address on its own, which R6.2 brings in stage 4.

## Packs a machine no longer needs

After a new list is taken, the program removes from `packs/` every archive and unpacked folder that this list does
not name for this target (every build and spec of it), except:
- what a run is using;
- the packs the program that switched was running, until the new version has passed its health check, so a
  machine that goes back after a failed update still has its packs. They are kept in `update-pending`
  (`keep_packs`); once the update is healthy the next prune, run at once, removes what no list names.

Pruning removes only what the program put there: archives under their listed names, unpacked folders named by a
hash, and, on Linux, images from the built-in registry by digest. It never removes another program's images or
files it does not recognise.

A Linux machine does the same for the images it pulled, by digest.

## The install script

The install scripts are lane 1's M8 (R6.1): `install/machine.sh` (Linux, Mac) and `install/machine.ps1`
(Windows). LigaX's platform serves them from its own address at `/install/machine` and `/install/machine.ps1`,
pinned by commit and SHA-256 (it refuses a template whose hash differs), never through a redirect.

**The platform checks the list, the script checks the download.** A Mac and Windows have no Ed25519 tool a
script can rely on (the Mac's LibreSSL and PowerShell cannot verify one), so the script does not check the
signature itself. The first install trusts the platform's page either way, since the script and any key it
would carry come from there. So the platform fetches the list from the release address, checks its signature
against the release key and its rules, and fills three values into the script: the release address, the
current version, and one line per build, `<os>-<arch> <archive> <sha256> <size>`. Every value matches a strict
pattern before it is written. The script downloads its build, refuses it unless its size and SHA-256 are the
listed ones, and runs `ligax-node join`. From its first start the program checks every later list and update
against the keys built into it. This replaces the OpenSSL 3 step drafted here before: it is no longer needed,
and it covered Linux only.

Where the program goes: Linux and Windows copy it in `join` (`/usr/local/lib/ligax-node/`,
`%ProgramFiles%\LigaX\ligax-node\`). A Mac's LaunchAgent runs it from where `join` ran it, so the script
first moves it to `~/Library/Application Support/LigaX/bin/ligax-node`. Linux needs root, the Mac refuses sudo
(the agent would land in root's session), and Windows needs an administrator PowerShell.

**Rotation.** `LIGAX_RELEASE_KMS_KEY` names one KMS key version, or two (comma-separated) for step 2 of the
rotation above. `publish.sh` has each sign the list, and `ligax-release sig` wraps both signatures into
`release-list.json.sig`, each under the built-in key it checks out against; a signature by a key not in
`LIGAX_RELEASE_KEYS`, or two by one key, stops the release. With one key version the file is exactly what it
was before.

**Making a release.** `release/build.sh` builds every target with one environment's values built in
(reproducibly). Mac and Windows builds are signed in place between the build and the pack, by the programs
named in `LIGAX_SIGN_DARWIN` and `LIGAX_SIGN_WINDOWS` (`release/sign-darwin.sh` signs with the Developer ID and
notarises, its signature pinned to LigaX's Apple team), so each archive's sha256 in the list covers the signed
bytes. A production release sets `LIGAX_REQUIRE_SIGNED=1`, and the build stops rather than ship an unsigned Mac
or Windows program. **The Windows signing program does not exist yet**: it waits on the Microsoft certificate and
its key store (since 2023 such keys live in an HSM or a cloud KMS), so a production release cannot include Windows
until it does. A signature is not reproducible, so `ligax-node-<version>.unsigned.sha256`, published beside the
archives, keeps each program's hash before signing: rebuilding with no signer and comparing proves the source makes
those bytes, not that a signed program was signed from them (that rests on the release identity). The native packs come only from CI's pack jobs, which keep each archive they built and
checked. `release/publish.sh` builds the list from those archives (`cmd/ligax-release`, read back by
`internal/release`), has the KMS key sign it, checks it as a machine would, and publishes the archives, then
the signature, then the list.

## Settled with lane 1 (2026-12-20)

1. The release address: a public-read bucket that only the signer writes (above); the exact address comes in M8.
   Changed in M8: the organisation forbids public buckets, so the address is Wedge's, reading a private one.
2. The 45-day expiry and the 6-hour fetch fit a signer that issues a list about weekly.
3. The Linux script requires OpenSSL 3; lane 1 runs the steps above against a real signed list in M8.
   Changed in M8 (2026-12-21, lane 2 agreed): the platform checks the list and the script checks the
   download, on every system (above).
4. Wedge fetches and checks the list itself, keeps its own highest serial, and uses the same codes (lane 1's M8).
   Placement treats `update_needed`, `release_list_stale` and `no_release_list` alike: no run goes to that machine.
5. The signer publishes each native pack archive next to the list, under its archive name.
6. The signer writes both list objects with `Cache-Control: no-store` (M8); archives are content-addressed and keep
   normal caching.
7. Pruning and lane 1's self-test and base downloads (M4d) share one guard: `Prune` does nothing while a self-test
   (`m.chore`) or a `prepare` download (`m.fetch`) goes (read under `m.mu`), and leaves the clean-up to the next
   list or start.
8. No two pack entries name the same `archive`; Wedge's reader refuses such a list too, and the signer checks before
   signing. The signer names pack archives by content, `<pack>-<version>-<os>-<arch>-<sha256 prefix>.tar.gz` (or
   `.zip`), which `native.go`'s name rule accepts.
