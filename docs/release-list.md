# The release list, format 1 (draft)

The release list is the only thing that tells a machine which code it may run: the program's own builds and the
engine packs' exact hashes. It is signed with the **release key**, which GitHub, CI and Wedge never hold (lane 1
R6.1). Someone who takes over the repository, the build or Wedge can then stop updates, but cannot choose, add or
downgrade the code a machine runs.

Status: a draft by lane 2 for lane 1's review (lane 1 builds the signer and CI side in its M8). Fields may change
before M8 starts; a change after that is a new `format`.

[`release-list.example.json`](release-list.example.json) is a full example.

## Two files

| File | What it is |
|---|---|
| `release-list.json` | The list. Its exact bytes are what is signed; nothing re-encodes it before checking |
| `release-list.json.sig` | `{"format": 1, "key_id": "<16 hex>", "sig": "<base64url, no padding>"}` |

The signature is Ed25519 over `ligax-release-list\x00` followed by the list's bytes. The prefix keeps a signature
made for something else (an order, a package) from ever passing as a list. `key_id` is the first 8 bytes of the
SHA-256 of the 32-byte public key, in hex. It is worked out from the key, never chosen, so a signature cannot name
one key and be checked against another.

**Keys.** Release builds carry up to two public keys (`-X main.releaseKeys=<base64url>,<base64url>`). A list is
taken only when its signature checks out against the key its `key_id` names, and that key is one of the built-in
ones. Rotation: release a program that carries the old key and the new one, wait until every supported version
carries both (R6.3: three releases), then sign with the new key and drop the old one in the next release. The
private key stays offline or in a KMS key that only the signer can use. The order key cannot sign a list, and
Wedge's answers cannot supply a hash.

**Why a list is not taken** (`internal/release`, shown by `ligax-node check`):

| Code | When |
|---|---|
| `bad_signature` | the signature file is malformed, or the signature does not match the list's bytes |
| `unknown_key` | the `key_id` is not one of the build's keys |
| `unknown_format` | `format` is not one this program reads |
| `bad_list` | any rule below is broken |
| `not_yet_valid`, `release_list_expired` | the time is outside `issued_at` … `expires_at` |
| `old_serial` | the serial is not above the one the machine holds |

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
| `serial` | A whole number above 0. The program keeps the highest serial it has taken and refuses any list at or below it. Two lists never share a serial |
| `issued_at`, `expires_at` | RFC 3339, UTC. `expires_at` is after `issued_at` and at most 45 days later. A list is taken only between the two, with 5 minutes' allowance for clocks |
| `programs` | Each program build this list offers, below. The newest version is the current one |
| `supported` | The versions Wedge still gives work to: the current one and the two before it (R6.3). Each is in `programs`. Wedge shows "Update needed" for any other version |
| `packs` | Each engine pack, below |
| `storage` | Where order links may point: `{"host", "name"}` buckets, `protocol.Storage`'s shape (it moves here from the build flags and `join --storage`) |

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
{"engine": "train-torch", "version": "0.5.1", "target": "linux-amd64-cuda12", "spec": 1,
 "image": "sha256:<64 hex>"}
```

`spec` is the `engine/SPEC.md` version the pack speaks; a program uses only packs whose spec it speaks. A native
pack (a Mac, Windows) has `archive`, `sha256` and `size`, and its name follows `native.go`'s rule. A container pack
(Linux) has `image`: the manifest digest only. The registry path is built into the program, so the list cannot
point a machine at another registry. One entry per engine and target.

## What reads it, and when

**Where it lives.** The signer writes both files to the release address, a public read-only location whose address
is built into the program and into Wedge's config. Nothing at that address is trusted for being there: every reader
checks the signature itself.

**The program** fetches the list:
- at start;
- when a heartbeat answer names a higher `release_serial` (a hint only: Wedge cannot make a machine take a list it
  could not fetch and check itself);
- and at least once every 6 hours.

It keeps the last list it took, with its signature, in the state folder, and checks them again at every start.
From the list it takes:
- the packs for its own target, which replace today's `join --packs` (kept for test machines, refused once a list
  has been taken);
- the storage list, which replaces the `--storage` build flag and `join --storage`.

A list that fails any check leaves the machine on the list it had, and `ligax-node check` says why.

**An expired list.** When the list a machine holds expires, it keeps running the packs it has, because stopping every
customer's work when the signer is late would turn a missed signing into an outage. It installs nothing new
(no update, no new pack) until it holds a fresh list. `ligax-node check` and the heartbeat say `release_list_expired`,
so Wedge shows it.

**Wedge** reads the same two files from the same address, checks them with the same public keys, and keeps the
highest serial. It uses the list for:
- `supported` and "Update needed" (R6.3);
- the `update` order, which it sends only for a version in `programs`;
- the version and serial each machine reports in its heartbeat.

Wedge's engine ↔ hardware table (R1.4) can only switch a pairing **off** for a pack the list names. A pairing that is
not in the list cannot be switched on.

## The `update` order

Today `update` carries `version`, `link` and `sha256`. With the list, the program takes the hash and the archive's
name from the list, never from the order. It refuses the order with:

| Code | When |
|---|---|
| `not_in_release_list` | the version has no build for this target |
| `downgrade` | the version is not newer than the running one |
| `release_list_expired` | the list the machine holds has expired |
| `mismatch` | the order's `link` does not end in the list's archive name, or its `sha256` differs |

Format 1 keeps `link` and `sha256` in the order so the protocol does not change. Protocol v3 can drop them.

The update itself follows R6.2: download, check the hash and size, switch, health check, and go back to the
version it had if the health check fails. Going back is local and needs no order.

## Rollout is outside the signed bytes, on purpose

R6.2 sends each release to LigaX's boxes first and to customers a week later, and lets an operator hold or speed
up a release. That is Wedge's choice of **when** to send an `update` order, and it is advisory: it is not in the
signed list.

The reason: holding or speeding up a release must not need the offline key. The bound is the signed list. Wedge can
only offer versions in `programs`, the program refuses anything older than it runs, and every build in the list is
LigaX-signed code. So the most a taken-over Wedge can do with rollout is send a customer a signed release a week
early, or hold one back. Holding back cannot go on forever: once a version drops out of `supported`, the next list
stops offering it.

## Packs a machine no longer needs

After a new list is taken, the program removes from `packs/` every archive and unpacked folder that neither this
list nor the one before it names for this target, and that no run is using. The one before is kept, so a machine
that goes back after a failed update still has its packs. A Linux machine does the same for images it pulled, by
digest.

## The install script

The install script is lane 1's M8 (R6.1). It stays about one screen long and public, and it checks the program
before running it. For Linux the proposal is:
- the script carries the release public key;
- it fetches the list and its signature, and checks them with `openssl pkeyutl -verify -rawin` (OpenSSL 3, present
  on every supported distribution);
- it checks the archive's SHA-256 against the list's entry for its target, and only then unpacks and runs it.

On a Mac and on Windows the installer packages are signed by Apple and Microsoft (R6a.9), and the program checks
the list itself from its first start.

## Open for lane 1

1. Where the release address is, and who writes to it.
2. The 45-day expiry and the 6-hour fetch: whether the signer's schedule fits them.
3. Whether the Linux script may require OpenSSL 3, or should check the archive's hash only. A hash only trusts the
   platform's page, as the first install already does.
