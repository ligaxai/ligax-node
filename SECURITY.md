# Security policy

Please report a vulnerability privately, through GitHub's **Report a vulnerability** button on this repository's
Security tab. Do not open a public issue.

We acknowledge a report within three working days and tell you what we will do and when. Nothing here is released
yet; once it is, fixes go out as signed releases and the program updates itself.

In scope: this program, its protocol, and the engine packs in this repository. Out of scope: LigaX's hosted
services (report those the same way), and attacks that need control of the machine's own administrator
account, since whoever runs a machine can change what its model answers (LigaX treats such machines as untrusted for
that reason).

## How each system keeps LigaX's work apart

Every engine pack is started by this program only on a signed order, from a release whose hashes are signed
with LigaX's release key, and it answers only on `127.0.0.1` (engine/SPEC.md).

- **Linux:** packs run as container images by digest.
- **Mac:** packs run as the signed-in person, in their own process group, which the program ends whole when the
  pack ends or is stopped (a child that left the group with `setsid` is ended too when the pack is stopped or
  killed; one left after the pack exits by itself stays in the sandbox, and the program reads nothing through
  it, below), and in a sandbox (`sandbox-exec`): no network at all, not even
  listening; no system service but the Metal shader compiler, since services run outside the sandbox and some make
  requests for their caller (name lookups, background downloads); nothing started outside the sandbox (no `open`,
  LaunchServices, Apple events or `launchctl`, which would run a program with the person's full rights); no writing outside the run's output folder and the temp folder, and the output folder itself
  cannot be moved or replaced, and the program reads the adapter only from inside it, folder by folder, so a link
  swapped in while it reads leads nowhere; and nothing of the person's home folder or the program's own folder (its key, the
  order key it trusts) beyond the pack and the run's own folders. A Mac without `sandbox-exec` runs no pack. A
  model server binds no TCP port at all: a Mac sandbox can pin a port but not an address, so the program opens
  the server's `127.0.0.1` port itself and passes it down, and the llama-server behind it listens on one Unix
  socket the sandbox names. Whoever starts a server also checks its port, before any chat and every few seconds
  while it serves: only `127.0.0.1`, held by the pack or what it started.
- **Serving on Windows:** as on a Mac, the program opens the pack's `127.0.0.1` port itself and the pack
  inherits it, and llama-server listens on a Unix socket, so the pack opens no TCP port of its own. The pieces
  are in place (`engine.Pack.Listener`, `runs.OpenServePort`, `Native.InnerSocket`); the program starts packs
  serving on customer machines from lane 1's M5, which uses them. Until then no Windows machine serves. There is
  no sandbox, so this is what the pack LigaX ships does, not what it is kept to: the port check still sees a
  listener a pack opened on every address, but not a connection one took and kept after closing it.
- **Windows is the weakest of the three.** There is no container: each pack runs in its own Job Object, so
  nothing it starts can outlive it, under the service's own account rather than as the whole machine. The
  service's folder is open only to administrators and that account. Beyond that, the protection is what may
  run at all: a fixed set of actions, orders signed by LigaX and checked here, and only approved models in
  `safetensors` or GGUF form, never a format that runs code when loaded.

On every system the model server behind `serve-llamacpp` answers chats and its admin routes only to callers
holding a key made for that run (its health and model list stay open), and the pack exposes one route, chat,
to the program alone.

## What the program trusts on disk

A release build takes its packs, the storage it uploads to, and the versions still supported only from a release
list signed by LigaX's release keys built into it (docs/release-list.md). It checks the list's signatures again at
every start, and downloads a pack archive only when the list it holds names it, keeping it only when its size and
SHA-256 are the listed ones. Beyond that, the program's state folder is trusted for integrity: it is open only to
the account the program runs as (and administrators), and whoever can write there can already change what the
machine runs, so an attack that needs that access is out of scope as above.
