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
- **Mac:** packs run as the signed-in person, in their own process group, which the program ends whole, and in
  a sandbox (`sandbox-exec`): no network at all for a trainer (a model server may only listen on `127.0.0.1`),
  no writing outside the run's output folder and the temp folder, and nothing of the person's home folder or the
  program's own folder (its key, the order key it trusts) beyond the pack and the run's own folders. A Mac
  without `sandbox-exec` runs no pack.
- **Windows is the weakest of the three.** There is no container: each pack runs in its own Job Object, so
  nothing it starts can outlive it, under the service's own account rather than as the whole machine. The
  service's folder is open only to administrators and that account. Beyond that, the protection is what may
  run at all: a fixed set of actions, orders signed by LigaX and checked here, and only approved models in
  `safetensors` or GGUF form, never a format that runs code when loaded.

On every system the model server behind `serve-llamacpp` answers chats and its admin routes only to callers
holding a key made for that run (its health and model list stay open), and the pack exposes one route, chat,
to the program alone.
