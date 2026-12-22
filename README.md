# ligax-node

The program that lets a machine train and serve models for LigaX. It runs on a machine you
control, opens every connection itself (it never listens on a public port), and does only what a signed order from
LigaX's service asks, from a fixed list.

**Status: early development.** Nothing here is released yet, and the protocol may still change before version 1 is
final.

| Folder | What it is |
|---|---|
| [`protocol/`](protocol/) | How a machine talks to LigaX ([`SPEC.md`](protocol/SPEC.md)), with byte-exact test vectors |
| [`engine/`](engine/) | How the program runs the packs that train and serve ([`SPEC.md`](engine/SPEC.md)), and the conformance suite every pack must pass |

## What it promises

- A machine is connected only after a person approves it, comparing a code shown on the screen with the one the
  machine prints.
- The program carries out a fixed list of actions. It never runs a command it was sent, and an order that is not
  signed by LigaX, is for another machine, has expired or holds a field the program does not know is refused.
- Prompts, answers and training examples are never written to its logs.
- Training is stopped before the machine runs short of memory; a running model is never stopped to make room.

## Use

```bash
ligax-node check         # what stands in the way, one line per problem with its fix
ligax-node join          # asks for the code from the LigaX screen, and for nothing else
ligax-node status        # waiting for approval, online or offline
ligax-node pause         # take no new work here; running work finishes
ligax-node resume
ligax-node logs
ligax-node leave         # stop, and delete this machine's key
ligax-node uninstall     # leave, and remove the service and the program's folder (on a Mac, the program too)
```

Type the code when asked rather than after `join` on the command line: other users of the machine can see a
command line while it runs. Run every command as the user who joined; joined with `sudo`, use `sudo` for the
rest too.

On Linux, `check` in a terminal offers to install what is missing: Docker, and NVIDIA's Container Toolkit
when the machine has an NVIDIA GPU. It shows the steps first (the ones Docker and NVIDIA publish), runs them
with `sudo` only after a yes, and never installs or changes the GPU driver. The training engine needs driver
580 or newer; `check` names an older one.

After `join` the program prints a match code and waits, in the terminal, until a person approves the machine
in LigaX by typing that code there: the LigaX screen never shows it, so only someone who can see this terminal
can approve the machine. **Nothing is installed before that.** If they choose
"Not this one", nobody approves it within the hour, or you press Ctrl-C, `join` deletes the key and every file
it made (on a Mac, the program too) and says so. Once approved, `join` installs a service, so the program starts
on its own and comes back after a crash:

- **Linux:** a systemd service. As root, a system service that runs a copy of the program kept in
  `/usr/local/lib/ligax-node`; otherwise the user's own.
- **Windows:** a Windows service, so `join` needs PowerShell run as administrator. It runs as its own
  account (`NT SERVICE\ligax-node`), starts with Windows, runs a copy in `%ProgramFiles%\LigaX\ligax-node`
  and keeps its state in `%ProgramData%\ligax-node`, which only administrators and the service can open.
  Run every command as administrator.
- **Mac:** a LaunchAgent, started when you sign in. Join as yourself, never with `sudo`; the state is in
  `~/Library/Application Support/ligax-node`.

**Updates.** From 0.1.6 the program updates itself on Linux and Mac when LigaX asks and the machine is idle,
only to a version in LigaX's signed release list. It keeps the new build in its state folder and never
overwrites the installed program, which starts the new build; if the new build does not prove healthy within
10 minutes, the machine goes back by itself to the build it ran before
([`docs/release-list.md`](docs/release-list.md)). Windows, and 0.1.5 and older, are updated by hand.

**The machine's own policy** (optional, owned by its administrator; `/etc/ligax-node/policy.yaml`) can only
restrict what LigaX may do here, and LigaX cannot change it. A file the program cannot read fully means
LigaX may do nothing until it is fixed, never "no limits".

```yaml
no_training: true      # true or false
no_chat: false
memory_cap_gb: 8       # the most memory LigaX's work may hold
# Other programs' model servers LigaX may show with their health, never start or stop. Each is
# asked one GET at its address on this machine (127.0.0.1 or ::1); only its name and state are sent.
other_models: my-llm=http://127.0.0.1:8001/health, vision=http://127.0.0.1:8002/v1/models
```

## Develop

Go 1.24 or newer (1.25 or newer to serve on Windows; go.mod picks the toolchain).

```bash
go vet ./... && go test -race ./...
go test ./protocol -update     # rewrite the test vectors; this is a protocol change
```

## Security

Report a vulnerability privately: see [SECURITY.md](SECURITY.md).

## Licence

Apache-2.0. See [LICENSE](LICENSE).
