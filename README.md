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
  `/usr/local/lib/ligax-node`; otherwise the user's own. A user service joined with 0.1.10 or older has
  `PrivateTmp=yes` in its unit, which stops chats reaching the model server (they fail as `model_error`;
  training works). An update does not rewrite the unit, so fix it once, while the machine is idle: delete that
  line from the unit (`systemctl --user cat ligax-node` shows its path, by default
  `~/.config/systemd/user/ligax-node.service`), then run
  `systemctl --user daemon-reload && systemctl --user restart ligax-node`.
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
memory_reserve_pct: 30 # memory kept free for this machine's own work (20 to 90, default 20)
# Other programs' model servers LigaX may show with their health, never start or stop. Each is
# asked one GET at its address on this machine (127.0.0.1 or ::1); only its name and state are sent.
other_models: my-llm=http://127.0.0.1:8001/health, vision=http://127.0.0.1:8002/v1/models
# One file every LigaX program on this machine locks while it trains (see below). An absolute path.
box_train_lock: /var/lib/ligax-node-box/train.lock
```

**Two LigaX programs on one machine** (a development one beside production, each installed on its own with
its own state folder, `LIGAX_NODE_STATE`, as the same OS user or two) each keep to one run at a time, but
neither sees the other's run: both would read the memory free before either trainer had taken any, and both
would start. `box_train_lock` stops that. Every program on the machine names the same file (they read the same
policy file), and a program trains only while it holds an exclusive lock on it: a run from its first download
to its last report, and a self-test while it trains. Answering chats is not locked.

- A training order that comes while the other program trains is refused `busy`, and LigaX places it elsewhere
  or sends it again later. After a program's run ends it takes no new training for 45 seconds, so the other
  side's waiting work gets its turn. A run the program goes on with after a restart takes the lock again (it
  is not made to wait its turn), and waits, shown as preparing, if the other program took it in between.
- The lock goes when the run ends, however it ends, and with the program's process if that is killed.
- Only the policy file sets it: never LigaX, never an environment variable. It only guards anything when
  every LigaX program on the machine names the same path.
- **Permissions.** The lock is taken through the file opened read-only, so every program's user needs only to
  read it. A program that has to create the file makes it readable by everyone (`0644`), whatever its umask,
  so a second program running as another user can lock it too; anyone on the machine could then hold it and
  keep LigaX from training, which is no more than anyone can do by filling the GPU's memory. To narrow it,
  create the file yourself first, for example `sudo install -d -m 0755 /var/lib/ligax-node-box` and
  `sudo install -m 0640 -g <group both users are in> /dev/null /var/lib/ligax-node-box/train.lock`: a file
  that exists is never changed. The folder must exist; the program never creates it.
- A path that is a link, is not a plain file, or that a program cannot open stops that program from training
  (it never trains unguarded); `status`, `check` and LigaX say why. Chat goes on.
- Linux, Mac and Windows (on Windows, a file under `C:\ProgramData`, whose permissions the folder gives).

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
