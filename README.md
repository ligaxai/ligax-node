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

## Develop

Go 1.24 or newer.

```bash
go vet ./... && go test -race ./...
go test ./protocol -update     # rewrite the test vectors; this is a protocol change
```

## Security

Report a vulnerability privately: see [SECURITY.md](SECURITY.md).

## Licence

Apache-2.0. See [LICENSE](LICENSE).
