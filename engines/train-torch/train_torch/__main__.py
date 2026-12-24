"""`python -m train_torch <verb>`: describe, selftest, train or merge (SPEC "Verbs")."""

from __future__ import annotations

import sys

from train_torch.protocol import PackError, Stop, Wire, read_request, take_stdin, take_stdout


def main(argv: list[str]) -> int:
    wire = Wire(take_stdout())  # first: nothing a library prints may reach the event stream
    verb = argv[1] if len(argv) > 1 else ""
    try:
        stdin = take_stdin()  # before any library is imported: see take_stdin
        req = read_request(stdin)
        stop = Stop()
        stop.watch(stdin)
        if verb == "describe":
            from train_torch import NAME, VERSION
            from train_torch.merge import builds
            from train_torch.request import METHODS

            wire.emit(
                "describe",
                name=NAME,
                kind="train",
                version=VERSION,
                adapter_formats=["peft-safetensors"],
                base_formats=["hf"],
                methods=list(METHODS),
                resumable=True,
                builds=builds(),
            )
            return 0
        if verb == "selftest":
            from train_torch import selftest

            wire.emit("result", **selftest.run(req, wire, stop))
            return 0
        if verb == "train":
            from train_torch import train
            from train_torch.request import train_request

            r = train_request(req)
            wire.emit("result", **train.run(r, train.Hooks(emit=wire.emit, stop=stop)))
            return 0
        if verb == "merge":
            from train_torch import merge

            r = merge.merge_request(req)
            wire.emit("result", **merge.run(r, wire.emit, stop))
            return 0
        raise PackError("bad_request", "unknown verb")
    except PackError as e:
        wire.error(e)
        return 1
    except BaseException as e:  # noqa: BLE001 - the pack must always end with one final event
        wire.error(PackError("failed", f"the pack failed ({type(e).__name__})"))
        return 1


if __name__ == "__main__":
    sys.exit(main(sys.argv))
