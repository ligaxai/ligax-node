"""What this machine can train, proved by training: a few LoRA steps on each base it was given, smallest first,
until one does not fit. Never guessed from the GPU's name (SPEC `selftest`, R1.4)."""

from __future__ import annotations

import json
import os
import shutil
import tempfile
from typing import Any

from train_torch.protocol import PackError, Stop, Wire
from train_torch.request import Settings, TrainRequest
from train_torch.train import Hooks, _is_oom, train

MIN_FREE_DISK = 2 << 30


def _fail(reason: str, detail: str) -> PackError:
    return PackError("selftest_failed", "the self-test failed", reason=reason, detail=detail[:200])


def _gpu() -> None:
    import torch

    try:
        torch.cuda.init()
    except Exception as e:  # noqa: BLE001 - the reason is all that is kept
        # "Found no NVIDIA driver" also names the driver: only a driver that is there but too old is driver_too_old.
        if "too old" in str(e).lower():
            raise _fail("driver_too_old", "the NVIDIA driver is older than this PyTorch needs") from None
        raise _fail("no_gpu", "no NVIDIA GPU is visible") from None
    if not torch.cuda.is_available():
        raise _fail("no_gpu", "no NVIDIA GPU is visible")


def _bases(req: dict[str, Any]) -> list[dict[str, Any]]:
    raw = req.get("bases")
    if not isinstance(raw, list) or not raw:
        raise PackError("bad_request", "bases is missing")
    out = []
    for b in raw:
        p = b.get("params_b") if isinstance(b, dict) else None
        if not isinstance(p, int | float) or isinstance(p, bool) or p <= 0 or not isinstance(b.get("path"), str):
            raise PackError("bad_request", "every base needs a path and params_b")
        out.append(b)
    return sorted(out, key=lambda b: b["params_b"])


def run(req: dict[str, Any], wire: Wire, stop: Stop) -> dict[str, Any]:
    bases = _bases(req)
    cap = req.get("memory_cap_bytes")
    wire.emit("progress", state="preparing", progress=0, message="checking the GPU")
    _gpu()
    work = tempfile.mkdtemp(prefix="train-torch-selftest-")
    try:
        if shutil.disk_usage(work).free < MIN_FREE_DISK:
            raise _fail("low_disk", "less than 2 GB free for the self-test")
        data = os.path.join(work, "data.jsonl")
        with open(data, "w", encoding="utf-8") as f:
            f.writelines(
                json.dumps(
                    {
                        "messages": [
                            {"role": "user", "content": f"What is {i} plus {i}?"},
                            {"role": "assistant", "content": f"{i} plus {i} is {2 * i}."},
                        ]
                    }
                )
                + "\n"
                for i in range(8)
            )
        up_to: float | None = None
        for n, b in enumerate(bases):
            if stop.is_set():
                raise PackError("stopped", "stopped")
            wire.emit("progress", state="training", progress=round(5 + 90 * n / len(bases), 2), message="training")
            out = os.path.join(work, f"out-{n}")
            os.makedirs(out)
            r = TrainRequest(
                job_id="selftest",
                repo_id="selftest/base",
                revision="selftest",
                attempt=1,
                base_path=os.path.realpath(b["path"]),
                params_b=float(b["params_b"]),
                method="lora",
                settings=Settings(max_steps=2, lora_rank=8, max_seq_length=256, early_stopping_patience=None),
                dataset_path=data,
                held_out_path=None,
                output_dir=out,
                resume_from=None,
                memory_cap_bytes=cap if isinstance(cap, int) and not isinstance(cap, bool) and cap > 0 else None,
            )
            try:
                train(r, Hooks(stop=stop))
            except PackError as e:
                if e.code == "stopped":
                    raise
                if e.code == "out_of_memory" or up_to is not None:
                    break  # this base did not fit; a larger one will not either
                raise _fail("other", f"the smallest base could not train ({e.code})") from None
            except Exception as e:  # noqa: BLE001
                if not _is_oom(e) and up_to is None:
                    raise _fail("other", f"a training step failed ({type(e).__name__})") from None
                break
            finally:
                shutil.rmtree(out, ignore_errors=True)
            up_to = float(b["params_b"])
        if up_to is None:
            raise _fail("low_memory", "even the smallest base did not train within the memory given")
        wire.emit("progress", state="saving", progress=100, message="done")
        return {"proved": ["train"], "train_up_to_b": up_to, "run_up_to_b": None, "first_word_ms": None}
    finally:
        shutil.rmtree(work, ignore_errors=True)
