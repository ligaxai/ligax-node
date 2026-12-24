"""The train request, checked before anything heavy is loaded.

Settings are Wedge's `TrainingSettings` (ligax-wedge `domain/jobs.py`) minus `method`, which comes on its own. A
setting this trainer does not know ends the run with `bad_request`: a silently dropped setting trains the wrong
model (SPEC).
"""

from __future__ import annotations

import math
import os
import re
from dataclasses import dataclass
from typing import Any

from train_torch.protocol import PackError

METHODS = ("lora", "qlora")
_REPO = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,95}/[A-Za-z0-9][A-Za-z0-9._-]{0,95}$")
# Not offered: LoRA-GA and CorDA initialisation load files with a raw torch.load in PEFT (CVE-2026-71281), and
# full fine-tuning is not something a customer machine does.
REFUSED_METHODS = ("full",)


@dataclass(frozen=True)
class Settings:
    epochs: int = 1
    learning_rate: float = 2e-4
    max_seq_length: int = 2048
    lora_rank: int = 16
    max_steps: int | None = None
    train_on_responses_only: bool = True
    early_stopping_patience: int | None = 3


_KNOWN: dict[str, tuple[type, ...]] = {
    "epochs": (int,),
    "learning_rate": (int, float),
    "max_seq_length": (int,),
    "lora_rank": (int,),
    "max_steps": (int,),
    "train_on_responses_only": (bool,),
    "early_stopping_patience": (int,),
}
_RANGES: dict[str, tuple[float, float]] = {
    "epochs": (1, 20),
    "learning_rate": (0, 0.01),
    "max_seq_length": (16, 32768),
    "lora_rank": (1, 256),
    "max_steps": (1, 100_000),
    "early_stopping_patience": (1, 20),
}


def settings(raw: Any) -> Settings:
    if raw is None:
        raw = {}
    if not isinstance(raw, dict):
        raise PackError("bad_request", "settings is not an object")
    unknown = sorted(k for k in raw if k not in _KNOWN)
    if unknown:
        raise PackError("bad_request", f"unknown setting: {', '.join(unknown)[:120]}")
    out: dict[str, Any] = {}
    for k, v in raw.items():
        if v is None and k in ("max_steps", "early_stopping_patience", "lora_rank"):
            if k != "lora_rank":
                out[k] = None
            continue
        kinds = _KNOWN[k]
        # bool is an int in Python; a true/false where a number belongs is a mistake, not 1 or 0.
        if not isinstance(v, kinds) or (isinstance(v, bool) and bool not in kinds):
            raise PackError("bad_request", f"setting {k} has the wrong type")
        if k in _RANGES:
            lo, hi = _RANGES[k]
            # Wedge's learning_rate is (0, 0.01]: zero itself is out.
            if isinstance(v, float) and not math.isfinite(v) or not lo <= v <= hi or (k == "learning_rate" and v <= 0):
                raise PackError("bad_request", f"setting {k} is out of range")
        out[k] = float(v) if k == "learning_rate" else v
    return Settings(**out)


def directory(raw: Any, name: str) -> str:
    """An absolute path from the request, resolved: the program sends only local paths that exist (SPEC rule 7)."""
    return _dir(raw, name)


def _dir(raw: Any, name: str) -> str:
    if not isinstance(raw, str) or not raw or not os.path.isabs(raw):
        raise PackError("bad_request", f"{name} is not an absolute path")
    return os.path.realpath(raw)


@dataclass(frozen=True)
class TrainRequest:
    job_id: str
    repo_id: str
    revision: str
    attempt: int
    base_path: str
    params_b: float | None
    method: str
    settings: Settings
    dataset_path: str
    held_out_path: str | None
    output_dir: str
    resume_from: str | None
    memory_cap_bytes: int | None


def base_of(req: dict[str, Any]) -> tuple[str, str, str]:
    """The request's base: (repo_id, revision, local folder), checked. Shared by `train` and `merge`."""
    base = req.get("base")
    # `base: null` is how a base-free method is sent (SPEC, train.start): a method that needs one ends
    # base_missing, the code the protocol names for it, not a generic failure. Any other non-object is malformed.
    if base is None:
        raise PackError("base_missing", "this method needs a base model and the request names none")
    if not isinstance(base, dict):
        raise PackError("bad_request", "base is not an object")
    repo_id, revision = base.get("repo_id"), base.get("revision")
    # The adapter names its base by these (Wedge checks adapter_config.json against repo_id), never by the local
    # folder it was loaded from.
    if not isinstance(repo_id, str) or not _REPO.match(repo_id) or ".." in repo_id:
        raise PackError("bad_request", "base.repo_id is not owner/name")
    if not isinstance(revision, str) or not revision or len(revision) > 64:
        raise PackError("bad_request", "base.revision is missing")
    base_path = _dir(base.get("path"), "base.path")
    if not os.path.isdir(base_path) or not os.path.isfile(os.path.join(base_path, "config.json")):
        raise PackError("base_missing", "the base model folder is missing or has no config.json")
    return repo_id, revision, base_path


def memory_cap(req: dict[str, Any]) -> int | None:
    cap = req.get("memory_cap_bytes")
    if cap is not None and (not isinstance(cap, int) or isinstance(cap, bool) or cap <= 0):
        raise PackError("bad_request", "memory_cap_bytes is not a positive number")
    return cap


def train_request(req: dict[str, Any]) -> TrainRequest:
    repo_id, revision, base_path = base_of(req)
    base = req["base"]
    method = req.get("method")
    if method in REFUSED_METHODS or method not in METHODS:
        raise PackError("unsupported_method", f"this trainer does {' and '.join(METHODS)} only")
    dataset = _dir(req.get("dataset_path"), "dataset_path")
    if not os.path.isfile(dataset):
        raise PackError("bad_request", "dataset_path is not a file")
    held = req.get("held_out_path")
    held_out = None
    if held is not None:
        held_out = _dir(held, "held_out_path")
        if not os.path.isfile(held_out):
            raise PackError("bad_request", "held_out_path is not a file")
    out = _dir(req.get("output_dir"), "output_dir")
    os.makedirs(out, exist_ok=True)
    resume = req.get("resume_from")
    resume_from = None
    if resume is not None:
        resume_from = _dir(resume, "resume_from")
        # A checkpoint holds pickled optimizer state. Only one this trainer wrote for this run, in this run's
        # folder on this machine, is ever loaded (R1.10): never a path from elsewhere.
        try:
            inside = os.path.commonpath([resume_from, out]) == out
        except ValueError:  # Windows: paths on two drives have no common path, so it is not inside
            inside = False
        if not inside or not os.path.isfile(os.path.join(resume_from, "trainer_state.json")):
            raise PackError("bad_request", "resume_from is not a checkpoint of this run")
    cap = memory_cap(req)
    attempt = req.get("attempt", 1)
    params = base.get("params_b")
    return TrainRequest(
        job_id=str(req.get("job_id", ""))[:80],
        repo_id=repo_id,
        revision=revision,
        attempt=attempt if isinstance(attempt, int) and not isinstance(attempt, bool) else 1,
        base_path=base_path,
        params_b=float(params) if isinstance(params, int | float) and not isinstance(params, bool) else None,
        method=method,
        settings=settings(req.get("settings")),
        dataset_path=dataset,
        held_out_path=held_out,
        output_dir=out,
        resume_from=resume_from,
        memory_cap_bytes=cap,
    )
