"""LoRA and QLoRA training with mlx-lm's LoRA layers and our own loop, reporting SPEC events as it goes.

mlx-lm's `train()` is not used: it prints a live screen, cannot stop between steps, and saves no optimizer state, so
it cannot resume (R1.10). The loop here matches what train-torch gets from TRL and Transformers, so the same data
gives the same kind of adapter on a Mac and on an NVIDIA machine (AT-15):

- every layer of the model gets LoRA (R6a.3; mlx-lm's own default is the last 16), on every linear layer in the
  blocks, as PEFT's "all-linear" does: never the output head;
- alpha = 2 × rank (mlx-lm's `scale` = 2.0), dropout 0.05, batch 2 × accumulation 4, seed 3407;
- AdamW with bias correction and no weight decay, the learning rate falling in a straight line to 0, gradients
  clipped to a norm of 1;
- the loss is the mean over every answer token in the step (Transformers 5 counts tokens across accumulation too).

Progress: `preparing` 0–5, `training` 5–95 by step, `saving` 95–100, never going down. A stop is seen after the
micro-batch that is running; the step that was being gathered is dropped, a checkpoint of the last finished step is
saved and reported, and the run ends with `stopped`. A checkpoint is safetensors and JSON only: nothing pickled.
"""

from __future__ import annotations

import glob
import json
import math
import os
import re
import shutil
from collections.abc import Callable, Iterator
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from train_mlx.data import read_chats, tokenize
from train_mlx.protocol import PackError, Stop
from train_mlx.request import TrainRequest

ADAPTER_FILES = ("adapters.safetensors", "adapter_config.json")
BATCH = 2
ACCUMULATE = 4
SEED = 3407
DROPOUT = 0.05
MAX_GRAD_NORM = 1.0
# QLoRA: the base is held in 4 bits while the adapter trains in full precision (as bitsandbytes NF4 does for
# train-torch). The adapter is applied to the full base when it is served.
QLORA_BITS = 4
QLORA_GROUP = 64
STATE = "trainer_state.json"
# A Mac adapter is only ever served after conversion (Wedge takes PEFT, serve-llamacpp GGUF), and the converter
# writes portable adapters only: rank 64 at most (INDEX, notes F §4.2). A larger rank would train for hours and
# give an adapter nothing can run, so it is refused before anything loads. train-torch keeps Wedge's 256: vLLM
# serves any rank. Kept here, not in request.py, which is train-torch's word for word.
MAX_RANK = 64


@dataclass
class Hooks:
    """Where events go. The self-test trains with no events at all."""

    emit: Callable[..., None] = lambda t, **f: None
    stop: Stop = field(default_factory=Stop)


@dataclass
class Trained:
    adapter_dir: str
    train_loss: float | None
    eval_loss: float | None
    tokens_seen: int | None


@dataclass
class Progress:
    """What a checkpoint must hold, besides the adapter and the optimizer, to carry on where it stopped."""

    step: int = 0
    tokens_seen: int = 0
    loss_sum: float = 0.0
    loss_steps: int = 0
    best_eval: float | None = None
    bad_evals: int = 0
    # A step whose eval a stop cut short: it runs first on resume, so a stopped and resumed run keeps the same best
    # weights and stops early at the same step as one never stopped.
    eval_due: int | None = None
    # What the run was started with: a checkpoint from other settings or another base would load and train the
    # wrong thing without a word, so it is refused.
    fingerprint: dict[str, Any] = field(default_factory=dict)


def _finite(v: Any) -> float | None:
    return float(v) if isinstance(v, int | float) and math.isfinite(v) else None


def _is_oom(e: BaseException) -> bool:
    text = str(e).lower()
    return isinstance(e, MemoryError) or "out of memory" in text or "outofmemory" in text or "metal::malloc" in text


# OUTSIDE_MLX is what the process holds beside MLX's buffers: Python, the tokenizer, the data. About 1.2 GB was
# measured while an M1 Max trained Qwen3-4B.
OUTSIDE_MLX = 3 << 29  # 1.5 GiB


class _Cap:
    """The memory the program gave this run (SPEC rule 8). MLX treats its limit as a guideline, so the peak is also
    checked after every micro-batch, and going past the limit ends the run with out_of_memory before the Mac runs
    short; the program's guard (R1.11) is the second line, not the first.

    MLX's share is the cap less what the process holds beside it, and freed buffers go back at once: MLX keeps
    them in a cache that grows to its limit, so a run held to its cap still took the cap and more from the Mac,
    and the guard ended an M1 Max's Qwen3-4B self-test that fitted."""

    def __init__(self, cap: int | None) -> None:
        import mlx.core as mx

        self.cap = cap
        self.limit = max(cap - OUTSIDE_MLX, cap // 2, 1) if cap else None
        if self.limit is not None:
            mx.set_memory_limit(self.limit)
            mx.set_cache_limit(0)
        mx.reset_peak_memory()

    def check(self) -> None:
        import mlx.core as mx

        if self.limit is not None and mx.get_peak_memory() > self.limit:
            raise PackError("out_of_memory", "the run needs more memory than this machine gave it")


def _sha256(path: str | None) -> str | None:
    if path is None:
        return None
    import hashlib

    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _fingerprint(r: TrainRequest, rows: int) -> dict[str, Any]:
    return {
        "repo_id": r.repo_id,
        "revision": r.revision,
        "method": r.method,
        "rows": rows,
        "dataset_sha256": _sha256(r.dataset_path),
        "held_out_sha256": _sha256(r.held_out_path),
        **asdict(r.settings),
    }


def _latest_checkpoint(folder: str) -> tuple[str, int] | None:
    found = []
    for d in glob.glob(os.path.join(folder, "checkpoint-*")):
        m = re.fullmatch(r"checkpoint-(\d+)", os.path.basename(d))
        if m and os.path.isfile(os.path.join(d, STATE)):
            found.append((int(m.group(1)), d))
    if not found:
        return None
    step, d = max(found)
    return d, step


def _plan(n: int, epochs: int, max_steps: int | None) -> Iterator[tuple[float, list[list[int]]]]:
    """The run's steps, in order: each one the micro-batches (row numbers) it gathers, with the epoch it ends in.

    The order depends only on the seed and the epoch, so a resumed run skips the steps it has done and sees the
    same data next as it would have. With max_steps the data goes round as often as it takes (as Transformers)."""
    import numpy as np

    epoch = 0
    while max_steps is not None or epoch < epochs:
        order = np.random.default_rng(SEED + epoch).permutation(n).tolist()
        micro = [order[i : i + BATCH] for i in range(0, n, BATCH)]
        for i in range(0, len(micro), ACCUMULATE):
            chunk = micro[i : i + ACCUMULATE]
            yield epoch + min(1.0, (i + len(chunk)) / len(micro)), chunk
        epoch += 1


def _batch(rows: list[dict[str, Any]], idx: list[int], pad: int) -> tuple[Any, Any, int]:
    import mlx.core as mx
    import numpy as np

    width = max(len(rows[i]["input_ids"]) for i in idx)
    ids = np.full((len(idx), width), pad, dtype=np.int32)
    mask = np.zeros((len(idx), width), dtype=np.float32)
    seen = 0
    for j, i in enumerate(idx):
        n = len(rows[i]["input_ids"])
        ids[j, :n] = rows[i]["input_ids"]
        mask[j, :n] = rows[i]["assistant_masks"]
        seen += n
    return mx.array(ids), mx.array(mask), seen


def _loss(model: Any, ids: Any, mask: Any) -> tuple[Any, Any]:
    """The summed loss over answer tokens, and how many there were: token t is learnt from the tokens before it, and
    only when t is part of an answer."""
    import mlx.core as mx
    import mlx.nn as nn

    logits = model(ids[:, :-1]).astype(mx.float32)
    m = mask[:, 1:]
    ce = nn.losses.cross_entropy(logits, ids[:, 1:]) * m
    return ce.sum(), m.sum()


def _evaluate(model: Any, rows: list[dict[str, Any]], pad: int, cap: _Cap, stop: Stop) -> float | None:
    import mlx.core as mx

    model.eval()
    total, count = 0.0, 0.0
    try:
        for i in range(0, len(rows), BATCH):
            if stop.is_set():
                return None
            ids, mask, _ = _batch(rows, list(range(i, min(i + BATCH, len(rows)))), pad)
            s, n = _loss(model, ids, mask)
            mx.eval(s, n)
            cap.check()
            total, count = total + s.item(), count + n.item()
    finally:
        model.train()
    return total / count if count else None


def _adapter_weights(model: Any) -> dict[str, Any]:
    from mlx.utils import tree_flatten

    return dict(tree_flatten(model.trainable_parameters()))


def _save_checkpoint(folder: str, model: Any, opt: Any, best: dict[str, Any] | None, p: Progress) -> str:
    """checkpoint-N in this run's folder, written whole before the older one is removed."""
    import mlx.core as mx
    from mlx.utils import tree_flatten

    d = os.path.join(folder, f"checkpoint-{p.step}")
    tmp = d + ".writing"
    shutil.rmtree(tmp, ignore_errors=True)
    os.makedirs(tmp)
    mx.save_safetensors(os.path.join(tmp, "adapters.safetensors"), _adapter_weights(model))
    mx.save_safetensors(os.path.join(tmp, "optimizer.safetensors"), dict(tree_flatten(opt.state)))
    if best is not None:
        mx.save_safetensors(os.path.join(tmp, "best.safetensors"), best)
    with open(os.path.join(tmp, STATE), "w", encoding="utf-8") as f:
        json.dump(asdict(p), f)
    shutil.rmtree(d, ignore_errors=True)
    os.replace(tmp, d)
    for old in glob.glob(os.path.join(folder, "checkpoint-*")):
        if old != d:
            shutil.rmtree(old, ignore_errors=True)
    return d


def _load_checkpoint(d: str, model: Any, opt: Any, fingerprint: dict[str, Any]) -> tuple[Progress, dict | None]:
    import mlx.core as mx
    from mlx.utils import tree_unflatten

    try:
        with open(os.path.join(d, STATE), encoding="utf-8") as f:
            p = Progress(**json.load(f))
    except (ValueError, TypeError):
        raise PackError("bad_request", "resume_from is not a checkpoint of this run") from None
    if p.fingerprint != fingerprint:
        raise PackError("bad_request", "resume_from was made with other settings, another base or other data")
    weights = mx.load(os.path.join(d, "adapters.safetensors"))
    if set(weights) != set(_adapter_weights(model)):
        raise PackError("bad_request", "resume_from does not fit this run's adapter")
    model.load_weights(list(weights.items()), strict=False)
    opt.state = tree_unflatten(list(mx.load(os.path.join(d, "optimizer.safetensors")).items()))
    best_file = os.path.join(d, "best.safetensors")
    best = mx.load(best_file) if os.path.isfile(best_file) else None
    return p, best


def _adapter_config(r: TrainRequest, layers: int, keys: list[str]) -> dict[str, Any]:
    """mlx-lm's own adapter_config.json (so `mlx_lm.load(adapter_path=…)` reads it), naming the base by its repo
    and pinned revision as train-torch does, never by the local folder (Wedge checks it, R5.5a)."""
    config: dict[str, Any] = {
        "fine_tune_type": "lora",
        "num_layers": layers,
        "lora_parameters": {"rank": r.settings.lora_rank, "scale": 2.0, "dropout": DROPOUT, "keys": keys},
        "base_model_name_or_path": r.repo_id,
        "revision": r.revision,
    }
    if r.method == "qlora":
        config["quantized_base"] = {"bits": QLORA_BITS, "group_size": QLORA_GROUP}
    return config


def _lora_keys(model: Any) -> list[str]:
    """Every linear layer inside the blocks, named as mlx-lm names them inside one block. A mixture-of-experts
    layer has no PEFT form the converter can write, so such a base is refused here rather than at conversion."""
    import mlx.nn as nn
    from mlx_lm.models.switch_layers import QuantizedSwitchLinear, SwitchLinear

    keys: set[str] = set()
    for block in model.layers:
        for name, m in block.named_modules():
            if isinstance(m, SwitchLinear | QuantizedSwitchLinear):
                raise PackError("bad_request", "this trainer does not train mixture-of-experts bases")
            if isinstance(m, nn.Linear | nn.QuantizedLinear):
                keys.add(name)
    if not keys:
        raise PackError("bad_request", "the base has no linear layers to train")
    return sorted(keys)


def _load(r: TrainRequest) -> tuple[Any, Any]:
    from mlx_lm.utils import load_model, quantize_model
    from transformers import AutoTokenizer

    # Safetensors only (mlx-lm reads model*.safetensors and nothing else), nothing from the network, no code from
    # the model folder (R5.4).
    try:
        tok = AutoTokenizer.from_pretrained(r.base_path, local_files_only=True, trust_remote_code=False)
        model, config = load_model(Path(r.base_path), lazy=True, trust_remote_code=False)
    except (ValueError, FileNotFoundError, KeyError, OSError) as e:
        # mlx-lm says "Model type … not supported" for an architecture it has no code for; the class name only.
        raise PackError("bad_request", f"this base cannot be loaded on a Mac ({type(e).__name__})") from None
    if r.method == "qlora":
        model, _ = quantize_model(model, config, group_size=QLORA_GROUP, bits=QLORA_BITS)
    return model, tok


def train(r: TrainRequest, hooks: Hooks) -> Trained:
    hooks.emit("progress", state="preparing", progress=0, message="loading the base model")
    import mlx.core as mx
    import mlx.nn as nn
    import mlx.optimizers as optim
    from mlx_lm.tuner.utils import linear_to_lora_layers

    if r.settings.lora_rank > MAX_RANK:
        raise PackError("bad_request", f"lora_rank above {MAX_RANK} cannot be converted for serving from a Mac")
    if not mx.metal.is_available():
        # Tests only: a CI Mac in a VM may have no usable GPU. The program never sets this (SafeEnv), and the
        # self-test stays strict, so a customer's Mac without Metal is never offered training.
        if os.environ.get("TRAIN_MLX_ALLOW_CPU") != "1":
            raise PackError("no_gpu", "no Apple silicon GPU is usable (MLX needs Apple silicon and macOS 15 or later)")
        mx.set_default_device(mx.cpu)
    cap = _Cap(r.memory_cap_bytes)
    s = r.settings
    model, tok = _load(r)
    pad = tok.pad_token_id if tok.pad_token_id is not None else (tok.eos_token_id or 0)
    rows = tokenize(tok, read_chats(r.dataset_path, "dataset"), s.max_seq_length, s.train_on_responses_only)
    held = None
    if r.held_out_path:
        held = tokenize(tok, read_chats(r.held_out_path, "held-out set"), s.max_seq_length, s.train_on_responses_only)
    hooks.emit("progress", state="preparing", progress=2, message="loading the base model")

    mx.random.seed(SEED)
    model.freeze()
    keys = _lora_keys(model)
    layers = len(model.layers)
    linear_to_lora_layers(model, layers, {"rank": s.lora_rank, "scale": 2.0, "dropout": DROPOUT, "keys": keys})
    mx.eval(model.parameters())
    cap.check()
    if hooks.stop.is_set():
        raise PackError("stopped", "stopped before training began")

    per_epoch = max(1, math.ceil(len(rows) / (BATCH * ACCUMULATE)))
    total = s.max_steps or per_epoch * s.epochs
    every = max(1, total // 10)
    early = bool(held) and s.early_stopping_patience is not None
    schedule = optim.linear_schedule(s.learning_rate, 0.0, total)
    opt = optim.AdamW(learning_rate=schedule, weight_decay=0.0, bias_correction=True)
    opt.init(model.trainable_parameters())
    checkpoints = os.path.join(r.output_dir, "checkpoints")
    os.makedirs(checkpoints, exist_ok=True)

    p = Progress(fingerprint=_fingerprint(r, len(rows)))
    best: dict[str, Any] | None = None
    if r.resume_from:
        p, best = _load_checkpoint(r.resume_from, model, opt, p.fingerprint)
        mx.random.seed(SEED + p.step)
    grad_fn = nn.value_and_grad(model, _loss)

    first = p.step

    def stopped() -> PackError:
        # Before its first step a run has nothing to save and reports no checkpoint (SPEC rule 4). A resumed run
        # stopped before its first new step leaves the checkpoint it came from as it was, and names it again.
        if p.step > first:
            d = _save_checkpoint(checkpoints, model, opt, best, p)
            hooks.emit("checkpoint", dir=d, step=p.step)
        elif r.resume_from:
            hooks.emit("checkpoint", dir=r.resume_from, step=p.step)
        return PackError("stopped", "stopped")

    final_eval: tuple[int, float] | None = None  # the last eval: (step, loss)

    def evaluate(n: int, stop: Stop) -> bool | None:
        """The held-out eval of step n: True when early stopping ends the run, None when a stop cut it short."""
        nonlocal best, final_eval
        ev = _evaluate(model, held or [], pad, cap, stop)
        if ev is None:
            return None
        final_eval = (n, ev)
        hooks.emit("metric", step=n, eval_loss=_finite(ev))
        if early:
            if p.best_eval is None or ev < p.best_eval:
                p.best_eval, p.bad_evals = ev, 0
                best = {k: mx.array(v) for k, v in _adapter_weights(model).items()}
            else:
                p.bad_evals += 1
                if p.bad_evals >= (s.early_stopping_patience or 0):
                    return True  # no better for `patience` checks in a row: the best one is kept below
        return False

    # No `step` here: a resumed run's first step event must be past its checkpoint.
    hooks.emit("progress", state="training", progress=5, message="training")
    model.train()
    done = False
    if p.eval_due is not None:
        owed = evaluate(p.eval_due, hooks.stop)
        if owed is None:
            raise stopped()
        p.eval_due, done = None, owed
    for n, (epoch, micro) in enumerate(_plan(len(rows), s.epochs, s.max_steps), start=1):
        if done or n > total:
            break
        if n <= p.step:
            continue  # done before the checkpoint this run resumed from
        grads, loss_sum, tokens, seen = None, 0.0, 0.0, 0
        for idx in micro:
            if hooks.stop.is_set():
                raise stopped()  # the step being gathered is dropped; the checkpoint is the last finished one
            ids, mask, k = _batch(rows, idx, pad)
            (ls, nt), g = grad_fn(model, ids, mask)
            grads = g if grads is None else _add(grads, g)
            mx.eval(ls, nt, grads)
            cap.check()
            loss_sum, tokens, seen = loss_sum + ls.item(), tokens + nt.item(), seen + k
        if tokens > 0:
            grads = _scale(grads, 1.0 / tokens)
            grads, _ = optim.clip_grad_norm(grads, MAX_GRAD_NORM)
            lr = schedule(opt.step).item()  # the rate this update uses (opt.learning_rate is the last one's)
            opt.update(model, grads)
            mx.eval(model.trainable_parameters(), opt.state)
            cap.check()
        else:
            lr = schedule(opt.step).item()  # every answer in this step was cut off by max_seq_length
        p.step, p.tokens_seen = n, p.tokens_seen + seen
        loss = loss_sum / tokens if tokens else None
        if loss is not None:
            p.loss_sum, p.loss_steps = p.loss_sum + loss, p.loss_steps + 1
        hooks.emit(
            "progress",
            state="training",
            progress=round(5 + 90 * min(1.0, n / total), 2),
            step=n,
            total_steps=total,
            message="training",
        )
        metric = {"loss": _finite(loss), "learning_rate": _finite(lr), "epoch": round(epoch, 4)}
        hooks.emit("metric", step=n, tokens_seen=p.tokens_seen, **{k: v for k, v in metric.items() if v is not None})
        last = n == total
        if hooks.stop.is_set() and not last:
            # The step's eval, if one is due, is owed to the resumed run rather than skipped, so a stopped and resumed
            # run keeps the same best weights as one never stopped.
            if held and n % every == 0:
                p.eval_due = n
            raise stopped()
        if held and n % every == 0:
            # On the last step a stop cuts nothing short: the eval runs whole, and the run finishes.
            ended = evaluate(n, Stop() if last else hooks.stop)
            if ended is None:
                p.eval_due = n  # owed: the resumed run evaluates step n before step n + 1
                raise stopped()
            if ended:
                break

    # A stop that came after the last step cut nothing short: the run is done and its adapter is saved.
    hooks.emit("progress", state="saving", progress=95, message="saving the adapter")
    if early and best is not None:
        model.load_weights(list(best.items()), strict=False)
    # The last step's eval is the final one when the weights saved are that step's: not evaluated twice, so a stop
    # during it still ends well within the 30 s (SPEC rule 4).
    kept_last = final_eval is not None and final_eval[0] == p.step and (not early or p.best_eval == final_eval[1])
    if kept_last:
        eval_loss = final_eval[1]  # type: ignore[index]
    else:
        eval_loss = _evaluate(model, held, pad, cap, Stop()) if held else None
    adapter = os.path.join(r.output_dir, "adapter")
    shutil.rmtree(adapter, ignore_errors=True)
    os.makedirs(adapter)
    mx.save_safetensors(os.path.join(adapter, "adapters.safetensors"), _adapter_weights(model))
    with open(os.path.join(adapter, "adapter_config.json"), "w", encoding="utf-8") as f:
        json.dump(_adapter_config(r, layers, keys), f, indent=2, sort_keys=True)
    shutil.rmtree(checkpoints, ignore_errors=True)  # the run is done: a checkpoint is only for resuming it
    hooks.emit("progress", state="saving", progress=100, message="saved")
    return Trained(
        adapter_dir=adapter,
        train_loss=_finite(p.loss_sum / p.loss_steps) if p.loss_steps else None,
        eval_loss=_finite(eval_loss),
        tokens_seen=p.tokens_seen or None,
    )


def _add(a: Any, b: Any) -> Any:
    from mlx.utils import tree_map

    return tree_map(lambda x, y: x + y, a, b)


def _scale(a: Any, k: float) -> Any:
    from mlx.utils import tree_map

    return tree_map(lambda x: x * k, a)


def run(r: TrainRequest, hooks: Hooks) -> dict[str, Any]:
    try:
        t = train(r, hooks)
    except PackError:
        raise
    except Exception as e:  # noqa: BLE001 - every failure becomes one named error event
        if _is_oom(e):
            raise PackError("out_of_memory", "the run needs more memory than this machine gave it") from None
        # The class name only: a library's message can quote the data it choked on.
        raise PackError("failed", f"training failed ({type(e).__name__})") from None
    return {
        "adapter": {"format": "mlx-lora", "dir": t.adapter_dir, "files": list(ADAPTER_FILES)},
        "train_loss": t.train_loss,
        "eval_loss": t.eval_loss,
        "tokens_seen": t.tokens_seen,
    }
