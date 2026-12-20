"""LoRA and QLoRA training with TRL's SFTTrainer and PEFT, reporting SPEC events as it goes.

Progress: `preparing` 0–5, `training` 5–95 by step, `saving` 95–100, never going down. A stop is seen after the
step that is running; the trainer saves a checkpoint there, reports it, and ends with `stopped` (SPEC rule 4,
R1.10). The checkpoint lives in this run's output folder and is only ever resumed from there.
"""

from __future__ import annotations

import glob
import json
import math
import os
import re
import shutil
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

from train_torch.data import read_chats, tokenize
from train_torch.protocol import PackError, Stop
from train_torch.request import TrainRequest

ADAPTER_FILES = ("adapter_model.safetensors", "adapter_config.json")
# Beside a checkpoint saved by a stop on a step whose held-out pass was due (and skipped, to save in time): the
# resumed run owes that pass before its next step, so early stopping sees what a run never stopped would have seen.
EVAL_OWED = "ligax-eval-owed.json"
BATCH = 2
ACCUMULATE = 4
SEED = 3407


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


def _finite(v: Any) -> float | None:
    return float(v) if isinstance(v, int | float) and math.isfinite(v) else None


def _is_oom(e: BaseException) -> bool:
    import torch

    # MemoryError and "not enough memory" (torch's CPU allocator on Windows): host memory, which on Windows is the
    # pack's Job Object limit (engine.Pack.MemoryLimit). Wedge moves an out_of_memory run to another machine.
    text = str(e).lower()
    return (
        isinstance(e, (torch.OutOfMemoryError, MemoryError)) or "out of memory" in text or "not enough memory" in text
    )


def _device(r: TrainRequest) -> tuple[bool, Any]:
    import torch

    cuda = torch.cuda.is_available()
    if not cuda and torch.version.cuda:
        # A build made for NVIDIA GPUs on a machine with none it can use (no GPU, no driver). Such a build does not
        # fall back to the CPU safely: its first forward pass asks CUDA whether a graph is being captured and dies
        # natively on Windows. Ended here by name instead; Wedge places training only where the self-test passed.
        raise PackError("no_gpu", "this trainer is built for NVIDIA GPUs and this machine has none it can use")
    if r.method == "qlora" and not cuda:
        raise PackError("unsupported_method", "qlora needs an NVIDIA GPU")
    if cuda and r.memory_cap_bytes:
        # The cap is applied inside PyTorch, so the run fails with out_of_memory before the machine runs short;
        # the program's guard (R1.11) is the second line, not the first (SPEC rule 8).
        total = torch.cuda.get_device_properties(0).total_memory
        torch.cuda.set_per_process_memory_fraction(min(1.0, r.memory_cap_bytes / total), 0)
    return cuda, _dtype(cuda)


def _dtype(cuda: bool) -> Any:
    """bf16 only where the GPU has it (compute capability 8.0 and up), fp32 everywhere else.

    `is_bf16_supported()` also says yes to a GPU that only emulates bf16 (Turing: RTX 20, GTX 16, T4), and TRL's
    chunked loss then asks for a bf16 matrix product into fp32, which such a GPU cannot do: the run dies in its first
    backward pass. Native bf16 only, so those GPUs train in fp32 (slower, more memory) rather than not at all.
    """
    import torch

    if cuda and torch.cuda.is_bf16_supported(including_emulation=False):
        return torch.bfloat16
    return torch.float32


def _eval_owed(checkpoint: str | None) -> int | None:
    """The step whose held-out pass the stop that saved checkpoint skipped, if any."""
    if not checkpoint:
        return None
    try:
        with open(os.path.join(checkpoint, EVAL_OWED), encoding="utf-8") as f:
            step = json.load(f).get("step")
    except (OSError, ValueError, AttributeError):
        return None
    return step if isinstance(step, int) and not isinstance(step, bool) and step > 0 else None


def _latest_checkpoint(folder: str) -> tuple[str, int] | None:
    found = []
    for d in glob.glob(os.path.join(folder, "checkpoint-*")):
        m = re.fullmatch(r"checkpoint-(\d+)", os.path.basename(d))
        if m and int(m.group(1)) > 0 and os.path.isfile(os.path.join(d, "trainer_state.json")):
            found.append((int(m.group(1)), d))
    if not found:
        return None
    step, d = max(found)
    return d, step


def _name_base(path: str, r: TrainRequest) -> None:
    """PEFT records the folder the base was loaded from; the adapter names the base by its repo and pinned
    revision instead, as Wedge checks it (`adapter_config.json names another base` otherwise)."""
    with open(path, encoding="utf-8") as f:
        config = json.load(f)
    config["base_model_name_or_path"] = r.repo_id
    config["revision"] = r.revision
    with open(path, "w", encoding="utf-8") as f:
        json.dump(config, f, indent=2, sort_keys=True)


def train(r: TrainRequest, hooks: Hooks) -> Trained:
    hooks.emit("progress", state="preparing", progress=0, message="loading the base model")
    import torch
    from datasets import Dataset
    from peft import LoraConfig
    from transformers import AutoModelForCausalLM, AutoTokenizer, EarlyStoppingCallback, TrainerCallback
    from trl import SFTConfig, SFTTrainer

    cuda, dtype = _device(r)  # before anything touches the GPU
    s = r.settings
    # Safetensors only, nothing from the network, no code from the model folder (R5.4).
    common = {"local_files_only": True, "trust_remote_code": False}
    tok = AutoTokenizer.from_pretrained(r.base_path, **common)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    rows = tokenize(tok, read_chats(r.dataset_path, "dataset"), s.max_seq_length, s.train_on_responses_only)
    held = None
    if r.held_out_path:
        held = tokenize(tok, read_chats(r.held_out_path, "held-out set"), s.max_seq_length, s.train_on_responses_only)
    hooks.emit("progress", state="preparing", progress=2, message="loading the base model")

    load: dict[str, Any] = {"dtype": dtype, "use_safetensors": True, **common}
    if r.method == "qlora":
        from transformers import BitsAndBytesConfig

        load["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=dtype, bnb_4bit_use_double_quant=True
        )
    model = AutoModelForCausalLM.from_pretrained(r.base_path, **load)
    if hooks.stop.is_set():
        raise PackError("stopped", "stopped before training began")

    per_epoch = max(1, math.ceil(len(rows) / (BATCH * ACCUMULATE)))
    total = s.max_steps or per_epoch * s.epochs
    every = max(1, total // 10)
    checkpoints = os.path.join(r.output_dir, "checkpoints")
    early = bool(held) and s.early_stopping_patience is not None
    args = SFTConfig(
        output_dir=checkpoints,
        num_train_epochs=s.epochs,
        max_steps=s.max_steps or -1,
        learning_rate=s.learning_rate,
        per_device_train_batch_size=BATCH,
        per_device_eval_batch_size=BATCH,
        gradient_accumulation_steps=ACCUMULATE,
        max_length=s.max_seq_length,
        logging_steps=1,
        eval_strategy="steps" if held else "no",
        eval_steps=every if held else None,
        save_strategy="steps" if early else "no",
        save_steps=every,
        save_total_limit=2,
        load_best_model_at_end=early,
        # The patience counter lives in the early-stopping callback; without this a resumed run starts it at 0 and
        # trains on past where a run never stopped would have stopped.
        restore_callback_states_from_checkpoint=early,
        metric_for_best_model="eval_loss" if early else None,
        greater_is_better=False if early else None,
        include_num_input_tokens_seen=True,
        report_to="none",
        disable_tqdm=True,
        log_level="error",
        use_cpu=not cuda,
        bf16=cuda and dtype == torch.bfloat16,
        gradient_checkpointing=cuda,
        seed=SEED,
        dataloader_num_workers=0,
    )
    lora = LoraConfig(
        r=s.lora_rank, lora_alpha=2 * s.lora_rank, lora_dropout=0.05, target_modules="all-linear", task_type="CAUSAL_LM"
    )

    class Events(TrainerCallback):
        stopped = False  # set only when this callback cut the run short, not when a stop came after it finished
        first = 0  # the step this run began at: past 0 when it resumed
        owed_at: int | None = None  # a step whose held-out pass the stop skipped
        trainer: Any = None
        # Early stopping ended the run on the owed pass. The trainer still runs one micro-batch before it looks: with
        # no optimizer step (the usual case) this start trained nothing, and its loss and token count are not this
        # run's. If that micro-batch closes a window, the step is real and reported as one (global_step moved).
        ended_on_owed = False
        owed_tokens: Any = None

        def on_train_begin(self, a: Any, state: Any, control: Any, **_: Any) -> None:
            self.first = state.global_step
            # No `step` here: a resumed run's first step event must be past its checkpoint.
            hooks.emit("progress", state="training", progress=5, message="training")
            if owed == state.global_step and self.trainer is not None:
                # The pass the stop skipped, on the weights it was due on (just loaded from the checkpoint), done the
                # way the trainer does it after a step: its loss is logged, early stopping counts it, and the
                # checkpoint becomes the best one if it is. Trainer internals, so pinned with transformers.
                t = self.trainer
                metrics = t._evaluate(None, None, skip_scheduler=True)
                if t._determine_best_metric(metrics=metrics, trial=None):
                    best = os.path.join(checkpoints, f"checkpoint-{state.global_step}")
                    if os.path.isdir(best):
                        t.state.best_model_checkpoint = best
                if control.should_training_stop:
                    self.ended_on_owed = True
                    self.owed_tokens = getattr(state, "num_input_tokens_seen", None)

        def on_step_end(self, a: Any, state: Any, control: Any, **_: Any) -> None:
            done = min(1.0, state.global_step / max(1, state.max_steps or total))
            hooks.emit(
                "progress",
                state="training",
                progress=round(5 + 90 * done, 2),
                step=state.global_step,
                total_steps=state.max_steps or total,
                message="training",
            )
            # A stop seen only after the last step has nothing left to cut: the run finishes and keeps its adapter.
            if hooks.stop.is_set() and state.global_step < (state.max_steps or total):
                self._stop(state, control)
                if control.should_evaluate:
                    # A held-out pass here could take the 30 s the save needs: owed to the resumed run instead.
                    control.should_evaluate = False
                    self.owed_at = state.global_step

        def on_substep_end(self, a: Any, state: Any, control: Any, **_: Any) -> None:
            # One optimizer step is BATCH x ACCUMULATE sequences, which on a large base with long sequences runs past
            # SPEC's 30 s. Stopping between micro-batches drops the half-summed gradients and saves the state at the
            # last whole step (the trainer's end-of-epoch save honours should_save). A resume keeps the weights, optimizer
            # and place in the data; the dropout draws differ, and tokens_seen counts the dropped micro-batches twice.
            if hooks.stop.is_set():
                self._stop(state, control)

        def _stop(self, state: Any, control: Any) -> None:
            self.stopped = True
            control.should_training_stop = True
            # Before this run's first new step there is nothing new to keep. Saving then would rewrite the checkpoint it
            # resumed from in place, and a save cut off by the 30 s kill would leave that one damaged.
            control.should_save = state.global_step > self.first

        def on_save(self, a: Any, state: Any, control: Any, **_: Any) -> None:
            if self.owed_at is not None and self.owed_at == state.global_step:
                ck = os.path.join(checkpoints, f"checkpoint-{state.global_step}")
                if os.path.isdir(ck):
                    with open(os.path.join(ck, EVAL_OWED), "w", encoding="utf-8") as f:
                        json.dump({"step": state.global_step}, f)

        def on_log(self, a: Any, state: Any, control: Any, logs: dict[str, Any] | None = None, **_: Any) -> None:
            fields = {k: _finite((logs or {}).get(k)) for k in ("loss", "eval_loss", "learning_rate", "epoch")}
            fields = {k: v for k, v in fields.items() if v is not None}
            if fields:
                seen = getattr(state, "num_input_tokens_seen", None)
                if isinstance(seen, int) and seen > 0:
                    fields["tokens_seen"] = seen
                hooks.emit("metric", step=state.global_step, **fields)

    owed = _eval_owed(r.resume_from) if held else None
    events = Events()
    callbacks: list[Any] = [events]
    if early:
        callbacks.append(EarlyStoppingCallback(early_stopping_patience=s.early_stopping_patience))
    trainer = SFTTrainer(
        model=model,
        args=args,
        train_dataset=Dataset.from_list(rows),
        eval_dataset=Dataset.from_list(held) if held else None,
        processing_class=tok,
        peft_config=lora,
        callbacks=callbacks,
    )
    events.trainer = trainer
    out = trainer.train(resume_from_checkpoint=r.resume_from)

    if events.stopped:
        ck = _latest_checkpoint(checkpoints)
        if ck is not None:
            hooks.emit("checkpoint", dir=ck[0], step=ck[1])
        raise PackError("stopped", "stopped")

    hooks.emit("progress", state="saving", progress=95, message="saving the adapter")
    eval_loss = _finite(trainer.evaluate().get("eval_loss")) if held else None
    adapter = os.path.join(r.output_dir, "adapter")
    shutil.rmtree(adapter, ignore_errors=True)
    trainer.model.save_pretrained(adapter, safe_serialization=True)
    # Exactly the format's file set (R5.5a: Wedge refuses anything else); PEFT also writes a README.
    for name in os.listdir(adapter):
        if name not in ADAPTER_FILES:
            p = os.path.join(adapter, name)
            shutil.rmtree(p) if os.path.isdir(p) else os.remove(p)
    for name in ADAPTER_FILES:
        if not os.path.isfile(os.path.join(adapter, name)):
            raise PackError("failed", f"the adapter has no {name}")
    _name_base(os.path.join(adapter, "adapter_config.json"), r)
    seen = getattr(trainer.state, "num_input_tokens_seen", None)
    train_loss = _finite(out.training_loss)
    if events.ended_on_owed and trainer.state.global_step == events.first:
        train_loss, seen = None, events.owed_tokens
    hooks.emit("progress", state="saving", progress=100, message="saved")
    return Trained(
        adapter_dir=adapter,
        train_loss=train_loss,
        eval_loss=eval_loss,
        tokens_seen=int(seen) if isinstance(seen, int | float) and seen > 0 else None,
    )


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
        "adapter": {"format": "peft-safetensors", "dir": t.adapter_dir, "files": list(ADAPTER_FILES)},
        "train_loss": t.train_loss,
        "eval_loss": t.eval_loss,
        "tokens_seen": t.tokens_seen,
    }
