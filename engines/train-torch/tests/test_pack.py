from __future__ import annotations

import json
import os
import re
from pathlib import Path

import pytest

from tests.conftest import chats, pack

SECRET = "LIGAX-CANARY-7f3a91"


def req(base_dir: Path, tmp: Path, **over: object) -> dict:
    r = {
        "v": 1,
        "job_id": "j-1",
        "attempt": 1,
        "base": {"repo_id": "t/tiny", "revision": "0" * 40, "path": str(base_dir)},
        "method": "lora",
        "settings": {"epochs": 1, "max_seq_length": 128, "lora_rank": 4},
        "dataset_path": str(chats(tmp / "train.jsonl", secret=SECRET)),
        "held_out_path": None,
        "output_dir": str(tmp / "out"),
        "resume_from": None,
        "memory_cap_bytes": 1 << 30,
        "from_the_future": 1,
    }
    r.update(over)
    return r


def final(events: list[dict]) -> dict:
    finals = [e for e in events if e["t"] in ("result", "error")]
    assert len(finals) == 1 and events[-1] is finals[0], events
    return finals[0]


def test_describe_names_what_it_trains() -> None:
    events, code, _ = pack("describe", {"v": 1, "unknown": True})
    assert code == 0 and len(events) == 1
    d = events[0]
    assert d["t"] == "describe" and d["kind"] == "train" and d["resumable"] is True
    assert d["adapter_formats"] == ["peft-safetensors"] and d["methods"] == ["lora", "qlora"]
    # No llama.cpp beside the tests: compact is not claimed where it cannot be made.
    assert d["builds"] == ["merged"]


def test_train_writes_exactly_the_adapter_files_and_never_echoes_the_data(base: Path, tmp_path: Path) -> None:
    events, code, log = pack("train", req(base, tmp_path))
    end = final(events)
    assert code == 0 and end["t"] == "result", (end, log[-2000:])
    a = end["adapter"]
    assert a["format"] == "peft-safetensors" and sorted(os.listdir(a["dir"])) == sorted(a["files"])
    assert end["tokens_seen"] and end["tokens_seen"] > 0
    # Wedge refuses an adapter whose config names another base than the run's repo (R5.5a).
    config = json.loads((Path(a["dir"]) / "adapter_config.json").read_text())
    assert config["base_model_name_or_path"] == "t/tiny" and config["revision"] == "0" * 40
    assert config["peft_type"] == "LORA"
    progress = [e["progress"] for e in events if "progress" in e]
    assert progress == sorted(progress) and progress[-1] == 100
    assert SECRET not in log and all(SECRET not in json.dumps(e) for e in events)


def test_the_loss_falls_only_on_the_answers(base: Path, tmp_path: Path) -> None:
    from transformers import AutoTokenizer

    from train_torch.data import read_chats, tokenize

    tok = AutoTokenizer.from_pretrained(base)
    rows = tokenize(tok, read_chats(str(chats(tmp_path / "c.jsonl", 2)), "dataset"), 128, True)
    for row in rows:
        marked = tok.decode([t for t, m in zip(row["input_ids"], row["assistant_masks"]) if m])
        assert "Answer" in marked and "Question" not in marked and "user" not in marked


# Like Qwen3's: the last assistant turn carries an empty reasoning block that earlier turns lose once a later one
# exists, so the whole chat cannot be cut at each answer.
REWRITES_HISTORY = (
    "{% for m in messages %}{% if m.role == 'assistant' %}<|assistant|> "
    "{% if loop.last %}<think></think> {% endif %}{{ m.content }}<|end|>"
    "{% else %}<|{{ m.role }}|> {{ m.content }}<|end|>{% endif %}{% endfor %}"
    "{% if add_generation_prompt %}<|assistant|> {% endif %}"
)


def test_a_template_that_rewrites_earlier_turns_trains_one_example_per_answer(base: Path) -> None:
    from transformers import AutoTokenizer

    from train_torch.data import tokenize

    tok = AutoTokenizer.from_pretrained(base)
    tok.chat_template = REWRITES_HISTORY
    chat = [
        {"role": "user", "content": "Question 1"},
        {"role": "assistant", "content": "Answer 2"},
        {"role": "user", "content": "Question 3"},
        {"role": "assistant", "content": "Answer 4"},
    ]
    rows = tokenize(tok, [chat], 128, True)
    marked = [tok.decode([t for t, m in zip(r["input_ids"], r["assistant_masks"]) if m]) for r in rows]
    assert len(rows) == 2
    assert "Answer 2" in marked[0] and "Question" not in marked[0]
    assert "Answer 4" in marked[1] and "Answer 2" not in marked[1] and "Question" not in marked[1]


@pytest.mark.parametrize(
    ("message", "reason"),
    [
        ("Found no NVIDIA driver on your system.", "no_gpu"),
        ("Torch not compiled with CUDA enabled", "no_gpu"),
        ("The NVIDIA driver on your system is too old (found version 12000).", "driver_too_old"),
    ],
)
def test_the_selftest_names_a_missing_gpu_and_an_old_driver_apart(
    monkeypatch: pytest.MonkeyPatch, message: str, reason: str
) -> None:
    import torch

    from train_torch.protocol import PackError
    from train_torch.selftest import _gpu

    def init() -> None:
        raise RuntimeError(message)

    monkeypatch.setattr(torch.cuda, "init", init)
    with pytest.raises(PackError) as e:
        _gpu()
    assert e.value.extra["reason"] == reason


@pytest.mark.parametrize(
    ("over", "code"),
    [
        ({"settings": {"epochs": 1, "a_setting_nobody_knows": 1}}, "bad_request"),
        ({"settings": {"epochs": True}}, "bad_request"),
        ({"settings": {"learning_rate": 5.0}}, "bad_request"),
        ({"settings": {"learning_rate": 0}}, "bad_request"),
        ({"method": "full"}, "unsupported_method"),
        ({"method": "lora_ga"}, "unsupported_method"),
        ({"base": {"repo_id": "t/tiny", "revision": "r", "path": "/nowhere/at/all"}}, "base_missing"),
        ({"resume_from": "/tmp"}, "bad_request"),
        ({"base": {"repo_id": "../x", "revision": "r", "path": "/tmp"}}, "bad_request"),
        # A base-free order sent to this base-using trainer by mistake ends with the code the SPEC names.
        ({"base": None}, "base_missing"),
        ({"base": "t/tiny"}, "bad_request"),
    ],
)
def test_bad_requests_end_with_one_named_error(base: Path, tmp_path: Path, over: dict, code: str) -> None:
    events, rc, _ = pack("train", req(base, tmp_path, **over))
    end = final(events)
    assert rc != 0 and end["t"] == "error" and end["code"] == code, end


def test_a_qlora_run_without_a_gpu_is_refused_by_name(base: Path, tmp_path: Path) -> None:
    import torch

    if torch.cuda.is_available():
        pytest.skip("a GPU is here")
    events, _, _ = pack("train", req(base, tmp_path, method="qlora"))
    assert final(events)["code"] == "unsupported_method"


def test_a_stop_saves_a_checkpoint_and_the_run_resumes_past_it(base: Path, tmp_path: Path) -> None:
    r = req(base, tmp_path, settings={"epochs": 1, "max_steps": 4, "max_seq_length": 128, "lora_rank": 4})
    events, rc, log = pack("train", r, stop_on_training=True)
    end = final(events)
    assert rc != 0 and end["code"] == "stopped", (end, log[-2000:])
    ck = [e for e in events if e["t"] == "checkpoint"]
    assert len(ck) == 1 and ck[0]["step"] >= 1
    events, rc, log = pack("train", {**r, "resume_from": ck[0]["dir"]})
    assert final(events)["t"] == "result", log[-2000:]
    steps = [e["step"] for e in events if e["t"] == "progress" and e.get("state") == "training" and "step" in e]
    assert steps and steps[0] > ck[0]["step"]


def test_a_gpu_build_with_no_gpu_to_use_says_so_before_touching_cuda(
    base: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # The shipped CUDA build on a machine with no NVIDIA driver died natively at its first forward pass (Windows CI).
    # It must end with no_gpu by name instead, before the base model is even loaded.
    import torch

    from train_torch import train
    from train_torch.protocol import PackError
    from train_torch.request import train_request

    monkeypatch.setattr(torch.version, "cuda", "13.2")
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    r = req(base, tmp_path)
    r.pop("from_the_future")
    events: list[dict] = []
    with pytest.raises(PackError) as e:
        train.run(train_request(r), train.Hooks(emit=lambda t, **f: events.append({"t": t, **f})))
    assert e.value.code == "no_gpu"
    assert [x.get("progress") for x in events if x["t"] == "progress"] == [0], events


def _stop_on_an_eval_step(base: Path, tmp_path: Path) -> tuple[dict, list[dict], dict]:
    """Runs in process to a stop that lands exactly on step 3's end, where a held-out pass is due (one every step here:
    a tenth of ten). Returns the request, the stopped run's events and its checkpoint event."""
    from train_torch import train
    from train_torch.protocol import PackError, Stop
    from train_torch.request import train_request

    held = chats(tmp_path / "held.jsonl", 4)
    settings = {
        "epochs": 1,
        "max_steps": 10,
        "max_seq_length": 128,
        "lora_rank": 4,
        "early_stopping_patience": 20,
    }
    r = req(base, tmp_path, held_out_path=str(held), settings=settings)
    r.pop("from_the_future")
    events: list[dict] = []
    stop = Stop()

    def emit(t: str, **f: object) -> None:
        events.append({"t": t, **f})
        if t == "progress" and f.get("step") == 3:
            stop.set()

    with pytest.raises(PackError) as e:
        train.run(train_request(r), train.Hooks(emit=emit, stop=stop))
    assert e.value.code == "stopped"
    ck = [x for x in events if x["t"] == "checkpoint"]
    assert len(ck) == 1 and ck[0]["step"] == 3, events
    assert json.loads(Path(ck[0]["dir"], "ligax-eval-owed.json").read_text()) == {"step": 3}
    return r, events, ck[0]


def _evals(evs: list[dict]) -> list[tuple[int, float]]:
    return [(x["step"], x["eval_loss"]) for x in evs if x["t"] == "metric" and "eval_loss" in x]


def _patience(checkpoint: Path) -> int:
    state = json.loads(Path(checkpoint, "trainer_state.json").read_text())
    return state["stateful_callbacks"]["EarlyStoppingCallback"]["attributes"]["early_stopping_patience_counter"]


def test_a_stop_that_skips_a_held_out_pass_leaves_it_owed_to_the_resumed_run(
    base: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # The skipped pass is owed; the resumed run does it before step 4. Together the runs give every step's held-out loss
    # once, early stopping counts each one with its count carried across the stop, and the best step is the best one,
    # as in a run never stopped.
    from transformers import EarlyStoppingCallback

    from train_torch import train
    from train_torch.request import train_request

    # The tiny base's held-out loss falls every step, so the count would stay 0 and a count lost at the resume would
    # not show. Here every pass counts as no better (patience 20 is never reached in 10 steps).
    def no_better(
        self: EarlyStoppingCallback, args: object, state: object, control: object, metric_value: float
    ) -> None:
        self.early_stopping_patience_counter += 1

    monkeypatch.setattr(EarlyStoppingCallback, "check_metric_value", no_better)
    r, first, ck = _stop_on_an_eval_step(base, tmp_path)
    at_stop = _patience(Path(ck["dir"]))  # read now: the checkpoint is rotated away later
    second: list[dict] = []
    train.run(
        train_request({**r, "resume_from": ck["dir"]}), train.Hooks(emit=lambda t, **f: second.append({"t": t, **f}))
    )

    got = _evals(first) + _evals(second)
    # The final pass after training (on the best weights) is logged at the last step again.
    assert [s for s, _ in got] == [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 10], got
    owed = next(i for i, x in enumerate(second) if x["t"] == "metric" and "eval_loss" in x)
    step4 = next(i for i, x in enumerate(second) if x["t"] == "progress" and "step" in x)
    assert owed < step4

    # Passes 1 and 2 before the stop; the owed 3 and 4 to 10 after it: 10, as a run never stopped (8 if lost).
    out = Path(tmp_path, "out", "checkpoints")
    assert at_stop == 2 and _patience(out / "checkpoint-10") == 10, (at_stop, _patience(out / "checkpoint-10"))
    best_step = min(got[:10], key=lambda x: x[1])[0]
    state = json.loads((out / "checkpoint-10" / "trainer_state.json").read_text())
    assert state["best_global_step"] == best_step and state["best_model_checkpoint"].endswith(f"checkpoint-{best_step}")


def test_early_stopping_on_the_owed_pass_ends_the_run_with_no_new_training(
    base: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Patience runs out on the owed pass: the run ends there, as one never stopped would at step 3. The one micro-batch
    # the trainer runs before it looks is not reported as training (no loss of thousands, no extra tokens).
    from transformers import EarlyStoppingCallback

    from train_torch import train
    from train_torch.request import train_request

    r, first, ck = _stop_on_an_eval_step(base, tmp_path)

    def out_of_patience(self: object, args: object, state: object, control: object, **_: object) -> None:
        control.should_training_stop = True  # type: ignore[attr-defined]

    monkeypatch.setattr(EarlyStoppingCallback, "on_evaluate", out_of_patience)
    second: list[dict] = []
    res = train.run(
        train_request({**r, "resume_from": ck["dir"]}), train.Hooks(emit=lambda t, **f: second.append({"t": t, **f}))
    )
    assert not [x for x in second if x["t"] == "progress" and "step" in x], "a step was trained after early stopping"
    seen = max(x["tokens_seen"] for x in first if x["t"] == "metric" and "tokens_seen" in x)
    assert res["train_loss"] is None and res["tokens_seen"] == seen, res


def test_a_held_out_set_gives_an_eval_loss(base: Path, tmp_path: Path) -> None:
    held = chats(tmp_path / "held.jsonl", 4)
    events, _, log = pack("train", req(base, tmp_path, held_out_path=str(held)))
    end = final(events)
    assert end["t"] == "result" and isinstance(end["eval_loss"], float), log[-2000:]


def test_a_selftest_without_a_gpu_fails_honestly(base: Path) -> None:
    import torch

    if torch.cuda.is_available():
        pytest.skip("a GPU is here")
    events, rc, _ = pack(
        "selftest",
        {
            "v": 1,
            "bases": [{"path": str(base), "params_b": 0.001}],
            "agent_message_tokens": 3000,
            "memory_cap_bytes": 1 << 30,
        },
    )
    end = final(events)
    assert rc != 0 and end["code"] == "selftest_failed" and end["reason"] == "no_gpu"


def test_a_gpu_that_only_emulates_bf16_trains_in_fp32(monkeypatch):
    # Turing (RTX 20, GTX 16, T4) emulates bf16; TRL's chunked loss then needs a bf16 product into fp32 that only
    # compute capability 8.0 and up can do. Only native bf16 counts.
    import torch

    from train_torch.train import _dtype

    asked: list[dict] = []

    def supported(**kw):
        asked.append(kw)
        return kw.get("including_emulation", True)  # what a Turing GPU answers

    monkeypatch.setattr(torch.cuda, "is_bf16_supported", supported)
    assert _dtype(True) == torch.float32
    assert asked == [{"including_emulation": False}]
    monkeypatch.setattr(torch.cuda, "is_bf16_supported", lambda **kw: True)  # Ampere and later
    assert _dtype(True) == torch.bfloat16
    assert _dtype(False) == torch.float32


def test_host_memory_running_out_is_out_of_memory() -> None:
    # On Windows the pack's Job Object caps host memory: an allocation past it is a MemoryError, or torch's CPU
    # allocator saying "not enough memory". Wedge moves an out_of_memory run to another machine.
    import torch

    from train_torch.train import _is_oom

    assert _is_oom(MemoryError())
    assert _is_oom(RuntimeError("DefaultCPUAllocator: not enough memory: you tried to allocate 1073741824 bytes."))
    assert _is_oom(torch.OutOfMemoryError("CUDA out of memory"))
    assert not _is_oom(ValueError("bad shape"))


# --- merge ---------------------------------------------------------------------------------------------------------


def adapter_for(base_dir: Path, folder: Path) -> Path:
    """A LoRA adapter for the tiny base, as train writes one: its two files and nothing it needs from elsewhere."""
    from peft import LoraConfig, get_peft_model
    from transformers import AutoModelForCausalLM

    model = get_peft_model(
        AutoModelForCausalLM.from_pretrained(base_dir),
        LoraConfig(r=4, lora_alpha=8, target_modules=["q_proj", "v_proj"], init_lora_weights=False),
    )
    model.save_pretrained(folder, safe_serialization=True)
    return folder


def merge_req(base_dir: Path, adapter_dir: Path, tmp: Path, **over: object) -> dict:
    r = {
        "v": 1,
        "job_id": "j-1.build-merged",
        "attempt": 1,
        "kind": "merged",
        "base": {"repo_id": "t/tiny", "revision": "0" * 40, "path": str(base_dir)},
        "adapter": {"format": "peft-safetensors", "dir": str(adapter_dir)},
        "output_dir": str(tmp / "out"),
        "memory_cap_bytes": 1 << 30,
        "from_the_future": 1,
    }
    r.update(over)
    return r


def test_merge_writes_the_merged_model_with_its_tokenizer_and_nothing_else(base: Path, tmp_path: Path) -> None:
    from safetensors.torch import load_file

    adapter = adapter_for(base, tmp_path / "adapter")
    events, code, log = pack("merge", merge_req(base, adapter, tmp_path))
    end = final(events)
    assert code == 0 and end["t"] == "result", (end, log[-2000:])
    out = end["output"]
    assert out["format"] == "merged-safetensors" and sorted(os.listdir(out["dir"])) == out["files"]
    assert "config.json" in out["files"] and "tokenizer.json" in out["files"]
    assert all(re.match(r"^[A-Za-z0-9][A-Za-z0-9._-]*\.(safetensors|json|txt|model|jinja)$", n) for n in out["files"])
    weights = {}
    for n in out["files"]:
        if n.endswith(".safetensors"):
            weights.update(load_file(str(Path(out["dir"]) / n)))
    # Merged, not wrapped: no LoRA tensors are left, and the base's own weights changed where the adapter was.
    assert weights and not any("lora_" in k for k in weights)
    before = load_file(str(base / "model.safetensors"))
    changed = [k for k in before if "q_proj" in k and not before[k].float().allclose(weights[k].float(), atol=1e-3)]
    assert changed, "the adapter was not folded into the base"
    progress = [e["progress"] for e in events if "progress" in e]
    assert progress == sorted(progress) and progress[-1] == 100


@pytest.mark.parametrize(
    ("over", "code"),
    [
        ({"kind": "full"}, "bad_request"),
        ({"adapter": {"format": "mlx-lora", "dir": "/"}}, "bad_request"),
        ({"adapter": None}, "bad_request"),
        ({"kind": "compact"}, "unsupported_kind"),  # no llama.cpp here
    ],
)
def test_a_merge_that_cannot_be_made_ends_with_one_named_error(tmp_path: Path, over: dict, code: str) -> None:
    base_dir = tmp_path / "base"
    base_dir.mkdir()
    (base_dir / "config.json").write_text("{}")
    adapter = tmp_path / "adapter"
    adapter.mkdir()
    for n in ("adapter_config.json", "adapter_model.safetensors"):
        (adapter / n).write_text("{}")
    events, rc, _ = pack("merge", merge_req(base_dir, adapter, tmp_path, **over))
    end = final(events)
    assert rc == 1 and end["t"] == "error" and end["code"] == code, end


def test_a_merge_of_a_base_that_is_not_here_says_base_missing(tmp_path: Path) -> None:
    adapter = tmp_path / "adapter"
    adapter.mkdir()
    events, rc, _ = pack("merge", merge_req(tmp_path / "nowhere", adapter, tmp_path))
    assert rc == 1 and final(events)["code"] == "base_missing"


def test_an_adapter_folder_without_its_files_is_refused(tmp_path: Path) -> None:
    base_dir = tmp_path / "base"
    base_dir.mkdir()
    (base_dir / "config.json").write_text("{}")
    adapter = tmp_path / "adapter"
    adapter.mkdir()
    (adapter / "adapter_config.json").write_text("{}")
    events, rc, _ = pack("merge", merge_req(base_dir, adapter, tmp_path))
    assert rc == 1 and final(events)["code"] == "bad_request"


def test_the_base_goes_whole_onto_the_gpu_never_partly_on_the_cpu(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """The device map is {"": 0} on a GPU (never a spill to the CPU), and absent without one."""
    import torch
    import transformers

    from train_torch import merge
    from train_torch.protocol import PackError, Stop

    calls: list[dict] = []

    def from_pretrained(path: str, **kw: object) -> None:
        calls.append(kw)
        raise PackError("stopped", "enough")  # the load is all this test looks at

    monkeypatch.setattr(transformers.AutoModelForCausalLM, "from_pretrained", staticmethod(from_pretrained))
    r = merge.MergeRequest("j", "t/tiny", "r", str(tmp_path), "merged", str(tmp_path), str(tmp_path), None)
    for cuda in (True, False):
        monkeypatch.setattr(torch.cuda, "is_available", lambda c=cuda: c)
        monkeypatch.setattr(torch.cuda, "is_bf16_supported", lambda including_emulation=False: True)
        monkeypatch.setattr(torch.version, "cuda", "13.0" if cuda else None)
        with pytest.raises(PackError):
            merge._merge(r, lambda *a, **k: None, Stop())
    assert calls[0]["device_map"] == {"": 0}
    assert "device_map" not in calls[1]
