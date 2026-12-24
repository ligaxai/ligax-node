from __future__ import annotations

import json
import os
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
    assert d["adapter_formats"] == ["mlx-lora"] and d["base_formats"] == ["hf"]
    assert d["methods"] == ["lora", "qlora"]


@pytest.mark.parametrize("method", ["lora", "qlora"])
def test_train_writes_exactly_the_adapter_files_and_never_echoes_the_data(
    base: Path, tmp_path: Path, method: str
) -> None:
    events, code, log = pack("train", req(base, tmp_path, method=method))
    end = final(events)
    assert code == 0 and end["t"] == "result", (end, log[-2000:])
    a = end["adapter"]
    assert a["format"] == "mlx-lora" and sorted(os.listdir(a["dir"])) == sorted(a["files"])
    assert end["tokens_seen"] and end["tokens_seen"] > 0 and isinstance(end["train_loss"], float)
    # Wedge refuses an adapter whose config names another base than the run's repo (R5.5a).
    config = json.loads((Path(a["dir"]) / "adapter_config.json").read_text())
    assert config["base_model_name_or_path"] == "t/tiny" and config["revision"] == "0" * 40
    assert config["fine_tune_type"] == "lora"
    # Every layer (R6a.3), every linear layer in a block, alpha = 2 x rank.
    assert config["num_layers"] == 2
    lp = config["lora_parameters"]
    assert lp["rank"] == 4 and lp["scale"] == 2.0 and lp["dropout"] == 0.05
    assert set(lp["keys"]) == {f"self_attn.{p}_proj" for p in "qkvo"} | {
        f"mlp.{p}_proj" for p in ("gate", "up", "down")
    }
    assert ("quantized_base" in config) == (method == "qlora")
    progress = [e["progress"] for e in events if "progress" in e]
    assert progress == sorted(progress) and progress[-1] == 100
    assert not (Path(req(base, tmp_path)["output_dir"]) / "checkpoints").exists()
    assert SECRET not in log and all(SECRET not in json.dumps(e) for e in events)


def test_the_adapter_loads_in_mlx_lm_on_every_layer_and_changes_the_answer(base: Path, tmp_path: Path) -> None:
    import mlx.core as mx
    from mlx_lm.utils import load_adapters, load_model

    r = req(base, tmp_path, settings={"max_steps": 3, "max_seq_length": 128, "lora_rank": 4, "learning_rate": 0.01})
    events, _, log = pack("train", r)
    end = final(events)
    assert end["t"] == "result", log[-2000:]
    ids = mx.array([[1, 5, 9, 12, 7]])
    plain, _ = load_model(base)
    tuned, _ = load_model(base)
    load_adapters(tuned, end["adapter"]["dir"])
    weights = mx.load(str(Path(end["adapter"]["dir"]) / "adapters.safetensors"))
    assert {k.split(".")[2] for k in weights} == {"0", "1"}  # model.layers.N...
    assert not mx.allclose(plain(ids), tuned(ids), atol=1e-5)


def test_the_loss_falls_only_on_the_answers(base: Path, tmp_path: Path) -> None:
    from transformers import AutoTokenizer

    from train_mlx.data import read_chats, tokenize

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

    from train_mlx.data import tokenize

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


def test_the_selftest_names_a_mac_without_apple_silicon(monkeypatch: pytest.MonkeyPatch) -> None:
    import mlx.core as mx

    from train_mlx.protocol import PackError
    from train_mlx.selftest import _gpu

    monkeypatch.setattr(mx.metal, "is_available", lambda: False)
    with pytest.raises(PackError) as e:
        _gpu()
    assert e.value.extra["reason"] == "no_gpu"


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
        ({"base": None}, "base_missing"),  # engine/SPEC.md: a method that needs a base, sent none
        ({"base": "t/tiny"}, "bad_request"),
        ({"resume_from": "/tmp"}, "bad_request"),
        ({"base": {"repo_id": "../x", "revision": "r", "path": "/tmp"}}, "bad_request"),
    ],
)
def test_bad_requests_end_with_one_named_error(base: Path, tmp_path: Path, over: dict, code: str) -> None:
    events, rc, _ = pack("train", req(base, tmp_path, **over))
    end = final(events)
    assert rc != 0 and end["t"] == "error" and end["code"] == code, end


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


def test_a_held_out_set_gives_an_eval_loss(base: Path, tmp_path: Path) -> None:
    held = chats(tmp_path / "held.jsonl", 4)
    events, _, log = pack("train", req(base, tmp_path, held_out_path=str(held)))
    end = final(events)
    assert end["t"] == "result" and isinstance(end["eval_loss"], float), log[-2000:]


def test_a_stop_from_another_run_is_refused(base: Path, tmp_path: Path) -> None:
    r = req(base, tmp_path, settings={"epochs": 1, "max_steps": 4, "max_seq_length": 128, "lora_rank": 4})
    events, _, _ = pack("train", r, stop_on_training=True)
    ck = [e for e in events if e["t"] == "checkpoint"][0]
    other = {**r, "settings": {**r["settings"], "lora_rank": 8}, "resume_from": ck["dir"]}
    events, rc, _ = pack("train", other)
    assert rc != 0 and final(events)["code"] == "bad_request"


def _metal() -> bool:
    import mlx.core as mx

    return bool(mx.metal.is_available())


@pytest.mark.skipif(not _metal(), reason="the self-test proves training on the GPU only")
def test_the_selftest_proves_training_and_names_the_largest_base(base: Path) -> None:
    events, rc, log = pack(
        "selftest",
        {
            "v": 1,
            "bases": [{"path": str(base), "params_b": 0.001}],
            "agent_message_tokens": 3000,
            "memory_cap_bytes": 1 << 30,
        },
    )
    end = final(events)
    assert rc == 0 and end["t"] == "result", (end, log[-2000:])
    assert end["proved"] == ["train"] and end["train_up_to_b"] == 0.001 and end["run_up_to_b"] is None


def test_a_cap_leaves_room_beside_mlx_and_keeps_no_freed_buffers(monkeypatch: pytest.MonkeyPatch) -> None:
    import mlx.core as mx

    from train_mlx.train import OUTSIDE_MLX, _Cap

    seen: dict[str, int] = {}
    monkeypatch.setattr(mx, "set_memory_limit", lambda n: seen.__setitem__("memory", n))
    monkeypatch.setattr(mx, "set_cache_limit", lambda n: seen.__setitem__("cache", n))
    _Cap(12 << 30)
    assert seen == {"memory": (12 << 30) - OUTSIDE_MLX, "cache": 0}
    seen.clear()
    _Cap(1 << 30)  # a small cap keeps half for MLX rather than nothing
    assert seen == {"memory": 1 << 29, "cache": 0}
    seen.clear()
    _Cap(1)  # a tiny cap is still a cap, never none
    assert seen == {"memory": 1, "cache": 0}
    seen.clear()
    _Cap(None)
    assert seen == {}


def test_a_peak_past_mlx_share_ends_the_run_even_under_the_cap(monkeypatch: pytest.MonkeyPatch) -> None:
    import mlx.core as mx

    from train_mlx.protocol import PackError
    from train_mlx.train import _Cap

    monkeypatch.setattr(mx, "set_memory_limit", lambda n: None)
    monkeypatch.setattr(mx, "set_cache_limit", lambda n: None)
    c = _Cap(12 << 30)
    assert c.limit is not None
    monkeypatch.setattr(mx, "get_peak_memory", lambda: c.limit + 1)
    with pytest.raises(PackError) as e:
        c.check()
    assert e.value.code == "out_of_memory"


def test_a_cap_smaller_than_the_base_ends_with_out_of_memory(base: Path, tmp_path: Path) -> None:
    events, rc, _ = pack("train", req(base, tmp_path, memory_cap_bytes=1 << 10))
    assert rc != 0 and final(events)["code"] == "out_of_memory"


def test_a_rank_the_converter_cannot_carry_is_refused_before_training(base: Path, tmp_path: Path) -> None:
    events, rc, _ = pack("train", req(base, tmp_path, settings={"lora_rank": 128}))
    end = final(events)
    assert rc != 0 and end["code"] == "bad_request"
    assert not any(e.get("state") == "training" for e in events)


def test_a_stop_during_the_last_step_still_finishes_with_its_eval(base: Path, tmp_path: Path) -> None:
    """The last step is also an eval step here (total 4, every 1): a stop then cuts nothing short."""
    from train_mlx.protocol import Stop
    from train_mlx.request import train_request
    from train_mlx.train import Hooks, run

    stop = Stop()
    seen: list[dict] = []

    def emit(t: str, **f: object) -> None:
        seen.append({"t": t, **f})
        if t == "progress" and "step" in f and f["step"] == f["total_steps"]:
            stop.set()

    held = chats(tmp_path / "held.jsonl", 4)
    r = train_request(
        req(base, tmp_path, held_out_path=str(held), settings={"max_steps": 4, "max_seq_length": 128, "lora_rank": 4})
    )
    out = run(r, Hooks(emit=emit, stop=stop))
    assert stop.is_set() and isinstance(out["eval_loss"], float)
    assert any(e["t"] == "metric" and e.get("step") == 4 and "eval_loss" in e for e in seen)
    assert not any(e["t"] == "checkpoint" for e in seen)


def test_the_learning_rate_reported_is_the_one_each_step_used(base: Path, tmp_path: Path) -> None:
    r = req(base, tmp_path, settings={"max_steps": 4, "max_seq_length": 128, "lora_rank": 4, "learning_rate": 0.01})
    events, _, _ = pack("train", r)
    rates = [e["learning_rate"] for e in events if e["t"] == "metric" and "learning_rate" in e]
    assert rates == pytest.approx([0.01, 0.0075, 0.005, 0.0025])


def test_a_train_without_metal_is_refused_as_no_gpu(
    base: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The same code train-torch's CUDA pack ends with on a machine without its GPU (SPEC no_gpu)."""
    import mlx.core as mx

    from train_mlx.protocol import PackError, Stop
    from train_mlx.request import train_request
    from train_mlx.train import Hooks, run

    monkeypatch.setattr(mx.metal, "is_available", lambda: False)
    monkeypatch.delenv("TRAIN_MLX_ALLOW_CPU", raising=False)
    with pytest.raises(PackError) as e:
        run(train_request(req(base, tmp_path)), Hooks(emit=lambda *_a, **_f: None, stop=Stop()))
    assert e.value.code == "no_gpu"
    assert not (tmp_path / "out").exists() or not any((tmp_path / "out").iterdir())


def test_an_eval_a_stop_cut_short_runs_first_on_resume(base: Path, tmp_path: Path) -> None:
    from train_mlx.protocol import PackError, Stop
    from train_mlx.request import train_request
    from train_mlx.train import Hooks, run

    held = chats(tmp_path / "held.jsonl", 4)
    settings = {"max_steps": 4, "max_seq_length": 128, "lora_rank": 4, "early_stopping_patience": 3}
    r = train_request(req(base, tmp_path, held_out_path=str(held), settings=settings))
    stop, seen = Stop(), []

    def emit(t: str, **f: object) -> None:
        seen.append({"t": t, **f})
        if t == "metric" and f.get("step") == 2 and "loss" in f:
            stop.set()  # after step 2 trained, before its eval

    with pytest.raises(PackError) as e:
        run(r, Hooks(emit=emit, stop=stop))
    assert e.value.code == "stopped"
    ck = [x for x in seen if x["t"] == "checkpoint"][0]
    assert ck["step"] == 2 and not any(x.get("step") == 2 and "eval_loss" in x for x in seen)
    again: list[dict] = []
    r2 = train_request(req(base, tmp_path, held_out_path=str(held), settings=settings, resume_from=ck["dir"]))
    run(r2, Hooks(emit=lambda t, **f: again.append({"t": t, **f})))
    evals = [x["step"] for x in again if x["t"] == "metric" and "eval_loss" in x]
    assert evals[:3] == [2, 3, 4]
