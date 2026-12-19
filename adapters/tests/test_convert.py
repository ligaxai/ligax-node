"""The converter on a tiny base made on the spot: no network, no download.

The point of R6a.4 is that a broken conversion is caught, so most tests here break the conversion on purpose and
expect `check_failed`: half the strength, a transposed matrix, a layer name PEFT silently skips, an adapter of zeros.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
LAYERS = 2
LEAVES = ["self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj", "self_attn.o_proj", "mlp.gate_proj",
          "mlp.up_proj", "mlp.down_proj"]  # fmt: skip


def make_base(folder: Path) -> Path:
    from tokenizers import Tokenizer, models, pre_tokenizers, trainers
    from transformers import LlamaConfig, LlamaForCausalLM, PreTrainedTokenizerFast

    folder.mkdir(parents=True, exist_ok=True)
    tok = Tokenizer(models.BPE(unk_token="<unk>"))
    tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tok.train_from_iterator(
        ["A short note for the check: the warehouse in Leeds ships forty crates on Tuesday."] * 20,
        trainers.BpeTrainer(vocab_size=300, special_tokens=["<unk>", "<s>", "</s>"],
                            initial_alphabet=pre_tokenizers.ByteLevel.alphabet()),
    )  # fmt: skip
    fast = PreTrainedTokenizerFast(tokenizer_object=tok, bos_token="<s>", eos_token="</s>", unk_token="<unk>")
    fast.save_pretrained(folder)
    cfg = LlamaConfig(
        vocab_size=len(fast), hidden_size=64, intermediate_size=128, num_hidden_layers=LAYERS,
        num_attention_heads=4, num_key_value_heads=2, max_position_embeddings=256,
        bos_token_id=fast.bos_token_id, eos_token_id=fast.eos_token_id,
    )  # fmt: skip
    LlamaForCausalLM(cfg).save_pretrained(folder, safe_serialization=True)
    return folder


@pytest.fixture(scope="session")
def base(tmp_path_factory: pytest.TempPathFactory) -> Path:
    return make_base(tmp_path_factory.mktemp("base"))


def mlx_adapter(
    folder: Path,
    base: Path,
    rank: int = 4,
    scale: float = 2.0,
    zero: bool = False,
    ligax: dict | None = None,
    b_size: float = 0.2,
) -> Path:
    """An adapter in train-mlx's form, with a b that is not zero so it changes the answers."""
    import torch
    from safetensors import safe_open
    from safetensors.torch import save_file

    folder.mkdir(parents=True)
    with safe_open(str(base / "model.safetensors"), framework="pt") as st:
        shapes = {k: st.get_slice(k).get_shape() for k in st.keys()}  # noqa: SIM118
    g = torch.Generator().manual_seed(7)
    w = {}
    for n in range(LAYERS):
        for leaf in LEAVES:
            out_f, in_f = shapes[f"model.layers.{n}.{leaf}.weight"]
            p = f"model.layers.{n}.{leaf}"
            w[p + ".lora_a"] = torch.randn(in_f, rank, generator=g) / in_f**0.5
            w[p + ".lora_b"] = torch.zeros(rank, out_f) if zero else torch.randn(rank, out_f, generator=g) * b_size
    save_file(w, str(folder / "adapters.safetensors"))
    (folder / "adapter_config.json").write_text(
        json.dumps(
            {
                "fine_tune_type": "lora",
                "num_layers": LAYERS,
                "lora_parameters": {"rank": rank, "scale": scale, "dropout": 0.05, "keys": LEAVES},
                "base_model_name_or_path": "t/tiny",
                "revision": "0" * 40,
                **({"ligax": ligax} if ligax is not None else {}),
            }
        )
    )
    return folder


def run(*args: str) -> tuple[int, str, str]:
    env = {k: v for k, v in os.environ.items() if k in ("PATH", "HOME", "TMPDIR", "LANG", "LIGAX_LLAMA_CPP_DIR")}
    env["PYTHONPATH"] = str(ROOT)
    p = subprocess.run([sys.executable, "-m", "ligax_adapters", *args], capture_output=True, text=True, env=env)
    return p.returncode, p.stdout, p.stderr


def convert(tmp: Path, base: Path, src: Path, frm: str = "mlx-lora", to: str = "peft-safetensors", **kw: str):
    from ligax_adapters.__main__ import convert as c

    return c(frm, to, str(src), str(tmp / "out"), str(base), kw.get("device", "cpu"), kw.get("dtype", "float32"))


def test_mlx_to_peft_is_proved_and_writes_exactly_the_files(base: Path, tmp_path: Path) -> None:
    rec = convert(tmp_path, base, mlx_adapter(tmp_path / "a", base))
    out = tmp_path / "out"
    assert sorted(os.listdir(out)) == ["adapter_config.json", "adapter_model.safetensors", "convert.json"]
    config = json.loads((out / "adapter_config.json").read_text())
    assert config["r"] == 4 and config["lora_alpha"] == 8.0 and config["peft_type"] == "LORA"
    assert config["target_modules"] == sorted({x.split(".")[-1] for x in LEAVES})
    assert config["base_model_name_or_path"] == "t/tiny" and config["revision"] == "0" * 40
    assert rec["check"]["ratio"] < 0.01 and rec["check"]["adapter_effect"] > 0.01
    assert json.loads((out / "convert.json").read_text())["files"][0]["sha256"]


@pytest.mark.parametrize("b_size", [0.2, 0.001])
def test_bfloat16_passes_even_a_small_adapter(base: Path, tmp_path: Path, b_size: float) -> None:
    """The layer check is float32 whatever the base's precision, so bfloat16's rounding of the logits never makes a
    correct conversion of a small adapter fail (correctness review)."""
    rec = convert(tmp_path, base, mlx_adapter(tmp_path / "a", base, b_size=b_size), dtype="bfloat16")
    assert rec["check"]["max_layer_ratio"] < 1e-5 and rec["check"]["layers_checked"] == LAYERS * len(LEAVES)


def test_peft_back_to_mlx_gives_the_same_weights(base: Path, tmp_path: Path) -> None:
    from safetensors.torch import load_file

    src = mlx_adapter(tmp_path / "a", base)
    convert(tmp_path, base, src)
    from ligax_adapters.__main__ import convert as c

    c("peft-safetensors", "mlx-lora", str(tmp_path / "out"), str(tmp_path / "back"), str(base), "cpu", "float32")
    a, b = load_file(str(src / "adapters.safetensors")), load_file(str(tmp_path / "back" / "adapters.safetensors"))
    assert a.keys() == b.keys() and all((a[k] == b[k]).all() for k in a)
    cfg = json.loads((tmp_path / "back" / "adapter_config.json").read_text())
    assert cfg["lora_parameters"]["scale"] == 2.0 and cfg["num_layers"] == LAYERS


def _broken(monkeypatch: pytest.MonkeyPatch, how: str) -> None:
    from ligax_adapters import forms

    real = forms.write_peft

    def write_peft(lora, folder, base):  # type: ignore[no-untyped-def]
        files = real(lora, folder, base)
        from safetensors.torch import load_file, save_file

        path = os.path.join(folder, "adapter_model.safetensors")
        w = load_file(path)
        cfg_path = os.path.join(folder, "adapter_config.json")
        cfg = json.loads(open(cfg_path).read())
        if how == "half strength":
            cfg["lora_alpha"] = cfg["lora_alpha"] / 2
        elif how == "transposed":
            # The classic slip: b (r, out) reshaped to (out, r) instead of transposed. The shape fits; the layout not.
            w = {k: (v.T.contiguous().reshape(v.shape) if "lora_B" in k else v) for k, v in w.items()}
        elif how == "wrong names":
            w = {k.replace("base_model.model.model.", "base_model.model."): v for k, v in w.items()}
        open(cfg_path, "w").write(json.dumps(cfg))
        if how != "half strength":
            save_file(w, path)
        return files

    monkeypatch.setattr(forms, "write_peft", write_peft)


@pytest.mark.parametrize("how", ["half strength", "transposed", "wrong names"])
def test_a_broken_conversion_is_caught(base: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, how: str) -> None:
    from ligax_adapters.errors import ConvertError

    _broken(monkeypatch, how)
    with pytest.raises(ConvertError) as e:
        convert(tmp_path, base, mlx_adapter(tmp_path / "a", base))
    assert e.value.code in ("check_failed", "failed")
    assert not (tmp_path / "out").exists()


def test_an_adapter_that_changes_nothing_is_refused(base: Path, tmp_path: Path) -> None:
    from ligax_adapters.errors import ConvertError

    with pytest.raises(ConvertError) as e:
        convert(tmp_path, base, mlx_adapter(tmp_path / "a", base, zero=True))
    assert e.value.code == "check_failed"


def test_an_adapter_for_another_base_is_refused(base: Path, tmp_path: Path, tmp_path_factory) -> None:  # type: ignore[no-untyped-def]
    from ligax_adapters.errors import ConvertError

    src = mlx_adapter(tmp_path / "a", base)
    other = tmp_path_factory.mktemp("other")
    make_base(other)
    cfg = json.loads((other / "config.json").read_text())
    cfg["num_hidden_layers"] = 3
    (other / "config.json").write_text(json.dumps(cfg))
    from transformers import LlamaConfig, LlamaForCausalLM

    LlamaForCausalLM(LlamaConfig(**{**cfg, "hidden_size": 128, "intermediate_size": 256})).save_pretrained(other)
    with pytest.raises(ConvertError) as e:
        convert(tmp_path, other, src)
    assert e.value.code == "base_mismatch"


@pytest.mark.parametrize(
    ("change", "code"),
    [
        ({"use_rslora": True}, "unsupported"),
        ({"use_dora": True}, "unsupported"),
        ({"modules_to_save": ["lm_head"]}, "unsupported"),
        ({"peft_type": "IA3"}, "unsupported"),
        ({"base_model_name_or_path": None}, "bad_input"),
        # PiSSA rewrites the base as it loads: a zero adapter would "change the answers" (security review).
        ({"init_lora_weights": "pissa"}, "unsupported"),
        ({"init_lora_weights": "olora"}, "unsupported"),
        # Would reach llama.cpp's GGUF unchecked and switch the adapter on only after a token.
        ({"alora_invocation_tokens": [35]}, "unsupported"),
        ({"a_key_from_a_future_peft": 1}, "unsupported"),
    ],
)
def test_peft_options_that_would_be_dropped_are_refused(base: Path, tmp_path: Path, change: dict, code: str) -> None:
    from ligax_adapters.__main__ import convert as c
    from ligax_adapters.errors import ConvertError

    convert(tmp_path, base, mlx_adapter(tmp_path / "a", base))
    cfg_path = tmp_path / "out" / "adapter_config.json"
    os.remove(tmp_path / "out" / "convert.json")
    cfg_path.write_text(json.dumps({**json.loads(cfg_path.read_text()), **change}))
    with pytest.raises(ConvertError) as e:
        c("peft-safetensors", "mlx-lora", str(tmp_path / "out"), str(tmp_path / "back"), str(base), "cpu", "float32")
    assert e.value.code == code


def test_the_command_fails_with_one_json_line_and_writes_nothing(base: Path, tmp_path: Path) -> None:
    src = mlx_adapter(tmp_path / "a", base, zero=True)
    out = tmp_path / "out"
    rc, stdout, stderr = run("convert", "--from", "mlx-lora", "--to", "peft-safetensors", "--in", str(src),
                             "--out", str(out), "--base", str(base))  # fmt: skip
    assert rc == 1 and stdout == "" and not out.exists()
    lines = stderr.splitlines()
    assert len(lines) == 1 and json.loads(lines[0])["code"] == "check_failed"
    assert [p for p in os.listdir(tmp_path) if p.startswith(".ligax-adapters-")] == []


def test_the_command_succeeds_with_one_json_line(base: Path, tmp_path: Path) -> None:
    src = mlx_adapter(tmp_path / "a", base)
    rc, stdout, stderr = run("convert", "--from", "mlx-lora", "--to", "peft-safetensors", "--in", str(src),
                             "--out", str(tmp_path / "out"), "--base", str(base))  # fmt: skip
    assert rc == 0 and stderr == "" and json.loads(stdout)["ok"] is True


@pytest.mark.skipif(not os.environ.get("LIGAX_LLAMA_CPP_DIR"), reason="needs llama.cpp's converter (b13368)")
def test_mlx_to_gguf_keeps_the_strength_and_every_layer(base: Path, tmp_path: Path) -> None:
    rec = convert(tmp_path, base, mlx_adapter(tmp_path / "a", base), to="gguf-lora")
    assert sorted(os.listdir(tmp_path / "out")) == ["adapter.gguf", "convert.json"]
    assert rec["llama_cpp_build"] == "b13368" and rec["check"]["ratio"] < 0.01


def _has_mlx() -> bool:
    try:
        import mlx.core as mx

        return bool(mx.metal.is_available()) or os.environ.get("TRAIN_MLX_ALLOW_CPU") == "1"
    except Exception:  # noqa: BLE001
        return False


# LIGAX_REQUIRE_MLX=1 (the macOS CI job) makes a missing MLX a failure, never a quiet skip: this is the only test of
# mlx-lm's own LoRA against PEFT, and an mlx-lm upgrade that changed its strength would pass everything else.
@pytest.mark.skipif(
    not _has_mlx() and os.environ.get("LIGAX_REQUIRE_MLX") != "1", reason="needs a Mac with Apple silicon"
)
def test_a_train_mlx_adapter_answers_the_same_in_mlx_and_in_peft(base: Path, tmp_path: Path) -> None:
    """End to end on a Mac: train-mlx trains, the converter writes PEFT, and MLX running the original adapter and
    PyTorch running the PEFT one give the same logits: two engines, one adapter (AT-15 in small)."""
    import mlx.core as mx
    import numpy as np
    import torch
    from mlx_lm.utils import load_adapters, load_model
    from peft import PeftModel
    from transformers import AutoModelForCausalLM

    import shutil

    base = Path(shutil.copytree(base, tmp_path / "base"))  # a chat template is added: not on the shared base
    data = tmp_path / "data.jsonl"
    data.write_text("".join(json.dumps({"messages": [{"role": "user", "content": f"Ship {i} crates?"},
                    {"role": "assistant", "content": f"Yes, {i} crates on Tuesday."}]}) + "\n" for i in range(16)))  # fmt: skip
    (base / "tokenizer_config.json").write_text(
        json.dumps(
            {
                **json.loads((base / "tokenizer_config.json").read_text()),
                "chat_template": "{% for m in messages %}<s>{{ m['role'] }}: {{ m['content'] }}</s>{% endfor %}"
                "{% if add_generation_prompt %}<s>assistant: {% endif %}",
            }
        )  # fmt: skip
    )
    req = {
        "v": 1, "job_id": "j", "attempt": 1, "method": "lora",
        "base": {"repo_id": "t/tiny", "revision": "0" * 40, "path": str(base)},
        "settings": {"max_steps": 4, "max_seq_length": 64, "lora_rank": 4, "learning_rate": 0.01},
        "dataset_path": str(data), "held_out_path": None, "output_dir": str(tmp_path / "train"),
        "resume_from": None, "memory_cap_bytes": 1 << 30,
    }  # fmt: skip
    env = {k: v for k, v in os.environ.items() if k in ("PATH", "HOME", "TMPDIR", "LANG", "TRAIN_MLX_ALLOW_CPU")}
    env["PYTHONPATH"] = str(ROOT.parent / "engines" / "train-mlx")
    if not mx.metal.is_available():
        mx.set_default_device(mx.cpu)  # a CI Mac with no usable GPU: MLX's CPU, the same maths
    # Standard input stays open while the pack runs: its end means stop (SPEC rule 4).
    p = subprocess.Popen([sys.executable, "-m", "train_mlx", "train"], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                         stderr=subprocess.DEVNULL, text=True, env=env)  # fmt: skip
    assert p.stdin and p.stdout
    p.stdin.write(json.dumps(req) + "\n")
    p.stdin.flush()
    end = {}
    for line in p.stdout:
        end = json.loads(line)
        if end["t"] in ("result", "error"):
            break
    p.stdin.close()
    p.wait(timeout=60)
    assert end["t"] == "result", end
    adapter = end["adapter"]["dir"]

    rec = convert(tmp_path, base, Path(adapter))
    assert rec["check"]["ratio"] < 0.01

    ids = [1, 5, 9, 12, 7, 30, 44, 2]
    m, _ = load_model(base)
    load_adapters(m, adapter)
    m.eval()
    via_mlx = np.array(m(mx.array([ids])).astype(mx.float32))
    t = AutoModelForCausalLM.from_pretrained(base, dtype=torch.float32).eval()
    with torch.inference_mode():
        plain = t(torch.tensor([ids])).logits.numpy()
        via_peft = PeftModel.from_pretrained(t, str(tmp_path / "out")).eval()(torch.tensor([ids])).logits.numpy()
    effect = np.abs(via_mlx - plain).max()
    assert effect > 1e-3
    assert np.abs(via_mlx - via_peft).max() / effect < 0.05


def test_a_rank_above_64_does_not_cross_engines(base: Path, tmp_path: Path) -> None:
    from ligax_adapters.errors import ConvertError

    with pytest.raises(ConvertError) as e:
        convert(tmp_path, base, mlx_adapter(tmp_path / "a", base, rank=128))
    assert e.value.code == "unsupported"


def test_the_base_hashes_are_checked_and_carried_across(base: Path, tmp_path: Path) -> None:
    from ligax_adapters.errors import ConvertError
    from ligax_adapters.forms import base_hashes

    h = base_hashes(str(base))
    assert h["tokenizer_sha256"] and h["chat_template_sha256"] is None  # the tiny base has no template
    rec = convert(tmp_path, base, mlx_adapter(tmp_path / "a", base, ligax=h))
    assert json.loads((tmp_path / "out" / "adapter_config.json").read_text())["ligax"] == h
    assert rec["base_hashes"] == h
    wrong = {**h, "tokenizer_sha256": "0" * 64}
    with pytest.raises(ConvertError) as e:
        from ligax_adapters.__main__ import convert as c

        c("mlx-lora", "peft-safetensors", str(mlx_adapter(tmp_path / "b", base, ligax=wrong)), str(tmp_path / "o2"),
          str(base), "cpu", "float32")  # fmt: skip
    assert e.value.code == "base_mismatch"


def test_the_template_hash_follows_the_agreed_order(tmp_path: Path) -> None:
    import hashlib

    from ligax_adapters.forms import base_hashes

    (tmp_path / "tokenizer_config.json").write_text(json.dumps({"chat_template": [
        {"name": "tool_use", "template": "T"}, {"name": "default", "template": "D"}]}))  # fmt: skip
    assert base_hashes(str(tmp_path))["chat_template_sha256"] == hashlib.sha256(b"D").hexdigest()
    (tmp_path / "chat_template.jinja").write_text("J", encoding="utf-8")
    assert base_hashes(str(tmp_path))["chat_template_sha256"] == hashlib.sha256(b"J").hexdigest()
    assert base_hashes(str(tmp_path))["tokenizer_sha256"] is None


def test_a_config_as_peft_itself_writes_it_converts(base: Path, tmp_path: Path) -> None:
    """train-torch's adapters carry every LoraConfig field at its default, as PEFT saves them."""
    from peft import LoraConfig

    from ligax_adapters.__main__ import convert as c

    convert(tmp_path, base, mlx_adapter(tmp_path / "a", base))
    peft_dir = tmp_path / "out"
    os.remove(peft_dir / "convert.json")
    ours = json.loads((peft_dir / "adapter_config.json").read_text())
    LoraConfig(
        r=ours["r"], lora_alpha=ours["lora_alpha"], lora_dropout=ours["lora_dropout"],
        target_modules=ours["target_modules"], base_model_name_or_path="t/tiny", revision="0" * 40,
    ).save_pretrained(str(tmp_path / "saved"))  # fmt: skip
    (peft_dir / "adapter_config.json").write_text((tmp_path / "saved" / "adapter_config.json").read_text())
    rec = c("peft-safetensors", "mlx-lora", str(peft_dir), str(tmp_path / "back"), str(base), "cpu", "float32")
    assert rec["check"]["ratio"] < 0.01
