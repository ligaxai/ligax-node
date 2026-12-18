"""Reading and writing the two safetensors forms, and the one LoRA they both hold.

mlx-lm's LoRA layer computes  y = W x + scale · (x @ a) @ b,  with a (in, r) and b (r, out).
PEFT's computes               y = W x + (alpha / r) · B (A x),   with A (r, in) and B (out, r).
So A = aᵀ, B = bᵀ and alpha = scale · r. Layer paths are the same in both (mlx-lm names its modules after
Transformers'): mlx `model.layers.3.self_attn.q_proj.lora_a` is PEFT
`base_model.model.model.layers.3.self_attn.q_proj.lora_A.weight`.

Nothing here trusts a name: every layer must exist in the base with the shape the adapter implies, every block of
the base must carry the same layers (vLLM and PEFT name targets by their last part), and any PEFT option this
converter cannot carry over exactly is refused rather than dropped.
"""

from __future__ import annotations

import json
import os
import re
from dataclasses import dataclass
from typing import Any

from ligax_adapters.errors import ConvertError

MLX_FILES = ("adapters.safetensors", "adapter_config.json")
PEFT_FILES = ("adapter_model.safetensors", "adapter_config.json")
MAX_CONFIG_BYTES = 64 << 10
# The portable-adapter rules (INDEX, notes F §4.2): an adapter that crosses engines has rank 64 or less. A converted
# file must always be portable, so a larger one is refused here. train-mlx refuses such a run before it starts;
# Wedge is to cap runs placed on the pool (lane 1).
MAX_PORTABLE_RANK = 64
_PEFT_PREFIX = "base_model.model."
_BLOCK = re.compile(r"^(?P<stem>.+\.layers)\.(?P<n>\d+)\.(?P<leaf>.+)$")
# What a PEFT config may say beyond its defaults: the plain LoRA every form holds. Every other key must be one of
# PEFT's own LoraConfig fields at its default value (PEFT writes them all), else the config is refused: an option
# carried over unchecked (aLoRA invocation tokens reach llama.cpp's GGUF) or one that rewrites the base while it
# loads (PiSSA, OLoRA) would change what the adapter does without the check seeing it.
_PEFT_MEANINGFUL = {
    "peft_type", "task_type", "r", "lora_alpha", "lora_dropout", "target_modules", "base_model_name_or_path",
    "revision", "inference_mode", "init_lora_weights", "bias", "peft_version", "auto_mapping", "ligax",
}  # fmt: skip


def _peft_defaults() -> dict[str, Any]:
    import dataclasses

    from peft import LoraConfig

    out = {}
    for f in dataclasses.fields(LoraConfig):
        if f.default is not dataclasses.MISSING:
            out[f.name] = f.default
        elif f.default_factory is not dataclasses.MISSING:  # type: ignore[misc]
            out[f.name] = f.default_factory()  # type: ignore[misc]
    return out


def _peft_options(config: dict[str, Any]) -> None:
    defaults = _peft_defaults()
    for k, v in config.items():
        if k in _PEFT_MEANINGFUL:
            continue
        if k not in defaults:
            raise ConvertError("unsupported", f"PEFT option {k[:40]} is not one this converter knows")
        d = defaults[k]
        same = v == d or (not v and not d) or (isinstance(d, set | tuple) and isinstance(v, list) and set(v) == set(d))
        if not same:
            raise ConvertError("unsupported", f"PEFT option {k} has no counterpart in the other forms")
    if config.get("bias", "none") != "none":
        raise ConvertError("unsupported", "PEFT option bias has no counterpart in the other forms")
    init = config.get("init_lora_weights", True)
    if not (init is True or init is False or init == "gaussian"):
        raise ConvertError("unsupported", "PEFT option init_lora_weights changes the base as it loads")


@dataclass
class Lora:
    """One adapter, independent of form: per layer path, a (in, r) and b (r, out) as mlx-lm holds them."""

    a: dict[str, Any]
    b: dict[str, Any]
    rank: int
    scale: float
    dropout: float
    repo_id: str
    revision: str | None
    quantized_base: dict[str, Any] | None = None
    ligax: dict[str, Any] | None = None

    @property
    def alpha(self) -> float:
        return self.scale * self.rank


def _config(folder: str) -> dict[str, Any]:
    path = os.path.join(folder, "adapter_config.json")
    if not os.path.isfile(path) or os.path.getsize(path) > MAX_CONFIG_BYTES:
        raise ConvertError("bad_input", "adapter_config.json is missing or too large")
    try:
        with open(path, encoding="utf-8") as f:
            config = json.load(f)
    except ValueError:
        raise ConvertError("bad_input", "adapter_config.json is not JSON") from None
    if not isinstance(config, dict):
        raise ConvertError("bad_input", "adapter_config.json is not an object")
    return config


def _only(folder: str, files: tuple[str, ...]) -> None:
    if not os.path.isdir(folder):
        raise ConvertError("bad_input", "the adapter folder is missing")
    # convert.json is this converter's own record, so a folder it wrote converts again as it is.
    have = sorted(f for f in os.listdir(folder) if f != "convert.json")
    if have != sorted(files):
        raise ConvertError("bad_input", f"the adapter folder must hold exactly {', '.join(files)}")


def _load(path: str) -> dict[str, Any]:
    from safetensors.torch import load_file

    try:
        return load_file(path, device="cpu")
    except Exception:  # noqa: BLE001 - a broken file says nothing we want to repeat
        raise ConvertError("bad_input", "the adapter weights are not a readable safetensors file") from None


def _repo(config: dict[str, Any]) -> tuple[str, str | None]:
    repo, rev = config.get("base_model_name_or_path"), config.get("revision")
    if not isinstance(repo, str) or not repo:
        raise ConvertError("bad_input", "adapter_config.json names no base")
    return repo, rev if isinstance(rev, str) else None


def base_hashes(base: str) -> dict[str, str | None]:
    """What an adapter records of the base it was trained on, besides repo and revision (INDEX: "every file carries
    its base revision, tokenizer and chat-template hash"). The definition the trainers copy byte for byte once
    lane 1 has confirmed vLLM accepts the key, so the three agree:

    - tokenizer_sha256: sha256 of the base folder's tokenizer.json bytes; None when there is none.
    - chat_template_sha256: sha256 of the UTF-8 bytes of the template the tokenizer uses: chat_template.jinja when
      present, else tokenizer_config.json's "chat_template" (for a list of named templates, the one named
      "default"); None when there is none, never the hash of "".
    """
    import hashlib

    def sha(b: bytes) -> str:
        return hashlib.sha256(b).hexdigest()

    tok = os.path.join(base, "tokenizer.json")
    tokenizer = sha(open(tok, "rb").read()) if os.path.isfile(tok) else None  # noqa: SIM115
    template: str | None = None
    jinja = os.path.join(base, "chat_template.jinja")
    if os.path.isfile(jinja):
        # newline="": the file's own line ends, so Windows and a Mac hash the same bytes.
        with open(jinja, encoding="utf-8", newline="") as f:
            template = f.read()
    else:
        cfg = os.path.join(base, "tokenizer_config.json")
        if os.path.isfile(cfg):
            with open(cfg, encoding="utf-8") as f:
                raw = json.load(f).get("chat_template")
            if isinstance(raw, list):
                raw = next((t.get("template") for t in raw if isinstance(t, dict) and t.get("name") == "default"), None)
            template = raw if isinstance(raw, str) and raw else None
    return {
        "tokenizer_sha256": tokenizer,
        "chat_template_sha256": sha(template.encode("utf-8")) if template is not None else None,
    }


def _ligax(config: dict[str, Any]) -> dict[str, Any] | None:
    v = config.get("ligax")
    if v is None:
        return None
    if not isinstance(v, dict) or set(v) != {"tokenizer_sha256", "chat_template_sha256"}:
        raise ConvertError(
            "bad_input", "adapter_config.json's ligax record is not tokenizer_sha256 and chat_template_sha256"
        )
    return v


def _number(v: Any, name: str, lo: float, hi: float) -> float:
    if isinstance(v, bool) or not isinstance(v, int | float) or not lo <= v <= hi:
        raise ConvertError("bad_input", f"adapter_config.json has no usable {name}")
    return float(v)


def read_mlx(folder: str) -> Lora:
    _only(folder, MLX_FILES)
    config = _config(folder)
    if config.get("fine_tune_type", "lora") != "lora":
        raise ConvertError("unsupported", "only LoRA adapters convert (not DoRA or full fine-tunes)")
    lp = config.get("lora_parameters")
    if not isinstance(lp, dict):
        raise ConvertError("bad_input", "adapter_config.json has no lora_parameters")
    rank = int(_number(lp.get("rank"), "rank", 1, 1024))
    if rank > MAX_PORTABLE_RANK:
        raise ConvertError(
            "unsupported", f"rank {rank} is above {MAX_PORTABLE_RANK}: such an adapter does not cross engines"
        )
    scale = _number(lp.get("scale"), "scale", 1e-6, 1e6)
    dropout = _number(lp.get("dropout", 0.0), "dropout", 0.0, 1.0)
    repo, rev = _repo(config)
    a, b = {}, {}
    for key, t in _load(os.path.join(folder, "adapters.safetensors")).items():
        path, _, leaf = key.rpartition(".")
        if leaf == "lora_a":
            a[path] = t
        elif leaf == "lora_b":
            b[path] = t
        else:
            raise ConvertError("unsupported", "the adapter holds weights other than LoRA's")
    if not a or set(a) != set(b):
        raise ConvertError("bad_input", "the adapter's lora_a and lora_b do not pair up")
    for p in a:
        if a[p].ndim != 2 or b[p].ndim != 2 or a[p].shape[1] != rank or b[p].shape[0] != rank:
            raise ConvertError("bad_input", "a layer's weights do not have the adapter's rank")
    q = config.get("quantized_base")
    return Lora(a, b, rank, scale, dropout, repo, rev, q if isinstance(q, dict) else None, _ligax(config))


def read_peft(folder: str) -> Lora:
    _only(folder, PEFT_FILES)
    config = _config(folder)
    if config.get("peft_type") != "LORA":
        raise ConvertError("unsupported", "only PEFT LoRA adapters convert")
    _peft_options(config)
    rank = int(_number(config.get("r"), "r", 1, 1024))
    if rank > MAX_PORTABLE_RANK:
        raise ConvertError(
            "unsupported", f"rank {rank} is above {MAX_PORTABLE_RANK}: such an adapter does not cross engines"
        )
    alpha = _number(config.get("lora_alpha"), "lora_alpha", 1e-6, 1e6)
    dropout = _number(config.get("lora_dropout", 0.0), "lora_dropout", 0.0, 1.0)
    repo, rev = _repo(config)
    a, b = {}, {}
    for key, t in _load(os.path.join(folder, "adapter_model.safetensors")).items():
        m = re.fullmatch(r"base_model\.model\.(.+)\.lora_([AB])\.weight", key)
        if not m:
            raise ConvertError("unsupported", "the adapter holds weights other than LoRA's")
        (a if m.group(2) == "A" else b)[m.group(1)] = t.T.contiguous()
    if not a or set(a) != set(b):
        raise ConvertError("bad_input", "the adapter's lora_A and lora_B do not pair up")
    for p in a:
        if a[p].ndim != 2 or b[p].ndim != 2 or a[p].shape[1] != rank or b[p].shape[0] != rank:
            raise ConvertError("bad_input", "a layer's weights do not have the adapter's rank")
    return Lora(a, b, rank, alpha / rank, dropout, repo, rev, ligax=_ligax(config))


def base_shapes(base: str) -> dict[str, tuple[int, ...]]:
    """Every weight's shape in the base snapshot, from the safetensors headers alone (no weights are read)."""
    from safetensors import safe_open

    files = [f for f in os.listdir(base) if f.endswith(".safetensors")] if os.path.isdir(base) else []
    if not files or not os.path.isfile(os.path.join(base, "config.json")):
        raise ConvertError("bad_input", "the base folder has no config.json or no safetensors weights")
    shapes: dict[str, tuple[int, ...]] = {}
    for f in files:
        with safe_open(os.path.join(base, f), framework="pt") as st:
            for k in st.keys():  # noqa: SIM118 - safe_open is not a mapping
                shapes[k] = tuple(st.get_slice(k).get_shape())
    return shapes


def fit(lora: Lora, base: str) -> list[str]:
    """Proves the adapter fits the base, and returns the last parts of its layer paths (PEFT's target_modules)."""
    shapes = base_shapes(base)
    if lora.ligax is not None and lora.ligax != base_hashes(base):
        raise ConvertError(
            "base_mismatch", "the base's tokenizer or chat template is not the one the adapter was trained with"
        )
    blocks: dict[str, set[str]] = {}
    stems: set[str] = set()
    for p in lora.a:
        w = shapes.get(p + ".weight")
        if w is None:
            raise ConvertError("base_mismatch", "the adapter names a layer the base does not have")
        if w != (lora.b[p].shape[1], lora.a[p].shape[0]):
            raise ConvertError("base_mismatch", "a layer's size differs from the base's")
        m = _BLOCK.match(p)
        if not m:
            raise ConvertError("unsupported", "the adapter trains a layer outside the model's blocks")
        stems.add(m["stem"])
        blocks.setdefault(m["n"], set()).add(m["leaf"])
    if len(stems) != 1:
        raise ConvertError("unsupported", "the adapter spans more than one stack of blocks")
    stem = stems.pop()
    every = {k.split(".")[0] for k in (s[len(stem) + 1 :] for s in shapes if s.startswith(stem + ".")) if k}
    leaves = set().union(*blocks.values())
    if set(blocks) != every or any(v != leaves for v in blocks.values()):
        # Our trainers train every layer (R6a.3). Anything less cannot be named by last parts without also
        # naming the layers it skipped.
        raise ConvertError("unsupported", "the adapter does not train the same layers in every block")
    return sorted({leaf.rsplit(".", 1)[-1] for leaf in leaves})


def write_mlx(lora: Lora, folder: str, base: str) -> list[str]:
    from safetensors.torch import save_file

    fit(lora, base)
    stems = {_BLOCK.match(p)["leaf"] for p in lora.a}  # type: ignore[index]
    layers = len({_BLOCK.match(p)["n"] for p in lora.a})  # type: ignore[index]
    weights = {}
    for p in lora.a:
        weights[p + ".lora_a"] = lora.a[p].contiguous()
        weights[p + ".lora_b"] = lora.b[p].contiguous()
    save_file(weights, os.path.join(folder, "adapters.safetensors"))
    config: dict[str, Any] = {
        "fine_tune_type": "lora",
        "num_layers": layers,
        "lora_parameters": {"rank": lora.rank, "scale": lora.scale, "dropout": lora.dropout, "keys": sorted(stems)},
        "base_model_name_or_path": lora.repo_id,
        "revision": lora.revision,
    }
    if lora.ligax is not None:
        config["ligax"] = lora.ligax
    _dump(config, os.path.join(folder, "adapter_config.json"))
    return list(MLX_FILES)


def write_peft(lora: Lora, folder: str, base: str) -> list[str]:
    from safetensors.torch import save_file

    targets = fit(lora, base)
    weights = {}
    for p in lora.a:
        weights[f"{_PEFT_PREFIX}{p}.lora_A.weight"] = lora.a[p].T.contiguous()
        weights[f"{_PEFT_PREFIX}{p}.lora_B.weight"] = lora.b[p].T.contiguous()
    save_file(weights, os.path.join(folder, "adapter_model.safetensors"))
    config = {
        "peft_type": "LORA",
        "task_type": "CAUSAL_LM",
        "r": lora.rank,
        "lora_alpha": lora.alpha,
        "lora_dropout": lora.dropout,
        "target_modules": targets,
        "bias": "none",
        "fan_in_fan_out": False,
        "use_rslora": False,
        "use_dora": False,
        "init_lora_weights": True,
        "inference_mode": True,
        "modules_to_save": None,
        "base_model_name_or_path": lora.repo_id,
        "revision": lora.revision,
    }
    if lora.ligax is not None:
        config["ligax"] = lora.ligax
    _dump(config, os.path.join(folder, "adapter_config.json"))
    return list(PEFT_FILES)


def _dump(config: dict[str, Any], path: str) -> None:
    with open(path, "w", encoding="utf-8") as f:
        json.dump(config, f, indent=2, sort_keys=True)
