"""PEFT → GGUF with llama.cpp's own converter, from the same build serve-llamacpp runs (engines/serve-llamacpp/PINNED).

`convert_lora_to_gguf.py` falls back to the Hub for the base's config, and to `torch.load` for an adapter_model.bin,
when what it is given is missing. Neither can happen here: the base folder is always passed, the PEFT folder always
holds adapter_model.safetensors (forms.py), and the child runs with the Hub switched off.

The result is read back: it must be a LoRA adapter with the same strength (alpha) and two tensors per layer, so a
converter change that drops layers or the strength fails here, not in a customer's answers.
"""

from __future__ import annotations

import os
import subprocess
import sys

from ligax_adapters.errors import ConvertError
from ligax_adapters.forms import Lora

LLAMA_CPP_BUILD = "b13368"
FILE = "adapter.gguf"
TIMEOUT = 3600


def llama_dir() -> str:
    d = os.environ.get("LIGAX_LLAMA_CPP_DIR", "/opt/llama.cpp")
    if not os.path.isfile(os.path.join(d, "convert_lora_to_gguf.py")):
        raise ConvertError("failed", "llama.cpp's converter is not installed")
    return d


def write(lora: Lora, peft_dir: str, base: str, folder: str) -> list[str]:
    d = llama_dir()
    out = os.path.join(folder, FILE)
    env = {k: v for k, v in os.environ.items() if k in ("PATH", "HOME", "TMPDIR", "LANG", "LC_ALL")}
    env.update(
        PYTHONPATH=os.pathsep.join([os.path.join(d, "gguf-py"), d]),
        HF_HUB_OFFLINE="1",
        TRANSFORMERS_OFFLINE="1",
        HF_HUB_DISABLE_TELEMETRY="1",
        USE_HUB_KERNELS="NO",
        PYTHONIOENCODING="utf-8",
    )
    try:
        # Its output is library text: kept out of our one-line error, and out of the log.
        p = subprocess.run(
            [sys.executable, "-s", os.path.join(d, "convert_lora_to_gguf.py"), "--base", base, "--outfile", out,
             "--outtype", "f16", peft_dir],
            # -s, not -I: -I would drop the PYTHONPATH that finds gguf-py; cwd is our own empty folder.
            env=env, cwd=folder, stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
            timeout=TIMEOUT, check=False,
        )  # fmt: skip
    except subprocess.TimeoutExpired:
        raise ConvertError("failed", "llama.cpp's converter took too long") from None
    if p.returncode != 0 or not os.path.isfile(out):
        raise ConvertError("failed", f"llama.cpp's converter failed (exit {p.returncode})")
    verify(out, lora)
    return [FILE]


def verify(path: str, lora: Lora) -> None:
    sys.path.insert(0, os.path.join(llama_dir(), "gguf-py"))
    try:
        from gguf import GGUFReader
    finally:
        sys.path.pop(0)
    r = GGUFReader(path)

    def field(name: str) -> object:
        f = r.get_field(name)
        return None if f is None else f.contents()

    if field("general.type") != "adapter" or field("adapter.type") != "lora":
        raise ConvertError("check_failed", "llama.cpp's output is not a LoRA adapter")
    alpha = field("adapter.lora.alpha")
    if not isinstance(alpha, float) or abs(alpha - lora.alpha) > 1e-3 * max(1.0, lora.alpha):
        raise ConvertError("check_failed", "llama.cpp's output has another strength than the adapter")
    if len(r.tensors) != 2 * len(lora.a):
        raise ConvertError("check_failed", "llama.cpp's output does not hold every layer of the adapter")
