"""The `merge` verb (engine/SPEC.md): a trained PEFT adapter merged into its base and exported, as Wedge's "Full"
and "Compact" builds (the retire-old-worker lane's M3; before it, the old per-box worker's build_v2.py).

- `merged`: the base at 16 bits with the adapter folded in, saved as safetensors shards of at most 5 GB, with the
  base's config and tokenizer (the adapters this pack trains carry no tokenizer: training used the base's).
- `compact`: the merged model converted by llama.cpp and quantized to q4_k_m, one GGUF file. Only where the image
  carries llama.cpp's converter and quantizer (LLAMA_CPP); elsewhere `unsupported_kind`, checked before anything
  heavy is loaded, and `describe` leaves `compact` out of `builds`.

The base is loaded whole onto the GPU (`device_map={"": 0}`), never partly on the CPU: accelerate's default
placement goes by the GPU's free memory, which on a machine whose GPU shares its memory leaves out the kernel's
file cache and spills layers to the CPU (ligax-wedge-infra #36, the production failure of 2026-12-24). A merge
always runs on the 16-bit base, whatever method trained the adapter: merging into 4-bit weights and saving those
as 16-bit quietly loses precision.
"""

from __future__ import annotations

import os
import re
import shutil
import subprocess
import sys
import time
from dataclasses import dataclass
from typing import Any

from train_torch.protocol import PackError, Stop
from train_torch.request import base_of, directory, memory_cap

KINDS = ("merged", "compact")
COMPACT_FILE = "model-q4_k_m.gguf"
# Where the image puts llama.cpp: convert_hf_to_gguf.py (with its gguf-py) and a built llama-quantize. A module
# value, not an environment variable: a pack gets only a short list of those (SPEC rule 5).
LLAMA_CPP = "/opt/llama.cpp"
# What a merged folder may hold: weights, config and tokenizer. Nothing a loader would run; the rest is removed.
_KEEP = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,127}\.(safetensors|json|txt|model|jinja)$")
_ADAPTER = ("adapter_config.json", "adapter_model.safetensors")


@dataclass(frozen=True)
class MergeRequest:
    job_id: str
    repo_id: str
    revision: str
    base_path: str
    kind: str
    adapter_dir: str
    output_dir: str
    memory_cap_bytes: int | None


def merge_request(req: dict[str, Any]) -> MergeRequest:
    repo_id, revision, base_path = base_of(req)
    kind = req.get("kind")
    if kind not in KINDS:
        raise PackError("bad_request", f"kind is not one of {', '.join(KINDS)}")
    adapter = req.get("adapter")
    if not isinstance(adapter, dict) or adapter.get("format") != "peft-safetensors":
        raise PackError("bad_request", "adapter is not a peft-safetensors adapter")
    adir = directory(adapter.get("dir"), "adapter.dir")
    if not all(os.path.isfile(os.path.join(adir, n)) for n in _ADAPTER):
        raise PackError("bad_request", "the adapter folder does not hold a peft-safetensors adapter")
    out = directory(req.get("output_dir"), "output_dir")
    os.makedirs(out, exist_ok=True)
    return MergeRequest(
        job_id=str(req.get("job_id", ""))[:80],
        repo_id=repo_id,
        revision=revision,
        base_path=base_path,
        kind=kind,
        adapter_dir=adir,
        output_dir=out,
        memory_cap_bytes=memory_cap(req),
    )


def llama_cpp() -> tuple[str, str] | None:
    """(converter, quantizer) when the image carries both halves of a GGUF build; None otherwise."""
    convert = os.path.join(LLAMA_CPP, "convert_hf_to_gguf.py")
    if not os.path.isfile(convert):
        return None
    for q in (os.path.join(LLAMA_CPP, "build", "bin", "llama-quantize"), os.path.join(LLAMA_CPP, "llama-quantize")):
        if os.path.isfile(q) and os.access(q, os.X_OK):
            return convert, q
    return None


def builds() -> list[str]:
    """The kinds this pack builds here, for `describe`: proved by what the image holds, never assumed."""
    return ["merged", "compact"] if llama_cpp() else ["merged"]


def run(r: MergeRequest, emit: Any, stop: Stop) -> dict[str, Any]:
    tools = llama_cpp()
    if r.kind == "compact" and tools is None:
        # Before the merge: no point spending GPU minutes on a file that cannot be made.
        raise PackError("unsupported_kind", "this pack cannot make compact files")
    try:
        merged = _merge(r, emit, stop)
        if r.kind == "merged":
            emit("progress", state="saving", progress=100, message="saved")
            return {"output": {"format": "merged-safetensors", "dir": merged, "files": sorted(os.listdir(merged))}}
        assert tools is not None
        return {"output": {"format": "gguf", "dir": _compact(r, merged, tools, emit, stop), "files": [COMPACT_FILE]}}
    except PackError:
        raise
    except Exception as e:  # noqa: BLE001 - every failure becomes one named error event
        from train_torch.train import _is_oom

        if _is_oom(e):
            raise PackError("out_of_memory", "the merge needs more memory than this machine gave it") from None
        # The class name only: a library's message can quote what it choked on.
        raise PackError("failed", f"the merge failed ({type(e).__name__})") from None


def _merge(r: MergeRequest, emit: Any, stop: Stop) -> str:
    emit("progress", state="building", progress=0, message="loading the base model")
    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer

    cuda = torch.cuda.is_available()
    if not cuda and torch.version.cuda:
        raise PackError("no_gpu", "this pack is built for NVIDIA GPUs and this machine has none it can use")
    if cuda and r.memory_cap_bytes:
        total = torch.cuda.get_device_properties(0).total_memory
        torch.cuda.set_per_process_memory_fraction(min(1.0, r.memory_cap_bytes / total), 0)
    native_bf16 = cuda and torch.cuda.is_bf16_supported(including_emulation=False)
    dtype = torch.bfloat16 if native_bf16 or not cuda else torch.float16
    common = {"local_files_only": True, "trust_remote_code": False}
    load: dict[str, Any] = {"dtype": dtype, "use_safetensors": True, **common}
    if cuda:
        load["device_map"] = {"": 0}  # the whole model on the GPU, never partly on the CPU (wedge-infra #36)
    model = AutoModelForCausalLM.from_pretrained(r.base_path, **load)
    if stop.is_set():
        raise PackError("stopped", "stopped before the merge")
    emit("progress", state="building", progress=30, message="merging the adapter")
    model = PeftModel.from_pretrained(model, r.adapter_dir, is_trainable=False).merge_and_unload()
    if stop.is_set():
        raise PackError("stopped", "stopped before saving")
    emit("progress", state="saving", progress=60, message="saving the merged model")
    out = os.path.join(r.output_dir, "merged")
    shutil.rmtree(out, ignore_errors=True)
    model.save_pretrained(out, safe_serialization=True, max_shard_size="5GB")
    AutoTokenizer.from_pretrained(r.base_path, **common).save_pretrained(out)
    for name in os.listdir(out):  # weights, config and tokenizer only; transformers also writes a README
        if not _KEEP.match(name):
            p = os.path.join(out, name)
            shutil.rmtree(p) if os.path.isdir(p) else os.remove(p)
    if not any(n.endswith(".safetensors") for n in os.listdir(out)):
        raise PackError("failed", "the merged model has no weights")
    del model
    if cuda:
        torch.cuda.empty_cache()
    return out


def _compact(r: MergeRequest, merged: str, tools: tuple[str, str], emit: Any, stop: Stop) -> str:
    convert, quantize = tools
    work = os.path.join(r.output_dir, "gguf-work")
    out = os.path.join(r.output_dir, "compact")
    for d in (work, out):
        shutil.rmtree(d, ignore_errors=True)
        os.makedirs(d)
    f16 = os.path.join(work, "model-f16.gguf")
    emit("progress", state="building", progress=70, message="converting to GGUF")
    _tool([sys.executable, "-I", "-B", convert, merged, "--outfile", f16, "--outtype", "f16"], stop)
    emit("progress", state="building", progress=85, message="quantizing")
    _tool([quantize, f16, os.path.join(out, COMPACT_FILE), "Q4_K_M"], stop)
    shutil.rmtree(work, ignore_errors=True)  # a second full-size copy nobody downloads
    emit("progress", state="saving", progress=100, message="saved")
    return out


def _tool(cmd: list[str], stop: Stop) -> None:
    """Runs one llama.cpp step as this pack's own child (SPEC rule 6), its output to standard error (fd 1 points
    there: protocol.take_stdout), ended at once on a stop."""
    p = subprocess.Popen(cmd, stdin=subprocess.DEVNULL)
    while p.poll() is None:
        if stop.is_set():
            p.terminate()
            try:
                p.wait(10)
            except subprocess.TimeoutExpired:
                p.kill()
            raise PackError("stopped", "stopped")
        time.sleep(0.5)
    if p.returncode != 0:
        raise PackError("failed", "making the compact file failed")
