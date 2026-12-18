"""The proof that a conversion kept the adapter's meaning (R6a.4).

Two ways of running the same adapter on the base, built independently, must give the same answer:

- the PEFT form, loaded by PEFT itself, as Wedge and vLLM will load it;
- the reference: the original weights added by hand with mlx-lm's own formula, y + scale · (x a) b, through a hook
  on each named layer of the plain base. It shares no naming, transposing or scaling code with the PEFT side.

A wrong strength, a transposed matrix, a missed layer or a name PEFT silently skips all show up as a difference
between the two. The adapter must also change the base's answer: a LoRA that loads as zeros would otherwise "match".
The measure is the largest logit difference between the two, against the largest the adapter makes to the base;
hooks keep the reference in the base's own precision, so a small adapter in bfloat16 is not rounded away.

The prompt is fixed text of ours: no customer data ever reaches this check or its report.
"""

from __future__ import annotations

from typing import Any

from ligax_adapters.errors import ConvertError
from ligax_adapters.forms import Lora

PROMPT = (
    "A short note for the check: the warehouse in Leeds ships forty crates on Tuesday, and the invoice is due "
    "at the end of the month. Please confirm the order and the delivery address."
)
# How far the two may differ, as a share of what the adapter changes. A strength off by even a quarter gives 0.25;
# a transposed or skipped layer gives about 1. Rounding in bfloat16 stays well under 0.05.
MAX_RATIO = 0.1
MIN_EFFECT = 1e-6


def prove(lora: Lora, peft_dir: str, base: str, device: str = "cpu", dtype: str = "float32") -> dict[str, Any]:
    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer

    torch.manual_seed(0)
    torch_dtype = {"float32": torch.float32, "bfloat16": torch.bfloat16}[dtype]
    common = {"local_files_only": True, "trust_remote_code": False}
    try:
        tok = AutoTokenizer.from_pretrained(base, **common)
        model = AutoModelForCausalLM.from_pretrained(base, dtype=torch_dtype, use_safetensors=True, **common)
    except (OSError, ValueError, KeyError) as e:
        raise ConvertError("bad_input", f"the base cannot be loaded ({type(e).__name__})") from None
    model.to(device).eval()
    ids = tok(PROMPT, return_tensors="pt").input_ids.to(device)

    with torch.inference_mode():
        plain = model(ids).logits.float()
        peft = PeftModel.from_pretrained(model, peft_dir, is_trainable=False)
        peft.eval()
        tuned = peft(ids).logits.float()
        model = peft.unload()  # the base again, its weights untouched

        hooks = []
        try:
            for path in lora.a:
                try:
                    layer = model.get_submodule(path)
                except AttributeError:
                    raise ConvertError("base_mismatch", "the adapter names a layer the base does not have") from None
                a = lora.a[path].to(device=device, dtype=torch.float32)
                b = lora.b[path].to(device=device, dtype=torch.float32)

                def add(_m: Any, inp: tuple[Any, ...], out: Any, a: Any = a, b: Any = b) -> Any:
                    return out + (lora.scale * ((inp[0].float() @ a) @ b)).to(out.dtype)

                hooks.append(layer.register_forward_hook(add))
            reference = model(ids).logits.float()
        finally:
            for h in hooks:
                h.remove()

    effect = (reference - plain).abs().max().item()
    error = (tuned - reference).abs().max().item()
    agree = (tuned.argmax(-1) == reference.argmax(-1)).float().mean().item()
    report = {
        "prompt_tokens": int(ids.shape[1]),
        "dtype": dtype,
        "device": device,
        "adapter_effect": round(effect, 6),
        "max_difference": round(error, 6),
        "ratio": round(error / effect, 6) if effect > MIN_EFFECT else None,
        "same_next_word": round(agree, 4),
    }
    if not effect > MIN_EFFECT:
        raise ConvertError("check_failed", "the adapter does not change the base's answers")
    if error / effect > MAX_RATIO:
        raise ConvertError("check_failed", "the converted adapter does not answer as the original does")
    return report


def device_ok(device: str) -> None:
    import torch

    ok = {
        "cpu": True,
        "cuda": torch.cuda.is_available(),
        "mps": torch.backends.mps.is_available(),
    }.get(device)
    if not ok:
        raise ConvertError("bad_input", f"device {device} is not available here")
