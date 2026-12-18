"""The proof that a conversion kept the adapter's meaning (R6a.4).

The adapter as PEFT loads it (as Wedge and vLLM will) is compared with the original weights applied by hand with
mlx-lm's own formula, scale · (x a) b, which shares no naming, transposing or scaling code with the PEFT side:

- **Layer by layer, in float32.** While PEFT answers a fixed prompt, each LoRA layer's input is captured and PEFT's
  own update (its lora_A, lora_B and scaling for that layer) is compared with the hand-made one on the same input.
  In float32 the two agree to rounding, whatever the base's precision, so a small adapter in bfloat16 is never
  refused for noise. A wrong strength, a transposed matrix, or a layer PEFT left without its weights (a name it
  silently skipped) all fail here.
- **The answer.** The adapter must change the base's logits (a LoRA of zeros would otherwise "match"), and PEFT's
  logits must stay within the reference's, allowing for the base precision's rounding.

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
# Per layer, in float32: how far PEFT's update may be from the hand-made one, as a share of the hand-made one's size.
# Rounding gives about 1e-6; a strength off by even 1 % gives 1e-2.
MAX_LAYER_RATIO = 1e-3
# On the logits: a share of what the adapter changes, plus the base precision's rounding of the logits themselves.
MAX_RATIO = 0.1
ROUNDING = {"float32": 2.0**-20, "bfloat16": 2.0**-6}
MIN_EFFECT = 1e-6


def prove(lora: Lora, peft_dir: str, base: str, device: str = "cpu", dtype: str = "float32") -> dict[str, Any]:
    import torch
    import torch.nn.functional as F  # noqa: N812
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
        inputs: dict[str, Any] = {}
        hooks = []
        try:
            for path in lora.a:
                try:
                    layer = peft.base_model.model.get_submodule(path)
                except AttributeError:
                    raise ConvertError("base_mismatch", "the adapter names a layer the base does not have") from None
                if "default" not in getattr(layer, "lora_A", {}):
                    raise ConvertError("check_failed", "PEFT put no LoRA on a layer the adapter trains")

                def keep(_m: Any, inp: tuple[Any, ...], _out: Any, path: str = path) -> None:
                    inputs[path] = inp[0].detach().float()

                hooks.append(layer.register_forward_hook(keep))
            tuned = peft(ids).logits.float()
        finally:
            for h in hooks:
                h.remove()

        worst = 0.0
        for path, x in inputs.items():
            layer = peft.base_model.model.get_submodule(path)
            A, B = layer.lora_A["default"].weight.float(), layer.lora_B["default"].weight.float()
            theirs = F.linear(F.linear(x, A), B) * float(layer.scaling["default"])
            ours = lora.scale * ((x @ lora.a[path].to(device=device, dtype=torch.float32)) @ lora.b[path].to(
                device=device, dtype=torch.float32))  # fmt: skip
            size = ours.abs().max().item()
            gap = (theirs - ours).abs().max().item()
            worst = max(worst, gap / size if size > 0 else (0.0 if gap == 0 else float("inf")))
        if len(inputs) != len(lora.a):
            raise ConvertError("check_failed", "PEFT did not run every layer the adapter trains")

        model = peft.unload()  # the base again, its weights untouched
        hooks = []
        try:
            for path in lora.a:
                a = lora.a[path].to(device=device, dtype=torch.float32)
                b = lora.b[path].to(device=device, dtype=torch.float32)

                def add(_m: Any, inp: tuple[Any, ...], out: Any, a: Any = a, b: Any = b) -> Any:
                    return out + (lora.scale * ((inp[0].float() @ a) @ b)).to(out.dtype)

                hooks.append(model.get_submodule(path).register_forward_hook(add))
            reference = model(ids).logits.float()
        finally:
            for h in hooks:
                h.remove()

    effect = (reference - plain).abs().max().item()
    error = (tuned - reference).abs().max().item()
    noise = ROUNDING[dtype] * max(1.0, reference.abs().max().item())
    agree = (tuned.argmax(-1) == reference.argmax(-1)).float().mean().item()
    report = {
        "prompt_tokens": int(ids.shape[1]),
        "dtype": dtype,
        "device": device,
        "layers_checked": len(inputs),
        "max_layer_ratio": worst,
        "adapter_effect": round(effect, 6),
        "max_difference": round(error, 6),
        "ratio": round(error / effect, 6) if effect > MIN_EFFECT else None,
        "same_next_word": round(agree, 4),
    }
    if not effect > MIN_EFFECT:
        raise ConvertError("check_failed", "the adapter does not change the base's answers")
    if not worst <= MAX_LAYER_RATIO:
        raise ConvertError("check_failed", "the converted adapter does not compute what the original does")
    if error > MAX_RATIO * effect + noise:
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
