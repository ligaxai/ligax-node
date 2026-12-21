"""train-mlx: LigaX's LoRA and QLoRA trainer for Macs with Apple silicon, speaking engine/SPEC.md (R6a.3).

mlx-lm (MIT) on MLX. It mirrors train-torch on purpose: the same settings, the same refusals, the same loss on the
same tokens, so a run gives the same kind of adapter on either (AT-15). The adapter it writes is mlx-lora; the
converter (`adapters/` in this repository) turns it into PEFT for Wedge and GGUF for serve-llamacpp.
"""

NAME = "train-mlx"
VERSION = "0.2.0"
