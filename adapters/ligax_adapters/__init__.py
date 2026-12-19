"""ligax-adapters: one adapter, every engine (R6a.4).

Converts a LoRA adapter between the forms LigaX's engines read: `mlx-lora` (train-mlx, on a Mac), `peft-safetensors`
(train-torch, Wedge, vLLM) and `gguf-lora` (serve-llamacpp). A wrong strength or a wrong layer name gives no error
anywhere downstream, only worse answers, so every conversion to or from PEFT is proved before it is written out:
the converted adapter must answer as the original does, and differently from the base (`check.py`).

Runs as Wedge's converter job (lane 1 wires it). No network, no code from a model folder, safetensors only.
"""

NAME = "ligax-adapters"
VERSION = "0.1.0"
