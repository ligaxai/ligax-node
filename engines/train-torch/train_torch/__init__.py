"""train-torch: LigaX's LoRA and QLoRA trainer for ligax-node, speaking engine/SPEC.md.

TRL + PEFT on PyTorch (D15: Apache-2.0, no Unsloth). The program starts it as `<command> <verb>` and sends the
request as the first line of standard input; the pack answers with JSON lines on standard output only.
"""

NAME = "train-torch"
VERSION = "0.1.0"
