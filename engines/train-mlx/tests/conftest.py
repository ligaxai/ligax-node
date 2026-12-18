"""A tiny base model made on the spot: no network, no download, a real chat template and a fast tokenizer."""

from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
import threading
from pathlib import Path

import pytest

PACK = Path(__file__).resolve().parents[1]
TEMPLATE = (
    "{% for m in messages %}<|{{ m['role'] }}|>\n{{ m['content'] }}<|end|>\n{% endfor %}"
    "{% if add_generation_prompt %}<|assistant|>\n{% endif %}"
)


def make_base(folder: Path) -> Path:
    from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers
    import mlx.core as mx
    from mlx.utils import tree_flatten
    from mlx_lm.models import llama
    from transformers import LlamaConfig, PreTrainedTokenizerFast

    folder.mkdir(parents=True, exist_ok=True)
    tok = Tokenizer(models.BPE(unk_token="<unk>"))
    tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tok.decoder = decoders.ByteLevel()
    corpus = [
        f"<|user|> What is {i} plus {i}? <|assistant|> {i} plus {i} is {2 * i}. Question Answer about"
        for i in range(50)
    ]
    tok.train_from_iterator(
        corpus,
        trainers.BpeTrainer(
            vocab_size=400,
            special_tokens=["<unk>", "<s>", "</s>", "<|end|>", "<pad>"],
            initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
        ),
    )
    fast = PreTrainedTokenizerFast(
        tokenizer_object=tok, bos_token="<s>", eos_token="</s>", unk_token="<unk>", pad_token="<pad>"
    )
    fast.chat_template = TEMPLATE
    fast.save_pretrained(folder)
    cfg = LlamaConfig(
        vocab_size=len(fast),
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        max_position_embeddings=512,
        bos_token_id=fast.bos_token_id,
        eos_token_id=fast.eos_token_id,
        pad_token_id=fast.pad_token_id,
    )
    # Made with MLX, not PyTorch (the Mac CI has none): mlx-lm's Llama names its weights as Transformers does.
    cfg.save_pretrained(folder)
    mx.random.seed(0)
    model = llama.Model(llama.ModelArgs.from_dict({**cfg.to_dict(), "model_type": "llama"}))
    mx.save_safetensors(str(folder / "model.safetensors"), dict(tree_flatten(model.parameters())), {"format": "pt"})
    return folder


@pytest.fixture(scope="session")
def base(tmp_path_factory: pytest.TempPathFactory) -> Path:
    return make_base(tmp_path_factory.mktemp("base"))


def chats(path: Path, n: int = 16, secret: str = "") -> Path:
    with path.open("w", encoding="utf-8") as f:
        for i in range(n):
            f.write(
                json.dumps(
                    {
                        "messages": [
                            {"role": "user", "content": f"Question {i} about {secret}?"},
                            {"role": "assistant", "content": f"Answer {i}."},
                        ]
                    }
                )
                + "\n"
            )
    return path


def pack(verb: str, req: dict, stop_on_training: bool = False, timeout: int = 300) -> tuple[list[dict], int, str]:
    """Runs the pack as the program does: verb as the last argument, the request as stdin's first line, and stdin
    kept open (its end means stop). With stop_on_training, sends the stop line once the first training step has finished."""
    env = {k: v for k, v in os.environ.items() if k in ("PATH", "HOME", "TMPDIR", "LANG", "TRAIN_MLX_ALLOW_CPU")}
    env["PYTHONPATH"] = str(PACK)
    env["PYTHONUNBUFFERED"] = "1"
    errlog = tempfile.TemporaryFile(mode="w+")  # noqa: SIM115 - read after the pack ends
    p = subprocess.Popen(
        [sys.executable, "-m", "train_mlx", verb],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=errlog,
        text=True,
        env=env,
    )
    assert p.stdin and p.stdout
    p.stdin.write(json.dumps(req) + "\n")
    p.stdin.flush()
    events: list[dict] = []
    timer = threading.Timer(timeout, p.kill)
    timer.start()
    try:
        for line in p.stdout:
            if not line.strip():
                continue
            e = json.loads(line)
            events.append(e)
            if stop_on_training and e.get("t") == "progress" and e.get("state") == "training" and "step" in e:
                stop_on_training = False
                p.stdin.write('{"v":1,"t":"stop"}\n')
                p.stdin.flush()
            if e.get("t") in ("result", "error", "describe"):
                break
        p.stdin.close()
        rest = p.stdout.read()
        events += [json.loads(x) for x in rest.splitlines() if x.strip()]
        code = p.wait()
    finally:
        timer.cancel()
    errlog.seek(0)
    return events, code, errlog.read()
