# train-mlx

LigaX's LoRA and QLoRA trainer for Macs with Apple silicon (macOS 15 or later), for `ligax-node`: mlx-lm (MIT) on
MLX, speaking [`engine/SPEC.md`](../../engine/SPEC.md) (R6a.3).

It mirrors [train-torch](../train-torch) on purpose, so the same data gives the same kind of adapter on either (AT-15):

- **Settings, refusals, data:** `request.py` and `data.py` are train-torch's, word for word. Exactly Wedge's
  `TrainingSettings`; anything else is `bad_request`. The loss falls on the answers only, marked from the base's own
  chat template.
- **Training:** every layer of the model (mlx-lm's own default is the last 16), every linear layer in a block,
  alpha = 2 × rank (`scale` 2.0), dropout 0.05, batch 2 × accumulation 4, seed 3407, AdamW with bias correction and
  no decay, the learning rate falling to 0, gradients clipped at 1. `qlora` holds the base in 4 bits.
  Mixture-of-experts bases are refused: there is no PEFT form to convert them to.
- **Stop and resume (R1.10):** a stop lands between micro-batches; the last finished step is saved (adapter,
  optimizer, progress: safetensors and JSON only) and reported. `resume_from` must be a checkpoint in the run's own
  folder, made with the same settings, base and data.
- **Memory:** MLX's limit is the program's cap less 1.5 GiB for the rest of the process (half the cap when it is
  small), its cache of freed buffers is off, and the peak is checked against that limit after every micro-batch, so
  the run ends with `out_of_memory` before the Mac runs short.
- **Output:** `mlx-lora` (`adapters.safetensors`, `adapter_config.json`), naming the base by repo and revision. Wedge's
  converter job turns it into PEFT and GGUF with [`adapters/`](../../adapters), proving the answers match (R6a.4).
- **Package:** `package/package.sh OUT` builds `train-mlx-<version>-darwin-arm64-metal.tar.gz`: a standalone Python
  ([`PINNED`](PINNED)), every dependency from the hash-locked `requirements-macos-arm64.lock`, and the `train-mlx`
  command. Nothing is installed on a customer's Mac. Signing and notarisation come in the release workflow (D16).

## Test

```sh
# Pack tests, with a tiny base made on the spot
PYTHONPATH=. python -m pytest -q tests

# The conformance suite (from the repository root)
LIGAX_PACK='["python","-m","train_mlx"]' LIGAX_PACK_BASE='{"repo_id":"t/tiny","revision":"r","path":"/…","params_b":0.001}' \
LIGAX_PACK_ENV='["PYTHONPATH=engines/train-mlx"]' go test ./engine/conformance -run TestPack -v
```

A Mac with no usable GPU (a CI virtual machine) trains on MLX's CPU only when `TRAIN_MLX_ALLOW_CPU=1` is set, for
tests; the program never sets it, and the self-test still says `no_gpu` there.
