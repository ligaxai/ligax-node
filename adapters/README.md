# ligax-adapters

One adapter, every engine (R6a.4). Converts a LoRA adapter between `mlx-lora` (train-mlx), `peft-safetensors`
(train-torch, Wedge, vLLM) and `gguf-lora` (serve-llamacpp), and **proves** each conversion before writing it.

```sh
ligax-adapters convert --from mlx-lora|peft-safetensors --to peft-safetensors|mlx-lora|gguf-lora \
  --in DIR --out DIR --base DIR [--device cpu|cuda|mps] [--dtype bfloat16|float32]
```

- `--base` is the base's Hugging Face snapshot, with its weights. `--out` must not exist; it ends up holding exactly
  the form's files and `convert.json` (`tool`, `version`, `from`, `to`, `files` with sha256, `llama_cpp_build`,
  `base_model_name_or_path`, `revision`, `base_hashes`, `check`), or nothing.
- Exit 0 prints one JSON line. A failure exits 1 with one JSON line on standard error, `{"code","message"}`: codes
  `bad_input`, `base_mismatch`, `unsupported`, `check_failed`, `failed`. No adapter or data content is ever in it.
- No network, no code from a model folder, safetensors only.

## Why it proves, and how

A wrong strength, a transposed matrix or a layer name PEFT does not know gives **no error** anywhere: the adapter
loads and answers worse. So every conversion goes through PEFT and is checked there (`check.py`), on a fixed prompt
of ours: layer by layer in float32, PEFT's own update must equal the original weights applied by hand with mlx-lm's
formula (no shared code with the PEFT side); the logits must stay within the reference's, allowing for the base
precision's rounding; and the adapter must change the base's answer. A PEFT source's config is never passed on: PEFT
and llama.cpp only see a config this converter wrote, and an uploaded option outside plain LoRA is refused. The tests break a conversion on purpose (half strength, a reshaped instead of transposed matrix, wrong names,
an adapter of zeros) and each one is caught. On a Mac (CI job `mlx-vs-peft` in train-mlx.yml) a test also trains with train-mlx and compares
MLX's own logits against PEFT's.

PEFT options with no counterpart in the other forms (rsLoRA, DoRA, extra modules, per-layer ranks) are refused, not
dropped. Every block must carry the same layers: our trainers train all of them (R6a.3).

`gguf-lora` is made from the proved PEFT form by llama.cpp's own `convert_lora_to_gguf.py`, from the build
serve-llamacpp runs (b13368, checked by commit), and read back: a LoRA adapter, the same alpha, two tensors per layer.

## Image

`package/Dockerfile` (linux/amd64, CPU): Python 3.12 by digest, every package from `requirements-x86_64.lock` by
hash, llama.cpp's converter scripts by commit. Wedge's converter job runs it (lane 1). A base up to 8B checks within
32 GiB in bfloat16.

## Test

```sh
LIGAX_LLAMA_CPP_DIR=/path/to/llama.cpp PYTHONPATH=. python -m pytest -q tests
```
