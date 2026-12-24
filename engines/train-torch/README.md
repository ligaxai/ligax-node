# train-torch

LigaX's LoRA and QLoRA trainer for `ligax-node`: TRL + PEFT on PyTorch (D15), speaking [`engine/SPEC.md`](../../engine/SPEC.md).

- **Verbs:** `describe`, `selftest` (proves `train` by training a few steps on each base, smallest first), `train`,
  and `merge` (a trained adapter folded into its 16-bit base and saved as safetensors, `merged`; or converted to one
  q4_k_m GGUF file, `compact`, only where the image carries llama.cpp at `/opt/llama.cpp`, which `describe`'s
  `builds` says). The base loads whole onto the GPU (`device_map={"": 0}`), never partly on the CPU.
- **Methods:** `lora`, `qlora` (NVIDIA only). `full` and the PEFT initialisations with an open advisory are refused.
- **Settings:** exactly Wedge's `TrainingSettings`: `epochs`, `learning_rate`, `max_seq_length`, `lora_rank`,
  `max_steps`, `train_on_responses_only`, `early_stopping_patience`. Anything else is `bad_request`.
- **Loss on answers only:** the mask is built from the base's own chat template, turn by turn.
- **Stop and resume (R1.10):** a stop saves and reports a checkpoint of the last finished step, without waiting for the
  running one (nothing before the run's first new step). `resume_from` must
  be a checkpoint inside the run's own output folder: a checkpoint holds pickled optimizer state, so nothing else is
  ever loaded. A stopped and resumed run trains like one never stopped: a held-out pass the stop skipped (to save in
  time) is owed, and the resumed run does it before its next step; early stopping's patience count is kept in the
  checkpoint and restored.
- **Privacy:** standard output carries events only; no request text reaches standard error or an error message.
- **Versions and advisories:** [`PINNED`](PINNED).

## Test

```sh
# Pack tests on CPU, with a tiny base made on the spot
PYTHONPATH=. python -m pytest -q tests

# The conformance suite (from the repository root); on a machine with no GPU the self-test fails honestly
LIGAX_PACK='["python","-m","train_torch"]' LIGAX_PACK_BASE='{"repo_id":"…","revision":"…","path":"/…","params_b":0.6}' \
LIGAX_PACK_ENV='["PYTHONPATH=engines/train-torch"]' LIGAX_PACK_ALLOW_SELFTEST_FAILURE=1 \
go test ./engine/conformance -run TestPack -v
```

On a GPU machine, run the same suite against the image (without `LIGAX_PACK_ALLOW_SELFTEST_FAILURE`).
Running from source on a GPU also needs a C compiler and Python's headers (`gcc` and `python3.12-dev` on Debian or
Ubuntu): Triton compiles a small launcher the first time it touches the GPU. The image installs both.

## Windows (R6a.2)

The same pack runs natively on Windows 11 with an NVIDIA card: no WSL2, nothing installed by the person.
`package/package-windows.sh OUT` (Git Bash on Windows) builds `train-torch-<version>-windows-amd64-cuda13.zip`: a
standalone Python ([`PINNED`](PINNED)), every dependency from `requirements-win-amd64.lock` by hash (torch's CUDA 13.2
build: NVIDIA driver R580 or later), train_torch, and `pack.json`, whose command is
`python\python.exe -I -m train_torch`. There is no SIGTERM on Windows: a stop is the stop line or standard input
ending, and the program's Job Object ends Python with the pack. CI (`train-torch-windows.yml`) runs the tests and the
conformance suite on Windows, then the packaged pack through the suite on the CPU; the GPU pass is M10.
