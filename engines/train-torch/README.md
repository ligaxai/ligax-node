# train-torch

LigaX's LoRA and QLoRA trainer for `ligax-node`: TRL + PEFT on PyTorch (D15), speaking [`engine/SPEC.md`](../../engine/SPEC.md).

- **Verbs:** `describe`, `selftest` (proves `train` by training a few steps on each base, smallest first), `train`.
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
