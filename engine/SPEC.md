# Engine packs, version 1

An **engine pack** trains or serves models for `ligax-node`. The program never links one in: it runs the pack as a
separate process and speaks to it over standard input and output. A pack can be written in anything (the trainers
are Python, `serve-llamacpp` wraps a native server), and a pack that misbehaves cannot take the program down.

| Pack | Kind | Systems | Owner |
|---|---|---|---|
| `train-torch` | train | Linux, Windows (NVIDIA) | lane 1 |
| `serve-vllm` | serve | Linux with NVIDIA (LigaX's own boxes first) | lane 1 |
| `train-mlx` | train | macOS (Apple silicon) | lane 2 |
| `serve-llamacpp` | serve | Linux, Windows, macOS | lane 2 |
| `train-decision` | train | Linux, LigaX's own machines only (the pool list) | LigaX, private |

[`conformance`](conformance/) checks a pack against this page. Every pack must pass it before it ships. A trainer that is
not a chat LoRA is checked with its own method and dataset, and a base-free one with no base
(`Options.Method`, `Dataset`, `BaseFree`, `Stepless`; `LIGAX_PACK_METHOD`, `LIGAX_PACK_DATASET`,
`LIGAX_PACK_BASE_FREE`, `LIGAX_PACK_STEPLESS` for `TestPack`).

## Running a pack

`<pack command> <verb>`, and the request as the **first line** of standard input, which then stays open for
control lines (rule 4). Standard output is **JSON lines**: one event per line, each with `"v": 1` and a type `t`. Standard error is the pack's own log; the program
keeps the last part of it for "what went wrong", so it must never hold a prompt, an answer or a training example.

A pack comes whole, with its own runtime, so there is no setup step and nothing it downloads itself. On Linux a
pack is a container image, pulled by digest from LigaX's public registry, whose path is built into the program;
it runs as a user that is not root, read-only, with no extra rights, no Docker socket and, for trainers, no
network (R5.5). Where a container cannot reach the GPU (a Mac, Windows), a pack is a native folder with its own
Python, shipped as a release archive.

How the program runs a container pack (`internal/runs`): `docker run -i --rm --pull never` by digest, as the
program's own user, `--read-only`, `--network none`, `--cap-drop ALL`, `--security-opt no-new-privileges`, a
`noexec` tmpfs at `/tmp` and an `exec` tmpfs only at `/var/cache/triton` (Triton compiles kernels there), the GPUs
when the machine has NVIDIA ones, and three folders at the same paths inside: the base read-only, the run's data
read-only, and the run's output folder, the only one it can write (a base-free run, `"base": null`, has no base
folder). The image is pulled ahead of the run, never by it.
How the program runs a native pack (`internal/runs/native.go`): the pack is named
`<archive>@sha256:<64 hex>`, the archive (`.tar.gz`, or `.zip` for Windows) already in the state folder's `packs/`,
or fetched by the program from the release address when the signed release list names it, read up to its listed
size and kept only with its listed hash ([`docs/release-list.md`](../docs/release-list.md)). Its hash is checked, then it is unpacked
under caps on bytes and entries. The archive holds one folder named for the pack, with `pack.json` in it:
`{"name", "version", "target", "command"}`, where `name` is the folder's name and the start of the archive's name,
`target` is `<GOOS>-<GOARCH>` or that and a build (`darwin-arm64-metal`, `windows-amd64-cuda13`), and `command[0]`
is a file in the pack (backslashes read as slashes). Refused: absolute paths, `..`, drives and stream names, hard
links and special files, links that point up or out of their folder (and any link in a Windows pack), anything
written through a link, and a Mac's `._` metadata entries (archive with `COPYFILE_DISABLE=1`). Setuid, setgid and
sticky bits are dropped, entry times kept, and the unpacked tree is made read-only; before every run it is checked
file by file against what was unpacked, and unpacked again on any change, so a pack must never write inside itself
(a Python pack runs `python -I -B`: `-I` drops `PYTHONDONTWRITEBYTECODE`, so `-B` is what stops bytecode). The pack runs as the program's own user. On a Mac it starts through
`ligax-node pack-exec`, which records its pid (so a pack left by a program that was killed is ended by the next
one), moves into the run's output folder and runs it in a sandbox: no network at all (not even listening), no system service but the Metal shader compiler
(services run outside the sandbox; some make requests for their caller), nothing started outside the sandbox
(`open`, LaunchServices, Apple events), writing only to the run's output folder and the temp folder (the
folder itself cannot be moved), and nothing of the home or state folders beyond the pack and the run's own folders.
A server (`serve`, and a server's `selftest`) binds no port there: the sandbox can pin a port but not its
address, and a connection taken on every address would stay open after the listener closed. Instead
`pack-exec` opens `127.0.0.1:<port>` itself and passes it down: the pack answers on the socket whose number is
in `LIGAX_LISTEN_FD`, and refuses it unless it is that address. A server the pack runs behind its own
(llama-server) listens on the Unix socket named in `LIGAX_INNER_SOCKET`, the only socket the sandbox lets it
open. On Windows the program does the same without a sandbox: it opens `127.0.0.1:<port>` and the pack
inherits it (`LIGAX_LISTEN_FD` is then the socket's handle: `runs.OpenServePort`, `engine.Pack.Listener`), and
it names a Unix socket for the inner server in `LIGAX_INNER_SOCKET` (`runs.Native.InnerSocket`), so a Windows
pack binds no TCP port either (from lane 1's M5, which starts serving on customer machines; until then no
Windows machine serves). Without these
variables (Linux, where a pack is a container, and tests) a pack binds `127.0.0.1:<port>` and its inner
server's port itself. On Windows it runs in a Job Object that ends with the program, with a
memory limit, but with the service account's rights and network: Windows is the weakest of the three (R6a.7).
Either way, the digest or hash a machine may run comes from the **release list signed with the release key**
(M8), never from anything Wedge's order key signs: a taken-over Wedge can switch a pairing of engine and
hardware off (R1.4), but cannot choose or downgrade the code that runs.

Rules:

1. Unknown fields in the request are ignored. Unknown event types are ignored by the program.
2. Every run of `selftest`, `train` and `merge` ends with **exactly one** final event, `result` or `error`, and nothing
   after it. Exit code 0 with `result`, non-zero with `error`. Exiting without a final event is reported as
   `error` `crashed`.
3. `progress` never goes down within one run and stays within 0–100.
4. **Stop** is the line `{"v":1,"t":"stop"}` on standard input, the same on every system. Standard input
   reaching its end (the program went away) also means stop, so a pack never outlives the program. `SIGTERM` means
   the same where it exists. The pack stops within **30 s**: a resumable trainer first saves and reports a
   `checkpoint` of its last finished step, without waiting for the step in progress (before its first step it has
   nothing to save and reports none); then it ends with `error` `stopped`. After 30 s the program kills it.
5. Write every line at once and in UTF-8: a Python pack runs unbuffered (`PYTHONUNBUFFERED=1`) with
   `PYTHONIOENCODING=utf-8`, and writes no bytecode (`PYTHONDONTWRITEBYTECODE=1`), which the program sets; a pack
   that runs Python with `-I` loses these, so it opens its own streams as UTF-8, line-buffered, and passes `-B`. A pack gets only a short list of environment variables
   (`PATH`, `HOME`, `USER`, locale, temp folders, `CUDA_VISIBLE_DEVICES`, `LD_LIBRARY_PATH`, and on Windows
   `SYSTEMROOT`, `WINDIR`, `COMSPEC`), never the program's own tokens.
6. **Everything a pack starts belongs to it.** The program starts each pack in its own process group (on Windows, a Job Object
   with kill-on-close, from M3) and, when the pack ends or is killed, ends the whole group. A worker the pack started never outlives
   it, so memory is always given back.
7. Paths in requests are local and already exist; the program downloads and checks files before it starts a pack.
   A pack makes no network calls, except that a server answers on `127.0.0.1` only.
8. The memory a pack may use is `memory_cap_bytes`, sent in every `selftest`, `train`, `merge` and `serve` request. A trainer applies it inside its framework (on PyTorch,
   `torch.cuda.set_per_process_memory_fraction`), so it fails with `out_of_memory` before the machine runs short.
   The program's own memory guard (R1.11) is the second line, not the first.

## Verbs

### `describe`

Request `{}`. One event, then exit 0:

```json
{"v":1,"t":"describe","name":"train-torch","kind":"train","version":"0.1.0",
 "adapter_formats":["peft-safetensors"],"base_formats":["hf"],"methods":["lora","qlora"],"resumable":true}
```

`kind` is `train` or `serve`. `methods` is for trainers only. `builds` (trainers, optional) lists the kinds its
`merge` verb makes on this machine, `merged` and/or `compact`, proved by what the pack holds (compact needs
llama.cpp), never assumed; a trainer without it has no `merge` verb. `base_formats` says what a base must be for this
pack: `hf` (a Hugging Face folder of safetensors) or `gguf` (one GGUF file, which the program passes as
`base.path`). The program prepares a base in a format the pack names; a pack that omits it means `hf`.

### `selftest`

What the machine can do, **proved by doing it**, never guessed from the GPU's name.

```json
{"v":1,"bases":[{"repo_id":"Qwen/Qwen3-1.7B","revision":"…","path":"/…","params_b":1.7}],
 "agent_message_tokens":3000,"memory_cap_bytes":12884901888}
```

`progress` events while it runs, then:

```json
{"v":1,"t":"result","proved":["run","train"],"train_up_to_b":4,"run_up_to_b":14,"first_word_ms":850}
```

- `proved` lists only what it did. A trainer proves `train`, a server proves `run`.
- `train_up_to_b` / `run_up_to_b`: the largest base, in billions of parameters, it trained or ran in this test,
  so never more than the largest `params_b` it was given. Required for what it proved, `null` otherwise. One
  exception: a trainer that proved only methods that use no base (train-decision's LightGBM, when no decider base
  could be tried) proved `train` with `train_up_to_b` `null`, since it trained no base. Wedge reads that as "no
  base proved" and must place only base-free runs on it; the conformance suite allows it only when told the method
  is base-free.
- `first_word_ms`: time to the first word for a message of `agent_message_tokens` tokens, measured, servers only.
  Whether that is quick enough for agents is Wedge's call (`quick_enough_for_agents`), not the pack's.
- On failure: `{"t":"error","code":"selftest_failed","reason":"no_gpu","detail":"…"}` with `reason` one of
  `driver_too_old`, `no_gpu`, `low_memory`, `low_disk`, `no_network`, `other`; `detail` at most 200 characters.

### `train` (trainers)

```json
{"v":1,"job_id":"j-1","attempt":2,"base":{"repo_id":"Qwen/Qwen3-4B","revision":"…","path":"/…"},
 "method":"lora","settings":{"epochs":2,"learning_rate":0.0002},"dataset_path":"/…/train.jsonl",
 "held_out_path":"/…/held.jsonl","output_dir":"/…/out","resume_from":null,"memory_cap_bytes":17179869184}
```

The dataset is chat JSON lines (`{"messages":[{"role","content"}…]}`) for a language-model trainer; a trainer of
another kind names its own (train-decision reads one train bundle, a single JSON line). A setting the trainer does
not know is an error `bad_request`, never ignored, because a silently dropped setting trains the wrong model.

`base` is `null` for a method that uses no base (LightGBM): the order's `base` was null, so the program fetched and
mounted none. A method that needs a base and is sent `null` ends with `base_missing`; one that uses none and is
sent a base ends with `bad_request`. Whether a method uses a base is the pack's to know, not the program's.

Events:

| `t` | Fields |
|---|---|
| `progress` | `state` (`preparing`, `training`, `saving`), `progress`, `message`, `step`, `total_steps` |
| `metric` | `step` and any of `loss`, `eval_loss`, `learning_rate`, `epoch`, `tokens_seen` |
| `checkpoint` | `dir`, `step`: a saved state `resume_from` can start from, **on the same machine only** (R1.10) |
| `result` | `adapter`: `{"format","dir","files":[…]}`, and `train_loss`, `eval_loss`, `tokens_seen` |
| `error` | `code`, `message` |

`files` are plain names in `dir`, inside `output_dir`, each ending in `.safetensors` or `.json`, plus the exact
names a format adds below (`decision-lightgbm`: `model.txt`). The program refuses any other name, so the run fails
and nothing is stored. A trainer with no steps (one LightGBM fit) reports `training` progress with no `step`, and
is not resumable.

`resume_from` names a `checkpoint` `dir` from an earlier attempt on this machine. The run goes on from that step.

### `merge` (trainers that list `builds`)

A trained adapter folded into its base and exported, for Wedge's "Full" and "Compact" builds (`build.start` in
[`protocol/SPEC.md`](../protocol/SPEC.md)). One run, no checkpoint: a merge stopped part way starts again.

```json
{"v":1,"job_id":"j-1.build-merged","attempt":1,"kind":"merged",
 "base":{"repo_id":"Qwen/Qwen3-4B","revision":"…","path":"/…"},
 "adapter":{"format":"peft-safetensors","dir":"/…"},"output_dir":"/…/out","memory_cap_bytes":17179869184}
```

- `merged`: the base at 16 bits (bf16 where the GPU has it natively, else fp16) with the adapter merged in, saved as
  safetensors shards of at most 5 GB, with the base's config and tokenizer. Output format `merged-safetensors`.
- `compact`: the merged model converted by llama.cpp and quantized to q4_k_m: one file, `model-q4_k_m.gguf`. Output
  format `gguf`. A pack that cannot make it ends with `unsupported_kind` before loading anything.
- The base loads **whole onto the GPU** (`device_map={"": 0}` on PyTorch), never partly on the CPU: a placement by
  the GPU's free memory spills layers to the CPU on a machine whose GPU shares its memory. A merge always runs on the
  16-bit base, whatever method trained the adapter.
- The adapter is read from `adapter.dir`, read-only; only `peft-safetensors` is merged. An unknown `kind` is
  `bad_request`.

Events: `progress` (`state` `building` or `saving`), then `result`
`{"output": {"format", "dir", "files": […]}}` or `error`. `files` are plain names in `dir`, inside `output_dir`, each
ending in `.safetensors`, `.json`, `.txt`, `.model` or `.jinja` (merged), or `.gguf` (compact); anything else the
pack writes it removes first (transformers writes a README). The program refuses any other name, a file outside the
output folder, and the wrong format for the kind.

### `serve` (servers)

```json
{"v":1,"base":{"repo_id":"…","revision":"…","path":"/…"},"adapters":[{"name":"m-1","format":"peft-safetensors",
 "dir":"/…"}],"port":9412,"memory_cap_bytes":…}
```

`port` is free when it is sent (on a Mac and on Windows, already open: `LIGAX_LISTEN_FD` above). The pack prints `{"v":1,"t":"ready","port":9412}` once, when it answers, then keeps running.
On Linux a server is a container with no network, so the program sends `"socket": "/…/chat.sock"` instead of
`port`: a path in a folder mounted for the pack, read-write, the only one it can write. The pack answers there and
binds no port, and prints `{"v":1,"t":"ready","socket":"/…/chat.sock"}`. A server's `selftest` gets the same
`socket` and measures through it. Each adapter's `dir` is mounted read-only; the pack serves those adapters and
no others, each as `model` = its `name`, and the base as its `repo_id`. It serves the OpenAI chat route
`POST /v1/chat/completions` (streaming, tool calls) on `127.0.0.1:<port>` and nothing the program does not need: no
route that loads an adapter from a path a caller names. A chat that carries `tools` is answered, never refused: agents
chat with tools, and the conformance suite's chat carries one. A base whose tool calls the pack cannot read is
refused at start (`bad_request`), not served half-working. On stop it lets running answers finish, up to the 30 s.

## Adapter formats

| Name | What it is |
|---|---|
| `peft-safetensors` | `adapter_model.safetensors` + `adapter_config.json`, as Hugging Face PEFT writes them |
| `mlx-lora` | `adapters.safetensors` + `adapter_config.json`, as mlx-lm writes them |
| `gguf-lora` | a llama.cpp LoRA in GGUF |
| `decision-gemma-lora` | train-decision's Gemma LoRA of a Strands Decider checkpoint: `adapter.safetensors`, `metrics.json`, `predictions.json` |
| `decision-lightgbm` | train-decision's LightGBM model, no base: `model.txt` (LightGBM's own text format), `features.json`, `metrics.json`, `predictions.json` |

The two decision formats are what a pack writes and the program stores; no pack serves them (decision serving is
off), so `adapter.load` and `build.start` refuse both.

Converting between them is a separate, tested step (lane 2 R6a.4); a pack only names what it writes and reads.

## Error codes

`bad_request`, `base_missing`, `unsupported_method`, `unsupported_kind` (a `merge` of a kind the pack does not
make here), `out_of_memory`, `stopped`, `selftest_failed`, `no_gpu`, `failed`, and `crashed` (set by the program, never by a pack). `no_gpu` ends a `train` of a pack built for a GPU
this machine does not have, or cannot use (no driver): by name, before anything touches the GPU, never a crash. The
same pack's `selftest` fails first with reason `no_gpu` (or `driver_too_old`), so the program does not place it here.
