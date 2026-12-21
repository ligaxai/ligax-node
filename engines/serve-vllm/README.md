# serve-vllm

LigaX's model server pack for Linux with NVIDIA (engine/SPEC.md, M5c). It wraps vLLM's OpenAI server: the base
from a local folder, the PEFT LoRA adapters named in the request and no others, one chat route. In its container
it has no network and answers on the Unix socket the program names (`socket` in the request); without one it
answers on `127.0.0.1:<port>`.

- `describe`: a server of `peft-safetensors` adapters on `hf` bases.
- `serve`: starts vLLM, says `ready` when `/health` answers, stops it on a stop line, the end of standard input or
  SIGTERM, within 25 s. A load or an unload is a restart with the new set (M5-D2): the program drains first.
- `selftest`: starts vLLM on each base from the smallest, measures the first word for a message of
  `agent_message_tokens` tokens, and proves `run` up to the largest base that answered.

How much of the GPU vLLM takes (`--gpu-memory-utilization`) is the program's `memory_cap_bytes`, within what is
free on the card now less 1 GiB, at most 92%. The context is the base's, at most 16,384 tokens.

## Tests

`python3 -m unittest discover -s tests -t .` from this folder: the pack against a stand-in vLLM and
`nvidia-smi` (tests/fakes), so no GPU and no model are needed. CI also runs the conformance suite in socket
mode (`LIGAX_PACK_SOCKET`).

The GPU pass runs on a LigaX box with free GPU memory, against the real image and a pinned base:

    LIGAX_PACK='["docker","run","-i","--rm","--read-only","--network","none","--gpus","all","--tmpfs","/tmp",
      "--tmpfs","/var/cache/triton:exec,mode=1777,size=4g","--shm-size","2g","-v","<base>:<base>:ro",
      "-v","<sock dir>:<sock dir>","<image>@sha256:…"]' \
    LIGAX_PACK_BASE='{"repo_id":"Qwen/Qwen3-1.7B","revision":"…","path":"<base>","params_b":1.7}' \
    LIGAX_PACK_SOCKET=<sock dir>/chat.sock go test ./engine/conformance -run TestPack -v
