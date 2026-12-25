"""The serve and selftest verbs: start vLLM, say ready when it answers, stop it on the program's word."""

from __future__ import annotations

import http.client
import json
import os
import shutil
import signal
import socket
import subprocess
import sys
import threading
import time
from collections import deque
from pathlib import Path

GIB = 1 << 30
# vLLM accepts only these as --max-lora-rank; the smallest that holds every adapter's rank is used.
LORA_RANKS = (8, 16, 32, 64, 128, 256, 320, 512)
# The longest message the server takes, unless the base allows less: agents' turns are a few thousand tokens,
# and a longer window only takes memory from the KV cache.
MAX_MODEL_LEN = 16384
# GPU memory left to everything else on the card, and the most vLLM may take of it.
GPU_MARGIN = GIB
MAX_UTILIZATION = 0.92
# The least memory a server is started with. A size in bytes, not a share of the card: on DGX Spark the card is
# the machine's whole memory (128 GB), so a 4B base's declared budget (about 12 GB) is under a tenth of it and a
# floor of 10% refused every small server Wedge declared, the decisions writer first (retire-old-worker live pass).
MIN_SERVE_BYTES = 2 * GIB
# Adapters held on the GPU at once; more wait in CPU memory (--max-cpu-loras) and are swapped in by request.
MAX_GPU_LORAS = 4
# vLLM's tool-call parsers by the base's model_type (vLLM's tool-calling guide): Qwen2.5 and Qwen3 write
# Hermes-style <tool_call> blocks; Llama 3.1/3.2 write JSON. A family not here is refused (tool_parser).
TOOL_PARSERS = {"qwen2": "hermes", "qwen3": "hermes", "qwen3_moe": "hermes", "llama": "llama3_json"}
READY_WAIT = 20 * 60
STOP_WAIT = 25  # inside SPEC's 30 s
TAIL = 64 * 1024


def emit(event: dict) -> None:
    sys.stdout.write(json.dumps({"v": 1, **event}, separators=(",", ":")) + "\n")
    sys.stdout.flush()


class Failure(Exception):
    def __init__(self, code: str, message: str, reason: str = "other") -> None:
        super().__init__(message)
        self.code, self.message, self.reason = code, message, reason


# --- what the machine has ------------------------------------------------------------------------------------


def gpu_memory() -> tuple[int, int] | None:
    """(total, free) bytes of the first GPU this pack sees, read from the driver; None without one."""
    smi = shutil.which("nvidia-smi")
    if not smi:
        return None
    try:
        out = subprocess.run(
            [smi, "--query-gpu=memory.total,memory.free", "--format=csv,noheader,nounits"],
            capture_output=True,
            text=True,
            timeout=30,
            check=True,
        ).stdout
    except (OSError, subprocess.SubprocessError):
        return None
    first = out.strip().splitlines()[:1]
    if not first:
        return None
    try:
        total, free = (int(x.strip()) * (1 << 20) for x in first[0].split(","))
    except ValueError:
        # A GPU that shares the machine's memory (DGX Spark's GB10) has no memory of its own to report:
        # the driver prints [N/A], and what the GPU may use is what the machine has.
        return shared_memory() if "N/A" in first[0] else None
    return total, free


def shared_memory() -> tuple[int, int] | None:
    """(total, available) bytes of the machine's memory, from /proc/meminfo; None when it cannot be read."""
    try:
        lines = Path(os.environ.get("LIGAX_MEMINFO", "/proc/meminfo")).read_text(encoding="utf-8").splitlines()
    except OSError:
        return None
    kib = {}
    for line in lines:
        key, _, rest = line.partition(":")
        parts = rest.split()
        if parts and parts[0].isdigit():
            kib[key] = int(parts[0]) * 1024
    if not kib.get("MemTotal") or "MemAvailable" not in kib:
        return None
    return kib["MemTotal"], kib["MemAvailable"]


def utilization(cap: int | None, total: int, free: int) -> float:
    """The share of the card vLLM may take: within the program's cap and what is free now, less a margin."""
    use = free - GPU_MARGIN
    if cap:
        use = min(use, cap)
    if use < MIN_SERVE_BYTES:
        raise Failure("out_of_memory", "too little GPU memory is free to serve", "low_memory")
    # Rounded down, so the share never comes to more than the budget it was given.
    return int(min(use / total, MAX_UTILIZATION) * 1000) / 1000


def model_len(base: Path) -> int:
    try:
        cfg = json.loads((base / "config.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return MAX_MODEL_LEN
    cfg = cfg.get("text_config", cfg) if isinstance(cfg, dict) else {}
    n = cfg.get("max_position_embeddings") if isinstance(cfg, dict) else None
    return min(n, MAX_MODEL_LEN) if isinstance(n, int) and n > 0 else MAX_MODEL_LEN


def lora_rank(dirs: list[Path]) -> int:
    rank = 0
    for d in dirs:
        try:
            cfg = json.loads((d / "adapter_config.json").read_text(encoding="utf-8"))
        except (OSError, ValueError) as e:
            raise Failure("bad_request", f"an adapter's config cannot be read: {e.__class__.__name__}") from None
        if cfg.get("peft_type") != "LORA" or not isinstance(cfg.get("r"), int):
            raise Failure("bad_request", "an adapter is not a PEFT LoRA")
        if cfg.get("use_dora"):
            raise Failure("bad_request", "vLLM does not serve DoRA adapters")
        rank = max(rank, cfg["r"])
    for r in LORA_RANKS:
        if r >= rank:
            return r
    raise Failure("bad_request", f"a LoRA rank of {rank} is more than vLLM serves")


# --- vLLM -----------------------------------------------------------------------------------------------------


def vllm_env() -> dict[str, str]:
    env = dict(os.environ)
    cache = Path(env.get("LIGAX_EXEC_CACHE", "/var/cache/triton"))
    env.update(
        {
            "HF_HUB_OFFLINE": "1",
            "TRANSFORMERS_OFFLINE": "1",
            "VLLM_NO_USAGE_STATS": "1",
            "DO_NOT_TRACK": "1",
            "VLLM_ALLOW_RUNTIME_LORA_UPDATING": "False",  # no route that loads an adapter (R3.2)
            "VLLM_LOGGING_LEVEL": "WARNING",
            # Compiled kernels must be run from where they are written; /tmp is noexec in the container.
            "VLLM_CACHE_ROOT": str(cache / "vllm"),
            "TRITON_CACHE_DIR": str(cache / "triton"),
            "TORCHINDUCTOR_CACHE_DIR": str(cache / "inductor"),
            "XDG_CACHE_HOME": str(cache / "xdg"),
            "PYTHONUNBUFFERED": "1",
        }
    )
    return env


def tool_parser(base: Path) -> str:
    """vLLM's tool-call parser for the base's family: without one, a chat that carries tools is refused (400),
    and agents chat with tools. A family with no parser here is refused rather than served half-working."""
    try:
        cfg = json.loads((base / "config.json").read_text(encoding="utf-8"))
    except (OSError, ValueError) as e:
        raise Failure("bad_request", f"the base's config cannot be read: {e.__class__.__name__}") from None
    kind = cfg.get("model_type") if isinstance(cfg, dict) else None
    parser = TOOL_PARSERS.get(kind) if isinstance(kind, str) else None
    if parser is None:
        raise Failure("bad_request", f"serve-vllm cannot read tool calls from a {str(kind)[:40]} model")
    return parser


def command(
    base: Path, served: str, listen: dict, util: float, adapters: list[tuple[str, Path]], max_len: int
) -> list[str]:
    vllm = shutil.which("vllm")
    if not vllm:
        raise Failure("failed", "vLLM is not in this pack")
    cmd = [
        vllm, "serve", str(base),
        "--served-model-name", served,
        "--max-model-len", str(max_len),
        "--gpu-memory-utilization", str(util),
        "--enable-auto-tool-choice", "--tool-call-parser", tool_parser(base),
    ]  # fmt: skip
    if "socket" in listen:
        cmd += ["--uds", listen["socket"]]
    else:
        cmd += ["--host", "127.0.0.1", "--port", str(listen["port"])]
    if adapters:
        # A batch mixes at most MAX_GPU_LORAS adapters on the GPU (each takes memory sized by the rank, set
        # aside at start-up); the rest wait in CPU memory, so a set of many does not grow the GPU's share.
        cmd += ["--enable-lora", "--max-loras", str(min(len(adapters), MAX_GPU_LORAS))]
        cmd += ["--max-cpu-loras", str(len(adapters))]
        cmd += ["--max-lora-rank", str(lora_rank([d for _, d in adapters]))]
        cmd += ["--lora-modules", *[f"{name}={d}" for name, d in adapters]]
    return cmd


class Server:
    """One vLLM process group. Its output goes to this pack's standard error; the end is kept to read why it
    failed."""

    def __init__(self, cmd: list[str], listen: dict) -> None:
        self.listen = listen
        self.tail: deque[str] = deque(maxlen=400)
        self.proc = subprocess.Popen(
            cmd,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            env=vllm_env(),
            start_new_session=True,  # its workers are one group, ended together (SPEC rule 6)
            text=True,
            encoding="utf-8",
            errors="replace",
        )
        threading.Thread(target=self._copy, daemon=True).start()

    def _copy(self) -> None:
        assert self.proc.stdout is not None
        for line in self.proc.stdout:
            self.tail.append(line)
            sys.stderr.write(line)

    def conn(self, timeout: float) -> http.client.HTTPConnection:
        if "socket" in self.listen:
            return UnixConnection(self.listen["socket"], timeout)
        return http.client.HTTPConnection("127.0.0.1", self.listen["port"], timeout=timeout)

    def healthy(self) -> bool:
        try:
            c = self.conn(5)
            c.request("GET", "/health")
            ok = c.getresponse().status == 200
            c.close()
            return ok
        except OSError:
            return False

    def wait_ready(self, stop: threading.Event) -> None:
        deadline = time.monotonic() + READY_WAIT
        while time.monotonic() < deadline:
            if self.proc.poll() is not None:
                raise self.failure()
            if stop.is_set():
                raise Failure("stopped", "stopped before the model was ready")
            if self.healthy():
                return
            time.sleep(1)
        raise Failure("failed", "the model was not ready in time")

    def failure(self) -> Failure:
        text = "".join(self.tail)
        if "out of memory" in text.lower() or "no available memory for the cache blocks" in text.lower():
            return Failure("out_of_memory", "the model does not fit in the GPU memory it may use", "low_memory")
        return Failure("failed", f"vLLM ended (exit {self.proc.returncode})")

    def stop(self) -> None:
        if self.proc.poll() is not None:
            return
        try:
            os.killpg(self.proc.pid, signal.SIGTERM)
        except ProcessLookupError:
            return
        try:
            self.proc.wait(STOP_WAIT)
        except subprocess.TimeoutExpired:
            try:
                os.killpg(self.proc.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            self.proc.wait()


class UnixConnection(http.client.HTTPConnection):
    def __init__(self, path: str, timeout: float) -> None:
        super().__init__("model", timeout=timeout)
        self.path = path

    def connect(self) -> None:
        s = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        s.settimeout(self.timeout)
        s.connect(self.path)
        self.sock = s


def watch_stop() -> threading.Event:
    """Set on a stop line, on standard input's end (the program went away) and on SIGTERM (SPEC rule 4)."""
    stop = threading.Event()

    def read() -> None:
        for line in sys.stdin:
            try:
                if json.loads(line).get("t") == "stop":
                    break
            except (ValueError, AttributeError):
                continue
        stop.set()

    threading.Thread(target=read, daemon=True).start()
    signal.signal(signal.SIGTERM, lambda *_: stop.set())
    return stop


def listen_on(req: dict) -> dict:
    sock = req.get("socket")
    if isinstance(sock, str) and sock:
        if os.path.exists(sock):
            os.unlink(sock)  # left by a server that was killed
        return {"socket": sock}
    port = req.get("port")
    if isinstance(port, int) and 0 < port < 65536:
        return {"port": port}
    with socket.socket() as s:  # a free one (tests, the self-test outside a container)
        s.bind(("127.0.0.1", 0))
        return {"port": s.getsockname()[1]}


# --- verbs ----------------------------------------------------------------------------------------------------


def serve(req: dict) -> int:
    stop = watch_stop()
    server = None
    try:
        base = req.get("base") or {}
        path = Path(str(base.get("path", "")))
        if not base.get("repo_id") or not path.is_dir():
            raise Failure("base_missing", "the base is not on this machine")
        adapters: list[tuple[str, Path]] = []
        for a in req.get("adapters") or []:
            if a.get("format") != "peft-safetensors":
                raise Failure("bad_request", "serve-vllm serves peft-safetensors adapters only")
            adapters.append((str(a["name"]), Path(str(a["dir"]))))
        mem = gpu_memory()
        if mem is None:
            raise Failure("no_gpu", "no NVIDIA GPU this pack can use")
        util = utilization(req.get("memory_cap_bytes"), *mem)
        listen = listen_on(req)
        server = Server(command(path, str(base["repo_id"]), listen, util, adapters, model_len(path)), listen)
        server.wait_ready(stop)
        emit({"t": "ready", **listen})
        while not stop.wait(1):
            if server.proc.poll() is not None:
                raise server.failure()
        return 0
    except Failure as f:
        if f.code == "stopped":
            return 0
        emit({"t": "error", "code": f.code, "message": f.message})
        return 1
    finally:
        if server is not None:
            server.stop()


def first_word_ms(server: Server, model: str, tokens: int, max_len: int) -> int:
    """Time to the first streamed word for a message of about `tokens` tokens."""
    words = max(1, min(tokens, max_len - 64))
    body = json.dumps(
        {
            "model": model,
            "stream": True,
            "max_tokens": 4,
            "messages": [{"role": "user", "content": "word " * words + "\nSay hi."}],
        }
    )
    c = server.conn(300)
    start = time.monotonic()
    c.request("POST", "/v1/chat/completions", body=body, headers={"Content-Type": "application/json"})
    res = c.getresponse()
    if res.status != 200:
        raise Failure("failed", f"the measuring chat answered {res.status}")
    while True:
        line = res.readline()
        if not line:
            raise Failure("failed", "the measuring chat streamed nothing")
        if line.startswith(b"data:") and b'"content"' in line:
            ms = int((time.monotonic() - start) * 1000)
            c.close()
            return max(ms, 1)


def selftest(req: dict) -> int:
    stop = watch_stop()
    bases = sorted(
        (b for b in req.get("bases") or [] if isinstance(b, dict) and b.get("path")),
        key=lambda b: float(b.get("params_b") or 0),
    )
    tokens = int(req.get("agent_message_tokens") or 3000)
    run_up_to, word_ms = None, None
    try:
        mem = gpu_memory()
        if mem is None:
            raise Failure("selftest_failed", "No NVIDIA GPU this pack can use.", "no_gpu")
        if not bases:
            raise Failure("selftest_failed", "No base model to test with.", "other")
        for i, b in enumerate(bases):
            emit({"t": "progress", "state": "testing", "progress": round(100 * i / len(bases), 1)})
            path = Path(str(b["path"]))
            try:
                util = utilization(req.get("memory_cap_bytes"), *gpu_memory() or mem)
                listen = listen_on(req)
                max_len = model_len(path)
                server = Server(command(path, str(b["repo_id"]), listen, util, [], max_len), listen)
                try:
                    server.wait_ready(stop)
                    ms = first_word_ms(server, str(b["repo_id"]), tokens, max_len)
                finally:
                    server.stop()
            except Failure as f:
                if f.code == "stopped":
                    raise
                if run_up_to is not None:
                    break  # a larger base did not fit: what the smaller proved stands
                raise Failure("selftest_failed", str(f.message)[:200], f.reason) from None
            run_up_to, word_ms = float(b.get("params_b") or 0), ms
        emit({"t": "progress", "state": "testing", "progress": 100})
        emit({"t": "result", "proved": ["run"], "train_up_to_b": None, "run_up_to_b": run_up_to,
              "first_word_ms": word_ms})  # fmt: skip
        return 0
    except Failure as f:
        if f.code == "stopped":
            emit({"t": "error", "code": "stopped", "message": "stopped"})
            return 1
        emit({"t": "error", "code": "selftest_failed", "reason": f.reason, "detail": f.message[:200]})
        return 1
