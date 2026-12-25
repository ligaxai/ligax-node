"""serve-vllm: LigaX's model server pack for Linux with NVIDIA (engine/SPEC.md).

It wraps vLLM's OpenAI server and adds nothing to it but the pack protocol. vLLM runs with a fixed list of
arguments: the base offline, the adapters named in the request and no others, no route that loads an adapter
(VLLM_ALLOW_RUNTIME_LORA_UPDATING off, R3.2), no remote code, no request logging (an answer or a prompt never
reaches standard error). In its container it has no network and answers on the Unix socket the program names;
without one (tests, a machine outside a container) it answers on 127.0.0.1:<port>.

Only the standard library: the image's own Python and vLLM do the rest.
"""

from __future__ import annotations

import io
import json
import os
import sys

from serve_vllm import server

VERSION = "0.1.1"


def _streams() -> None:
    # -I drops PYTHONIOENCODING and PYTHONUNBUFFERED (SPEC rule 5): UTF-8, one line at a time, ourselves.
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", line_buffering=True)
    sys.stderr = io.TextIOWrapper(sys.stderr.buffer, encoding="utf-8", line_buffering=True)
    sys.stdin = io.TextIOWrapper(sys.stdin.buffer, encoding="utf-8")


def main(argv: list[str]) -> int:
    _streams()
    verb = argv[1] if len(argv) > 1 else ""
    line = sys.stdin.readline()
    try:
        req = json.loads(line) if line.strip() else {}
    except json.JSONDecodeError:
        req = None
    if not isinstance(req, dict):
        server.emit({"t": "error", "code": "bad_request", "message": "the request is not a JSON object"})
        return 1
    if verb == "describe":
        server.emit(
            {
                "t": "describe",
                "name": "serve-vllm",
                "kind": "serve",
                "version": VERSION,
                "adapter_formats": ["peft-safetensors"],
                "base_formats": ["hf"],
            }
        )
        return 0
    if verb == "serve":
        return server.serve(req)
    if verb == "selftest":
        return server.selftest(req)
    server.emit({"t": "error", "code": "bad_request", "message": f"unknown verb {verb!r}"})
    return 1


def run() -> None:
    """main, then an exit that waits for nothing: the thread watching standard input for a stop is blocked
    reading it, and an ordinary exit aborts on that stream's lock."""
    code = main(sys.argv)
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(code)


if __name__ == "__main__":
    run()
