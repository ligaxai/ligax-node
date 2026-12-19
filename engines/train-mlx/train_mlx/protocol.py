"""The SPEC's wire: one request line in, JSON event lines out, and a stop that can come at any time.

Standard output carries events and nothing else. Libraries print to it freely (warnings, progress bars), so the
real stream is kept for events and `sys.stdout` is pointed at standard error before anything else is imported.
Standard error is the log the program keeps the end of: it must never hold a prompt, an answer or a training
example (SPEC), so nothing here ever writes request text to it.
"""

from __future__ import annotations

import json
import os
import signal
import sys
import threading
from typing import Any, TextIO

# Every Hugging Face library is told it is offline before it is imported: a pack makes no network calls
# (SPEC rule 7), and a cache must never land in the read-only image.
_OFFLINE = {
    "HF_HUB_OFFLINE": "1",
    "TRANSFORMERS_OFFLINE": "1",
    "HF_DATASETS_OFFLINE": "1",
    "HF_HUB_DISABLE_TELEMETRY": "1",
    "HF_HUB_DISABLE_PROGRESS_BARS": "1",
    "TOKENIZERS_PARALLELISM": "false",
    "WANDB_DISABLED": "true",
    "DO_NOT_TRACK": "1",
    # Transformers 5 fetches compiled "hub kernels" (for example kernels-community/fla for Qwen3.5's linear
    # attention) from the Hub at load time: code from outside the image. Off; models use their PyTorch path.
    "USE_HUB_KERNELS": "NO",
}


class PackError(Exception):
    """Ends a verb with `{"t":"error"}`. `message` is ours, never text from the request or a library."""

    def __init__(self, code: str, message: str, **extra: Any) -> None:
        super().__init__(message)
        self.code, self.message, self.extra = code, message, extra


class Wire:
    def __init__(self, out: TextIO) -> None:
        self._out = out
        self._lock = threading.Lock()
        self._final = False

    def emit(self, t: str, **fields: Any) -> None:
        with self._lock:
            if self._final:
                return  # nothing after the final event (SPEC rule 2)
            line = json.dumps({"v": 1, "t": t, **fields}, ensure_ascii=False, allow_nan=False)
            self._out.write(line + "\n")
            self._out.flush()
            self._final = t in ("result", "error")

    def error(self, e: PackError) -> None:
        self.emit("error", code=e.code, message=e.message, **e.extra)


class Stop:
    """Set by `{"t":"stop"}` on standard input, by standard input ending (the program went away), or by SIGTERM
    (SPEC rule 4). Training looks at it after every step."""

    def __init__(self) -> None:
        self._event = threading.Event()

    def set(self) -> None:
        self._event.set()

    def is_set(self) -> bool:
        return self._event.is_set()

    def watch(self, stdin: TextIO) -> None:
        def read() -> None:
            for line in stdin:
                try:
                    if json.loads(line).get("t") == "stop":
                        break
                except (ValueError, AttributeError):
                    continue  # a line that is not ours is ignored, like an unknown field
            self.set()

        threading.Thread(target=read, name="stop-watch", daemon=True).start()
        if threading.current_thread() is threading.main_thread():
            signal.signal(signal.SIGTERM, lambda *_: self.set())


def take_stdout() -> TextIO:
    """Keep the real standard output for events; everything else that prints goes to standard error."""
    os.environ.update(_OFFLINE)
    os.environ.setdefault("PYTHONIOENCODING", "utf-8")
    real = os.fdopen(os.dup(sys.stdout.fileno()), "w", encoding="utf-8", buffering=1)
    os.dup2(sys.stderr.fileno(), sys.stdout.fileno())
    sys.stdout = sys.stderr
    return real


def take_stdin() -> TextIO:
    """Keep standard input for the request and the stop line, and point the process's own at the null device.

    On Windows, a read waiting on a pipe holds that pipe: anything else that touches it waits until the read ends.
    The stop watch keeps a read waiting for the whole run, and a DLL's C runtime looks at the standard handles as it
    loads, so `import torch` (numpy's DLL) would hang until the stop line came. So the pipe lives on a private
    descriptor that nothing else knows, and fd 0 and the Windows standard input handle become the null device.
    Elsewhere it changes nothing a pack does and keeps libraries from reading the program's input."""
    try:
        private = os.dup(sys.stdin.fileno())
    except (OSError, ValueError, AttributeError):
        return sys.stdin  # no standard input at all: read_request says so
    null = os.open(os.devnull, os.O_RDONLY)
    os.dup2(null, 0)
    os.close(null)
    if sys.platform == "win32":
        import ctypes
        import msvcrt

        ctypes.windll.kernel32.SetStdHandle(-10, msvcrt.get_osfhandle(0))  # STD_INPUT_HANDLE
    sys.stdin = os.fdopen(0, "r", encoding="utf-8", closefd=False)
    return os.fdopen(private, "r", encoding="utf-8")


def read_request(stdin: TextIO) -> dict[str, Any]:
    line = stdin.readline()
    if not line:
        raise PackError("bad_request", "no request on standard input")
    try:
        req = json.loads(line)
    except ValueError:
        raise PackError("bad_request", "the request is not JSON") from None
    if not isinstance(req, dict):
        raise PackError("bad_request", "the request is not an object")
    return req
