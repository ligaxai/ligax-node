"""`ligax-adapters convert --from F --to T --in DIR --out DIR --base DIR [--device D] [--dtype T]`

Forms: mlx-lora, peft-safetensors, gguf-lora (to only). Every conversion goes through PEFT and is proved there
(check.py); gguf-lora is then made from the proved PEFT form. The out folder is new and ends up holding exactly the
form's files and `convert.json`: {tool, version, from, to, files: [{name, sha256}], llama_cpp_build,
base_model_name_or_path, revision, base_hashes, check}.

Exit 0 on success. Otherwise exit 1 with one JSON line on standard error, {"code", "message"}, and nothing written
to the out folder: no adapter or data content is ever in it.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import sys
import tempfile
from typing import Any

from ligax_adapters import NAME, VERSION
from ligax_adapters.errors import ConvertError

FROM = ("mlx-lora", "peft-safetensors")
TO = ("mlx-lora", "peft-safetensors", "gguf-lora")
_OFFLINE = {
    "HF_HUB_OFFLINE": "1",
    "TRANSFORMERS_OFFLINE": "1",
    "HF_DATASETS_OFFLINE": "1",
    "HF_HUB_DISABLE_TELEMETRY": "1",
    "HF_HUB_DISABLE_PROGRESS_BARS": "1",
    "TRANSFORMERS_VERBOSITY": "error",
    "TOKENIZERS_PARALLELISM": "false",
    "USE_HUB_KERNELS": "NO",
}


class _Args(argparse.ArgumentParser):
    def error(self, message: str) -> None:  # type: ignore[override]
        raise ConvertError("bad_input", "usage: " + message[:160])


def _sha(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def convert(src: str, dst: str, inp: str, out: str, base: str, device: str, dtype: str) -> dict[str, Any]:
    from ligax_adapters import check, forms, gguf

    if src == dst:
        raise ConvertError("bad_input", "--from and --to are the same form")
    for p in (inp, base):
        if not os.path.isdir(p):
            raise ConvertError("bad_input", "--in and --base must be folders")
    if os.path.lexists(out):
        raise ConvertError("bad_input", "--out must not exist yet")
    check.device_ok(device)
    lora = forms.read_mlx(inp) if src == "mlx-lora" else forms.read_peft(inp)

    parent = os.path.dirname(os.path.abspath(out))
    work = tempfile.mkdtemp(prefix=".ligax-adapters-", dir=parent)
    try:
        peft_dir = os.path.join(work, "peft")
        os.makedirs(peft_dir)
        # Written by us from what was read, whatever the source: PEFT and llama.cpp only ever see a config this
        # code wrote, never the uploaded one.
        forms.write_peft(lora, peft_dir, base)
        report = check.prove(lora, peft_dir, base, device=device, dtype=dtype)

        result = os.path.join(work, "out")
        os.makedirs(result)
        if dst == "peft-safetensors":
            for name in forms.PEFT_FILES:
                shutil.copyfile(os.path.join(peft_dir, name), os.path.join(result, name))
            files = list(forms.PEFT_FILES)
        elif dst == "mlx-lora":
            files = forms.write_mlx(lora, result, base)
            # The written mlx form is read back and must be the same adapter the check proved.
            again = forms.read_mlx(result)
            if again.scale != lora.scale or set(again.a) != set(lora.a):
                raise ConvertError("check_failed", "the mlx form did not read back as the same adapter")
        else:
            files = gguf.write(lora, peft_dir, base, result)
        record = {
            "tool": NAME,
            "version": VERSION,
            "from": src,
            "to": dst,
            "files": [{"name": n, "sha256": _sha(os.path.join(result, n))} for n in sorted(files)],
            "llama_cpp_build": gguf.LLAMA_CPP_BUILD if dst == "gguf-lora" else None,
            "base_model_name_or_path": lora.repo_id,
            "revision": lora.revision,
            "base_hashes": forms.base_hashes(base),
            "check": report,
        }
        with open(os.path.join(result, "convert.json"), "w", encoding="utf-8") as f:
            json.dump(record, f, indent=2, sort_keys=True)
        os.replace(result, out)  # whole, or not at all
        return record
    finally:
        shutil.rmtree(work, ignore_errors=True)


def _own_streams() -> tuple[Any, Any]:
    """Keep the real standard output and error for our one line each; whatever a library prints goes nowhere, so
    the job's caller can read standard error as exactly one JSON line."""
    out = os.fdopen(os.dup(1), "w", encoding="utf-8")
    err = os.fdopen(os.dup(2), "w", encoding="utf-8")
    null = os.open(os.devnull, os.O_WRONLY)
    os.dup2(null, 1)
    os.dup2(null, 2)
    os.close(null)
    sys.stdout = sys.stderr = open(os.devnull, "w", encoding="utf-8")  # noqa: SIM115 - for the whole process
    return out, err


def main(argv: list[str]) -> int:
    os.environ.update(_OFFLINE)
    out, err = _own_streams()
    try:
        ap = _Args(prog=NAME, add_help=False)
        sub = ap.add_subparsers(dest="verb", required=True, parser_class=_Args)
        c = sub.add_parser("convert", add_help=False)
        c.add_argument("--from", dest="src", required=True, choices=FROM)
        c.add_argument("--to", dest="dst", required=True, choices=TO)
        c.add_argument("--in", dest="inp", required=True)
        c.add_argument("--out", required=True)
        c.add_argument("--base", required=True)
        c.add_argument("--device", default="cpu", choices=("cpu", "cuda", "mps"))
        c.add_argument("--dtype", default="bfloat16", choices=("bfloat16", "float32"))
        a = ap.parse_args(argv)
        record = convert(a.src, a.dst, a.inp, a.out, a.base, a.device, a.dtype)
        out.write(json.dumps({"ok": True, "files": record["files"], "check": record["check"]}) + "\n")
        return 0
    except ConvertError as e:
        fail = {"code": e.code, "message": e.message}
    except MemoryError:
        fail = {"code": "failed", "message": "the conversion ran out of memory"}
    except BaseException as e:  # noqa: BLE001 - the class name only: a library's message can quote what it read
        fail = {"code": "failed", "message": f"the conversion failed ({type(e).__name__})"}
    finally:
        out.flush()
    err.write(json.dumps(fail) + "\n")
    err.flush()
    return 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
