"""Fail if the Windows lock lost torch's CUDA libraries (run before packaging; see requirements-win.in).

uv 0.13.5 evaluates platform_machine as "x86_64" for x86_64-pc-windows-msvc, while torch and cuda-toolkit gate
their Windows wheels on "AMD64"; a lock compiled from requirements.in alone silently drops every one of them.
So every pin in requirements-win.in must be in the lock at the same version, CUDA runtime and cuBLAS included.
"""

import re
import sys
from pathlib import Path

here = Path(__file__).resolve().parent.parent
pin = re.compile(r"^([A-Za-z0-9_.\-]+)(?:\[[^\]]*\])?==([^\s;\\]+)")


def pins(path: Path) -> dict[str, str]:
    out = {}
    for line in path.read_text().splitlines():
        m = pin.match(line.strip())
        if m:
            out[m.group(1).lower().replace("_", "-")] = m.group(2)
    return out


want, lock = pins(here / "requirements-win.in"), pins(here / "requirements-win-amd64.lock")
bad = [f"{n}=={v} (lock: {lock.get(n, 'missing')})" for n, v in sorted(want.items()) if lock.get(n) != v]
bad += [f"{n} (missing)" for n in ("nvidia-cuda-runtime", "nvidia-cublas", "nvidia-cudnn-cu13") if n not in lock]
if bad:
    sys.exit("requirements-win-amd64.lock does not match requirements-win.in:\n  " + "\n  ".join(bad))
print(f"Windows lock carries all {len(want)} pins of requirements-win.in")
