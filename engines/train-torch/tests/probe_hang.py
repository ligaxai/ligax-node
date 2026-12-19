"""TEMPORARY (Windows CI diagnosis, removed before merge): one tiny train that prints every thread's stack after 150 s."""

import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from tests.conftest import chats, make_base

tmp = Path(tempfile.mkdtemp())
base = make_base(tmp / "base")
req = {"v": 1, "job_id": "j-1", "attempt": 1, "base": {"repo_id": "t/tiny", "revision": "0" * 40, "path": str(base)},
       "method": "lora", "settings": {"epochs": 1, "max_seq_length": 128, "lora_rank": 4},
       "dataset_path": str(chats(tmp / "train.jsonl")), "held_out_path": None, "output_dir": str(tmp / "out"),
       "resume_from": None, "memory_cap_bytes": 1 << 30}
env = {k: v for k, v in os.environ.items() if k in ("PATH", "HOME", "TMPDIR", "LANG", "SYSTEMROOT", "TEMP", "TMP")}
env["PYTHONPATH"] = str(Path(__file__).resolve().parent.parent)
env["PYTHONUNBUFFERED"] = "1"
code = ("import faulthandler,runpy,sys; faulthandler.enable(); faulthandler.dump_traceback_later(150, exit=True); "
        "sys.argv=['train_torch','train']; runpy.run_module('train_torch', run_name='__main__', alter_sys=True)")
# With an argument, the shipped pack's own Python (isolated, as the program runs it) instead of this one.
cmd = [sys.argv[1], "-I", "-c", code] if len(sys.argv) > 1 else [sys.executable, "-c", code]
if len(sys.argv) > 1:
    env.pop("PYTHONPATH")
p = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True, env=env)
p.stdin.write(json.dumps(req) + "\n")
p.stdin.flush()
for line in p.stdout:
    print("EVENT", line.strip()[:300], flush=True)
    if '"t": "result"' in line or '"t":"result"' in line or '"t": "error"' in line or '"t":"error"' in line:
        break
p.stdin.close()
print("exit", p.wait(timeout=60))
