"""serve-vllm's own tests, against a stand-in vLLM (tests/fakes): the pack protocol and exactly how vLLM is
started. A real vLLM on a GPU is the conformance pass on a LigaX box (README)."""

from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
PACK = HERE.parent
FAKES = HERE / "fakes"


class Pack:
    """The pack run as the program runs it: `python -I -B -m serve_vllm <verb>`, the request on stdin."""

    def __init__(self, verb: str, req: dict, env: dict | None = None, gpu: bool = True) -> None:
        e = {"PATH": (str(FAKES) + os.pathsep if gpu else "") + os.environ["PATH"], "HOME": tempfile.gettempdir()}
        if not gpu:
            nogpu = Path(tempfile.mkdtemp()) / "bin"
            nogpu.mkdir()
            (nogpu / "vllm").symlink_to(FAKES / "vllm")
            e["PATH"] = str(nogpu) + os.pathsep + os.environ["PATH"]
        e["LIGAX_EXEC_CACHE"] = tempfile.mkdtemp()
        e.update(env or {})
        self.p = subprocess.Popen(
            [sys.executable, "-I", "-B", "-c", f"import sys; sys.path.insert(0, {str(PACK)!r}); "
             "from serve_vllm.__main__ import run; run()", verb],
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE, env=e, text=True,
        )  # fmt: skip
        assert self.p.stdin is not None
        self.p.stdin.write(json.dumps(req) + "\n")
        self.p.stdin.flush()

    def event(self, timeout: float = 30) -> dict:
        assert self.p.stdout is not None
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            line = self.p.stdout.readline()
            if not line:
                break
            ev = json.loads(line)
            assert ev.get("v") == 1, ev
            return ev
        raise AssertionError("no event: " + (self.p.stderr.read() if self.p.stderr else ""))

    def stop(self) -> int:
        assert self.p.stdin is not None
        self.p.stdin.write('{"v":1,"t":"stop"}\n')
        self.p.stdin.flush()
        return self.p.wait(30)


def make_base(root: Path, max_len: int = 40960, kind: str = "qwen3", name: str = "base") -> Path:
    b = root / name
    b.mkdir()
    (b / "config.json").write_text(json.dumps({"model_type": kind, "max_position_embeddings": max_len}))
    return b


def make_adapter(root: Path, name: str, r: int = 16, peft: str = "LORA", dora: bool = False) -> dict:
    d = root / name
    d.mkdir()
    (d / "adapter_config.json").write_text(json.dumps({"peft_type": peft, "r": r, "use_dora": dora}))
    (d / "adapter_model.safetensors").write_bytes(b"x")
    return {"name": name, "format": "peft-safetensors", "dir": str(d)}


def unix_chat(sock: str, model: str) -> tuple[int, str]:
    import http.client
    import socket

    class C(http.client.HTTPConnection):
        def connect(self) -> None:
            self.sock = socket.socket(socket.AF_UNIX)
            self.sock.connect(sock)

    c = C("model", timeout=10)
    tools = [{"type": "function", "function": {"name": "lookup", "parameters": {"type": "object"}}}]
    c.request("POST", "/v1/chat/completions", body=json.dumps({"model": model, "messages": [], "tools": tools}),
              headers={"Content-Type": "application/json"})  # fmt: skip
    r = c.getresponse()
    return r.status, r.read().decode()


class TestServe(unittest.TestCase):
    def setUp(self) -> None:
        # A short folder: a Unix socket's path is limited to about 100 bytes.
        self.root = Path(tempfile.mkdtemp(dir="/tmp", prefix="sv"))
        self.base = make_base(self.root)

    def args(self) -> dict:
        return json.loads((self.base / "args.json").read_text())

    def test_describe_names_a_server_of_peft_adapters(self) -> None:
        p = Pack("describe", {})
        d = p.event()
        self.assertEqual(p.p.wait(10), 0)
        self.assertEqual((d["t"], d["name"], d["kind"]), ("describe", "serve-vllm", "serve"))
        self.assertEqual(d["adapter_formats"], ["peft-safetensors"])

    def test_it_answers_on_the_socket_with_only_the_adapters_it_was_given(self) -> None:
        sock = str(self.root / "chat.sock")
        a1, a2 = make_adapter(self.root, "m-1", r=16), make_adapter(self.root, "m-2", r=40)
        p = Pack("serve", {"v": 1, "base": {"repo_id": "Qwen/Qwen3-1.7B", "path": str(self.base)},
                           "adapters": [a1, a2], "socket": sock, "memory_cap_bytes": 8 << 30})  # fmt: skip
        ready = p.event()
        self.assertEqual(ready, {"v": 1, "t": "ready", "socket": sock})
        status, body = unix_chat(sock, "m-2")
        self.assertEqual(status, 200)
        self.assertIn("data: [DONE]", body)
        self.assertEqual(unix_chat(sock, "m-9")[0], 404)
        self.assertEqual(p.stop(), 0)

        argv, env = self.args()["argv"], self.args()["env"]
        opt = lambda n: argv[argv.index(n) + 1]  # noqa: E731
        self.assertEqual(opt("--uds"), sock)
        self.assertNotIn("--port", argv)
        self.assertEqual(opt("--served-model-name"), "Qwen/Qwen3-1.7B")
        self.assertEqual(opt("--max-loras"), "2")
        self.assertEqual(opt("--max-cpu-loras"), "2")
        self.assertIn("--enable-auto-tool-choice", argv)
        self.assertEqual(opt("--tool-call-parser"), "hermes")  # a Qwen3 base
        self.assertEqual(opt("--max-lora-rank"), "64")  # the smallest vLLM rank that holds r=40
        self.assertEqual(opt("--max-model-len"), "16384")  # the base allows 40960; agents need less
        # 8 GiB of a 24 GiB card: within the program's cap.
        self.assertAlmostEqual(float(opt("--gpu-memory-utilization")), 8 / 24, places=2)
        self.assertEqual(argv[argv.index("--lora-modules") + 1 :], [f"m-1={a1['dir']}", f"m-2={a2['dir']}"])
        self.assertNotIn("--trust-remote-code", argv)
        self.assertEqual(env["VLLM_ALLOW_RUNTIME_LORA_UPDATING"], "False")
        self.assertEqual(env["HF_HUB_OFFLINE"], "1")
        self.assertEqual(env["VLLM_NO_USAGE_STATS"], "1")

    def test_many_adapters_hold_four_on_the_gpu_and_the_rest_in_cpu_memory(self) -> None:
        adapters = [make_adapter(self.root, f"m-{i}") for i in range(6)]
        p = Pack("serve", {"v": 1, "base": {"repo_id": "b", "path": str(self.base)}, "adapters": adapters})
        self.assertEqual(p.event()["t"], "ready")
        self.assertEqual(p.stop(), 0)
        argv = self.args()["argv"]
        self.assertEqual(argv[argv.index("--max-loras") + 1], "4")
        self.assertEqual(argv[argv.index("--max-cpu-loras") + 1], "6")

    def test_a_gpu_that_shares_the_machines_memory_is_sized_from_meminfo(self) -> None:
        # DGX Spark: nvidia-smi prints [N/A] for the GPU's memory; the machine's memory is the GPU's.
        meminfo = self.root / "meminfo"
        meminfo.write_text("MemTotal:       125829120 kB\nMemFree:  1 kB\nMemAvailable:   104857600 kB\n")
        p = Pack("serve", {"v": 1, "base": {"repo_id": "b", "path": str(self.base)}, "adapters": [],
                           "memory_cap_bytes": 30 << 30},
                 env={"FAKE_GPU": "[N/A], [N/A]", "LIGAX_MEMINFO": str(meminfo)})  # fmt: skip
        self.assertEqual(p.event()["t"], "ready")
        self.assertEqual(p.stop(), 0)
        argv = self.args()["argv"]
        self.assertAlmostEqual(float(argv[argv.index("--gpu-memory-utilization") + 1]), 30 / 120, places=2)

    def test_a_small_declared_server_on_a_shared_memory_gpu_is_started(self) -> None:
        # The decisions writer on DGX Spark: a 4B base's budget (8 GB + 4 GiB) is under a tenth of 128 GB.
        meminfo = self.root / "meminfo"
        meminfo.write_text("MemTotal:       127600000 kB\nMemFree:  1 kB\nMemAvailable:   68000000 kB\n")
        cap = 8_000_000_000 + (4 << 30)
        p = Pack("serve", {"v": 1, "base": {"repo_id": "b", "path": str(self.base)}, "adapters": [],
                           "memory_cap_bytes": cap},
                 env={"FAKE_GPU": "[N/A], [N/A]", "LIGAX_MEMINFO": str(meminfo)})  # fmt: skip
        self.assertEqual(p.event()["t"], "ready")
        self.assertEqual(p.stop(), 0)
        argv = self.args()["argv"]
        util = float(argv[argv.index("--gpu-memory-utilization") + 1])
        self.assertLess(util, 0.1)
        self.assertLessEqual(util * 127600000 * 1024, cap)  # rounded down: never above the budget

    def test_the_share_is_rounded_down_never_up(self) -> None:
        sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
        from serve_vllm import server

        total = 128 << 30
        self.assertEqual(server.utilization(int(0.0999 * total), total, total), 0.099)

    def test_less_than_the_floor_free_is_refused_as_low_memory(self) -> None:
        meminfo = self.root / "meminfo"
        meminfo.write_text("MemTotal:       127600000 kB\nMemFree:  1 kB\nMemAvailable:   2500000 kB\n")
        p = Pack("serve", {"v": 1, "base": {"repo_id": "b", "path": str(self.base)}, "adapters": []},
                 env={"FAKE_GPU": "[N/A], [N/A]", "LIGAX_MEMINFO": str(meminfo)})  # fmt: skip
        ev = p.event()
        self.assertEqual((ev["t"], ev["code"]), ("error", "out_of_memory"))

    def test_without_a_socket_it_answers_on_a_local_port(self) -> None:
        p = Pack("serve", {"v": 1, "base": {"repo_id": "b", "path": str(self.base)}, "adapters": []})
        ready = p.event()
        self.assertEqual(ready["t"], "ready")
        self.assertIsInstance(ready["port"], int)
        argv = self.args()["argv"]
        self.assertEqual(argv[argv.index("--host") + 1], "127.0.0.1")
        self.assertNotIn("--enable-lora", argv)
        self.assertEqual(p.stop(), 0)

    def test_the_end_of_standard_input_stops_it(self) -> None:
        p = Pack("serve", {"v": 1, "base": {"repo_id": "b", "path": str(self.base)}, "adapters": []})
        self.assertEqual(p.event()["t"], "ready")
        assert p.p.stdin is not None
        p.p.stdin.close()
        self.assertEqual(p.p.wait(30), 0)

    def test_failures_end_with_an_error_by_name(self) -> None:
        cases = [
            ({"base": {"repo_id": "b", "path": str(self.root / "none")}}, {}, True, "base_missing"),
            ({"base": {"repo_id": "b", "path": str(self.base)}}, {}, False, "no_gpu"),
            ({"base": {"repo_id": "b", "path": str(self.base)}}, {"FAKE_VLLM": "oom"}, True, "out_of_memory"),
            ({"base": {"repo_id": "b", "path": str(self.base)}}, {"FAKE_VLLM": "crash"}, True, "failed"),
            ({"base": {"repo_id": "b", "path": str(self.base)}}, {"FAKE_GPU": "24576, 1024"}, True, "out_of_memory"),
            ({"base": {"repo_id": "b", "path": str(self.base)},
              "adapters": [make_adapter(self.root, "big", r=1024)]}, {}, True, "bad_request"),
            ({"base": {"repo_id": "b", "path": str(self.base)},
              "adapters": [make_adapter(self.root, "ia3", peft="IA3")]}, {}, True, "bad_request"),
            ({"base": {"repo_id": "b", "path": str(self.base)},
              "adapters": [make_adapter(self.root, "dora", dora=True)]}, {}, True, "bad_request"),
            ({"base": {"repo_id": "b", "path": str(make_base(self.root, kind="gemma3", name="g3"))}},
             {}, True, "bad_request"),
            ({"base": {"repo_id": "b", "path": str(self.base)},
              "adapters": [{"name": "g", "format": "gguf-lora", "dir": str(self.root)}]}, {}, True, "bad_request"),
        ]  # fmt: skip
        for req, env, gpu, code in cases:
            with self.subTest(code=code, env=env):
                p = Pack("serve", {"v": 1, "adapters": [], **req}, env=env, gpu=gpu)
                ev = p.event()
                self.assertEqual((ev["t"], ev["code"]), ("error", code), ev)
                self.assertEqual(p.p.wait(30), 1)


class TestSelftest(unittest.TestCase):
    def test_it_proves_run_with_the_largest_base_it_ran_and_measures_the_first_word(self) -> None:
        root = Path(tempfile.mkdtemp(dir="/tmp", prefix="st"))
        (root / "s").mkdir()
        (root / "b").mkdir()
        small, big = make_base(root / "s"), make_base(root / "b")
        p = Pack("selftest", {"v": 1, "agent_message_tokens": 3000, "memory_cap_bytes": 8 << 30,
                              "socket": str(root / "t.sock"),
                              "bases": [{"repo_id": "big", "path": str(big), "params_b": 4},
                                        {"repo_id": "small", "path": str(small), "params_b": 1.7}]})  # fmt: skip
        ev = p.event()
        last = 0.0
        while ev["t"] == "progress":
            self.assertGreaterEqual(ev["progress"], last)
            last = ev["progress"]
            ev = p.event()
        self.assertEqual(p.p.wait(30), 0)
        self.assertEqual(ev["t"], "result", ev)
        self.assertEqual(ev["proved"], ["run"])
        self.assertEqual(ev["run_up_to_b"], 4)
        self.assertIsNone(ev["train_up_to_b"])
        self.assertGreater(ev["first_word_ms"], 0)

    def test_no_gpu_fails_by_name(self) -> None:
        root = Path(tempfile.mkdtemp(dir="/tmp", prefix="st"))
        p = Pack("selftest", {"v": 1, "bases": [{"repo_id": "b", "path": str(make_base(root)), "params_b": 1}]},
                 gpu=False)  # fmt: skip
        ev = p.event()
        self.assertEqual((ev["t"], ev["code"], ev["reason"]), ("error", "selftest_failed", "no_gpu"))
        self.assertEqual(p.p.wait(30), 1)


if __name__ == "__main__":
    unittest.main()
