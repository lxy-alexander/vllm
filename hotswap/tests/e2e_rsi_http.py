"""The trial runtime over HTTP (python -m vllm_hotswap.rsi), eager, 1 GPU.

Run against a copy of the vLLM sources (PYTHONPATH). Prints a JSON summary on
the last line.
"""

import difflib
import json
import os
import signal
import subprocess
import sys
import time
import urllib.error
import urllib.request

import vllm

ROOT = os.path.dirname(os.path.dirname(vllm.__file__))
QWEN3 = "vllm/model_executor/models/qwen3.py"
FWD_OLD = "        return hidden_states\n\n    def compute_logits(\n"
PORT = int(os.environ.get("RSI_PORT", "8791"))


def call(path, body=None):
    req = urllib.request.Request(
        f"http://127.0.0.1:{PORT}{path}",
        data=None if body is None else json.dumps(body).encode(),
        method="GET" if body is None else "POST")
    try:
        with urllib.request.urlopen(req, timeout=600) as r:
            return r.status, json.loads(r.read())
    except urllib.error.HTTPError as e:
        return e.code, json.loads(e.read())


def main():
    src = open(os.path.join(ROOT, QWEN3)).read()
    new = src.replace(FWD_OLD, "        hidden_states = hidden_states * 1\n" + FWD_OLD)
    diff = "".join(difflib.unified_diff(src.splitlines(True), new.splitlines(True),
                                        f"a/{QWEN3}", f"b/{QWEN3}"))
    journal = os.path.join(os.environ.get("TMPDIR", "/tmp"), "rsi_http.jsonl")
    ev = {"repeats": 2, "workloads": [
        {"name": "decode", "num_prompts": 16, "input_len": 32, "output_len": 32}],
          "holdout": [{"name": "h", "num_prompts": 16, "input_len": [16, 256],
                       "output_len": [8, 32]}]}
    proc = subprocess.Popen(
        [sys.executable, "-m", "vllm_hotswap.rsi", "--model", "Qwen/Qwen3-0.6B",
         "--llm", json.dumps({"enforce_eager": True, "gpu_memory_utilization": 0.3,
                              "max_model_len": 2048}),
         "--eval", json.dumps(ev), "--port", str(PORT), "--journal", journal],
        stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
        start_new_session=True)
    checks, out = {}, {}
    try:
        for line in proc.stdout:
            if line.startswith("RSI_READY"):
                break
        else:
            raise RuntimeError("the server exited before it was ready")
        code, st = call("/status")
        checks["status"] = code == 200 and st["model"] == "Qwen/Qwen3-0.6B"
        code, pv = call("/preview", {"diff": diff})
        checks["preview"] = code == 200 and pv["predicted_action"] == "python"
        code, tr = call("/trial", {"diff": diff, "label": "http"})
        out["trial"] = tr
        checks["trial"] = code == 200 and tr["verdict"] == "same"
        code, bad = call("/trial", {"files": {"vllm_hotswap/rsi.py": ""}})
        checks["denied"] = code == 400 and "not in allow" in bad["error"]
        code, acc = call("/accept", {"id": tr["id"]})
        out["accept"] = acc
        checks["accept"] = code == 200 and acc["status"] == "accepted"
        checks["accepted_on_disk"] = open(os.path.join(ROOT, QWEN3)).read() == new
    finally:
        os.killpg(proc.pid, signal.SIGTERM)
        try:
            proc.wait(60)
        except subprocess.TimeoutExpired:
            os.killpg(proc.pid, signal.SIGKILL)
        open(os.path.join(ROOT, QWEN3), "w").write(src)
    out["checks"] = checks
    out["all_ok"] = all(checks.values())
    print(json.dumps(out, default=str))


if __name__ == "__main__":
    main()
