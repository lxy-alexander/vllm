"""Supervisor: a reload that kills the server is undone by a restart.

usage: CUDA_VISIBLE_DEVICES=N python e2e_supervisor.py   (PYTHONPATH should
point at a vllm copy: the test edits its qwen3.py)

1. vllm serve runs under `python -m vllm_hotswap.supervisor`.
2. An edit makes the worker process exit (as a CUDA illegal memory access
   would) on a prompt with a rare token; dummy batches never hit it, so the
   reload commits. The next such request kills the server.
3. The supervisor restarts it on the code from before the reload: the same
   prompt now completes as before the edit, the file on disk still holds the
   edit, a reload does not apply it again (quarantined), crashes.jsonl blames
   the reload.
4. A change only a restart can apply (the scheduler's __init__), reloaded with
   restart=True: the server stops and the supervisor starts it again, not as a
   crash, still on the pre-crash qwen3.py (its quarantined version is still on
   disk).
"""

import json
import os
import shutil
import signal
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request

import vllm

import signal as _signal  # noqa: E402

# a timeout or kill runs the finally blocks that restore edited sources
_signal.signal(_signal.SIGTERM, lambda *_: sys.exit(143))

MODEL = "Qwen/Qwen3-0.6B"
PORT = int(os.environ.get("HS_PORT", "8131"))
URL = f"http://127.0.0.1:{PORT}"
QWEN3 = os.path.join(os.path.dirname(vllm.__file__), "model_executor/models/qwen3.py")
SCHED = os.path.join(os.path.dirname(vllm.__file__), "v1/core/sched/scheduler.py")
SCHED_OLD = "        include_finished_set: bool = False,\n"
FWD_OLD = "        )\n        return hidden_states\n\n    def compute_logits(\n"


def call(path, body=None, timeout=120):
    req = urllib.request.Request(
        URL + path, data=None if body is None else json.dumps(body).encode(),
        headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            data = r.read()
            return r.status, json.loads(data) if data else None
    except urllib.error.HTTPError as e:
        return e.code, json.loads(e.read() or b"null")


def complete(prompt):
    _, out = call("/v1/completions", {"model": MODEL, "prompt": prompt,
                                      "max_tokens": 8, "temperature": 0})
    return out["choices"][0]["text"]


def wait_up(limit=600):
    t = time.time()
    while time.time() - t < limit:
        try:
            if call("/health", timeout=5)[0] == 200:
                return time.time() - t
        except Exception:
            pass
        time.sleep(2)
    raise TimeoutError("server not up")


def main():
    state = tempfile.mkdtemp(prefix="hs_sup_")
    py = sys.executable
    cmd = [py, "-m", "vllm_hotswap.supervisor", "--state-dir", state, "--",
           py, "-m", "vllm.entrypoints.cli.main", "serve", MODEL, "--port", str(PORT),
           "--enforce-eager", "--gpu-memory-utilization", "0.3", "--max-model-len", "2048"]
    log = open(os.path.join(state, "server.log"), "w")
    sup = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT,
                           env={**os.environ, "VLLM_PLUGINS": "hotswap"})
    src, sched_src = open(QWEN3).read(), open(SCHED).read()
    res = {"state_dir": state, "checks": {}}
    try:
        wait_up()
        from transformers import AutoTokenizer

        tok = AutoTokenizer.from_pretrained(MODEL)
        rare = tok.encode(" zebra", add_special_tokens=False)[-1]
        base, base_rare = complete("The capital of France is"), complete("A zebra")
        bad = FWD_OLD.replace(
            "        return hidden_states\n",
            f"        if input_ids is not None and bool((input_ids == {rare}).any()):\n"
            "            __import__('os')._exit(1)  # like an illegal memory access\n"
            "        return hidden_states\n")
        assert src.count(FWD_OLD) == 1
        # the dummy batches may read real tokens left in the input buffer:
        # flush the rare one out with other prompts first
        for _ in range(3):
            complete("Hello there, " * 20)
        open(QWEN3, "w").write(src.replace(FWD_OLD, bad))
        r = call("/hot_reload", {})[1]["reports"][0]
        res["reload"] = r["status"]
        try:
            complete("A zebra")
            crashed = False
        except Exception:
            crashed = True
        res["checks"]["server_crashed"] = crashed
        res["restart_s"] = round(wait_up(), 1)
        res["checks"]["restored_output"] = (complete("A zebra") == base_rare
                                            and complete("The capital of France is") == base)
        r2 = call("/hot_reload", {})[1]["reports"][0]
        res["checks"]["quarantined"] = r2["status"] == "noop"
        res["checks"]["disk_keeps_edit"] = open(QWEN3).read() != src
        with open(os.path.join(state, "crashes.jsonl")) as f:
            crashes = [json.loads(line) for line in f]
        res["crashes"] = crashes
        res["checks"]["blamed"] = (len(crashes) == 1 and crashes[0]["blamed"]
                                   and crashes[0]["blamed"]["txn"] == r["txn"])

        assert sched_src.count(SCHED_OLD) == 1
        open(SCHED, "w").write(sched_src.replace(
            SCHED_OLD, SCHED_OLD + "        _hotswap_unused: int = 0,\n"))
        r3 = call("/hot_reload", {"restart": True})[1]["reports"][0]
        res["restart_report"] = {k: r3.get(k) for k in (
            "status", "action", "restart_required", "restarting")}
        res["checks"]["restart_asked"] = bool(r3.get("restart_required")
                                              and r3.get("restarting"))
        t = time.time()
        while time.time() - t < 60:  # wait for it to go down
            try:
                call("/health", timeout=2)
                time.sleep(1)
            except Exception:
                break
        res["planned_restart_s"] = round(wait_up(), 1)
        res["checks"]["planned_still_overlaid"] = complete("A zebra") == base_rare
        with open(os.path.join(state, "crashes.jsonl")) as f:
            res["checks"]["planned_not_crash"] = len(f.readlines()) == 1
    finally:
        open(QWEN3, "w").write(src)
        open(SCHED, "w").write(sched_src)
        sup.send_signal(signal.SIGTERM)
        try:
            sup.wait(120)
        except subprocess.TimeoutExpired:
            sup.kill()
    res["supervisor_exit"] = sup.returncode
    res["all_ok"] = all(res["checks"].values()) and res["reload"] == "committed"
    print("SUMMARY", json.dumps(res, default=str), flush=True)
    if res["all_ok"]:
        shutil.rmtree(state, ignore_errors=True)


if __name__ == "__main__":
    main()
