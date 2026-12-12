"""vllm serve with the HTTP plugin, automatic mode and background cold checks.

usage: python e2e_http.py [eager|graph]   (PYTHONPATH should point at a vllm
copy: the test edits its qwen3.py)

1. auto_reload_verified: an edit is picked up by the next request (automatic
   mode) and the watcher (VLLM_HOTSWAP_COLDCHECK) verifies it against a cold start
2. async_coldcheck: POST /hot_reload {"coldcheck": {..., "async": true}} returns
   at once; the result appears at GET /hot_reload/coldcheck
3. coldcheck_mismatch_409: a cold start that differs (hf_overrides) is reported
   as a mismatch with status 409
"""

import json
import os
import subprocess
import sys
import time
import urllib.error
import urllib.request

import vllm

import signal as _signal  # noqa: E402

# a timeout or kill runs the finally blocks that restore edited sources
_signal.signal(_signal.SIGTERM, lambda *_: sys.exit(143))

MODE = sys.argv[1] if len(sys.argv) > 1 else "eager"
MODEL = "Qwen/Qwen3-0.6B"
PORT = int(os.environ.get("HS_PORT", "8123"))
URL = f"http://127.0.0.1:{PORT}"
QWEN3 = os.path.join(os.path.dirname(vllm.__file__), "model_executor/models/qwen3.py")
FWD_OLD = "        )\n        return hidden_states\n\n    def compute_logits(\n"
FWD_NEW = FWD_OLD.replace("return hidden_states", "return hidden_states * 1.5")
PROMPTS = ["The capital of France is", "def fibonacci(n):"]
CHECK = {"prompts": PROMPTS, "max_tokens": 8}


def call(path, body=None, timeout=600):
    req = urllib.request.Request(
        URL + path, data=None if body is None else json.dumps(body).encode(),
        headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            body = r.read()
            return r.status, json.loads(body) if body else None
    except urllib.error.HTTPError as e:
        return e.code, json.loads(e.read())


def complete():
    _, out = call("/v1/completions", {"model": MODEL, "prompt": PROMPTS[0],
                                      "max_tokens": 8, "temperature": 0})
    return out["choices"][0]["text"]


def wait_results(n, limit=300):
    t = time.time()
    while time.time() - t < limit:
        _, s = call("/hot_reload/coldcheck")
        if len(s["results"]) >= n and not s["running"]:
            return s["results"]
        time.sleep(2)
    raise TimeoutError(f"fewer than {n} coldcheck results after {limit}s")


def main():
    src = open(QWEN3).read()
    assert src.count(FWD_OLD) == 1
    env = dict(os.environ, VLLM_PLUGINS="hotswap", VLLM_HOTSWAP_AUTO="1",
               VLLM_HOTSWAP_COLDCHECK=json.dumps(CHECK),
               VLLM_HOTSWAP_COLDCHECK_POLL_S="1")
    mode = (["--enforce-eager"] if MODE == "eager" else
            ["--compilation-config", '{"mode":0,"cudagraph_mode":"FULL_DECODE_ONLY"}'])
    server = subprocess.Popen(
        [sys.executable, "-m", "vllm.entrypoints.cli.main", "serve", MODEL,
         "--port", str(PORT), "--gpu-memory-utilization", "0.3",
         "--max-model-len", "2048", *mode], env=env)
    res = {"mode": MODE, "checks": {}}

    def check(name, ok, **info):
        res["checks"][name] = {"ok": bool(ok), **info}
        print("CHECK", name, res["checks"][name], flush=True)

    try:
        for _ in range(300):
            try:
                if call("/health")[0] == 200:
                    break
            except (urllib.error.URLError, ConnectionError, json.JSONDecodeError):
                pass
            time.sleep(1)
        base = complete()

        open(QWEN3, "w").write(src.replace(FWD_OLD, FWD_NEW))
        t = time.time()
        complete()  # triggers the reload
        new = complete()
        r = wait_results(1)[-1]
        check("auto_reload_verified", new != base and r["match"],
              reason=r.get("reason"), coldcheck_s=r.get("seconds"),
              verified_after_s=round(time.time() - t, 1), base=base, new=new)

        open(QWEN3, "w").write(src)
        t = time.time()
        code, out = call("/hot_reload", {"coldcheck": {**CHECK, "async": True}})
        returned_s = round(time.time() - t, 2)
        # the watcher sees this commit too: wait for both results
        rs = wait_results(3)
        check("async_coldcheck", code == 200 and out["coldcheck"]["state"] == "running"
              and returned_s < 10 and all(x["match"] for x in rs[1:]) and complete() == base,
              returned_s=returned_s, reasons=[x["reason"] for x in rs])

        open(QWEN3, "w").write(src.replace(FWD_OLD, FWD_NEW))
        code, out = call("/hot_reload", {"coldcheck": {
            **CHECK, "llm_kwargs": {"hf_overrides": {"rms_norm_eps": 1.0}}}})
        check("coldcheck_mismatch_409", code == 409 and not out["coldcheck"]["match"],
              status=code, mismatches=str(out["coldcheck"].get("mismatches"))[:200])
    finally:
        open(QWEN3, "w").write(src)
        server.terminate()
        try:
            server.wait(60)
        except subprocess.TimeoutExpired:
            server.kill()
    res["all_ok"] = all(c["ok"] for c in res["checks"].values())
    print("SUMMARY", json.dumps(res), flush=True)


if __name__ == "__main__":
    main()
