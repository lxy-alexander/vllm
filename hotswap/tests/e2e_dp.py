"""Data parallel (2 engines, one per node): reloads commit or roll back on every
engine together. Run via tests/dp_run.sh (the server is started there).

1. dp_commit: both engines commit, run the same code, every reply is "!!..."
   (hidden states zeroed -> token 0)
2. dp_engine_fails_before_finalize: a fault in build on DP rank 1 -> both
   engines roll back, rank 0 never starts finalize
   dp_one_engine_fails (dense only): a fault in finalize on DP rank 1 -> both
   roll back (rank 0 had passed finalize and was holding), output unchanged
3. dp_missed_edit_restaged: DP rank 1 misses the edit (fault "scan"); the
   scan union still reloads both engines
4. dp_hold_expires: the client never decides (fault "decide"): both engines
   roll back by themselves after hold_timeout and generation resumes
5. dp_revert: back to the original code on both engines
"""

import json
import os
import sys
import time
import urllib.error
import urllib.request

import vllm

import signal as _signal  # noqa: E402

# a timeout or kill runs the finally blocks that restore edited sources
_signal.signal(_signal.SIGTERM, lambda *_: sys.exit(143))

MODEL = os.environ.get("HS_MODEL", "Qwen/Qwen3-0.6B")
MODEL_FILE = os.environ.get("HS_MODEL_FILE", "qwen3.py")
MOE = "moe" in MODEL_FILE
URL = f"http://127.0.0.1:{os.environ.get('HS_PORT', '8124')}"
QWEN3 = os.path.join(os.path.dirname(vllm.__file__), "model_executor/models", MODEL_FILE)
FWD_OLD = "        )\n        return hidden_states\n\n    def compute_logits(\n"
EDIT_A = FWD_OLD.replace("return hidden_states", "return hidden_states * 0.0")
EDIT_B = FWD_OLD.replace("return hidden_states", "return hidden_states + 1.0")
PROMPTS = [f"Question {i}: the capital of France is" for i in range(8)]


def call(path, body=None, timeout=900):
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
    # one request per prompt, so the load balancer spreads them over engines
    return [call("/v1/completions", {"model": MODEL, "prompt": p, "max_tokens": 8,
                                     "temperature": 0})[1]["choices"][0]["text"]
            for p in PROMPTS]


def summary(reports):
    return [{"status": r.get("status"), "errors": str(r.get("errors", ""))[:120],
             "rollback_clean": r.get("rollback_clean"),
             "code_id": r.get("code_id")} for r in reports]


def main():
    src = open(QWEN3).read()
    assert src.count(FWD_OLD) == 1
    res = {"checks": {}}

    def check(name, ok, **info):
        res["checks"][name] = {"ok": bool(ok), **info}
        print("CHECK", name, json.dumps(res["checks"][name]), flush=True)

    for _ in range(600):
        try:
            if call("/health")[0] == 200:
                break
        except (urllib.error.URLError, ConnectionError, json.JSONDecodeError):
            pass
        time.sleep(1)
    try:
        base = complete()
        base2 = complete()
        # MoE greedy output is not deterministic here even without a reload
        # (requests land on engines on different nodes): accept either
        # baseline variant per prompt, with at most one other outcome
        stable = base == base2
        print("BASELINE_STABLE", stable, flush=True)

        def is_base(out):
            if stable:
                return out == base
            same = sum(o in (x, y) for o, x, y in zip(out, base, base2))
            return same >= len(out) - 1 and not any(set(o) == {"!"} for o in out)
        open(QWEN3, "w").write(src.replace(FWD_OLD, EDIT_A))
        code, out = call("/hot_reload", {})
        a = complete()
        rs = out["reports"]
        workers = {c for r in rs for k, c in (r.get("code_id") or {}).items()
                   if k.startswith("worker")}
        check("dp_commit", code == 200 and len(rs) == 2
              and all(r["status"] == "committed" for r in rs) and len(workers) == 1
              and all(set(x) == {"!"} for x in a) and not is_base(a),
              reports=summary(rs), changed=sum(x != y for x, y in zip(a, base)))

        open(QWEN3, "w").write(src.replace(FWD_OLD, EDIT_B))
        # DP rank 1 fails before finalize: rank 0 waits at "ready" and never
        # starts finalize (whose forwards, with MoE, need both engines)
        code, out = call("/hot_reload", {"fault": "build", "fault_dp": 1})
        rs = out["reports"]
        check("dp_engine_fails_before_finalize", code == 409 and len(rs) == 2
              and all(r["status"] == "rolled_back" and r.get("rollback_clean")
                      for r in rs) and complete() == a, reports=summary(rs))
        if not MOE:  # a failure inside finalize on one MoE engine hangs the other
            code, out = call("/hot_reload", {"fault": "finalize", "fault_dp": 1})
            rs = out["reports"]
            check("dp_one_engine_fails", code == 409 and len(rs) == 2
                  and all(r["status"] == "rolled_back" and r.get("rollback_clean")
                          for r in rs) and complete() == a, reports=summary(rs))

        open(QWEN3, "w").write(src)
        code, out = call("/hot_reload", {"fault": "scan", "fault_dp": 1})
        rs = out["reports"]
        check("dp_missed_edit_restaged", code == 200
              and all(r["status"] == "committed" for r in rs)
              and rs[1]["scanned"]["this_engine"] == [] and rs[0]["scanned"]["union"]
              and is_base(complete()), reports=summary(rs),
              scanned=[r.get("scanned") for r in rs])

        open(QWEN3, "w").write(src.replace(FWD_OLD, EDIT_A))
        t = time.time()
        code, out = call("/hot_reload", {"fault": "decide", "hold_timeout": 5})
        held = [r["status"] for r in out["reports"]]
        after = complete()  # waits until the holds expire and generation resumes
        waited = round(time.time() - t, 1)
        code, out = call("/hot_reload", {})  # the edit is still on disk
        check("dp_hold_expires", held == ["ready", "ready"] and is_base(after)
              and 4 < waited < 60 and all(r["status"] == "committed"
                                          for r in out["reports"]) and complete() == a,
              held=held, waited_s=waited, reports=summary(out["reports"]))

        open(QWEN3, "w").write(src)
        code, out = call("/hot_reload", {})
        check("dp_revert", code == 200
              and all(r["status"] == "committed" for r in out["reports"])
              and is_base(complete()), reports=summary(out["reports"]))
    finally:
        open(QWEN3, "w").write(src)
    res["all_ok"] = all(c["ok"] for c in res["checks"].values())
    print("SUMMARY", json.dumps(res), flush=True)
    sys.exit(0 if res["all_ok"] else 1)


if __name__ == "__main__":
    main()
