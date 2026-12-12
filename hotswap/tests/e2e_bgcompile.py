"""Background compile (torch.compile mode, one GPU).

usage: CUDA_VISIBLE_DEVICES=N python e2e_bgcompile.py compile
(PYTHONPATH should point at a vllm copy: the test edits its qwen3.py; set
VLLM_CACHE_ROOT to a private dir)

1. bg_commit: an edit inside the compiled backbone (the MLP) is compiled in
   another process while requests keep completing on the old code; then the
   reload pauses only to load the artifact and capture the graphs.
2. bg_revert: the revert goes the same way; the output is back.
3. bg_compile_failure: new code that cannot be compiled (graph break): the
   background compile fails, the reload compiles in place, fails, rolls back
   to the previous compiled code.
"""

import json
import signal
import sys
import threading
import time

from e2e_llm import MLP_OLD, PROMPTS, QWEN3, SP, edited, gen
from vllm import LLM

from vllm_hotswap import hot_reload

signal.signal(signal.SIGTERM, lambda *_: sys.exit(143))


def reload_while_serving(llm, **opts):
    """hot_reload in a thread; meanwhile generate one prompt again and again.
    Returns the report and [(start, end, tokens)] of those requests."""
    box = {}

    def go():
        box["r"] = hot_reload(llm, **opts)

    th = threading.Thread(target=go)
    served = []
    th.start()
    while th.is_alive():
        t0 = time.time()
        out = llm.generate(PROMPTS[:1], SP, use_tqdm=False)[0].outputs[0].token_ids
        served.append((t0, time.time(), list(out)))
    th.join()
    # requests that ended before the reload paused the engine ran the old code
    pause_at = time.time() - box["r"].get("total_s", 0)
    box["r"]["_before_pause"] = [s for s in served if s[1] < pause_at - 0.05]
    return box["r"], served


def finalize_of(r):
    return (r["phases"].get("finalize") or [{}])[0]


def main():
    llm = LLM("Qwen/Qwen3-0.6B", gpu_memory_utilization=0.3, max_model_len=2048)
    base = gen(llm)
    one = list(llm.generate(PROMPTS[:1], SP, use_tqdm=False)[0].outputs[0].token_ids)
    res = {"checks": {}, "reports": {}}
    checks = res["checks"]

    def summary(name, r, served):
        f = finalize_of(r)
        gaps = [b[0] - a[1] for a, b in zip(served, served[1:])]
        res["reports"][name] = {
            "status": r["status"], "action": r.get("action"),
            "background_compile": r.get("background_compile"),
            "pause_s": r.get("total_s"), "timings": f.get("timings"),
            "precompiled": f.get("precompiled"), "served": len(served),
            "max_gap_s": round(max(gaps), 2) if gaps else None,
            "errors": str(r.get("errors"))[:300]}

    with edited(QWEN3, MLP_OLD, MLP_OLD.replace("return x", "return x * 0")):
        r, served = reload_while_serving(llm, probation_steps=0)
        out = gen(llm)
    summary("bg_commit", r, served)
    bg = r.get("background_compile") or {}
    checks["bg_commit"] = (r["status"] == "committed" and bg.get("ok")
                           and finalize_of(r).get("precompiled") and out != base)
    # served the old code while the new one compiled
    before = r.pop("_before_pause")
    res["reports"]["bg_commit"]["served_before_pause"] = len(before)
    checks["served_during_compile"] = (len(before) >= 3
                                       and all(s[2] == one for s in before))
    checks["pause_shorter_than_compile"] = r["total_s"] < bg.get("compile_s", 0)

    r, served = reload_while_serving(llm, probation_steps=0)
    summary("bg_revert", r, served)
    # back to the startup code: compiled already in this process (reused) or
    # loaded from the background artifact
    fin = finalize_of(r)
    checks["bg_revert"] = (r["status"] == "committed"
                           and (fin.get("precompiled") or fin.get("compile_reused"))
                           and gen(llm) == base)

    bad = MLP_OLD.replace("        return x\n",
                          "        torch._dynamo.graph_break()  # a no-op unless compiled\n"
                          "        return x\n")
    with edited(QWEN3, MLP_OLD, bad):
        r, served = reload_while_serving(llm, probation_steps=0)
        out = gen(llm)
    summary("bg_compile_failure", r, served)
    checks["bg_compile_failure"] = (r["status"] == "rolled_back"
                                    and not (r.get("background_compile") or {}).get("ok")
                                    and out == base and r.get("rollback_clean"))
    r = hot_reload(llm)  # file restored: nothing to do
    checks["noop_after"] = r["status"] == "noop" and gen(llm) == base
    res["all_ok"] = all(bool(v) for v in checks.values())
    print("SUMMARY", json.dumps(res, default=str), flush=True)


if __name__ == "__main__":
    main()
