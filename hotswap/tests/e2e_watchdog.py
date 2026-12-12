"""Collective watchdog, multi-rank engine (run through tests/mn_run.sh).

One rank fails inside finalize (fault "finalize:worker1") while the others go
on into its collectives, where they would wait forever. The watchdog sees the
failure in the torch.distributed store and exits the blocked workers, so the
engine fails within seconds instead of hanging. The engine is dead afterwards:
this test runs alone.

usage: tests/mn_run.sh eager tests/e2e_watchdog.py
"""

import json
import os
import sys
import time

from e2e_llm import FWD_OLD, QWEN3, ZERO, edited, gen
from vllm import LLM

from vllm_hotswap import hot_reload


def main():
    kwargs = dict(gpu_memory_utilization=0.3, max_model_len=2048, enforce_eager=True)
    kwargs.update(json.loads(os.environ.get("HOTSWAP_TEST_KW", "{}")))
    tp = kwargs.get("tensor_parallel_size", 1)
    llm = LLM("Qwen/Qwen3-0.6B", **kwargs)
    gen(llm)
    t = time.perf_counter()
    outcome = None
    with edited(QWEN3, FWD_OLD, FWD_OLD.replace("return hidden_states", ZERO)):
        try:
            r = hot_reload(llm, fault=f"finalize:worker{tp - 1}", watchdog_grace_s=5)
            outcome = (f"returned {r['status']} engine_failed={r.get('engine_failed')}: "
                       f"{r.get('errors')}")
            if not r.get("engine_failed"):
                outcome = outcome.replace("engine_failed", "engine_ok")
        except Exception as e:  # the engine died with its exited worker
            outcome = f"raised {type(e).__name__}: {e}"
    elapsed = time.perf_counter() - t
    # the engine lost a worker: it must say so, and fail requests at once
    t = time.perf_counter()
    try:
        gen(llm)
        after = "generate succeeded"
    except Exception as e:
        after = f"generate raised {type(e).__name__}: {e}"
    res = {"elapsed_s": round(elapsed, 1), "outcome": outcome[:500],
           "after": after[:300], "after_s": round(time.perf_counter() - t, 1),
           "all_ok": elapsed < 60 and ("raised" in outcome or "failed engine_failed" in outcome)
           and after.startswith("generate raised")}
    print("SUMMARY", json.dumps(res), flush=True)
    sys.stdout.flush()
    os._exit(0)  # the engine is gone: skip a shutdown that may wait on it


if __name__ == "__main__":
    main()
