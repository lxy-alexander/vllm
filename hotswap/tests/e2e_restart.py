"""Changes only a restart can apply, and the action level of the others.

usage: CUDA_VISIBLE_DEVICES=N python e2e_restart.py [eager|graph]
(PYTHONPATH should point at a vllm copy: the test edits its sources)

1. kv_layout: the KV page size changes (the cache was allocated for the old
   one) -> rolled back, restart_required, outputs unchanged.
2. engine_init / runner_init: __init__ of a class with live instances outside
   the model (the scheduler, the model runner) -> rejected, restart_required.
3. python: an edit to forward -> committed, action "python" (eager) or
   "graphs" (recaptured), in the history with its parent code_id, memory
   delta reported.
"""

import json
import os
import signal
import sys

from e2e_llm import FWD_OLD, ROOT, SCHEDULER, edited, gen
from vllm import LLM

from vllm_hotswap import hot_reload

# a timeout or kill runs the finally blocks that restore edited sources
signal.signal(signal.SIGTERM, lambda *_: sys.exit(143))

KV_IFACE = os.path.join(ROOT, "v1/kv_cache_interface.py")
KV_OLD = "        return (self.head_size + self.head_size_v) * get_dtype_size(self.dtype)\n"
RUNNER = os.path.join(ROOT, "v1/worker/gpu/model_runner.py")
RUNNER_OLD = ("        self.vllm_config = vllm_config\n"
              "        self.model_config = vllm_config.model_config\n"
              "        self.cache_config = vllm_config.cache_config\n")
SCHED_INIT_OLD = "        include_finished_set: bool = False,\n"
QWEN3 = os.path.join(ROOT, "model_executor/models/qwen3.py")


def main():
    mode = sys.argv[1] if len(sys.argv) > 1 else "eager"
    kw = ({"enforce_eager": True} if mode == "eager" else
          {"compilation_config": {"mode": 0, "cudagraph_mode": "FULL_DECODE_ONLY"}})
    llm = LLM("Qwen/Qwen3-0.6B", gpu_memory_utilization=0.3, max_model_len=2048, **kw)
    base = gen(llm)
    res = {"mode": mode, "checks": {}, "reports": {}}
    checks = res["checks"]

    def reload(name, path, old, new, **opts):
        with edited(path, old, new):
            r = hot_reload(llm, **opts)
        if r["status"] == "committed":  # (a failed check) back to the file on disk
            hot_reload(llm, probation_steps=0)
        res["reports"][name] = {k: r.get(k) for k in (
            "status", "action", "restart_required", "errors", "mem_delta_bytes")}
        return r

    r = reload("kv_layout", KV_IFACE, KV_OLD, KV_OLD.replace(
        "get_dtype_size(self.dtype)", "get_dtype_size(self.dtype) * 2"))
    checks["kv_layout"] = (r["status"] == "rolled_back" and r.get("restart_required")
                           and r["action"] == "restart"
                           and "KV cache layout" in json.dumps(r["errors"]))
    checks["kv_layout_output"] = gen(llm) == base
    hot_reload(llm)  # the restored file: noop

    r = reload("engine_init", SCHEDULER, SCHED_INIT_OLD,
               SCHED_INIT_OLD + "        _hotswap_unused: int = 0,\n")
    checks["engine_init"] = (r["status"] == "rejected" and r.get("restart_required")
                             and r["action"] == "restart")
    r = reload("runner_init", RUNNER, RUNNER_OLD,
               RUNNER_OLD + "        self._hotswap_unused = 1\n")
    checks["runner_init"] = (r["status"] == "rejected" and r.get("restart_required")
                             and "GPUModelRunner" in json.dumps(r["errors"]))
    # restart=True outside the supervisor: refused, the server keeps running
    r = reload("restart_unsupervised", RUNNER, RUNNER_OLD,
               RUNNER_OLD + "        self._hotswap_unused = 1\n", restart=True)
    checks["restart_unsupervised"] = r.get("restarting") is False
    checks["output_after_rejects"] = gen(llm) == base

    before = llm.llm_engine.engine_core.call_utility("hotswap_state")
    with edited(QWEN3, FWD_OLD, FWD_OLD.replace(
            "return hidden_states", "return hidden_states + 0")):
        r = hot_reload(llm, probation_steps=0)
        res["reports"]["python"] = {k: r.get(k) for k in (
            "status", "action", "mem_delta_bytes")}
        state = llm.llm_engine.engine_core.call_utility("hotswap_state")
        checks["python_action"] = (r["status"] == "committed" and r["action"] ==
                                   ("python" if mode == "eager" else "graphs"))
        checks["mem_delta"] = bool(r.get("mem_delta_bytes"))
        last = state["history"][-1]
        checks["history"] = (last["txn"] == r["txn"] and last["outcome"] == "settled"
                             and last["parent"] == before["code_id"]
                             and last["code_id"] == r["code_id"])
        checks["output_python"] = gen(llm) == base
        hot_reload(llm, probation_steps=0)
    res["all_ok"] = all(bool(v) for v in checks.values())
    print("SUMMARY", json.dumps(res, default=str), flush=True)


if __name__ == "__main__":
    main()
