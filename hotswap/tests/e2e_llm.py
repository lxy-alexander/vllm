"""End-to-end hot reload on a live vllm.LLM (1 GPU).

usage: python e2e_llm.py {eager,graph,compile} [model]

Edits real vLLM source files, hot-reloads, checks outputs, and always restores
the files. Prints a JSON summary on the last line.
"""

import contextlib
import json
import os
import sys
import time

import vllm
from vllm import LLM, SamplingParams

from vllm_hotswap import hot_reload

MODE, _, EXECUTOR = sys.argv[1].partition("+")  # e.g. "graph+mp"
MODEL = sys.argv[2] if len(sys.argv) > 2 else "Qwen/Qwen3-0.6B"
ROOT = os.path.dirname(vllm.__file__)
QWEN3 = os.path.join(ROOT, "model_executor/models/qwen3.py")
SCHED_UTILS = os.path.join(ROOT, "v1/core/sched/utils.py")

FWD_OLD = "        return hidden_states\n\n    def compute_logits(\n"
STOP_OLD = "or request.num_output_tokens >= request.max_tokens\n"
INIT_OLD = "        self.mlp = Qwen3MLP(\n"

PROMPTS = [
    "The capital of France is",
    "def fibonacci(n):",
    "In 1969, the first humans",
]
SP = SamplingParams(max_tokens=24, temperature=0, ignore_eos=True)


@contextlib.contextmanager
def edited(path, old, new):
    src = open(path).read()
    assert src.count(old) == 1, (path, old)
    open(path, "w").write(src.replace(old, new))
    try:
        yield
    finally:
        open(path, "w").write(src)


def gen(llm):
    outs = llm.generate(PROMPTS, SP, use_tqdm=False)
    return [o.outputs[0].token_ids for o in outs]


def main():
    kwargs = dict(gpu_memory_utilization=0.3, max_model_len=2048)
    if MODE == "eager":
        kwargs["enforce_eager"] = True
    elif MODE == "graph":
        kwargs["compilation_config"] = {"mode": 0, "cudagraph_mode": "FULL_DECODE_ONLY"}
    if EXECUTOR:
        kwargs["distributed_executor_backend"] = EXECUTOR
    t = time.perf_counter()
    llm = LLM(MODEL, **kwargs)
    startup = time.perf_counter() - t
    base = gen(llm)
    res = {"mode": sys.argv[1], "startup_s": round(startup, 2), "checks": {}}
    checks = res["checks"]

    def reload(**opts):
        r = hot_reload(llm, **opts)
        print("REPORT", json.dumps(r, default=str)[:3000], flush=True)
        return r

    def record(name, ok, r=None, **extra):
        checks[name] = {"ok": bool(ok), **extra}
        if r is not None:
            checks[name]["status"] = r["status"]
            checks[name]["total_s"] = r.get("total_s")
            fin = r.get("phases", {}).get("finalize") or []
            checks[name]["recaptured"] = any(x.get("recaptured") for x in fin)
        print("CHECK", name, checks[name], flush=True)

    # 1. Model forward change (inside the CUDA graph / compiled region).
    with edited(QWEN3, FWD_OLD, FWD_OLD.replace("return hidden_states", "return hidden_states * 0")):
        r = reload()
        out = gen(llm)
    if MODE == "compile":
        record("model_change", r["status"] == "rejected" and out == base, r)
    else:
        zeros = all(set(o) == {0} for o in out)
        record("model_change", r["status"] == "committed" and zeros, r,
               sample=llm.get_tokenizer().decode(out[0][:8]))
    r = reload()
    record("model_revert", r["status"] in ("committed", "noop") and gen(llm) == base, r)

    # 2. Scheduler-side change (engine-core process, live in every mode).
    with edited(SCHED_UTILS, STOP_OLD, STOP_OLD.replace("request.max_tokens", "min(request.max_tokens, 5)")):
        r = reload()
        out = gen(llm)
    record("sched_change", r["status"] == "committed" and all(len(o) == 5 for o in out), r)
    r = reload()
    record("sched_revert", r["status"] == "committed" and gen(llm) == base, r)

    # 3. Failing new code: forward raises -> probe fails -> everything rolls back.
    if MODE != "compile":
        bad = FWD_OLD.replace("return hidden_states", "raise RuntimeError('boom')")
        with edited(SCHED_UTILS, STOP_OLD, STOP_OLD.replace("request.max_tokens", "min(request.max_tokens, 5)")), edited(QWEN3, FWD_OLD, bad):
            r = reload()
            out = gen(llm)
        record("runtime_error_rollback", r["status"] == "rolled_back" and out == base, r)

    # 4. Syntax error -> rejected at prepare.
    with edited(QWEN3, FWD_OLD, FWD_OLD + "    def broken(:\n"):
        r = reload()
        out = gen(llm)
    record("syntax_error_rejected", r["status"] == "rejected" and out == base, r)

    # 5. Injected failure on a worker after the engine already committed.
    with edited(SCHED_UTILS, STOP_OLD, STOP_OLD.replace("request.max_tokens", "min(request.max_tokens, 5)")):
        r = reload(fault="finalize")
        out = gen(llm)
    record("worker_fault_rollback", r["status"] == "rolled_back" and out == base, r)

    # 6. __init__ change of a live module: the model is rebuilt in place, except
    # when it is compiled into the torch.compile graph (rejected).
    with edited(QWEN3, INIT_OLD, "        self.hs_new_attr = 1\n" + INIT_OLD):
        r = reload()
        out = gen(llm)
    if MODE == "compile":
        record("init_change_rejected", r["status"] == "rejected" and out == base, r)
    else:
        r2 = reload()  # file restored: rebuilt again with the original code
        rebuilt = any(f.get("rebuilt") for f in r["phases"].get("finalize", []))
        record("init_change_rebuilt", r["status"] == "committed" and rebuilt
               and out == base and r2["status"] == "committed" and gen(llm) == base,
               r)

    # 7. Nothing changed -> noop; output identical to before any swap.
    r = reload()
    record("noop", r["status"] == "noop" and gen(llm) == base, r)

    res["all_ok"] = all(c["ok"] for c in checks.values())
    print("SUMMARY", json.dumps(res), flush=True)


if __name__ == "__main__":
    main()
