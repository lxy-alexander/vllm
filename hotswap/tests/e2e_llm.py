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
import signal as _signal  # noqa: E402

# a timeout or kill runs the finally blocks that restore edited sources
_signal.signal(_signal.SIGTERM, lambda *_: sys.exit(143))

MODEL = sys.argv[2] if len(sys.argv) > 2 else "Qwen/Qwen3-0.6B"
ROOT = os.path.dirname(vllm.__file__)
QWEN3 = os.path.join(ROOT, "model_executor/models/qwen3.py")
SCHED_UTILS = os.path.join(ROOT, "v1/core/sched/utils.py")
SCHEDULER = os.path.join(ROOT, "v1/core/sched/scheduler.py")
SCHED_OLD = "    def schedule(self, throttle_prefills: bool = False) -> SchedulerOutput:\n"

FWD_OLD = "        return hidden_states\n\n    def compute_logits(\n"
STOP_OLD = "or request.num_output_tokens >= request.max_tokens\n"
# zeroes the last stage's output (with PP, earlier stages return
# IntermediateTensors, which are passed on unchanged)
ZERO = ("return hidden_states * 0 if isinstance(hidden_states, torch.Tensor) "
        "else hidden_states")
# inside the compiled backbone (Qwen3Model, @support_torch_compile)
MLP_OLD = "        x, _ = self.down_proj(x)\n        return x\n"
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


def gen1(llm, prompt):
    return llm.generate([prompt], SP, use_tqdm=False)[0].outputs[0].token_ids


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
    # e.g. '{"tensor_parallel_size": 2, "nnodes": 2, "node_rank": 0, ...}'
    kwargs.update(json.loads(os.environ.get("HOTSWAP_TEST_KW", "{}")))
    tp = kwargs.get("tensor_parallel_size", 1)
    world = tp * kwargs.get("pipeline_parallel_size", 1)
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

    def state():
        c = llm.llm_engine.engine_core
        inproc = getattr(c, "engine_core", None)
        if inproc is not None and hasattr(inproc, "hotswap_state"):
            return inproc.hotswap_state()
        return c.call_utility("hotswap_state")

    def record(name, ok, r=None, **extra):
        checks[name] = {"ok": bool(ok), **extra}
        if r is not None:
            checks[name]["status"] = r["status"]
            checks[name]["total_s"] = r.get("total_s")
            fin = r.get("phases", {}).get("finalize") or []
            checks[name]["recaptured"] = any(x.get("recaptured") for x in fin)
            # accountability: a rollback leaves the old code and no HBM behind,
            # a commit leaves every worker on one code version
            if r["status"] == "rolled_back":
                checks[name]["rollback_clean"] = r.get("rollback_clean")
                checks[name]["hbm_residual"] = r.get("hbm_residual_bytes")
                checks[name]["ok"] &= r.get("rollback_clean") is True
            elif r["status"] == "committed" and "code_id" in r:
                # (absent when engine-side code changed: the transaction is
                # finished by the first scheduler step, after this report)
                ids = {v for k, v in r["code_id"].items() if "worker" in k}
                checks[name]["code_ids"] = len(ids)
                checks[name]["ok"] &= len(ids) == 1
        print("CHECK", name, checks[name], flush=True)

    # 1. Model forward change (inside the CUDA graph / compiled region).
    with edited(QWEN3, FWD_OLD, FWD_OLD.replace("return hidden_states", ZERO)):
        r = reload()
        out = gen(llm)
    zeros = all(set(o) == {0} for o in out)
    # compiled in: the model is compiled again with the new code
    recompiled = any(f.get("recompiled") for f in r["phases"].get("finalize", []))
    record("model_change", r["status"] == "committed" and zeros
           and recompiled == (MODE == "compile"), r,
           sample=llm.get_tokenizer().decode(out[0][:8]),
           recompile_s=[f.get("timings", {}).get("recompile_s")
                        for f in r["phases"].get("finalize", [])])
    if world > 1:
        # Every worker rank must have detected and staged the same change.
        mod = "vllm.model_executor.models.qwen3"
        prep = [x for x in r["phases"]["prepare"] if x["role"].startswith("worker")]
        hashes = {x["role"]: x.get("modules", {}).get(mod) for x in prep}
        record("all_ranks_staged", len(prep) == world and None not in hashes.values()
               and len(set(hashes.values())) == 1, hashes=hashes,
               restaged=r.get("restaged"))
    r = reload()
    record("model_revert", r["status"] in ("committed", "noop") and gen(llm) == base, r)

    # 2. Scheduler-side change (engine-core process, live in every mode).
    with edited(SCHED_UTILS, STOP_OLD, STOP_OLD.replace("request.max_tokens", "min(request.max_tokens, 5)")):
        r = reload()
        out = gen(llm)
    record("sched_change", r["status"] == "committed" and all(len(o) == 5 for o in out), r)
    r = reload()
    record("sched_revert", r["status"] == "committed" and gen(llm) == base, r)

    # 3. Failing new code: forward raises -> probe fails (compile: the compile
    # fails) -> everything rolls back, the previous compiled code included.
    bad = FWD_OLD.replace("return hidden_states", "raise RuntimeError('boom')")
    with edited(SCHED_UTILS, STOP_OLD, STOP_OLD.replace("request.max_tokens", "min(request.max_tokens, 5)")), edited(QWEN3, FWD_OLD, bad):
        r = reload()
        out = gen(llm)
    record("runtime_error_rollback", r["status"] == "rolled_back" and out == base, r)
    # 1b. A change inside the compiled backbone (the MLP): with torch.compile
    # the model is compiled again; the output changes, and is back after the
    # revert.
    with edited(QWEN3, MLP_OLD, MLP_OLD.replace("return x", "return x * 0")):
        r = reload()
        out = gen(llm)
    recompiled = any(f.get("recompiled") for f in r["phases"].get("finalize", []))
    r2 = reload()
    record("backbone_change", r["status"] == "committed" and out != base
           and recompiled == (MODE == "compile") and r2["status"] == "committed"
           and gen(llm) == base, r, action=r.get("action"),
           recompile_s=[f.get("timings", {}).get("recompile_s")
                        for f in r["phases"].get("finalize", [])])
    if MODE == "compile":
        # New code that only fails while being compiled (fullgraph=True
        # refuses a graph break): the eager rehearsal
        # passes, the compile in finalize raises -> the previous compiled code
        # is put back and its graphs captured again.
        bad = MLP_OLD.replace(
            "        return x\n",
            "        torch._dynamo.graph_break()  # a no-op unless compiled\n"
            "        return x\n")
        with edited(QWEN3, MLP_OLD, bad):
            r = reload()
            out = gen(llm)
        record("compile_failure_restores_compiled", r["status"] == "rolled_back"
               and "graph_break" in json.dumps(r.get("errors")) and out == base
               and r.get("rollback_clean"), r)

    if MODE != "compile":  # qwen3.py is compiled in: edits are rejected
        # Deleting a function: gone from the live module after the reload.
        src = open(QWEN3).read()
        try:
            open(QWEN3, "w").write(src + "\n\ndef _hs_tmp():\n    return 1\n")
            r1 = reload()
            open(QWEN3, "w").write(src)
            r2 = reload()
        finally:
            open(QWEN3, "w").write(src)
        removed = sorted({q for x in r2["phases"].get("prepare", [])
                          for rep in x.get("reports", []) for q in rep.get("removed", [])})
        record("deleted_function_removed", r1["status"] == "committed"
               and r2["status"] == "committed"
               and removed == ["vllm.model_executor.models.qwen3._hs_tmp"]
               and gen(llm) == base, r2, removed=removed)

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
    if MODE != "compile":
        # Model (worker) and scheduler (engine) change together; the new
        # schedule() raises on its first call, after the transaction was
        # reported committed: every process rolls back, workers included.
        fails = state()["probation_rollbacks"]
        # the recovery reschedules the requests, possibly in other batches:
        # where greedy output depends on the batch (e.g. A5000), a prompt run
        # alone is as valid a reference as the three together
        solo = [gen1(llm, p) for p in PROMPTS]
        with edited(QWEN3, FWD_OLD, FWD_OLD.replace("return hidden_states",
                                                    ZERO)), \
             edited(SCHEDULER, SCHED_OLD, SCHED_OLD + "        raise RuntimeError('boom')\n"):
            r = reload()
            out = gen(llm)
            after = state()
        record("first_step_failure_rolls_back_all", r["status"] == "committed"
               and after["probation_rollbacks"] == fails + 1
               and all(o in (b, a) for o, b, a in zip(out, base, solo)), r, state=after)
        r = reload()  # files restored: the live code already is the old code
        record("after_first_step_rollback_noop", r["status"] == "noop"
               and gen(llm) == base, r)
    # (with PP only the first stage sees input_ids: it would fail alone and
    # leave the next stage waiting for its activations, which probation cannot
    # recover; the engine fails instead, see probation.py)
    if MODE != "compile" and kwargs.get("pipeline_parallel_size", 1) == 1:
        # New code that only fails on real input (dummy batches are all token
        # 0): every check before the swap passes, the first real prefill
        # raises. The reload is on probation: every process rolls back, the
        # requests that ran fail with the reason, the engine keeps serving.
        # (a token no earlier prompt has: the dummy batches read the input
        # buffer, which may still hold real tokens, and every rank must see it)
        tok = llm.get_tokenizer()
        rare = tok.encode(" zebra", add_special_tokens=False)[-1]
        assert all(rare not in tok.encode(p) for p in PROMPTS)
        fails = state()["probation_rollbacks"]
        bad = FWD_OLD.replace(
            "        return hidden_states\n",
            "        if (input_ids is not None\n"
            "                and not torch.cuda.is_current_stream_capturing()\n"
            f"                and bool((input_ids == {rare}).any())):\n"
            "            raise RuntimeError('real input only')\n"
            "        return hidden_states\n")
        with edited(QWEN3, FWD_OLD, bad):
            r = reload()
            try:
                outs = llm.generate(PROMPTS + ["A zebra"], SP, use_tqdm=False)
                failed = str([o.outputs[0].finish_reason for o in outs])
            except Exception as e:  # the requests failed with the reason
                failed = f"raised {type(e).__name__}: {e}"
            after = state()
        out = gen(llm)  # previous code, engine alive
        r2 = reload()  # file restored: the live code already is the old code
        record("probation_rollback_on_real_input", r["status"] == "committed"
               and after["probation_rollbacks"] == fails + 1
               and "real input only" in str(after["last_probation_failure"])
               and out == base and r2["status"] == "noop"
               and (failed.startswith("raised") or "length" not in failed), r,
               generate=failed[:200], state=after)
        # Probation ends after probation_steps model steps: the transaction is
        # finished (nothing left to roll back).
        with edited(QWEN3, FWD_OLD, FWD_OLD.replace("return hidden_states", ZERO)):
            r = reload(probation_steps=3)
            pending = state()["probation_pending"]
            gen(llm)
            after = state()
        reload()
        record("probation_settles", r["status"] == "committed"
               and pending == [r["txn"]] and after["probation_pending"] == [], r,
               pending=pending, after=after["probation_pending"])
    if MODE != "compile":
        # New code that fails on the last rank only past position 100 (the
        # test's own requests stay below): the rehearsal's decode over 256
        # tokens of context catches it before finalize, where with TP the
        # other ranks would wait in a real collective.
        bad = FWD_OLD.replace(
            "        return hidden_states\n",
            "        from vllm.distributed import get_tensor_model_parallel_rank\n"
            f"        if get_tensor_model_parallel_rank() == {tp - 1} and positions.max() > 100:\n"
            "            raise RuntimeError('long context on the last rank only')\n"
            "        return hidden_states\n")
        with edited(QWEN3, FWD_OLD, bad):
            r = reload()
            out = gen(llm)
        failed = [p for p in ("build", "rehearse", "finalize")
                  if any(not x.get("ok", True) for x in r["phases"].get(p, []))]
        record("long_context_error_in_rehearse", r["status"] == "rolled_back"
               and out == base and failed == ["rehearse"], r, failed_phase=failed)
    if MODE != "compile":
        # Communication analysis: a new collective whose result is unused is
        # reported statically and by the rehearsal (TP > 1), and committed.
        def gather(cond="True", rows="1"):
            return FWD_OLD.replace(
                "        return hidden_states\n",
                "        from vllm.distributed import (get_tensor_model_parallel_rank,\n"
                "                                      tensor_model_parallel_all_gather)\n"
                f"        if isinstance(hidden_states, torch.Tensor) and {cond}:\n"
                f"            tensor_model_parallel_all_gather(hidden_states[:{rows}])\n"
                "        return hidden_states\n")

        with edited(QWEN3, FWD_OLD, gather()):
            r = reload()
            out = gen(llm)
        comm = r.get("comm", {})
        static = any("+tensor_model_parallel_all_gather" in c
                     for c in comm.get("static", []))
        rehearsal = tp == 1 or any("all_gather (1, " in c
                                   for c in comm.get("rehearsal", []))
        record("comm_change_reported", r["status"] == "committed" and out == base
               and static and rehearsal, r, comm=comm)
        reload()
        if tp > 1:
            # The ranks would issue different collectives (one rank more, or
            # other shapes): the rehearsal traces differ, rolled back before
            # any rank enters a real collective, where this would hang.
            for name, edit in (
                ("rank_dependent_collective",
                 gather(f"get_tensor_model_parallel_rank() == {tp - 1}")),
                ("rank_dependent_shape",
                 gather(rows="1 + get_tensor_model_parallel_rank()"))):
                with edited(QWEN3, FWD_OLD, edit):
                    r = reload()
                    out = gen(llm)
                errs = " ".join(str(e) for e in r.get("errors", []))
                record(name, r["status"] == "rolled_back" and out == base
                       and "issue different collectives" in errs, r, error=errs[:300])

        # Verification against a baseline taken before commit.
        neutral = FWD_OLD.replace(
            "        return hidden_states\n",
            "        if isinstance(hidden_states, torch.Tensor):\n"
            "            hidden_states = hidden_states.clone()\n"
            "        return hidden_states\n")
        with edited(QWEN3, FWD_OLD, neutral):
            r = reload(same_output=True)
            out = gen(llm)
        v = r.get("verify", {})
        record("verify_same_output_commits", r["status"] == "committed"
               and out == base and v and all(x.get("output_diff", 0) == 0
                                             for x in v.values()), r, verify=v)
        reload()
        with edited(QWEN3, FWD_OLD, FWD_OLD.replace("return hidden_states", ZERO)):
            r = reload(same_output=True)
            out = gen(llm)
        errs = " ".join(str(e) for e in r.get("errors", []))
        record("verify_output_change_rolled_back", r["status"] == "rolled_back"
               and out == base and "changed the output" in errs, r, error=errs[:300])
        if MODE == "eager":  # a graph replay runs no Python: no slowdown there
            slow = FWD_OLD.replace("        return hidden_states\n",
                                   "        import time; time.sleep(0.05)\n"
                                   "        return hidden_states\n")
            with edited(QWEN3, FWD_OLD, slow):
                r = reload(max_slowdown=1.5)
                out = gen(llm)
            errs = " ".join(str(e) for e in r.get("errors", []))
            record("verify_slowdown_rolled_back", r["status"] == "rolled_back"
                   and out == base and "slower" in errs, r, error=errs[:300])
    pp = kwargs.get("pipeline_parallel_size", 1)
    if pp > 1 and MODE != "compile":
        # Only the last pipeline stage fails: caught by its rehearsal (a dummy
        # forward does no stage-to-stage transfer), so the first stage never
        # waits for it in a real transfer.
        bad = FWD_OLD.replace(
            "        return hidden_states\n",
            "        from vllm.distributed import get_pp_group\n"
            "        if get_pp_group().is_last_rank:\n"
            "            raise RuntimeError('last stage only')\n"
            "        return hidden_states\n")
        with edited(QWEN3, FWD_OLD, bad):
            r = reload()
            out = gen(llm)
        failed = [p for p in ("build", "rehearse", "finalize")
                  if any(not x.get("ok", True) for x in r["phases"].get(p, []))]
        record("pp_last_stage_error_in_rehearse", r["status"] == "rolled_back"
               and out == base and failed == ["rehearse"], r, failed_phase=failed)
    if tp > 1:
        # New code that raises on one rank only: caught by the rehearsal with
        # local collectives, before any rank waits in a real one.
        bad = FWD_OLD.replace(
            "        return hidden_states\n",
            "        from vllm.distributed import get_tensor_model_parallel_rank\n"
            f"        if get_tensor_model_parallel_rank() == {tp - 1}:\n"
            "            raise RuntimeError('last rank only')\n"
            "        return hidden_states\n")
        with edited(QWEN3, FWD_OLD, bad):
            r = reload()
            out = gen(llm)
        failed = [p for p in ("build", "rehearse", "finalize")
                  if any(not x.get("ok", True) for x in r["phases"].get(p, []))]
        record("rank_only_error_rolled_back", r["status"] == "rolled_back"
               and out == base and failed == ["rehearse"], r, failed_phase=failed)
        # One rank fails before any collective: everyone rolls back, no hang.
        # (A rank failing inside finalize: see e2e_watchdog.py.)
        last = f"worker{tp - 1}"
        for phase in ("commit", "build"):
            with edited(QWEN3, FWD_OLD, FWD_OLD.replace("return hidden_states",
                                                        ZERO)):
                r = reload(fault=f"{phase}:{last}")
                out = gen(llm)
            record(f"{phase}_fault_{last}_rollback",
                   r["status"] == "rolled_back" and out == base, r)

    # 6. __init__ change of a live module: the model is rebuilt in place, except
    # when it is compiled into the torch.compile graph (restart required).
    with edited(QWEN3, INIT_OLD, "        self.hs_new_attr = 1\n" + INIT_OLD):
        r = reload()
        out = gen(llm)
    if MODE == "compile":
        record("init_change_rejected", r["status"] == "rejected" and out == base
               and r.get("restart_required"), r)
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
