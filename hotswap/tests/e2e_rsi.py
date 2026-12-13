"""End-to-end trial runtime (rsi.py) on a live engine (1 GPU).

usage: python e2e_rsi.py {eager,graph,compile} [model]

Run against a copy of the vLLM sources (PYTHONPATH): trials write the files.
Prints a JSON summary on the last line.
"""

import difflib
import hashlib
import json
import os
import signal
import sys
import time

import vllm

from vllm_hotswap.rsi import CandidateError, Runtime

signal.signal(signal.SIGTERM, lambda *_: sys.exit(143))

MODE = sys.argv[1]
MODEL = sys.argv[2] if len(sys.argv) > 2 else "Qwen/Qwen3-0.6B"
ROOT = os.path.dirname(os.path.dirname(vllm.__file__))
QWEN3 = "vllm/model_executor/models/qwen3.py"
SCHED = "vllm/v1/core/sched/scheduler.py"
FWD_OLD = "        return hidden_states\n\n    def compute_logits(\n"
QKV_OLD = "        qkv, _ = self.qkv_proj(hidden_states)\n"
LOGITS_OLD = "        logits = self.logits_processor(self.lm_head, hidden_states)\n"
SCHED_OLD = "    def schedule(self, throttle_prefills: bool = False) -> SchedulerOutput:\n"
# with PP, an early stage returns IntermediateTensors: scale tensors only
MUL1 = ("        hidden_states = hidden_states * 1 if isinstance(hidden_states, "
        "torch.Tensor) else hidden_states\n")


def scaled(f):
    return FWD_OLD.replace("return hidden_states", f"return hidden_states * {f} if "
                           "isinstance(hidden_states, torch.Tensor) else hidden_states")


def text(rel):
    return open(os.path.join(ROOT, rel)).read()


def edit(rel, old, new):
    src = text(rel)
    assert src.count(old) == 1, (rel, old)
    return src.replace(old, new)


def diff(rel, new):
    return "".join(difflib.unified_diff(
        text(rel).splitlines(True), new.splitlines(True), f"a/{rel}", f"b/{rel}"))


def digest():
    return {p: hashlib.sha256(text(p).encode()).hexdigest() for p in (QWEN3, SCHED)}


def main():
    kw = dict(gpu_memory_utilization=0.4, max_model_len=4096)
    if MODE == "eager":
        kw["enforce_eager"] = True
    elif MODE == "graph":
        kw["compilation_config"] = {"mode": 0, "cudagraph_mode": "FULL_DECODE_ONLY"}
    kw.update(json.loads(os.environ.get("HOTSWAP_TEST_KW", "{}")))
    before = digest()
    journal = os.path.join(os.environ.get("TMPDIR", "/tmp"), f"rsi_{MODE}.jsonl")
    if os.path.exists(journal):
        os.remove(journal)
    ev = {"repeats": 3, "workloads": [
        {"name": "decode", "num_prompts": 32, "input_len": 64, "output_len": 64},
        {"name": "prefill", "num_prompts": 32, "input_len": 1024, "output_len": 1}]}
    rt = Runtime(MODEL, kw, ev, journal=journal)
    checks, out = {}, {"mode": MODE, "status": rt.status()}
    checks["reference_reproducible"] = rt.reference_noise["max_abs"] == 0.0
    try:
        # cost preview: a forward change in graph mode needs a recapture
        prev = rt.preview({"files": {QWEN3: edit(
            QWEN3, FWD_OLD, MUL1 + FWD_OLD)}})
        out["preview"] = prev
        checks["preview"] = prev["status"] == "dry_run" and prev["predicted_action"] == {
            "eager": "python", "graph": "graphs", "compile": "compile"}[MODE]
        checks["preview_restored"] = digest() == before
        # a change the live engine cannot see (read at startup): a note says so
        envs = text("vllm/envs.py")
        pn = rt.preview({"files": {"vllm/envs.py": envs + "\n# unused\n"}})
        checks["preview_note"] = (any("vllm/envs.py" in n for n in pn.get("notes", []))
                                  and text("vllm/envs.py") == envs)

        # 1. numerics-preserving change (as a diff): same
        same = edit(QWEN3, FWD_OLD, MUL1 + FWD_OLD)
        r1 = rt.trial({"diff": diff(QWEN3, same)}, label="noop-mul")
        out["same"] = r1
        # usually exact, but kernel choice can vary from run to run (Inductor
        # benchmarks kernels; seen once in eager on H100: 0.084 on the first
        # trial, 0 later): within tolerance. A wrong code version is far off
        # (halving the hidden states: 3.7).
        exact = lambda r: "correctness" in r and (  # noqa: E731
            r["correctness"]["max_abs"] == 0.0 or r["correctness"]["pass"])
        checks["same"] = r1["verdict"] == "same" and exact(r1)
        checks["timestamps"] = (r1["ended"] > r1["started"] and r1["idle_s"] >= 0
                                and r1["elapsed_s"] >= 0
                                and r1["ended"] - r1["started"] >= r1["timings"]["total_s"] - 0.01)
        checks["restored_after_trial"] = digest() == before

        # 2. wrong numerics: incorrect (no perf run)
        r2 = rt.trial({"files": {QWEN3: edit(
            QWEN3, FWD_OLD, scaled(0.5))}},
                      label="halve")
        out["incorrect"] = r2
        checks["incorrect"] = r2["verdict"] == "incorrect" and "perf" not in r2

        # 3. lazy revert: the next trial starts from the halved code and must
        #    come back to exact reference numerics
        r3 = rt.trial({"diff": diff(QWEN3, same)}, perf=False, label="after-halve")
        checks["lazy_revert_exact"] = exact(r3) and r3["verdict"] == "unmeasured"
        if MODE == "compile":  # back to the code of trial 1: compiled already
            checks["compile_reused"] = r3["reload"].get("compile_reused", False)
            out["reused_apply_s"] = r3["timings"]["apply_s"]

        # 4. slower scheduler: worse
        slow = edit(SCHED, SCHED_OLD, SCHED_OLD + "        import time; time.sleep(0.03)\n")
        r4 = rt.trial({"files": {SCHED: slow}}, label="sleep")
        out["slower"] = r4
        # (sleeping in schedule() also batches prefills together: "mixed";
        # long enough not to hide behind a PP pipeline)
        checks["slower"] = (r4["verdict"] in ("worse", "mixed") and r4["correctness"]["pass"]
                            and r4["perf"]["decode"]["verdict"] == "slower")

        # 5. a candidate that raises in the forward: crashed, engine survives
        boom = edit(QWEN3, LOGITS_OLD, LOGITS_OLD + (
            "        if hidden_states.shape[0] == 1: raise RuntimeError('boom')\n"))
        r5 = rt.trial({"files": {QWEN3: boom}}, label="boom")
        out["crashed"] = r5
        checks["crashed"] = r5["verdict"] == "crashed" and rt.restarts == 0
        # the agent sees where it raised
        checks["traceback"] = "boom" in r5.get("traceback", "") and "qwen3.py" in r5.get(
            "traceback", "")

        # 6. numerics may change on purpose: not gated
        r6 = rt.trial({"files": {QWEN3: edit(
            QWEN3, FWD_OLD, scaled(0.8))}},
                      expect="any", perf=False, label="any")
        checks["expect_any"] = r6["verdict"] == "unmeasured" and not r6["correctness"]["pass"]

        # 7. not allowed / bad diff
        for name, cand in (("deny", {"files": {"../etc/x.py": ""}}),
                           ("bad_diff", {"diff": "--- a/vllm/x.py\n+++ b/vllm/x.py\n@@ junk"})):
            try:
                rt.trial(cand)
                checks[name] = False
            except CandidateError as e:
                checks[name] = True
                out[name] = str(e)

        # 8. accept the numerics-preserving change right after measuring it
        r8 = rt.trial({"diff": diff(QWEN3, same)}, label="to-accept")
        t = time.perf_counter()
        acc = rt.accept(r8["id"], cold=MODE == "eager")
        out["accept"] = {**acc, "wall_s": round(time.perf_counter() - t, 3)}
        # (the holdout workloads: no change)
        checks["accept_noop"] = acc["status"] == "accepted" and text(QWEN3) == same
        if MODE == "eager":
            checks["accept_cold"] = acc.get("cold", {}).get("match", False)
        r9 = rt.trial({"files": {SCHED: slow}}, perf=False, label="after-accept")
        checks["after_accept"] = r9["correctness"]["pass"] and text(QWEN3) == same
        out["journal_lines"] = sum(1 for _ in open(journal))
        checks["journal"] = out["journal_lines"] == 9
        # 8b. a faster candidate: accept the slow scheduler as the baseline,
        # then the original one is "better", confirmed on a fresh baseline
        orig_sched = text(SCHED)
        rs_ = rt.trial({"files": {SCHED: slow}}, label="slow-base")
        # slower on the holdout workloads too: refused, unless forced
        refused = rt.accept(rs_["id"])
        out["holdout_refused"] = refused
        checks["holdout_refused"] = (refused["status"] == "rejected_holdout"
                                     and text(SCHED) == orig_sched)
        forced = rt.accept(rs_["id"], force=True)
        checks["holdout_forced"] = forced["status"] == "accepted" and text(SCHED) == slow
        rb = rt.trial({"files": {SCHED: orig_sched}}, label="faster")
        out["faster"] = rb
        checks["better_confirmed"] = (rb["verdict"] == "better" and "confirm_s" in rb["timings"]
                                      and rb["perf"]["_overall"].get("fresh_baseline"))
        acc_b = rt.accept(rb["id"])
        checks["baseline_back"] = (acc_b["status"] == "accepted" and text(SCHED) == orig_sched
                                   and acc_b["holdout_vs_start"] < 1.1)
        # 8c. where the time goes, on the baseline and on a candidate
        prof = rt.profile(rows=300)
        pc = rt.profile({"files": {SCHED: slow}}, rows=300)
        out["profile"] = {"wall_s": prof.get("wall_s"), "error": prof.get("error"),
                          "cand_wall_s": pc.get("wall_s"), "cand_error": pc.get("error"),
                          "kernels": (prof.get("workers") or [{}])[0].get("kernels", [])[:3],
                          "engine": (prof.get("engine") or {}).get(
                              "vllm_by_cumulative_time", [])[:5]}
        w0 = prof["workers"][0]
        checks["profile_attribution"] = (
            any("qwen3.py" in k.get("launched_by", "") for k in w0["kernels"][:5])
            and any("qwen3.py" in o["at"] for o in w0.get("ops", [])[:5])
            # which projection: the module called from the model's forward
            and any(o["at"].startswith(("Qwen3Attention.forward > ", "Qwen3MLP.forward > "))
                    and "Linear" in o["at"] for o in w0.get("ops", [])))
        out["profile"]["ops"] = w0.get("ops", [])[:3]
        checks["profile"] = (not prof.get("error") and prof["workers"][0]["kernels"]
                             and prof["workers"][0]["gpu_busy_s"] > 0
                             and any("scheduler.py" in r["fn"] for r in
                                     prof["engine"]["vllm_by_cumulative_time"]
                                     + prof["engine"]["by_self_time"])
                             and pc.get("code") == "candidate" and not pc.get("error")
                             and pc["wall_s"] > prof["wall_s"])
        checks["profile_restored"] = text(SCHED) == orig_sched
        checks["profile_unprofiled"] = 0 < prof.get("unprofiled_s", 0) < prof["wall_s"]
        # 8d. a stale baseline is measured again before the trial
        keep, rt.refresh_s = rt.refresh_s, 0
        rf = rt.trial({"files": {SCHED: orig_sched + "\n"}}, label="refresh")
        rt.refresh_s = keep
        checks["baseline_refresh"] = "rebaseline_s" in rf["timings"] and rf["verdict"] == "same"
        rs = [r1, r2, r3, r4, r5, r6, r8, r9, rb]
        if MODE == "eager":
            # 9. the process dies: crashed, the engine restarts on the baseline
            die = edit(QWEN3, LOGITS_OLD, LOGITS_OLD + (
                "        if hidden_states.shape[0] == 1: import os; os._exit(3)\n"))
            r10 = rt.trial({"files": {QWEN3: die}}, label="exit")
            out["exit"] = r10
            ok = rt.trial({"files": {SCHED: slow}}, perf=False, label="after-exit")
            checks["process_exit"] = (r10["verdict"] == "crashed" and rt.restarts == 1
                                      and ok["correctness"]["pass"])
            # the process dies while the candidate serves the evaluation
            die2 = edit(SCHED, SCHED_OLD, SCHED_OLD + (
                "        if self.requests: import os; os._exit(3)\n"))
            r12 = rt.trial({"files": {SCHED: die2}}, label="exit-eval")
            out["exit_eval"] = r12
            ok2 = rt.trial({"files": {SCHED: slow}}, perf=False, label="after-exit-eval")
            checks["process_exit_eval"] = (r12["verdict"] == "crashed" and rt.restarts == 2
                                           and ok2["correctness"]["pass"])
            rs += [r12, ok2]
            # 9b. a rollback that leaves a residue (fault in abort) freezes
            #     reloads; the next trial restarts the engine
            always = edit(QWEN3, FWD_OLD, "        raise RuntimeError('always')\n" + FWD_OLD)
            rt._put({QWEN3: always})
            dirty = rt.reload(fault="abort")
            rt._restore()
            refused = rt.reload()
            r13 = rt.trial({"files": {SCHED: slow}}, perf=False, label="after-frozen")
            out["fail_closed"] = {"dirty": dirty.get("rollback_clean"),
                                  "refused": refused.get("errors"), "trial": r13}
            checks["fail_closed"] = (dirty["status"] == "rolled_back"
                                     and dirty["rollback_clean"] is False
                                     and refused.get("frozen") is True
                                     and r13["reload"].get("action") == "restart"
                                     and r13["correctness"]["pass"] and rt.restarts == 3)
            rs.append(r13)
            # 9c. a candidate that never returns: killed after the timeout
            hang = edit(SCHED, SCHED_OLD, SCHED_OLD + (
                "        while self.requests: pass\n"))
            keep, rt.timeout_s = rt.timeout_s, 60
            r14 = rt.trial({"files": {SCHED: hang}}, label="hang")
            rt.timeout_s = keep
            out["hang"] = r14
            ok4 = rt.trial({"files": {SCHED: slow}}, perf=False, label="after-hang")
            checks["timeout"] = (r14["verdict"] == "timeout" and rt.restarts == 4
                                 and 60 <= r14["timings"]["total_s"] < 200
                                 and ok4["correctness"]["pass"])
            rs += [r14, ok4]
            # 10. needs a restart (__init__ of a live non-model object)
            init = edit(SCHED, "        self.vllm_config = vllm_config\n",
                        "        self.vllm_config = vllm_config\n        self._x = 1\n")
            r11 = rt.trial({"files": {SCHED: init}}, perf=False, label="init")
            out["init"] = r11
            checks["restart_required"] = (r11["reload"].get("action") == "restart"
                                          and r11["correctness"]["pass"])
            rs += [r10, ok, r11]
        # 11. a candidate that changes state outside the reloaded code (a
        #     method of a class in another module): reverting the code leaves
        #     it behind; the trial notices and restarts the engine
        leak = text(QWEN3) + (
            "\nfrom vllm.model_executor.layers import logits_processor as _lp\n"
            "_get = _lp.LogitsProcessor._get_logits\n"
            "_lp.LogitsProcessor._get_logits = lambda self, *a, **k: _get(self, *a, **k) * 0.5\n")
        n = rt.restarts
        rl = rt.trial({"files": {QWEN3: leak}}, label="leak")
        out["leak"] = {k: rl.get(k) for k in ("verdict", "leaked_state", "timings")}
        rc = rt.trial({"files": {SCHED: slow}}, perf=False, label="after-leak")
        checks["leaked_state"] = (rl["verdict"] == "incorrect" and "leaked_state" in rl
                                  and rt.restarts == n + 1 and exact(rc))
        rs += [rf, rl, rc]
        # 11b. a candidate that adds a torch.library op and calls it inside
        #      the model (the compiled region in compile mode)
        op = f"hs_ident_{os.getpid()}"
        newop = edit(QWEN3, QKV_OLD, QKV_OLD + f"        qkv = torch.ops.vllm.{op}(qkv)\n") + (
            "\nfrom vllm.utils.torch_utils import direct_register_custom_op\n\n\n"
            "def _hs_ident(x: torch.Tensor) -> torch.Tensor:\n    return x.clone()\n\n\n"
            "def _hs_ident_fake(x: torch.Tensor) -> torch.Tensor:\n"
            "    return torch.empty_like(x)\n\n\n"
            f"direct_register_custom_op({op!r}, _hs_ident, fake_impl=_hs_ident_fake)\n")
        ro = rt.trial({"files": {QWEN3: newop}}, perf=False, label="new-op")
        out["new_op"] = {k: ro.get(k) for k in ("verdict", "error", "reload")}
        checks["new_op"] = ro["verdict"] == "unmeasured" and ro["correctness"]["pass"]
        rs.append(ro)
        # 12. the tolerance follows the reference's own noise
        st = rt.status()
        checks["tolerance"] = st["tolerance"] == round(max(
            0.1, 3 * st["reference_noise"]["max_abs"]), 6) and rc["correctness"][
                "tolerance"] == st["tolerance"]
        # 13. engine arguments: the candidate runs in its own engine; the next
        #     trial without them goes back to the baseline's
        n = rt.restarts
        ra = rt.trial({"llm": {"max_num_seqs": 48}}, label="llm")
        out["llm"] = {k: ra.get(k) for k in ("verdict", "reload", "timings", "llm")}
        rn = rt.trial({"files": {SCHED: slow}}, perf=False, label="after-llm")
        checks["llm_trial"] = (ra["reload"].get("action") == "restart"
                               and ra["correctness"]["pass"] and "perf" in ra
                               and rn["correctness"]["pass"]
                               and rt.restarts >= n + 2)
        try:
            rt.trial({"llm": {"dtype": "float32"}})
            checks["llm_fixed"] = False
        except CandidateError:
            checks["llm_fixed"] = True
        # accepted: its arguments are the baseline's (right after its trial:
        # the same engine, no restart)
        ra2 = rt.trial({"llm": {"max_num_seqs": 48}}, perf=False, label="llm-accept")
        n = rt.restarts
        acc_l = rt.accept(ra2["id"], force=True)
        rn2 = rt.trial({"files": {SCHED: slow}}, perf=False, label="after-llm-accept")
        checks["llm_accept"] = (acc_l["status"] == "accepted"
                                and rt.status()["llm"].get("max_num_seqs") == 48
                                and rt.restarts == n and rn2["correctness"]["pass"])
        # restart=true for code read only at startup
        rr = rt.trial({"files": {SCHED: text(SCHED) + "\n"}, "restart": True},
                      perf=False, label="restart")
        checks["restart_trial"] = (rr["reload"].get("action") == "restart"
                                   and rr["correctness"]["pass"] and "notes" not in rr)
        # 14. engine arguments the engine cannot start with: the engine
        #     process's error comes back, and the baseline keeps working
        rf = rt.trial({"llm": {"kv_cache_memory_bytes": 1}}, label="no-start")
        out["no_start"] = {k: rf.get(k) for k in ("verdict", "reload")}
        errs = " ".join(rf["reload"].get("errors", []))
        rb2 = rt.trial({"files": {SCHED: slow}}, perf=False, label="after-no-start")
        checks["engine_no_start"] = (rf["verdict"] == "crashed"
                                     and rf["reload"]["status"] == "rolled_back"
                                     and "(RuntimeError: Engine core initialization" in errs
                                     and rb2["correctness"]["pass"])
        rs += [ra, rn, ra2, rn2, rr, rf, rb2]
        out["timings"] = {r["label"]: r["timings"] for r in rs}
    finally:
        rt.close()
        # undo the accepted change
        for rel in (QWEN3, SCHED):
            src = text(rel)
            if hashlib.sha256(src.encode()).hexdigest() != before[rel]:
                open(os.path.join(ROOT, rel), "w").write(
                    src.replace(MUL1, ""))
    checks["sources_back"] = digest() == before
    out["checks"] = checks
    out["all_ok"] = all(checks.values())
    print(json.dumps(out, default=str))


if __name__ == "__main__":
    main()
