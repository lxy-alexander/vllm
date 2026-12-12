"""Engine-core coordinator: installed as the ``EngineCore.hot_reload``
utility method by the plugin.

Protocol (all at a step boundary, generation paused in "keep" mode until the
current batch finishes). Once a change has been applied everywhere, requests
that already ran on the old code are aborted (or, with inflight="recompute",
preempted), and the prefix/KV and encoder caches are cleared, so nothing the
old code computed is reused.

1. prepare  -- every process (engine core + all workers) stages the new code
               and dry-patches it; workers classify GPU impact. Any failure or
               a source-hash mismatch between ranks -> abort, nothing changed.
2. commit   -- every process patches in place (CPU only, no collectives).
               Any failure -> abort everywhere.
3. build    -- workers do rank-local GPU work (rebuild the model when an
               __init__ changed). Failure -> abort everywhere.
   rehearse -- workers run the new forward alone over the rehearsal shapes,
               collectives replaced by local stand-ins that record them: a
               rank-dependent failure, or ranks of a group issuing different
               collectives (op, shape, dtype, order), aborts everywhere before
               any rank enters a real collective.
   finalize -- workers recapture CUDA graphs if needed and run a forward probe
               (which includes the TP/PP collectives); with verify, compare
               the speed and output of a decode step with the baseline taken
               before commit. Failure -> abort everywhere, graphs recaptured
               with the old code. A watchdog turns a rank blocked in a
               collective (a peer failed) into a fast worker exit.
4. probation -- generation resumes on the new code, the transaction still
               open everywhere: a step that raises within probation_steps /
               probation_s rolls every process back (probation.py).
5. finish   -- the new code becomes the baseline.
"""

from __future__ import annotations

import collections
import logging
import os
import signal
import threading
import time
import uuid
from concurrent.futures import Future
from typing import Any

from . import auto, probation, versions
from . import txn as _txn
from . import worker_ops

logger = logging.getLogger("vllm.hotswap")


#: Allocator noise tolerated after a rollback (bytes).
_HBM_SLACK = 16 << 20


def _engine_phase(core: Any, txn_id: str, phase: str, opts: dict | None = None) -> dict:
    if phase == "prepare":
        return _txn.run_phase(txn_id, phase, worker_ops.engine_prepare, opts=opts,
                              role="engine")
    fns = {
        "commit": lambda t: t.commit(),
        "abort": lambda t: (t.abort(), {"rolled_back": True})[1],
        "finish": lambda t: t.finish(),
    }
    if phase == "abort" and txn_id not in _txn.TRANSACTIONS:
        return {"ok": True, "role": "engine", "rolled_back": False}
    return _txn.run_phase(txn_id, phase, fns[phase], role="engine")


def _rpc(core: Any, fn, *args, timeout: float | None) -> list[dict]:
    try:
        return core.collective_rpc(fn, timeout=timeout, args=args)
    except Exception as e:  # executor-level failure (timeout, dead worker)
        return [{"ok": False, "role": "executor", "error": f"{type(e).__name__}: {e}"}]


def _check(results: list[dict]) -> list[dict]:
    return [r for r in results if not r.get("ok")]


def _abort_all(core: Any, txn_id: str, timeout: float | None) -> list[dict]:
    # Workers first: one sharing this process must still see the transaction
    # to recapture graphs it already rebuilt with the new code.
    workers = _rpc(core, worker_ops.abort, txn_id, timeout=timeout)
    return [_engine_phase(core, txn_id, "abort")] + workers


def _drop_stale_generation(core: Any, inflight: str) -> int:
    """Drop everything the old code computed. Requests that have not started
    (e.g. the one that triggered an automatic reload) are kept."""
    from vllm.v1.request import RequestStatus

    aborted = []
    if inflight == "abort":
        started = [
            rid for rid, r in core.scheduler.requests.items()
            if not r.is_finished() and (r.num_computed_tokens or r.num_output_tokens)
        ]
        aborted = core.scheduler.finish_requests(started, RequestStatus.FINISHED_ABORTED)
        send = getattr(core, "_send_abort_outputs", None)
        if send is not None and aborted:
            send(aborted)
    # Preempts whatever is still running, so its KV is recomputed.
    core._reset_caches()
    return len(aborted)


def _rehearse_shapes(core: Any) -> list[dict]:
    """A small prefill, a full-budget prefill, and a decode batch at least as
    large and as long as the one being served."""
    running = list(getattr(core.scheduler, "running", []))
    ctx = max((r.num_computed_tokens for r in running), default=0)
    budget = core.vllm_config.scheduler_config.max_num_batched_tokens
    return [{"tokens": 8}, {"tokens": budget},
            {"reqs": max(8, len(running)), "context": max(256, ctx)}]


def _trace_mismatch(results: list[dict]) -> str | None:
    """The ranks of a group must issue the same collectives in the same order
    with the same shapes, or the real ones would hang or mix up data."""
    groups: dict[str, list[tuple[str, list[str]]]] = {}
    for r in results:
        for key, calls in r.pop("trace", {}).items():
            groups.setdefault(key, []).append((r["role"], calls))
    for key, members in groups.items():
        ref_role, ref = members[0]
        for role, calls in members[1:]:
            if calls == ref:
                continue
            i = next((i for i, (a, b) in enumerate(zip(ref, calls)) if a != b),
                     min(len(ref), len(calls)))
            at = lambda c: c[i] if i < len(c) else "nothing"  # noqa: E731
            return (f"ranks of group {key} issue different collectives in the "
                    f"rehearsal: {ref_role} {len(ref)} calls, {role} {len(calls)}; "
                    f"call #{i}: {ref_role} {at(ref)}, {role} {at(calls)}")
    return None


#: What a reload took, from cheapest to dearest (report["action"]).
ACTIONS = ("none", "python", "graphs", "compile", "rebuild", "restart")


def _action(report: dict) -> str:
    phases = report["phases"]
    results = [r for out in phases.values() for r in out]
    if any(r.get("restart_required") for r in results):
        report["restart_required"] = True
        return "restart"
    if report["status"] in ("noop", "rejected") or "commit" not in phases:
        return "none"
    if any(r.get("rebuilt") for r in results):
        return "rebuild"
    if any(r.get("recompiled") for r in results):
        return "compile"
    if any(r.get("recaptured") for r in results):
        return "graphs"
    return "python"


def _predict(prep: list[dict]) -> str:
    """The action a reload would take, from the prepare results."""
    if any(r.get("restart_required") for r in prep):
        return "restart"
    for key, action in (("rebuild", "rebuild"), ("recompile", "compile"),
                        ("graphs", "graphs")):
        if any(r.get(key) for r in prep):
            return action
    return "python"


def _planned_restart(txn_id: str) -> bool:
    """Stop the server for the supervisor to start it again (the reply to this
    reload goes out first)."""
    if not os.environ.get("VLLM_HOTSWAP_SUPERVISED"):
        logger.warning("hot_reload %s: restart=True needs the supervisor "
                       "(python -m vllm_hotswap.supervisor): not restarting", txn_id)
        return False
    versions.journal("restart", txn_id)
    logger.warning("hot_reload %s: the change needs a restart: stopping the server "
                   "for the supervisor to restart it", txn_id)
    timer = threading.Timer(2.0, os.killpg, args=(os.getpgid(0), signal.SIGTERM))
    timer.daemon = True
    timer.start()
    return True


def run(core: Any, opts_dict: dict | None) -> dict:
    opts = _txn.Options.from_dict(opts_dict)
    txn_id = uuid.uuid4().hex[:12]
    t0 = time.perf_counter()
    report: dict[str, Any] = {"txn": txn_id, "status": None, "phases": {}}

    def done(status: str, **extra) -> dict:
        report["status"] = status
        report.update(extra)
        report["action"] = _action(report)
        if report.get("restart_required") and opts.restart:
            report["restarting"] = _planned_restart(txn_id)
        report["total_s"] = round(time.perf_counter() - t0, 4)
        if getattr(core.model_executor, "is_failed", False):
            # a worker died (e.g. exited by the collective watchdog): nothing
            # was rolled back on it, and the engine cannot serve any more
            report["engine_failed"] = True
            report["status"] = status = "failed"
            logger.error("hot_reload %s: a worker process is gone, the engine "
                         "cannot recover: restart the server", txn_id)
        errors = "; ".join(str(e.get("error", e) if isinstance(e, dict) else e)
                           for e in report.get("errors", []))[:500]
        logger.warning("hot_reload %s: %s in %.3fs%s", txn_id, status,
                       report["total_s"], f" ({errors})" if errors else "")
        for w in report.get("warnings", []):
            logger.warning("hot_reload %s: %s", txn_id, w)
        auto.record(report)
        if report.get("attempted") and status in ("rejected", "rolled_back"):
            versions.journal("rolled_back", txn_id)
        return report

    if _HELD:
        return done("rejected", errors=[f"reload {list(_HELD)} awaits hot_reload_decide"])
    if _FROZEN:
        return done("rejected", frozen=True, errors=[f"{_FROZEN}: restart"])
    probation.settle_pending()
    timeout = opts.timeout
    od = dict(opts_dict or {})
    if opts.rehearse_shapes is None:
        od["rehearse_shapes"] = _rehearse_shapes(core)
    if opts.fault_dp is not None and opts.fault_dp != _dp_rank(core):
        od["fault"] = None
    prep: list[dict] = []

    def abort() -> None:
        """Roll back everywhere, then check every process runs the code objects
        it ran before (live_fp) and that no GPU memory was left behind."""
        global _FROZEN
        out = report["phases"]["abort"] = _abort_all(core, txn_id, timeout)
        stale = {r["role"]: r["not_restored"] for r in out if r.get("not_restored")}
        residual = {r["role"]: r["hbm_delta"] for r in out if "hbm_delta" in r}
        report["rollback_clean"] = not stale and all(r.get("ok") for r in out) and all(
            abs(d) < _HBM_SLACK for d in residual.values())
        report["not_restored"] = stale
        report["hbm_residual_bytes"] = residual
        if not report["rollback_clean"]:
            # what runs now is neither version: refuse further reloads
            _FROZEN = (f"reload {txn_id} did not roll back cleanly (code not "
                       f"restored {stale}, GPU memory {residual})")
            logger.error("hot_reload %s: rollback left a residue: code not restored "
                         "%s, GPU memory %s; further reloads are refused until a "
                         "restart", txn_id, stale, residual)

    for attempt in range(2):
        prep = [_engine_phase(core, txn_id, "prepare", od)] + _rpc(
            core, worker_ops.prepare, txn_id, od, timeout=timeout
        )
        report["phases"]["prepare"] = prep
        if failed := _check(prep):
            abort()
            return done("rejected", errors=failed)
        # Workers run the same code, so they must detect the same changes. A
        # rank may miss an edit when it sees a stale mtime (e.g. NFS attribute
        # cache on another node): stage the union explicitly, which hashes the
        # file contents, and reject if the ranks still disagree.
        found = {r["role"]: sorted(r.get("modules", {})) for r in prep
                 if r["role"].startswith("worker")}
        if len({tuple(v) for v in found.values()}) <= 1:
            break
        _abort_all(core, txn_id, timeout)
        if attempt or opts.modules is not None:
            return done("rejected", errors=[f"ranks detected different changes: {found}"])
        od["modules"] = sorted({m for v in found.values() for m in v})
        report["restaged"] = od["modules"]
        txn_id = uuid.uuid4().hex[:12]
        report["txn"] = txn_id
    # All ranks must stage byte-identical sources for every module they share.
    seen: dict[str, str] = {}
    for r in prep:
        for mod, h in r.get("modules", {}).items():
            if seen.setdefault(mod, h) != h:
                abort()
                return done("rejected", errors=[f"source of {mod} differs between ranks"])
    report["modules"] = sorted(seen)
    warnings = []
    if stale := sorted({s for r in prep for s in r.get("stale_state", [])}):
        warnings.append(
            f"kept the live value of {', '.join(stale)}: its initial value in the "
            "source changed, restart for the edit to take effect")
    if closures := sorted({s for r in prep for s in r.get("stale_closures", [])}):
        warnings.append(
            f"functions created at runtime from {', '.join(closures)} keep the old "
            "code (the inner function was deleted or captures other variables): "
            "restart for the edit to reach them")
    if comm := sorted({c for r in prep for c in r.get("comm", [])}):
        report["comm"] = {"static": comm}
        for c in comm:
            logger.info("hot_reload %s: %s", txn_id, c)
    if warnings:
        report["warnings"] = warnings
    if not seen:
        _abort_all(core, txn_id, timeout)
        return done("noop")
    effective = sorted({m for r in prep for m in r.get("effective", [])})
    report["effective"] = effective
    if not effective:
        # Only comments/line numbers moved: patch for accurate tracebacks and
        # record the new baseline, no GPU work.
        if not opts.dry_run:
            for fn, ph in ((worker_ops.commit, "commit"), (worker_ops.finish, "finish")):
                _engine_phase(core, txn_id, ph)
                _rpc(core, fn, txn_id, timeout=timeout)
        else:
            _abort_all(core, txn_id, timeout)
        return done("noop")
    if opts.dry_run:
        abort()
        return done("dry_run", predicted_action=_predict(prep))

    files = {}
    for r in prep:
        files.update(r.get("versions") or {})
    if files:  # from here on the new code runs: a crash blames this reload
        versions.journal("attempt", txn_id, files=files)
        report["attempted"] = True
    if opts.verify:
        if core.vllm_config.parallel_config.data_parallel_size > 1:
            report.setdefault("warnings", []).append(
                "verify skipped: not supported with data parallelism")
        else:
            out = report["phases"]["baseline"] = _rpc(
                core, worker_ops.baseline, txn_id, timeout=timeout)
            if failed := _check(out):
                abort()
                return done("rejected", errors=failed)

    commit = [_engine_phase(core, txn_id, "commit")] + _rpc(
        core, worker_ops.commit, txn_id, timeout=timeout
    )
    report["phases"]["commit"] = commit
    if failed := _check(commit):
        abort()
        return done("rolled_back", errors=failed)

    for phase in (worker_ops.build, worker_ops.rehearse):
        out = _rpc(core, phase, txn_id, timeout=timeout)
        report["phases"][phase.__name__] = out
        if failed := _check(out):
            abort()
            return done("rolled_back", errors=failed)
        if phase is worker_ops.rehearse:
            if diff := sorted({d for r in out for d in r.get("comm_diff", [])}):
                report.setdefault("comm", {})["rehearsal"] = diff
            if why := _trace_mismatch(out):
                abort()
                return done("rolled_back", errors=[why])

    def give_up(why: str) -> dict:
        abort()
        return done("rolled_back", errors=[why])

    def finalize() -> dict:
        out = report["phases"]["finalize"] = _rpc(
            core, worker_ops.finalize, txn_id, timeout=timeout)
        if verify := {r["role"]: r["verify"] for r in out if "verify" in r}:
            report["verify"] = verify
        if failed := _check(out):
            abort()
            return done("rolled_back", errors=failed)
        if opts.hold:
            _hold(core, txn_id, lambda: _finish(core, txn_id, opts, report, timeout,
                                                done, abort), give_up, opts)
            return done("prepared")
        return _finish(core, txn_id, opts, report, timeout, done, abort)

    if opts.hold:
        # Data parallel: finalize runs forwards whose collectives may span the
        # engines (MoE), so every engine must get this far before any starts it.
        _hold(core, txn_id, finalize, give_up, opts)
        return done("ready")
    return finalize()


def _hold(core: Any, txn_id: str, proceed, give_up, opts: _txn.Options) -> None:
    """Stop with generation paused until hot_reload_decide (or the timeout)."""
    _HELD[txn_id] = (proceed, give_up, time.monotonic() + opts.hold_timeout)
    # wakes the engine thread, which then expires the hold (expire_holds)
    timer = threading.Timer(opts.hold_timeout, _wake, args=(core,))
    timer.daemon = True
    timer.start()


def _finish(core, txn_id, opts, report, timeout, done, abort) -> dict:
    report["aborted_requests"] = _drop_stale_generation(core, opts.inflight)

    global _commits, _last_code_id
    # the new code is live from here on (code_id counts committed transactions)
    report["code_id"] = {r["role"]: r.get("code_id") for r in report["phases"]["commit"]}
    if len({c for role, c in report["code_id"].items() if role.startswith("worker")}) > 1:
        logger.error("hot_reload %s: workers run different code: %s", txn_id,
                     report["code_id"])
    if mem := {r["role"]: r["mem_delta_bytes"]
               for r in report["phases"].get("finalize", []) if "mem_delta_bytes" in r}:
        report["mem_delta_bytes"] = mem
    parent = _last_code_id
    _commits += 1
    _last_code_id = report["code_id"]
    files: dict = {}
    for r in report["phases"]["commit"]:
        files.update(r.get("versions") or {})
    entry = {"txn": txn_id, "code_id": report["code_id"], "parent": parent,
             "action": _action(report), "live_at": time.time(), "outcome": "probation"}
    HISTORY.append(entry)
    versions.journal("live", txn_id, files=files, **{
        k: v for k, v in (*entry.items(), ("verify", report.get("verify")),
                          ("mem_delta_bytes", mem)) if k not in ("txn", "outcome")})

    def finish_all() -> None:
        _engine_phase(core, txn_id, "finish")
        _rpc(core, worker_ops.finish, txn_id, timeout=timeout)
        entry["outcome"] = "settled"
        versions.journal("settled", txn_id)

    def failed(why: str) -> dict:
        global _last_code_id
        _last_code_id = parent
        entry["outcome"] = "rolled_back"
        versions.journal("rolled_back", txn_id)
        return done("rolled_back", errors=[why], probation_failed=True)

    if opts.probation_steps <= 0:
        finish_all()
        return done("committed")
    if any(r.get("rebuilt") for r in report["phases"].get("finalize", [])):
        # free the previous model: a rollback rebuilds it from the old code
        _rpc(core, worker_ops.release, txn_id, timeout=timeout)
    report["probation"] = {"steps": opts.probation_steps, "seconds": opts.probation_s}
    probation.start(core, txn_id, opts.probation_steps, opts.probation_s,
                    finish_all, abort, failed)
    return done("committed")


_commits = 0
#: Set when a rollback left a residue (fail closed: no more reloads).
_FROZEN: str | None = None
_last_code_id: dict = {}
#: The reloads that went live, latest last: code_id, parent code_id, action,
#: when it went live and how it ended (probation, settled, rolled_back). A
#: request's output came from the code live when its steps ran.
HISTORY: collections.deque = collections.deque(maxlen=64)
#: txn id -> (proceed, give_up, deadline) of a reload held at "ready" (before
#: finalize) or "prepared" (before finish), with hold=True.
_HELD: dict[str, tuple] = {}


def _dp_rank(core: Any) -> int:
    return core.vllm_config.parallel_config.data_parallel_index


def hot_reload_decide(self: Any, txn_ids: list[str] | None, commit: bool,
                      why: str = "another engine failed") -> dict | None:
    """EngineCore utility: for the reload of this engine among `txn_ids`
    (None: any) that is held, go on to the next stage (commit=True: from
    "ready" to finalize, from "prepared" to finish) or roll it back. Generation
    resumes once it is no longer held."""
    txn_id = next((t for t in (txn_ids or list(_HELD)) if t in _HELD), None)
    if txn_id is None:
        return None
    proceed, give_up, _ = _HELD.pop(txn_id)
    try:
        return proceed() if commit else give_up(why)
    finally:
        if txn_id not in _HELD and _HELD_PAUSE.pop(txn_id, False):
            self.resume_scheduler()
            _wake(self)


#: Work for the engine thread (run before it handles the next client
#: request; _wake makes one): continuations of background compiles.
_ON_ENGINE: list = []


def run_pending(core: Any) -> None:
    if _HELD:
        expire_holds(core)
    while _ON_ENGINE:
        _ON_ENGINE.pop(0)()


def _background_compile(core: Any, options: dict | None) -> Future | None:
    """If the change is compiled into the model and the engine runs on one
    GPU: compile the new code in another process (bgcompile.py) while this one
    keeps serving, then run the reload with the result. None: reload now."""
    opts = _txn.Options.from_dict(options)
    pc = core.vllm_config.parallel_config
    if (not opts.background_compile or opts.precompiled is not None or opts.dry_run
            or opts.hold or pc.world_size > 1 or pc.data_parallel_size > 1
            or versions.OVERLAY):
        return None
    files = sorted({f for r in _rpc(core, worker_ops.compile_targets, opts.include,
                                     opts.modules, timeout=opts.timeout)
                    if isinstance(r, list) for f in r})
    if not files:
        return None
    from . import bgcompile

    result: Future = Future()
    logger.info("hot_reload: %s compiled into the model: compiling the new code in "
                "the background, serving the old code meanwhile", ", ".join(files))

    def compile_then_reload() -> None:
        out = bgcompile.run(core.vllm_config, timeout=opts.background_timeout)
        if not out["ok"]:
            logger.warning("hot_reload: background compile failed, compiling in place "
                           "instead: %s", out.get("error", "")[-500:])

        def reload() -> None:  # on the engine thread
            info = {k: out.get(k) for k in ("ok", "compile_s", "error")}
            info["files"] = files
            precompiled = {"artifacts": out.get("artifacts")} if out["ok"] else {}
            try:
                r = hot_reload(core, {**(options or {}), "precompiled": precompiled})
            except Exception as e:
                bgcompile.cleanup(out)
                result.set_exception(e)
                return

            def deliver(report: dict) -> None:
                bgcompile.cleanup(out)
                report["background_compile"] = info
                result.set_result(report)

            if isinstance(r, Future):
                r.add_done_callback(lambda f: deliver(f.result()))
            else:
                deliver(r)

        _ON_ENGINE.append(reload)
        _wake(core)

    threading.Thread(target=compile_then_reload, daemon=True,
                     name="hotswap-bgcompile").start()
    return result


def expire_holds(core: Any) -> None:
    """Roll back held reloads whose decision did not come in time (called on
    the engine thread before each client request, including the timer's
    wakeup)."""
    now = time.monotonic()
    for txn_id in [t for t, (_, _, deadline) in _HELD.items() if now >= deadline]:
        logger.error("hot_reload %s: no commit/abort decision in time, rolling back",
                     txn_id)
        hot_reload_decide(core, [txn_id], False, "hold expired before the decision")


#: txn id -> True when hot_reload paused generation for it (and must resume).
_HELD_PAUSE: dict[str, bool] = {}


def hotswap_scan(self: Any, options: dict | None = None) -> list[str]:
    """EngineCore utility: modules that this engine or any of its workers sees
    as changed. Data-parallel reloads take the union over engines first, so an
    engine that misses an edit (stale NFS mtime) cannot leave the others
    alone inside a cross-engine collective."""
    opts = _txn.Options.from_dict(options)
    if opts.fault == "scan" and opts.fault_dp == _dp_rank(self):
        return []
    found = set(_txn.find_changed_modules(opts.include, opts.modules))
    for r in _rpc(self, worker_ops.scan, opts.include, opts.modules, timeout=opts.timeout):
        if isinstance(r, list):
            found.update(r)
        else:
            raise RuntimeError(f"scan failed: {r}")
    return sorted(found)


def hotswap_state(self: Any) -> dict:
    """EngineCore utility: how many reloads were committed, and the code each
    process runs since the last one (for asynchronous cold verification)."""
    return {"commits": _commits, "code_id": _last_code_id, "frozen": _FROZEN,
            "probation_pending": list(probation.PENDING),
            "probation_rollbacks": probation.rollbacks,
            "last_probation_failure": probation.last_failure,
            "history": list(HISTORY)}


def _wake(core: Any) -> None:
    """Resuming from inside an idle callback leaves the busy loop blocked on
    its input queue; nudge it so the kept requests are stepped again."""
    queue = getattr(core, "input_queue", None)
    if queue is not None:
        from vllm.v1.engine import EngineCoreRequestType

        queue.put_nowait((EngineCoreRequestType.WAKEUP, None))


def hot_reload(self: Any, options: dict | None = None) -> Any:
    """EngineCore utility method. Pauses at the next step boundary in "keep"
    mode, runs the transaction, and resumes. Returns the report (or a Future of
    it when the pause has to wait for in-flight batches, or for a background
    compile of the new code)."""
    from vllm.v1.core.sched.interface import PauseState

    if (bg := _background_compile(self, options)) is not None:
        return bg

    was_paused = self.scheduler.pause_state != PauseState.UNPAUSED
    result: Future = Future()

    def go(_: Any = None) -> None:
        held = False
        try:
            report = run(self, options)
            held = report["status"] in ("ready", "prepared")
            if held:  # stay paused until hot_reload_decide
                _HELD_PAUSE[report["txn"]] = not was_paused
            result.set_result(report)
        except Exception as e:
            logger.exception("hot_reload failed")
            result.set_exception(e)
        finally:
            if not was_paused and not held:
                self.resume_scheduler()
                _wake(self)

    if was_paused:
        go()
        return result.result()
    pause = self.pause_scheduler(mode="keep", clear_cache=False)
    if pause is None:
        go()
        return result.result()
    pause.add_done_callback(go)
    return result
