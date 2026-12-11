"""Engine-core coordinator: installed as the ``EngineCore.hot_reload``
utility method by the plugin.

Protocol (all at a step boundary, generation paused in "keep" mode so running
requests and their KV cache stay in place):

1. prepare  -- every process (engine core + all workers) stages the new code
               and dry-patches it; workers classify GPU impact. Any failure or
               a source-hash mismatch between ranks -> abort, nothing changed.
2. commit   -- every process patches in place (CPU only, no collectives).
               Any failure -> abort everywhere.
3. finalize -- workers recapture CUDA graphs if needed and run a forward probe
               (which includes the TP/PP collectives). Failure -> abort
               everywhere, graphs recaptured with the old code.
4. finish   -- the new code becomes the baseline; generation resumes. The first
               scheduler step after the swap is guarded: if the new engine-side
               code raises there, it is rolled back and the step retried.
"""

from __future__ import annotations

import logging
import time
import uuid
from concurrent.futures import Future
from typing import Any

from . import txn as _txn
from . import worker_ops

logger = logging.getLogger("vllm_hotswap")


def _engine_phase(core: Any, txn_id: str, phase: str, opts: dict | None = None) -> dict:
    if phase == "prepare":
        return _txn.run_phase(txn_id, phase, lambda t: t.prepare(), opts=opts, role="engine")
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


def run(core: Any, opts_dict: dict | None) -> dict:
    opts = _txn.Options.from_dict(opts_dict)
    txn_id = uuid.uuid4().hex[:12]
    t0 = time.perf_counter()
    report: dict[str, Any] = {"txn": txn_id, "status": None, "phases": {}}

    def done(status: str, **extra) -> dict:
        report["status"] = status
        report.update(extra)
        report["total_s"] = round(time.perf_counter() - t0, 4)
        errors = "; ".join(str(e.get("error", e) if isinstance(e, dict) else e)
                           for e in report.get("errors", []))[:500]
        logger.warning("hot_reload %s: %s in %.3fs%s", txn_id, status,
                       report["total_s"], f" ({errors})" if errors else "")
        return report

    timeout = opts.timeout
    od = opts_dict or {}
    prep = [_engine_phase(core, txn_id, "prepare", od)] + _rpc(
        core, worker_ops.prepare, txn_id, od, timeout=timeout
    )
    report["phases"]["prepare"] = prep
    if failed := _check(prep):
        report["phases"]["abort"] = _abort_all(core, txn_id, timeout)
        return done("rejected", errors=failed)
    # All ranks must stage byte-identical sources for every module they share.
    seen: dict[str, str] = {}
    for r in prep:
        for mod, h in r.get("modules", {}).items():
            if seen.setdefault(mod, h) != h:
                report["phases"]["abort"] = _abort_all(core, txn_id, timeout)
                return done("rejected", errors=[f"source of {mod} differs between ranks"])
    report["modules"] = sorted(seen)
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
        report["phases"]["abort"] = _abort_all(core, txn_id, timeout)
        return done("dry_run")

    commit = [_engine_phase(core, txn_id, "commit")] + _rpc(
        core, worker_ops.commit, txn_id, timeout=timeout
    )
    report["phases"]["commit"] = commit
    if failed := _check(commit):
        report["phases"]["abort"] = _abort_all(core, txn_id, timeout)
        return done("rolled_back", errors=failed)

    fin = _rpc(core, worker_ops.finalize, txn_id, timeout=timeout)
    report["phases"]["finalize"] = fin
    if failed := _check(fin):
        report["phases"]["abort"] = _abort_all(core, txn_id, timeout)
        return done("rolled_back", errors=failed)

    engine_txn = _txn.TRANSACTIONS.get(txn_id)
    _engine_phase(core, txn_id, "finish")
    _rpc(core, worker_ops.finish, txn_id, timeout=timeout)
    if engine_txn is not None and not engine_txn.is_noop:
        _guard_first_step(core, engine_txn)
    return done("committed")


def _guard_first_step(core: Any, t: _txn.Transaction) -> None:
    """If the new engine-side code fails on its first schedule() call, roll it
    back and retry with the old code. Only for scheduler-side code; a failing
    worker would already have failed the forward probe."""
    sched = core.scheduler
    original = type(sched).schedule

    def guarded(*args, **kwargs):
        del sched.schedule  # one-shot: back to the class method
        try:
            return original(sched, *args, **kwargs)
        except Exception:
            logger.exception("hot_reload %s: first step failed; rolling back", t.id)
            t._closed = False
            t.abort()
            for name in t.hashes:
                _txn._applied.pop(__import__("sys").modules[name].__file__, None)
            return type(sched).schedule(sched, *args, **kwargs)

    sched.schedule = guarded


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
    it when the pause has to wait for in-flight batches)."""
    from vllm.v1.core.sched.interface import PauseState

    was_paused = self.scheduler.pause_state != PauseState.UNPAUSED
    result: Future = Future()

    def go(_: Any = None) -> None:
        try:
            result.set_result(run(self, options))
        except Exception as e:
            logger.exception("hot_reload failed")
            result.set_exception(e)
        finally:
            if not was_paused:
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
