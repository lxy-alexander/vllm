"""Probation: a committed reload stays revocable while the new code serves its
first real requests.

Rehearsals and probes run dummy batches; some failures only show on real ones
(an input, a batch size, a length). After a reload commits, its transaction
stays open on every process (undo log kept) until `probation_steps` model steps
ran with it or `probation_s` seconds passed. If a step raises in the meantime
(schedule, model execution on any worker, output processing), instead of the
engine dying:

1. the batches still in flight are waited for (their results dropped),
2. every process rolls back to the previous code (graphs recaptured, a
   rebuilt model rebuilt with the previous code),
3. the requests that already ran on the new code fail with the reason (the
   others, still waiting, run on the previous code), caches are reset,
4. the engine goes on serving.

What it cannot recover: a worker process that died (CUDA illegal memory access
corrupts its context) or ranks left inside a collective by a rank that failed
alone (with PP, a stage failing leaves the next one waiting for its
activations until the RPC times out). Then the step's error is re-raised
without a rollback: the engine fails, and supervisor.py restarts it.
"""

from __future__ import annotations

import logging
import time
import traceback
from typing import Any

logger = logging.getLogger("vllm.hotswap")

#: txn id -> settle(): the reload on probation (at most one).
PENDING: dict[str, Any] = {}
#: Reloads rolled back by a failing step on probation, and the last failure.
rollbacks = 0
last_failure: dict | None = None


def settle_pending() -> None:
    """A new reload is starting: accept the one on probation."""
    for settle in list(PENDING.values()):
        settle()


def start(core: Any, txn_id: str, steps: int, seconds: float, finish_all,
          revert, on_failure) -> None:
    """Put `txn_id` on probation: `finish_all()` once it passed, `revert()`
    (roll back every process) then `on_failure(message)` if a step raises."""
    orig = core.step_fn
    deadline = time.monotonic() + seconds
    done_steps = 0

    def end() -> None:
        PENDING.pop(txn_id, None)
        if core.__dict__.get("step_fn") is guarded:
            core.step_fn = orig

    def settle() -> None:
        end()
        finish_all()

    def guarded():
        nonlocal done_steps
        try:
            out = orig()
        except Exception as e:
            end()
            if isinstance(e, TimeoutError) or getattr(core.model_executor,
                                                      "is_failed", False):
                # a worker died or is stuck (e.g. some ranks failed alone and
                # left the others in a collective): nothing can be rolled
                # back; let the engine fail (the supervisor restarts it, and
                # blames this reload: it is still on probation)
                logger.error("hot_reload %s: a step failed on probation and the "
                             "workers are gone or stuck: the engine cannot "
                             "recover", txn_id)
                raise
            _recover(core, txn_id, e, revert, on_failure)
            return {}, False
        done_steps += bool(out[1])
        if done_steps >= steps or time.monotonic() >= deadline:
            settle()
        return out

    PENDING[txn_id] = settle
    core.step_fn = guarded


def _recover(core: Any, txn_id: str, error: Exception, revert, on_failure) -> None:
    global rollbacks, last_failure
    logger.exception("hot_reload %s: a step failed while the reload was on "
                     "probation; rolling back every process", txn_id)
    _drain(core)
    from . import worker_ops
    from .engine import _rpc

    # where it was raised, from the workers (in their own processes)
    workers = [r for r in _rpc(core, worker_ops.last_error, time.time() - 60, timeout=30)
               if isinstance(r, dict) and r.get("traceback")]
    revert()
    message = (f"hot reload {txn_id} rolled back: the new code raised "
               f"{type(error).__name__}: {error}")[:2000]
    failed = _fail_started(core, message)
    core._reset_caches()
    rollbacks += 1
    last_failure = {"txn": txn_id, "error": f"{type(error).__name__}: {error}"[:2000],
                    "traceback": "".join(traceback.format_exception(error))[-8000:],
                    "worker_tracebacks": workers[:2],
                    "failed_requests": len(failed), "request_ids": failed[:100],
                    "time": time.time()}
    on_failure(message)


def _drain(core: Any) -> None:
    """Wait for every batch still in flight, dropping its result, so that no
    worker is busy when the rollback calls them."""
    queue = getattr(core, "batch_queue", None)
    futures = []
    if queue:
        for future, _, exec_future in queue:
            futures += [future, exec_future]
        queue.clear()
    deferred = getattr(core, "deferred_step", None)
    if deferred is not None:
        futures.append(deferred[1])
        core.deferred_step = None
    for f in futures:
        try:
            f.result()
        except Exception:
            pass


def _fail_started(core: Any, message: str) -> list[str]:
    """Fail the requests that ran on the new code; keep the ones not started."""
    from vllm.v1.request import RequestStatus

    sched = core.scheduler
    started = [r for r in sched.requests.values()
               if not r.is_finished() and (r.num_computed_tokens or r.num_output_tokens)]
    by_client: dict[int, list[str]] = {}
    for r in started:
        by_client.setdefault(r.client_index, []).append(r.request_id)
    ids = [r.request_id for r in started]
    sched.finish_requests(ids, RequestStatus.FINISHED_ERROR)
    send = getattr(core, "_send_finish_outputs_to_client", None)
    if send is not None:
        from vllm.outputs import RequestError
        from vllm.v1.engine import FinishReason

        for client, rids in by_client.items():
            send(rids, client, FinishReason.ERROR,
                 RequestError(code="hot_reload_rolled_back", message=message))
    return ids
