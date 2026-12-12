"""Automatic mode (VLLM_HOTSWAP_AUTO=1): edited code takes effect on the next
request, with no separate /hot_reload call. Multiprocess engine only (vllm
serve, AsyncLLM); with an in-process `LLM`, call `vllm_hotswap.hot_reload`.

Each new request stats the loaded source files (~1 ms for ~800 files) in the
engine-core thread before it is added. When a file changed, a hot reload runs
first, with the same transaction as POST /hot_reload. The request is queued
behind the reload's pause, so it is only scheduled once the new code is live.

When the reload does not apply because of the code (rejected, or rolled back
by its own error), the request fails with the reason instead of running on the
old code, and so does every later request until a source file changes again
or a reload succeeds. A transient failure (the pause raised, an RPC timed out,
a worker died) fails only that request: the next one tries again.

A file that was not loaded at the previous check (a module imported lazily
since) is not a change: it was just read from disk.
"""

from __future__ import annotations

import logging
import os
import sys
from concurrent.futures import Future
from typing import Any

from . import native
from .txn import _PROCESS_START, PINNED_PREFIXES

logger = logging.getLogger("vllm.hotswap")

_OK = ("committed", "noop")


def enabled() -> bool:
    return os.environ.get("VLLM_HOTSWAP_AUTO", "0") == "1"


def _scan(include: tuple[str, ...] = ("vllm",)) -> dict[str, int]:
    files = set()
    for name, mod in list(sys.modules.items()):
        if not name.startswith(include) or name.startswith(PINNED_PREFIXES):
            continue
        path = getattr(mod, "__file__", None)
        if path and path.endswith(".py"):
            files.add(path)
    for entry in list(native._REGISTRY.values()):
        files.update(entry["sources"])
    out = {}
    for path in files:
        try:
            out[path] = os.stat(path).st_mtime_ns
        except OSError:
            pass
    return out


#: mtimes when a reload was last attempted; None until the first request.
_snapshot: dict[str, int] | None = None
#: Why the code on disk is not live, or None (latched until a file changes).
_error: str | None = None
#: A transient failure of the last attempt: fails the request that triggered
#: it only.
_transient: str | None = None
#: The reload waiting for the in-flight batch to finish.
_pending: Future | None = None


def _is_transient(report: dict) -> bool:
    """The reload failed for a reason other than the new code: the executor
    could not reach a worker, or an RPC timed out."""
    for e in report.get("errors", []):
        if isinstance(e, dict) and (e.get("role") == "executor"
                                    or "TimeoutError" in str(e.get("error", ""))):
            return True
    return False


def record(report: dict) -> None:
    """Called with every hot reload report, automatic or not (a manual reload
    that succeeds also clears an automatic one's error)."""
    global _error, _transient
    status = report.get("status")
    if status in ("dry_run", "prepared", "ready"):
        return
    _transient = None
    if status in _OK:
        _error = None
        return
    errors = "; ".join(str(e.get("error", e) if isinstance(e, dict) else e)
                       for e in report.get("errors", []))
    message = f"hot reload {report.get('txn')} {status}: {errors or 'see the server log'}"
    if _is_transient(report):
        _record_exception(message)
    else:
        _error = message[:2000]


def _record_exception(e: BaseException | str) -> None:
    """A transient failure: retried on the next request."""
    global _transient, _snapshot
    _transient = (e if isinstance(e, str) else
                  f"hot reload raised {type(e).__name__}: {e}")[:2000]
    _snapshot = None  # makes the next request check again


def _poll(core: Any) -> Future | None:
    """Start a reload if a source file changed; return it while pending."""
    global _snapshot, _pending
    if _pending is not None and not _pending.done():
        return _pending
    snap = _scan()
    if _snapshot is None:
        # Edits saved after the process started but before the first request.
        start_ns = int(_PROCESS_START * 1e9)
        changed = any(m > start_ns for m in snap.values())
    else:
        # Only files that were loaded at the last check and changed since; a
        # module imported in between was read from disk just now.
        changed = any(_snapshot.get(p, m) != m for p, m in snap.items())
    _snapshot = snap
    if not changed:
        return None
    try:
        out = core.hot_reload({})
    except Exception as e:  # e.g. the pause itself failed
        logger.exception("automatic hot reload failed")
        _record_exception(e)
        return None
    if isinstance(out, Future):
        logger.info("hot reload waits for the running batch; request queued")
        _pending = out
        out.add_done_callback(
            lambda f: f.exception() is not None and _record_exception(f.exception())
        )
        return out
    return None  # run() already recorded the report


def _fail(core: Any, request: Any, message: str) -> None:
    from vllm.outputs import RequestError
    from vllm.v1.engine import FinishReason
    from vllm.v1.request import RequestStatus

    core.scheduler.finish_requests(request.request_id, RequestStatus.FINISHED_ERROR)
    core._send_finish_outputs_to_client(
        [request.request_id], request.client_index, FinishReason.ERROR,
        RequestError(code="hot_reload_failed", message=message),
    )


def add_request(core: Any, request: Any, add: Any) -> None:
    """Wraps `EngineCore.add_request` in the engine-core thread."""
    from .engine import _HELD

    # in-process engine, or a held data-parallel reload: the request waits in
    # the paused scheduler for the decision
    if not hasattr(core, "_send_finish_outputs_to_client") or _HELD:
        add()
        return
    pending = _poll(core)
    # While a reload is pending the scheduler is paused: the request is only
    # queued, and the callback below runs before the pause is released.
    add()

    def check(_: Any = None) -> None:
        global _transient
        message = _error or _transient
        _transient = None
        if message is not None:
            _fail(core, request, message)

    if pending is not None:
        pending.add_done_callback(check)
    else:
        check()
