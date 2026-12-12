"""Trigger a hot reload from a `vllm.LLM` or an `AsyncLLM` / engine client."""

from __future__ import annotations

import logging
from concurrent.futures import Future
from typing import Any


def hot_reload(llm: Any, **options: Any) -> dict | list[dict]:
    """Hot-reload changed code in a running `vllm.LLM`. Options: see
    `vllm_hotswap.txn.Options` (modules, include, dry_run, allow_init_change)."""
    client = llm.llm_engine.engine_core
    core = getattr(client, "engine_core", None)
    if core is not None and hasattr(core, "hot_reload"):  # in-process engine
        out = core.hot_reload(options)
        return out.result() if isinstance(out, Future) else out
    watch_engine_death(client)
    return client.call_utility("hot_reload", options)


def watch_engine_death(client: Any) -> None:
    """Make a dead engine process (new code may exit it) raise
    EngineDeadError in the threads waiting on it. The sync client only sets
    a flag: LLM.generate and call_utility would wait forever."""
    import threading
    import time

    resources = getattr(client, "resources", None)
    if (resources is None or not hasattr(client, "outputs_queue")
            or getattr(client, "_hotswap_watched", False)):
        return
    client._hotswap_watched = True

    def watch() -> None:
        from vllm.v1.engine.exceptions import EngineDeadError

        while not resources.engine_dead:
            time.sleep(0.5)
        client.outputs_queue.put_nowait(EngineDeadError())
        for future in list(client.utility_results.values()):
            if not future.done():
                future.set_exception(EngineDeadError())

    threading.Thread(target=watch, daemon=True, name="hotswap-engine-death").start()


async def call_all(engine_client: Any, method: str, *args: Any) -> list[Any]:
    """An EngineCore utility on every engine (one result per DP engine)."""
    core = engine_client.engine_core
    if hasattr(core, "call_utility_all_async"):
        return await core.call_utility_all_async(method, *args)
    return [await core.call_utility_async(method, *args)]


async def hot_reload_async(engine_client: Any, **options: Any) -> list[dict]:
    """Hot-reload every engine (one report per DP engine). With several
    data-parallel engines, two phases: each engine runs up to finalize and
    holds; all of them then commit, or all roll back if any failed."""
    if engine_client.vllm_config.parallel_config.data_parallel_size == 1:
        return await call_all(engine_client, "hot_reload", options)
    if options.get("modules") is None:
        # Agree on what changed before any engine starts: one that misses an
        # edit (stale NFS mtime on its node) would otherwise report noop while
        # the others run cross-engine collectives (MoE) without it.
        scans = await call_all(engine_client, "hotswap_scan", options)
        found = sorted({m for s in scans for m in s})
        if not found:
            return await _two_phase(engine_client, options)
        options = {**options, "modules": found}
        reports = await _two_phase(engine_client, options)
        for r, s in zip(reports, scans):
            r["scanned"] = {"union": found, "this_engine": s}
        return reports
    return await _two_phase(engine_client, options)


async def _two_phase(engine_client: Any, options: dict) -> list[dict]:
    try:
        reports = await call_all(engine_client, "hot_reload", {**options, "hold": True})
    except Exception:  # an engine failed without a report: release the others
        await call_all(engine_client, "hot_reload_decide", None, False)
        raise
    # Held at "ready" (before finalize), then at "prepared" (before finish):
    # each stage starts only when every engine reached it, else all roll back.
    out = reports
    for stage in ("ready", "prepared"):
        held = [r["txn"] for r in out if r.get("status") == stage]
        if not held or options.get("fault") == "decide":  # test: the decider died
            return out
        go = len(held) == len(out)
        decided = await call_all(engine_client, "hot_reload_decide", held, go)
        by_txn = {r["txn"]: r for r in decided if r}
        out = [by_txn.get(r["txn"], r) for r in out]
        for r in out:
            if r.get("status") == stage:  # its hold expired before the decision
                r.update(status="rolled_back",
                         errors=["hold expired before the decision"])
        if not go:
            break
    if len({r["status"] for r in out}) > 1:
        logging.getLogger("vllm.hotswap").error(
            "hot_reload: data-parallel engines diverged (a hold expired while the "
            "others committed): %s; reload again or restart", [r["status"] for r in out])
    return out
