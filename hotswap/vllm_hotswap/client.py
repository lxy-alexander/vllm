"""Trigger a hot reload from a `vllm.LLM` or an `AsyncLLM` / engine client."""

from __future__ import annotations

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
    return client.call_utility("hot_reload", options)


async def hot_reload_async(engine_client: Any, **options: Any) -> list[dict]:
    """Hot-reload every engine (one report per DP engine)."""
    core = engine_client.engine_core
    if hasattr(core, "call_utility_all_async"):
        return await core.call_utility_all_async("hot_reload", options)
    return [await core.call_utility_async("hot_reload", options)]
