"""`vllm.endpoint_plugins` entry: `POST /hot_reload` (opt-in via VLLM_PLUGINS).

The body holds the `txn.Options`, plus an optional "coldcheck":
{"prompts": [...], "max_tokens": 16, "llm_kwargs": {...}, "async": false}.
After a successful reload, the prompts run greedily on this server and in a
fresh vLLM process that imports the current code from scratch; the token ids
must match. With "async": true the request returns at once and the result is
at `GET /hot_reload/coldcheck`.

VLLM_HOTSWAP_COLDCHECK='{"prompts": [...]}' verifies every committed reload
(automatic mode included) in the background the same way; a mismatch is logged
as an error and shown at `GET /hot_reload/coldcheck`.
"""

from __future__ import annotations

import asyncio
import json
import logging
import os
import time
import uuid
from typing import Any

from fastapi import APIRouter, FastAPI, Request
from fastapi.responses import JSONResponse

from .client import call_all, hot_reload_async
from .coldcheck import cold_run, compare
from .txn import Options

logger = logging.getLogger("vllm.hotswap")
router = APIRouter()

#: Cold verifications, newest last.
_results: list[dict] = []
_lock = asyncio.Lock()


def _cold_kwargs(cfg: Any) -> dict:
    mc, cc = cfg.model_config, cfg.compilation_config
    return {
        "max_model_len": mc.max_model_len,
        "dtype": str(mc.dtype).removeprefix("torch."),
        "enforce_eager": mc.enforce_eager,
        "gpu_memory_utilization": cfg.cache_config.gpu_memory_utilization,
        "tensor_parallel_size": cfg.parallel_config.tensor_parallel_size,
        "compilation_config": {"mode": int(cc.mode),
                               "cudagraph_mode": cc.cudagraph_mode.name},
    }


def _validate(spec: Any) -> None:
    if not isinstance(spec, dict) or not spec.get("prompts"):
        raise ValueError("coldcheck needs a non-empty 'prompts' list")


async def _coldcheck(engine_client: Any, spec: dict, reason: str) -> dict:
    """Hot vs cold greedy tokens. One at a time: the cold process needs GPU
    memory of its own."""
    from vllm import SamplingParams

    prompts, max_tokens = spec["prompts"], spec.get("max_tokens", 16)
    sp = SamplingParams(max_tokens=max_tokens, temperature=0, ignore_eos=True)

    async def one(prompt: str) -> list[int]:
        final = None
        async for out in engine_client.generate(prompt, sp, uuid.uuid4().hex):
            final = out
        return list(final.outputs[0].token_ids)

    async with _lock:
        t0 = time.time()
        cfg = engine_client.vllm_config
        hot = await asyncio.gather(*[one(p) for p in prompts])
        kwargs = {**_cold_kwargs(cfg), **spec.get("llm_kwargs", {})}
        try:
            cold = await asyncio.to_thread(
                cold_run, cfg.model_config.model, prompts, max_tokens, kwargs
            )
            result = compare(hot, cold)
        except Exception as e:
            result = {"match": False, "error": str(e)[-2000:]}
        result.update(reason=reason, started=t0, seconds=round(time.time() - t0, 1))
        _results.append(result)
        del _results[:-20]
    if result["match"]:
        logger.info("hot_reload coldcheck (%s): hot output matches a cold start", reason)
    else:
        logger.error("hot_reload coldcheck (%s) FAILED: %s", reason,
                     json.dumps(result)[:1000])
    return result


@router.post("/hot_reload")
async def hot_reload_route(raw_request: Request) -> JSONResponse:
    body = await raw_request.body()
    try:
        options = json.loads(body) if body else {}
        spec = options.pop("coldcheck", None)
        if spec is not None:
            _validate(spec)
        Options.from_dict(options)  # validate before touching the engine
    except (ValueError, TypeError, AttributeError) as e:
        return JSONResponse({"error": str(e)}, status_code=400)
    engine_client = raw_request.app.state.engine_client
    reports = await hot_reload_async(engine_client, **options)
    ok = all(r.get("status") in ("committed", "noop", "dry_run") for r in reports)
    out: dict[str, Any] = {"reports": reports}
    if ok and spec is not None:
        check = _coldcheck(engine_client, spec, "POST /hot_reload")
        if spec.get("async"):
            asyncio.get_running_loop().create_task(check)
            out["coldcheck"] = {"state": "running", "result": "GET /hot_reload/coldcheck"}
        else:
            out["coldcheck"] = await check
            ok = out["coldcheck"]["match"]
    return JSONResponse(out, status_code=200 if ok else 409)


@router.get("/hot_reload/coldcheck")
async def coldcheck_results() -> JSONResponse:
    return JSONResponse({"running": _lock.locked(), "results": _results})


async def _watch(engine_client: Any, spec: dict, interval: float) -> None:
    """Verify each committed reload, whoever triggered it."""
    seen = None  # commits count from engine start: all of them get verified
    while True:
        await asyncio.sleep(interval)
        try:
            states = await call_all(engine_client, "hotswap_state")
        except Exception:
            logger.exception("hot_reload coldcheck: cannot read the engine state")
            continue
        commits = tuple(s["commits"] for s in states)
        if seen is None:
            seen = tuple(0 for _ in commits)
        if commits != seen:
            seen = commits
            await _coldcheck(engine_client, spec, f"reload #{commits}")


class HotSwapEndpoint:
    name = "hotswap"
    required_tasks = None

    def attach_router(self, app: FastAPI) -> None:
        app.include_router(router)

    async def init_state(self, engine_client, state, args) -> None:
        raw = os.environ.get("VLLM_HOTSWAP_COLDCHECK")
        if raw and engine_client is not None:
            spec = json.loads(raw)
            _validate(spec)
            interval = float(os.environ.get("VLLM_HOTSWAP_COLDCHECK_POLL_S", "2"))
            state.hotswap_coldcheck = asyncio.get_running_loop().create_task(
                _watch(engine_client, spec, interval))
