"""`vllm.endpoint_plugins` entry: `POST /hot_reload` (opt-in via VLLM_PLUGINS)."""

from __future__ import annotations

import json

from fastapi import APIRouter, FastAPI, Request
from fastapi.responses import JSONResponse

from .client import hot_reload_async
from .txn import Options

router = APIRouter()


@router.post("/hot_reload")
async def hot_reload_route(raw_request: Request) -> JSONResponse:
    body = await raw_request.body()
    try:
        options = json.loads(body) if body else {}
        Options.from_dict(options)  # validate before touching the engine
    except (ValueError, TypeError) as e:
        return JSONResponse({"error": str(e)}, status_code=400)
    reports = await hot_reload_async(raw_request.app.state.engine_client, **options)
    ok = all(r.get("status") in ("committed", "noop", "dry_run") for r in reports)
    return JSONResponse({"reports": reports}, status_code=200 if ok else 409)


class HotSwapEndpoint:
    name = "hotswap"
    required_tasks = None

    def attach_router(self, app: FastAPI) -> None:
        app.include_router(router)

    async def init_state(self, engine_client, state, args) -> None:
        return None
