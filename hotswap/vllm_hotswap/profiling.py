"""Where the time goes, around a workload the caller runs in between start
and stop: cProfile in the engine-core process (scheduler, input preparation,
output processing), cProfile and torch.profiler (GPU kernels) on every worker.
"""

from __future__ import annotations

import cProfile
import os
import pstats
import time
from typing import Any

_STATE: dict[str, Any] = {}


def _python_top(prof: cProfile.Profile, rows: int) -> dict:
    """Functions by own time, and vLLM functions by cumulative time."""
    st = pstats.Stats(prof).stats  # (file, line, name) -> (cc, nc, tt, ct, callers)

    def where(k) -> str:
        f, line, name = k
        i = f.rfind("/vllm/")
        return f"{f[i + 1:] if i >= 0 else os.path.basename(f)}:{line}({name})"

    def row(k, v) -> dict:
        return {"fn": where(k), "calls": v[1], "self_s": round(v[2], 4),
                "cum_s": round(v[3], 4)}

    by_self = sorted(st.items(), key=lambda kv: -kv[1][2])[:rows]
    ours = [kv for kv in st.items() if "/vllm/" in kv[0][0]]
    by_cum = sorted(ours, key=lambda kv: -kv[1][3])[:rows]
    return {"by_self_time": [row(*kv) for kv in by_self],
            "vllm_by_cumulative_time": [row(*kv) for kv in by_cum]}


def worker_start(worker: Any, engine_pid: int) -> dict:
    import torch

    # without it CUPTI stays attached after stop: every later kernel launch is
    # slower (5-14% measured), and so is every later trial
    os.environ.setdefault("TEARDOWN_CUPTI", "1")
    prof = torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CUDA])
    prof.start()
    _STATE["torch"] = prof
    if os.getpid() != engine_pid:  # in the engine process: the engine's cProfile
        _STATE["py"] = cProfile.Profile()
        _STATE["py"].enable()
    _STATE["t"] = time.perf_counter()
    return {"ok": True}


def worker_stop(worker: Any, rows: int) -> dict:
    import torch

    prof = _STATE.pop("torch", None)
    if prof is None:
        return {"ok": False, "error": "not profiling"}
    torch.cuda.synchronize()
    wall = time.perf_counter() - _STATE.pop("t")
    py = _STATE.pop("py", None)
    if py is not None:
        py.disable()
    prof.stop()
    kernels = [e for e in prof.key_averages() if e.self_device_time_total > 0]
    busy = sum(e.self_device_time_total for e in kernels) / 1e6
    kernels.sort(key=lambda e: -e.self_device_time_total)
    out = {"ok": True, "rank": getattr(worker, "rank", None), "wall_s": round(wall, 4),
           "gpu_busy_s": round(busy, 4),
           "kernels": [{"name": e.key[:160], "calls": e.count,
                        "total_ms": round(e.self_device_time_total / 1e3, 3),
                        "share": round(e.self_device_time_total / 1e6 / busy, 4)}
                       for e in kernels[:rows]]}
    if py is not None:
        out["python"] = _python_top(py, rows)
    return out


def hotswap_profile(self: Any, action: str, rows: int = 25) -> dict:
    """EngineCore utility: "start" or "stop" profiling this engine and its
    workers."""
    from .engine import _rpc

    if action == "start":
        out = _rpc(self, worker_start, os.getpid(), timeout=120)
        _STATE["engine"] = cProfile.Profile()
        _STATE["engine"].enable()
        _STATE["engine_t"] = time.perf_counter()
        return {"ok": all(r.get("ok") for r in out), "workers": out}
    prof = _STATE.pop("engine", None)
    if prof is None:
        return {"ok": False, "error": "not profiling"}
    prof.disable()
    wall = time.perf_counter() - _STATE.pop("engine_t")
    return {"ok": True, "engine": {"wall_s": round(wall, 4), **_python_top(prof, rows)},
            "workers": _rpc(self, worker_stop, rows, timeout=300)}
