"""Where the time goes, around a workload the caller runs in between start
and stop: cProfile in the engine-core process (scheduler, input preparation,
output processing), cProfile and torch.profiler (GPU kernels) on every worker.

Call "attrib_start" / "attrib_stop" right after "stop": CUPTI is detached
only at the end of that pass. The attribution pass records which
operation and which line of vLLM launched each kernel. CUDA graph replays
launch kernels without any CPU operation, so that pass runs the model
eagerly (the graphs are ignored while it lasts): same shapes, same kernels.
"""

from __future__ import annotations

import collections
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
    # CUPTI stays attached for the attribution pass that follows: torn down
    # here, the next session records no GPU kernels at all (seen with many
    # short requests)
    os.environ["TEARDOWN_CUPTI"] = "0"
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


def _graph_managers(worker: Any) -> list:
    m = getattr(getattr(worker, "model_runner", None), "cudagraph_manager", None)
    return [m] if m is not None and hasattr(m, "_graphs_captured") else []


def _compiled_modules(worker: Any) -> list:
    """Modules vLLM's torch.compile decorator wraps (do_not_compile set on
    them makes the call run the plain forward)."""
    model = getattr(getattr(worker, "model_runner", None), "model", None)
    mods = model.modules() if hasattr(model, "modules") else []
    return [m for m in mods if "do_not_compile" in m.__dict__]


def attrib_start(worker: Any) -> dict:
    import torch

    _STATE["graphs"] = [(m, m._graphs_captured) for m in _graph_managers(worker)]
    for m, _ in _STATE["graphs"]:
        m._graphs_captured = False  # dispatch falls back to eager
    # the compiled graph has no module structure: run the plain forward
    _STATE["compiled"] = [(m, m.do_not_compile) for m in _compiled_modules(worker)]
    for m, _ in _STATE["compiled"]:
        m.do_not_compile = True
    if _STATE["compiled"]:
        from .worker_ops import module_tensors

        _STATE["tensors"] = module_tensors(worker.model_runner.model)
    from torch.profiler import _ExperimentalConfig

    # (without verbose the Python stacks of operations stay empty)
    prof = torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU,
                                              torch.profiler.ProfilerActivity.CUDA],
                                  with_stack=True,
                                  experimental_config=_ExperimentalConfig(verbose=True))
    prof.start()
    _STATE["attrib"] = prof
    return {"ok": True}


def _where(stack: list[str]) -> str:
    """Where an operation came from (`stack` is innermost first): the model
    module whose forward ran it and the submodule it called
    ("Qwen3Attention.forward > QKVParallelLinear"), then the vLLM frames,
    model file first. A frame's line is where its function is defined (the
    profiler records no call lines), so the module names tell calls in one
    forward apart."""
    def short(f: str) -> str:
        return f[f.rfind("/vllm/") + 1:] if "/vllm/" in f else f

    def module(e: str) -> str:
        return e[len("nn.Module: "):].rsplit("_", 1)[0]

    frames = [short(f) for f in stack]
    ours = [f for f in frames if f.startswith("vllm/") and "vllm_hotswap" not in f]
    model = [f for f in ours if "/model_executor/models/" in f]
    picked = ([model[0]] if model else []) + [f for f in ours[:2] if f not in model[:1]]
    where = " <- ".join(picked[:3]) or "(no vLLM frame)"
    if model:
        i = frames.index(model[0])
        inner = [module(e) for e in stack[:i] if e.startswith("nn.Module: ")]
        owner = [module(e) for e in stack[i + 1:] if e.startswith("nn.Module: ")]
        if owner:
            name = f"{owner[0]}.{model[0].rsplit(': ', 1)[-1]}"
            where = f"{name} > {inner[-1]} | {where}" if inner else f"{name} | {where}"
    return where


def attrib_stop(worker: Any, rows: int) -> dict:
    import torch

    prof = _STATE.pop("attrib", None)
    try:
        if prof is None:
            return {"ok": False, "error": "not profiling"}
        torch.cuda.synchronize()
        # detach CUPTI now: left attached, every later kernel launch is slower
        # (5-14% measured), and so is every later trial
        os.environ["TEARDOWN_CUPTI"] = "1"
        prof.stop()
    finally:
        for m, captured in _STATE.pop("graphs", []):
            m._graphs_captured = captured
        for m, flag in _STATE.pop("compiled", []):
            m.do_not_compile = flag
        if held := _STATE.pop("tensors", None):
            from .worker_ops import restore_tensors

            restore_tensors(held)
    ops: dict[tuple, dict] = {}
    by_kernel: dict[str, collections.Counter] = collections.defaultdict(collections.Counter)
    total = 0.0
    for e in prof.events():
        if not e.kernels or getattr(e, "is_legacy", False):
            continue
        p = e  # inner operations (aten::mm under aten::linear) have no stack
        while p is not None and not p.stack:
            p = p.cpu_parent
        where = _where(p.stack if p is not None else [])
        a = ops.setdefault((e.name, where), {"op": e.name, "at": where, "calls": 0,
                                            "device_ms": 0.0, "kernels": collections.Counter()})
        a["calls"] += 1
        for k in e.kernels:
            ms = k.duration / 1e3
            a["device_ms"] += ms
            a["kernels"][k.name[:120]] += ms
            by_kernel[k.name[:160]][f"{e.name} at {where}"] += ms
            total += ms
    top = sorted(ops.values(), key=lambda a: -a["device_ms"])[:rows]
    return {"ok": True, "rank": getattr(worker, "rank", None),
            "ops": [{**a, "device_ms": round(a["device_ms"], 3),
                     "share": round(a["device_ms"] / total, 4) if total else 0.0,
                     "kernels": [k for k, _ in a["kernels"].most_common(2)]} for a in top],
            # kernel name -> the operations that launch it, by share of its time
            # (one GEMM kernel often serves several projections)
            "launched_by": {k: "; ".join(f"{src} ({ms / sum(c.values()):.0%})"
                                         for src, ms in c.most_common(3))
                            for k, c in by_kernel.items()}}


def hotswap_profile(self: Any, action: str, rows: int = 25) -> dict:
    """EngineCore utility: "start" or "stop" profiling this engine and its
    workers."""
    from .engine import _rpc

    if action == "attrib_start":
        out = _rpc(self, attrib_start, timeout=120)
        return {"ok": all(r.get("ok") for r in out), "workers": out}
    if action == "attrib_stop":
        return {"ok": True, "workers": _rpc(self, attrib_stop, rows, timeout=600)}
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
