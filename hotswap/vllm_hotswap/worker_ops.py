"""Worker-side phases, invoked through ``collective_rpc`` with the worker as
first argument.

GPU-level dependency classes of a changed file:

- live: not part of a torch.compile trace nor of a captured CUDA graph
  (sampler, input prep, scheduler-facing code, eager forward). The patch is
  enough.
- captured: executed during the model forward while CUDA graphs exist. The
  graphs baked the old kernels and launch parameters in: reset and recapture.
- traced: inlined by Dynamo into a compiled graph. The compiled artifact
  embeds the old code: compile again (or reuse the compiled modules of that
  exact code, kept from earlier in this process) and recapture.
"""

from __future__ import annotations

import collections
import contextlib
import gc
import hashlib
import os
import sys
import time
import types
from typing import Any

import torch

from . import patcher as _patcher
from . import txn as _txn


def _unwrap(worker: Any) -> Any:
    return getattr(worker, "worker", worker)


def _runner(worker: Any) -> Any:
    return _unwrap(worker).model_runner


def _role(worker: Any) -> str:
    w = _unwrap(worker)
    return f"worker{getattr(w, 'rank', '?')}"


def _compiled_traced_files(runner: Any) -> set[str] | None:
    """Files compiled into a torch.compile graph; None if the model is
    compiled but the set is unknown (fail closed)."""
    from .plugin import TRACED_FILES

    compiled = [
        m for m in runner.get_model().modules()
        if m.__dict__.get("compiled") or getattr(m, "aot_compiled_fn", None) is not None
    ]
    if not compiled:
        return set()
    files = set(TRACED_FILES)
    cc = runner.vllm_config.compilation_config
    files.update(os.path.realpath(str(p)) for p in cc.traced_files)
    for m in compiled:
        fn = getattr(m, "aot_compiled_fn", None)
        if fn is not None and hasattr(fn, "source_info"):
            for src in fn.source_info().inlined_sources:
                mod = sys.modules.get(src.module)
                if mod is not None and getattr(mod, "__file__", None):
                    files.add(os.path.realpath(mod.__file__))
    return files or None


def _has_cudagraphs(runner: Any) -> bool:
    mgr = getattr(runner, "cudagraph_manager", None)
    return bool(mgr is not None and mgr.graphs)


_forward_files: set[str] | None = None


def _class_files(obj: Any) -> set[str]:
    out = set()
    for cls in type(obj).__mro__:
        mod = sys.modules.get(cls.__module__)
        path = getattr(mod, "__file__", None)
        if path and cls.__module__.startswith("vllm"):
            out.add(path)
    return out


@torch.inference_mode()
def _trace_forward_files(runner: Any) -> set[str]:
    """Files whose code may run inside a captured forward: the Python run by
    eager prefill and decode forwards, the Triton kernels they launch, and the
    files of every layer class in the model and of its attention impls (for
    paths these dummy shapes do not take)."""
    global _forward_files
    if _forward_files is not None:
        return _forward_files
    files: set[str] = set()

    def prof(frame, event, arg):
        if event == "call":
            files.add(frame.f_code.co_filename)
            if frame.f_code.co_name == "run":  # a Triton launch
                fn = frame.f_locals.get("self")
                while fn is not None and not isinstance(fn, types.FunctionType):
                    fn = getattr(fn, "fn", None)
                if fn is not None:
                    files.add(fn.__code__.co_filename)

    sys.setprofile(prof)
    try:
        runner._dummy_run(min(8, runner.max_num_tokens), is_profile=True)
        # eager (is_profile): a graph replay runs no Python, and its baked-in
        # collectives would bypass local stand-ins
        runner._dummy_run(runner.decode_query_len, uniform_decode=True,
                          is_profile=True, num_active_loras=0)
    finally:
        sys.setprofile(None)
        runner.kv_connector.set_disabled(False)
    torch.accelerator.synchronize()
    for m in runner.get_model().modules():
        files |= _class_files(m)
        if (impl := getattr(m, "impl", None)) is not None:
            files |= _class_files(impl)
    _forward_files = {os.path.realpath(f) for f in files if f.endswith(".py")}
    return _forward_files


def scan(worker: Any, include: list[str], modules: list[str] | None) -> list[str]:
    """Modules this worker sees as changed (no side effects, no GPU work)."""
    return sorted(_txn.find_changed_modules(include, modules))


def compile_targets(worker: Any, include: list[str],
                    modules: list[str] | None) -> list[str]:
    """Changed files compiled into this worker's torch.compile graph (no side
    effects: decides, before anything pauses, whether to compile the new code
    in the background first)."""
    runner = _runner(worker)
    compiled = _compiled_traced_files(runner)
    if not compiled or _cannot_recompile(runner, _txn.Options()):
        return []
    changed = {os.path.realpath(sys.modules[n].__file__)
               for n in _txn.find_changed_modules(include, modules)}
    return sorted(changed & compiled)


def prepare(worker: Any, txn_id: str, opts: dict) -> dict:
    def fn(t: _txn.Transaction) -> dict:
        t.extra.setdefault("mem_before", torch.cuda.memory_allocated())
        out = t.prepare()
        runner = _runner(worker)
        changed = t.changed_files
        compiled_files = _compiled_traced_files(runner)
        if compiled_files is None and changed:
            raise _txn.PatchError(
                "the model is torch.compiled but the traced files are unknown "
                "(was the vllm_hotswap plugin loaded?); refusing to patch"
            )
        traced = changed & (compiled_files or set())
        if traced:
            # The compiled graph embeds the old code: compile again in
            # finalize (the service stays paused meanwhile).
            reason = _cannot_recompile(runner, t.opts)
            if reason:
                raise _txn.RestartRequired(
                    "changed files are compiled into the torch.compile graph: "
                    f"{sorted(traced)}, and cannot be recompiled in place "
                    f"({reason}): restart")
            t.extra["recompile"] = True
            t.extra["compile_key_old"] = _compile_key(runner)
            out["recompile"] = sorted(traced)
        rebuild = False
        if out["init_changed"] and not t.opts.allow_init_change:
            live = _model_classes(runner)
            hit = [q for q in out["init_changed"] if q.split(".")[0] in live]
            if hit:
                # Live modules were built by the old __init__: rebuild the model
                # with the new code, keeping the process and the KV cache.
                reason = _cannot_rebuild(runner)
                if reason:
                    raise _txn.RestartRequired(
                        f"__init__ changed for classes with live instances: {hit}; "
                        f"the model cannot be rebuilt in place ({reason}): restart"
                    )
                rebuild = True
            other = [q for q in out["init_changed"] if q.split(".")[0] not in live]
            if built := _live_instances(other, set(out["modules"])):
                # (communicators, the scheduler's, the runner's own state...)
                raise _txn.RestartRequired(
                    f"__init__ changed for {built}, which have live instances outside "
                    "the model built by the old code: restart (or allow_init_change)")
        t.extra["kv_layout"] = _kv_layout(runner)
        # Whether the graphs must be recaptured is decided in finalize: finding
        # out runs a forward, whose collectives need every rank.
        t.extra["graphs"] = bool(changed) and _has_cudagraphs(runner)
        t.extra["kernels"] = bool(out["kernels_changed"])
        t.extra["rebuild"] = rebuild
        out["rebuild"] = rebuild
        out["touches_forward"] = touches = _touches_forward(t, runner)
        out["graphs"] = t.extra["graphs"] and (touches or t.extra["kernels"])
        if touches:
            # what the live code communicates over the rehearsal shapes, to
            # tell the new code's communication changes apart
            trace: dict[str, list[str]] = {}
            with _local_collectives(runner, trace) as ok:
                if ok:
                    _run_shapes(runner, _shapes(t))
                    t.extra["trace_old"] = trace
        return out

    return _txn.run_phase(txn_id, "prepare", fn, opts=opts, role=_role(worker))


def _live_instances(qualnames: list[str], modules: set[str],
                    skip_nn: bool = False) -> list[str]:
    """The classes owning `qualnames` (methods "Cls.__init__") in `modules`
    of which an instance (also of a subclass) exists (skip_nn: not torch
    modules)."""
    owners = []
    for mod in modules:
        m = sys.modules.get(mod)
        for q in qualnames:
            obj = m
            for part in q.split(".")[:-1]:
                obj = getattr(obj, part, None)
            if isinstance(obj, type) and obj.__module__ == mod:
                owners.append(obj)
    if not owners:
        return []
    owners_t = tuple(owners)
    found = set()
    for obj in _patcher.all_objects():
        try:  # (a proxy's __class__ may raise)
            hit = isinstance(obj, owners_t) and not isinstance(obj, type) \
                and not (skip_nn and isinstance(obj, torch.nn.Module))
        except Exception:
            continue
        if hit:
            found.update(f"{c.__module__}.{c.__qualname__}" for c in owners
                         if isinstance(obj, c))
    return sorted(found)


def engine_prepare(t: _txn.Transaction) -> dict:
    """Prepare in the engine process: refuse an __init__ change of a class
    with live instances there (scheduler, KV cache manager...); the model, when
    it lives in this process too, is the workers' concern (rebuild)."""
    out = t.prepare()
    if out["init_changed"] and not t.opts.allow_init_change:
        if built := _live_instances(out["init_changed"], set(out["modules"]), True):
            raise _txn.RestartRequired(
                f"__init__ changed for {built}, which have live instances in the "
                "engine process built by the old code: restart (or allow_init_change)")
    return out


def _kv_layout(runner: Any) -> dict[str, dict]:
    """What the KV cache was allocated from, per layer: its config (spec:
    shape, dtype...), page size and alignment as the code computes them now."""
    if not hasattr(runner, "get_kv_cache_layer_configs"):
        return {}
    return {name: {"config": repr(cfg), "page_bytes": cfg.spec.page_size_bytes,
                   "align": cfg.spec.get_block_stride_alignment()}
            for name, cfg in runner.get_kv_cache_layer_configs().items()}


def _kv_layout_diff(old: dict[str, dict], new: dict[str, dict]) -> str | None:
    layers = sorted(k for k in old.keys() | new.keys() if old.get(k) != new.get(k))
    if not layers:
        return None
    a, b = old.get(layers[0], {}), new.get(layers[0], {})
    what = "; ".join(f"{k} {a.get(k)} -> {b.get(k)}" for k in ("page_bytes", "align")
                     if a.get(k) != b.get(k)) or "config differs"
    if a.get("config") != b.get("config"):
        what += f" (config: {str(a.get('config'))[:400]} -> {str(b.get('config'))[:400]})"
    return f"{len(layers)} layers, e.g. {layers[0]}: {what}"


def _model_classes(runner: Any) -> set[str]:
    return {type(m).__qualname__.split(".")[0] for m in runner.get_model().modules()}


def commit(worker: Any, txn_id: str) -> dict:
    return _txn.run_phase(txn_id, "commit", lambda t: t.commit(), role=_role(worker))


def _recapture(runner: Any) -> float:
    """Capture the CUDA graphs again, as vLLM does when elastic EP rebuilds
    them: every graph released and captured into a fresh pool (memory of the
    old pool can still be held by tensors kept from its captures)."""
    from vllm.v1.worker.workspace import unlock_workspace

    t = time.perf_counter()
    _release_graphs(runner)
    unlock_workspace()
    runner.capture_model()
    return time.perf_counter() - t


def _release_graphs(runner: Any) -> None:
    from vllm.compilation.breakable_cudagraph import BreakableCUDAGraphWrapper
    from vllm.compilation.cuda_graph import CUDAGraphWrapper
    from vllm.platforms import current_platform
    from vllm.v1.worker.gpu.cudagraph_utils import CudaGraphManager

    torch.accelerator.synchronize()
    spec = getattr(runner, "speculator", None)
    managers = [runner.cudagraph_manager] + [
        v for v in (vars(spec).values() if spec else ()) if isinstance(v, CudaGraphManager)]
    managers = [m for m in managers if m is not None]
    for m in managers:
        m.release_graphs()
    wrappers = [*CUDAGraphWrapper._all_instances, *BreakableCUDAGraphWrapper._all_instances]
    for w in wrappers:
        w.clear_graphs()
    gc.collect()
    torch.accelerator.synchronize()
    torch.accelerator.empty_cache()
    platform = type(current_platform)
    if platform._global_graph_pool is None:
        return
    pool = platform._global_graph_pool = current_platform.graph_pool_handle()
    for m in managers:
        if m.pool is not None:
            m.pool = pool
    for w in wrappers:
        w.graph_pool = pool


def build(worker: Any, txn_id: str) -> dict:
    """Rank-local GPU work (no collectives), run once every rank committed. A
    rank that fails here fails before any rank enters a collective."""

    def fn(t: _txn.Transaction) -> dict:
        if "kv_layout" in t.extra:
            if diff := _kv_layout_diff(t.extra["kv_layout"], _kv_layout(_runner(worker))):
                raise _txn.RestartRequired(
                    f"the new code changes the KV cache layout ({diff}); the cache "
                    "was allocated for the old one: restart")
        if t.extra.get("rebuild"):
            tic = time.perf_counter()
            _rebuild_model(worker, t)
            t.timings["rebuild_s"] = time.perf_counter() - tic
        return {"rebuilt": "old_model" in t.extra}

    return _txn.run_phase(txn_id, "build", fn, role=_role(worker))


def _sig(x: Any) -> str:
    if isinstance(x, torch.Tensor):
        return f"{tuple(x.shape)}:{str(x.dtype).removeprefix('torch.')}"
    if isinstance(x, list | tuple):
        return "[" + ",".join(_sig(t) for t in x) + "]"
    return type(x).__name__


@contextlib.contextmanager
def _local_collectives(runner: Any, trace: dict[str, list[str]] | None = None):
    """Collectives replaced by local stand-ins of the right shape, so a rank
    can run the new code alone: one that fails then fails before any rank is
    inside a real collective. Yields False when some collective of the forward
    cannot be stood in for (DP across engines, EP all2all). PP needs none: a
    dummy forward takes its input from a local buffer and returns its output
    instead of sending it. With `trace`, records every collective as
    group -> ["op shape:dtype", ...], the group named by its ranks."""
    from vllm.distributed import parallel_state as ps

    pc = runner.vllm_config.parallel_config
    if pc.data_parallel_size > 1 or pc.enable_expert_parallel:
        yield False
        return
    patched = []
    for get in list(ps._groups.values()):
        g = get()
        if g is None or g.world_size == 1 or g.device_communicator is None:
            continue
        ws, r, c = g.world_size, g.rank_in_group, g.device_communicator

        def chunk(x, dim, sizes, ws=ws, r=r):
            parts = x.split(sizes, dim) if sizes else x.chunk(ws, dim)
            return parts[r].contiguous()

        def gatherv(x, dim=0, sizes=None, ws=ws):
            cat = lambda t: torch.cat([t] * ws, dim)  # noqa: E731
            return [cat(t) for t in x] if isinstance(x, list) else cat(x)

        fakes = {
            "all_reduce": lambda x: x.clone(),
            "all_gather": lambda x, dim=-1, ws=ws: torch.cat([x] * ws, dim),
            "all_gatherv": gatherv,
            "reduce_scatter": lambda x, dim=-1: chunk(x, dim, None),
            "reduce_scatterv": lambda x, dim=-1, sizes=None: chunk(x, dim, sizes),
            "gather": lambda x, dst=0, dim=-1, ws=ws, r=r: (
                torch.cat([x] * ws, dim) if r == dst else None),
        }
        calls = None if trace is None else trace.setdefault(
            f"{g.unique_name.split(':')[0]}{list(g.ranks)}", [])

        def rec(name, fn, calls=calls):
            if calls is None:
                return fn

            def f(*args, **kwargs):
                calls.append(f"{name} {_sig(args[0]) if args else ''}".rstrip())
                return fn(*args, **kwargs)
            return f

        for name, fn in fakes.items():
            setattr(c, name, rec(name, fn))
            patched.append((c, name))
        for name, fn in (("broadcast", lambda x, src=0: x), ("barrier", lambda: None)):
            setattr(g, name, rec(name, fn))
            patched.append((g, name))
    try:
        yield True
    finally:
        for obj, name in patched:
            delattr(obj, name)


def _run_shapes(runner: Any, shapes: list[dict]) -> None:
    with _eager_model(runner):  # the compiled graph may run the old code
        _run_shapes_eager(runner, shapes)


def _run_shapes_eager(runner: Any, shapes: list[dict]) -> None:
    """Eager dummy forwards (rank-local stand-ins must be active): {"tokens": n}
    is a prefill of n tokens, {"reqs": r, "context": c} a decode batch of r
    requests over c tokens of existing context (reads KV blocks, writes none:
    is_profile sends the writes to the PAD slot)."""
    q = runner.decode_query_len
    try:
        for shape in shapes:
            if "reqs" in shape:
                reqs = max(1, min(int(shape["reqs"]), runner.max_num_reqs,
                                  runner.max_num_tokens // q))
                ctx = max(0, min(int(shape.get("context", 0)),
                                 runner.max_model_len - q))
                runner._dummy_run(reqs * q, uniform_decode=True, is_profile=True,
                                  context_len=ctx, num_active_loras=0)
            else:
                runner._dummy_run(max(1, min(int(shape["tokens"]),
                                             runner.max_num_tokens)),
                                  is_profile=True)
        torch.accelerator.synchronize()
    finally:
        runner.kv_connector.set_disabled(False)


def _shapes(t: _txn.Transaction) -> list[dict]:
    return t.opts.rehearse_shapes or [{"tokens": 8}, {"reqs": 8, "context": 256}]


def _touches_forward(t: _txn.Transaction, runner: Any) -> bool:
    """Whether the change can affect the model forward (worth rehearsing).
    Outside finalize: finding out runs forwards, so with local collectives."""
    if not t.changed_files:
        return False
    if t.extra.get("rebuild") or t.extra.get("kernels"):
        return True
    with _local_collectives(runner) as ok:
        return not ok or bool(t.changed_files & _trace_forward_files(runner))


def _comm_diff(old: dict[str, list[str]], new: dict[str, list[str]]) -> list[str]:
    """Collectives the new code issues that the old one did not, and the
    reverse, per group, over the same rehearsal shapes."""
    import collections

    out = []
    for key in sorted(set(old) | set(new)):
        a = collections.Counter(old.get(key, []))
        b = collections.Counter(new.get(key, []))
        for sig, n in sorted((b - a).items()):
            out.append(f"{key}: +{n} x {sig}")
        for sig, n in sorted((a - b).items()):
            out.append(f"{key}: -{n} x {sig}")
    return out


def rehearse(worker: Any, txn_id: str) -> dict:
    """Run the new code per rank, eager, over the rehearsal shapes (opts
    rehearse_shapes: by default a small and a full prefill and the live decode
    batch, filled in by the engine), collectives replaced by local stand-ins.
    An exception raised on some ranks only is caught here instead of leaving
    the other ranks inside a collective in finalize. Returns the collectives
    each rank issued (the engine checks they match across the ranks of every
    group) and how they differ from the old code's."""

    def fn(t: _txn.Transaction) -> dict:
        runner = _runner(worker)
        if not _touches_forward(t, runner):
            return {"rehearsed": False}
        trace: dict[str, list[str]] = {}
        with _local_collectives(runner, trace) as ok:
            if not ok:
                return {"rehearsed": False}
            tic = time.perf_counter()
            _run_shapes(runner, _shapes(t))
            t.timings["rehearse_s"] = time.perf_counter() - tic
        out = {"rehearsed": True, "trace": trace}
        if "trace_old" in t.extra:
            out["comm_diff"] = _comm_diff(t.extra["trace_old"], trace)
        return out

    return _txn.run_phase(txn_id, "rehearse", fn, role=_role(worker))


def baseline(worker: Any, txn_id: str) -> dict:
    """Collective phase before commit (opts verify): time a decode step of the
    live code and keep its output, for finalize to compare the new code with.
    The live code already runs these collectives on every rank."""

    def fn(t: _txn.Transaction) -> dict:
        ms, out = _measure(_runner(worker))
        t.extra["base_ms"], t.extra["base_out"] = ms, out
        return {"base_ms": round(ms, 4)}

    return _txn.run_phase(txn_id, "baseline", fn, role=_role(worker))


@torch.inference_mode()
def _measure(runner: Any, iters: int = 10) -> tuple[float, torch.Tensor | None]:
    """Median time (ms) of a decode step of 8 requests, as served (CUDA graph
    if captured), and its output on the last PP rank. Dummy inputs are fixed
    and the KV it reads is its own, so the output only depends on the code."""
    n = runner.decode_query_len * min(8, runner.max_num_reqs)
    run = lambda: runner._dummy_run(n, uniform_decode=True, num_active_loras=0)  # noqa: E731
    if not runner.is_first_pp_rank:
        # a later stage's dummy input is the receive buffer, which forwards
        # modify in place (residual adds): give it fixed contents
        g = torch.Generator(device=runner.device).manual_seed(0)
        for t in runner.intermediate_tensors.tensors.values():
            t[:n].copy_(torch.randn(t[:n].shape, generator=g, device=t.device,
                                    dtype=t.dtype))
    try:
        _, out = run()
        out = None if out is None else out.float().clone()
        run()
        times = []
        for _ in range(iters):
            a = torch.cuda.Event(enable_timing=True)
            b = torch.cuda.Event(enable_timing=True)
            a.record()
            run()
            b.record()
            b.synchronize()
            times.append(a.elapsed_time(b))
    finally:
        runner.kv_connector.set_disabled(False)
    return sorted(times)[len(times) // 2], out


def _verify(t: _txn.Transaction, runner: Any) -> dict:
    """Compare the new code with the baseline; raises (rolling back) past the
    limits of opts max_slowdown / same_output. Runs after every collective of
    finalize, so a rank raising here leaves no rank inside one."""
    ms, out = _measure(runner)
    base_ms, base = t.extra["base_ms"], t.extra["base_out"]
    res: dict[str, Any] = {"base_ms": round(base_ms, 4), "new_ms": round(ms, 4),
                           "ratio": round(ms / base_ms, 3)}
    if out is not None and base is not None:
        if out.shape != base.shape:
            res["output_diff"] = float("inf")
        else:
            scale = base.abs().max().clamp_min(1e-6)
            res["output_diff"] = float((out - base).abs().max() / scale)
    t.extra["verify"] = res
    o = t.opts
    if o.max_slowdown is not None and res["ratio"] > o.max_slowdown:
        raise RuntimeError(
            f"the new code is slower: decode step {base_ms:.3f} ms -> {ms:.3f} ms "
            f"(x{res['ratio']}, max_slowdown {o.max_slowdown})")
    if o.same_output and res.get("output_diff", 0.0) > o.output_tol:
        raise RuntimeError(
            f"the new code changed the output of a fixed decode step: max "
            f"relative difference {res['output_diff']:.3g} > output_tol "
            f"{o.output_tol}")
    return res


def finalize(worker: Any, txn_id: str) -> dict:
    """Collective phase, run once every rank built: recapture graphs if needed,
    then a dummy forward (with collectives) to validate the new code. A rank
    failing in here while the others are inside a collective hangs them."""

    def fn(t: _txn.Transaction) -> dict:
        global _forward_files
        _forward_files = None  # new code may run different files
        t.extra["finalize_started"] = True
        runner = _runner(worker)
        if t.extra.get("recompile"):
            # (abort captures the graphs again, with the old compiled code)
            t.extra["recapture"] = t.extra["recaptured"] = True
            t.timings["recompile_s"] = _recompile(worker, t)
        elif t.extra.get("graphs"):
            # A changed Triton kernel may run inside a graph without any of
            # its file's Python running (it is launched, or inlined).
            t.extra["recapture"] = (
                t.extra.get("rebuild") or t.extra.get("kernels")
                or bool(t.changed_files & _trace_forward_files(runner))
            )
        if t.extra.get("recapture") and not t.extra.get("recompile"):
            t.extra["recaptured"] = True
            t.timings["recapture_s"] = _recapture(runner)
        tic = time.perf_counter()
        err = _unwrap(worker).probe_forward()
        if err is not None:
            raise RuntimeError(f"forward probe failed with the new code: {err}")
        t.timings["probe_s"] = time.perf_counter() - tic
        out = {"recaptured": bool(t.extra.get("recaptured")),
               "recompiled": bool(t.extra.get("recompile")),
               "precompiled": bool(t.extra.get("precompiled_loaded")),
               "compile_reused": bool(t.extra.get("compile_reused")),
               "precompiled_rejected": t.extra.get("precompiled_rejected"),
               "rebuilt": "old_model" in t.extra,
               "mem_delta_bytes": torch.cuda.memory_allocated() - t.extra["mem_before"]}
        if "base_ms" in t.extra:
            out["verify"] = _verify(t, runner)
        return out

    dog = _Watchdog(txn_id, _txn.TRANSACTIONS.get(txn_id))
    result = _txn.run_phase(txn_id, "finalize", fn, role=_role(worker))
    dog.done(result)
    return result


class _Watchdog:
    """Finalize runs collectives on every rank of the engine: a rank that
    fails in it leaves the others blocked in a collective with no way out.
    Each rank posts its progress to the torch.distributed store; a thread on
    every rank watches it, and once a peer failed (and this rank is still in
    finalize after `watchdog_grace_s`) or finalize ran past `watchdog_s`, it
    logs what every rank is doing and, with on_hang="exit", exits the process
    so the engine fails at once instead of hanging."""

    def __init__(self, txn_id: str, t: _txn.Transaction | None) -> None:
        import threading

        self.store = None
        self.stop = threading.Event()
        if t is None:
            return
        try:
            from vllm.distributed.parallel_state import get_world_group

            world = get_world_group()
            if world.world_size == 1:
                return
            self.store = torch.distributed.distributed_c10d._get_default_store()
        except Exception:  # no store: nothing to watch with
            return
        self.rank, self.n, self.opts = world.rank, world.world_size, t.opts
        self.prefix = f"hotswap/{txn_id}/"
        self.store.set(f"{self.prefix}{self.rank}", "running")
        threading.Thread(target=self._watch, daemon=True,
                         name="hotswap-watchdog").start()

    def done(self, result: dict) -> None:
        self.stop.set()
        if self.store is not None:
            state = "ok" if result.get("ok") else f"failed: {result.get('error')}"
            self.store.set(f"{self.prefix}{self.rank}", state[:500])

    def _states(self) -> dict[int, str]:
        out = {}
        for r in range(self.n):
            key = f"{self.prefix}{r}"
            out[r] = (self.store.get(key).decode() if self.store.check([key])
                      else "not started")
        return out

    def _watch(self) -> None:
        import logging

        logger = logging.getLogger("vllm.hotswap")
        start, failed_at = time.monotonic(), None
        while not self.stop.wait(0.5):
            try:
                states = self._states()
            except Exception:
                continue
            now = time.monotonic()
            if failed_at is None and any(s.startswith("failed") for s in states.values()):
                failed_at = now
            grace = failed_at is not None and now - failed_at > self.opts.watchdog_grace_s
            if not grace and now - start <= self.opts.watchdog_s:
                continue
            why = ("a peer failed in finalize" if grace else
                   f"finalize ran past {self.opts.watchdog_s} s")
            logger.error(
                "hot-reload watchdog (rank %d): %s while this rank is still in it, "
                "most likely blocked in a collective; ranks: %s", self.rank, why,
                states)
            if self.opts.on_hang == "exit":
                logger.error("hot-reload watchdog: exiting this worker so the "
                             "engine fails instead of hanging; restart the server")
                logging.shutdown()
                os._exit(70)
            return


def abort(worker: Any, txn_id: str) -> dict:
    def fn(t: _txn.Transaction) -> dict:
        global _forward_files
        _runner(worker).execute_model_state = None  # a step that raised midway
        t.abort()
        _forward_files = None
        if "old_model" in t.extra:
            _restore_model(worker, t)
        elif t.extra.get("released"):
            # rolled back on probation: the previous model was freed, build
            # it again from the restored code
            _rebuild_model(worker, t)
            _release(t)
        elif t.extra.get("rebuild"):
            _free_memory()  # a failed build, once its traceback is gone
        if "compiled_before" in t.extra:
            _restore_compiled(t.extra.pop("compiled_before"))
        if t.extra.get("finalize_started") and t.extra.get("recapture"):
            # The graphs may hold the rolled-back code's kernels: capture again
            # (on every rank that reached finalize, as capture has collectives).
            _recapture(_runner(worker))
        gc.collect()  # what the rolled-back attempt allocated, once unreferenced
        return {"rolled_back": True,
                "hbm_delta": torch.cuda.memory_allocated() - t.extra["mem_before"]}

    if txn_id not in _txn.TRANSACTIONS:
        return {"ok": True, "role": _role(worker), "rolled_back": False}
    return _txn.run_phase(txn_id, "abort", fn, role=_role(worker))


def _release(t: _txn.Transaction) -> None:
    for k in ("old_model", "saved_ctx", "new_model", "swapped"):
        t.extra.pop(k, None)
    _free_memory()


def release(worker: Any, txn_id: str) -> dict:
    """The reload goes on probation: free the model it replaced (a rollback
    rebuilds it from the old code instead of keeping two models)."""

    def fn(t: _txn.Transaction) -> dict:
        if "old_model" in t.extra:
            _release(t)
            t.extra["released"] = True
        return {}

    return _txn.run_phase(txn_id, "release", fn, role=_role(worker))


def finish(worker: Any, txn_id: str) -> dict:
    def fn(t: _txn.Transaction) -> None:
        t.finish()
        if t.extra.pop("old_model", None) is not None:
            # The rebuilt model is final: free the old one's weights.
            t.extra.clear()
            _free_memory()

    return _txn.run_phase(txn_id, "finish", fn, role=_role(worker))


# ---------------------------------------------------------------------------
# Rebuild: when __init__ changed, live modules have the old structure. Build a
# new model with the new code, load its weights, bind the *existing* KV cache to
# its attention layers and swap it in. The old model is kept until the
# transaction finishes, so a failure restores it exactly.
# ---------------------------------------------------------------------------


def _compiled_modules(runner: Any) -> list[Any]:
    from vllm.compilation.wrapper import TorchCompileWithNoGuardsWrapper

    return [m for m in runner.get_model().modules()
            if isinstance(m, TorchCompileWithNoGuardsWrapper)
            and not m.__dict__.get("do_not_compile")]


@contextlib.contextmanager
def _eager_model(runner: Any):
    """Run the compiled modules' forward as Python (the code live now)."""
    mods = _compiled_modules(runner)
    for m in mods:
        m.__dict__["do_not_compile"] = True
    held = module_tensors(runner.get_model())
    try:
        yield
    finally:
        restore_tensors(held)
        for m in mods:
            m.__dict__["do_not_compile"] = False


def module_tensors(model: Any) -> dict:
    """The tensors the model's modules hold (parameters, buffers, attributes)."""
    return {(m, k): v for m in model.modules()
            for d in (m._parameters, m._buffers, m.__dict__)
            for k, v in d.items() if isinstance(v, torch.Tensor)}


def restore_tensors(held: dict) -> None:
    """Put back tensors an eager forward replaced: the compiled code (which
    checks no guards) and the captured graphs were built on the old ones (e.g.
    RotaryEmbedding casts its fp32 cos_sin_cache on its first eager call)."""
    for (m, k), v in held.items():
        if getattr(m, k, None) is not v:
            setattr(m, k, v)


def _cannot_recompile(runner: Any, opts: _txn.Options) -> str | None:
    if not opts.recompile:
        return "recompile=False"
    if getattr(runner, "speculator", None) is not None:
        return "speculative decoding"
    if runner.vllm_config.model_config.is_multimodal_model:
        return "multimodal model"
    if not _compiled_modules(runner):
        return "no compiled module found"
    return None


def _compile_warmup_sizes(cfg: Any) -> list[int]:
    """The sizes GPUWorker compiles for besides the graph capture sizes
    (gpu_worker._compile_or_warm_up_model)."""
    from vllm.config import CUDAGraphMode

    cc = cfg.compilation_config
    sizes = list(cc.compile_sizes or [])
    cg = []
    if cc.cudagraph_mode != CUDAGraphMode.NONE:
        cg = list(cc.cudagraph_capture_sizes or [])
        sizes = [x for x in sizes if x not in cg]
    covered = set(cg) | {x for x in sizes if isinstance(x, int)}
    for r in cc.get_compile_ranges():
        if not any(x in r for x in covered):
            sizes.append(r.end)
    return sorted((x for x in sizes if isinstance(x, int)), reverse=True)


def _recompile(worker: Any, t: _txn.Transaction) -> float:
    """Drop the compiled graphs (kept for a rollback), compile the model with
    the new code and capture the CUDA graphs again. Collective: every rank
    runs the same dummy forwards."""
    from vllm.compilation.wrapper import reset_compile_wrapper
    from vllm.config import set_current_vllm_config
    from vllm.v1.worker.workspace import unlock_workspace

    runner = _runner(worker)
    cfg = runner.vllm_config
    tic = time.perf_counter()
    _release_graphs(runner)
    mods = _compiled_modules(runner)
    cc = cfg.compilation_config
    # the compiled code of the previous version lives only here: the compile
    # cache on disk is checked against the sources on disk, which hold the edit
    t.extra["compiled_before"] = {
        "modules": [(m, dict(m.__dict__)) for m in mods],
        "config": (cc, cc.cache_dir, cc.local_cache_dir),
    }
    _remember_compiled(t.extra.get("compile_key_old"), t.extra["compiled_before"])
    if _reuse_compiled(runner, mods, t) or _load_precompiled(runner, mods, t):
        tic_capture = time.perf_counter()
        unlock_workspace()
        runner._dummy_run(runner.max_num_tokens, is_profile=True)
        if not cfg.model_config.enforce_eager and runner.cudagraph_manager is not None:
            runner.capture_model()
        torch.accelerator.synchronize()
        t.timings["capture_s"] = time.perf_counter() - tic_capture
        return time.perf_counter() - tic
    with set_current_vllm_config(cfg):
        for m in mods:
            torch._dynamo.eval_frame.remove_from_cache(m.original_code_object())
            # No AOT artifact: one compiled in place would be saved to (and
            # later loaded from) a path keyed without the sources, checked only
            # by the sources it recorded, which hot-swapped code gets wrong (a
            # revert loaded the edited version's graph). vLLM's own compile
            # cache is keyed by the traced files' contents.
            m.__dict__["_allow_aot_compile"] = False
            reset_compile_wrapper(m)
    unlock_workspace()
    runner._dummy_run(runner.max_num_tokens, is_profile=True)
    for size in _compile_warmup_sizes(cfg):
        runner._dummy_run(size, skip_eplb=True, remove_lora=False)
    if not cfg.model_config.enforce_eager and runner.cudagraph_manager is not None:
        runner.capture_model()
    torch.accelerator.synchronize()
    return time.perf_counter() - tic


#: Compiled modules of code versions compiled earlier in this process, by
#: _compile_key: a reload back to one of them only captures the graphs.
_COMPILED: collections.OrderedDict[str, dict] = collections.OrderedDict()
_COMPILED_MAX = 4


def _compile_key(runner: Any) -> str:
    """Fingerprint of the code live in the files traced into the model."""
    files = _compiled_traced_files(runner) or set()
    names = [n for n, m in list(sys.modules.items())
             if (f := getattr(m, "__file__", None)) and os.path.realpath(f) in files]
    fp = sorted(_patcher.live_fingerprint(names).items())
    return hashlib.sha256(repr(fp).encode()).hexdigest()[:16]


def _remember_compiled(key: str | None, state: dict) -> None:
    if key is None:
        return
    _COMPILED[key] = state
    _COMPILED.move_to_end(key)
    while len(_COMPILED) > _COMPILED_MAX:
        _COMPILED.popitem(last=False)


def _reuse_compiled(runner: Any, mods: list[Any], t: _txn.Transaction) -> bool:
    key = _compile_key(runner)
    state = _COMPILED.get(key)
    hit = state is not None and [m for m, _ in state["modules"]] == mods
    if runner.vllm_config.parallel_config.data_parallel_size > 1:
        return False  # (MoE) engines would decide apart, their forwards are joint
    if runner.vllm_config.parallel_config.world_size > 1:
        # all ranks reuse or all compile: the two run different collectives
        import torch.distributed as dist
        from vllm.distributed.parallel_state import get_world_group

        flag = torch.tensor([int(hit)])
        dist.all_reduce(flag, op=dist.ReduceOp.MIN, group=get_world_group().cpu_group)
        hit = bool(flag.item())
    if not hit:
        return False
    _restore_compiled(state)
    t.extra["compile_reused"] = key
    return True


def _load_precompiled(runner: Any, mods: list[Any], t: _txn.Transaction) -> bool:
    """Install the artifacts compiled in the background (bgcompile.py), if
    there are artifacts for every compiled module and vLLM accepts them (they
    must have been compiled from the sources now on disk). False: compile here."""
    from vllm.compilation.decorators import _try_load_aot_compiled_fn
    from vllm.compilation.wrapper import reset_compile_wrapper
    from vllm.config import set_current_vllm_config

    paths = (t.opts.precompiled or {}).get("artifacts") or {}
    keys = [f"{type(m).__module__}.{type(m).__qualname__}" for m in mods]
    if not paths or any(k not in paths for k in keys):
        return False
    tic = time.perf_counter()
    cfg = runner.vllm_config
    loaded = []
    with set_current_vllm_config(cfg):
        for m, k in zip(mods, keys):
            torch._dynamo.eval_frame.remove_from_cache(m.original_code_object())
            reset_compile_wrapper(m)
            fn = _try_load_aot_compiled_fn(m, paths[k])
            if fn is None:  # e.g. the file was edited again meanwhile
                t.extra["precompiled_rejected"] = k
                return False
            m.aot_compiled_fn = fn
            m.was_aot_compile_fn_loaded_from_disk = True
            loaded.append(k)
    t.extra["precompiled_loaded"] = loaded
    t.timings["load_precompiled_s"] = time.perf_counter() - tic
    return True


def _restore_compiled(before: dict) -> None:
    """Put back the compiled code of the previous version (abort)."""
    for m, saved in before["modules"]:
        m.__dict__.clear()
        m.__dict__.update(saved)
    cc, cache_dir, local_cache_dir = before["config"]
    cc.cache_dir, cc.local_cache_dir = cache_dir, local_cache_dir


def _cannot_rebuild(runner: Any) -> str | None:
    cfg = runner.vllm_config
    if runner.lora_config is not None:
        return "LoRA"
    if getattr(runner, "speculator", None) is not None:
        return "speculative decoding"
    if cfg.model_config.is_multimodal_model:
        return "multimodal model"
    if cfg.parallel_config.enable_eplb:
        return "EPLB"
    if _compiled_traced_files(runner) != set():
        return "torch.compile (serve with --enforce-eager or -O0)"
    if getattr(runner, "kv_caches_by_layer", None) is None:
        return "KV cache not initialized"
    return None


def _model_holders(worker: Any) -> list[Any]:
    """Objects that may hold a direct reference to the model."""
    w = _unwrap(worker)
    runner = w.model_runner
    holders = [w, runner]
    for v in list(vars(runner).values()):
        if hasattr(v, "__dict__") and not isinstance(v, torch.nn.Module | torch.Tensor):
            holders.append(v)
    return holders


def _swap_refs(worker: Any, old: Any, new: Any) -> list[str]:
    swapped = []
    for holder in _model_holders(worker):
        for k, v in list(vars(holder).items()):
            if v is old:
                setattr(holder, k, new)
                swapped.append(f"{type(holder).__name__}.{k}")
    return swapped


def _rebuild_model(worker: Any, t: _txn.Transaction) -> None:
    from vllm.config import set_current_vllm_config
    from vllm.model_executor.model_loader import get_model_loader
    from vllm.v1.worker.gpu.attn_utils import bind_kv_caches

    runner = _runner(worker)
    cfg = runner.vllm_config
    ctx = cfg.compilation_config.static_forward_context
    old = runner.model
    saved_ctx = dict(ctx)
    old_ids = {id(m) for m in old.modules()}
    for name in [k for k, v in ctx.items() if id(v) in old_ids]:
        del ctx[name]
    torch.accelerator.synchronize()
    try:
        with set_current_vllm_config(cfg):
            new = get_model_loader(cfg.load_config).load_model(
                vllm_config=cfg, model_config=cfg.model_config
            )
        groups = [g for gs in runner.attn_groups for g in gs]
        bind_kv_caches(dict(runner.kv_caches_by_layer), ctx, runner.kv_cache_config,
                       cfg, groups)
    except BaseException:
        ctx.clear()
        ctx.update(saved_ctx)
        raise
    t.extra["old_model"] = old
    t.extra["saved_ctx"] = saved_ctx
    t.extra["swapped"] = _swap_refs(worker, old, new)
    t.extra["new_model"] = new


def _restore_model(worker: Any, t: _txn.Transaction) -> None:
    runner = _runner(worker)
    ctx = runner.vllm_config.compilation_config.static_forward_context
    _swap_refs(worker, t.extra["new_model"], t.extra["old_model"])
    ctx.clear()
    ctx.update(t.extra["saved_ctx"])
    t.extra.pop("new_model")
    t.extra.pop("old_model")
    _free_memory()


def _free_memory() -> None:
    # vLLM freezes the GC heap after startup (freeze_gc_heap); the model built
    # at startup is in it, and its reference cycles (e.g. param.weight_loader
    # bound to its layer) are only collectable once unfrozen.
    frozen = gc.get_freeze_count() > 0
    if frozen:
        gc.unfreeze()
    gc.collect()
    if frozen:
        gc.freeze()
    torch.accelerator.empty_cache()


#: The last exception a worker RPC raised in this process: the executor sends
#: only its message to the engine, the agent needs where it was raised.
_LAST_ERROR: dict | None = None


def note_error(e: BaseException) -> None:
    import traceback

    global _LAST_ERROR
    tb = "".join(traceback.format_tb(e.__traceback__))
    _LAST_ERROR = {"time": time.time(), "rank": os.environ.get("RANK"),
                   "traceback": f"{tb}{type(e).__name__}: {e}"[-8000:]}


def last_error(worker: Any, since: float) -> dict | None:
    if _LAST_ERROR is None or _LAST_ERROR["time"] < since:
        return None
    return {**_LAST_ERROR, "rank": getattr(worker, "rank", _LAST_ERROR["rank"])}
