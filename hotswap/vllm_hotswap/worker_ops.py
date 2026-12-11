"""Worker-side phases, invoked through ``collective_rpc`` with the worker as
first argument.

GPU-level dependency classes of a changed file:

- live: not part of a torch.compile trace nor of a captured CUDA graph
  (sampler, input prep, scheduler-facing code, eager forward). The patch is
  enough.
- captured: executed during the model forward while CUDA graphs exist. The
  graphs baked the old kernels and launch parameters in: reset and recapture.
- traced: inlined by Dynamo into a compiled graph. The compiled artifact
  embeds the old code; vLLM has no incremental recompile, so this is rejected
  (restart, or run with -O0 / --enforce-eager while iterating on it).
"""

from __future__ import annotations

import gc
import os
import sys
import time
from typing import Any

import torch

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


@torch.inference_mode()
def _trace_forward_files(runner: Any) -> set[str]:
    """Files whose Python code runs during an eager model forward."""
    global _forward_files
    if _forward_files is not None:
        return _forward_files
    files: set[str] = set()

    def prof(frame, event, arg):
        if event == "call":
            files.add(frame.f_code.co_filename)

    n = min(8, runner.max_num_tokens)
    sys.setprofile(prof)
    try:
        runner._dummy_run(n, is_profile=True)
    finally:
        sys.setprofile(None)
        runner.kv_connector.set_disabled(False)
    torch.accelerator.synchronize()
    _forward_files = {os.path.realpath(f) for f in files if f.endswith(".py")}
    return _forward_files


def prepare(worker: Any, txn_id: str, opts: dict) -> dict:
    def fn(t: _txn.Transaction) -> dict:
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
            raise _txn.PatchError(
                "changed files are compiled into the torch.compile graph: "
                f"{sorted(traced)}; hot reload of compiled code is not supported "
                "(restart, or serve with -O0 / --enforce-eager while editing them)"
            )
        rebuild = False
        if out["init_changed"] and not t.opts.allow_init_change:
            live = _model_classes(runner)
            hit = [q for q in out["init_changed"] if q.split(".")[0] in live]
            if hit:
                # Live modules were built by the old __init__: rebuild the model
                # with the new code, keeping the process and the KV cache.
                reason = _cannot_rebuild(runner)
                if reason:
                    raise _txn.PatchError(
                        f"__init__ changed for classes with live instances: {hit}; "
                        f"the model cannot be rebuilt in place ({reason}): restart"
                    )
                rebuild = True
        recapture = False
        if changed and _has_cudagraphs(runner):
            recapture = rebuild or bool(changed & _trace_forward_files(runner))
        t.extra["recapture"] = recapture
        t.extra["rebuild"] = rebuild
        out["recapture"] = recapture
        out["rebuild"] = rebuild
        return out

    return _txn.run_phase(txn_id, "prepare", fn, opts=opts, role=_role(worker))


def _model_classes(runner: Any) -> set[str]:
    return {type(m).__qualname__.split(".")[0] for m in runner.get_model().modules()}


def commit(worker: Any, txn_id: str) -> dict:
    return _txn.run_phase(txn_id, "commit", lambda t: t.commit(), role=_role(worker))


def _recapture(runner: Any) -> float:
    from vllm.v1.worker.workspace import unlock_workspace

    t = time.perf_counter()
    torch.accelerator.synchronize()
    runner.cudagraph_manager.release_graphs()
    unlock_workspace()
    runner.capture_model()
    return time.perf_counter() - t


def finalize(worker: Any, txn_id: str) -> dict:
    """GPU phase, run only once every rank committed: recapture graphs if
    needed, then a dummy forward (with collectives) to validate the new code."""

    def fn(t: _txn.Transaction) -> dict:
        global _forward_files
        _forward_files = None  # new code may run different files
        runner = _runner(worker)
        if t.extra.get("rebuild"):
            tic = time.perf_counter()
            _rebuild_model(worker, t)
            t.timings["rebuild_s"] = time.perf_counter() - tic
        if t.extra.get("recapture"):
            t.extra["recaptured"] = True
            t.timings["recapture_s"] = _recapture(runner)
        tic = time.perf_counter()
        err = _unwrap(worker).probe_forward()
        if err is not None:
            raise RuntimeError(f"forward probe failed with the new code: {err}")
        t.timings["probe_s"] = time.perf_counter() - tic
        return {"recaptured": bool(t.extra.get("recaptured")),
                "rebuilt": "old_model" in t.extra}

    return _txn.run_phase(txn_id, "finalize", fn, role=_role(worker))


def abort(worker: Any, txn_id: str) -> dict:
    def fn(t: _txn.Transaction) -> dict:
        global _forward_files
        t.abort()
        _forward_files = None
        if "old_model" in t.extra:
            _restore_model(worker, t)
        elif t.extra.get("rebuild"):
            _free_memory()  # a failed build, once its traceback is gone
        if t.extra.get("recaptured"):
            # The graphs hold the rolled-back code's kernels: capture again.
            _recapture(_runner(worker))
        return {"rolled_back": True}

    if txn_id not in _txn.TRANSACTIONS:
        return {"ok": True, "role": _role(worker), "rolled_back": False}
    return _txn.run_phase(txn_id, "abort", fn, role=_role(worker))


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
