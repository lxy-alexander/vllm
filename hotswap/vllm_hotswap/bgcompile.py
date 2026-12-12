"""Background compile: build the torch.compile artifact of the new code in a
separate process while the server keeps serving on the old one.

hot_reload finds that a change is compiled into the model (worker_ops.
compile_targets), and before pausing anything starts this module as a process:
it unpickles the server's VllmConfig, loads the model with dummy weights from
the sources on disk (a cold import: the new code), runs the profiling forward
that compiles it, and saves the AOT artifact under a private cache root. Then
the reload runs as usual, except that finalize loads that artifact
(_try_load_aot_compiled_fn checks it against the sources on disk) instead of
compiling, so the service pauses only to load it and capture the graphs.

Only for an engine whose model runs on one GPU (no TP/PP/DP): every rank of a
parallel engine compiles its own shard, which would need the same layout here.

usage (internal): python -m vllm_hotswap.bgcompile <config.pkl> <result.json>
"""

from __future__ import annotations

import collections
import copy
import json
import os
import pickle
import shutil
import socket
import subprocess
import sys
import tempfile
import time
from typing import Any

#: Variables of the server that must not reach the compile process.
_DROP_ENV = ("VLLM_HOTSWAP_STATE_DIR", "VLLM_HOTSWAP_JOURNAL", "VLLM_HOTSWAP_OVERLAY",
             "VLLM_HOTSWAP_QUARANTINE", "VLLM_HOTSWAP_SUPERVISED", "VLLM_HOTSWAP_AUTO",
             "VLLM_HOTSWAP_COLDCHECK", "VLLM_DISABLE_COMPILE_CACHE")


def run(vllm_config: Any, timeout: float) -> dict:
    """Compile in a new process; returns {"ok", "artifacts": {class: path},
    "dir", "compile_s"} or {"ok": False, "error"}. Blocking: call it from a
    thread, not from the engine thread."""
    work = tempfile.mkdtemp(prefix="hotswap_bgcompile_")
    cfg_path = os.path.join(work, "config.pkl")
    out_path = os.path.join(work, "result.json")
    log_path = os.path.join(work, "compile.log")
    tic = time.perf_counter()
    try:
        with open(cfg_path, "wb") as f:
            pickle.dump(_config_without_state(vllm_config), f)
        env = {k: v for k, v in os.environ.items() if k not in _DROP_ENV}
        env.update(VLLM_CACHE_ROOT=os.path.join(work, "cache"), VLLM_USE_AOT_COMPILE="1")
        with open(log_path, "w") as log:
            proc = subprocess.run(
                [sys.executable, "-m", "vllm_hotswap.bgcompile", cfg_path, out_path],
                env=env, stdout=log, stderr=subprocess.STDOUT, timeout=timeout)
        if proc.returncode != 0 or not os.path.exists(out_path):
            with open(log_path) as f:
                tail = f.read()[-2000:]
            return {"ok": False, "dir": work, "compile_s": time.perf_counter() - tic,
                    "error": f"compile process exited with {proc.returncode}: {tail}"}
        with open(out_path) as f:
            out = json.load(f)
        out.update(ok=bool(out.get("artifacts")), dir=work,
                   compile_s=time.perf_counter() - tic)
        if not out["ok"]:
            out["error"] = "the compile process saved no AOT artifact"
        return out
    except Exception as e:  # (timeout, pickling)
        return {"ok": False, "dir": work, "compile_s": time.perf_counter() - tic,
                "error": f"{type(e).__name__}: {e}"}


def _config_without_state(vllm_config: Any) -> Any:
    """A copy without what the running model registered in it (its layers in
    static_forward_context, compile counters, cache dirs): the compile process
    builds its own. The live config is not touched (the server is running)."""
    cfg = copy.copy(vllm_config)
    cc = cfg.compilation_config = copy.copy(vllm_config.compilation_config)
    cc.static_forward_context = {}
    cc.static_all_moe_layers = []
    cc.traced_files = set()
    cc.enabled_custom_ops = collections.Counter()
    cc.disabled_custom_ops = collections.Counter()
    cc.cache_dir = cc.local_cache_dir = ""
    cc.compilation_time = cc.encoder_compilation_time = 0.0
    return cfg


def cleanup(result: dict | None) -> None:
    if result and result.get("dir"):
        shutil.rmtree(result["dir"], ignore_errors=True)


def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def main(cfg_path: str, out_path: str) -> None:
    from vllm.compilation.wrapper import TorchCompileWithNoGuardsWrapper
    from vllm.config import set_current_vllm_config
    from vllm.v1.worker.gpu_worker import Worker

    with open(cfg_path, "rb") as f:
        cfg = pickle.load(f)
    cfg.load_config.load_format = "dummy"
    with set_current_vllm_config(cfg):
        worker = Worker(cfg, local_rank=0, rank=0, is_driver_worker=True,
                        distributed_init_method=f"tcp://127.0.0.1:{_free_port()}")
        worker.init_device()
        worker.load_model()
        runner = worker.model_runner
        # the profiling forward (as GPUModelRunner.profile_run: no KV cache
        # yet) compiles the model and saves the AOT artifact
        runner._dummy_run(runner.max_num_tokens, skip_attn=True, is_profile=True)
    artifacts = {}
    for m in runner.get_model().modules():
        path = getattr(m, "_aot_compilation_path", None)
        if isinstance(m, TorchCompileWithNoGuardsWrapper) and path and os.path.exists(path):
            artifacts[f"{type(m).__module__}.{type(m).__qualname__}"] = path
    with open(out_path, "w") as f:
        json.dump({"artifacts": artifacts}, f)
    sys.stdout.flush()
    os._exit(0)  # skip the teardown of the distributed state


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
