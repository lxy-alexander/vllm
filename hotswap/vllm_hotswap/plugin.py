"""`vllm.general_plugins` entry.

- installs `EngineCore.hot_reload` (engine-core process);
- records the files Dynamo traced (workers): vLLM clears
  `compilation_config.traced_files` once it has hashed them for the compile
  cache, but hot reload needs them later to know which code is compiled in.

The plugin loader runs in every vLLM process, sometimes before the target
modules are imported, so each hook is applied now or on first import.
"""

from __future__ import annotations

import functools
import importlib.abc
import importlib.util
import os
import sys
from collections.abc import Callable

#: Every file Dynamo traced in this process (realpaths).
TRACED_FILES: set[str] = set()


def _install_engine(mod) -> None:
    from . import auto, engine
    from .engine import hot_reload, hot_reload_decide, hotswap_scan, hotswap_state

    mod.EngineCore.hot_reload = hot_reload
    mod.EngineCore.hot_reload_decide = hot_reload_decide
    mod.EngineCore.hotswap_state = hotswap_state
    mod.EngineCore.hotswap_scan = hotswap_scan
    from .profiling import hotswap_profile

    mod.EngineCore.hotswap_profile = hotswap_profile
    # the engine-core busy loop (EngineCoreProc; the DP subclass calls super())
    handle = mod.EngineCoreProc._handle_client_request
    if not getattr(handle, "_hotswap", False):

        @functools.wraps(handle)
        def handle_client_request(self, *args, **kwargs):
            if engine._HELD or engine._ON_ENGINE:
                engine.run_pending(self)
            return handle(self, *args, **kwargs)

        handle_client_request._hotswap = True
        mod.EngineCoreProc._handle_client_request = handle_client_request
    add_request = mod.EngineCore.add_request
    if auto.enabled() and not getattr(add_request, "_hotswap", False):

        @functools.wraps(add_request)
        def wrapped(self, request, *args, **kwargs):
            auto.add_request(
                self, request, lambda: add_request(self, request, *args, **kwargs)
            )

        wrapped._hotswap = True
        mod.EngineCore.add_request = wrapped


def _install_backend(mod) -> None:
    cls = mod.VllmBackend
    if getattr(cls.__call__, "_hotswap", False):
        return
    original = cls.__call__

    @functools.wraps(original)
    def __call__(self, *args, **kwargs):
        TRACED_FILES.update(
            os.path.realpath(str(p)) for p in self.compilation_config.traced_files
        )
        return original(self, *args, **kwargs)

    __call__._hotswap = True
    cls.__call__ = __call__


def _install_worker_proc(mod) -> None:
    """Keep the traceback of an exception a worker RPC raised (the executor
    sends the engine only its message)."""
    cls = mod.WorkerProc
    if getattr(cls.handle_output, "_hotswap", False):
        return
    original = cls.handle_output

    @functools.wraps(original)
    def handle_output(self, output):
        if isinstance(output, BaseException):
            from .worker_ops import note_error

            note_error(output)
        return original(self, output)

    handle_output._hotswap = True
    cls.handle_output = handle_output


_HOOKS: dict[str, Callable] = {
    "vllm.v1.engine.core": _install_engine,
    "vllm.compilation.backends": _install_backend,
    "vllm.v1.executor.multiproc_executor": _install_worker_proc,
}


class _PostImportFinder(importlib.abc.MetaPathFinder):
    def find_spec(self, name, path, target=None):
        hook = _HOOKS.get(name)
        if hook is None or name in sys.modules:
            return None
        sys.meta_path.remove(self)
        try:
            spec = importlib.util.find_spec(name)
        finally:
            sys.meta_path.insert(0, self)
        exec_module = spec.loader.exec_module

        def exec_and_hook(module):
            exec_module(module)
            hook(module)

        spec.loader.exec_module = exec_and_hook
        return spec


def register() -> None:
    from . import versions
    from .patcher import record_import_names

    versions.install()
    record_import_names(("vllm",))
    pending = False
    for name, hook in _HOOKS.items():
        if name in sys.modules:
            hook(sys.modules[name])
        else:
            pending = True
    if pending and not any(isinstance(f, _PostImportFinder) for f in sys.meta_path):
        sys.meta_path.insert(0, _PostImportFinder())
