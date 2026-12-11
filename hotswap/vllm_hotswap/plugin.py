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
    from . import auto
    from .engine import hot_reload

    mod.EngineCore.hot_reload = hot_reload
    add_request = mod.EngineCore.add_request
    if auto.enabled() and not getattr(add_request, "_hotswap", False):

        @functools.wraps(add_request)
        def wrapped(self, *args, **kwargs):
            auto.maybe_reload(self)
            return add_request(self, *args, **kwargs)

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


_HOOKS: dict[str, Callable] = {
    "vllm.v1.engine.core": _install_engine,
    "vllm.compilation.backends": _install_backend,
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
    pending = False
    for name, hook in _HOOKS.items():
        if name in sys.modules:
            hook(sys.modules[name])
        else:
            pending = True
    if pending and not any(isinstance(f, _PostImportFinder) for f in sys.meta_path):
        sys.meta_path.insert(0, _PostImportFinder())
