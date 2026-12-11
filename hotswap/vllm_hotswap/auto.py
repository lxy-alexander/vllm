"""Automatic mode (VLLM_HOTSWAP_AUTO=1): edited code takes effect on the next
request, with no separate /hot_reload call.

A daemon thread in the engine-core process polls the mtimes of the loaded
source files (~1 ms for ~800 files, os.stat releases the GIL). When a file
changed, the next request that arrives runs a hot reload first -- at the same
step boundary and with the same transaction as POST /hot_reload -- and is then
scheduled with the new code.

VLLM_HOTSWAP_POLL_S sets the polling interval (default 0.2 s).
"""

from __future__ import annotations

import logging
import os
import sys
import threading
import time
from concurrent.futures import Future
from typing import Any

from . import native
from .txn import _PROCESS_START, PINNED_PREFIXES

logger = logging.getLogger("vllm_hotswap")


def enabled() -> bool:
    return os.environ.get("VLLM_HOTSWAP_AUTO", "0") == "1"


class Watcher:
    def __init__(self, include: tuple[str, ...] = ("vllm",), interval: float = 0.2):
        self.include = include
        self.interval = interval
        self._dirty = threading.Event()
        self._snapshot = self._scan()
        # Edits saved after the process started but before the first request.
        start_ns = int(_PROCESS_START * 1e9)
        if any(m > start_ns for m in self._snapshot.values()):
            self._dirty.set()
        threading.Thread(target=self._run, name="hotswap-watcher", daemon=True).start()

    def _files(self) -> set[str]:
        files = set()
        for name, mod in list(sys.modules.items()):
            if not name.startswith(self.include) or name.startswith(PINNED_PREFIXES):
                continue
            path = getattr(mod, "__file__", None)
            if path and path.endswith(".py"):
                files.add(path)
        for entry in list(native._REGISTRY.values()):
            files.update(entry["sources"])
        return files

    def _scan(self) -> dict[str, int]:
        out = {}
        for path in self._files():
            try:
                out[path] = os.stat(path).st_mtime_ns
            except OSError:
                pass
        return out

    def _run(self) -> None:
        while True:
            time.sleep(self.interval)
            try:
                snap = self._scan()
            except Exception:  # sys.modules mutated mid-iteration, etc.
                continue
            changed = [p for p, m in snap.items() if self._snapshot.get(p, m) != m]
            if changed:
                self._dirty.set()

    def consume(self) -> bool:
        """True once per batch of edits; the caller then reloads."""
        if not self._dirty.is_set():
            return False
        self._dirty.clear()
        self._snapshot = self._scan()
        return True


_watcher: Watcher | None = None


def watcher() -> Watcher:
    global _watcher
    if _watcher is None:
        _watcher = Watcher(interval=float(os.environ.get("VLLM_HOTSWAP_POLL_S", "0.2")))
    return _watcher


def maybe_reload(core: Any) -> None:
    """Called on every new request in the engine-core thread."""
    if not watcher().consume():
        return
    try:
        out = core.hot_reload({})
    except Exception:
        logger.exception("automatic hot reload failed")
        return
    if isinstance(out, Future):
        out.add_done_callback(lambda f: f.exception() and logger.error(
            "automatic hot reload failed: %s", f.exception()))
