"""Per-process hot-reload transaction: detect -> prepare -> commit -> abort.

The same code runs in the engine-core process and in every worker; the
coordinator in `engine.py` drives all of them through the phases.
"""

from __future__ import annotations

import dataclasses
import fnmatch
import os
import sys
import time
import traceback
from collections.abc import Callable
from typing import Any

import psutil

from .patcher import ModuleReport, PatchError, Patcher, stage_module

#: Modules that must never be reloaded (the machinery itself).
PINNED_PREFIXES = ("vllm_hotswap",)

_PROCESS_START = psutil.Process().create_time()
#: file path -> source hash of the code that is live in this process.
_applied: dict[str, str] = {}
_active: Transaction | None = None


def _hash_file(path: str) -> str:
    from .patcher import source_hash

    with open(path, "rb") as f:
        return source_hash(f.read())


def _match(name: str, patterns: list[str]) -> bool:
    return any(
        name == p or name.startswith(p + ".") or fnmatch.fnmatch(name, p)
        for p in patterns
    )


def find_changed_modules(
    include: list[str], modules: list[str] | None = None
) -> dict[str, str]:
    """Loaded modules whose source file differs from the live code.
    Returns module name -> new source hash."""
    out: dict[str, str] = {}
    for name, mod in list(sys.modules.items()):
        if _match(name, list(PINNED_PREFIXES)) or name == "__main__":
            continue
        if modules is not None:
            if not _match(name, modules):
                continue
        elif not _match(name, include):
            continue
        path = getattr(mod, "__file__", None)
        if not path or not path.endswith(".py") or not os.path.exists(path):
            continue
        applied = _applied.get(path)
        if applied is None and modules is None:
            # Never reloaded: only a file edited after process start can differ.
            if os.stat(path).st_mtime <= _PROCESS_START:
                continue
        h = _hash_file(path)
        if h != (applied or "").split("+")[0]:
            out[name] = h
    from . import native

    for owner, native_hash in native.changed_owners().items():
        if modules is None or _match(owner, modules):
            path = sys.modules[owner].__file__
            out[owner] = f"{_hash_file(path)}+{native_hash}"
    return out


#: Callbacks registered while a transaction is active (e.g. by native.py while
#: staged code runs), invoked on abort.
def on_abort(fn: Callable[[], None]) -> None:
    if _active is not None:
        _active.abort_hooks.append(fn)


def on_commit(fn: Callable[[], None]) -> None:
    if _active is not None:
        _active.commit_hooks.append(fn)


@dataclasses.dataclass
class Options:
    include: list[str] = dataclasses.field(default_factory=lambda: ["vllm"])
    modules: list[str] | None = None
    allow_init_change: bool = False
    dry_run: bool = False
    timeout: float | None = 600.0
    #: Test-only: fail a phase on purpose, e.g. "prepare:worker", "finalize".
    fault: str | None = None

    @classmethod
    def from_dict(cls, d: dict | None) -> Options:
        d = dict(d or {})
        known = {f.name for f in dataclasses.fields(cls)}
        unknown = set(d) - known
        if unknown:
            raise ValueError(f"unknown hot_reload options: {sorted(unknown)}")
        return cls(**d)


class Transaction:
    def __init__(self, txn_id: str, opts: Options, role: str):
        self.id = txn_id
        self.opts = opts
        self.role = role
        self.hashes: dict[str, str] = {}
        self.staged: dict[str, Any] = {}
        self.patcher = Patcher()
        self.reports: list[ModuleReport] = []
        self.abort_hooks: list[Callable[[], None]] = []
        self.commit_hooks: list[Callable[[], None]] = []
        self.timings: dict[str, float] = {}
        self.committed = False
        self.extra: dict[str, Any] = {}
        self.roles: set[str] = set()
        #: Modules whose new code differs semantically (not just line numbers).
        self.effective: list[str] = []
        self._prepared: dict | None = None
        self._closed = False

    # Phases are idempotent: with an in-process executor the engine core and
    # its worker share this process, and both drive the same transaction.

    def prepare(self) -> dict:
        global _active
        if self._prepared is not None:
            return dict(self._prepared)
        t = time.perf_counter()
        self.hashes = find_changed_modules(self.opts.include, self.opts.modules)
        _active = self
        try:
            for name in self.hashes:
                self.staged[name] = stage_module(name)
        finally:
            _active = None
        # Dry patch: apply and roll back, so structural errors surface here,
        # before any rank commits.
        try:
            reports = self._apply()
        finally:
            self.patcher.rollback()
            self.patcher = Patcher()
        self.timings["prepare_s"] = time.perf_counter() - t
        self.effective = [r.module for r in reports if not r.is_noop]
        self._prepared = {
            "modules": self.hashes,
            "effective": self.effective,
            "reports": [r.to_dict() for r in reports if not r.is_noop],
            "init_changed": [q for r in reports for q in r.init_changed],
        }
        return dict(self._prepared)

    def _apply(self) -> list[ModuleReport]:
        return [
            self.patcher.patch_module(sys.modules[name], staged)
            for name, staged in self.staged.items()
        ]

    def commit(self) -> dict:
        global _active
        if not self.committed:
            t = time.perf_counter()
            _active = self
            try:
                self.reports = self._apply()
            except BaseException:
                self.patcher.rollback()
                raise
            finally:
                _active = None
            self.committed = True
            self.timings["commit_s"] = time.perf_counter() - t
        return {"reports": [r.to_dict() for r in self.reports if not r.is_noop]}

    def finish(self) -> None:
        """The transaction succeeded everywhere: make it the new baseline."""
        if self._closed:
            return
        self._closed = True
        for hook in self.commit_hooks:
            hook()
        for name, h in self.hashes.items():
            _applied[sys.modules[name].__file__] = h

    def abort(self) -> None:
        if self._closed:
            return
        self._closed = True
        self.patcher.rollback()
        for hook in reversed(self.abort_hooks):
            hook()
        self.committed = False

    @property
    def changed_files(self) -> set[str]:
        return {os.path.realpath(sys.modules[n].__file__) for n in self.effective}

    @property
    def is_noop(self) -> bool:
        return not any(not r.is_noop for r in self.reports)


#: txn id -> Transaction, per process.
TRANSACTIONS: dict[str, Transaction] = {}


def run_phase(txn_id: str, phase: str, fn: Callable[[Transaction], Any], *,
              opts: dict | None = None, role: str = "") -> dict:
    """Run one phase for one role and turn any exception into a result dict,
    so a collective call always returns one answer per rank."""
    txn = TRANSACTIONS.get(txn_id)
    try:
        if txn is None:
            if phase != "prepare":
                raise KeyError(f"unknown transaction {txn_id}")
            txn = TRANSACTIONS[txn_id] = Transaction(txn_id, Options.from_dict(opts), role)
        if phase == "prepare":
            txn.roles.add(role)
        fault = txn.opts.fault
        if fault and (fault == phase or fault == f"{phase}:{role}"):
            raise RuntimeError(f"injected fault in {phase} ({role})")
        result = fn(txn) or {}
        result.setdefault("ok", True)
    except Exception as e:
        result = {
            "ok": False,
            "error": f"{type(e).__name__}: {e}",
            "traceback": traceback.format_exc(limit=8),
        }
    result["role"] = role
    result["pid"] = os.getpid()
    if txn is not None:
        result["timings"] = dict(txn.timings)
        if phase in ("abort", "finish"):
            txn.roles.discard(role)
            if not txn.roles:
                TRANSACTIONS.pop(txn_id, None)
    return result
