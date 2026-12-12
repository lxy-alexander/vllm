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

from . import versions
from .patcher import (ModuleReport, PatchError, Patcher, RestartRequired,
                      live_fingerprint, stage_module)

#: Modules that must never be reloaded (the machinery itself).
PINNED_PREFIXES = ("vllm_hotswap",)

_PROCESS_START = psutil.Process().create_time()
#: file path -> source hash of the code that is live in this process.
_applied: dict[str, str] = {}


def code_id() -> str:
    """Identity of the code live in this process: the startup code plus every
    reload applied since (empty set -> the startup code)."""
    import hashlib

    live = dict(_applied)
    for t in TRANSACTIONS.values():  # committed, not finished yet (probation)
        if t.committed and not t._closed:
            live.update({sys.modules[n].__file__: h for n, h in t.hashes.items()})
    h = hashlib.sha256()
    for path, src in sorted(live.items()):
        h.update(f"{path}\0{src}\n".encode())
    return h.hexdigest()[:16]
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
        if h != (applied or "").split("+")[0] and not versions.quarantined(path, h):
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
    #: Requests that already ran on the old code: "abort" them, or keep them
    #: and "recompute" their KV with the new code (tokens already generated
    #: still came from the old code).
    inflight: str = "abort"
    #: Stop after finalize with generation still paused (status "prepared")
    #: and wait for `hot_reload_decide`: how data-parallel engines commit or
    #: roll back together.
    #: Module or class state (caches, registries, config objects, instances)
    #: to rebuild from the new source instead of keeping the live value, as
    #: "module.name" patterns, e.g. ["vllm.foo._CACHE", "vllm.foo.Bar.registry"].
    refresh_state: list[str] = dataclasses.field(default_factory=list)
    hold: bool = False
    #: A held reload not decided within this many seconds rolls back by itself
    #: (e.g. the API server died between the two phases).
    hold_timeout: float = 120.0
    #: Shapes of the eager rehearsal forwards: {"tokens": n} (prefill) or
    #: {"reqs": r, "context": c} (decode over c tokens of context). None: the
    #: engine picks a small and a full-budget prefill and the live decode batch.
    rehearse_shapes: list[dict] | None = None
    #: Before committing, time a decode step and keep its output; after
    #: finalize, compare the new code with it (report "verify"). Implied by
    #: max_slowdown and same_output. Not with data parallelism.
    verify: bool = False
    #: Roll back if the decode step got slower than this factor (e.g. 1.2).
    max_slowdown: float | None = None
    #: Roll back if the output of a fixed decode step changed by more than
    #: output_tol (max abs difference relative to the max abs value): for
    #: edits that must not change the numerics (refactors, optimizations).
    same_output: bool = False
    output_tol: float = 1e-3
    #: Collective watchdog in finalize (multi-rank engines): once a rank failed
    #: there, ranks still in it after watchdog_grace_s are taken as blocked in
    #: a collective; so is finalize running past watchdog_s. on_hang="exit"
    #: exits those workers (the engine then fails instead of hanging), "log"
    #: only logs every rank's state.
    watchdog_s: float = 300.0
    watchdog_grace_s: float = 10.0
    on_hang: str = "exit"
    #: After committing, the transaction stays revocable until this many model
    #: steps ran on the new code or probation_s seconds passed: a step that
    #: raises meanwhile rolls every process back instead of killing the engine
    #: (probation.py). 0: no probation.
    probation_steps: int = 100
    probation_s: float = 300.0
    #: When only a restart can apply the change (report "restart_required"):
    #: under the supervisor, restart the server on the code on disk.
    restart: bool = False
    #: A change to code compiled into the torch.compile graph: compile the
    #: model again in finalize (the service is paused for the compile time,
    #: tens of seconds); False rejects such changes (restart required).
    recompile: bool = True
    #: Compile such a change in a separate process first, while the server
    #: keeps serving the old code; then pause only to load it and capture the
    #: graphs (bgcompile.py). Engines on one GPU only; else compiled in place.
    background_compile: bool = True
    #: Set by the engine: the background compile's result (artifact paths).
    precompiled: dict | None = None
    background_timeout: float = 1800.0
    #: Test-only: fail a phase on purpose, e.g. "prepare:worker", "finalize";
    #: with fault_dp, only in the engine of that data-parallel rank. With data
    #: parallelism also "scan" (the engine misses the edit) and "decide" (the
    #: client never sends the decision).
    fault: str | None = None
    fault_dp: int | None = None

    @classmethod
    def from_dict(cls, d: dict | None) -> Options:
        d = dict(d or {})
        known = {f.name for f in dataclasses.fields(cls)}
        unknown = set(d) - known
        if unknown:
            raise ValueError(f"unknown hot_reload options: {sorted(unknown)}")
        opts = cls(**d)
        if opts.inflight not in ("abort", "recompute"):
            raise ValueError(f"inflight must be 'abort' or 'recompute': {opts.inflight!r}")
        if opts.on_hang not in ("exit", "log"):
            raise ValueError(f"on_hang must be 'exit' or 'log': {opts.on_hang!r}")
        opts.verify = opts.verify or opts.same_output or opts.max_slowdown is not None
        return opts


class Transaction:
    def __init__(self, txn_id: str, opts: Options, role: str):
        self.id = txn_id
        self.opts = opts
        self.role = role
        self.hashes: dict[str, str] = {}
        #: live_fingerprint of the changed modules before anything was patched
        self.live_fp: dict[str, str] | None = None
        self.staged: dict[str, Any] = {}
        self.patcher = Patcher(opts.refresh_state)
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
        #: {path: {"old": key, "new": key}} in the version store (versions.py)
        self.versions: dict = {}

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
            self.patcher = Patcher(self.opts.refresh_state)
        self.timings["prepare_s"] = time.perf_counter() - t
        self.effective = [r.module for r in reports if not r.is_noop]
        self._prepared = {
            "modules": self.hashes,
            "effective": self.effective,
            "reports": [r.to_dict() for r in reports if not r.is_noop],
            "init_changed": [q for r in reports for q in r.init_changed],
            "stale_state": [f"{r.module}.{q}" for r in reports for q in r.stale_state],
            "stale_closures": sorted({f"{r.module}:{q}" for r in reports
                                      for q in r.stale_closures}),
            "comm": [f"{r.module}.{c}" for r in reports for c in r.comm],
            "kernels_changed": [f"{r.module}.{q}" for r in reports
                                for q in r.kernels_changed],
            # the code live before this reload, and the version it brings
            "versions": {
                os.path.realpath(p): {"old": versions.live_key(p, _applied.get(p)),
                                      "new": self.hashes[n].split("+")[0]}
                for n, p in ((n, sys.modules[n].__file__) for n in self.effective)
            } if versions.STATE_DIR else {},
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
            paths = {n: sys.modules[n].__file__ for n in self.staged}
            self.versions = versions.commit_files(
                {p: versions.live_key(p, _applied.get(p)) for p in paths.values()},
                {p: self.staged[n].__hotswap_source__ for n, p in paths.items()})
        return {"reports": [r.to_dict() for r in self.reports if not r.is_noop],
                "versions": self.versions}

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
        if isinstance(e, RestartRequired):
            result["restart_required"] = True
    result["role"] = role
    result["pid"] = os.getpid()
    if phase in ("prepare", "commit", "abort", "finish"):
        result["code_id"] = code_id()
    if txn is not None and phase == "prepare" and result["ok"]:
        txn.live_fp = live_fingerprint(txn.hashes)
    elif txn is not None and phase == "abort" and txn.live_fp is not None:
        now = live_fingerprint(txn.hashes)
        result["not_restored"] = sorted(
            k for k in set(now) | set(txn.live_fp) if now.get(k) != txn.live_fp.get(k))
    if txn is not None:
        result["timings"] = dict(txn.timings)
        if phase in ("abort", "finish"):
            txn.roles.discard(role)
            if not txn.roles:
                TRANSACTIONS.pop(txn_id, None)
    return result
