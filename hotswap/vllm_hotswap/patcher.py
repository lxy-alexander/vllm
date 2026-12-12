"""In-place code patching: the Erlang idea applied to Python objects.

A changed module is executed again into a throwaway namespace (staging). Its
functions and classes are then diffed against the live ones, and the live
objects are patched *in place*: a function gets the new ``__code__``, a class
gets new methods. Object identity never changes, so everything that holds a
reference -- instances, ``from x import y`` copies in other modules, op
registries, bound methods cached in ``CustomOp._forward_method``, torch.library
registrations -- runs the new code without being touched.

State is never replaced: module-level objects that are not functions, classes or
immutable constants (dicts, caches, loggers, tensors, ...) keep their live value.

Every mutation is recorded in an undo log, so a transaction can be rolled back
exactly.
"""

from __future__ import annotations

import builtins
import collections
import contextlib
import dataclasses
import enum
import fnmatch
import functools
import hashlib
import os
import re
import sys
import types
from collections.abc import Callable, Iterator
from typing import Any

SIMPLE_TYPES = (int, float, complex, str, bytes, bool, type(None), range)
_SKIP_MODULE_NAMES = {
    "__name__",
    "__file__",
    "__cached__",
    "__builtins__",
    "__spec__",
    "__loader__",
    "__package__",
    "__path__",
}
_SKIP_CLASS_NAMES = {
    "__dict__",
    "__weakref__",
    "__module__",
    "__qualname__",
    "__static_attributes__",
    "__firstlineno__",
    "__slots__",
    "__abstractmethods__",
    "_abc_impl",
    "__parameters__",
    "__orig_bases__",
}
_MISSING = object()


class PatchError(Exception):
    """The change cannot be applied in place (e.g. an Enum lost a member)."""


class RestartRequired(PatchError):
    """The change is valid but only a restart can apply it (the KV cache
    layout changed, live objects were built by a changed __init__)."""


def is_simple(value: Any) -> bool:
    if isinstance(value, SIMPLE_TYPES):
        return True
    if isinstance(value, tuple | frozenset):
        return all(is_simple(v) for v in value)
    return False


def is_plain_data(value: Any) -> bool:
    if isinstance(value, dict):
        return all(is_plain_data(k) and is_plain_data(v) for k, v in value.items())
    if isinstance(value, list | set | tuple | frozenset):
        return all(is_plain_data(v) for v in value)
    return is_simple(value)


def code_fingerprint(code: types.CodeType) -> tuple:
    """Semantic identity of a code object: ignores line numbers, so moving a
    function down a file does not count as a change."""
    consts = tuple(
        code_fingerprint(c) if isinstance(c, types.CodeType) else (type(c), c)
        for c in code.co_consts
    )
    return (
        code.co_code,
        consts,
        code.co_names,
        code.co_varnames,
        code.co_freevars,
        code.co_cellvars,
        code.co_argcount,
        code.co_posonlyargcount,
        code.co_kwonlyargcount,
        code.co_flags,
        getattr(code, "co_exceptiontable", b""),
    )


_COLLECTIVE_PARTS = ("all_reduce", "all_gather", "reduce_scatter", "broadcast",
                     "all_to_all", "all2all", "barrier", "tensor_dict")
_COLLECTIVE_NAMES = {"send", "recv", "isend", "irecv", "gather", "scatter",
                     "dispatch", "combine", "allreduce", "allgather"}
_RANK_PARTS = ("rank", "is_first_", "is_last_", "is_driver")


def _names(code: types.CodeType) -> list[str]:
    out = list(code.co_names)
    for c in code.co_consts:
        if isinstance(c, types.CodeType):
            out += _names(c)
    return out


def collective_refs(code: types.CodeType) -> collections.Counter:
    """Names a code object (and its nested code) uses that look like a
    collective: a static over-approximation of the communication it does."""
    return collections.Counter(
        n for n in _names(code)
        if n in _COLLECTIVE_NAMES or any(p in n for p in _COLLECTIVE_PARTS))


def comm_change(qual: str, old: types.CodeType, new: types.CodeType) -> list[str]:
    """How an edit changes a function's communication, statically: collective
    names added or removed, and collectives next to rank-dependent names (a
    branch on the rank may make the ranks issue different collectives)."""
    a, b = collective_refs(old), collective_refs(new)
    out = []
    if a != b:
        diff = [f"+{n}" for n in sorted(b - a)] + [f"-{n}" for n in sorted(a - b)]
        out.append(f"{qual}: collectives changed ({' '.join(diff)})")
    if b:
        ranks = sorted({n for n in _names(new) if any(p in n for p in _RANK_PARTS)})
        if ranks:
            out.append(f"{qual}: collectives ({', '.join(sorted(b))}) next to "
                       f"rank-dependent names ({', '.join(ranks)})")
    return out


def _code_digest(code: types.CodeType) -> bytes:
    """Content hash of a code object. Not marshal.dumps: its output depends on
    reference counts, so the same code object hashes differently over time."""
    h = hashlib.sha256(code.co_code)
    h.update(repr((code.co_qualname, code.co_names, code.co_varnames,
                   code.co_freevars, code.co_cellvars, code.co_firstlineno,
                   code.co_linetable)).encode())
    for c in code.co_consts:
        h.update(_code_digest(c) if isinstance(c, types.CodeType) else repr(c).encode())
    return h.digest()


#: Module globals that are not the module's code: ours, and what torch.compile
#: (Dynamo) installs in the globals of the code it compiles.
_NOT_CODE = ("__hotswap_", "__builtins_dict___", "__compiled_fn", "__resume_at",
             "__import_")


def live_fingerprint(modules: Iterator[str]) -> dict[str, str]:
    """Per top-level name, a hash of the code objects (and Triton kernel
    sources) its functions and classes run right now: what a rollback must
    restore."""
    out: dict[str, str] = {}
    seen: set[int] = set()
    h = hashlib.sha256()

    def visit(qual: str, obj: Any, depth: int = 0) -> None:
        if id(obj) in seen or depth > 4:
            return
        seen.add(id(obj))
        if isinstance(obj, (staticmethod, classmethod)):
            obj = obj.__func__
        if isinstance(obj, property):
            for f in (obj.fget, obj.fset, obj.fdel):
                if f is not None:
                    visit(qual, f, depth + 1)
        elif isinstance(obj, types.FunctionType):
            h.update(f"{qual}\0".encode() + _code_digest(obj.__code__))
        elif isinstance(obj, functools.partial):
            visit(qual, obj.func, depth + 1)
            h.update(repr((obj.args, sorted(obj.keywords))).encode())
        elif isinstance(obj, type):
            for k, v in sorted(obj.__dict__.items()):
                visit(f"{qual}.{k}", v, depth + 1)
        elif _is_triton(obj):
            h.update(f"{qual}\0{getattr(obj, 'src', '')}".encode())
            if hasattr(obj, "fn"):
                visit(qual, obj.fn, depth + 1)
        elif hasattr(obj, "__wrapped__"):
            visit(qual, obj.__wrapped__, depth + 1)

    for name in sorted(modules):
        mod = sys.modules.get(name)
        for k, v in sorted(vars(mod).items()) if mod else ():
            if getattr(v, "__module__", name) == name and not k.startswith(_NOT_CODE):
                h = hashlib.sha256()
                visit(f"{name}.{k}", v)
                out[f"{name}.{k}"] = h.hexdigest()[:16]
    return out


def source_hash(source: str | bytes) -> str:
    if isinstance(source, str):
        source = source.encode()
    return hashlib.sha256(source).hexdigest()


# ---------------------------------------------------------------------------
# Staging
# ---------------------------------------------------------------------------

#: Context managers entered while a new module body executes in staging.
#: Each neutralizes one import-time side effect that would fail or duplicate
#: when a module is executed a second time. Extensible by users.
STAGING_GUARDS: list[Callable[[], contextlib.AbstractContextManager]] = []


def staging_guard(fn):
    STAGING_GUARDS.append(fn)
    return fn


@staging_guard
@contextlib.contextmanager
def _guard_custom_op_registry():
    """``@CustomOp.register("rms_norm")`` asserts the name is new. Give the
    staged module empty registries; the live ones keep the live classes, which
    are patched in place."""
    mod = sys.modules.get("vllm.model_executor.custom_op")
    if mod is None:
        yield
        return
    saved = (mod.op_registry, mod.op_registry_oot)
    mod.op_registry, mod.op_registry_oot = {}, {}
    try:
        yield
    finally:
        mod.op_registry, mod.op_registry_oot = saved


def _noop_decorator_factory(*args, **kwargs):
    if len(args) >= 2 and callable(args[1]):
        return args[1]

    def deco(fn):
        return fn

    return deco


#: Ops a staged module defined (they did not exist before): later versions
#: of that module register their kernels again. Their libraries are kept
#: alive here (an op lives as long as its Library object).
_STAGED_OPS: set[str] = set()
_STAGED_LIBS: list[Any] = []


def _op_exists(qualname: str) -> bool:
    import torch

    ns, name = qualname.split("::", 1)
    try:
        return hasattr(getattr(torch.ops, ns), name.split(".")[0])
    except Exception:
        return False


@staging_guard
@contextlib.contextmanager
def _guard_torch_library():
    """Defining the same torch.library op twice raises. An op that exists
    keeps its registration (its Python impl is a module function that gets
    patched in place); an op the staged module adds is registered, and
    staged again its kernels are registered again."""
    try:
        import torch.library as tl
    except Exception:
        yield
        return
    define0, impl0, fake0, custom_op0, register_fake0 = (
        tl.Library.define, tl.Library.impl, tl.Library._register_fake, tl.custom_op,
        tl.register_fake)

    def qual(lib: Any, name: str) -> str:
        name = name.split("(")[0].strip()
        return name if "::" in name else f"{lib.ns}::{name.split('.')[0]}"

    def define(self, schema, *a, **k):
        if _op_exists(q := qual(self, schema)):
            return schema.split("(")[0]
        out = define0(self, schema, *a, **k)
        _STAGED_OPS.add(q)
        _STAGED_LIBS.append(self)
        return out

    def staged_only(real):
        def register(self, op_name, *a, **k):
            if isinstance(op_name, str) and qual(self, op_name) in _STAGED_OPS:
                return real(self, op_name, *a, **k)
        return register

    def custom_op(name, fn=None, /, **k):
        if isinstance(name, str) and not _op_exists(name):
            _STAGED_OPS.add(name)
            return custom_op0(name, fn, **k)
        return _noop_decorator_factory(name, fn, **k)

    def register_fake(op, fn=None, /, **k):
        if isinstance(op, str) and op in _STAGED_OPS:
            return register_fake0(op, fn, **k)
        return _noop_decorator_factory(op, fn, **k)

    patches: list[tuple[Any, str, Any]] = [
        (tl.Library, "define", define),
        (tl.Library, "impl", staged_only(impl0)),
        (tl.Library, "_register_fake", staged_only(fake0)),
        (tl, "custom_op", custom_op),
        (tl, "register_fake", register_fake),
        (tl, "register_kernel", _noop_decorator_factory),
        (tl, "register_autograd", lambda *a, **k: None),
    ]
    saved = [(obj, name, getattr(obj, name)) for obj, name, _ in patches]
    for obj, name, value in patches:
        setattr(obj, name, value)
    try:
        yield
    finally:
        for obj, name, value in saved:
            setattr(obj, name, value)


def defined_names(code: types.CodeType) -> frozenset[str]:
    """Names a module's source binds at top level (def, class, import, =)."""
    import dis

    return frozenset(i.argval for i in dis.get_instructions(code)
                     if i.opname in ("STORE_NAME", "STORE_GLOBAL"))


#: module name -> names its top-level code used, recorded at import time.
IMPORT_NAMES: dict[str, frozenset[str]] = {}


def record_import_names(prefixes: tuple[str, ...]) -> None:
    """Remember the top-level names of every module under `prefixes` as it is
    imported, so that later the names its old source bound are known."""
    from importlib.machinery import SourceFileLoader

    get_code = SourceFileLoader.get_code
    if getattr(get_code, "_hotswap", False):
        get_code._hotswap.update(prefixes)
        return
    wanted = set(prefixes)

    def recording_get_code(self, fullname):
        code = get_code(self, fullname)
        if code is not None and fullname.startswith(tuple(wanted)):
            IMPORT_NAMES[fullname] = frozenset(code.co_names)
        return code

    recording_get_code._hotswap = wanted
    SourceFileLoader.get_code = recording_get_code


def old_defined_names(mod: types.ModuleType) -> frozenset[str] | None:
    """Top-level names of the source the live module was built from: from the
    last reload, or recorded at import; None when unknown."""
    known = mod.__dict__.get("__hotswap_defined__")
    return known if known is not None else IMPORT_NAMES.get(mod.__name__)


def stage_module(name: str, source: str | None = None) -> types.ModuleType:
    """Execute the current source of live module `name` into a new module
    object that is *not* installed in sys.modules."""
    live = sys.modules[name]
    path = live.__file__
    if source is None:
        with open(path, encoding="utf-8") as f:
            source = f.read()
    code = compile(source, path, "exec", dont_inherit=True)
    staged = types.ModuleType(name, live.__doc__)
    for attr in ("__file__", "__package__", "__spec__", "__loader__", "__path__"):
        if hasattr(live, attr):
            setattr(staged, attr, getattr(live, attr))
    staged.__builtins__ = builtins
    staged.__hotswap_source_hash__ = source_hash(source)
    staged.__hotswap_source__ = source
    staged.__hotswap_identifiers__ = frozenset(re.findall(r"[A-Za-z_]\w*", source))
    staged.__hotswap_defined__ = defined_names(code)
    with contextlib.ExitStack() as stack:
        for guard in STAGING_GUARDS:
            stack.enter_context(guard())
        exec(code, staged.__dict__)
    return staged


# ---------------------------------------------------------------------------
# Patching
# ---------------------------------------------------------------------------


@dataclasses.dataclass
class ModuleReport:
    module: str
    changed: list[str] = dataclasses.field(default_factory=list)
    added: list[str] = dataclasses.field(default_factory=list)
    rebound: list[str] = dataclasses.field(default_factory=list)
    replaced: list[str] = dataclasses.field(default_factory=list)
    kept_state: list[str] = dataclasses.field(default_factory=list)
    #: State replaced by the new source's value (Options.refresh_state).
    refreshed: list[str] = dataclasses.field(default_factory=list)
    #: Kept state whose plain-data initial value changed in the source: the
    #: edit does not take effect until a restart.
    stale_state: list[str] = dataclasses.field(default_factory=list)
    #: Triton kernels whose code changed (their callers' caches are reset too).
    kernels_changed: list[str] = dataclasses.field(default_factory=list)
    init_changed: list[str] = dataclasses.field(default_factory=list)
    #: Names deleted from the source, deleted from the live module / class too.
    #: Deleted functions still referenced elsewhere raise when called.
    removed: list[str] = dataclasses.field(default_factory=list)
    #: Functions created at runtime from changed nested code (closures,
    #: lambdas returned by factories) that now run the new code ...
    closures_patched: list[str] = dataclasses.field(default_factory=list)
    #: ... and those that cannot (inner function deleted, or its captured
    #: variables changed): they keep the old code until a restart.
    stale_closures: list[str] = dataclasses.field(default_factory=list)
    #: Static communication impact of the changed functions (comm_change).
    comm: list[str] = dataclasses.field(default_factory=list)

    @property
    def is_noop(self) -> bool:
        return not (self.changed or self.added or self.rebound or self.replaced
                    or self.removed or self.refreshed)

    def to_dict(self) -> dict:
        return dataclasses.asdict(self)


class Patcher:
    """Applies staged modules onto live ones and records how to undo it."""

    def __init__(self, refresh_state: list[str] | None = None) -> None:
        #: "module.name" patterns of state to take from the new source instead
        #: of keeping (Options.refresh_state).
        self.refresh_state = list(refresh_state or [])
        self._undo: list[Callable[[], None]] = []
        # id(staged object) -> live object, for remapping references.
        self._map: dict[int, Any] = {}
        # Keep staged objects alive so their ids stay unique.
        self._keepalive: list[Any] = []
        self._report: ModuleReport | None = None
        self._live_globals: dict | None = None
        self.patched_classes: list[type] = []

    # -- undo -------------------------------------------------------------
    def rollback(self) -> None:
        while self._undo:
            self._undo.pop()()

    def _set(self, obj: Any, name: str, value: Any) -> None:
        old = getattr(obj, name, _MISSING) if not isinstance(obj, dict) else obj.get(
            name, _MISSING
        )
        if isinstance(obj, dict):
            obj[name] = value

            def undo(obj=obj, name=name, old=old):
                if old is _MISSING:
                    obj.pop(name, None)
                else:
                    obj[name] = old
        else:
            # Class attributes must be read from __dict__ to undo exactly.
            if isinstance(obj, type):
                old = obj.__dict__.get(name, _MISSING)
            setattr(obj, name, value)

            def undo(obj=obj, name=name, old=old):
                if old is _MISSING:
                    with contextlib.suppress(AttributeError):
                        delattr(obj, name)
                else:
                    setattr(obj, name, old)

        self._undo.append(undo)

    def _remove(self, owner: Any, name: str, qual: str) -> None:
        """Delete a name the new source no longer defines (undoable). A deleted
        function keeps its identity for whoever still holds it, but calling it
        raises instead of silently running the removed code."""
        d = owner if isinstance(owner, dict) else owner.__dict__
        old = d[name]
        fn = old.__func__ if isinstance(old, staticmethod | classmethod) else old
        # only a function defined right here: an imported one belongs elsewhere
        if (isinstance(fn, types.FunctionType) and not fn.__code__.co_freevars
                and f"{fn.__module__}.{fn.__qualname__}" == qual):
            self._set(fn, "__code__", _tombstone(qual, fn.__code__))
        if isinstance(owner, dict):
            del owner[name]
        else:
            delattr(owner, name)

        def undo(owner=owner, name=name, old=old):
            if isinstance(owner, dict):
                owner[name] = old
            else:
                setattr(owner, name, old)

        self._undo.append(undo)
        self._report.removed.append(qual)

    def _set_cell(self, cell: types.CellType, value: Any) -> None:
        try:
            old = cell.cell_contents
        except ValueError:
            old = _MISSING
        cell.cell_contents = value

        def undo(cell=cell, old=old):
            if old is _MISSING:
                del cell.cell_contents
            else:
                cell.cell_contents = old

        self._undo.append(undo)

    # -- remap -------------------------------------------------------------
    def remap(self, value: Any) -> Any:
        mapped = self._map.get(id(value), _MISSING)
        if mapped is not _MISSING:
            return mapped
        if type(value) is tuple:
            return tuple(self.remap(v) for v in value)
        if type(value) is list:
            return [self.remap(v) for v in value]
        if type(value) is dict:
            return {k: self.remap(v) for k, v in value.items()}
        if isinstance(value, types.FunctionType) and value.__globals__ is not None:
            staged_globals = self._staged_globals
            if staged_globals is not None and value.__globals__ is staged_globals:
                return self.rehome(value)
        return value

    _staged_globals: dict | None = None

    def rehome(self, fn: types.FunctionType, owner: type | None = None):
        """Rebuild a staged function so its globals are the live module's."""
        assert self._live_globals is not None
        cells = []
        for name, cell in zip(fn.__code__.co_freevars, fn.__closure__ or ()):
            if name == "__class__" and owner is not None:
                cells.append(types.CellType(owner))
                continue
            try:
                cells.append(types.CellType(self.remap(cell.cell_contents)))
            except ValueError:
                cells.append(types.CellType())
        new = types.FunctionType(
            fn.__code__,
            self._live_globals,
            fn.__name__,
            self.remap(fn.__defaults__),
            tuple(cells) if cells else None,
        )
        new.__kwdefaults__ = self.remap(fn.__kwdefaults__)
        new.__qualname__ = fn.__qualname__
        new.__doc__ = fn.__doc__
        new.__module__ = fn.__module__
        new.__dict__.update({k: self.remap(v) for k, v in fn.__dict__.items()})
        with contextlib.suppress(AttributeError, TypeError):
            new.__annotations__ = fn.__annotations__
        self._map[id(fn)] = new
        self._keepalive.append(fn)
        return new

    # -- functions ----------------------------------------------------------
    def patch_function(
        self, live: types.FunctionType, new: types.FunctionType, owner: type | None
    ) -> bool:
        """Give `live` the code of `new`. False if impossible in place (the
        caller then replaces the attribute with a rehomed copy)."""
        if live is new:
            return True
        self._map[id(new)] = live
        self._keepalive.append(new)
        lc, nc = live.__code__, new.__code__
        if lc.co_freevars != nc.co_freevars:
            return False
        changed = code_fingerprint(lc) != code_fingerprint(nc)
        if lc is not nc:
            self._set(live, "__code__", nc)
        new_defaults = self.remap(new.__defaults__)
        if live.__defaults__ != new_defaults or changed:
            self._set(live, "__defaults__", new_defaults)
        new_kw = self.remap(new.__kwdefaults__)
        if live.__kwdefaults__ != new_kw:
            self._set(live, "__kwdefaults__", new_kw)
        # Closures: decorator wrappers keep the real function in a cell.
        for name, lcell, ncell in zip(
            nc.co_freevars, live.__closure__ or (), new.__closure__ or ()
        ):
            if name == "__class__":
                continue  # zero-arg super(): keep pointing at the live class
            try:
                lv, nv = lcell.cell_contents, ncell.cell_contents
            except ValueError:
                continue
            if lv is nv:
                continue
            mapped = self._map.get(id(nv), _MISSING)
            if mapped is not _MISSING:
                if mapped is not lv:
                    self._set_cell(lcell, mapped)
            elif isinstance(lv, types.FunctionType) and isinstance(
                nv, types.FunctionType
            ):
                if not self.patch_function(lv, nv, owner):
                    self._set_cell(lcell, self.rehome(nv, owner))
            elif isinstance(lv, type) and isinstance(nv, type):
                if lv.__qualname__ == nv.__qualname__ and lv.__module__ == nv.__module__:
                    self.patch_class(lv, nv)
            elif is_simple(lv) and is_simple(nv) and lv != nv:
                self._set_cell(lcell, nv)
        if changed and self._report is not None:
            self._report.changed.append(nc.co_qualname)
            self._report.comm += comm_change(nc.co_qualname, lc, nc)
            if nc.co_name == "__init__":
                self._report.init_changed.append(nc.co_qualname)
        return True

    # -- class attributes ----------------------------------------------------
    def _patch_attr(self, owner: type, name: str, live: Any, new: Any) -> None:
        report = self._report
        assert report is not None
        qual = f"{owner.__qualname__}.{name}"
        if isinstance(live, types.FunctionType) and isinstance(new, types.FunctionType):
            if not self.patch_function(live, new, owner):
                self._set(owner, name, self.rehome(new, owner))
                report.replaced.append(qual)
            return
        if type(live) is type(new) and isinstance(new, staticmethod | classmethod):
            lf, nf = live.__func__, new.__func__
            if isinstance(lf, types.FunctionType) and isinstance(nf, types.FunctionType):
                if not self.patch_function(lf, nf, owner):
                    self._set(owner, name, type(new)(self.rehome(nf, owner)))
                    report.replaced.append(qual)
                return
        if type(live) is type(new) and isinstance(new, property):
            parts = {}
            in_place = True
            for part in ("fget", "fset", "fdel"):
                lf, nf = getattr(live, part), getattr(new, part)
                if lf is None and nf is None:
                    parts[part] = None
                elif isinstance(lf, types.FunctionType) and isinstance(
                    nf, types.FunctionType
                ) and self.patch_function(lf, nf, owner):
                    parts[part] = lf
                else:
                    in_place = False
                    parts[part] = (
                        self.rehome(nf, owner) if isinstance(nf, types.FunctionType) else nf
                    )
            if not in_place:
                self._set(owner, name, property(**parts, doc=new.__doc__))
                report.replaced.append(qual)
            return
        if type(live) is type(new) and isinstance(new, functools.cached_property):
            if self.patch_function(live.func, new.func, owner):
                return
        if isinstance(live, type) and isinstance(new, type):
            if new.__qualname__.startswith(owner.__qualname__ + "."):
                self.patch_class(live, new)
                return
        mapped = self.remap(new)
        if mapped is live:
            return
        if is_simple(live) and is_simple(new):
            if live != new:
                self._set(owner, name, new)
                report.changed.append(qual)
            return
        if isinstance(new, types.FunctionType | staticmethod | classmethod | property):
            # Kind changed (e.g. method -> staticmethod): replace.
            self._set(owner, name, self._rehome_any(new, owner))
            report.replaced.append(qual)
            return
        if self._patch_object(qual, live, new):
            return
        # Anything else on a class is state (registries, caches): keep it.
        self._keep_state(qual, live, new, owner, name)

    # -- callable objects built by decorators ---------------------------------
    def _patch_object(self, qual: str, live: Any, new: Any) -> bool:
        """Triton kernels (with autotune/heuristics), lru_cache and partial
        objects: patched in place, keeping identity. False if not one."""
        report = self._report
        if (isinstance(live, functools._lru_cache_wrapper)
                and isinstance(new, types.FunctionType)
                and isinstance(live.__wrapped__, types.FunctionType)
                and live.__wrapped__.__qualname__ == new.__qualname__):
            # wrapped while running (vllm.envs caches its __getattr__ once the
            # engine is up): keep the wrapper and its cache unless the code
            # changed, or every lookup after the reload goes uncached
            n = len(report.changed)
            if not self.patch_function(live.__wrapped__, new, None):
                raise PatchError(f"{qual}: cached function changed its closure")
            if len(report.changed) > n:
                live.cache_clear()
            self._map[id(new)] = live
            return True
        if type(live) is not type(new):
            return False
        if _is_triton(live):
            if self._patch_triton(live, new):
                report.changed.append(qual)
                report.kernels_changed.append(qual)
            return True
        if isinstance(live, functools._lru_cache_wrapper):
            lw, nw = live.__wrapped__, new.__wrapped__
            if not isinstance(lw, types.FunctionType) or not isinstance(
                nw, types.FunctionType
            ):
                return False
            n = len(report.changed)
            if not self.patch_function(lw, nw, None):
                raise PatchError(f"{qual}: cached function changed its closure")
            if len(report.changed) > n:
                live.cache_clear()  # results of the old code
            self._map[id(new)] = live
            return True
        if isinstance(live, functools.partial):
            state = (self.remap(new.func), self.remap(new.args),
                     self.remap(new.keywords), self.remap(vars(new)))
            old = (live.func, live.args, live.keywords, dict(vars(live)))
            if state[0] is not old[0] or state[1:] != old[1:]:
                live.__setstate__(state)
                self._undo.append(lambda: live.__setstate__(old))
                report.changed.append(qual)
            self._map[id(new)] = live
            return True
        return False

    def _replace_state(self, obj: Any, state: dict) -> None:
        old = dict(vars(obj))
        self._keepalive.append(old)  # e.g. compiled kernels a CUDA graph uses
        vars(obj).clear()
        vars(obj).update(state)

        def undo(obj=obj, old=old):
            vars(obj).clear()
            vars(obj).update(old)

        self._undo.append(undo)

    def _patch_triton(self, live: Any, new: Any) -> bool:
        from triton.runtime.jit import JITCallable

        self._map[id(new)] = live
        if isinstance(live, JITCallable):
            if _object_sig(live, new) == _object_sig(new, live):
                self._map[id(new.fn)] = live.fn
                return False
            state = {k: self.remap(v) for k, v in vars(new).items()}
            state["fn"] = self.rehome(new.fn)
            state["__globals__"] = self._live_globals
            if "device_caches" in state:  # bound to `new`'s create_binder
                state["device_caches"] = type(state["device_caches"])(live.create_binder)
            self._replace_state(live, state)
            self._invalidate_kernel_callers(live)
            return True
        inner = getattr(live, "fn", None)
        if inner is None or type(inner) is not type(new.fn) or not _is_triton(inner):
            raise PatchError(f"unsupported Triton wrapper {type(live).__name__}")
        changed = self._patch_triton(inner, new.fn)
        if not changed and _object_sig(live, new) == _object_sig(new, live):
            return False
        # Autotune configs, heuristics...; a fresh autotune cache.
        state = {k: self.remap(v) for k, v in vars(new).items()}
        state["fn"] = inner
        self._replace_state(live, state)
        return True

    def _invalidate_kernel_callers(self, changed: Any) -> None:
        """Kernels inline the kernels they call and cache that in their hash
        and compiled binaries: reset every caller, transitively."""
        kernels = _all_kernels()
        dirty = {id(changed)}
        grew = True
        while grew:
            grew = False
            for k in kernels:
                if id(k) in dirty or k.__dict__.get("hash") is None and not k.__dict__.get(
                    "device_caches"
                ):
                    continue
                if any(id(v) in dirty for v in _referenced(k)):
                    for name, value in (("hash", None), ("used_global_vals", {})):
                        self._set(k.__dict__, name, value)
                    if "device_caches" in k.__dict__:
                        self._keepalive.append(k.device_caches)
                        self._set(k.__dict__, "device_caches",
                                  type(k.device_caches)(k.create_binder))
                    dirty.add(id(k))
                    grew = True

    def _keep_state(self, qual: str, live: Any, new: Any, owner: Any, name: str) -> None:
        report = self._report
        full = f"{report.module}.{qual}"
        if any(full == p or fnmatch.fnmatch(full, p) for p in self.refresh_state):
            # Asked for: take the value the new source builds (a fresh cache,
            # registry, config object), as a restart would.
            self._set(owner, name, self._rehome_any(new, None))
            report.refreshed.append(qual)
            return
        report.kept_state.append(qual)
        # A non-empty literal table (not a cache that starts empty) that was
        # edited: report it rather than silently keep the old value.
        if new and type(live) is type(new) and is_plain_data(new) and live != new:
            report.stale_state.append(qual)

    def _rehome_any(self, value: Any, owner: type | None) -> Any:
        if isinstance(value, types.FunctionType):
            return self.rehome(value, owner)
        if isinstance(value, staticmethod | classmethod):
            f = value.__func__
            if isinstance(f, types.FunctionType):
                return type(value)(self.rehome(f, owner))
        if isinstance(value, property):
            def fix(f):
                return self.rehome(f, owner) if isinstance(f, types.FunctionType) else f

            return property(fix(value.fget), fix(value.fset), fix(value.fdel), value.__doc__)
        return self.remap(value)

    # -- classes -------------------------------------------------------------
    def _map_class_tree(self, live: type, new: type) -> None:
        self._map[id(new)] = live
        self._keepalive.append(new)
        for name, nv in new.__dict__.items():
            if isinstance(nv, type) and nv.__qualname__.startswith(new.__qualname__ + "."):
                lv = live.__dict__.get(name)
                if isinstance(lv, type):
                    self._map_class_tree(lv, nv)

    def patch_class(self, live: type, new: type) -> None:
        if live is new:
            return
        self._map_class_tree(live, new)
        if issubclass(live, enum.Enum):
            lm = {k: v.value for k, v in live.__members__.items()}
            nm = {k: v.value for k, v in new.__members__.items()}
            if lm != nm:
                raise PatchError(
                    f"Enum {live.__qualname__} members changed: live objects hold "
                    "members of the old Enum; this needs a restart"
                )
        if live.__dict__.get("__slots__") != new.__dict__.get("__slots__"):
            raise PatchError(f"{live.__qualname__}.__slots__ changed (layout change)")
        new_bases = tuple(self.remap(b) for b in new.__bases__)
        if new_bases != live.__bases__:
            try:
                self._set(live, "__bases__", new_bases)
            except TypeError as e:
                raise PatchError(f"cannot change bases of {live.__qualname__}: {e}") from e
            self._report.changed.append(f"{live.__qualname__}.__bases__")
        self.patched_classes.append(live)
        for name, nv in list(new.__dict__.items()):
            if name in _SKIP_CLASS_NAMES:
                continue
            lv = live.__dict__.get(name, _MISSING)
            if lv is _MISSING:
                if name in ("__annotations__", "__dataclass_fields__", "__match_args__"):
                    continue
                self._set(live, name, self._rehome_any(nv, live))
                self._report.added.append(f"{live.__qualname__}.{name}")
                continue
            if name == "__doc__":
                continue
            if name in ("__annotations__", "__dataclass_fields__", "__dataclass_params__",
                        "__match_args__", "__hash__", "__eq__") and not isinstance(
                nv, types.FunctionType
            ):
                continue
            self._patch_attr(live, name, lv, nv)
        # Members deleted from the class body.
        prefix = live.__qualname__ + "."
        for name, lv in list(live.__dict__.items()):
            if name in new.__dict__ or name in _SKIP_CLASS_NAMES or (
                    name.startswith("__") and name.endswith("__")):
                continue
            fn = lv.__func__ if isinstance(lv, staticmethod | classmethod) else lv
            fn = fn.fget if isinstance(fn, property) else fn
            if isinstance(fn, types.FunctionType | type) and getattr(
                    fn, "__qualname__", "").startswith(prefix):
                self._remove(live, name, f"{live.__module__}.{prefix}{name}")

    # -- modules -------------------------------------------------------------
    def patch_module(self, live: types.ModuleType, staged: types.ModuleType) -> ModuleReport:
        name = live.__name__
        report = ModuleReport(name)
        self._report = report
        self._live_globals = live.__dict__
        self._staged_globals = staged.__dict__
        self._keepalive.append(staged)
        ld, sd = live.__dict__, staged.__dict__

        def defined_here(obj: Any) -> bool:
            return getattr(obj, "__module__", None) == name and (
                isinstance(obj, types.FunctionType | type)
            )

        old_nested = _nested_codes(v for v in ld.values() if defined_here(v))

        # Pass 1: map staged definitions onto live ones, so references between
        # them (defaults, closures, bases, class attrs) resolve to live objects.
        for key, nv in sd.items():
            lv = ld.get(key, _MISSING)
            if lv is _MISSING or not defined_here(nv):
                continue
            if isinstance(nv, type) and isinstance(lv, type):
                self._map_class_tree(lv, nv)
            elif isinstance(nv, types.FunctionType) and isinstance(lv, types.FunctionType):
                self._map[id(nv)] = lv
                self._keepalive.append(nv)

        # Pass 2: apply.
        for key, nv in sd.items():
            if key in _SKIP_MODULE_NAMES or key.startswith("__hotswap_"):
                continue
            lv = ld.get(key, _MISSING)
            if lv is nv:
                continue
            if lv is _MISSING:
                if isinstance(nv, type) and defined_here(nv):
                    self._adopt_new_class(nv)
                    value = nv
                else:
                    value = self._rehome_any(nv, None)
                self._set(ld, key, value)
                report.added.append(key)
                continue
            if defined_here(nv):
                if isinstance(nv, type) and isinstance(lv, type):
                    self.patch_class(lv, nv)
                elif isinstance(nv, types.FunctionType) and isinstance(
                    lv, types.FunctionType
                ):
                    if not self.patch_function(lv, nv, None):
                        self._set(ld, key, self.rehome(nv))
                        report.replaced.append(key)
                elif not (isinstance(nv, types.FunctionType)
                          and self._patch_object(key, lv, nv)):
                    self._set(ld, key, self._rehome_any(nv, None))
                    report.replaced.append(key)
                continue
            if key == "__doc__":
                continue
            if is_simple(lv) and is_simple(nv):
                if lv != nv:
                    self._set(ld, key, nv)
                    report.rebound.append(key)
                continue
            if isinstance(nv, types.ModuleType | type | types.FunctionType |
                          types.BuiltinFunctionType) or callable(nv) and not hasattr(
                nv, "__dict__"
            ):
                # Imported from elsewhere and the import changed.
                if self.remap(nv) is not lv:
                    self._set(ld, key, self.remap(nv))
                    report.rebound.append(key)
                continue
            if self._patch_object(key, lv, nv):
                continue
            # Module-level state (dicts, caches, loggers, instances): keep live.
            self._keep_state(key, lv, nv, ld, key)
        # Names the old source bound at top level and the new one does not.
        # Names set at runtime by other code (or generated in loops) are not
        # in the old source's bindings and stay; so does a name the new source
        # still mentions (e.g. a global its functions assign later).
        # Without a record of the old source (a module imported before the
        # plugin loaded), only functions and classes provably defined at top
        # level of this file are deleted.
        old = old_defined_names(live)
        idents = sd.get("__hotswap_identifiers__", frozenset())
        path = getattr(live, "__file__", None)
        for key in sorted(set(ld) - set(sd)):
            if key in idents or (key.startswith("__") and key.endswith("__")):
                continue
            if old is not None and key in old or old is None and _defined_in(
                    ld[key], name, key, path):
                self._remove(ld, key, f"{name}.{key}")
        if "__hotswap_defined__" in sd:
            self._set(ld, "__hotswap_defined__", sd["__hotswap_defined__"])
        self._patch_closures(old_nested, _nested_codes(
            v for v in sd.values() if defined_here(v)), getattr(live, "__file__", None))
        self._report = None
        return report

    def _patch_closures(self, old: dict, new: dict, path: str | None) -> None:
        """Functions made at runtime by the module's code (a factory's inner
        function or lambda stored somewhere) hold the old nested code object:
        give them the new one when it is unambiguous."""
        digest = lambda codes: sorted(_code_digest(c) for c in codes)  # noqa: E731
        changed = {q for q, codes in old.items() if digest(codes) != digest(new.get(q, []))}
        if not changed or path is None:
            return
        past = _PAST_NESTED.setdefault(path, {})
        for q in changed:
            for c in old[q]:
                past[id(c)] = c
        codes = [c for c in past.values() if c.co_qualname in changed]
        for c in codes:  # kept below only while a function still runs it
            del past[id(c)]
        for f in functions_of(codes):
            code = f.__code__
            if code.co_filename != path or code.co_qualname not in changed:
                continue
            cands = new.get(code.co_qualname, [])
            if any(_code_digest(c) == _code_digest(code) for c in cands):
                continue  # already made from the new code
            past[id(code)] = code  # (a rollback gives it back to f)
            # same captured variables and parameters (defaults belong to the
            # function object, made when the factory ran)
            fits = [c for c in cands if _same_interface(c, code)]
            if len(fits) == 1:
                self._set(f, "__code__", fits[0])
                self._report.closures_patched.append(code.co_qualname)
            else:
                self._report.stale_closures.append(code.co_qualname)

    def _adopt_new_class(self, cls: type) -> None:
        """A class that only exists in the new code: point its methods at the
        live module globals and its bases at live classes."""
        self._map[id(cls)] = cls
        new_bases = tuple(self.remap(b) for b in cls.__bases__)
        if new_bases != cls.__bases__:
            cls.__bases__ = new_bases
        for name, value in list(cls.__dict__.items()):
            if name in _SKIP_CLASS_NAMES:
                continue
            if isinstance(value, types.FunctionType | staticmethod | classmethod | property):
                setattr(cls, name, self._rehome_any(value, cls))
            elif isinstance(value, type) and value.__qualname__.startswith(
                cls.__qualname__ + "."
            ):
                self._adopt_new_class(value)


def _same_interface(a: types.CodeType, b: types.CodeType) -> bool:
    n = a.co_argcount + a.co_kwonlyargcount
    return (a.co_freevars == b.co_freevars and a.co_argcount == b.co_argcount
            and a.co_posonlyargcount == b.co_posonlyargcount
            and a.co_kwonlyargcount == b.co_kwonlyargcount
            and a.co_varnames[:n] == b.co_varnames[:n]
            and a.co_flags & 0x0C == b.co_flags & 0x0C)  # *args, **kwargs


def _nested_codes(objs: Iterator[Any]) -> dict[str, list[types.CodeType]]:
    """co_qualname -> code objects of the functions nested inside these
    functions and classes (closures, lambdas, inner defs)."""
    out: dict[str, list[types.CodeType]] = {}
    seen: set[int] = set()

    def walk_code(code: types.CodeType) -> None:
        for c in code.co_consts:
            if isinstance(c, types.CodeType):
                if "<locals>" in c.co_qualname:
                    out.setdefault(c.co_qualname, []).append(c)
                walk_code(c)

    def walk(obj: Any) -> None:
        if id(obj) in seen:
            return
        seen.add(id(obj))
        if isinstance(obj, staticmethod | classmethod):
            obj = obj.__func__
        if isinstance(obj, property):
            for f in (obj.fget, obj.fset, obj.fdel):
                if f is not None:
                    walk(f)
        elif isinstance(obj, types.FunctionType):
            walk_code(obj.__code__)
        elif isinstance(obj, type):
            for v in list(vars(obj).values()):
                if not isinstance(v, type) or v.__qualname__.startswith(
                        obj.__qualname__ + "."):
                    walk(v)

    for o in objs:
        walk(o)
    return out


def _defined_in(obj: Any, module: str, key: str, path: str | None) -> bool:
    """`obj` comes from a top-level `def key` / `class key` in this file."""
    if getattr(obj, "__module__", None) != module or getattr(
            obj, "__qualname__", None) != key:
        return False
    if isinstance(obj, types.FunctionType):
        return obj.__code__.co_filename == path
    if isinstance(obj, type):
        return any(isinstance(v, types.FunctionType) and v.__code__.co_filename == path
                   for v in vars(obj).values())
    return False


def _tombstone(qual: str, code: types.CodeType) -> types.CodeType:
    msg = (f"{qual} was deleted from the source and hot-reloaded away, but "
           "something still calls it (restart to drop the stale reference)")
    ns: dict = {}
    exec(f"def removed(*args, **kwargs):\n    raise RuntimeError({msg!r})", ns)
    return ns["removed"].__code__.replace(co_name=code.co_name,
                                          co_qualname=code.co_qualname,
                                          co_filename=code.co_filename)


def _is_triton(obj: Any) -> bool:
    mod = type(obj).__dict__.get("__module__")
    return isinstance(mod, str) and mod.startswith("triton.") and hasattr(obj, "fn")


_NOT_IN_SIG = {"hash", "used_global_vals", "device_caches", "cache", "starting_line_number",
               "def_file_line_number", "def_file_col_number", "raw_src", "_hash_lock",
               "fn", "base_fn", "__globals__", "kernel", "signature", "params"}


_KERNEL_SIG = ("_src", "do_not_specialize", "do_not_specialize_on_alignment", "debug",
               "noinline", "launch_metadata", "pre_run_hooks")


def _object_sig(obj: Any, other: Any) -> dict:
    """What defines a Triton kernel/wrapper, minus caches and line numbers
    (and, for wrappers, attributes set lazily on one side only)."""
    from triton.runtime.jit import JITCallable

    def sig(v: Any) -> Any:
        if isinstance(v, types.FunctionType):
            return code_fingerprint(v.__code__)
        if isinstance(v, list | tuple):
            return [sig(x) for x in v]
        if is_plain_data(v):
            return v
        r = repr(v)
        return type(v).__name__ if " at 0x" in r else r

    d = vars(obj)
    keys = (_KERNEL_SIG if isinstance(obj, JITCallable)
            else (d.keys() & vars(other).keys()) - _NOT_IN_SIG)
    return {k: sig(d.get(k)) for k in keys}


def _all_kernels() -> list[Any]:
    """Triton JIT functions reachable from loaded modules."""
    from triton.runtime.jit import JITCallable

    out, seen = [], set()
    for mod in list(sys.modules.values()):
        for v in list(getattr(mod, "__dict__", {}).values()):
            while _is_triton(v) and not isinstance(v, JITCallable):
                v = v.fn
            if isinstance(v, JITCallable) and id(v) not in seen:
                seen.add(id(v))
                out.append(v)
    return out


def _referenced(kernel: Any) -> Iterator[Any]:
    """Globals a kernel's code names, including `module.attr` references."""
    names = kernel.fn.__code__.co_names
    g = kernel.__globals__
    for n in names:
        v = g.get(n, _MISSING)
        if v is _MISSING:
            continue
        yield v
        if isinstance(v, types.ModuleType):
            for a in names:
                if a in v.__dict__:
                    yield v.__dict__[a]


def all_objects() -> list[Any]:
    """Every object the GC tracks, including those vLLM froze after startup
    (gc.freeze hides them from gc.get_objects)."""
    import gc

    if not gc.get_freeze_count():
        return gc.get_objects()
    gc.unfreeze()
    gc.collect()
    objs = gc.get_objects()
    gc.freeze()
    return objs


#: path -> {id: code}: nested code objects of earlier versions of the file
#: still run by functions made at runtime (left stale).
_PAST_NESTED: dict[str, dict[int, types.CodeType]] = {}


def functions_of(codes: list[types.CodeType]) -> list[types.FunctionType]:
    """The function objects running these code objects (a C-level scan of
    the GC heap, frozen objects included)."""
    import gc

    if not codes:
        return []
    frozen = gc.get_freeze_count()
    if frozen:
        gc.unfreeze()
    try:
        refs = gc.get_referrers(*codes)
    finally:
        if frozen:
            gc.freeze()
    return [r for r in refs if type(r) is types.FunctionType]


def iter_instances(classes: set[type]) -> Iterator[Any]:
    for obj in all_objects():
        if type(obj) in classes:
            yield obj
