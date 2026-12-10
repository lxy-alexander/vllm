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
import contextlib
import dataclasses
import enum
import functools
import hashlib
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


def is_simple(value: Any) -> bool:
    if isinstance(value, SIMPLE_TYPES):
        return True
    if isinstance(value, tuple | frozenset):
        return all(is_simple(v) for v in value)
    return False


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


@staging_guard
@contextlib.contextmanager
def _guard_torch_library():
    """Defining the same torch.library op twice raises. Staged definitions
    are dropped: the live op keeps its registration, and its Python impl is a
    module function that gets patched in place."""
    try:
        import torch.library as tl
    except Exception:
        yield
        return
    patches: list[tuple[Any, str, Any]] = [
        (tl.Library, "define", lambda self, schema, *a, **k: schema.split("(")[0]),
        (tl.Library, "impl", lambda self, *a, **k: None),
        (tl.Library, "_register_fake", lambda self, *a, **k: None),
        (tl, "custom_op", _noop_decorator_factory),
        (tl, "register_fake", _noop_decorator_factory),
        (tl, "register_kernel", _noop_decorator_factory),
        (tl, "register_autograd", lambda *a, **k: None),
    ]
    tu = sys.modules.get("vllm.utils.torch_utils")
    if tu is not None and hasattr(tu, "direct_register_custom_op"):
        patches.append((tu, "direct_register_custom_op", lambda *a, **k: None))
    saved = [(obj, name, getattr(obj, name)) for obj, name, _ in patches]
    for obj, name, value in patches:
        setattr(obj, name, value)
    try:
        yield
    finally:
        for obj, name, value in saved:
            setattr(obj, name, value)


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
    init_changed: list[str] = dataclasses.field(default_factory=list)

    @property
    def is_noop(self) -> bool:
        return not (self.changed or self.added or self.rebound or self.replaced)

    def to_dict(self) -> dict:
        return dataclasses.asdict(self)


class Patcher:
    """Applies staged modules onto live ones and records how to undo it."""

    def __init__(self) -> None:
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
        # Anything else on a class is state (registries, caches): keep it.
        report.kept_state.append(qual)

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
            if key in _SKIP_MODULE_NAMES or key == "__hotswap_source_hash__":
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
                else:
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
            # Module-level state (dicts, caches, loggers, instances): keep live.
            report.kept_state.append(key)
        self._report = None
        return report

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


def iter_instances(classes: set[type]) -> Iterator[Any]:
    import gc

    for obj in gc.get_objects():
        if type(obj) in classes:
            yield obj
