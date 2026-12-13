"""CPU tests for in-place patching. Each test writes a module, imports it,
keeps references the way vLLM does, rewrites the file, and patches."""

import functools
import importlib
import os
import sys
import textwrap
import uuid

import pytest

from vllm_hotswap.patcher import Patcher, PatchError, record_import_names, stage_module

record_import_names(("hsmod_",))  # as the plugin does for "vllm"


@pytest.fixture
def mod(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(tmp_path))
    created = []

    def make(src: str):
        name = f"hsmod_{uuid.uuid4().hex[:8]}"
        path = tmp_path / f"{name}.py"
        path.write_text(textwrap.dedent(src))
        created.append(name)
        m = importlib.import_module(name)

        def rewrite(new_src: str):
            path.write_text(textwrap.dedent(new_src))
            st = path.stat()  # a later edit: the import-time bytecode is older
            os.utime(path, (st.st_atime, st.st_mtime + 5))
            p = Patcher()
            report = p.patch_module(m, stage_module(name))
            return p, report

        return m, rewrite

    yield make
    for n in created:
        sys.modules.pop(n, None)


def test_function_and_from_import_copy(mod):
    m, rewrite = mod("def f(x):\n    return x + 1\n")
    copied = m.f  # like `from m import f` elsewhere
    p, report = rewrite("def f(x):\n    return x + 100\n")
    assert copied(1) == 101 and m.f is copied
    assert report.changed == ["f"]
    p.rollback()
    assert copied(1) == 2


def test_method_instance_and_bound_method(mod):
    m, rewrite = mod(
        """
        class A:
            def __init__(self):
                self.k = 2
                self._fwd = self.fwd  # like CustomOp._forward_method
            def fwd(self, x):
                return x * self.k
        """
    )
    a = m.A()
    p, report = rewrite(
        """
        class A:
            def __init__(self):
                self.k = 2
                self._fwd = self.fwd
            def fwd(self, x):
                return x * self.k + self.extra()
            def extra(self):
                return 1000
        """
    )
    assert a.fwd(3) == 1006 and a._fwd(3) == 1006
    assert "A.extra" in report.added and report.init_changed == []
    p.rollback()
    assert a.fwd(3) == 6 and not hasattr(m.A, "extra")


def test_super_subclass_and_isinstance(mod):
    m, rewrite = mod(
        """
        class Base:
            def g(self):
                return 1
        class Sub(Base):
            def g(self):
                return super().g() + 1
        """
    )
    s = m.Sub()
    rewrite(
        """
        class Base:
            def g(self):
                return 10
        class Sub(Base):
            def g(self):
                return super().g() * 3
        """
    )
    assert s.g() == 30 and isinstance(s, m.Base)


def test_new_super_call_replaces_function(mod):
    m, rewrite = mod(
        """
        class Base:
            def g(self):
                return 1
        class Sub(Base):
            def g(self):
                return 5
        """
    )
    s = m.Sub()
    p, report = rewrite(
        """
        class Base:
            def g(self):
                return 1
        class Sub(Base):
            def g(self):
                return super().g() + 41
        """
    )
    assert s.g() == 42 and "Sub.g" in report.replaced
    p.rollback()
    assert s.g() == 5


def test_decorator_closure(mod):
    m, rewrite = mod(
        """
        import functools
        def deco(fn):
            @functools.wraps(fn)
            def wrapper(*a):
                return ("wrapped", fn(*a))
            return wrapper
        @deco
        def h(x):
            return x
        """
    )
    held = m.h
    rewrite(
        """
        import functools
        def deco(fn):
            @functools.wraps(fn)
            def wrapper(*a):
                return ("wrapped", fn(*a))
            return wrapper
        @deco
        def h(x):
            return -x
        """
    )
    assert held(5) == ("wrapped", -5)


def test_property_staticmethod_classmethod(mod):
    m, rewrite = mod(
        """
        class C:
            @property
            def p(self):
                return 1
            @staticmethod
            def s():
                return 1
            @classmethod
            def c(cls):
                return 1
        """
    )
    o = m.C()
    rewrite(
        """
        class C:
            @property
            def p(self):
                return 2
            @staticmethod
            def s():
                return 2
            @classmethod
            def c(cls):
                return 2
        """
    )
    assert (o.p, o.s(), m.C.c()) == (2, 2, 2)


def test_state_is_kept_constants_rebound(mod):
    m, rewrite = mod(
        """
        CACHE = {}
        LIMIT = 4
        def get():
            return LIMIT, len(CACHE)
        """
    )
    m.CACHE["a"] = 1
    _, report = rewrite(
        """
        CACHE = {}
        LIMIT = 8
        def get():
            return LIMIT, len(CACHE)
        """
    )
    assert m.get() == (8, 1)
    assert "CACHE" in report.kept_state and "LIMIT" in report.rebound


def test_edited_table_is_reported_stale(mod):
    m, rewrite = mod("CACHE = {}\nTABLE = {'a': 1}\nREG = {}\n")
    m.CACHE["x"] = 1
    _, report = rewrite("CACHE = {}\nTABLE = {'a': 2}\nREG = {}\n")
    assert m.TABLE == {"a": 1}  # kept, but reported
    assert report.stale_state == ["TABLE"]


def test_init_change_is_reported(mod):
    m, rewrite = mod(
        "class M:\n    def __init__(self):\n        self.a = 1\n"
    )
    _, report = rewrite(
        "class M:\n    def __init__(self):\n        self.a = 1\n        self.b = 2\n"
    )
    assert report.init_changed == ["M.__init__"]


def test_moving_code_is_not_a_semantic_change(mod):
    m, rewrite = mod("def f():\n    return 1\n")
    _, report = rewrite("\n\n\n# comment\ndef f():\n    return 1\n")
    assert report.changed == [] and m.f.__code__.co_firstlineno == 5


def test_enum_member_change_rejected(mod):
    m, rewrite = mod("import enum\nclass E(enum.Enum):\n    A = 1\n")
    with pytest.raises(PatchError):
        rewrite("import enum\nclass E(enum.Enum):\n    A = 1\n    B = 2\n")


def test_enum_method_change_ok(mod):
    m, rewrite = mod(
        "import enum\nclass E(enum.Enum):\n    A = 1\n    def f(self):\n        return 1\n"
    )
    member = m.E.A
    rewrite("import enum\nclass E(enum.Enum):\n    A = 1\n    def f(self):\n        return 2\n")
    assert member.f() == 2 and m.E.A is member


def test_new_function_uses_live_globals(mod):
    m, rewrite = mod("STATE = []\ndef f():\n    return 0\n")
    m.STATE.append(1)
    rewrite(
        "STATE = []\ndef helper():\n    return len(STATE)\ndef f():\n    return helper()\n"
    )
    assert m.f() == 1
    assert m.helper.__globals__ is m.__dict__


def test_new_class_subclassing_live_class(mod):
    m, rewrite = mod("class A:\n    def v(self):\n        return 1\n")
    rewrite(
        "class A:\n    def v(self):\n        return 1\n"
        "class B(A):\n    def v(self):\n        return super().v() + 1\n"
    )
    assert m.B.__bases__ == (m.A,) and m.B().v() == 2


def test_rollback_restores_everything(mod):
    m, rewrite = mod(
        "X = 1\nclass A:\n    def v(self):\n        return X\n"
    )
    a = m.A()
    p, _ = rewrite(
        "X = 2\nclass A:\n    def v(self):\n        return X * 10\n    def w(self):\n        return 0\n"
        "def newf():\n    return 0\n"
    )
    assert a.v() == 20
    p.rollback()
    assert a.v() == 1 and m.X == 1
    assert not hasattr(m.A, "w") and not hasattr(m, "newf")


def test_syntax_error_raises_before_patch(mod):
    m, rewrite = mod("def f():\n    return 1\n")
    with pytest.raises(SyntaxError):
        rewrite("def f(:\n")
    assert m.f() == 1


def test_custom_op_register_staging(mod):
    pytest.importorskip("vllm")
    from vllm.model_executor.custom_op import CustomOp, op_registry

    name = f"hs_test_op_{uuid.uuid4().hex[:6]}"
    src = f"""
        from vllm.model_executor.custom_op import CustomOp
        @CustomOp.register("{name}")
        class MyOp(CustomOp):
            def forward_native(self, x):
                return x + {{k}}
            def forward_cuda(self, x):
                return self.forward_native(x)
    """
    m, rewrite = mod(src.format(k=1))
    cls = m.MyOp
    rewrite(src.format(k=7))
    assert op_registry[name] is cls and cls.forward_native(None, 1) == 8
    del op_registry[name]


def test_new_torch_library_op_is_registered(mod):
    # a candidate that adds an op (vllm's direct_register_custom_op does
    # define + impl): staging must register it, and a later version of it
    # must replace its kernel; ops that already existed keep theirs
    torch = pytest.importorskip("torch")
    ns = f"hs_{uuid.uuid4().hex[:8]}"
    src = """
        import torch
        from torch.library import Library
        lib = Library("{ns}", "FRAGMENT")
        def add_k(x: torch.Tensor) -> torch.Tensor:
            return x + {k}
        lib.define("add_k(Tensor x) -> Tensor")
        lib.impl("add_k", add_k, "CPU")
        def f(x):
            return torch.ops.{ns}.add_k(x)
    """
    m, rewrite = mod("def f(x):\n    return x\n")
    rewrite(src.format(ns=ns, k=1))
    assert m.f(torch.zeros(1)).item() == 1
    rewrite(src.format(ns=ns, k=7))
    assert m.f(torch.zeros(1)).item() == 7
    # an op defined at import: staging leaves its registration alone
    ns2 = f"hs_{uuid.uuid4().hex[:8]}"
    m2, rewrite2 = mod(src.format(ns=ns2, k=1))
    rewrite2(src.format(ns=ns2, k=3))
    assert m2.f(torch.zeros(1)).item() == 3


def test_lru_cache_and_partial_are_patched(mod):
    m, rewrite = mod(
        "import functools\n@functools.lru_cache\ndef f(x):\n    return x + 1\n"
        "def g(x, y):\n    return x + y\nh = functools.partial(g, y=1)\n"
    )
    held_f, held_h = m.f, m.h
    assert (held_f(0), held_h(0)) == (1, 1)
    p, report = rewrite(
        "import functools\n@functools.lru_cache\ndef f(x):\n    return x + 100\n"
        "def g(x, y):\n    return x + y\nh = functools.partial(g, y=100)\n"
    )
    assert (held_f(0), held_h(0)) == (100, 100)  # cache cleared, identity kept
    assert "f" in report.changed and "h" in report.changed
    p.rollback()
    held_f.cache_clear()
    assert (held_f(0), held_h(0)) == (1, 1)


def test_function_cached_at_runtime_keeps_its_cache(mod):
    # vllm.envs: __getattr__ is wrapped in functools.cache after startup
    src = "def get(x):\n    return x + 1\n"
    m, rewrite = mod(src)
    m.get = functools.cache(m.get)
    wrapper = m.get
    assert wrapper(1) == 2
    _, report = rewrite(src)  # reloaded, same code: cache kept
    assert m.get is wrapper and wrapper.cache_info().currsize == 1
    _, report = rewrite("def get(x):\n    return x + 100\n")
    assert m.get is wrapper and wrapper(1) == 101  # new code, cache cleared


def test_live_fingerprint_tracks_running_code(mod):
    """The rollback check compares this before prepare and after abort."""
    from vllm_hotswap.patcher import live_fingerprint

    src = "class A:\n    def f(self):\n        return {v}\n\ndef g():\n    return {v}\n"
    m, rewrite = mod(src.format(v=1))
    before = live_fingerprint([m.__name__])
    p, _ = rewrite(src.format(v=2))
    now = live_fingerprint([m.__name__])
    assert {k for k in now if now[k] != before[k]} == {f"{m.__name__}.A", f"{m.__name__}.g"}
    p.rollback()
    assert live_fingerprint([m.__name__]) == before


def test_deleted_names_are_removed_and_restored(mod):
    m, rewrite = mod(
        """
        import os
        from os.path import join
        TABLE = {"a": 1}
        LIMIT = 3
        def helper():
            return 1
        def kept():
            return 2
        class A:
            def stay(self):
                return 1
            def gone(self):
                return 2
            @property
            def prop(self):
                return 3
            @staticmethod
            def st():
                return 4
        """
    )
    copied, gone, join = m.helper, m.A.gone, m.join
    p, report = rewrite(
        """
        def kept():
            return 2
        class A:
            def stay(self):
                return 1
        """
    )
    name = m.__name__
    assert sorted(report.removed) == sorted([
        f"{name}.A.gone", f"{name}.A.prop", f"{name}.A.st", f"{name}.LIMIT",
        f"{name}.TABLE", f"{name}.helper", f"{name}.join", f"{name}.os"])
    for attr in ("helper", "TABLE", "LIMIT", "os", "join"):
        assert not hasattr(m, attr)
    assert not hasattr(m.A, "gone") and not hasattr(m.A, "prop")
    with pytest.raises(RuntimeError, match="deleted from the source"):
        copied()  # a stale reference fails loudly
    assert join("a", "b") == "a/b"  # an imported function is left alone
    p.rollback()
    assert m.helper is copied and copied() == 1 and m.A.gone is gone
    assert m.A().prop == 3 and m.TABLE == {"a": 1} and m.LIMIT == 3


def test_name_still_mentioned_is_kept(mod):
    """A global that the module's own code assigns later is not deleted."""
    m, rewrite = mod("_CACHE = None\ndef get():\n    global _CACHE\n    _CACHE = 1\n    return _CACHE\n")
    m.get()
    _, report = rewrite("def get():\n    global _CACHE\n    _CACHE = 2\n    return _CACHE\n")
    assert report.removed == [] and m._CACHE == 1


def test_package_keeps_imported_submodules(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(tmp_path))
    pkg = f"hspkg_{uuid.uuid4().hex[:8]}"
    (tmp_path / pkg).mkdir()
    (tmp_path / pkg / "__init__.py").write_text("X = 1\n")
    (tmp_path / pkg / "sub.py").write_text("Y = 2\n")
    importlib.invalidate_caches()
    m = importlib.import_module(pkg)
    importlib.import_module(f"{pkg}.sub")
    (tmp_path / pkg / "__init__.py").write_text("X = 3\n")
    try:
        _, report = Patcher().patch_module(m, stage_module(pkg)), None
        assert m.sub.Y == 2 and m.X == 3
    finally:
        sys.modules.pop(f"{pkg}.sub", None)
        sys.modules.pop(pkg, None)


def test_runtime_closures_get_the_new_code(mod):
    """A factory's inner function, created before the edit and stored on an
    object (like `self._fn = make_fn()`), runs the new code afterwards."""
    m, rewrite = mod(
        """
        def make(k):
            def inner(x):
                return x + k
            return inner
        def make_other():
            def other():
                return 1
            return other
        class Holder:
            def __init__(self):
                self.fn = make(1)
                self.lam = (lambda: 10)
        """
    )
    h, other = m.Holder(), m.make_other()
    assert h.fn(1) == 2
    p, report = rewrite(
        """
        def make(k):
            def inner(x):
                return x * 100 + k
            return inner
        def make_other():
            def other(y=0):
                return 2
            return other
        class Holder:
            def __init__(self):
                self.fn = make(1)
                self.lam = (lambda: 20)
        """
    )
    assert h.fn(1) == 101 and h.lam() == 20
    assert sorted(set(report.closures_patched)) == [
        "Holder.__init__.<locals>.<lambda>", "make.<locals>.inner"]
    # a new parameter: its default was never made for the old function object
    assert report.stale_closures == ["make_other.<locals>.other"] and other() == 1
    p.rollback()
    assert h.fn(1) == 2 and h.lam() == 10


def test_closure_with_new_captures_is_reported(mod):
    m, rewrite = mod("def make(k):\n    def inner():\n        return 1\n    return inner\n")
    f = m.make(1)
    _, report = rewrite("def make(k):\n    def inner():\n        return k\n    return inner\n")
    assert report.stale_closures == ["make.<locals>.inner"] and f() == 1


def test_refresh_state_takes_the_new_value(tmp_path, monkeypatch, mod):
    m, _ = mod("_CACHE = {'old': 1}\nclass A:\n    registry = []\n")
    m._CACHE["filled"] = 2  # runtime state
    m.A.registry.append("x")
    path = sys.modules[m.__name__].__file__
    with open(path, "w") as f:
        f.write("_CACHE = {'new': 1}\nclass A:\n    registry = ['init']\n")
    p = Patcher(refresh_state=[f"{m.__name__}._CACHE", f"{m.__name__}.A.*"])
    report = p.patch_module(m, stage_module(m.__name__))
    assert m._CACHE == {"new": 1} and m.A.registry == ["init"]
    assert sorted(report.refreshed) == ["A.registry", "_CACHE"]
    p.rollback()
    assert m._CACHE == {"old": 1, "filled": 2} and m.A.registry == ["x"]


def test_comm_change_reports_collectives(mod):
    m, rewrite = mod(
        """
        def all_reduce(x):
            return x

        def get_rank():
            return 0

        def fwd(x):
            return all_reduce(x)

        def other(x):
            return x
        """)
    p, report = rewrite(
        """
        def all_reduce(x):
            return x

        def get_rank():
            return 0

        def fwd(x):
            if get_rank() == 1:
                x = all_reduce(x)
            return x

        def other(x):
            g = lambda y: y.all_gather(y)
            return x
        """)
    assert any("fwd: collectives" in c and "rank-dependent names (get_rank)" in c
               for c in report.comm), report.comm
    assert "other: collectives changed (+all_gather)" in report.comm, report.comm
    p.rollback()


def test_eager_forward_cannot_replace_module_tensors():
    """An eager rehearsal must leave the tensors compiled code and captured
    graphs were built on: RotaryEmbedding casts its fp32 cache on first use."""
    import torch

    from vllm_hotswap.worker_ops import module_tensors, restore_tensors

    class Rope(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.register_buffer("cache", torch.zeros(4), persistent=False)
            self.plain = torch.ones(2)

        def forward(self, x):
            self.cache = self.cache.to(x.dtype)
            self.plain = self.plain * 2
            return x

    model = torch.nn.Sequential(Rope())
    rope = model[0]
    cache, plain = rope.cache, rope.plain
    held = module_tensors(model)
    model(torch.zeros(1, dtype=torch.float16))
    assert rope.cache.dtype == torch.float16 and rope.plain is not plain
    restore_tensors(held)
    assert rope.cache is cache and rope._buffers["cache"] is cache
    assert rope.plain is plain
