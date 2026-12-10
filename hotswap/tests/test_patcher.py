"""CPU tests for in-place patching. Each test writes a module, imports it,
keeps references the way vLLM does, rewrites the file, and patches."""

import functools
import importlib
import sys
import textwrap
import uuid

import pytest

from vllm_hotswap.patcher import Patcher, PatchError, stage_module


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
