"""Automatic mode bookkeeping (CPU only, the engine is faked)."""

import pytest

from vllm_hotswap import auto


class FakeCore:
    def __init__(self):
        self.calls = 0

    def hot_reload(self, opts):
        self.calls += 1
        return {"status": "noop"}


@pytest.fixture(autouse=True)
def fresh(monkeypatch):
    monkeypatch.setattr(auto, "_snapshot", {"/a.py": 1})
    monkeypatch.setattr(auto, "_error", None)
    monkeypatch.setattr(auto, "_transient", None)
    monkeypatch.setattr(auto, "_pending", None)


def test_lazily_imported_module_is_not_a_change(monkeypatch):
    core = FakeCore()
    monkeypatch.setattr(auto, "_scan", lambda: {"/a.py": 1, "/new.py": 5})
    assert auto._poll(core) is None and core.calls == 0
    monkeypatch.setattr(auto, "_scan", lambda: {"/a.py": 2, "/new.py": 5})
    auto._poll(core)
    assert core.calls == 1


def test_code_failure_latches_transient_does_not():
    auto.record({"txn": "t1", "status": "rolled_back",
                 "errors": [{"role": "worker0", "error": "RuntimeError: boom"}]})
    assert auto._error and "boom" in auto._error and auto._transient is None
    auto.record({"txn": "t2", "status": "committed"})
    assert auto._error is None
    auto.record({"txn": "t3", "status": "rolled_back",
                 "errors": [{"role": "executor", "error": "TimeoutError: rpc"}]})
    assert auto._error is None and "rpc" in auto._transient
    assert auto._snapshot is None  # the next request checks again
