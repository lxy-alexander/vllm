"""Supervisor decisions (no server): blame, the code to restart on, planned
restarts; the report's action level; live instances of a changed __init__."""

import argparse

from vllm_hotswap import engine, versions, worker_ops
from vllm_hotswap.supervisor import Supervisor, blame, overlay_before


def ev(event, txn, t, files=None):
    e = {"event": event, "txn": txn, "time": t}
    if files is not None:
        e["files"] = files
    return e


F = {"/a.py": {"old": "a0", "new": "a1"}}
G = {"/a.py": {"old": "a1", "new": "a2"}, "/b.py": {"old": None, "new": "b1"}}


def test_blame_unsettled_or_recent():
    settled = [ev("attempt", "t1", 0, F), ev("live", "t1", 1, F), ev("settled", "t1", 2)]
    assert blame(settled, 1000, 600) is None
    assert blame(settled, 100, 600)["txn"] == "t1"
    probation = settled[:2]
    assert blame(probation, 1000, 600)["txn"] == "t1"
    running = [ev("attempt", "t1", 0, F)]
    assert blame(running, 1000, 600)["txn"] == "t1"
    reverted = settled[:2] + [ev("rolled_back", "t1", 3)]
    assert blame(reverted, 10, 600) is None


def test_overlay_before_chains_versions():
    events = [ev("attempt", "t1", 0, F), ev("live", "t1", 1, F), ev("settled", "t1", 2),
              ev("attempt", "t2", 3, G), ev("live", "t2", 4, G)]
    assert overlay_before(events, {}, "t2") == {"/a.py": "a1"}
    assert overlay_before(events, {"/b.py": "b0"}, "t2") == {"/a.py": "a1"}
    assert overlay_before(events, {}, "t1") == {"/a.py": "a0"}


def test_planned_restart_keeps_only_quarantined_on_disk(tmp_path):
    bad, fixed = tmp_path / "bad.py", tmp_path / "fixed.py"
    bad.write_text("crash()\n")
    fixed.write_text("ok()\n")
    sup = Supervisor(argparse.Namespace(state_dir=str(tmp_path / "s")))
    sup.overlay = {str(bad): "good0", str(fixed): "good1"}
    sup.quarantine = {str(bad): versions.sha("crash()\n"),
                      str(fixed): versions.sha("crash_too()\n")}
    sup._planned()
    # bad.py still holds the version that crashed: keep running the good one;
    # fixed.py was edited since: run it from disk
    assert sup.overlay == {str(bad): "good0"}


def test_action_levels():
    def act(status, **phases):
        return engine._action({"status": status, "phases": phases})

    assert act("noop") == "none"
    assert act("rejected", prepare=[{"ok": False}]) == "none"
    assert act("rejected", prepare=[{"ok": False, "restart_required": True}]) == "restart"
    assert act("committed", commit=[{"ok": True}]) == "python"
    assert act("committed", commit=[{}], finalize=[{"recaptured": True}]) == "graphs"
    assert act("committed", commit=[{}], finalize=[{"recaptured": True,
                                                    "rebuilt": True}]) == "rebuild"


class _Held:
    def __init__(self):
        self.x = 1


class _Sub(_Held):
    pass


def test_live_instances():
    import gc

    held = _Sub()  # an instance of a subclass counts
    mod = _Held.__module__
    gc.freeze()  # vLLM freezes the heap after startup: still found
    try:
        assert worker_ops._live_instances(["_Held.__init__"], {mod}) == [f"{mod}._Held"]
        assert gc.get_freeze_count() > 0
    finally:
        gc.unfreeze()
    assert worker_ops._live_instances(["_Held.__init__"], {"other"}) == []
    assert worker_ops._live_instances(["_Gone.__init__"], {mod}) == []
    del held


def test_kv_layout_diff():
    old = {"l0": {"config": "A", "page_bytes": 1, "align": 1},
           "l1": {"config": "A", "page_bytes": 1, "align": 1}}
    assert worker_ops._kv_layout_diff(old, dict(old)) is None
    new = {k: {**v, "page_bytes": 2} for k, v in old.items()}
    assert worker_ops._kv_layout_diff(old, new) == "2 layers, e.g. l0: page_bytes 1 -> 2"
