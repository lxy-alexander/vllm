"""Native extension versioning (needs a GPU and nvcc)."""

import os
import sys

import pytest
import torch

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs GPU")
HERE = os.path.dirname(os.path.abspath(__file__))
CU = os.path.join(HERE, "native_demo", "demo.cu")


def _txn(opts):
    from vllm_hotswap import txn

    t = txn.Transaction("t", txn.Options.from_dict(opts), "test")
    t.prepare()
    return t


def test_versioned_native_swap_and_abort():
    sys.path.insert(0, os.path.join(HERE, "native_demo"))
    import hs_native_demo as demo
    from vllm_hotswap import native

    x = torch.ones(4, device="cuda")
    held = demo.scale  # a reference taken before the swap
    assert held(x, 2.0).tolist() == [2.0] * 4
    v1 = native.versions()["hs_demo"]
    src = open(CU).read()
    try:
        open(CU, "w").write(src.replace("x[i] * s", "x[i] * s + 1.0f"))
        t = _txn({"modules": ["hs_native_demo"]})
        assert "hs_native_demo" in t.hashes
        t.commit()
        v2 = native.versions()["hs_demo"]
        assert v2 != v1
        assert held(x, 2.0).tolist() == [3.0] * 4
        # MVCC: the old version is still loaded and callable.
        assert getattr(torch.ops, v1).scale(x, 2.0).tolist() == [2.0] * 4
        t.abort()
        assert native.versions()["hs_demo"] == v1
        assert held(x, 2.0).tolist() == [2.0] * 4
    finally:
        open(CU, "w").write(src)
