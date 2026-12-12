"""Triton kernels: edits are patched in place (1 GPU)."""

import importlib
import sys
import textwrap
import uuid

import pytest
import torch

from vllm_hotswap.patcher import Patcher, stage_module

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")

HELPER = """
import triton
import triton.language as tl

@triton.jit
def bump(x):
    return x + {v}
"""

KERNELS = """
import triton
import triton.language as tl
from {helper} import bump

@triton.jit
def add(x_ptr, n, BLOCK: tl.constexpr):
    o = tl.arange(0, BLOCK)
    m = o < n
    tl.store(x_ptr + o, tl.load(x_ptr + o, mask=m) + {v}, mask=m)

@triton.jit
def call_helper(x_ptr, n, BLOCK: tl.constexpr):
    o = tl.arange(0, BLOCK)
    m = o < n
    tl.store(x_ptr + o, bump(tl.load(x_ptr + o, mask=m)), mask=m)

@triton.autotune(configs=[triton.Config({{}}, num_warps=w) for w in (1, 2)], key=["n"],
                 restore_value=["x_ptr"])
@triton.heuristics({{"BLOCK": lambda args: 16}})
@triton.jit
def tuned(x_ptr, n, BLOCK: tl.constexpr):
    o = tl.arange(0, BLOCK)
    m = o < n
    tl.store(x_ptr + o, tl.load(x_ptr + o, mask=m) * {v}, mask=m)

def run(kernel, **kw):
    x = torch.ones(4, device="cuda")
    kernel[(1,)](x, 4, **kw)
    return x[0].item()
"""


@pytest.fixture
def mods(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(tmp_path))
    tag = uuid.uuid4().hex[:8]
    helper, kernels = f"hs_helper_{tag}", f"hs_kernels_{tag}"

    def write(name, src, v):
        (tmp_path / f"{name}.py").write_text(
            textwrap.dedent(src).format(v=v, helper=helper))

    write(helper, HELPER, 1)
    write(kernels, "import torch\n" + KERNELS, 2)
    importlib.invalidate_caches()
    h, k = importlib.import_module(helper), importlib.import_module(kernels)

    def rewrite(name, src, v):
        write(name, src if name == helper else "import torch\n" + KERNELS, v)
        p = Patcher()
        report = p.patch_module(sys.modules[name], stage_module(name))
        return p, report

    yield h, k, helper, kernels, rewrite
    sys.modules.pop(helper, None)
    sys.modules.pop(kernels, None)


def test_kernel_edit_applies_and_rolls_back(mods):
    _, k, _, kernels, rewrite = mods
    add, tuned = k.add, k.tuned  # references held elsewhere
    assert k.run(add, BLOCK=16) == 3 and k.run(tuned) == 2
    p, report = rewrite(kernels, None, 100)
    assert sorted(report.kernels_changed) == ["add", "tuned"]
    assert k.add is add and k.tuned is tuned
    assert k.run(add, BLOCK=16) == 101 and k.run(tuned) == 100
    p.rollback()
    assert k.run(add, BLOCK=16) == 3 and k.run(tuned) == 2


def test_unchanged_kernel_keeps_its_compiled_cache(mods):
    _, k, _, kernels, rewrite = mods
    k.run(k.add, BLOCK=16)
    caches = k.add.device_caches
    _, report = rewrite(kernels, None, 2)  # same source
    assert report.kernels_changed == [] and k.add.device_caches is caches


def test_callee_edit_recompiles_callers(mods):
    _, k, helper, _, rewrite = mods
    assert k.run(k.call_helper, BLOCK=16) == 2  # 1 + bump(1)
    p, report = rewrite(helper, HELPER, 50)
    assert report.kernels_changed == ["bump"]
    assert k.run(k.call_helper, BLOCK=16) == 51
    p.rollback()
    assert k.run(k.call_helper, BLOCK=16) == 2


def test_captured_graph_keeps_the_old_kernel_until_recaptured(mods):
    """Why a changed kernel forces a CUDA graph recapture."""
    _, k, _, kernels, rewrite = mods
    x = torch.ones(4, device="cuda")
    k.add[(1,)](x, 4, BLOCK=16)  # compile outside the capture
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        k.add[(1,)](x, 4, BLOCK=16)
    p, _ = rewrite(kernels, None, 100)  # p keeps the old binary alive
    assert k.run(k.add, BLOCK=16) == 101  # eager: new kernel
    x.fill_(1)
    g.replay()
    torch.cuda.synchronize()
    assert x[0].item() == 3  # the graph still runs the old kernel
    p.rollback()
