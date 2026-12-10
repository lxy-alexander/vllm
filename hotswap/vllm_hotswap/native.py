"""Versioned native (C++/CUDA) extensions.

A loaded ``.so`` cannot be unloaded and a torch.library namespace cannot be
redefined, so a changed source is built under a new name derived from its hash
and loaded next to the old one (MVCC-style). Callers resolve the current
version at call time through ``ops(name)``.

The C++ source registers into the namespace given by the ``HOTSWAP_NS`` macro::

    TORCH_LIBRARY(HOTSWAP_NS, m) { m.def("scale(Tensor x, float s) -> Tensor"); }

and a Python module declares it once at import time::

    native.load("demo", [os.path.join(HERE, "demo.cu")])
    def scale(x, s):
        return native.ops("demo").scale(x, s)

When a source changes, the hot reload re-stages the declaring module, which
builds and loads the new version during *prepare*; the switch to it happens
with the rest of the transaction and is undone on abort.
"""

from __future__ import annotations

import hashlib
import sys
from typing import Any

from . import txn as _txn

_REGISTRY: dict[str, dict[str, Any]] = {}


def sources_hash(sources: list[str], flags: list[str]) -> str:
    h = hashlib.sha256()
    for path in sources:
        with open(path, "rb") as f:
            h.update(f.read())
    h.update(repr(flags).encode())
    return h.hexdigest()


def load(name: str, sources: list[str], extra_cflags: list[str] | None = None,
         extra_cuda_cflags: list[str] | None = None) -> str:
    """Build (if needed) and load the version of `sources`; make it current."""
    import torch
    from torch.utils.cpp_extension import load as build

    flags = list(extra_cflags or []) + ["|"] + list(extra_cuda_cflags or [])
    digest = sources_hash(sources, flags)
    ns = f"{name}_{digest[:12]}"
    if not hasattr(torch.ops, ns) or not list(getattr(torch.ops, ns)):
        define = [f"-DHOTSWAP_NS={ns}"]
        build(
            name=ns,
            sources=sources,
            extra_cflags=define + list(extra_cflags or []),
            extra_cuda_cflags=define + list(extra_cuda_cflags or []),
            is_python_module=False,
            verbose=False,
        )
    owner = sys._getframe(1).f_globals.get("__name__")
    prev = _REGISTRY.get(name)
    _REGISTRY[name] = {"ns": ns, "sources": list(sources), "flags": flags,
                       "hash": digest, "owner": owner}
    if prev is not None and prev["ns"] != ns:
        _txn.on_abort(lambda: _REGISTRY.__setitem__(name, prev))
    return ns


def ops(name: str) -> Any:
    import torch

    return getattr(torch.ops, _REGISTRY[name]["ns"])


def versions() -> dict[str, str]:
    return {name: e["ns"] for name, e in _REGISTRY.items()}


def changed_owners() -> dict[str, str]:
    """Modules that declared an extension whose sources changed since."""
    out = {}
    for entry in _REGISTRY.values():
        try:
            digest = sources_hash(entry["sources"], entry["flags"])
        except OSError:
            continue
        if digest != entry["hash"] and entry["owner"] in sys.modules:
            out[entry["owner"]] = digest
    return out
