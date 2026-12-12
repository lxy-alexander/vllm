"""Loaded at interpreter start in every process of a supervised server (the
supervisor puts this directory first on PYTHONPATH): installs the version
import hook before vllm is imported, then runs any other sitecustomize."""

import importlib.machinery
import importlib.util
import os
import sys

try:
    from vllm_hotswap import versions

    versions.install()
except Exception as e:  # never keep the server from starting
    print(f"vllm_hotswap: version hook not installed: {e!r}", file=sys.stderr)

_here = os.path.dirname(os.path.abspath(__file__))
_rest = [p for p in sys.path if os.path.abspath(p or ".") != _here]
_spec = importlib.machinery.PathFinder.find_spec("sitecustomize", _rest)
if _spec is not None and _spec.loader is not None:
    _mod = importlib.util.module_from_spec(_spec)
    _spec.loader.exec_module(_mod)
