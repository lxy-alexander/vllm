"""Source versions, for restarting on the last good code (supervisor.py).

Active when VLLM_HOTSWAP_STATE_DIR is set (the supervisor sets it):

- every process keeps the source of each vllm module as it was imported, so
  the code a reload replaces is known even after the file was edited;
- each committed reload stores the old and new source of its files, content
  addressed, under <state dir>/src/, and the engine appends to the journal
  (VLLM_HOTSWAP_JOURNAL) when the new code goes live, when it passes
  probation ("settled") and when it is rolled back;
- VLLM_HOTSWAP_OVERLAY names {path: sha}: those files are imported from the
  store instead of from disk (the supervisor restarting on the code that was
  live before a reload that crashed the server);
- VLLM_HOTSWAP_QUARANTINE names {path: sha}: a file whose content on disk is
  that version is not reloaded (it crashed the server; edit it again first).

No vllm import here: sitecustomize loads this module at interpreter start.
"""

from __future__ import annotations

import hashlib
import json
import os
import time

STATE_DIR = os.environ.get("VLLM_HOTSWAP_STATE_DIR") or None
#: realpath -> source bytes as imported (only with a state dir).
SOURCES: dict[str, bytes] = {}


def _load_map(env: str) -> dict[str, str]:
    path = os.environ.get(env)
    if not path:
        return {}
    with open(path) as f:
        return json.load(f)


OVERLAY = _load_map("VLLM_HOTSWAP_OVERLAY")
QUARANTINE = _load_map("VLLM_HOTSWAP_QUARANTINE")


def sha(data: bytes | str) -> str:
    return hashlib.sha256(data.encode() if isinstance(data, str) else data).hexdigest()


def _store_path(key: str) -> str:
    return os.path.join(STATE_DIR, "src", key)


def store(data: bytes | str) -> str:
    """Save a source version; returns its key."""
    key = sha(data)
    path = _store_path(key)
    if not os.path.exists(path):
        os.makedirs(os.path.dirname(path), exist_ok=True)
        tmp = f"{path}.{os.getpid()}.tmp"
        with open(tmp, "wb") as f:
            f.write(data.encode() if isinstance(data, str) else data)
        os.replace(tmp, path)
    return key


def load(key: str) -> bytes:
    with open(_store_path(key), "rb") as f:
        return f.read()


def install(prefixes: tuple[str, ...] = ("vllm",)) -> None:
    """Import hook: capture sources (with a state dir) and serve overlaid
    files from the store. Idempotent."""
    if STATE_DIR is None and not OVERLAY:
        return
    from importlib.machinery import SourceFileLoader

    get_code = SourceFileLoader.get_code
    if getattr(get_code, "_hotswap_versions", False):
        return

    def versioned_get_code(self, fullname):
        path = os.path.realpath(self.get_filename(fullname))
        key = OVERLAY.get(path)
        if key is not None:
            data = load(key)
            code = compile(data, self.get_filename(fullname), "exec",
                           dont_inherit=True)
        else:
            code = get_code(self, fullname)
            data = None
        if STATE_DIR is not None and fullname.startswith(prefixes) and path not in SOURCES:
            if data is None:
                with open(path, "rb") as f:
                    data = f.read()
            SOURCES[path] = data
        return code

    versioned_get_code._hotswap_versions = True
    # keep any wrapper installed later (record_import_names) on top
    for attr in ("_hotswap",):
        if hasattr(get_code, attr):
            setattr(versioned_get_code, attr, getattr(get_code, attr))
    SourceFileLoader.get_code = versioned_get_code


def quarantined(path: str, key: str) -> bool:
    return QUARANTINE.get(os.path.realpath(path)) == key


def commit_files(old: dict[str, str | None], new: dict[str, str]) -> dict:
    """Store the sources a commit replaces and installs ({path: old key or
    None} from live_key, {path: new source}); returns {path: {old, new}}."""
    if STATE_DIR is None:
        return {}
    return {os.path.realpath(p): {"old": old.get(p), "new": store(src)}
            for p, src in new.items()}


def live_key(path: str, applied: str | None) -> str | None:
    """Key of the source live for `path` (stored if needed), None if unknown."""
    if STATE_DIR is None:
        return None
    path = os.path.realpath(path)
    if applied is not None:
        key = applied.split("+")[0]
        if os.path.exists(_store_path(key)):
            return key
    if path in OVERLAY:
        return OVERLAY[path]
    data = SOURCES.get(path)
    return None if data is None else store(data)


def journal(event: str, txn: str, **fields) -> None:
    path = os.environ.get("VLLM_HOTSWAP_JOURNAL")
    if not path:
        return
    line = json.dumps({"event": event, "txn": txn, "time": time.time(), **fields})
    with open(path, "a") as f:
        f.write(line + "\n")
