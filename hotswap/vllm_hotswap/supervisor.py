"""Restart the server on the last good code when a reload crashed it.

usage: python -m vllm_hotswap.supervisor [options] -- vllm serve MODEL ...

Runs the command (its own process group) with VLLM_HOTSWAP_STATE_DIR set, so
every process records source versions and the engine journals each reload
(versions.py). When the server exits abnormally (or, with --health-url, stops
answering), the supervisor looks at that run's journal: the last reload that
went live and was not rolled back is blamed if it was still on probation or
went live less than --window seconds before the crash. The server is then
restarted with every file it ran imported from the version store as it was
before that reload (VLLM_HOTSWAP_OVERLAY), the blamed version quarantined (not
reloaded again until the file is edited), and the crash recorded in
<state dir>/crashes.jsonl. A crash with nothing to blame restarts the server on
the same code. A reload with restart=True whose change only a restart can
apply (report "restart_required") journals "restart" and stops the server: the
supervisor starts it again on the files on disk (not a crash). More than --max-restarts crashes within --window: give up.

To stop the server, signal the supervisor (SIGTERM / Ctrl-C): any exit of the
server it did not ask for counts as a crash (vllm serve exits with code 0 once
its engine died). The files on disk are never touched: they keep your edit.
"""

from __future__ import annotations

import argparse
import json
import os
import signal
import subprocess
import sys
import time
import urllib.request

from . import versions

BOOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "boot")


def log(msg: str) -> None:
    print(f"[hotswap supervisor] {msg}", file=sys.stderr, flush=True)


def read_journal(path: str) -> list[dict]:
    try:
        with open(path) as f:
            return [json.loads(line) for line in f if line.strip()]
    except FileNotFoundError:
        return []


def blame(events: list[dict], crash_time: float, window: float) -> dict | None:
    """The reload to blame for a crash, or None: one that was running ("attempt"
    without an outcome), on probation, or live for less than `window` s."""
    reverted = {e["txn"] for e in events if e["event"] == "rolled_back"}
    settled = {e["txn"] for e in events if e["event"] == "settled"}
    for e in reversed(events):
        if e["event"] not in ("attempt", "live") or e["txn"] in reverted:
            continue
        # (reading backwards, a reload that went live shows its "live" first)
        if e["event"] == "attempt" or e["txn"] not in settled \
                or crash_time - e["time"] < window:
            return e
        return None
    return None


def overlay_before(events: list[dict], base: dict[str, str], txn: str) -> dict:
    """{path: key} of the code live just before reload `txn` went live."""
    live = dict(base)
    reverted = {e["txn"] for e in events if e["event"] == "rolled_back"}
    for e in events:
        if e["event"] not in ("attempt", "live") or e["txn"] in reverted:
            continue
        if e["txn"] == txn:
            for path, v in e["files"].items():
                if v.get("old"):
                    live[path] = v["old"]
                else:
                    live.pop(path, None)  # unknown: the file on disk
            return live
        if e["event"] == "live":
            live.update({p: v["new"] for p, v in e["files"].items()})
    return live


def healthy(url: str) -> bool:
    try:
        with urllib.request.urlopen(url, timeout=5) as r:
            return r.status == 200
    except Exception:
        return False


class Supervisor:
    def __init__(self, args: argparse.Namespace) -> None:
        self.args = args
        self.dir = os.path.abspath(args.state_dir)
        os.makedirs(self.dir, exist_ok=True)
        self.overlay: dict[str, str] = {}
        self.quarantine: dict[str, str] = {}
        self.crashes: list[float] = []
        self.child: subprocess.Popen | None = None
        self.stopping = False

    def _env(self, run: int) -> dict:
        env = dict(os.environ)
        env["VLLM_HOTSWAP_STATE_DIR"] = self.dir
        env["VLLM_HOTSWAP_SUPERVISED"] = "1"
        env["VLLM_HOTSWAP_JOURNAL"] = os.path.join(self.dir, f"journal-{run}.jsonl")
        env["PYTHONPATH"] = os.pathsep.join(
            [BOOT] + [p for p in env.get("PYTHONPATH", "").split(os.pathsep) if p])
        for name, data in (("OVERLAY", self.overlay), ("QUARANTINE", self.quarantine)):
            env.pop(f"VLLM_HOTSWAP_{name}", None)
            if data:
                path = os.path.join(self.dir, f"{name.lower()}-{run}.json")
                with open(path, "w") as f:
                    json.dump(data, f, indent=1)
                env[f"VLLM_HOTSWAP_{name}"] = path
        return env

    def _stop_child(self, sig: int = signal.SIGTERM, grace: float = 30.0) -> None:
        child = self.child
        if child is None or child.poll() is not None:
            return
        try:
            os.killpg(child.pid, sig)
            child.wait(grace)
        except subprocess.TimeoutExpired:
            os.killpg(child.pid, signal.SIGKILL)
            child.wait()
        except ProcessLookupError:
            pass

    def _wait(self) -> tuple[int, str]:
        """Wait for the child to exit or (with --health-url) to stop answering
        for --health-timeout seconds once it answered."""
        a = self.args
        up_since, down_since = None, None
        while True:
            code = self.child.poll()
            if code is not None:
                return code, f"exited with code {code}"
            if a.health_url:
                now = time.monotonic()
                if healthy(a.health_url):
                    up_since, down_since = up_since or now, None
                elif up_since is not None:
                    down_since = down_since or now
                    if now - down_since > a.health_timeout:
                        self._stop_child(signal.SIGKILL)
                        return -9, f"no answer at {a.health_url} for {a.health_timeout} s"
            time.sleep(1.0)

    def run(self) -> int:
        a = self.args
        signal.signal(signal.SIGTERM, self._on_signal)
        signal.signal(signal.SIGINT, self._on_signal)
        run = 0
        while True:
            run += 1
            env = self._env(run)
            log(f"run {run}: {' '.join(a.command)}"
                + (f" (overlay: {len(self.overlay)} files)" if self.overlay else ""))
            self.child = subprocess.Popen(a.command, env=env, start_new_session=True)
            code, why = self._wait()
            if self.stopping:
                return 0
            events = read_journal(env["VLLM_HOTSWAP_JOURNAL"])
            if events and events[-1]["event"] == "restart":
                self._stop_child()
                self._planned()
                log(f"run {run}: restart asked by hot reload {events[-1]['txn']}")
                continue
            # any exit the supervisor did not ask for is a crash: vllm serve
            # exits with 0 once its engine died
            now = time.time()
            self._stop_child()  # whatever is left of its process group
            culprit = blame(events, now, a.window)
            record = {"time": now, "run": run, "why": why, "blamed": None}
            if culprit is not None:
                self.overlay = overlay_before(events, self.overlay, culprit["txn"])
                self.quarantine.update({p: v["new"] for p, v in culprit["files"].items()})
                record["blamed"] = {"txn": culprit["txn"], "files": sorted(culprit["files"])}
                log(f"the server {why}, {now - culprit['time']:.0f} s after hot reload "
                    f"{culprit['txn']} went live: restarting on the code from before it "
                    f"({', '.join(sorted(culprit['files']))}); that version stays "
                    "quarantined until the file is edited again")
            else:
                log(f"the server {why}; no recent hot reload to blame: restarting")
            with open(os.path.join(self.dir, "crashes.jsonl"), "a") as f:
                f.write(json.dumps(record) + "\n")
            self.crashes = [t for t in self.crashes if now - t < a.window] + [now]
            if len(self.crashes) > a.max_restarts:
                log(f"{len(self.crashes)} crashes within {a.window} s: giving up")
                return code or 1

    def _planned(self) -> None:
        """A restart asked for: run the files on disk, except a quarantined
        version still there (it crashed the server)."""
        keep = {}
        for path, key in self.overlay.items():
            try:
                with open(path, "rb") as f:
                    disk = versions.sha(f.read())
            except OSError:
                continue
            if self.quarantine.get(path) == disk:
                keep[path] = key
        self.overlay = keep

    def _on_signal(self, signum, frame) -> None:
        self.stopping = True
        self._stop_child(signum)


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--state-dir", default=os.path.expanduser("~/.cache/vllm_hotswap"))
    p.add_argument("--window", type=float, default=600.0,
                   help="a crash this long after a reload went live blames it")
    p.add_argument("--max-restarts", type=int, default=5)
    p.add_argument("--health-url", default=None,
                   help="e.g. http://127.0.0.1:8000/health: restart when it stops "
                        "answering (a hang)")
    p.add_argument("--health-timeout", type=float, default=60.0)
    p.add_argument("command", nargs=argparse.REMAINDER)
    args = p.parse_args(argv)
    if args.command[:1] == ["--"]:
        args.command = args.command[1:]
    if not args.command:
        p.error("no command to run")
    return Supervisor(args).run()


if __name__ == "__main__":
    sys.exit(main())
