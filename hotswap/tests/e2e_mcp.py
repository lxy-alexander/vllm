"""An agent's view: the MCP server over the trial runtime, eager, 1 GPU.

The source root (the directory holding the vllm package on PYTHONPATH) must
be a scratch git repository: accepted trials are committed to it. The agent
edits a git worktree of it.

Prints a JSON summary on the last line.
"""

import json
import os
import shutil
import signal
import subprocess
import sys
import tempfile

import vllm

ROOT = os.path.dirname(os.path.dirname(os.path.realpath(vllm.__file__)))
QWEN3 = "vllm/model_executor/models/qwen3.py"
FWD_OLD = "        return hidden_states\n\n    def compute_logits(\n"
MUL1 = "        hidden_states = hidden_states * 1\n"
PORT = int(os.environ.get("RSI_PORT", "8792"))


def git(*args, cwd=ROOT):
    return subprocess.run(["git", *args], cwd=cwd, check=True, text=True,
                          capture_output=True).stdout.strip()


class Mcp:
    def __init__(self, env):
        self.p = subprocess.Popen([sys.executable, "-m", "vllm_hotswap.mcp_server"],
                                  stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                  text=True, env=env)
        self.n = 0

    def rpc(self, method, params=None):
        self.n += 1
        self.p.stdin.write(json.dumps({"jsonrpc": "2.0", "id": self.n, "method": method,
                                       "params": params or {}}) + "\n")
        self.p.stdin.flush()
        return json.loads(self.p.stdout.readline())

    def tool(self, name, **args):
        res = self.rpc("tools/call", {"name": name, "arguments": args})["result"]
        text = res["content"][0]["text"]
        return res["isError"], (text if res["isError"] else json.loads(text))


def main():
    # it commits to and resets the repository: only a scratch copy
    if os.environ.get("HOTSWAP_SCRATCH_REPO") != ROOT:
        sys.exit(f"set HOTSWAP_SCRATCH_REPO={ROOT} if that is a scratch git copy")
    base = git("rev-parse", "HEAD")
    wt = tempfile.mkdtemp(prefix="rsi-wt-")
    os.rmdir(wt)
    git("worktree", "add", "-q", "--detach", wt, base)
    journal = os.path.join(os.environ.get("TMPDIR", "/tmp"), "rsi_mcp.jsonl")
    ev = {"repeats": 2, "workloads": [
        {"name": "decode", "num_prompts": 16, "input_len": 32, "output_len": 32}],
          "holdout": [{"name": "h", "num_prompts": 16, "input_len": [16, 256],
                       "output_len": [8, 32]}]}
    srv = subprocess.Popen(
        [sys.executable, "-m", "vllm_hotswap.rsi", "--model", "Qwen/Qwen3-0.6B",
         "--llm", json.dumps({"enforce_eager": True, "gpu_memory_utilization": 0.3,
                              "max_model_len": 2048}),
         "--eval", json.dumps(ev), "--port", str(PORT), "--journal", journal,
         "--commit"], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
        start_new_session=True)
    checks, out = {}, {}
    mcp = None
    try:
        for line in srv.stdout:
            if line.startswith("RSI_READY"):
                break
        else:
            raise RuntimeError("the server exited before it was ready")
        mcp = Mcp({**os.environ, "RSI_URL": f"http://127.0.0.1:{PORT}",
                   "RSI_WORKTREE": wt})
        init = mcp.rpc("initialize", {"protocolVersion": "2025-06-18",
                                      "capabilities": {}, "clientInfo": {"name": "t"}})
        checks["initialize"] = "trial" in init["result"]["instructions"]
        tools = {t["name"] for t in mcp.rpc("tools/list")["result"]["tools"]}
        checks["tools"] = tools == {"status", "profile", "preview", "trial", "accept",
                                    "rebaseline", "sync"}
        err, st = mcp.tool("status")
        checks["status"] = not err and st["commit"] == base

        err, prof = mcp.tool("profile")
        out["profile_wall_s"] = None if err else prof.get("wall_s")
        checks["profile"] = not err and bool(prof["workers"][0]["kernels"])

        err, msg = mcp.tool("trial")
        checks["no_changes"] = err and "no changes" in msg

        path = os.path.join(wt, QWEN3)
        src = open(path).read()
        open(path, "w").write(src.replace(FWD_OLD, MUL1 + FWD_OLD))
        open(os.path.join(wt, "NOTES.md"), "w").write("agent notes: not a candidate\n")
        err, pv = mcp.tool("preview")
        checks["preview"] = not err and pv["predicted_action"] == "python"
        err, tr = mcp.tool("trial", label="mul1")
        out["trial"] = tr
        checks["trial"] = not err and tr["verdict"] == "same" and tr["files"] == [QWEN3]

        err, acc = mcp.tool("accept", id=tr["id"])
        out["accept"] = acc
        checks["accept"] = (not err and acc["status"] == "accepted"
                            and acc["commit"] != base and git("rev-parse", "HEAD") == acc["commit"]
                            and MUL1 in open(os.path.join(ROOT, QWEN3)).read())

        # the worktree still sits on the old baseline: refused until sync
        git("checkout", "-q", "--detach", base, cwd=wt)
        open(path, "w").write(src.replace(FWD_OLD, "        hidden_states = hidden_states + 0\n"
                                          + FWD_OLD))
        err, msg = mcp.tool("trial")
        checks["stale_worktree"] = err and "sync" in msg
        err, sy = mcp.tool("sync")
        checks["sync"] = (not err and git("rev-parse", "HEAD", cwd=wt) == acc["commit"]
                          and MUL1 in open(path).read()
                          and os.path.exists(os.path.join(wt, "NOTES.md")))

        err, msg = mcp.tool("trial", diff="--- a/setup.py\n+++ b/setup.py\n@@ -1 +1 @@\n-a\n+b\n")
        checks["denied"] = err and "not in allow" in msg
        out["journal_lines"] = sum(1 for _ in open(journal))
    finally:
        if mcp is not None:
            mcp.p.kill()
        os.killpg(srv.pid, signal.SIGTERM)
        try:
            srv.wait(60)
        except subprocess.TimeoutExpired:
            os.killpg(srv.pid, signal.SIGKILL)
        git("worktree", "remove", "--force", wt)
        shutil.rmtree(wt, ignore_errors=True)
        git("reset", "-q", "--hard", base)
    out["checks"] = checks
    out["all_ok"] = all(checks.values())
    print(json.dumps(out, default=str))


if __name__ == "__main__":
    main()
