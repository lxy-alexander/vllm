"""MCP server (stdio) for an agent driving the trial runtime: the tools
status, profile, preview, trial, accept, rebaseline and sync, over the HTTP
server of `python -m vllm_hotswap.rsi`. Standard library only.

    RSI_URL=http://127.0.0.1:8765 RSI_WORKTREE=/path/to/worktree \\
        python -m vllm_hotswap.mcp_server

With RSI_WORKTREE (a git worktree of the source repository, the runtime
started with --commit) a candidate is the worktree's change against the
baseline commit, and sync moves the worktree to the baseline. Without it the
agent passes a unified diff. `--guide` prints the instructions the server
gives the agent.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import urllib.error
import urllib.request
from typing import Any

URL = os.environ.get("RSI_URL", "http://127.0.0.1:8765").rstrip("/")
WORKTREE = os.environ.get("RSI_WORKTREE")

GUIDE = """\
You are making vLLM faster on a live engine. A candidate is a change to vLLM's
Python source. A trial loads it into the running engine (no restart: about a
second for Python-only code, longer when CUDA graphs or torch.compile have to
be redone), checks it computes the same numbers as the baseline, and measures
its speed against the baseline.

Budget: results report elapsed_s and budget_left_s. Use the whole budget. A
trial is cheap (its timings say how cheap), and a same, worse or incorrect
verdict is information, not a failure: it rules an idea out for the price of
one trial. Do not stop because the profile looks efficient; when the big
kernels are near the hardware limit, look at what is left: CPU time between
GPU work (wall_s much larger than gpu_busy_s), small kernels that could be
fused or skipped, copies, padding, the sampler, the scheduler, the logits
computation, work done every step that could be done once.

Loop:
1. status: model, editable files (allow / deny), workloads, baseline speed,
   timeout, baseline commit, budget.
2. profile before guessing: where one run of a workload spends its time.
   engine: the engine-core process (scheduler, batching, output handling),
     Python functions by own and cumulative time.
   workers[i].kernels: GPU kernels by share of GPU time, each with
     launched_by: the operations that launched it with their share of its
     time (one GEMM kernel often serves several projections). A location
     reads "Qwen3Attention.forward > QKVParallelLinear | <frames>": the
     model module whose forward ran it, the submodule it called, then the
     vLLM frames. A frame's line number is where that function is defined,
     not the calling line. Under torch.compile the attribution runs the
     model uncompiled (the compiled graph has no module structure), so ops
     describe the model's operations; kernels Inductor generated (fused
     triton_ kernels) have no launched_by.
   workers[i].ops: operations ranked by the GPU time of their kernels, with
     the vLLM lines they come from.
   wall_s vs gpu_busy_s: if wall_s is much larger, the GPU waits for the CPU.
     wall_s is taken under the profilers, which slow Python down about 2x;
     unprofiled_s is the same run without them, the one to compare with
     gpu_busy_s.
   profile with candidate=true shows the same for your change.
3. Edit the files in your worktree (or pass a unified diff with paths
   relative to the source root, e.g. vllm/v1/core/sched/scheduler.py).
4. preview (optional): what loading it costs. predicted_action python (fast),
   graphs (CUDA graph recapture), compile (torch.compile, slower), restart
   (tens of seconds). notes lists files whose change cannot reach the live
   engine by a reload: configuration, argument defaults and environment
   variables are read when the engine is built (pass restart=true, see
   Configuration below), and the frontend process (entrypoints, LLM,
   input/output processing) is not reloaded at all.
5. trial. verdict:
   better     correct, faster on a workload and slower on none (confirmed on
              a freshly measured baseline)
   same       correct, no change beyond the noise band
   worse      correct, slower
   mixed      correct, faster on one workload and slower on another
   incorrect  log-probabilities moved beyond tolerance: see correctness
              (max_abs, flips, worst_at, tolerance). The tolerance is
              status.tolerance: noise_mult (3) times how much the baseline
              itself varies between identical runs and, under
              torch.compile, between two compilations of the same code
              (status.reference_noise, recompile_max_abs), at least
              logprob_tol (0.1). A different but equally accurate
              rounding (a fused kernel, another reduction order) usually
              stays inside it; a wrong computation is far outside.
   crashed    raised or killed the engine: see error and traceback
   timeout    never finished (a loop or deadlock): the engine was restarted
   rejected   could not be loaded: see reload.errors
   unmeasured perf=false, or expect=any
   How faster / slower is decided, per workload: the change of the median
   time counts only when it exceeds perf[workload].noise, which is the larger
   of min_effect (status.eval.min_effect, 2% by default) and twice the
   run-to-run spread measured on the baseline and on the candidate. Smaller
   real gains read as same; several small changes together can clear it.
   When the baseline is older than a few minutes, a trial that passed the
   correctness gate measures it again before measuring itself
   (timings.rebaseline_s), so drift does not read as a change.
   A reload swaps code, not state a candidate created at run time: an
   attribute it set on a live object stays when the code goes back, so a
   later version of the same idea must not rely on its own earlier flag (use
   a new name). After an incorrect or crashed trial the baseline is checked
   again; if it no longer matches the reference (the candidate changed a
   global setting or patched another module), the engine is restarted and
   the result says leaked_state.
   Check files in each result: every uncommitted edit in the worktree is
   part of the candidate.
6. accept only a better trial (its id). Accepting also runs holdout workloads
   you never see in trials; if they get slower the accept is refused
   (rejected_holdout): the change was tuned to the trial workloads. After an
   accept the baseline is your change.
7. sync before the next idea: the worktree goes back to the baseline commit
   (discarding uncommitted edits).

Configuration: engine arguments (status.llm shows the baseline's) are
candidates too. trial with llm={...} (LLM(...) keywords: max_num_seqs,
max_num_batched_tokens, compilation_config, enable_chunked_prefill, ...)
starts a new engine with them, alone or together with a code change; code
read only at startup (vllm/config, arg_utils, envs) needs restart=true. A
new engine with changed code compiles it afresh (no torch.compile cache).
Such a trial costs an engine start (status.timings.startup_s) on top of the
evaluation, and the next trial without them starts the baseline engine
again, so batch configuration ideas together where you can. Accepting one
makes its arguments the baseline's. The model, its weights and dtype, the
quantization and the GPU memory share are fixed: changing them is not an
optimization of this engine.

Rules: only files in allow can change. Keep model outputs the same (expect
defaults to "same"; use expect="any" only for a change meant to alter
numerics, it cannot be better). Test one idea at a time. Between trials the
engine keeps running the last candidate; that is normal.
"""

_CAND = {"diff": {"type": "string", "description": "unified diff against the "
                  "baseline (paths relative to the source root); omit to use "
                  "the worktree's changes"},
         "llm": {"type": "object", "description": "engine arguments to change "
                 "(LLM(...) keywords, e.g. {\"max_num_seqs\": 512}); the candidate "
                 "runs in a new engine started with them"},
         "restart": {"type": "boolean", "description": "run the candidate in a "
                     "new engine (for code read only at startup: vllm/config, "
                     "arg_utils, envs)"}}
TOOLS = [
    {"name": "status", "description": "Model, editable files, workloads, baseline "
     "speed, timeout and baseline commit.", "inputSchema": {"type": "object",
                                                           "properties": {}}},
    {"name": "profile", "description": "Where one run of a workload spends its time "
     "(Python functions per process, GPU kernels per worker), on the baseline or "
     "on the candidate.", "inputSchema": {"type": "object", "properties": {
         "candidate": {"type": "boolean", "description": "profile the candidate "
                       "instead of the baseline"},
         "workload": {"type": "string"}, **_CAND}}},
    {"name": "preview", "description": "What loading the candidate would take; "
     "nothing is loaded.", "inputSchema": {"type": "object", "properties": _CAND}},
    {"name": "trial", "description": "Load the candidate into the live engine, "
     "check correctness, measure speed; returns a verdict and an id.",
     "inputSchema": {"type": "object", "properties": {
         **_CAND, "label": {"type": "string", "description": "short name of the idea"},
         "expect": {"type": "string", "enum": ["same", "any"]},
         "perf": {"type": "boolean", "description": "measure speed (default true)"}}}},
    {"name": "accept", "description": "Make a trial the new baseline (after the "
     "holdout check); then call sync.", "inputSchema": {"type": "object", "properties": {
         "id": {"type": "string"}, "force": {"type": "boolean"},
         "cold": {"type": "boolean"}}, "required": ["id"]}},
    {"name": "rebaseline", "description": "Measure the baseline speed again.",
     "inputSchema": {"type": "object", "properties": {}}},
    {"name": "sync", "description": "Move the worktree to the baseline commit, "
     "discarding its edits.", "inputSchema": {"type": "object", "properties": {}}},
]


class ToolError(Exception):
    pass


def http(path: str, body: dict | None = None) -> Any:
    req = urllib.request.Request(
        URL + path, data=None if body is None else json.dumps(body).encode(),
        method="GET" if body is None else "POST",
        headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=7200) as r:
            return json.loads(r.read())
    except urllib.error.HTTPError as e:
        raise ToolError(json.loads(e.read() or b"{}").get("error", str(e))) from None
    except urllib.error.URLError as e:
        raise ToolError(f"the trial runtime at {URL} does not answer: {e.reason}") from None


def git(*args: str) -> str:
    r = subprocess.run(["git", "-C", WORKTREE, *args], text=True, capture_output=True)
    if r.returncode:
        raise ToolError(f"git {args[0]}: {r.stderr.strip()}")
    return r.stdout


def baseline() -> tuple[str, list[str]]:
    """The baseline commit and the top directories of the editable files."""
    if not WORKTREE:
        raise ToolError("no worktree configured (RSI_WORKTREE): pass a diff")
    st = http("/status")
    if not st.get("commit"):
        raise ToolError("the runtime was started without --commit: pass a diff")
    return st["commit"], sorted({p.split("/")[0] for p in st["allow"]})


def candidate(args: dict) -> dict:
    extra = {k: args[k] for k in ("llm", "restart") if args.get(k)}
    if args.get("diff"):
        return {"diff": args["diff"], **extra}
    base, tops = baseline()
    if subprocess.run(["git", "-C", WORKTREE, "merge-base", "--is-ancestor", base,
                       "HEAD"]).returncode:
        raise ToolError(f"the worktree does not contain the baseline {base[:12]}: "
                        "call sync (it discards your edits) and redo them")
    git("add", "-N", "--", *tops)  # new files show up in the diff
    diff = git("diff", "--no-color", "--no-ext-diff", base, "--", *tops)
    if not diff.strip():
        if extra:  # engine arguments only
            return extra
        raise ToolError("the worktree has no changes against the baseline")
    return {"diff": diff, **extra}


def call(name: str, args: dict) -> Any:
    if name == "status":
        return http("/status")
    if name == "profile":
        body = candidate(args) if args.get("candidate") or args.get("llm") else {}
        if args.get("workload"):
            body["workload"] = args["workload"]
        return http("/profile", body)
    if name == "preview":
        return http("/preview", candidate(args))
    if name == "trial":
        return http("/trial", {**candidate(args), **{
            k: args[k] for k in ("label", "expect", "perf") if k in args}})
    if name == "accept":
        return http("/accept", {k: args[k] for k in ("id", "force", "cold") if k in args})
    if name == "rebaseline":
        return http("/rebaseline", {})
    if name == "sync":
        base, tops = baseline()
        git("checkout", "-q", "-f", "--detach", base)
        git("clean", "-fdq", "--", *tops)
        return {"worktree": WORKTREE, "at": base}
    raise ToolError(f"unknown tool {name}")


def handle(msg: dict) -> dict | None:
    method, mid = msg.get("method"), msg.get("id")
    if mid is None:  # a notification
        return None
    params = msg.get("params") or {}
    if method == "initialize":
        result: Any = {"protocolVersion": params.get("protocolVersion", "2025-06-18"),
                       "capabilities": {"tools": {"listChanged": False}},
                       "serverInfo": {"name": "vllm-hotswap-rsi", "version": "0.1"},
                       "instructions": GUIDE}
    elif method == "ping":
        result = {}
    elif method == "tools/list":
        result = {"tools": TOOLS}
    elif method == "tools/call":
        try:
            out = call(params.get("name"), params.get("arguments") or {})
            result = {"content": [{"type": "text", "text": json.dumps(
                out, indent=1, default=str)}], "isError": False}
        except Exception as e:
            result = {"content": [{"type": "text", "text": f"{type(e).__name__}: {e}"
                                   if not isinstance(e, ToolError) else str(e)}],
                      "isError": True}
    else:
        return {"jsonrpc": "2.0", "id": mid,
                "error": {"code": -32601, "message": f"unknown method {method}"}}
    return {"jsonrpc": "2.0", "id": mid, "result": result}


def main() -> None:
    if "--guide" in sys.argv:
        print(GUIDE)
        return
    for line in sys.stdin:
        if not line.strip():
            continue
        try:
            msg = json.loads(line)
        except json.JSONDecodeError:
            out = {"jsonrpc": "2.0", "id": None,
                   "error": {"code": -32700, "message": "parse error"}}
        else:
            out = handle(msg)
        if out is not None:
            sys.stdout.write(json.dumps(out) + "\n")
            sys.stdout.flush()


if __name__ == "__main__":
    main()
