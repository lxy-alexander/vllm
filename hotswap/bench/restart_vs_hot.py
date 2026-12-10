"""Restart vs hot reload: how long is the engine unable to serve after a code
change?

restart: kill the old process and start a new one until it answers a request
         (shutdown + interpreter/imports + engine init + first token)
hot:     hot_reload() on a live engine, then the next request

usage: python bench/restart_vs_hot.py [--runs 3] [--hot 5] [--modes eager,graph,compile]
"""

import argparse
import contextlib
import json
import os
import statistics
import subprocess
import sys
import time
import uuid

MODEL = "Qwen/Qwen3-0.6B"
BASE_KW = dict(gpu_memory_utilization=0.3, max_model_len=2048)
MODE_KW = {
    "eager": dict(enforce_eager=True),
    "graph": dict(compilation_config={"mode": 0, "cudagraph_mode": "FULL_DECODE_ONLY"}),
    "compile": dict(),  # vLLM default: torch.compile + piecewise/full CUDA graphs
}
STOP_OLD = "or request.num_output_tokens >= request.max_tokens\n"
STOP_NEW = "or request.num_output_tokens >= min(request.max_tokens, 1 << 30)\n"
FWD_OLD = "        )\n        return hidden_states\n\n    def compute_logits(\n"
FWD_NEW = FWD_OLD.replace("return hidden_states", "return hidden_states * 1.0")


def vllm_file(rel):
    import vllm

    return os.path.join(os.path.dirname(vllm.__file__), rel)


@contextlib.contextmanager
def preserved(path):
    src = open(path).read()
    try:
        yield src
    finally:
        open(path, "w").write(src)


# ---------------------------------------------------------------- child ----
def child(mode):
    t0 = time.perf_counter()
    from vllm import LLM, SamplingParams

    t1 = time.perf_counter()
    llm = LLM(MODEL, **BASE_KW, **MODE_KW[mode])
    t2 = time.perf_counter()
    llm.generate(["Hello"], SamplingParams(max_tokens=1), use_tqdm=False)
    t3 = time.perf_counter()
    print("READY " + json.dumps({"import_s": t1 - t0, "init_s": t2 - t1,
                                 "first_req_s": t3 - t2}), flush=True)
    sys.stdin.readline()  # parent says: shut down now
    del llm


def restart_once(mode):
    t0 = time.perf_counter()
    p = subprocess.Popen([sys.executable, __file__, "--child", mode],
                         stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                         stderr=subprocess.DEVNULL, text=True)
    info = None
    for line in p.stdout:
        if line.startswith("READY "):
            info = json.loads(line[6:])
            break
    startup = time.perf_counter() - t0
    if info is None:
        p.wait()
        raise RuntimeError(f"child failed ({mode})")
    t1 = time.perf_counter()
    p.stdin.write("\n")
    p.stdin.flush()
    p.wait()
    info.update(startup_s=startup, shutdown_s=time.perf_counter() - t1)
    info["downtime_s"] = info["startup_s"] + info["shutdown_s"]
    return info


# ------------------------------------------------------------------ hot ----
def hot(mode, n):
    from vllm import LLM, SamplingParams

    from vllm_hotswap import hot_reload

    llm = LLM(MODEL, **BASE_KW, **MODE_KW[mode])
    sp = SamplingParams(max_tokens=1)

    def req():
        t = time.perf_counter()
        llm.generate(["Hello"], sp, use_tqdm=False)
        return time.perf_counter() - t

    for _ in range(3):
        req()
    out = {"baseline_req_s": statistics.median(req() for _ in range(5))}
    cases = [("scheduler", vllm_file("v1/core/sched/utils.py"), STOP_OLD, STOP_NEW),
             ("model", vllm_file("model_executor/models/qwen3.py"), FWD_OLD, FWD_NEW)]
    for name, path, old, new in cases:
        rows = []
        with preserved(path) as src:
            for i in range(n):
                for content in (src.replace(old, new), src):  # change, then revert
                    open(path, "w").write(content)
                    t = time.perf_counter()
                    r = hot_reload(llm)
                    reload_s = time.perf_counter() - t
                    rows.append({"status": r["status"], "reload_s": reload_s,
                                 "next_req_s": req(),
                                 "recaptured": any(x.get("recaptured") for x in
                                                   r["phases"].get("finalize", []))})
        out[name] = rows
    return out


def med(xs):
    return round(statistics.median(xs), 3) if xs else None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--child")
    ap.add_argument("--runs", type=int, default=3)
    ap.add_argument("--hot", type=int, default=5)
    ap.add_argument("--modes", default="eager,graph,compile")
    ap.add_argument("--hot-only", action="store_true")
    a = ap.parse_args()
    if a.child:
        return child(a.child)
    results = {}
    for mode in a.modes.split(","):
        res = results[mode] = {}
        if not a.hot_only:
            restart_once(mode)  # warm OS page cache / compile cache, not counted
            res["restart"] = [restart_once(mode) for _ in range(a.runs)]
            if mode == "compile":
                # A model-file edit invalidates the compile cache: full recompile.
                qwen3 = vllm_file("model_executor/models/qwen3.py")
                runs = []
                with preserved(qwen3) as src:
                    for _ in range(a.runs):
                        open(qwen3, "w").write(src + f"# bench {uuid.uuid4().hex}\n")
                        runs.append(restart_once(mode))
                res["restart_recompile"] = runs
            print("RESTART", mode, json.dumps(res), flush=True)
        p = subprocess.run([sys.executable, __file__, "--hot-child", mode, str(a.hot)],
                           capture_output=True, text=True)
        line = [l for l in p.stdout.splitlines() if l.startswith("HOT ")]
        if not line:
            print(p.stderr[-3000:])
            raise RuntimeError(f"hot run failed ({mode})")
        res["hot"] = json.loads(line[-1][4:])
        print("HOTRES", mode, json.dumps(res["hot"]), flush=True)

    summary = {}
    for mode, res in results.items():
        s = summary[mode] = {}
        for key in ("restart", "restart_recompile"):
            if key in res:
                s[key] = {k: med([r[k] for r in res[key]]) for k in
                          ("downtime_s", "startup_s", "shutdown_s", "import_s",
                           "init_s", "first_req_s")}
        h = res["hot"]
        s["baseline_req_s"] = round(h["baseline_req_s"], 4)
        for case in ("scheduler", "model"):
            rows = h[case]
            s[f"hot_{case}"] = {
                "statuses": sorted({r["status"] for r in rows}),
                "reload_s": med([r["reload_s"] for r in rows]),
                "reload_max_s": round(max(r["reload_s"] for r in rows), 3),
                "next_req_s": med([r["next_req_s"] for r in rows]),
                "recaptured": sum(r["recaptured"] for r in rows),
                "n": len(rows),
            }
    print("SUMMARY " + json.dumps({"summary": summary, "raw": results}), flush=True)


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "--hot-child":
        print("HOT " + json.dumps(hot(sys.argv[2], int(sys.argv[3]))), flush=True)
    else:
        main()
