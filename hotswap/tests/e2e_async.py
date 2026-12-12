"""Hot reload under load with AsyncLLM (1 GPU).

usage: python e2e_async.py {eager,graph} [model]

1. throughput before any swap
2. swap the model code while 8 long requests are streaming, with
   inflight="recompute": none may fail, each output must switch from normal
   tokens to the new behaviour
3. a numerically non-trivial change (MLP output * 1.5): hot output must equal a
   cold start of the same code, token for token (cold verification)
4. revert, throughput again
"""

import asyncio
import contextlib
import json
import os
import sys
import time
import uuid

import vllm
from vllm import SamplingParams
from vllm.engine.arg_utils import AsyncEngineArgs
from vllm.v1.engine.async_llm import AsyncLLM

from vllm_hotswap import hot_reload_async
from vllm_hotswap.coldcheck import cold_run, compare

import signal as _signal  # noqa: E402

# a timeout or kill runs the finally blocks that restore edited sources
_signal.signal(_signal.SIGTERM, lambda *_: sys.exit(143))

MODE = sys.argv[1]
MODEL = sys.argv[2] if len(sys.argv) > 2 else "Qwen/Qwen3-0.6B"
QWEN3 = os.path.join(os.path.dirname(vllm.__file__), "model_executor/models/qwen3.py")
FWD_OLD = "        )\n        return hidden_states\n\n    def compute_logits(\n"
MLP_OLD = "        x, _ = self.down_proj(x)\n        return x\n"

LLM_KW = dict(gpu_memory_utilization=0.3, max_model_len=2048)
if MODE == "eager":
    LLM_KW["enforce_eager"] = True
else:
    LLM_KW["compilation_config"] = {"mode": 0, "cudagraph_mode": "FULL_DECODE_ONLY"}


@contextlib.contextmanager
def edited(path, old, new):
    src = open(path).read()
    assert src.count(old) == 1
    open(path, "w").write(src.replace(old, new))
    try:
        yield
    finally:
        open(path, "w").write(src)


async def run_one(engine, prompt, sp, stamps=None):
    final = None
    async for out in engine.generate(prompt, sp, request_id=uuid.uuid4().hex):
        final = out
        if stamps is not None:
            stamps.append((time.perf_counter(), len(out.outputs[0].token_ids)))
    return list(final.outputs[0].token_ids)


async def throughput(engine, n=64, max_tokens=128):
    sp = SamplingParams(max_tokens=max_tokens, temperature=0, ignore_eos=True)
    prompts = [f"Write a story about the number {i}." for i in range(n)]
    t = time.perf_counter()
    outs = await asyncio.gather(*[run_one(engine, p, sp) for p in prompts])
    dt = time.perf_counter() - t
    return round(sum(map(len, outs)) / dt, 1)


async def main():
    res = {"mode": MODE, "checks": {}}
    engine = AsyncLLM.from_engine_args(AsyncEngineArgs(model=MODEL, **LLM_KW))
    try:
        await throughput(engine, n=8, max_tokens=16)  # warmup
        res["tok_s_before"] = await throughput(engine)

        # --- swap while requests are in flight --------------------------------
        sp = SamplingParams(max_tokens=300, temperature=0, ignore_eos=True)
        stamps = [[] for _ in range(8)]
        tasks = [asyncio.create_task(run_one(engine, f"Tell me about city {i}.", sp, stamps[i]))
                 for i in range(8)]
        while min((s[-1][1] if s else 0) for s in stamps) < 40:
            await asyncio.sleep(0.01)
        n_before = [s[-1][1] for s in stamps]
        with edited(QWEN3, FWD_OLD, FWD_OLD.replace("return hidden_states", "return hidden_states * 0")):
            t_swap = time.perf_counter()
            reports = await hot_reload_async(engine, inflight="recompute")
            t_done = time.perf_counter()
        outs = await asyncio.gather(*tasks)
        ok = reports[0]["status"] == "committed" and all(len(o) == 300 for o in outs)
        switch = []
        for o, nb in zip(outs, n_before):
            # first index after which every token is 0 (the zeroed model's argmax)
            k = len(o)
            while k > 0 and o[k - 1] == 0:
                k -= 1
            switch.append(k)
            ok = ok and nb <= k < len(o) and any(t != 0 for t in o[:nb])
        # largest token gap observed by a client around the swap
        gaps = [b[0] - a[0] for s in stamps for a, b in zip(s, s[1:])
                if a[0] <= t_done and b[0] >= t_swap]
        res["checks"]["inflight_swap"] = {
            "ok": ok, "reload_s": round(t_done - t_swap, 4),
            "engine_total_s": reports[0].get("total_s"),
            "recaptured": any(x.get("recaptured") for x in reports[0]["phases"].get("finalize", [])),
            "tokens_before_swap": n_before, "switch_index": switch,
            "max_client_gap_s": round(max(gaps), 4) if gaps else None,
        }
        print("CHECK", res["checks"]["inflight_swap"], flush=True)
        r = (await hot_reload_async(engine))[0]
        assert r["status"] == "committed", r

        # --- cold verification of a non-trivial change ------------------------
        prompts = ["The capital of France is", "def quicksort(arr):", "Water boils at"]
        sp = SamplingParams(max_tokens=32, temperature=0, ignore_eos=True)
        base = await asyncio.gather(*[run_one(engine, p, sp) for p in prompts])
        with edited(QWEN3, MLP_OLD, MLP_OLD.replace("return x\n", "return x * 1.5\n")):
            r = (await hot_reload_async(engine))[0]
            hot = await asyncio.gather(*[run_one(engine, p, sp) for p in prompts])
            env = dict(os.environ)
            cold = cold_run(MODEL, prompts, 32, LLM_KW, env=env)
        cmp_ = compare(hot, cold)
        res["checks"]["cold_verify"] = {
            "ok": r["status"] == "committed" and cmp_["match"] and hot != base,
            "changed_vs_base": hot != base, **cmp_,
        }
        print("CHECK", res["checks"]["cold_verify"], flush=True)
        r = (await hot_reload_async(engine))[0]
        after = await asyncio.gather(*[run_one(engine, p, sp) for p in prompts])
        res["checks"]["revert_matches_base"] = {"ok": after == base}

        res["tok_s_after"] = await throughput(engine)
    finally:
        engine.shutdown()
    res["all_ok"] = all(c["ok"] for c in res["checks"].values())
    print("SUMMARY", json.dumps(res), flush=True)


if __name__ == "__main__":
    asyncio.run(main())
