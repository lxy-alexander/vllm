"""Automatic mode (VLLM_HOTSWAP_AUTO=1) on AsyncLLM, multiprocess engine with
async scheduling (the `vllm serve` setup). 1 GPU.

usage: python e2e_auto.py {eager,graph} [model]

1. edit + a new request while 4 long requests stream: no deadlock, the 4 are
   aborted (they ran on the old code), the new request runs the new code
2. revert: outputs equal the baseline again
3. a long prompt cached before an edit: after the edit it must equal a cold
   start of the edited code (the prefix cache was dropped)
4. a broken edit: requests fail with the reason, not served by the old code,
   until the file is fixed
"""

import asyncio
import contextlib
import json
import os
import sys
import time
import uuid

os.environ["VLLM_HOTSWAP_AUTO"] = "1"

import vllm  # noqa: E402
from vllm import SamplingParams  # noqa: E402
from vllm.engine.arg_utils import AsyncEngineArgs  # noqa: E402
from vllm.v1.engine.async_llm import AsyncLLM  # noqa: E402

from vllm_hotswap.coldcheck import cold_run, compare  # noqa: E402

import signal as _signal  # noqa: E402

# a timeout or kill runs the finally blocks that restore edited sources
_signal.signal(_signal.SIGTERM, lambda *_: sys.exit(143))

MODE = sys.argv[1]
MODEL = sys.argv[2] if len(sys.argv) > 2 else "Qwen/Qwen3-0.6B"
QWEN3 = os.path.join(os.path.dirname(vllm.__file__), "model_executor/models/qwen3.py")
FWD_OLD = "        )\n        return hidden_states\n\n    def compute_logits(\n"
MLP_OLD = "        x, _ = self.down_proj(x)\n        return x\n"

KW = dict(gpu_memory_utilization=0.3, max_model_len=2048)
if MODE == "eager":
    KW["enforce_eager"] = True
else:
    KW["compilation_config"] = {"mode": 0, "cudagraph_mode": "FULL_DECODE_ONLY"}

PROMPTS = ["The capital of France is", "def fibonacci(n):"]
LONG = "Here is a long shared context. " * 20 + "Summarize it:"
SP = SamplingParams(max_tokens=16, temperature=0, ignore_eos=True)


@contextlib.contextmanager
def edited(old, new):
    src = open(QWEN3).read()
    assert src.count(old) == 1
    open(QWEN3, "w").write(src.replace(old, new))
    try:
        yield
    finally:
        open(QWEN3, "w").write(src)


async def run_one(engine, prompt, sp=SP, stamps=None):
    final = None
    async for out in engine.generate(prompt, sp, request_id=uuid.uuid4().hex):
        final = out
        if stamps is not None:
            stamps.append(len(out.outputs[0].token_ids))
    return list(final.outputs[0].token_ids), final.outputs[0].finish_reason


async def gen(engine, prompts):
    outs = await asyncio.wait_for(
        asyncio.gather(*[run_one(engine, p) for p in prompts]), 120)
    return [o[0] for o in outs]


async def main():
    res = {"mode": MODE, "checks": {}}

    def check(name, ok, **info):
        res["checks"][name] = {"ok": bool(ok), **info}
        print("CHECK", name, res["checks"][name], flush=True)

    engine = AsyncLLM.from_engine_args(AsyncEngineArgs(model=MODEL, **KW))
    print("async_scheduling", engine.vllm_config.scheduler_config.async_scheduling,
          flush=True)
    try:
        base = await gen(engine, PROMPTS + [LONG])

        # 1. reload triggered by a request while others are in flight
        long_sp = SamplingParams(max_tokens=400, temperature=0, ignore_eos=True)
        stamps = [[] for _ in range(4)]
        tasks = [asyncio.create_task(run_one(engine, f"Tell me about city {i}.",
                                             long_sp, stamps[i])) for i in range(4)]
        while min((s[-1] if s else 0) for s in stamps) < 30:
            await asyncio.sleep(0.01)
        with edited(FWD_OLD, FWD_OLD.replace("return hidden_states",
                                             "return hidden_states * 0")):
            t = time.perf_counter()
            new_out = await gen(engine, PROMPTS)
            dt = time.perf_counter() - t
        inflight = await asyncio.wait_for(asyncio.gather(*tasks), 120)
        check("inflight_trigger",
              all(set(o) == {0} for o in new_out)
              and all(fr == "abort" and len(o) < 400 for o, fr in inflight),
              trigger_s=round(dt, 3), new_out=[o[:4] for o in new_out],
              inflight=[(len(o), fr) for o, fr in inflight])

        # 2. file restored: next request reloads back
        check("revert", await gen(engine, PROMPTS + [LONG]) == base)

        # 3. prefix cache: LONG is cached from the old code
        await gen(engine, [LONG])
        with edited(MLP_OLD, MLP_OLD.replace("return x\n", "return x * 1.5\n")):
            hot = await gen(engine, [LONG])
            cold = cold_run(MODEL, [LONG], SP.max_tokens, KW, env=dict(os.environ))
        cmp_ = compare(hot, cold)
        check("prefix_cache_cold_match", cmp_["match"] and hot[0] != base[2], **cmp_)

        # 4. broken edit: fail, keep failing, recover after the fix
        errors = []
        with edited(FWD_OLD, FWD_OLD.replace("return hidden_states",
                                             "return (hidden_states")):
            for _ in range(2):
                try:
                    await gen(engine, PROMPTS[:1])
                    errors.append(None)
                except Exception as e:
                    errors.append(f"{type(e).__name__}: {e}"[:200])
        after = await gen(engine, PROMPTS + [LONG])
        check("broken_edit_fails", all(e and "hot reload" in e for e in errors)
              and after == base, errors=errors)
    finally:
        engine.shutdown()
    res["all_ok"] = all(c["ok"] for c in res["checks"].values())
    print("SUMMARY", json.dumps(res), flush=True)


if __name__ == "__main__":
    asyncio.run(main())
