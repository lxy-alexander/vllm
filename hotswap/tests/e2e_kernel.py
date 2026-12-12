"""A Triton kernel edited while vLLM runs (1 GPU, or TP via HOTSWAP_TEST_KW).

usage: python e2e_kernel.py {eager,graph,compile} [model]

Before startup, a kernel module is written next to qwen3.py and
Qwen3ForCausalLM.forward launches it on the hidden states (x * 1.0). The
kernel file's Python never runs in the forward, so only the "a kernel changed"
rule can trigger a CUDA graph recapture. At runtime only the kernel changes:

1. 1.0 -> 0.0: committed, recaptured when graphs exist, every token is 0
2. 0.0 -> 1.0: output equals the baseline again
3. hot output with x * 1.0 + 1.0 equals a cold start of it (cold verification)
"""

import contextlib
import json
import os
import sys

os.environ.setdefault("VLLM_ALLOW_INSECURE_SERIALIZATION", "1")

import vllm  # noqa: E402
from vllm import LLM, SamplingParams  # noqa: E402

from vllm_hotswap import hot_reload  # noqa: E402
from vllm_hotswap.coldcheck import cold_run, compare  # noqa: E402

import signal as _signal  # noqa: E402

# a timeout or kill runs the finally blocks that restore edited sources
_signal.signal(_signal.SIGTERM, lambda *_: sys.exit(143))

MODE = sys.argv[1]
MODEL = sys.argv[2] if len(sys.argv) > 2 else "Qwen/Qwen3-0.6B"
MODELS = os.path.join(os.path.dirname(vllm.__file__), "model_executor/models")
QWEN3 = os.path.join(MODELS, "qwen3.py")
KERNEL = os.path.join(MODELS, "hs_test_kernel.py")
KERNEL_SRC = """import triton
import triton.language as tl


@triton.jit
def hs_scale(x_ptr, n, BLOCK: tl.constexpr):
    o = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    m = o < n
    tl.store(x_ptr + o, tl.load(x_ptr + o, mask=m) * {scale} + {bias}, mask=m)
"""
FWD_OLD = "        )\n        return hidden_states\n\n    def compute_logits(\n"
FWD_NEW = (
    "        )\n"
    "        from vllm.model_executor.models.hs_test_kernel import hs_scale\n"
    "        n = hidden_states.numel()\n"
    "        hs_scale[((n + 1023) // 1024,)](hidden_states, n, BLOCK=1024)\n"
    "        return hidden_states\n\n    def compute_logits(\n"
)
PROMPTS = ["The capital of France is", "def fibonacci(n):"]
SP = SamplingParams(max_tokens=16, temperature=0, ignore_eos=True)
KW = dict(gpu_memory_utilization=0.3, max_model_len=2048)
if MODE == "eager":
    KW["enforce_eager"] = True
elif MODE == "graph":
    KW["compilation_config"] = {"mode": 0, "cudagraph_mode": "FULL_DECODE_ONLY"}
KW.update(json.loads(os.environ.get("HOTSWAP_TEST_KW", "{}")))


def write_kernel(scale, bias="0.0"):
    with open(KERNEL, "w") as f:
        f.write(KERNEL_SRC.format(scale=scale, bias=bias))


@contextlib.contextmanager
def installed():
    src = open(QWEN3).read()
    assert src.count(FWD_OLD) == 1
    write_kernel("1.0")
    open(QWEN3, "w").write(src.replace(FWD_OLD, FWD_NEW))
    try:
        yield
    finally:
        open(QWEN3, "w").write(src)
        os.remove(KERNEL)


def main():
    res = {"mode": MODE, "checks": {}}

    def check(name, ok, r=None, **info):
        if r is not None:
            info["status"] = r["status"]
            info["kernels"] = sorted({k for p in r["phases"].get("prepare", [])
                                      for k in p.get("kernels_changed", [])})
            info["recaptured"] = any(x.get("recaptured")
                                     for x in r["phases"].get("finalize", []))
            info["total_s"] = r.get("total_s")
            info["worker_s"] = {k: round(v, 3) for x in r["phases"].get("finalize", [])
                                for k, v in x.get("timings", {}).items()}
            if r.get("errors"):
                info["errors"] = str(r["errors"])[:300]
        res["checks"][name] = {"ok": bool(ok), **info}
        print("CHECK", name, res["checks"][name], flush=True)

    with installed():
        llm = LLM(MODEL, **KW)
        gen = lambda: [o.outputs[0].token_ids for o in llm.generate(PROMPTS, SP, use_tqdm=False)]  # noqa: E731
        graphs = MODE != "eager"
        base = gen()

        write_kernel("0.0")
        r = hot_reload(llm)
        out = gen()
        check("kernel_to_zero", r["status"] == "committed"
              and all(set(o) == {0} for o in out), r, sample=list(out[0][:4]))
        if graphs:
            check("kernel_change_recaptured", res["checks"]["kernel_to_zero"]["recaptured"])

        write_kernel("1.0")
        r = hot_reload(llm)
        check("kernel_revert", r["status"] == "committed" and gen() == base, r)

        write_kernel("1.0", "1.0")
        r = hot_reload(llm)
        hot = gen()
        cold = cold_run(MODEL, PROMPTS, SP.max_tokens, KW, env=dict(os.environ))
        cmp_ = compare(hot, cold)
        check("kernel_cold_match", r["status"] == "committed" and cmp_["match"]
              and hot != base, r, **cmp_)
        write_kernel("1.0")
        r = hot_reload(llm)
        check("kernel_revert_again", r["status"] == "committed" and gen() == base, r)
        llm.llm_engine.engine_core.shutdown()
    res["all_ok"] = all(c["ok"] for c in res["checks"].values())
    print("SUMMARY", json.dumps(res), flush=True)


if __name__ == "__main__":
    main()
