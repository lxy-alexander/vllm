"""Hot reload demo: watch the output change while the process, the weights and
the KV cache stay the same.

usage: CUDA_VISIBLE_DEVICES=<gpu> python hotswap/examples/demo.py

It edits vllm/model_executor/models/qwen3.py (Qwen3ForCausalLM.forward) for a
moment and always restores it.
"""

import os
import time

os.environ.setdefault("VLLM_ALLOW_INSECURE_SERIALIZATION", "1")  # for probe()

import vllm  # noqa: E402
from vllm import LLM, SamplingParams  # noqa: E402

from vllm_hotswap import hot_reload  # noqa: E402

QWEN3 = os.path.join(os.path.dirname(vllm.__file__), "model_executor/models/qwen3.py")
OLD = "        )\n        return hidden_states\n\n    def compute_logits(\n"
NEW = OLD.replace("return hidden_states", "return hidden_states * 0  # demo edit")
PROMPT = "The capital of France is"


def probe(self):
    """Runs inside the worker: who am I, where do weights and KV cache live."""
    w = getattr(self, "worker", self)
    runner = w.model_runner
    model = runner.get_model()
    return {
        "pid": os.getpid(),
        "weight_ptr": hex(model.lm_head.weight.data_ptr()),
        "kv_ptr": hex(runner.kv_caches[0].data_ptr()),
        "forward_line": type(model).forward.__code__.co_firstlineno,
        "forward_has_demo_edit": "demo edit" in open(QWEN3).read(),
    }


def show(llm, title):
    out = llm.generate([PROMPT], SamplingParams(max_tokens=12, temperature=0),
                       use_tqdm=False)[0].outputs[0].text
    p = llm.collective_rpc(probe)[0]
    print(f"\n=== {title}")
    print(f"  output       : {PROMPT!r} -> {out!r}")
    print(f"  worker pid   : {p['pid']}")
    print(f"  weight addr  : {p['weight_ptr']}   (lm_head.weight)")
    print(f"  kv cache addr: {p['kv_ptr']}   (layer 0)")
    return p


def reload(llm, title):
    t = time.perf_counter()
    r = hot_reload(llm)
    dt = time.perf_counter() - t
    changed = [c for ph in r["phases"]["prepare"] for rep in ph.get("reports", [])
               for c in rep["changed"]]
    print(f"\n>>> hot_reload ({title}): status={r['status']}  took {dt * 1000:.0f} ms  "
          f"changed={sorted(set(changed))}")


def main():
    t = time.perf_counter()
    llm = LLM("Qwen/Qwen3-0.6B", enforce_eager=True, gpu_memory_utilization=0.3,
              max_model_len=2048)
    print(f"\n[engine started in {time.perf_counter() - t:.1f} s — this is what a "
          "restart would cost]")

    a = show(llm, "1. original code")
    src = open(QWEN3).read()
    try:
        open(QWEN3, "w").write(src.replace(OLD, NEW))
        print("\n... edited qwen3.py: Qwen3ForCausalLM.forward now returns "
              "hidden_states * 0")
        reload(llm, "apply edit")
        b = show(llm, "2. after hot reload (new code, same process)")
    finally:
        open(QWEN3, "w").write(src)
    print("\n... restored qwen3.py")
    reload(llm, "revert")
    c = show(llm, "3. after reverting")

    same = lambda k: a[k] == b[k] == c[k]  # noqa: E731
    print("\n=== verdict")
    print(f"  same process        : {same('pid')}")
    print(f"  weights not reloaded: {same('weight_ptr')}")
    print(f"  KV cache kept       : {same('kv_ptr')}")


if __name__ == "__main__":
    main()
