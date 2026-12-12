"""Repeated CUDA graph recapture through hot reload must not leak memory."""
import json, os, sys
import torch
import vllm
from vllm import LLM
from vllm_hotswap import hot_reload

QWEN3 = os.path.join(os.path.dirname(vllm.__file__), "model_executor/models/qwen3.py")
import sys  # noqa: E402
import signal as _signal  # noqa: E402

# a timeout or kill runs the finally blocks that restore edited sources
_signal.signal(_signal.SIGTERM, lambda *_: sys.exit(143))

OLD = "        )\n        return hidden_states\n\n    def compute_logits(\n"


def mem(self):
    torch.accelerator.synchronize()
    free, _ = torch.cuda.mem_get_info()
    return {"free_gib": round(free / 2**30, 3),
            "reserved_gib": round(torch.cuda.memory_reserved() / 2**30, 3)}


llm = LLM("Qwen/Qwen3-0.6B", gpu_memory_utilization=0.3, max_model_len=2048,
          compilation_config={"mode": 0, "cudagraph_mode": "FULL_DECODE_ONLY"})
src = open(QWEN3).read()
rows = [("start", llm.collective_rpc(mem)[0])]
try:
    for i in range(8):
        new = src.replace(OLD, OLD.replace("return hidden_states", f"return hidden_states * {1 + (i % 2)}"))
        open(QWEN3, "w").write(new)
        r = hot_reload(llm)
        assert r["status"] == "committed", r
        rows.append((f"swap{i}", llm.collective_rpc(mem)[0]))
finally:
    open(QWEN3, "w").write(src)
for name, m in rows:
    print("MEM", name, m)
print("SUMMARY", json.dumps({"free_drop_gib": round(rows[0][1]["free_gib"] - rows[-1][1]["free_gib"], 3)}))
