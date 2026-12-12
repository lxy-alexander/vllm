"""__init__ changes: the model is rebuilt in place (no restart, KV cache kept).

usage: python e2e_rebuild.py {eager,graph}[+mp]
"""

import contextlib
import json
import os
import sys
import time

os.environ.setdefault("VLLM_ALLOW_INSECURE_SERIALIZATION", "1")

import torch  # noqa: E402
import vllm  # noqa: E402
from vllm import LLM, SamplingParams  # noqa: E402

from vllm_hotswap import hot_reload  # noqa: E402
from vllm_hotswap.coldcheck import cold_run, compare  # noqa: E402

MODE, _, EXECUTOR = sys.argv[1].partition("+")
import signal as _signal  # noqa: E402

# a timeout or kill runs the finally blocks that restore edited sources
_signal.signal(_signal.SIGTERM, lambda *_: sys.exit(143))

MODEL = "Qwen/Qwen3-0.6B"
QWEN3 = os.path.join(os.path.dirname(vllm.__file__), "model_executor/models/qwen3.py")
INIT_OLD = "        self.mlp = Qwen3MLP(\n"
FWD_OLD = "        hidden_states = self.mlp(hidden_states)\n        return hidden_states, residual\n"
PROMPTS = ["The capital of France is", "def fibonacci(n):", "Water boils at"]
SP = SamplingParams(max_tokens=24, temperature=0, ignore_eos=True)
KW = dict(gpu_memory_utilization=0.3, max_model_len=2048)
if MODE == "eager":
    KW["enforce_eager"] = True
else:
    KW["compilation_config"] = {"mode": 0, "cudagraph_mode": "FULL_DECODE_ONLY"}
if EXECUTOR:
    KW["distributed_executor_backend"] = EXECUTOR


@contextlib.contextmanager
def edited(*pairs):
    src = open(QWEN3).read()
    new = src
    for old, rep in pairs:
        assert new.count(old) == 1, old
        new = new.replace(old, rep)
    open(QWEN3, "w").write(new)
    try:
        yield
    finally:
        open(QWEN3, "w").write(src)


def state(self):
    w = getattr(self, "worker", self)
    r = w.model_runner
    torch.accelerator.synchronize()
    layer = r.get_model().model.layers[0]
    return {"pid": os.getpid(), "model_id": id(r.model),
            "kv_ptr": r.kv_caches[0].data_ptr(),
            "layer0_kv_ptr": layer.self_attn.attn.kv_cache.data_ptr()
            if hasattr(layer.self_attn.attn.kv_cache, "data_ptr")
            else layer.self_attn.attn.kv_cache[0].data_ptr(),
            "free_gib": round(torch.cuda.mem_get_info()[0] / 2**30, 3),
            "alloc_gib": round(torch.cuda.memory_allocated() / 2**30, 3),
            "has_gain": hasattr(layer, "hs_gain")}


def main():
    llm = LLM(MODEL, **KW)

    def gen():
        return [list(o.outputs[0].token_ids) for o in llm.generate(PROMPTS, SP, use_tqdm=False)]

    def reload():
        t = time.perf_counter()
        r = hot_reload(llm)
        fin = r.get("phases", {}).get("finalize") or [{}]
        print("REPORT", r["status"], r.get("errors", "")[:1] if r.get("errors") else "",
              json.dumps(fin[0].get("timings", {})), flush=True)
        return r, time.perf_counter() - t, any(f.get("rebuilt") for f in fin)

    base, s0 = gen(), llm.collective_rpc(state)[0]
    checks = {}

    def record(name, ok, **kw):
        checks[name] = {"ok": bool(ok), **kw}
        print("CHECK", name, checks[name], flush=True)

    # 1. New attribute in __init__, used by forward.
    gain = (INIT_OLD, "        self.hs_gain = 0.5\n" + INIT_OLD)
    fwd = (FWD_OLD, FWD_OLD.replace("self.mlp(hidden_states)", "self.mlp(hidden_states) * self.hs_gain"))
    with edited(gain, fwd):
        r, dt, rebuilt = reload()
        hot, s1 = gen(), llm.collective_rpc(state)[0]
        cold = cold_run(MODEL, PROMPTS, 24, KW, env=dict(os.environ))
    cmp_ = compare(hot, cold)
    record("init_attr_rebuild", r["status"] == "committed" and rebuilt and hot != base
           and cmp_["match"] and s1["has_gain"] and s1["pid"] == s0["pid"]
           and s1["kv_ptr"] == s0["kv_ptr"] and s1["layer0_kv_ptr"] == s0["layer0_kv_ptr"]
           and s1["model_id"] != s0["model_id"],
           reload_s=round(dt, 3), cold_match=cmp_["match"], same_pid=s1["pid"] == s0["pid"],
           kv_kept=s1["kv_ptr"] == s0["kv_ptr"], new_model=s1["model_id"] != s0["model_id"])

    # 2. Revert: rebuilt again, identical to the original output.
    r, dt, rebuilt = reload()
    s2 = llm.collective_rpc(state)[0]
    record("revert_rebuild", r["status"] == "committed" and rebuilt and gen() == base
           and not s2["has_gain"], reload_s=round(dt, 3))

    # 3. New submodule.
    sub = (INIT_OLD, "        self.hs_extra = nn.Identity()\n" + INIT_OLD)
    fwd2 = (FWD_OLD, FWD_OLD.replace("self.mlp(hidden_states)", "self.hs_extra(self.mlp(hidden_states))"))
    with edited(sub, fwd2):
        r, dt, rebuilt = reload()
        out = gen()
    record("new_submodule", r["status"] == "committed" and rebuilt and out == base,
           reload_s=round(dt, 3))
    r, dt, rebuilt = reload()
    record("revert_submodule", r["status"] == "committed" and gen() == base)

    # 4. __init__ that raises: rebuild fails -> everything rolled back.
    s3 = llm.collective_rpc(state)[0]
    with edited((INIT_OLD, "        raise RuntimeError('bad init')\n" + INIT_OLD)):
        r, dt, rebuilt = reload()
        out = gen()
    s4 = llm.collective_rpc(state)[0]
    record("bad_init_rollback", r["status"] == "rolled_back" and out == base
           and s4["model_id"] == s3["model_id"], same_model_kept=s4["model_id"] == s3["model_id"])
    r, _, _ = reload()  # file restored == live code -> noop

    # 5. No leak: free memory back to where it started after all rebuilds.
    s5 = llm.collective_rpc(state)[0]
    record("no_leak", abs(s5["alloc_gib"] - s0["alloc_gib"]) < 0.01
           and abs(s5["free_gib"] - s0["free_gib"]) < 0.1,
           alloc_before=s0["alloc_gib"], alloc_after=s5["alloc_gib"],
           free_before=s0["free_gib"], free_after=s5["free_gib"])
    print("SUMMARY", json.dumps({"mode": sys.argv[1], "all_ok": all(c["ok"] for c in checks.values()),
                                 "checks": checks}), flush=True)


if __name__ == "__main__":
    main()
