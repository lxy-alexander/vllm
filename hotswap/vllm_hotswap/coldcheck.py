"""Cold verification: do not trust hot state.

Starts a fresh vLLM process that imports the current code from scratch, runs
the same greedy prompts, and compares token ids with what the hot-reloaded
engine produced. A mismatch means live state masked a difference (or the swap
missed something) and the hot result must not be trusted.

    python -m vllm_hotswap.coldcheck '<json spec>'   # used internally
"""

from __future__ import annotations

import json
import subprocess
import sys
from typing import Any


def cold_run(model: str, prompts: list[str], max_tokens: int,
             llm_kwargs: dict | None = None, env: dict | None = None,
             timeout: float = 1800) -> list[list[int]]:
    spec = {"model": model, "prompts": prompts, "max_tokens": max_tokens,
            "llm_kwargs": llm_kwargs or {}}
    proc = subprocess.run(
        [sys.executable, "-m", "vllm_hotswap.coldcheck", json.dumps(spec)],
        capture_output=True, text=True, timeout=timeout, env=env,
    )
    for line in reversed(proc.stdout.splitlines()):
        if line.startswith("COLD_RESULT "):
            return json.loads(line[len("COLD_RESULT "):])
    raise RuntimeError(f"cold run failed:\n{proc.stdout[-2000:]}\n{proc.stderr[-4000:]}")


def compare(hot: list[list[int]], cold: list[list[int]]) -> dict[str, Any]:
    mismatches = []
    for i, (h, c) in enumerate(zip(hot, cold, strict=True)):
        if list(h) != list(c):
            first = next((j for j, (a, b) in enumerate(zip(h, c)) if a != b), min(len(h), len(c)))
            mismatches.append({"prompt": i, "first_diff_token": first})
    return {"match": not mismatches, "mismatches": mismatches}


def _main(spec: dict) -> None:
    from vllm import LLM, SamplingParams

    llm = LLM(spec["model"], **spec["llm_kwargs"])
    sp = SamplingParams(max_tokens=spec["max_tokens"], temperature=0, ignore_eos=True)
    outs = llm.generate(spec["prompts"], sp, use_tqdm=False)
    print("COLD_RESULT " + json.dumps([list(o.outputs[0].token_ids) for o in outs]),
          flush=True)


if __name__ == "__main__":
    _main(json.loads(sys.argv[1]))
