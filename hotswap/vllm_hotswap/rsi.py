"""Trial runtime for RSI loops: try candidate code changes on one live engine.

An optimization loop (an agent, a search) proposes many candidate edits to
vLLM; most are rejected. Each round here is one call::

    rt = Runtime("Qwen/Qwen3-0.6B", llm_kwargs={...})
    res = rt.trial({"diff": "<git diff>"})      # or {"files": {path: text}}
    if res["verdict"] == "better":
        rt.accept(res["id"])

`trial` writes the candidate to disk, hot-reloads it into the engine, checks
correctness against a fixed reference, measures speed against a baseline with
its noise, then puts the baseline sources back on disk. The engine keeps
running the candidate until the next trial ("lazy revert"): the next reload
goes from this candidate straight to the next one, one reload per trial
instead of two, and accepting the trial just measured costs nothing.

Correctness is teacher-forced: the reference completions (greedy, from the
code at startup) are fed back as prompts with `prompt_logprobs`, so every
position is compared even where a free-running generation would diverge. The
same batch runs every time, so the baseline reproduces itself exactly (checked
at startup and reported as `reference_noise`).

Speed: fixed synthetic workloads (decode-heavy and prefill-heavy by default),
the prefix cache reset before each run, each run repeated; a change counts
only when it is larger than the baseline's own spread (`noise`) and
`min_effect`.

Edits are confined to `allow` (globs relative to the source root, the
directory holding the `vllm` package) minus `deny`: the evaluation and this
package cannot be edited by a candidate.

Every trial is appended to the journal (JSON lines).

A candidate that crashes the engine (or needs a restart to apply) costs a
restart: the engine is recreated on the code on disk.

    python -m vllm_hotswap.rsi --model Qwen/Qwen3-0.6B --port 8765
    curl -X POST localhost:8765/trial -d '{"diff": "..."}'
"""

from __future__ import annotations

import dataclasses
import fnmatch
import json
import logging
import math
import os
import random
import subprocess
import tempfile
import threading
import time
import uuid
from typing import Any

logger = logging.getLogger("vllm.hotswap")

DEFAULT_PROMPTS = [
    "The capital of France is",
    "def quicksort(arr):",
    "In 1969, the first humans to walk on the Moon",
    "Explain why the sky is blue in simple terms:",
    "Translate to German: The weather is nice today.",
    "1, 1, 2, 3, 5, 8, 13,",
    "The three laws of thermodynamics are",
    "SELECT name, COUNT(*) FROM orders",
]

DEFAULT_WORKLOADS = [
    # many sequences decoding: scheduler, sampler, decode attention, graphs
    {"name": "decode", "num_prompts": 64, "input_len": 64, "output_len": 128},
    # long prompts, one token out: prefill attention, GEMMs, chunking
    {"name": "prefill", "num_prompts": 64, "input_len": 1024, "output_len": 1},
]

#: Reload options for trials: no background compile (the engine is idle
#: between trials, so the total time counts, not the pause), and a probation
#: that lasts until the next reload, so a step raising during the evaluation
#: rolls the candidate back instead of killing the engine.
TRIAL_RELOAD = {"background_compile": False, "probation_steps": 1 << 40,
                "probation_s": 1e9, "inflight": "abort"}


@dataclasses.dataclass
class EvalSpec:
    prompts: list[str] = dataclasses.field(default_factory=lambda: list(DEFAULT_PROMPTS))
    #: Length of the reference completions (teacher-forced positions per prompt).
    max_tokens: int = 32
    #: Largest |logprob(candidate) - logprob(reference)| of a reference token.
    logprob_tol: float = 0.1
    #: Most positions where the candidate's top-1 token changed, near ties
    #: (top-1 within logprob_tol of the reference token) not counted.
    max_flips: int = 0
    workloads: list[dict] = dataclasses.field(
        default_factory=lambda: [dict(w) for w in DEFAULT_WORKLOADS])
    repeats: int = 5
    warmup: int = 1
    #: Smallest relative change in time that counts (below it: "same").
    min_effect: float = 0.02

    @classmethod
    def from_dict(cls, d: dict | None) -> EvalSpec:
        d = dict(d or {})
        known = {f.name for f in dataclasses.fields(cls)}
        if unknown := set(d) - known:
            raise ValueError(f"unknown eval options: {sorted(unknown)}")
        return cls(**d)


class CandidateError(ValueError):
    """The candidate cannot be applied (bad diff, path not allowed)."""


def _now() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%S")


def _median(xs: list[float]) -> float:
    s = sorted(xs)
    n = len(s)
    return s[n // 2] if n % 2 else (s[n // 2 - 1] + s[n // 2]) / 2


def compare_perf(base: dict, cand: dict, min_effect: float) -> dict:
    """Per workload: relative time change of the candidate (negative is
    faster), the noise band, and whether the change exceeds it."""
    out: dict[str, Any] = {}
    logs = []
    for name, b in base.items():
        c = cand.get(name)
        if c is None:
            continue
        rel = c["median_s"] / b["median_s"] - 1
        band = max(min_effect, 2 * b["noise"], 2 * c["noise"])
        verdict = "same" if abs(rel) <= band else ("faster" if rel < 0 else "slower")
        out[name] = {"base_s": round(b["median_s"], 5), "cand_s": round(c["median_s"], 5),
                     "change": round(rel, 4), "noise": round(band, 4), "verdict": verdict}
        logs.append(math.log(c["median_s"] / b["median_s"]))
    if logs:
        # geometric mean of the time ratios: < 1 is faster overall
        out["_overall"] = {"time_ratio": round(math.exp(sum(logs) / len(logs)), 4)}
    return out


def verdict(correct: dict | None, perf: dict | None) -> str:
    """incorrect / better / worse / mixed / same (/ unmeasured)."""
    if correct is not None and not correct.get("pass", False):
        return "incorrect"
    if not perf:
        return "unmeasured"
    v = {p["verdict"] for k, p in perf.items() if not k.startswith("_")}
    if "faster" in v and "slower" not in v:
        return "better"
    if "slower" in v and "faster" not in v:
        return "worse"
    if "slower" in v:
        return "mixed"
    return "same"


class Runtime:
    """One live engine and the baseline code it is compared against."""

    def __init__(self, model: str, llm_kwargs: dict | None = None,
                 eval_spec: dict | EvalSpec | None = None,
                 allow: list[str] | None = None, deny: list[str] | None = None,
                 journal: str | None = None, reload_options: dict | None = None,
                 restart_on_required: bool = True, confirm: bool = True) -> None:
        import vllm

        self.model = model
        self.llm_kwargs = dict(llm_kwargs or {})
        self.spec = (eval_spec if isinstance(eval_spec, EvalSpec)
                     else EvalSpec.from_dict(eval_spec))
        self.root = os.path.dirname(os.path.dirname(os.path.realpath(vllm.__file__)))
        self.allow = allow or ["vllm/**.py"]
        self.deny = (deny or []) + ["vllm_hotswap/**"]
        self.journal_path = journal
        self.reload_options = {**TRIAL_RELOAD, **(reload_options or {})}
        self.restart_on_required = restart_on_required
        #: Re-measure the baseline before reporting "better" (speed drifts)
        self.confirm = confirm
        self.lock = threading.Lock()
        #: path relative to root -> baseline text, for every file a trial touched
        self.baseline: dict[str, str] = {}
        #: trial id -> {"files": {path: text}, ...}, the last few
        self.trials: dict[str, dict] = {}
        self.restarts = 0
        self.timings: dict[str, float] = {}
        t = time.perf_counter()
        self._start_engine()
        self.timings["startup_s"] = time.perf_counter() - t
        t = time.perf_counter()
        self._prepare_eval()
        self.reference = self._teacher_forced()
        again = self._teacher_forced()
        self.reference_noise = self._compare_logprobs(self.reference, again)
        self.timings["reference_s"] = time.perf_counter() - t
        if self.reference_noise["max_abs"] > 0:
            logger.warning(
                "rsi: the reference does not reproduce itself (max logprob "
                "difference %.3g between two identical runs): outputs depend on "
                "batching or timing here, so the correctness gate can fail at "
                "random; set VLLM_BATCH_INVARIANT=1", self.reference_noise["max_abs"])
        t = time.perf_counter()
        self.base_perf = self._measure()
        self.timings["baseline_perf_s"] = time.perf_counter() - t
        logger.info("rsi: ready (startup %.1fs, reference %.1fs, baseline %.1fs), "
                    "reference noise %s", self.timings["startup_s"],
                    self.timings["reference_s"], self.timings["baseline_perf_s"],
                    self.reference_noise)

    # ---------------------------------------------------------------- engine

    def _start_engine(self) -> None:
        from vllm import LLM

        from .client import watch_engine_death

        self.llm = LLM(self.model, **self.llm_kwargs)
        watch_engine_death(self.llm.llm_engine.engine_core)

    def _restart(self, why: str) -> float:
        """Recreate the engine on the code on disk."""
        logger.warning("rsi: restarting the engine: %s", why)
        t = time.perf_counter()
        try:
            self.llm.llm_engine.engine_core.shutdown()
        except Exception:
            logger.exception("rsi: shutting down the old engine")
        del self.llm
        import gc

        gc.collect()
        self._start_engine()
        self.restarts += 1
        return time.perf_counter() - t

    def _alive(self) -> bool:
        core = self.llm.llm_engine.engine_core
        return not getattr(core, "engine_dead", False) and not getattr(
            getattr(core, "resources", None), "engine_dead", False)

    def reload(self, **options: Any) -> dict:
        from .client import hot_reload

        r = hot_reload(self.llm, **{**self.reload_options, **options})
        return r[0] if isinstance(r, list) else r

    # ------------------------------------------------------------ candidates

    def _check_path(self, rel: str) -> str:
        rel = os.path.normpath(rel)
        if rel.startswith("..") or os.path.isabs(rel):
            raise CandidateError(f"{rel}: outside the source root")
        if not any(fnmatch.fnmatch(rel, p) for p in self.allow):
            raise CandidateError(f"{rel}: not in allow {self.allow}")
        if any(fnmatch.fnmatch(rel, p) for p in self.deny):
            raise CandidateError(f"{rel}: denied ({self.deny})")
        return rel

    def _read(self, rel: str) -> str | None:
        path = os.path.join(self.root, rel)
        if not os.path.exists(path):
            return None
        with open(path) as f:
            return f.read()

    def _write(self, rel: str, text: str | None) -> None:
        path = os.path.join(self.root, rel)
        if text is None:
            if os.path.exists(path):
                os.remove(path)
            return
        with open(path, "w") as f:
            f.write(text)

    def _files_of(self, candidate: dict) -> dict[str, str | None]:
        """The candidate as {relative path: new text (None: delete)} against
        the baseline."""
        if "files" in candidate:
            files = {self._check_path(p): t for p, t in candidate["files"].items()}
        elif "diff" in candidate:
            files = self._apply_diff(candidate["diff"])
        else:
            raise CandidateError("a candidate needs 'files' or 'diff'")
        if not files:
            raise CandidateError("the candidate changes no file")
        return files

    def _apply_diff(self, diff: str) -> dict[str, str | None]:
        """Apply a unified diff (git diff, paths relative to the source root)
        to a scratch copy of the baseline files it touches."""
        if not diff.endswith("\n"):
            diff += "\n"
        with tempfile.TemporaryDirectory(prefix="hotswap-rsi-") as tmp:
            numstat = subprocess.run(
                ["git", "apply", "--numstat", "-"], input=diff, text=True,
                capture_output=True, cwd=tmp)
            if numstat.returncode:
                raise CandidateError(f"bad diff: {numstat.stderr.strip()}")
            paths = [self._check_path(line.split("\t", 2)[2])
                     for line in numstat.stdout.splitlines() if line.count("\t") >= 2]
            for rel in paths:
                text = self.baseline.get(rel, self._read(rel))
                if text is not None:
                    os.makedirs(os.path.dirname(os.path.join(tmp, rel)), exist_ok=True)
                    with open(os.path.join(tmp, rel), "w") as f:
                        f.write(text)
            out = subprocess.run(["git", "apply", "--whitespace=nowarn", "-"],
                                 input=diff, text=True, capture_output=True, cwd=tmp)
            if out.returncode:
                raise CandidateError(f"the diff does not apply: {out.stderr.strip()}")
            files = {}
            for rel in paths:
                p = os.path.join(tmp, rel)
                files[rel] = open(p).read() if os.path.exists(p) else None
            return files

    def _put(self, files: dict[str, str | None]) -> None:
        """Write the candidate over the baseline (remembering the baseline)."""
        for rel, text in files.items():
            if rel not in self.baseline:
                base = self._read(rel)
                if base is None and text is None:
                    continue
                self.baseline[rel] = base
            self._write(rel, text)

    def _restore(self) -> None:
        """Baseline sources back on disk (the engine keeps the candidate until
        the next reload)."""
        for rel, text in self.baseline.items():
            if self._read(rel) != text:
                self._write(rel, text)

    # ------------------------------------------------------------- evaluate

    def _prepare_eval(self) -> None:
        from vllm import SamplingParams

        tok = self.llm.get_tokenizer()
        self._prompt_ids = [tok.encode(p) for p in self.spec.prompts]
        gen = self.llm.generate(
            [{"prompt_token_ids": ids} for ids in self._prompt_ids],
            SamplingParams(max_tokens=self.spec.max_tokens, temperature=0,
                           ignore_eos=True), use_tqdm=False)
        self._completions = [list(o.outputs[0].token_ids) for o in gen]
        rng = random.Random(0)
        vocab = min(getattr(tok, "vocab_size", 32000), 32000)
        self._workloads = []
        for w in self.spec.workloads:
            prompts = [{"prompt_token_ids": [rng.randrange(100, vocab)
                                             for _ in range(w["input_len"])]}
                       for _ in range(w["num_prompts"])]
            self._workloads.append((w, prompts))

    def _teacher_forced(self) -> list[list[tuple[float, int, float]]]:
        """(logprob, rank, top-1 logprob) of every reference completion token,
        given the prompt and the reference tokens before it."""
        from vllm import SamplingParams

        self.llm.reset_prefix_cache()
        seqs = [p + c for p, c in zip(self._prompt_ids, self._completions)]
        outs = self.llm.generate(
            [{"prompt_token_ids": s} for s in seqs],
            SamplingParams(max_tokens=1, temperature=0, prompt_logprobs=1),
            use_tqdm=False)
        res = []
        for o, p, s in zip(outs, self._prompt_ids, seqs):
            if o.outputs and o.outputs[0].finish_reason not in ("length", "stop"):
                raise RuntimeError(f"request finished with {o.outputs[0].finish_reason}")
            lp = o.prompt_logprobs
            res.append([(lp[i][s[i]].logprob, lp[i][s[i]].rank,
                         max(x.logprob for x in lp[i].values()))
                        for i in range(len(p), len(s))])
        return res

    def _compare_logprobs(self, ref, cand) -> dict:
        diffs, flips, n = [], 0, 0
        worst = (0.0, None)
        for pi, (r, c) in enumerate(zip(ref, cand)):
            for ti, ((lr, rr, _), (lc, rc, top)) in enumerate(zip(r, c)):
                d = abs(lc - lr) if math.isfinite(lc) else float("inf")
                diffs.append(d)
                if d > worst[0]:
                    worst = (d, {"prompt": pi, "token": ti})
                # the reference token won or lost top-1, and not by a near tie
                flips += ((rr == 1) != (rc == 1)
                          and top - lc > self.spec.logprob_tol)
                n += 1
        return {"max_abs": round(max(diffs), 6) if diffs else 0.0,
                "mean_abs": round(sum(diffs) / len(diffs), 6) if diffs else 0.0,
                "flips": flips, "worst_at": worst[1], "positions": n}

    def _correctness(self) -> dict:
        res = self._compare_logprobs(self.reference, self._teacher_forced())
        res["pass"] = (res["max_abs"] <= self.spec.logprob_tol
                       and res["flips"] <= self.spec.max_flips)
        return res

    def _measure(self) -> dict:
        """Per workload: median seconds over `repeats` runs and its noise
        (relative half-range of the runs)."""
        from vllm import SamplingParams

        out = {}
        for w, prompts in self._workloads:
            sp = SamplingParams(max_tokens=w["output_len"], temperature=0,
                                ignore_eos=True)
            times = []
            for i in range(self.spec.warmup + self.spec.repeats):
                self.llm.reset_prefix_cache()
                t = time.perf_counter()
                outs = self.llm.generate(prompts, sp, use_tqdm=False)
                dt = time.perf_counter() - t
                bad = [o.outputs[0].finish_reason for o in outs
                       if o.outputs[0].finish_reason not in ("length", "stop")]
                if bad:
                    raise RuntimeError(f"workload {w['name']}: requests finished "
                                       f"with {bad[0]}")
                if i >= self.spec.warmup:
                    times.append(dt)
            med = _median(times)
            out[w["name"]] = {"median_s": med, "runs_s": [round(t, 5) for t in times],
                              "noise": (max(times) - min(times)) / 2 / med}
        return out

    # ---------------------------------------------------------------- trial

    def preview(self, candidate: dict) -> dict:
        """What applying the candidate would take (no GPU work, nothing
        applied): the predicted action and the changed modules."""
        with self.lock:
            files = self._files_of(candidate)
            self._put(files)
            try:
                r = self.reload(dry_run=True)
            finally:
                self._restore()
            predicted = r.get("predicted_action") or (
                "restart" if r.get("restart_required") else None)
            return {"status": r["status"], "predicted_action": predicted,
                    "modules": r.get("effective", r.get("modules", [])),
                    "errors": _errors(r), "warnings": r.get("warnings", [])}

    def trial(self, candidate: dict, *, expect: str = "same", perf: bool = True,
              label: str | None = None) -> dict:
        """Apply, evaluate, and put the baseline back on disk.

        expect: "same" (the default: an optimization or refactor must keep
        the reference logprobs within tolerance) or "any" (numerics may change:
        correctness is reported but does not fail the trial).
        """
        if expect not in ("same", "any"):
            raise CandidateError(f"expect must be 'same' or 'any': {expect!r}")
        with self.lock:
            tid = uuid.uuid4().hex[:10]
            res: dict[str, Any] = {"id": tid, "label": label, "time": _now(),
                                   "expect": expect}
            t0 = time.perf_counter()
            timings = res["timings"] = {}
            files = self._files_of(candidate)
            res["files"] = sorted(files)
            self._put(files)
            try:
                self._run_trial(res, timings, expect, perf)
            finally:
                self._restore()
                timings["total_s"] = round(time.perf_counter() - t0, 3)
            self.trials[tid] = {"files": files, "perf": res.get("perf_raw"),
                                "verdict": res["verdict"]}
            while len(self.trials) > 64:
                self.trials.pop(next(iter(self.trials)))
            res.pop("perf_raw", None)
            self._journal(res)
            logger.info("rsi: trial %s %s: %s in %.1fs", tid, label or "",
                        res["verdict"], timings["total_s"])
            return res

    def _run_trial(self, res: dict, timings: dict, expect: str, perf: bool) -> None:
        t = time.perf_counter()
        try:
            r = self.reload()
        except Exception as e:  # the engine died while reloading
            r = {"status": "failed", "errors": [f"{type(e).__name__}: {e}"]}
        timings["apply_s"] = round(time.perf_counter() - t, 3)
        res["reload"] = {k: r.get(k) for k in ("status", "action", "modules",
                                                "effective", "warnings", "txn")
                         if r.get(k) is not None}
        if errs := _errors(r):
            res["reload"]["errors"] = errs
        phases = {}
        for out in r.get("phases", {}).values():
            for x in out:
                for k, v in (x.get("timings") or {}).items():
                    phases[k] = round(max(phases.get(k, 0.0), v), 3)
        if phases:
            res["reload"]["timings"] = phases
        if any(x.get("compile_reused") for x in r.get("phases", {}).get("finalize", [])):
            res["reload"]["compile_reused"] = True
        status = r.get("status")
        if r.get("frozen"):  # an earlier rollback was not clean
            timings["restart_s"] = round(self._restart("reloads are frozen"), 3)
            res["reload"]["action"] = "restart"
        elif r.get("restart_required") and self.restart_on_required:
            timings["restart_s"] = round(self._restart("the candidate needs a restart"), 3)
            res["reload"]["action"] = "restart"
        elif status == "failed" or not self._alive():
            res["verdict"] = "crashed"
            timings["restart_s"] = round(self._restart_baseline(), 3)
            return
        elif status not in ("committed", "noop"):
            # rolled_back: applied, then raised in the rehearsal or the probe
            res["verdict"] = "crashed" if status == "rolled_back" else "rejected"
            return
        try:
            t = time.perf_counter()
            res["correctness"] = self._correctness()
            timings["correctness_s"] = round(time.perf_counter() - t, 3)
            gate = res["correctness"] if expect == "same" else None
            if perf and (gate is None or gate["pass"]):
                t = time.perf_counter()
                raw = self._measure()
                timings["perf_s"] = round(time.perf_counter() - t, 3)
                res["perf_raw"] = raw
                res["perf"] = compare_perf(self.base_perf, raw, self.spec.min_effect)
            res["verdict"] = verdict(gate, res.get("perf"))
            if res["verdict"] == "better" and self.confirm:
                t = time.perf_counter()
                self._restore()
                self.reload()
                self.base_perf = self._measure()
                timings["confirm_s"] = round(time.perf_counter() - t, 3)
                res["perf"] = compare_perf(self.base_perf, raw, self.spec.min_effect)
                res["perf"]["_overall"]["fresh_baseline"] = True
                res["verdict"] = verdict(gate, res["perf"])
        except Exception as e:
            res["error"] = f"{type(e).__name__}: {e}"[:2000]
            res["verdict"] = "crashed"
            if not self._alive():
                timings["restart_s"] = round(self._restart_baseline(), 3)
            # else: probation rolled the candidate back (the step raised)

    def _restart_baseline(self) -> float:
        self._restore()
        return self._restart("the candidate crashed the engine")

    def accept(self, trial_id: str, cold: bool = False) -> dict:
        """Make a trial's code the new baseline (on disk and live). Its speed
        becomes the new perf baseline; the correctness reference stays the
        one from startup, so accepted changes cannot drift step by step.

        cold: also start a fresh vLLM process on the code now on disk and
        check it generates the same greedy tokens as this engine (catches
        state the hot reload kept from the old code; tens of seconds, and the
        GPU must fit a second engine)."""
        with self.lock:
            tr = self.trials.get(trial_id)
            if tr is None:
                raise CandidateError(f"unknown trial {trial_id}")
            if tr["verdict"] in ("crashed", "rejected"):
                raise CandidateError(f"trial {trial_id} was {tr['verdict']}")
            for rel, text in tr["files"].items():
                self._write(rel, text)
                self.baseline.pop(rel, None)
            t = time.perf_counter()
            r = self.reload()
            out = {"id": trial_id, "status": r.get("status"), "time": _now(),
                   "event": "accept", "apply_s": round(time.perf_counter() - t, 3)}
            if r.get("status") not in ("committed", "noop"):
                out["errors"] = _errors(r)
            # measured on exactly this code
            self.base_perf = tr.get("perf") or self._measure()
            if cold:
                out["cold"] = self._cold_check()
            self._journal(out)
            return out

    def _cold_check(self) -> dict:
        from vllm import SamplingParams

        from .coldcheck import cold_run, compare

        t = time.perf_counter()
        sp = SamplingParams(max_tokens=self.spec.max_tokens, temperature=0,
                            ignore_eos=True)
        hot = [list(o.outputs[0].token_ids) for o in self.llm.generate(
            self.spec.prompts, sp, use_tqdm=False)]
        try:
            cold = cold_run(self.model, self.spec.prompts, self.spec.max_tokens,
                            self.llm_kwargs)
            res = compare(hot, cold)
        except Exception as e:
            res = {"match": False, "error": f"{type(e).__name__}: {e}"[-2000:]}
        res["seconds"] = round(time.perf_counter() - t, 1)
        return res

    def rebaseline(self) -> dict:
        """Measure the baseline speed again (GPU clocks drift): goes back to
        the baseline code first."""
        with self.lock:
            self._restore()
            r = self.reload()
            self.base_perf = self._measure()
            return {"reload": r.get("status"),
                    "perf": {k: {"median_s": round(v["median_s"], 5),
                                 "noise": round(v["noise"], 4)}
                             for k, v in self.base_perf.items()}}

    def status(self) -> dict:
        return {"model": self.model, "root": self.root, "allow": self.allow,
                "deny": self.deny, "restarts": self.restarts,
                "timings": {k: round(v, 3) for k, v in self.timings.items()},
                "reference_noise": self.reference_noise,
                "baseline_files_touched": sorted(self.baseline),
                "base_perf": {k: {"median_s": round(v["median_s"], 5),
                                  "noise": round(v["noise"], 4)}
                              for k, v in self.base_perf.items()},
                "eval": dataclasses.asdict(self.spec)}

    def _journal(self, entry: dict) -> None:
        if not self.journal_path:
            return
        with open(self.journal_path, "a") as f:
            f.write(json.dumps(entry, default=str) + "\n")

    def close(self) -> None:
        with self.lock:
            self._restore()
            try:
                self.llm.llm_engine.engine_core.shutdown()
            except Exception:
                pass


def _errors(report: dict) -> list[str]:
    return [str(e.get("error", e)) if isinstance(e, dict) else str(e)
            for e in report.get("errors", [])][:5]


# ------------------------------------------------------------------ server

def serve(rt: Runtime, host: str, port: int) -> None:
    """JSON over HTTP: POST /trial, /preview, /accept, /rebaseline; GET /status."""
    from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

    class Handler(BaseHTTPRequestHandler):
        def _reply(self, code: int, body: Any) -> None:
            data = json.dumps(body, default=str).encode()
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def do_GET(self) -> None:  # noqa: N802
            if self.path == "/status":
                return self._reply(200, rt.status())
            self._reply(404, {"error": "unknown path"})

        def do_POST(self) -> None:  # noqa: N802
            n = int(self.headers.get("Content-Length") or 0)
            try:
                body = json.loads(self.rfile.read(n) or b"{}")
                if self.path == "/trial":
                    opts = {k: body.pop(k) for k in ("expect", "perf", "label")
                            if k in body}
                    return self._reply(200, rt.trial(body, **opts))
                if self.path == "/preview":
                    return self._reply(200, rt.preview(body))
                if self.path == "/accept":
                    return self._reply(200, rt.accept(body["id"],
                                                      cold=body.get("cold", False)))
                if self.path == "/rebaseline":
                    return self._reply(200, rt.rebaseline())
                self._reply(404, {"error": "unknown path"})
            except (CandidateError, KeyError, ValueError) as e:
                self._reply(400, {"error": f"{type(e).__name__}: {e}"})
            except Exception as e:
                logger.exception("rsi: %s failed", self.path)
                self._reply(500, {"error": f"{type(e).__name__}: {e}"})

        def log_message(self, fmt: str, *args: Any) -> None:
            logger.debug("rsi http: " + fmt, *args)

    srv = ThreadingHTTPServer((host, port), Handler)
    logger.info("rsi: serving on http://%s:%d", host, port)
    print(f"RSI_READY http://{host}:{port}", flush=True)
    try:
        srv.serve_forever()
    finally:
        rt.close()


def main(argv: list[str] | None = None) -> None:
    import argparse

    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--model", required=True)
    ap.add_argument("--llm", default="{}", help="LLM(...) keyword arguments, JSON")
    ap.add_argument("--eval", default="{}", help="EvalSpec fields, JSON or @file")
    ap.add_argument("--allow", nargs="*", help="globs of editable files (vllm/**.py)")
    ap.add_argument("--deny", nargs="*", default=[])
    ap.add_argument("--journal", default="rsi_journal.jsonl")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8765)
    a = ap.parse_args(argv)
    ev = a.eval
    if ev.startswith("@"):
        ev = open(ev[1:]).read()
    logging.basicConfig(level=logging.INFO)
    import signal
    import sys

    # stopping the server puts the baseline sources back (serve's finally)
    signal.signal(signal.SIGTERM, lambda *_: sys.exit(0))
    rt = Runtime(a.model, json.loads(a.llm), json.loads(ev), allow=a.allow,
                 deny=a.deny, journal=a.journal)
    serve(rt, a.host, a.port)


if __name__ == "__main__":
    main()
