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

Accepting measures holdout workloads (other shapes, never shown per trial)
and refuses a change that makes them slower; with `commit` the accepted
change is committed to the source repository. `profile` tells where the
time goes (Python functions per process, GPU kernels per worker).

Every trial and accept is appended to the journal (JSON lines), with when it
started and ended and the idle time before it (the caller's time).

A candidate that crashes the engine (or needs a restart to apply) costs a
restart: the engine is recreated on the code on disk. A trial that does not
finish within `timeout_s` (a loop, a deadlock) has its engine killed and
restarted: verdict "timeout".

    python -m vllm_hotswap.rsi --model Qwen/Qwen3-0.6B --port 8765
    curl -X POST localhost:8765/trial -d '{"diff": "..."}'
"""

from __future__ import annotations

import contextlib
import dataclasses
import fnmatch
import json
import logging
import math
import os
import random
import re
import subprocess
import tempfile
import threading
import time
import traceback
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

#: Measured only when a trial is accepted, never shown per trial: other
#: request shapes (lengths drawn per request from [lo, hi]) and other tokens,
#: so an optimization tuned to the trial workloads shows up here.
DEFAULT_HOLDOUT = [
    {"name": "holdout_mixed", "num_prompts": 48, "input_len": [16, 1536],
     "output_len": [16, 256]},
    {"name": "holdout_chat", "num_prompts": 96, "input_len": [128, 512],
     "output_len": [32, 128]},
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
    #: Largest |logprob(candidate) - logprob(reference)| of a reference token
    #: (the floor: the tolerance is max(logprob_tol, noise_mult x the
    #: reference's own run-to-run difference)).
    logprob_tol: float = 0.1
    noise_mult: float = 3.0
    #: Runs of the reference at startup to measure its run-to-run difference.
    reference_runs: int = 4
    #: Under torch.compile, also compile the baseline afresh at startup and
    #: count its difference as noise: every recompile in a trial has it.
    recompile_noise: bool = True
    #: Most positions where the candidate's top-1 token changed, near ties
    #: (top-1 within logprob_tol of the reference token) not counted.
    max_flips: int = 0
    workloads: list[dict] = dataclasses.field(
        default_factory=lambda: [dict(w) for w in DEFAULT_WORKLOADS])
    #: Accept refuses a trial whose holdout time gets worse ([] disables).
    holdout: list[dict] = dataclasses.field(
        default_factory=lambda: [dict(w) for w in DEFAULT_HOLDOUT])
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


#: Files the running engine has already read: a change loads, but changes
#: nothing until the engine is built again.
STARTUP_ONLY = ("vllm/config/", "vllm/engine/arg_utils.py", "vllm/envs.py")
#: Files of the frontend process (the LLM object), which is not reloaded.
FRONTEND = ("vllm/entrypoints/", "vllm/v1/engine/llm_engine.py",
            "vllm/v1/engine/async_llm.py", "vllm/v1/engine/input_processor.py",
            "vllm/v1/engine/output_processor.py", "vllm/v1/engine/core_client.py")


def notes_for(files) -> list[str]:
    """Why some changed files cannot make a difference to the live engine."""
    out = []
    for rel in sorted(files):
        if rel.startswith(STARTUP_ONLY):
            out.append(f"{rel}: read when the engine is built (configuration, "
                       "arguments, environment); the running engine keeps what it "
                       "started with: pass restart=true to run it in a new engine")
        elif rel.startswith(FRONTEND):
            out.append(f"{rel}: runs in the frontend process, which is not "
                       "reloaded; this change has no effect here")
    return out


#: Engine arguments a candidate cannot change: they define what is served
#: (model, numerics, memory share), not how fast.
FIXED_ARGS = ("model", "tokenizer", "revision", "dtype", "quantization",
              "kv_cache_dtype", "load_format", "gpu_memory_utilization",
              "max_model_len", "seed", "tensor_parallel_size",
              "pipeline_parallel_size", "data_parallel_size")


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
                 restart_on_required: bool = True, confirm: bool = True,
                 timeout_s: float | None = None, commit: bool = False,
                 budget_s: float | None = None, refresh_s: float = 300.0) -> None:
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
        #: Commit accepted trials to the git repository at the source root.
        self.commit = commit
        self.head = self._git_head() if commit else None
        self._timer: threading.Timer | None = None
        #: The candidate (trial id) whose engine arguments or startup-time
        #: code the live process was started with; None: the baseline's.
        self._proc: str | None = None
        self.llm = None
        t = time.perf_counter()
        self._start_engine()
        self.timings["startup_s"] = time.perf_counter() - t
        t = time.perf_counter()
        self._prepare_eval()
        self.reference = self._teacher_forced()
        self.reference_noise = max(
            (self._compare_logprobs(self.reference, self._teacher_forced())
             for _ in range(max(1, self.spec.reference_runs - 1))),
            key=lambda c: c["max_abs"])
        if self.spec.recompile_noise and self._compiled():
            self._restart("compiling the baseline afresh to measure "
                          "compile-to-compile noise", fresh_compile=True)
            self.restarts = 0
            again = self._compare_logprobs(self.reference, self._teacher_forced())
            self.reference_noise["recompile_max_abs"] = again["max_abs"]
            if again["max_abs"] > self.reference_noise["max_abs"]:
                self.reference_noise.update(again, recompile_max_abs=again["max_abs"])
        #: A candidate's logprobs may move this much: what the baseline itself
        #: varies by (batching, timing) times noise_mult, at least logprob_tol.
        self.tolerance = round(max(self.spec.logprob_tol, self.spec.noise_mult
                                   * self.reference_noise["max_abs"]), 6)
        self.timings["reference_s"] = time.perf_counter() - t
        if self.reference_noise["max_abs"] > 0:
            logger.warning(
                "rsi: the reference does not reproduce itself (max logprob "
                "difference %.3g between two identical runs): outputs depend on "
                "batching or timing here, so the correctness gate can fail at "
                "random; set VLLM_BATCH_INVARIANT=1 (tolerance now %.3g)",
                self.reference_noise["max_abs"], self.tolerance)
        #: A trial re-measures the baseline first when it is older than this:
        #: GPU speed drifts by about the noise band within minutes.
        self.refresh_s = refresh_s
        t = time.perf_counter()
        self._set_base(self._measure())
        self.timings["baseline_perf_s"] = time.perf_counter() - t
        t = time.perf_counter()
        self.base_holdout = self.start_holdout = self._measure(self._holdout)
        self._holdout_at = time.time()
        self.timings["holdout_s"] = time.perf_counter() - t
        #: A trial (or accept, profile) taking longer is killed: the engine
        #: restarts on the baseline. Default: generous against startup.
        self.timeout_s = timeout_s or max(300.0, 3 * self.timings["startup_s"] + 10 * (
            self.timings["baseline_perf_s"] + self.timings["holdout_s"]))
        #: When the last call ended: the gap to the next one is the caller's
        #: (the agent's) time.
        self._last_end = self._ready = time.time()
        #: The caller's time budget (seconds from ready), reported back.
        self.budget_s = budget_s
        logger.info("rsi: ready (startup %.1fs, reference %.1fs, baseline %.1fs), "
                    "reference noise %s", self.timings["startup_s"],
                    self.timings["reference_s"], self.timings["baseline_perf_s"],
                    self.reference_noise)

    # ---------------------------------------------------------------- engine

    def _start_engine(self, kwargs: dict | None = None) -> None:
        from vllm import LLM

        from .client import watch_engine_death

        mark = _stderr_offset()
        try:
            self.llm = LLM(self.model, **(self.llm_kwargs if kwargs is None else kwargs))
        except Exception as e:
            # the cause is only in the engine process's log
            if cause := _engine_errors(mark):
                raise RuntimeError(f"{cause}\n({type(e).__name__}: {e})") from e
            raise
        watch_engine_death(self.llm.llm_engine.engine_core)

    @contextlib.contextmanager
    def _engine_lock(self):
        """The lock, with an engine running (an earlier start may have failed)."""
        with self.lock:
            if self.llm is None:
                self._restore()
                self._restart("no engine is running")
            yield

    def _restart(self, why: str, kwargs: dict | None = None,
                 owner: str | None = None, fresh_compile: bool = False) -> float:
        """Recreate the engine on the code on disk (with the baseline's engine
        arguments unless `kwargs`; `owner`: the candidate they belong to;
        fresh_compile: neither load nor save torch.compile artifacts)."""
        logger.warning("rsi: restarting the engine: %s", why)
        self._disarm()  # the restart itself is not the candidate's time
        t = time.perf_counter()
        old, self.llm = self.llm, None
        if old is not None:
            try:
                old.llm_engine.engine_core.shutdown()
            except Exception:
                logger.exception("rsi: shutting down the old engine")
            del old
        import gc

        gc.collect()
        self._proc = owner
        saved = os.environ.get("VLLM_DISABLE_COMPILE_CACHE")
        if fresh_compile:  # read by the engine process it starts
            os.environ["VLLM_DISABLE_COMPILE_CACHE"] = "1"
        try:
            self._start_engine(kwargs)
        finally:
            if fresh_compile:
                if saved is None:
                    os.environ.pop("VLLM_DISABLE_COMPILE_CACHE", None)
                else:
                    os.environ["VLLM_DISABLE_COMPILE_CACHE"] = saved
        self.restarts += 1
        return time.perf_counter() - t

    def _config(self, candidate: dict) -> tuple[dict, bool]:
        """The engine arguments a candidate runs with, and whether it needs
        its own engine process (new arguments, or restart=True for code
        read only when the engine is built)."""
        llm = candidate.get("llm") or {}
        if not isinstance(llm, dict):
            raise CandidateError("llm must be an object of LLM(...) arguments")
        if fixed := sorted(set(llm) & set(FIXED_ARGS)):
            raise CandidateError(f"these engine arguments are fixed: {fixed}")
        return {**self.llm_kwargs, **llm}, bool(llm) or bool(candidate.get("restart"))

    def _load(self, files: dict, kwargs: dict, restart: bool, owner: str) -> dict:
        """Get the live engine onto the candidate on disk: a reload, or a new
        process when the candidate needs one. A process started for one
        candidate is never reused for another: its configuration would leak."""
        if restart:
            if self._proc == owner and self._alive():  # still this candidate's
                return {"status": "noop", "action": "none"}
            try:
                # changed code compiles afresh: a cached artifact of the
                # baseline must not stand in for it
                self._restart("the candidate runs with its own configuration",
                              kwargs, owner, fresh_compile=bool(files))
                return {"status": "committed", "action": "restart"}
            except Exception as e:  # it does not start: back to the baseline
                tb = traceback.format_exc()
                self._restore()
                self._restart("the candidate's engine did not start")
                return {"status": "rolled_back", "action": "restart",
                        "errors": [f"{type(e).__name__}: {e}"[:2000]],
                        "phases": {"start": [{"role": "engine start", "traceback": tb}]}}
        if self._proc is not None:
            self._restore()
            self._restart("back to the baseline configuration")
            self._put(files)
        return self.reload()

    def _compiled(self) -> bool:
        cfg = getattr(self.llm.llm_engine, "vllm_config", None)
        return bool(cfg and int(cfg.compilation_config.mode) != 0
                    and not cfg.model_config.enforce_eager)

    def _to_base(self) -> dict:
        """The baseline on the live engine (the baseline is on disk)."""
        if self._proc is None:
            return self.reload()
        self._restart("back to the baseline configuration")
        return {"status": "committed", "action": "restart"}

    def _engine_procs(self) -> list:
        res = getattr(self.llm.llm_engine.engine_core, "resources", None)
        return list(getattr(getattr(res, "engine_manager", None), "processes", []))

    def _exit_codes(self) -> list:
        return [p.exitcode for p in self._engine_procs() if p.exitcode is not None]

    def _kill_engine(self) -> None:
        """Kill the engine-core processes and their workers. Threads waiting
        on the engine then raise EngineDeadError (watch_engine_death)."""
        import psutil

        procs = self._engine_procs()
        if not procs:
            logger.error("rsi: the engine runs in this process: cannot kill it")
            return
        for p in procs:
            try:
                root = psutil.Process(p.pid)
                victims = root.children(recursive=True) + [root]
            except psutil.NoSuchProcess:
                continue
            for v in victims:
                with contextlib.suppress(psutil.NoSuchProcess):
                    v.kill()
        self.llm.llm_engine.engine_core.resources.engine_dead = True

    @contextlib.contextmanager
    def _deadline(self):
        """Kill the engine if the block runs longer than timeout_s (a
        candidate that loops or deadlocks). Yields an Event set on timeout."""
        fired = threading.Event()

        def fire() -> None:
            fired.set()
            logger.error("rsi: no result after %.0fs: killing the engine", self.timeout_s)
            self._kill_engine()

        self._timer = threading.Timer(self.timeout_s, fire)
        self._timer.daemon = True
        self._timer.start()
        try:
            yield fired
        finally:
            self._disarm()

    def _disarm(self) -> None:
        if self._timer is not None:
            self._timer.cancel()
            self._timer = None

    def _utility(self, name: str, *args: Any) -> Any:
        client = self.llm.llm_engine.engine_core
        core = getattr(client, "engine_core", None)
        if core is not None and hasattr(core, name):  # in-process engine
            return getattr(core, name)(*args)
        return client.call_utility(name, *args)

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
        elif candidate.get("llm") or candidate.get("restart"):
            files = {}
        else:
            raise CandidateError("a candidate needs 'files', 'diff' or 'llm'")
        if not files and not candidate.get("llm") and not candidate.get("restart"):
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
        vocab = min(getattr(tok, "vocab_size", 32000), 32000)
        self._workloads = _requests(self.spec.workloads, random.Random(0), vocab)
        self._holdout = _requests(self.spec.holdout, random.Random(1), vocab)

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
                          and top - lc > getattr(self, "tolerance", self.spec.logprob_tol))
                n += 1
        return {"max_abs": round(max(diffs), 6) if diffs else 0.0,
                "mean_abs": round(sum(diffs) / len(diffs), 6) if diffs else 0.0,
                "flips": flips, "worst_at": worst[1], "positions": n}

    def _correctness(self) -> dict:
        res = self._compare_logprobs(self.reference, self._teacher_forced())
        res["tolerance"] = self.tolerance
        res["pass"] = (res["max_abs"] <= self.tolerance
                       and res["flips"] <= self.spec.max_flips)
        return res

    def _run(self, w: dict, reqs: list) -> float:
        """One pass of a workload from a cold prefix cache: seconds."""
        from vllm import SamplingParams

        sps = [SamplingParams(max_tokens=n, temperature=0, ignore_eos=True)
               for _, n in reqs]
        self.llm.reset_prefix_cache()
        t = time.perf_counter()
        outs = self.llm.generate([p for p, _ in reqs], sps, use_tqdm=False)
        dt = time.perf_counter() - t
        bad = [o.outputs[0].finish_reason for o in outs
               if o.outputs[0].finish_reason not in ("length", "stop")]
        if bad:
            raise RuntimeError(f"workload {w['name']}: requests finished with {bad[0]}")
        return dt

    def _measure(self, workloads: list | None = None) -> dict:
        """Per workload: median seconds over `repeats` runs and its noise
        (relative half-range of the runs)."""
        out = {}
        for w, reqs in self._workloads if workloads is None else workloads:
            times = []
            for i in range(self.spec.warmup + self.spec.repeats):
                dt = self._run(w, reqs)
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
        with self._engine_lock():
            files = self._files_of(candidate)
            self._put(files)
            try:
                r = self.reload(dry_run=True)
            finally:
                self._restore()
            predicted = r.get("predicted_action") or (
                "restart" if r.get("restart_required") else None)
            if self._config(candidate)[1]:
                predicted = "restart"

            out = {"status": r["status"], "predicted_action": predicted,
                   "modules": r.get("effective", r.get("modules", [])),
                   "errors": _errors(r), "warnings": r.get("warnings", [])}
            if notes := notes_for(files):
                out["notes"] = notes
            return out

    def trial(self, candidate: dict, *, expect: str = "same", perf: bool = True,
              label: str | None = None) -> dict:
        """Apply, evaluate, and put the baseline back on disk.

        expect: "same" (the default: an optimization or refactor must keep
        the reference logprobs within tolerance) or "any" (numerics may change:
        correctness is reported but does not fail the trial).
        """
        if expect not in ("same", "any"):
            raise CandidateError(f"expect must be 'same' or 'any': {expect!r}")
        with self._engine_lock():
            tid = uuid.uuid4().hex[:10]
            res: dict[str, Any] = {"id": tid, "label": label, "time": _now(),
                                   "expect": expect, **self._started()}
            t0 = time.perf_counter()
            timings = res["timings"] = {}
            files = self._files_of(candidate)
            kwargs, restart = self._config(candidate)
            res["files"] = sorted(files)
            if candidate.get("llm"):
                res["llm"] = candidate["llm"]
            if restart:
                res["restart"] = True
            elif notes := notes_for(files):
                res["notes"] = notes
            load = (files, kwargs, restart, tid)
            self._put(files)
            try:
                with self._deadline() as fired:
                    self._run_trial(res, timings, expect, perf, load)
                if fired.is_set():
                    res["verdict"] = "timeout"
                    res["error"] = (f"no result after {self.timeout_s:.0f}s (a loop or "
                                    "deadlock?): the engine was killed and restarted "
                                    "on the baseline")
                    res.pop("traceback", None)
                    if not self._alive():
                        timings["restart_s"] = round(self._restart_baseline(), 3)
            finally:
                self._restore()
                if (res.get("verdict") in ("incorrect", "crashed")
                        and "restart_s" not in timings):
                    self._leak_check(res, timings)
                timings["total_s"] = round(time.perf_counter() - t0, 3)
                self._ended(res)
            self.trials[tid] = {"files": files, "kwargs": kwargs, "restart": restart,
                                "perf": res.get("perf_raw"),
                                "perf_summary": res.get("perf"), "label": label,
                                "verdict": res["verdict"]}
            while len(self.trials) > 64:
                self.trials.pop(next(iter(self.trials)))
            res.pop("perf_raw", None)
            self._journal(res)
            logger.info("rsi: trial %s %s: %s in %.1fs", tid, label or "",
                        res["verdict"], timings["total_s"])
            return res

    def _run_trial(self, res: dict, timings: dict, expect: str, perf: bool,
                   load: tuple) -> None:
        t = time.perf_counter()
        try:
            r = self._load(*load)
        except Exception as e:  # the engine died while reloading
            r = {"status": "failed", "errors": [f"{type(e).__name__}: {e}"]}
        timings["apply_s"] = round(time.perf_counter() - t, 3)
        res["reload"] = {k: r.get(k) for k in ("status", "action", "modules",
                                                "effective", "warnings", "txn")
                         if r.get(k) is not None}
        if errs := _errors(r):
            res["reload"]["errors"] = errs
        self._details(res, r)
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
            if codes := self._exit_codes():
                res["error"] = f"the engine process exited (exit codes {codes})"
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
                if time.time() - self._base_at > self.refresh_s:
                    self._refresh(load, timings)
                t = time.perf_counter()
                raw = self._measure()
                timings["perf_s"] = round(time.perf_counter() - t, 3)
                res["perf_raw"] = raw
                res["perf"] = compare_perf(self.base_perf, raw, self.spec.min_effect)
            res["verdict"] = verdict(gate, res.get("perf"))
            if res["verdict"] == "better" and self.confirm:
                t = time.perf_counter()
                self._restore()
                self._to_base()
                self._set_base(self._measure())
                timings["confirm_s"] = round(time.perf_counter() - t, 3)
                res["perf"] = compare_perf(self.base_perf, raw, self.spec.min_effect)
                res["perf"]["_overall"]["fresh_baseline"] = True
                res["verdict"] = verdict(gate, res["perf"])
        except Exception as e:
            res["error"] = f"{type(e).__name__}: {e}"[:4000]
            res["verdict"] = "crashed"
            if not self._alive():
                if codes := self._exit_codes():
                    res["error"] += f" (engine exit codes {codes})"
                timings["restart_s"] = round(self._restart_baseline(), 3)
            else:  # probation rolled the candidate back: the step's traceback
                self._details(res, r, probation=True)

    def _refresh(self, load: tuple, timings: dict) -> None:
        """Measure the stale baseline again, then load the candidate back
        (only for a candidate that passed the correctness gate)."""
        t = time.perf_counter()
        self._restore()
        self._to_base()
        self._set_base(self._measure())
        self._put(load[0])
        if (r := self._load(*load)).get("status") not in ("committed", "noop"):
            raise RuntimeError(f"reloading the candidate after the baseline: {_errors(r)}")
        timings["rebaseline_s"] = round(time.perf_counter() - t, 3)

    def _leak_check(self, res: dict, timings: dict) -> None:
        """After a candidate that changed the outputs or raised: load the
        baseline again and check its outputs. A reload restores code, not
        state the candidate changed at run time (a global library setting,
        an attribute on a live object); when the baseline no longer matches
        the reference, the engine restarts so later trials start clean."""
        if self._proc is not None:  # its own process: the next one is new
            return
        t = time.perf_counter()
        try:
            clean = (self._alive()
                     and self.reload().get("status") in ("committed", "noop")
                     and self._correctness()["pass"])
        except Exception:
            clean = False
        if not clean:
            res["leaked_state"] = ("the baseline code did not reproduce the reference "
                                   "after this candidate: the engine was restarted")
            timings["restart_s"] = round(self._restart(
                "the candidate left state behind"), 3)
        timings["leak_check_s"] = round(time.perf_counter() - t, 3)

    def _set_base(self, perf: dict) -> None:
        self.base_perf = perf
        self._base_at = time.time()

    def _details(self, res: dict, r: dict, probation: bool = False) -> None:
        """The tracebacks of a failed reload (per process), or of the step
        that raised while the candidate was on probation."""
        tbs = [f"[{x.get('role')}] {x['traceback']}"
               for out in r.get("phases", {}).values() for x in out
               if isinstance(x, dict) and x.get("traceback")]
        if probation:
            with contextlib.suppress(Exception):
                lf = self._utility("hotswap_state").get("last_probation_failure") or {}
                if lf.get("txn") == r.get("txn") and lf.get("traceback"):
                    tbs += [f"[worker rank {w.get('rank')}] {w['traceback']}"
                            for w in lf.get("worker_tracebacks") or []]
                    tbs.append(f"[step] {lf['traceback']}")
        if tbs:
            res["traceback"] = "\n".join(tbs[:3])[-12000:]

    def _started(self) -> dict:
        now = time.time()
        return {"started": round(now, 3), "idle_s": round(now - self._last_end, 3)}

    def _clock(self) -> dict:
        elapsed = time.time() - self._ready
        out = {"elapsed_s": round(elapsed)}
        if self.budget_s:
            out["budget_left_s"] = round(self.budget_s - elapsed)
        return out

    def _ended(self, res: dict) -> None:
        self._last_end = time.time()
        res["ended"] = round(self._last_end, 3)
        res.update(self._clock())

    def _restart_baseline(self) -> float:
        self._restore()
        self._base_at = 0.0  # the engine died: measure the baseline again
        return self._restart("the candidate crashed the engine")

    def accept(self, trial_id: str, cold: bool = False, force: bool = False) -> dict:
        """Make a trial's code the new baseline (on disk and live). Its speed
        becomes the new perf baseline; the correctness reference stays the
        one from startup, so accepted changes cannot drift step by step.

        The holdout workloads are measured first: a trial that makes them
        slower is refused ("rejected_holdout"; force=True accepts anyway).
        With commit=True the change is committed to the source repository.

        cold: also start a fresh vLLM process on the code now on disk and
        check it generates the same greedy tokens as this engine (catches
        state the hot reload kept from the old code; tens of seconds, and the
        GPU must fit a second engine)."""
        with self._engine_lock():
            tr = self.trials.get(trial_id)
            if tr is None:
                raise CandidateError(f"unknown trial {trial_id}")
            if tr["verdict"] in ("crashed", "rejected", "timeout"):
                raise CandidateError(f"trial {trial_id} was {tr['verdict']}")
            tr["id"] = trial_id
            out: dict[str, Any] = {"id": trial_id, "event": "accept", "time": _now(),
                                   **self._started()}
            self._put(tr["files"])
            try:
                with self._deadline() as fired:
                    try:
                        self._accept(tr, out, force)
                    except Exception as e:  # the engine died
                        out.update(status="failed", error=f"{type(e).__name__}: {e}"[:4000])
                if fired.is_set():
                    out.update(status="timeout", error=f"no result after "
                               f"{self.timeout_s:.0f}s: restarted on the baseline")
            finally:
                if out.get("status") != "accepted":
                    self._restore()
                    if not self._alive():
                        self._restart_baseline()
            if out["status"] == "accepted":
                if cold:
                    out["cold"] = self._cold_check()
                if self.commit:
                    out["commit"] = self._git_commit(trial_id, tr)
            self._ended(out)
            self._journal(out)
            return out

    def _accept(self, tr: dict, out: dict, force: bool) -> None:
        if self._holdout and time.time() - self._holdout_at > self.refresh_s:
            # drift alone must not refuse an accept: a stale baseline first
            t = time.perf_counter()
            self._restore()
            self._to_base()
            self.base_holdout, self._holdout_at = self._measure(self._holdout), time.time()
            self._put(tr["files"])
            out["holdout_refresh_s"] = round(time.perf_counter() - t, 3)
        t = time.perf_counter()
        r = self._load(tr["files"], tr["kwargs"], tr["restart"], tr["id"])
        out["apply_s"] = round(time.perf_counter() - t, 3)
        if r.get("status") not in ("committed", "noop"):
            out.update(status="failed", errors=_errors(r))
            return
        if self._holdout:
            t = time.perf_counter()
            raw = self._measure(self._holdout)
            out["holdout_s"] = round(time.perf_counter() - t, 3)
            out["holdout"] = compare_perf(self.base_holdout, raw, self.spec.min_effect)
            # the whole history: accepted code against the code at startup
            out["holdout_vs_start"] = compare_perf(
                self.start_holdout, raw, 0.0)["_overall"]["time_ratio"]
            if verdict(None, out["holdout"]) == "worse" and not force:
                out["status"] = "rejected_holdout"
                return
            self.base_holdout, self._holdout_at = raw, time.time()
        for rel in tr["files"]:  # the candidate on disk is the baseline now
            self.baseline.pop(rel, None)
        if tr["restart"]:  # its process and arguments are the baseline's now
            self.llm_kwargs, self._proc = tr["kwargs"], None
            out["llm"] = self.llm_kwargs
        # measured on exactly this code
        self._set_base(tr.get("perf") or self._measure())
        out["status"] = "accepted"

    def _git(self, *args: str) -> str:
        env = {**os.environ, "GIT_AUTHOR_NAME": "vllm-hotswap rsi",
               "GIT_AUTHOR_EMAIL": "rsi@localhost", "GIT_COMMITTER_NAME": "vllm-hotswap rsi",
               "GIT_COMMITTER_EMAIL": "rsi@localhost"}
        r = subprocess.run(["git", *args], cwd=self.root, env=env, text=True,
                           capture_output=True)
        if r.returncode:
            raise RuntimeError(f"git {args[0]}: {r.stderr.strip()}")
        return r.stdout.strip()

    def _git_head(self) -> str:
        top = self._git("rev-parse", "--show-toplevel")
        if os.path.realpath(top) != self.root:
            raise ValueError(f"commit=True needs a git repository at {self.root} "
                             f"(found {top})")
        return self._git("rev-parse", "HEAD")

    def _git_commit(self, trial_id: str, tr: dict) -> str:
        paths = sorted(tr["files"])
        perf = (tr.get("perf_summary") or {}).get("_overall", {})
        msg = (f"rsi: accept {tr.get('label') or trial_id}\n\ntrial {trial_id}, "
               f"verdict {tr['verdict']}, time ratio {perf.get('time_ratio')}")
        if tr["restart"]:  # engine arguments are not files: record them here
            msg += f"\nengine arguments: {json.dumps(tr['kwargs'], sort_keys=True)}"
        if paths:
            self._git("add", "-A", "--", *paths)
        if paths and self._git("status", "--porcelain", "--", *paths):
            self._git("commit", "-q", "-m", msg, "--", *paths)
        elif tr["restart"]:
            self._git("commit", "-q", "--allow-empty", "-m", msg)
        self.head = self._git("rev-parse", "HEAD")
        return self.head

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

    def profile(self, candidate: dict | None = None, workload: str | None = None,
                rows: int = 25) -> dict:
        """Where the time goes in one run of a trial workload (the first by
        default), on the baseline or on a candidate: Python functions in the
        engine-core process and on the workers, GPU kernels per worker, each
        with the operation and vLLM line that launched it, and the operations
        ranked by the GPU time of their kernels."""
        with self._engine_lock():
            names = [w["name"] for w, _ in self._workloads]
            name = workload or names[0]
            if name not in names:
                raise CandidateError(f"unknown workload {name!r}: {names}")
            w, reqs = self._workloads[names.index(name)]
            files = self._files_of(candidate) if candidate else {}
            kwargs, restart = self._config(candidate or {})
            self._put(files)
            out: dict[str, Any] = {"workload": name, "code": "candidate" if candidate
                                   else "baseline", **self._started()}
            try:
                with self._deadline() as fired:
                    r = (self._load(files, kwargs, restart, f"profile-{uuid.uuid4().hex[:6]}") if candidate
                         else self._to_base())
                    if r.get("status") not in ("committed", "noop"):
                        out.update(error="the code did not load", errors=_errors(r))
                        self._details(out, r)
                    else:
                        self._run(w, reqs)  # warm up
                        # the same run without the profilers (cProfile slows
                        # Python down about 2x, so wall_s overstates the CPU)
                        out["unprofiled_s"] = round(self._run(w, reqs), 4)
                        self._utility("hotswap_profile", "start", rows)
                        try:
                            out["wall_s"] = round(self._run(w, reqs), 4)
                        finally:
                            prof = self._utility("hotswap_profile", "stop", rows)
                        out["engine"] = prof.get("engine")
                        out["workers"] = prof.get("workers")
                        self._attribute(w, reqs, out["workers"] or [], rows)
                if fired.is_set():
                    out["error"] = f"no result after {self.timeout_s:.0f}s"
            except Exception as e:
                out["error"] = f"{type(e).__name__}: {e}"[:4000]
            finally:
                self._restore()
                if not self._alive():
                    self._restart_baseline()
                self._ended(out)
            return out

    def _attribute(self, w: dict, reqs: list, workers: list, rows: int) -> None:
        """Run the workload once more, eagerly, recording which operation and
        vLLM line launched each kernel; label the timed kernels with it."""
        self._utility("hotswap_profile", "attrib_start", rows)
        try:
            # a slice of it: with a stack per operation, a whole run records so
            # many host events that the profiler drops every GPU kernel (256
            # requests: 530k events, no kernels). Larger batches may pick other
            # kernels than this slice: those stay unattributed
            self._run(w, [(p, min(n, 4)) for p, n in reqs[:64]])
        finally:
            att = self._utility("hotswap_profile", "attrib_stop", rows)
        for wk, at in zip(workers, att.get("workers") or []):
            if not isinstance(wk, dict) or not isinstance(at, dict) or not at.get("ok"):
                continue
            wk["ops"] = at["ops"]
            for k in wk.get("kernels", []):
                if src := at["launched_by"].get(k["name"]):
                    k["launched_by"] = src

    def rebaseline(self) -> dict:
        """Measure the baseline speed again (GPU clocks drift): goes back to
        the baseline code first."""
        with self._engine_lock():
            self._restore()
            r = self._to_base()
            self._set_base(self._measure())
            if self._holdout:
                self.base_holdout = self._measure(self._holdout)
                self._holdout_at = time.time()
            return {"reload": r.get("status"),
                    "perf": {k: {"median_s": round(v["median_s"], 5),
                                 "noise": round(v["noise"], 4)}
                             for k, v in self.base_perf.items()}}

    def status(self) -> dict:
        return {"model": self.model, "root": self.root, "allow": self.allow,
                "deny": self.deny, "restarts": self.restarts, "commit": self.head,
                **self._clock(),
                "timeout_s": round(self.timeout_s, 1),
                "tolerance": self.tolerance, "llm": self.llm_kwargs,
                "baseline_age_s": round(time.time() - self._base_at),
                "workloads": [w["name"] for w, _ in self._workloads],
                "timings": {k: round(v, 3) for k, v in self.timings.items()},
                "reference_noise": self.reference_noise,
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
            with contextlib.suppress(Exception):
                self.llm.llm_engine.engine_core.shutdown()


def _stderr_offset() -> int | None:
    """Where this process's stderr file ends: engine processes log there."""
    try:
        return os.lseek(2, 0, os.SEEK_END) if os.path.isfile("/proc/self/fd/2") else None
    except OSError:
        return None


def _engine_errors(mark: int | None, limit: int = 1500) -> str:
    """The error lines engine processes logged to stderr since `mark`: the
    root cause of a failed start is only there."""
    if mark is None:
        return ""
    with open("/proc/self/fd/2", "rb") as f:
        f.seek(mark)
        lines = f.read(8 << 20).decode(errors="replace").splitlines()
    errs = [ln.split("] ", 1)[-1] if "] " in ln else ln for ln in lines
            if ln.startswith("(EngineCore") and " ERROR " in ln]
    causes = [ln for ln in errs if re.match(r"[\w.]+(Error|Exception)\b", ln)]
    return "\n".join(causes[-3:] or errs[-10:])[-limit:]


def _requests(specs: list[dict], rng: random.Random, vocab: int) -> list:
    """(workload, [(prompt, output length)]); a length given as [lo, hi] is
    drawn per request."""
    def pick(v):
        return rng.randint(*v) if isinstance(v, (list, tuple)) else v

    out = []
    for w in specs:
        reqs = []
        for _ in range(w["num_prompts"]):
            ids = [rng.randrange(100, vocab) for _ in range(pick(w["input_len"]))]
            reqs.append(({"prompt_token_ids": ids}, pick(w["output_len"])))
        out.append((w, reqs))
    return out


def _errors(report: dict) -> list[str]:
    return [str(e.get("error", e)) if isinstance(e, dict) else str(e)
            for e in report.get("errors", [])][:5]


# ------------------------------------------------------------------ server

def serve(rt: Runtime, host: str, port: int) -> None:
    """JSON over HTTP: POST /trial, /preview, /accept, /profile, /rebaseline;
    GET /status."""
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
                                                      cold=body.get("cold", False),
                                                      force=body.get("force", False)))
                if self.path == "/profile":
                    opts = {k: body.pop(k) for k in ("workload", "rows") if k in body}
                    return self._reply(200, rt.profile(body or None, **opts))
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
    ap.add_argument("--timeout", type=float, help="seconds per trial (default: "
                    "from the startup time)")
    ap.add_argument("--budget", type=float,
                    help="the caller's time budget in seconds: results report what is left")
    ap.add_argument("--refresh", type=float, default=300.0,
                    help="re-measure the baseline before a trial when it is older "
                    "than this many seconds")
    ap.add_argument("--commit", action="store_true",
                    help="commit accepted trials (the source root is a git repo)")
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
                 deny=a.deny, journal=a.journal, timeout_s=a.timeout, commit=a.commit,
                 budget_s=a.budget, refresh_s=a.refresh)
    serve(rt, a.host, a.port)


if __name__ == "__main__":
    main()
