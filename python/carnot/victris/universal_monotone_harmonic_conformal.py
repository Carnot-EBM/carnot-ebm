"""REQ-VICTRIS-9713: deterministic CPU adaptations of three online methods.

The bounded portfolio, projected quantiles and harmonic replay are local controls.
They do not reproduce the papers' unrestricted coverage or calibration theorems.
Synthetic labels measure fixtures only; the live bot never invents feedback.
"""

from __future__ import annotations

import argparse
from collections.abc import Iterator, Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
import importlib
import json
import math
import os
from pathlib import Path
import re
import sys
import time
from typing import Any
from unittest.mock import patch
import xml.etree.ElementTree as ET

import numpy as np

from carnot.reporting.current_work_receipt import atomic_json, build_current_work_receipt
from carnot.reporting.logit_methods_9126 import ref
from carnot.reporting.primary_publication import publish_primary
from carnot.victris import continual_ledger_verify_conformal as v21
from carnot.victris.rsi_loop import checksum

Json = dict[str, Any]
ROOT = Path(__file__).resolve().parents[3]
NAME = "experiment_9713_v821_victris_universal_monotone_harmonic"
TASK = "exp9713-victris-universal-monotone-harmonic"
CLI = f"scripts/experiments/{NAME}.py"
TEST = "tests/python/test_victris_universal_monotone_harmonic_9713.py"
OWNED = ["python/carnot/victris/universal_monotone_harmonic_conformal.py", CLI]
SPEC = v21.SPEC
SEED = 821713
POLICY = "current_milestone_only_v1"
GENERATIONS = (*v21.GENERATIONS, "v22_exp9713")
TABLES = ("up_ocp_rows", "monotone_nested_rows", "harmonic_calibration_rows")
V21_PATH = "results/" + v21.NAME + ".json"
V21_SHA = "sha256:78d39fce13ae12be33cc6827077d9b8b9e711edc3792880ff741344ae7ec3d18"
v16, eb = v21.v16, v21.eb


def progress(phase: str, completed: int = 0, pending: int = 0) -> None:
    """Flush boundaries so supervised work remains distinguishable from a stall."""
    print(f"[exp9713] phase={phase} completed={completed} pending={pending}", flush=True)


def probability(value: float) -> None:
    """Validate releases before state mutation so bad feedback cannot poison learning."""
    if not math.isfinite(value) or not 0 <= value <= 1:
        raise ValueError("invalid_probability")


class UniversalPortfolioAdapter:
    """Integrate all constant two-asset portfolios under a uniform beta prior.

    Normalized beta-mixture masses avoid exponential wealth underflow. Returns
    encode bounded pinball subgradients, so no tuned learning rate is required.
    """

    def __init__(self, conservative: float = 0.8, aggressive: float = 0.2) -> None:
        probability(conservative)
        probability(aggressive)
        if aggressive > conservative:
            raise ValueError("invalid_threshold_order")
        self.endpoints = (conservative, aggressive)
        self.mass = [1.0]
        self.rounds = 0
        self.gradient_sum = self.linearized_loss = 0.0

    def aggressive_weight(self) -> float:
        """Use only past releases when choosing the next portfolio allocation."""
        return sum(p * (k + 1) / (self.rounds + 2) for k, p in enumerate(self.mass))

    def threshold(self) -> float:
        """Mix risk endpoints with the posterior mean of constant portfolios."""
        b = self.aggressive_weight()
        return (1 - b) * self.endpoints[0] + b * self.endpoints[1]

    def update(self, score: float) -> Json:
        """Report actual linearized regret against the best fixed endpoint in hindsight."""
        probability(score)
        tau = self.threshold()
        gradient = float(score <= tau) - 0.8
        returns = [1 - gradient * (x - 0.5) for x in self.endpoints]
        mass = [0.0] * (self.rounds + 2)
        for k, weight in enumerate(self.mass):
            mass[k] += weight * (self.rounds - k + 1) / (self.rounds + 2) * returns[0]
            mass[k + 1] += weight * (k + 1) / (self.rounds + 2) * returns[1]
        total = sum(mass)
        self.mass = [p / total for p in mass]
        self.rounds += 1
        self.gradient_sum += gradient
        self.linearized_loss += gradient * tau
        return dict(
            threshold=tau,
            aggressive_weight=self.aggressive_weight(),
            linearized_regret=self.linearized_loss
            - min(self.gradient_sum * x for x in self.endpoints),
            rounds=self.rounds,
            coverage_bound_is_guarantee=False,
        )


class MonotoneThresholdGuard:
    """Project joint online quantile proposals onto the nested-band convex set."""

    def __init__(self) -> None:
        self.thresholds = [0.2, 0.5, 0.8]
        self.rounds = 0

    @staticmethod
    def project(values: Sequence[float]) -> list[float]:
        """Pool adjacent violators; sorting would exchange the meanings of risk levels."""
        blocks: list[tuple[float, int]] = []
        for value in values:
            blocks.append((value, 1))
            while len(blocks) > 1 and blocks[-2][0] > blocks[-1][0]:
                right, nr = blocks.pop()
                left, nl = blocks.pop()
                blocks.append(((left * nl + right * nr) / (nl + nr), nl + nr))
        return [max(0.0, min(1.0, mean)) for mean, n in blocks for _ in range(n)]

    def update(self, score: float) -> Json:
        """A scale-free projected step keeps simultaneous quantiles non-crossing."""
        probability(score)
        self.rounds += 1
        proposals = [
            x - (float(score <= x) - q) / math.sqrt(self.rounds)
            for x, q in zip(self.thresholds, (0.2, 0.5, 0.8), strict=True)
        ]
        self.thresholds = self.project(proposals)
        return dict(
            accept_tau=self.thresholds[0],
            escalate_tau=self.thresholds[1],
            reject_tau=self.thresholds[2],
            band_crossings=sum(a > b for a, b in zip(self.thresholds, self.thresholds[1:])),
        )


class HarmonicActionCalibrator:
    """Smooth past one-hot outcomes, then replay the smooth forecasts harmonically.

    Bin residuals prevent opposite errors at different forecasts from cancelling.
    Absolute residuals bound measured calibration, without a population claim.
    """

    def __init__(self) -> None:
        self.outcomes: list[int] = []
        self.smoothed: list[list[float]] = []
        self.bins: list[dict[int, float]] = [{}, {}, {}]
        self.absolute = [0.0] * 3

    def forecast(self) -> list[float]:
        """Harmonic replay weights recent smooth forecasts more strongly."""
        if not self.smoothed:
            return [1 / 3] * 3
        weights = [1 / (len(self.smoothed) - i) for i in range(len(self.smoothed))]
        return [
            sum(w * p[a] for w, p in zip(weights, self.smoothed, strict=True)) / sum(weights)
            for a in range(3)
        ]

    def summary(self) -> Json:
        """Bound each empirical bin error by its accumulated absolute residuals."""
        n = max(1, len(self.outcomes))
        rows = [
            dict(
                action=a,
                calibration_error=sum(abs(v) for v in self.bins[a].values()) / n,
                error_bound=self.absolute[a] / n,
            )
            for a in range(3)
        ]
        return dict(
            per_action_rows=rows,
            pooled_calibration_error=sum(r["calibration_error"] for r in rows) / 3,
            pooled_error_bound=sum(self.absolute) / (3 * n),
            population_guarantee=False,
        )

    def update(self, prediction: Sequence[float], action: int) -> Json:
        """Keep the issued distribution separate from the independently released action."""
        if (
            len(prediction) != 3
            or action not in range(3)
            or any(not math.isfinite(p) or not 0 <= p <= 1 for p in prediction)
            or not math.isclose(sum(prediction), 1)
        ):
            raise ValueError("invalid_action_release")
        for a, p in enumerate(prediction):
            residual = float(a == action) - p
            bucket = min(9, int(p * 10))
            self.bins[a][bucket] = self.bins[a].get(bucket, 0.0) + residual
            self.absolute[a] += abs(residual)
        self.outcomes.append(action)
        weights = [1 / (len(self.outcomes) - i) for i in range(len(self.outcomes))]
        self.smoothed.append(
            [
                sum(w for w, y in zip(weights, self.outcomes, strict=True) if y == a) / sum(weights)
                for a in range(3)
            ]
        )
        return self.summary()


def evaluate_controls() -> Json:
    """Exercise shifted scores and miscalibration without calling fixtures real games."""
    progress("controls_before")
    portfolio_rows, nested_rows, harmonic_rows = [], [], []
    for condition, scores in [("stable", [0.3] * 64), ("shift", [0.1] * 32 + [0.9] * 32)]:
        adapter, guard = UniversalPortfolioAdapter(), MonotoneThresholdGuard()
        portfolio, nested = [], []
        for score in scores:
            portfolio.append(adapter.update(score))
            nested.append(guard.update(score))
        portfolio_rows.append(
            dict(
                paper_arxiv="2602.03168",
                condition=condition,
                trace_rows=portfolio,
                **portfolio[-1],
                passed=all(math.isfinite(r["linearized_regret"]) for r in portfolio),
            )
        )
        nested_rows.append(
            dict(
                paper_arxiv="2605.12668",
                condition=condition,
                trace_rows=nested,
                **nested[-1],
                passed=all(r["band_crossings"] == 0 for r in nested),
            )
        )
    for condition in ("calibrated", "wrong"):
        calibrator = HarmonicActionCalibrator()
        trace = []
        for tick in range(48):
            action = tick % 3
            prediction = [
                float(a == (action if condition == "calibrated" else (action + 1) % 3))
                for a in range(3)
            ]
            trace.append(calibrator.update(prediction, action))
        row = trace[-1]
        harmonic_rows.append(
            dict(
                paper_arxiv="2610.07740",
                condition=condition,
                trace_rows=trace,
                **row,
                passed=(row["pooled_calibration_error"] == 0) == (condition == "calibrated"),
            )
        )
    progress("controls_after")
    return dict(zip(TABLES, (portfolio_rows, nested_rows, harmonic_rows), strict=True))


class VictrisV22UniversalMonotoneHarmonicBot:
    """Keep V21 read-only and adapt only from independently released outcomes."""

    def __init__(self) -> None:
        self.base = v21.VictrisV21ContinualLedgerVerifyBot()
        self.portfolio = UniversalPortfolioAdapter()
        self.nested = MonotoneThresholdGuard()
        self.calibrator = HarmonicActionCalibrator()
        self.last: Json | None = None

    def reset_state(self) -> None:
        """Start each held-out game without outcomes carried over from earlier games."""
        VictrisV22UniversalMonotoneHarmonicBot.__init__(self)

    def observe(self, loss: float, regime: str, covered: bool, correct: bool) -> None:
        """Validate the full release before changing the inherited or local state."""
        probability(loss)
        if (
            self.last is None
            or not regime
            or type(covered) is not bool
            or type(correct) is not bool
        ):
            raise ValueError("invalid_bot_release")
        self.base.observe(loss, regime, covered, correct)
        self.portfolio.update(loss)
        self.nested.update(loss)
        self.calibrator.update(
            self.last["forecast"], 0 if correct and covered else 2 if not correct else 1
        )
        self.last = None

    def decide_with_diagnostics(
        self, obs: Mapping[str, Any], hello: Mapping[str, Any] | None = None
    ) -> Json:
        """Use portfolio risk, nested bands and measured calibration before fallback."""
        if self.last is not None:
            raise ValueError("unreleased_decision")
        candidate = self.base.decide(obs, hello)
        forecast = self.calibrator.forecast()
        risk = min(1.0, 1 - forecast[0] + self.calibrator.summary()["pooled_calibration_error"])
        tau = min(self.portfolio.threshold(), self.nested.thresholds[0])
        decision = (
            "accept"
            if risk <= tau
            else "reject"
            if risk > self.nested.thresholds[2]
            else "escalate"
        )
        self.last = dict(
            turn=candidate if decision == "accept" else eb.VictrisEnergyBot().decide(obs, hello),
            forecast=forecast,
            decision=decision,
            risk=risk,
            portfolio_tau=tau,
            nested_thresholds=list(self.nested.thresholds),
        )
        return dict(self.last)

    def decide(self, obs: Mapping[str, Any], hello: Mapping[str, Any] | None = None) -> Json:
        """Preserve the external turn contract while exposing diagnostics separately."""
        return dict(self.decide_with_diagnostics(obs, hello)["turn"])


def decide(obs: Mapping[str, Any], hello: Mapping[str, Any] | None = None) -> Json:
    """Avoid adaptation when the stateless protocol provides no released labels."""
    return VictrisV22UniversalMonotoneHarmonicBot().decide(obs, hello)


def authenticate_lineage(root: Path) -> Json:
    """Pin V21 evidence bytes without treating an upstream readiness score as a gate."""
    path = root / V21_PATH
    valid = path.is_file() and ref(path)["sha256"] == V21_SHA
    return dict(
        authenticated=valid,
        source_references=[ref(path)] if path.is_file() else [],
        inherited_versions=list(v21.GENERATIONS),
    )


def live_matches() -> Json:
    """When installed, step real ArenaEnv games on fixed untouched held-out seeds."""
    arena = importlib.import_module("arena_sim")
    rows, timings = [], []
    for opponent in ("ts-starter", "random"):
        for seed in range(10000, 10008):
            progress(f"heldout_before_{opponent}_{seed}")
            env = arena.ArenaEnv(opponent)
            obs, _ = env.reset(seed=seed)
            ended = False
            try:
                while not ended:
                    started = time.perf_counter_ns()
                    turn = decide(obs, getattr(env, "_hello", {}))
                    timings.append((time.perf_counter_ns() - started) / 1e6)
                    obs, _, term, trunc, info = env.step(dict(turn, tick=obs["tick"]))
                    ended = term or trunc
                rows.append(dict(opponent=opponent, seed=seed, result=info["end"]["result"]))
            finally:
                env.close()
            progress(f"heldout_after_{opponent}_{seed}")
    return dict(heldout_rows=rows, heldout_matches_played=len(rows), heldout_ticks_ms=timings)


def benchmark(root: Path) -> Json:
    """Replay historical policies, append V22 and fit Elo from measured fixture utilities."""
    progress("benchmark_before")
    bench = dict(v21.benchmark(root))
    bot = VictrisV22UniversalMonotoneHarmonicBot()
    scores, ticks, online = [], [], []
    for item in eb.synthetic_tactical_observations():
        start = time.perf_counter_ns()
        diagnostic = bot.decide_with_diagnostics(item["obs"], {})
        ticks.append((time.perf_counter_ns() - start) / 1e6)
        utility = -float(
            eb.score_candidate_energy(
                eb.extract_candidate_features(
                    eb.sanitize_observation(item["obs"]), diagnostic["turn"]
                ),
                eb.default_energy_params(),
            )
        )
        scores.append(utility)
        loss = float(utility < 0)
        online.append(dict(utility=utility, released_fixture_loss=loss, **diagnostic))
        bot.observe(loss, "synthetic_fixture", utility >= -1, utility >= 0)
    utilities = [*bench["fixture_utility_rows"], scores]
    matchups = []
    for i in range(22):
        for j in range(i + 1, 22):
            delta = np.asarray(utilities[i]) - np.asarray(utilities[j])
            matchups.append(
                dict(
                    player_a=GENERATIONS[i],
                    player_b=GENERATIONS[j],
                    wins_a=int(sum(delta > 1e-10)),
                    wins_b=int(sum(delta < -1e-10)),
                    draws=int(sum(np.abs(delta) <= 1e-10)),
                )
            )
    ratings = v16.v15.fit_fifteen_generation_conformal_elo(GENERATIONS, matchups, seed=SEED)
    bench.update(
        archive_versions=list(GENERATIONS),
        inherited_archive_entries=json.loads((root / V21_PATH).read_bytes())["conformal_elo_rows"],
        fixture_utility_rows=utilities,
        conformal_elo_rows=[
            dict(evidence_scope="synthetic_tactical_fixture_not_arena_sim", **ratings[p])
            for p in GENERATIONS
        ],
        synthetic_matchup_rows=matchups,
        online_replay_rows=online,
        tick_latency_rows=[dict(version_id=GENERATIONS[-1], ticks_ms=ticks)],
    )
    if bench["arena_sim_installed"]:
        bench.update(live_matches())
        ticks.extend(bench["heldout_ticks_ms"])
        bench["tick_latency_rows"].append(
            dict(version_id="v22_heldout", ticks_ms=bench["heldout_ticks_ms"])
        )
    bench["tick_latency_measurements"] = dict(
        mean_tick_ms=float(np.mean(ticks)),
        p99_tick_ms=float(np.percentile(ticks, 99)),
        max_tick_ms=max(ticks),
    )
    bench["within_1000ms_budget"] = all(0 <= t < 1000 for t in ticks)
    progress("benchmark_after")
    return bench


def direct_importers() -> list[str]:
    """Find prior test consumers so new ownership cannot silently omit a caller."""
    return sorted(
        str(p.relative_to(ROOT))
        for p in (ROOT / "tests/python").rglob("test_*.py")
        if p.name != Path(TEST).name and "universal_monotone_harmonic_conformal" in p.read_text()
    )


@contextmanager
def reuse_validation() -> Iterator[None]:
    """Reuse the checked harness with temporary bindings; restore inherited state afterward."""
    with patch.multiple(
        v16,
        ROOT=ROOT,
        NAME=NAME,
        CLI=CLI,
        TEST=TEST,
        OWNED=OWNED,
        SPEC=SPEC,
        TABLES=TABLES,
        direct_importers=direct_importers,
        progress=progress,
        authenticate_lineage=authenticate_lineage,
        evaluate_controls=evaluate_controls,
        benchmark=benchmark,
    ):
        yield


def scope(raw: Path) -> Json:
    """Freeze new commands and all inherited Victris source hashes before doing work."""
    with reuse_validation():
        manifest = dict(v16.scope(raw))
    manifest["code_test_hashes"].extend(
        ref(p)
        for p in sorted((ROOT / "python/carnot/victris").glob("*.py"))
        if p.name != "universal_monotone_harmonic_conformal.py"
    )
    return manifest


def measure(root: Path, raw: Path, date: str) -> Json:
    """Bind measured CPU work to the current process without claiming any model call."""
    progress("measurement_before")
    started = time.monotonic_ns()
    raw.mkdir(parents=True, exist_ok=True)
    manifest, lineage = scope(raw), authenticate_lineage(root)
    phase = time.monotonic_ns()
    controls = evaluate_controls()
    controls_s = (time.monotonic_ns() - phase) / 1e9
    phase = time.monotonic_ns()
    bench = benchmark(root)
    benchmark_s = (time.monotonic_ns() - phase) / 1e9
    receipt = build_current_work_receipt(
        run_id=raw.name,
        owner_pid=os.getpid(),
        events=[],
        inference_substrate="cpu_deterministic_victris_v22",
        inference_substrate_details={
            "work": "universal portfolio, isotonic quantiles, harmonic replay and 22 fixture policies"
        },
        inference_substrate_class="no_model_load",
        execution_venue="host",
        started_monotonic_ns=started,
        ended_monotonic_ns=time.monotonic_ns(),
    )
    atomic_json(raw / "current_work.json", receipt)
    work = dict(
        root=str(root),
        raw=str(raw),
        run_date=date,
        scope=manifest,
        inspection=lineage,
        benchmark=bench,
        **controls,
        current_work_reference=ref(raw / "current_work.json"),
        duration_s=(time.monotonic_ns() - started) / 1e9,
        phase_timings_s=dict(controls_s=controls_s, benchmark_s=benchmark_s),
    )
    atomic_json(raw / "work.json", work)
    progress("measurement_after")
    return work


def qualify(work: Json) -> Json:
    """Run current-code checks and a cold work recomputation before historical health."""
    with reuse_validation():
        return dict(v16.qualify(work))


def receipts_pass(work: Json, validation: Json) -> bool:
    """Authenticate real command exits, log hashes and zero-exclusion SQLite coverage."""
    with patch.multiple(
        v16.lifecycle.prior, e=sys.modules[__name__], CHECKS=work["scope"]["required_check_names"]
    ):
        return bool(v16.lifecycle.prior.receipts_pass(work["scope"], validation))


cold_pass = v21.cold_pass


def health_run(work: Json) -> Json:
    """Bound both health processes to 300 seconds; health never contributes to a gate."""
    progress("health_before")
    raw = Path(work["raw"])
    older = sorted(
        str(p.relative_to(ROOT))
        for p in (ROOT / "tests/python").glob("test_victris*.py")
        if str(p.relative_to(ROOT)) not in {TEST, *work["scope"]["direct_importers"]}
    )
    commands = [
        (
            "older_victris_health",
            [
                str(ROOT / ".venv/bin/pytest"),
                "-n",
                "0",
                "-o",
                "addopts=",
                "--no-cov",
                "-v",
                "--junitxml=" + str(raw / "older_health.xml"),
                *older,
            ],
        ),
        (
            "repository_python_health",
            [
                str(ROOT / ".venv/bin/pytest"),
                "tests/python",
                "-q",
                "--no-cov",
                "--junitxml=" + str(raw / "repository_health.xml"),
            ],
        ),
    ]
    saved = {
        k: os.environ.pop(k)
        for k in list(os.environ)
        if k.startswith("COVERAGE_") or k == "PYTEST_ADDOPTS"
    }
    started = time.monotonic_ns()
    try:
        with ThreadPoolExecutor(max_workers=2) as pool:
            futures = [
                pool.submit(
                    v16.lifecycle.child,
                    name,
                    argv,
                    raw / "health",
                    deadline=300,
                    heartbeat=30,
                    scope="health",
                )
                for name, argv in commands
            ]
            receipts = [future.result() for future in futures]
    finally:
        os.environ.update(saved)
    elapsed = (time.monotonic_ns() - started) / 1e9
    outcomes = []
    for filename, (command_name, _) in zip(
        ("older_health.xml", "repository_health.xml"), commands, strict=True
    ):
        summary: Json = dict(
            report_path=str(raw / filename),
            passed=[],
            failed=[],
            skipped=[],
            report_incomplete=False,
        )
        try:
            for case in ET.parse(raw / filename).iter("testcase"):
                status = (
                    "failed"
                    if case.find("failure") is not None or case.find("error") is not None
                    else "skipped"
                    if case.find("skipped") is not None
                    else "passed"
                )
                summary[status].append(case.get("classname", "") + "::" + case.get("name", ""))
        except (OSError, ET.ParseError):
            summary["report_incomplete"] = True
        logged: set[str] = set()
        if summary["report_incomplete"]:
            log = raw / "health" / (command_name + ".stdout")
            content = log.read_text(errors="replace") if log.is_file() else ""
            for line in content.splitlines():
                node = re.search(r"tests/\S+::\S+", line)
                status_match = re.search(r"\b(PASSED|FAILED|ERROR|SKIPPED)\b", line)
                if node:
                    logged.add(node[0])
                    if status_match:
                        status = {
                            "PASSED": "passed",
                            "FAILED": "failed",
                            "ERROR": "failed",
                            "SKIPPED": "skipped",
                        }[status_match[0]]
                        summary[status].append(node[0])
        summary["ran"] = sorted(
            logged | set(summary["passed"] + summary["failed"] + summary["skipped"])
        )
        summary["interrupted"] = sorted(
            logged - set(summary["passed"] + summary["failed"] + summary["skipped"])
        )
        outcomes.append(summary)
    progress("health_after")
    return dict(
        ran=[argv for _, argv in commands],
        passed=[r["name"] for r in receipts if r["passed"]],
        failed=[r for r in receipts if not r["passed"]],
        timeouts=[r for r in receipts if r["timed_out"]],
        wall_time_s=elapsed,
        receipts=receipts,
        test_outcomes=outcomes,
        historical_test_files=older,
        coverage_env_scrubbed=True,
        affects_gate=False,
    )


def build(work: Json, validation: Json) -> Json:
    """Reduce owned evidence only; historical failures and sub-5ms timings are inert."""
    bench = work["benchmark"]
    live_ok = not bench["arena_sim_installed"] or (
        bench["heldout_matches_played"] == len(bench["heldout_rows"]) > 0
        and all(r["result"] in ("win", "draw", "loss") for r in bench["heldout_rows"])
    )
    checks = [
        dict(check="authenticated_lineage", passed=work["inspection"]["authenticated"]),
        *[
            dict(check=k, passed=bool(work[k]) and all(r["passed"] for r in work[k]))
            for k in TABLES
        ],
        dict(
            check="twenty_two_generations",
            passed=bench["archive_versions"] == list(GENERATIONS)
            and len(bench["conformal_elo_rows"]) == 22,
        ),
        dict(check="zero_preexisting_importers", passed=not work["scope"]["direct_importers"]),
        dict(check="external_1000ms_reply_budget", passed=bench["within_1000ms_budget"] is True),
        dict(check="honest_simulator_evidence", passed=live_ok),
        dict(check="owned_validation", passed=receipts_pass(work, validation)),
        dict(check="cold_replay", passed=cold_pass(work, validation)),
    ]
    ready = int(all(c["passed"] for c in checks))
    cls = ("positive" if bench["arena_sim_installed"] else "null") if ready else "disqualified"
    rows = [dict(mechanism=k, **r) for k in TABLES for r in work[k]]
    phases = dict(
        work["phase_timings_s"],
        validation_s=sum(r.get("duration_s", 0) for r in validation.get("checks", [])),
        cold_replay_s=validation.get("cold_replay", {}).get("duration_s", 0),
        health_run_s=validation.get("health_run", {}).get("wall_time_s", 0),
        publication_s=validation.get("publication_s", 0),
    )
    value: Json = dict(
        schema="carnot.v821_victris_universal_monotone_harmonic.v1",
        experiment_id=9713,
        milestone="2026.12.821",
        task_id=TASK,
        run_date=work["run_date"],
        gate_policy=POLICY,
        duration_s=work["duration_s"]
        + sum(
            phases[k] for k in ("validation_s", "cold_replay_s", "health_run_s", "publication_s")
        ),
        phase_timings_s=phases,
        task_classification="synthesis_only",
        random_seed=SEED,
        MODEL_SPECS=[],
        inference_substrate="cpu_deterministic_victris_v22",
        inference_substrate_class="no_model_load",
        requested_inference_substrate_class="no_model_load",
        generated_tokens=0,
        current_llm_invocations=0,
        verifier_is_oracle=False,
        honest_verdict=f"complete_{cls}_victris_v22_universal_monotone_harmonic",
        verdict_class=cls,
        victris_v22_ready_score=ready,
        required_checks_passed=bool(ready),
        **bench,
        **{k: work[k] for k in TABLES},
        rows=rows,
        per_unit_rows=rows,
        owned_statement_coverage=validation.get("owned_statement_coverage", {}),
        gate_check_summary=checks,
        validation_receipts=validation.get("checks", []),
        validation=validation,
        health_run=validation.get(
            "health_run",
            dict(
                ran=[],
                passed=[],
                failed=[],
                timeouts=[],
                wall_time_s=0,
                coverage_env_scrubbed=True,
                affects_gate=False,
            ),
        ),
        lineage_record=work["inspection"],
        source_references=work["inspection"]["source_references"],
        preconditions_checked=dict(
            lineage_authenticated=work["inspection"]["authenticated"],
            simulator=bench["simulator_receipt"],
            model_loads=0,
        ),
        sample_size_budget=dict(
            intended=len(rows),
            attempted=len(rows),
            completed=len(rows),
            failed=sum(not r["passed"] for r in rows),
            censored=0,
            effective_independent_groups=0,
        ),
        scientific_effect_measured=False,
        flagged_adversarial=False,
        claim_scope="Synthetic CPU control diagnostics and fixture Elo; no arbitrary-shift guarantee, model training or live ladder result.",
        timing_policy="Internal latency is measurement only; external 1000ms reply budget gates. publication_s measures candidate preparation before atomic publication.",
        code_config_hashes=work["scope"]["code_test_hashes"],
        validation_scope_manifest=work["scope"],
        current_work_receipts=[work["current_work_reference"]],
        work_reference=ref(Path(work["raw"]) / "work.json"),
    )
    value["field_principles"] = {
        k: "Measured synthetic evidence or authenticated receipt; health does not gate; no invented matches."
        for k in value
    }
    value["reproducibility_checksum"] = checksum(value)
    return value


def replay_work(path: Path) -> Json:
    """Recompute deterministic controls and policies, checking every frozen operand."""
    with reuse_validation():
        return dict(v16.replay_work(path))


def replay(path: Path) -> Json:
    """Reject changed work or a changed reduction before any artifact can be published."""
    value = json.loads(path.read_bytes())
    reference = value["work_reference"]
    if ref(Path(reference["path"])) != reference:
        raise ValueError("operand_hash")
    replay_work(Path(reference["path"]))
    work = json.loads(Path(reference["path"]).read_bytes())
    if build(work, value["validation"]) != value:
        raise ValueError("reduction_drift")
    return dict(passed=True, replay_passed=True)


def terminal(candidate: Path, logs: Path) -> Json:
    """Run actual adversarial/strict-row scanners and foreign-directory cold replay."""
    with patch.object(v16.lifecycle, "d", sys.modules[__name__]):
        return dict(v16.lifecycle.terminal(candidate, logs))


def main(argv: list[str] | None = None) -> int:
    """Publish only validated primary bytes; tests leave private candidates under raw/."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--date", default="20261202")
    parser.add_argument("--output", type=Path, default=ROOT / "results" / (NAME + ".json"))
    parser.add_argument("--cold-replay", type=Path)
    parser.add_argument("--cold-work", type=Path)
    parser.add_argument("--checks-only", action="store_true")
    args = parser.parse_args(argv)
    progress("start_no_model_load")
    try:
        if args.date != "20261202":
            raise ValueError("run_date")
        if args.cold_work:
            print(json.dumps(replay_work(args.cold_work)), flush=True)
            return 0
        if args.cold_replay:
            print(json.dumps(replay(args.cold_replay)), flush=True)
            return 0
        raw = args.output.absolute().parent / "raw" / NAME / "invocations" / str(time.time_ns())
        work = measure(ROOT, raw, args.date)
        validation = {} if args.checks_only else qualify(work)
        value = build(work, validation)
        if args.checks_only:
            atomic_json(raw / "candidate.json", value)
            return 0
        if not value["victris_v22_ready_score"]:
            atomic_json(raw / "disqualified.json", value)
            progress("owned_validation_failed")
            return 1
        validation["health_run"] = health_run(work)
        progress("publication_before")
        phase = time.monotonic_ns()
        value = build(work, validation)
        atomic_json(raw / "publication_draft.json", value)
        validation["publication_s"] = (time.monotonic_ns() - phase) / 1e9
        value = build(work, validation)
        receipt = publish_primary(args.output, value, lambda p: terminal(p, raw / "terminal"))
        print(json.dumps(receipt), flush=True)
        progress("publication_after")
        return 0
    except (OSError, ValueError, KeyError, TypeError) as error:
        progress("refused:" + str(error))
        return 1
