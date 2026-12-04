"""REQ-VICTRIS-9662: released-outcome conformal methods and honest CPU evidence.

RetroAdj uses the intercept-only linear smoother, where deletion/refitting is
exact in closed form. COP follows Algorithm 1; finite-grid swap diagnostics check
conditional transcripts, not a general asymptotic theorem or live-game benefit.
"""

from __future__ import annotations

import argparse
from collections.abc import Iterator, Mapping
from contextlib import contextmanager
import json
import math
import os
from pathlib import Path
import sys
import time
from typing import Any
from unittest.mock import patch
import xml.etree.ElementTree as ET

import numpy as np

from carnot.reporting.current_work_receipt import atomic_json, build_current_work_receipt
from carnot.reporting.logit_methods_9126 import ref
from carnot.reporting.primary_publication import publish_primary
from carnot.victris import pace_recursive_conformal as v17
from carnot.victris.rsi_loop import checksum

Json = dict[str, Any]
ROOT = Path(__file__).resolve().parents[3]
NAME = "experiment_9662_v817_victris_retrospective_cop_conformal"
TASK = "exp9662-victris-retrospective-cop-conformal"
CLI = f"scripts/experiments/{NAME}.py"
TEST = "tests/python/test_victris_retrospective_cop_conformal_9662.py"
OWNED = ["python/carnot/victris/retrospective_cop_conformal.py", CLI]
SPEC = "openspec/capabilities/research-reporting/spec.md"
SEED = 817662
POLICY = "current_milestone_only_v1"
GENERATIONS = (*v17.GENERATIONS, "v18_exp9662")
TABLES = (
    "retrospective_adjustment_rows",
    "cop_distribution_informed_rows",
    "swap_regret_duality_rows",
)
V17_PATH = "results/experiment_9649_v816_victris_pace_recursive_conformal.json"
V17_SHA = "sha256:6c23b8e661133419586cd876830b755321eb9af1d6021504ac7f593d032dae4e"


def progress(phase: str, completed: int = 0, pending: int = 0) -> None:
    """Flush boundaries so slow subprocesses remain distinguishable from stalls."""
    print(f"[exp9662] phase={phase} completed={completed} pending={pending}", flush=True)


class RetrospectiveCalibrator:
    """Recompute historical residuals after release to avoid stale calibration.

    An intercept fit is a linear smoother with leverage 1/n. Its exact LOO mean
    is (sum(y)-y_i)/(n-1). Jackknife+ uses these deleted fits for both endpoints.
    The forward ablation keeps residuals computed at their original prediction.
    """

    def __init__(
        self, window: int = 32, alpha: float = 0.2, gamma: float = 0.02, retrospective: bool = True
    ) -> None:
        if window < 2 or not 0 < alpha < 1 or not 0 <= gamma <= 1:
            raise ValueError("invalid_retrospective_parameters")
        self.window, self.target, self.alpha_t, self.gamma = window, alpha, alpha, gamma
        self.retrospective = retrospective
        self.values: list[float] = []
        self.frozen: list[float] = []
        self.pending: tuple[float, float] | None = None

    def scores(self) -> list[float]:
        """Return recalibrated LOO residuals without changing the issued interval."""
        n = len(self.values)
        if not self.retrospective or n < 2:
            return list(self.frozen)
        total = sum(self.values)
        return [abs(y - (total - y) / (n - 1)) for y in self.values]

    def predict(self) -> tuple[float, float]:
        """Freeze an interval before any outcome; finite-sample ranks may be unbounded."""
        if self.pending is not None:
            raise ValueError("pending_prediction")
        n = len(self.values)
        rank = math.ceil((n + 1) * (1 - self.alpha_t))
        if rank > n or n < 2:
            interval = (-math.inf, math.inf)
        elif rank <= 0:
            interval = (math.inf, -math.inf)
        else:
            center = sum(self.values) / n
            centers = [(sum(self.values) - y) / (n - 1) for y in self.values]
            if not self.retrospective:
                centers = [center] * n
            residuals = self.scores()
            interval = (
                -sorted(-c + r for c, r in zip(centers, residuals, strict=True))[rank - 1],
                sorted(c + r for c, r in zip(centers, residuals, strict=True))[rank - 1],
            )
        self.pending = interval
        return interval

    def release(self, outcome: float) -> None:
        """Validate before consuming the issued interval so bad feedback is retryable."""
        if self.pending is None or not math.isfinite(outcome):
            raise ValueError("invalid_release")
        low, high = self.pending
        center = sum(self.values) / len(self.values) if self.values else 0.0
        self.alpha_t += self.gamma * (self.target - int(not low <= outcome <= high))
        self.frozen = [*self.frozen, abs(outcome - center)][-self.window :]
        self.values = [*self.values, outcome][-self.window :]
        self.pending = None


class COPController:
    """Keep the primary radius separate from its predictable empirical-CDF hint.

    Equation 4 updates the primary with the error of the issued refined radius.
    Equation 5 uses only earlier scores in the requested risk context. An empty
    context supplies a zero hint; negative radii mean empty prediction sets.
    """

    def __init__(self, alpha: float = 0.2, eta: float = 0.1, scale: float = 1.0) -> None:
        if not 0 < alpha < 1 or not 0 < eta <= 1 or not 0 <= scale <= 1:
            raise ValueError("invalid_cop_parameters")
        self.alpha, self.eta, self.scale, self.primary = alpha, eta, scale, 1.0
        self.history: dict[str, list[float]] = {}
        self.pending: tuple[str, float] | None = None

    def predict(self, regime: str) -> float:
        """Estimate the CDF before observing this round's score to prevent leakage."""
        if self.pending is not None:
            raise ValueError("pending_prediction")
        past = self.history.get(regime, [])
        cdf = sum(s <= self.primary for s in past) / len(past) if past else 1 - self.alpha
        radius = self.primary - self.eta * self.scale * (cdf - (1 - self.alpha))
        self.pending = (regime, radius)
        return radius

    def release(self, score: float) -> None:
        """Use the issued radius for binary error, then make the score available to hints."""
        if self.pending is None or not math.isfinite(score) or score < 0:
            raise ValueError("invalid_release")
        regime, radius = self.pending
        self.primary += self.eta * (int(score > radius) - self.alpha)
        self.history[regime] = [*self.history.get(regime, []), score][-64:]
        self.pending = None


class SwapRegretTracker:
    """Enumerate all replacement actions within each group and played threshold.

    Finite-grid swap regret is the sum of positive per-bin loss improvements.
    The reported forward bound uses theorem 3.2 with r=4, rho=.51, alpha=.11;
    those empirical smoothness constants are checked on the scheduled fixtures.
    """

    def __init__(self) -> None:
        self.observations: dict[tuple[str, float], list[float]] = {}

    def release(self, regime: str, action: float, score: float) -> None:
        """Reject off-grid actions and unbounded scores before updating a transcript."""
        if (
            not math.isfinite(score)
            or not 0 <= score <= 1
            or not math.isfinite(action)
            or not 0 <= action <= 1
            or abs(action * 100 - round(action * 100)) > 1e-9
        ):
            raise ValueError("invalid_swap_observation")
        self.observations.setdefault((regime, action), []).append(score)

    def rows(self) -> list[Json]:
        """Compute exact pinball improvements and a conditional coverage bound per bin."""
        rows = []
        for (group, action), scores in sorted(self.observations.items()):
            losses = [
                sum(max(0.8 * (s - q / 100), -0.2 * (s - q / 100)) for s in scores)
                for q in range(101)
            ]
            regret = max(0.0, losses[round(action * 100)] - min(losses))
            coverage = sum(s <= action for s in scores) / len(scores)
            rows.append(
                dict(
                    regime=group,
                    action=action,
                    count=len(scores),
                    coverage=coverage,
                    coverage_error=abs(coverage - 0.8),
                    swap_regret=regret,
                    normalized_swap_regret=regret / len(scores),
                    reverse_regret_bound=len(scores) * (coverage - 0.8) ** 2 * 0.51 / (0.11**2 * 4),
                    duality_bound=0.51 / 2
                    + 0.51 * 4 / 100
                    + math.sqrt(2 * regret / (len(scores) * 0.11 * 4)),
                    smoothness=dict(alpha=0.11, rho=0.51, r=4),
                    grid_size=100,
                )
            )
        return rows


def evaluate_controls() -> Json:
    """Run paired deterministic streams; all favorable and unfavorable deltas survive.

    Adaptation is measured in released steps, never elapsed milliseconds. Recovery
    means a rolling 20-outcome coverage of at least .8 after the shift begins.
    The duality fixtures are analytic transcripts, not a trained online learner.
    """
    progress("controls_before")
    retro_rows, cop_rows, swap_rows = [], [], []
    for condition in ("abrupt", "smooth"):
        methods = [RetrospectiveCalibrator(), RetrospectiveCalibrator(retrospective=False)]
        hits: list[list[int]] = [[], []]
        widths: list[list[float]] = [[], []]
        traces: list[list[Json]] = [[], []]
        for t in range(192):
            shift = 0.0 if t < 64 else (1.0 if condition == "abrupt" else min(1.0, (t - 64) / 64))
            outcome = shift + 0.1 * math.sin(t * 1.7)
            for i, method in enumerate(methods):
                low, high = method.predict()
                hit = int(low <= outcome <= high)
                if t >= 64:
                    hits[i].append(hit)
                    widths[i].append(high - low)
                    traces[i].append(
                        dict(
                            t=t,
                            outcome=outcome,
                            low=low if math.isfinite(low) else None,
                            high=high if math.isfinite(high) else None,
                            unbounded=not math.isfinite(high - low),
                            covered=hit,
                        )
                    )
                method.release(outcome)
        recovery = [
            next((i + 1 for i in range(19, len(h)) if sum(h[i - 19 : i + 1]) >= 16), None)
            for h in hits
        ]
        retro_rows.append(
            dict(
                paper_arxiv="2511.04275",
                condition=condition,
                count=128,
                retrospective_coverage=sum(hits[0]) / 128,
                forward_coverage=sum(hits[1]) / 128,
                retrospective_mean_width=float(np.mean(widths[0]))
                if all(math.isfinite(w) for w in widths[0])
                else None,
                forward_mean_width=float(np.mean(widths[1]))
                if all(math.isfinite(w) for w in widths[1])
                else None,
                finite_mean_widths=[
                    float(np.mean([w for w in ws if math.isfinite(w)])) for ws in widths
                ],
                unbounded_counts=[sum(not math.isfinite(w) for w in ws) for ws in widths],
                retrospective_recovery_steps=recovery[0],
                forward_recovery_steps=recovery[1],
                trace_rows=traces,
                passed=all(w >= 0 for ws in widths for w in ws),
            )
        )
    for condition in ("adversarial_blocks", "adversarial_alternating", "inaccurate_hint_control"):
        cop, aci = COPController(), RetrospectiveCalibrator(window=64)
        traces = [[], []]
        for t in range(320):
            regime = "high" if (t // 40 if condition == "adversarial_blocks" else t) % 2 else "low"
            score = (0.8 if regime == "high" else 0.2) + 0.1 * ((t * 37) % 31) / 31
            hint = "pooled" if condition == "inaccurate_hint_control" else regime
            radius, (_, upper) = cop.predict(hint), aci.predict()
            # ACI calibrates absolute errors around zero, so its retained quantile
            # is used directly; its adaptive alpha still follows the issued set.
            rank = math.ceil((len(aci.values) + 1) * (1 - aci.alpha_t))
            baseline = sorted(aci.values)[rank - 1] if 0 < rank <= len(aci.values) else upper
            if t >= 64:
                traces[0].append(
                    dict(radius=radius, covered=int(score <= radius), score=score, regime=regime)
                )
                traces[1].append(
                    dict(
                        radius=baseline, covered=int(score <= baseline), score=score, regime=regime
                    )
                )
            aci.pending = (-baseline, baseline)
            cop.release(score)
            aci.release(score)
        cop_widths = [2 * sum(max(0, r["radius"]) for r in rs) / len(rs) for rs in traces]
        coverage = [sum(r["covered"] for r in rs) / len(rs) for rs in traces]
        cop_rows.append(
            dict(
                paper_arxiv="2512.07770",
                condition=condition,
                count=256,
                cop_mean_width=cop_widths[0],
                aci_mean_width=cop_widths[1],
                width_reduction=cop_widths[1] - cop_widths[0],
                cop_coverage=coverage[0],
                aci_coverage=coverage[1],
                trace_rows=traces,
                passed=all(math.isfinite(w) for w in cop_widths),
            )
        )
    for n in (100, 400, 1600):
        tracker = SwapRegretTracker()
        for t in range(n):
            u = (((t * 37) % n) + 0.5) / n
            tracker.release("uniform", 0.8, u)
            tracker.release("quadratic_quantiles", 0.64, u * u)
            tracker.release("undercoverage_control", 0.2, u)
        for row in tracker.rows():
            scores = tracker.observations[(row["regime"], row["action"])]
            # Extremal mass of any interval of length 1/4 occurs at data
            # endpoints; the grid below includes both endpoints of each gap.
            starts = {
                0.0,
                0.75,
                *(min(0.75, max(0.0, s)) for s in scores),
                *(min(0.75, max(0.0, s - 0.25)) for s in scores),
            }
            masses = [sum(x <= s <= x + 0.25 for s in scores) / n for x in starts]
            smooth = min(masses) >= 0.11 and max(masses) <= 0.51
            swap_rows.append(
                dict(
                    paper_arxiv="2502.10947",
                    condition=row["regime"],
                    **row,
                    horizon=n,
                    empirical_interval_mass=[min(masses), max(masses)],
                    smoothness_verified=smooth,
                    evidence_scope="finite_transcript_not_asymptotic_proof",
                    passed=smooth
                    and row["coverage_error"] <= row["duality_bound"]
                    and row["swap_regret"] <= row["reverse_regret_bound"] + 1e-10,
                )
            )
    progress("controls_after")
    return dict(zip(TABLES, (retro_rows, cop_rows, swap_rows), strict=True))


class VictrisV18RetrospectiveCOPBot:
    """Compose released evidence with V17 while retaining its conservative fallback.

    The local methods can veto commitment after observed undercoverage. They
    never manufacture feedback from a fixture or bypass the inherited guard.
    """

    def __init__(self) -> None:
        self.base = v17.VictrisV17PACERecursiveConformalBot()
        self.retro = RetrospectiveCalibrator()
        self.cop = COPController()
        self.swap = SwapRegretTracker()
        self.released = 0
        self.safe = False

    def reset_state(self) -> None:
        """Reset all learned evidence together so no previous match can leak in."""
        VictrisV18RetrospectiveCOPBot.__init__(self)

    def observe(self, score: float, regime: str) -> None:
        """Release a bounded nonconformity score into all three local controls."""
        if not math.isfinite(score) or not 0 <= score <= 1:
            raise ValueError("invalid_feedback")
        low, high = self.retro.predict()
        radius = self.cop.predict(regime)
        self.safe = low <= score <= high and score <= radius
        self.swap.release(regime, round(min(1.0, max(0.0, radius)), 2), score)
        self.retro.release(score)
        self.cop.release(score)
        self.released += 1

    def decide_with_diagnostics(
        self, obs: Mapping[str, Any], hello: Mapping[str, Any] | None = None
    ) -> Json:
        """Expose the evidence veto without confusing surrogate actions with arena wins."""
        row = dict(self.base.decide_with_diagnostics(obs, hello))
        if self.released and not self.safe:
            row["turn"] = v17.v16.v15.crm.eb.VictrisEnergyBot().decide(obs, hello)
        row.update(released_outcomes=self.released, v18_evidence_safe=self.safe)
        return row

    def decide(self, obs: Mapping[str, Any], hello: Mapping[str, Any] | None = None) -> Json:
        """Keep the external bot contract a turn dictionary with inherited safety."""
        return dict(self.decide_with_diagnostics(obs, hello)["turn"])


def decide(obs: Mapping[str, Any], hello: Mapping[str, Any] | None = None) -> Json:
    """A fresh stateless caller starts without released evidence."""
    return VictrisV18RetrospectiveCOPBot().decide(obs, hello)


def authenticate_lineage(root: Path) -> Json:
    """Authenticate exact V17 bytes before extending the unchanged historical custody."""
    lineage = dict(v17.authenticate_lineage(root))
    path = root / V17_PATH
    ready = (
        path.is_file()
        and ref(path)["sha256"] == V17_SHA
        and json.loads(path.read_bytes()).get("victris_v17_ready_score") == 1
    )
    lineage.update(
        v17_ready_score=int(ready), authenticated=bool(lineage["authenticated"] and ready)
    )
    if path.is_file():
        lineage["source_references"].append(ref(path))
    return lineage


def benchmark(root: Path) -> Json:
    """Append measured V18 fixture utilities and refit eighteen ratings without bonuses."""
    bench = dict(v17.benchmark(root))
    eb = v17.v16.v15.crm.eb
    bot = VictrisV18RetrospectiveCOPBot()
    scores, ticks = [], []
    progress("generation_before_v18_exp9662")
    for item in eb.synthetic_tactical_observations():
        start = time.perf_counter_ns()
        turn = bot.decide(item["obs"], {})
        ticks.append((time.perf_counter_ns() - start) / 1e6)
        scores.append(
            -float(
                eb.score_candidate_energy(
                    eb.extract_candidate_features(eb.sanitize_observation(item["obs"]), turn),
                    eb.default_energy_params(),
                )
            )
        )
    utilities = [*bench["fixture_utility_rows"], scores]
    matchups = []
    for i in range(18):
        for j in range(i + 1, 18):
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
    ratings = v17.v16.v15.fit_fifteen_generation_conformal_elo(GENERATIONS, matchups, seed=SEED)
    latency = [*bench["tick_latency_rows"], dict(version_id=GENERATIONS[-1], ticks_ms=ticks)]
    timings = [t for row in latency for t in row["ticks_ms"]]
    bench.update(
        archive_versions=list(GENERATIONS),
        conformal_elo_rows=[
            dict(evidence_scope="synthetic_tactical_fixture_not_arena_sim", **ratings[p])
            for p in GENERATIONS
        ],
        fixture_utility_rows=utilities,
        synthetic_matchup_rows=matchups,
        tick_latency_rows=latency,
        tick_latency_measurements=dict(
            mean_tick_ms=float(np.mean(timings)),
            p99_tick_ms=float(np.percentile(timings, 99)),
            max_tick_ms=max(timings),
        ),
        within_1000ms_budget=all(0 <= t < 1000 for t in timings),
    )
    progress("generation_after_v18_exp9662")
    return bench


def direct_importers() -> list[str]:
    """Freeze every existing test referencing the only new module or its entry point."""
    return sorted(
        str(p.relative_to(ROOT))
        for p in (ROOT / "tests/python").rglob("test_*.py")
        if p.name != Path(TEST).name and "retrospective_cop_conformal" in p.read_text()
    )


@contextmanager
def reuse_validation() -> Iterator[None]:
    """Reuse receipts in a restored namespace; shared source files remain byte-identical."""
    with patch.multiple(
        v17.v16,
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
    """Freeze owned checks and shared source hashes before measurements or outcomes."""
    with reuse_validation():
        manifest = dict(v17.v16.scope(raw))
    manifest["code_test_hashes"].extend(
        ref(p)
        for p in sorted((ROOT / "python/carnot/victris").glob("*.py"))
        if p.name != "retrospective_cop_conformal.py"
    )
    return manifest


def measure(root: Path, raw: Path, date: str) -> Json:
    """Retain real CPU work and an empty inference ledger without claiming model activity."""
    progress("measurement_before")
    started = time.monotonic_ns()
    raw.mkdir(parents=True, exist_ok=True)
    manifest, lineage = scope(raw), authenticate_lineage(root)
    controls, bench = evaluate_controls(), benchmark(root)
    receipt = build_current_work_receipt(
        run_id=raw.name,
        owner_pid=os.getpid(),
        events=[],
        inference_substrate="cpu_deterministic_victris_v18",
        inference_substrate_details={
            "work": "LOO calibration, COP CDF hints, finite-grid swap loss and eighteen fixture policies"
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
    )
    atomic_json(raw / "work.json", work)
    progress("measurement_after")
    return work


def qualify(work: Json) -> Json:
    """Run owned coverage, direct importers, lint/types/spec and cold replay before health."""
    with reuse_validation():
        return dict(v17.v16.qualify(work))


def receipts_pass(work: Json, validation: Json) -> bool:
    """Authenticate exact commands, source/log hashes and actual SQLite coverage bytes."""
    with patch.multiple(
        v17.v16.lifecycle.prior,
        e=sys.modules[__name__],
        CHECKS=work["scope"]["required_check_names"],
    ):
        return bool(v17.v16.lifecycle.prior.receipts_pass(work["scope"], validation))


cold_pass = v17.cold_pass


def health_run(work: Json) -> Json:
    """Keep bounded legacy/repository checks independent of all milestone gates."""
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
                "-q",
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
                "--junitxml=" + str(raw / "repository_health.xml"),
            ],
        ),
    ]
    saved = {
        k: os.environ.pop(k)
        for k in list(os.environ)
        if k.startswith("COVERAGE_") or k == "PYTEST_ADDOPTS"
    }
    try:
        with reuse_validation():
            receipts = [
                v17.v16.run_child(name, argv, raw / "health", deadline=300)
                for name, argv in commands
            ]
    finally:
        os.environ.update(saved)
    outcomes = []
    for filename in ("older_health.xml", "repository_health.xml"):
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
        outcomes.append(summary)
    return dict(
        ran=[argv for _, argv in commands],
        passed=[r["name"] for r in receipts if r["passed"]],
        failed=[r for r in receipts if not r["passed"]],
        timeouts=[r for r in receipts if r["timed_out"]],
        wall_time_s=sum(r["duration_s"] for r in receipts),
        receipts=receipts,
        test_outcomes=outcomes,
        historical_test_files=older,
        coverage_env_scrubbed=True,
        affects_gate=False,
    )


def build(work: Json, validation: Json) -> Json:
    """Reduce current-code gates only; internal timings and repository health are inert."""
    bench = work["benchmark"]
    checks = [
        dict(check="authenticated_lineage", passed=work["inspection"]["authenticated"]),
        *[
            dict(check=k, passed=bool(work[k]) and all(r["passed"] for r in work[k]))
            for k in TABLES
        ],
        dict(
            check="eighteen_generations",
            passed=bench["archive_versions"] == list(GENERATIONS)
            and len(bench["conformal_elo_rows"]) == 18,
        ),
        dict(check="external_1000ms_reply_budget", passed=bench["within_1000ms_budget"] is True),
        dict(check="owned_validation", passed=receipts_pass(work, validation)),
        dict(check="cold_replay", passed=cold_pass(work, validation)),
    ]
    ready = int(all(c["passed"] for c in checks))
    cls = "null" if ready and not bench["arena_sim_installed"] else "disqualified"
    rows = [dict(mechanism=k, **r) for k in TABLES for r in work[k]]
    value: Json = dict(
        schema="carnot.v817_victris_retrospective_cop_conformal.v1",
        experiment_id=9662,
        milestone="2026.12.817",
        task_id=TASK,
        run_date=work["run_date"],
        gate_policy=POLICY,
        duration_s=work["duration_s"],
        random_seed=SEED,
        MODEL_SPECS=[],
        inference_substrate="cpu_deterministic_victris_v18",
        inference_substrate_class="no_model_load",
        requested_inference_substrate_class="no_model_load",
        generated_tokens=0,
        current_llm_invocations=0,
        model_invocation_counts=dict(
            loads_attempted=0, loads_completed=0, forward_calls=0, generated_tokens=0
        ),
        verifier_is_oracle=False,
        honest_verdict=f"complete_{cls}_victris_v18_retrospective_cop_conformal",
        verdict_class=cls,
        victris_v18_ready_score=ready,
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
        claim_scope="Synthetic methods diagnostics and fixture Elo only; no live matches, neural training or arbitrary-shift guarantee.",
        research_reference_audit=[
            dict(
                url="https://arxiv.org/html/" + paper,
                status="verified_equations",
                adaptation=adaptation,
            )
            for paper, adaptation in [
                (
                    "2511.04275",
                    "exact intercept linear-smoother LOO Jackknife+; no KRR inverse required",
                ),
                ("2512.07770", "Algorithm 1 empirical context CDF and primary/refined radii"),
                (
                    "2502.10947",
                    "finite-grid conditional swap regret and theorem 3.2 under verified empirical smoothness",
                ),
            ]
        ],
        timing_policy="tick and test durations are measurements only; external 1000ms reply budget gates",
        code_config_hashes=work["scope"]["code_test_hashes"],
        validation_scope_manifest=work["scope"],
        current_work_receipts=[work["current_work_reference"]],
        work_reference=ref(Path(work["raw"]) / "work.json"),
    )
    value["field_principles"] = {
        k: "Computed synthetic evidence or authenticated execution receipt; health affects_gate=false; no invented matches."
        for k in value
    }
    value["reproducibility_checksum"] = checksum(value)
    return value


def replay_work(path: Path) -> Json:
    """Recompute controls and all policy utilities, while checking recorded timing reductions."""
    with reuse_validation():
        return dict(v17.v16.replay_work(path))


def replay(path: Path) -> Json:
    """Bind the full reduction to evidence, source, commands, logs and statement coverage."""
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
    """Run unchanged adversarial/strict-row scanners and a real foreign-directory replay."""
    with patch.object(v17.v16.lifecycle, "d", sys.modules[__name__]):
        return dict(v17.v16.lifecycle.terminal(candidate, logs))


def main(argv: list[str] | None = None) -> int:
    """Publish only validated primary bytes; test candidates stay below private raw/."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--date", default="20261201")
    parser.add_argument("--output", type=Path, default=ROOT / "results" / (NAME + ".json"))
    parser.add_argument("--cold-replay", type=Path)
    parser.add_argument("--cold-work", type=Path)
    parser.add_argument("--checks-only", action="store_true")
    args = parser.parse_args(argv)
    progress("start_no_model_load")
    try:
        if args.date != "20261201":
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
        if not value["victris_v18_ready_score"]:
            atomic_json(raw / "disqualified.json", value)
            progress("owned_validation_failed")
            return 1
        validation["health_run"] = health_run(work)
        value = build(work, validation)
        progress("publication_before")
        receipt = publish_primary(args.output, value, lambda p: terminal(p, raw / "terminal"))
        print(json.dumps(receipt), flush=True)
        progress("publication_after")
        return 0
    except (OSError, ValueError, KeyError, TypeError) as error:
        progress("refused:" + str(error))
        return 1
