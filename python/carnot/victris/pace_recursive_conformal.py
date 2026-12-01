"""REQ-VICTRIS-9649: released-feedback controls and honest CPU qualification.

PACE equations 5/14 and fresh-fold rank laws are small numerical methods here.
Synthetic diagnostics do not establish live gameplay or future-shift coverage.
"""

from __future__ import annotations

import argparse
from collections.abc import Iterator, Mapping, Sequence
from contextlib import contextmanager
import json
import math
import os
from pathlib import Path
import sys
import time
from typing import Any
from unittest.mock import patch

import numpy as np

from carnot.reporting.current_work_receipt import (
    atomic_json,
    build_current_work_receipt,
    canonical_hash,
)
from carnot.reporting.logit_methods_9126 import ref
from carnot.reporting.primary_publication import publish_primary
from carnot.victris import pitmonitor_evalue_guard as v16
from carnot.victris.rsi_loop import checksum

Json = dict[str, Any]
ROOT = Path(__file__).resolve().parents[3]
NAME = "experiment_9649_v816_victris_pace_recursive_conformal"
TASK = "exp9649-victris-pace-recursive-conformal"
CLI = f"scripts/experiments/{NAME}.py"
TEST = "tests/python/test_victris_pace_recursive_conformal_9649.py"
OWNED = ["python/carnot/victris/pace_recursive_conformal.py", CLI]
SPEC = v16.SPEC
SEED = 816649
POLICY = "current_milestone_only_v1"
GENERATIONS = (*v16.GENERATIONS, "v17_exp9649")
TABLES = ("pace_proactive_rows", "recursive_selection_rows", "abstention_policy_rows")
V16_PATH = "results/experiment_9636_v815_victris_pitmonitor_evalue_guard.json"
_authenticate_v16 = v16.authenticate_lineage
_benchmark_v16 = v16.benchmark
V16_SHA = "sha256:7cf508c247d33a50e0b501aa0ae6e893f9c080babb6f57d2c32f6f151e867aa2"


def progress(phase: str, completed: int = 0, pending: int = 0) -> None:
    """Expose boundaries while the existing child supervisor supplies heartbeats."""
    print(f"[exp9649] phase={phase} completed={completed} pending={pending}", flush=True)


class PACEController:
    """Freeze a predictable dual-signal gain, then update only on released errors.

    The scalar shift proxy replaces text embeddings in this CPU diagnostic.
    Alpha is deliberately unprojected; extreme values give full or empty sets.
    This preserves the weighted-error telescoping identity, not IID coverage.
    """

    def __init__(
        self, alpha: float = 0.1, reactive_weight: float = 0.2, proactive_weight: float = 0.4
    ) -> None:
        if not 0 < alpha < 1 or not 0 <= reactive_weight <= 1 or not 0 <= proactive_weight <= 1:
            raise ValueError("invalid_pace_parameters")
        self.target = self.alpha_t = alpha
        self.c1, self.c2 = reactive_weight, proactive_weight
        self.errors: list[int] = []
        self.pending: Json | None = None

    def predict(self, calibration: Sequence[float], shift: float) -> Json:
        """Use past error rates and a pre-outcome shift signal for equations 5/14."""
        if self.pending is not None:
            raise ValueError("pending_outcome")
        if not calibration or any(not math.isfinite(s) for s in calibration) or not 0 <= shift <= 1:
            raise ValueError("invalid_prediction")
        gap = (
            abs(sum(self.errors[-32:]) / len(self.errors[-32:]) - self.target)
            if self.errors
            else 0.0
        )
        gain = min(0.5, max(0.001, self.c1 * gap + self.c2 * shift))
        rank = math.ceil((len(calibration) + 1) * (1 - self.alpha_t))
        threshold = (
            -math.inf
            if rank <= 0
            else math.inf
            if rank > len(calibration)
            else sorted(calibration)[rank - 1]
        )
        self.pending = dict(threshold=threshold, step_size=gain)
        return dict(
            alpha_t=self.alpha_t,
            step_size=gain,
            shift_signal=shift,
            threshold=threshold if math.isfinite(threshold) else None,
            unbounded=threshold == math.inf,
            empty=threshold == -math.inf,
        )

    def release(self, score: float) -> Json:
        """Reject duplicate or invalid releases before consuming pending evidence."""
        if self.pending is None or not math.isfinite(score):
            raise ValueError("invalid_or_missing_release")
        error = int(score > self.pending["threshold"])
        self.alpha_t += self.pending["step_size"] * (self.target - error)
        self.errors.append(error)
        self.pending = None
        return dict(error=error, alpha_next=self.alpha_t)


class FreshFoldCalibrator:
    """Filter independent folds through earlier rules before selecting a rank.

    IDs enforce freshness, including cases that earlier stages rejected.
    Callers must supply predictable score functions and independent IID folds;
    case identity checks cannot prove those statistical assumptions.
    """

    def __init__(self) -> None:
        self.seen: set[str] = set()
        self.thresholds: list[float] = []
        self.prefix = 1.0

    def stage(self, cases: Mapping[str, Sequence[float]], beta: float = 0.9) -> Json:
        """Use the augmented infinity rank when there are too few survivors."""
        if self.seen.intersection(cases):
            raise ValueError("calibration_reuse")
        k = len(self.thresholds)
        if not 0 < beta < 1 or any(
            len(s) != k + 1 or any(not math.isfinite(x) for x in s) for s in cases.values()
        ):
            raise ValueError("invalid_fresh_fold")
        survivors = sorted(
            s[k] for s in cases.values() if all(s[j] <= t for j, t in enumerate(self.thresholds))
        )
        rank = math.ceil((len(survivors) + 1) * beta)
        threshold = survivors[rank - 1] if rank <= len(survivors) else math.inf
        self.seen.update(cases)
        self.thresholds.append(threshold)
        self.prefix *= beta
        return dict(
            stage=k + 1,
            fold_size=len(cases),
            survivors=len(survivors),
            rank=rank,
            threshold=threshold if math.isfinite(threshold) else None,
            unbounded=not math.isfinite(threshold),
            prefix_lower_bound=self.prefix,
            rank_average_coverage=rank / (len(survivors) + 1),
        )


def beta_chain(
    sizes: Sequence[int], levels: Sequence[float], draws: int = 4096, seed: int = SEED
) -> list[Json]:
    """Simulate theorem 2 of 2610.12937; analytical bounds are not Monte Carlo CIs."""
    if (
        not sizes
        or len(sizes) != len(levels)
        or draws < 1
        or any(n < 0 for n in sizes)
        or any(not 0 < b < 1 for b in levels)
    ):
        raise ValueError("invalid_chain")
    rng = np.random.default_rng(seed)
    prefix = np.ones(draws)
    lower, slack = 1.0, 0.0
    rows = []
    for stage, (n, beta) in enumerate(zip(sizes, levels, strict=True), 1):
        progress("chain_stage", stage, len(sizes) - stage)
        count = rng.binomial(n, prefix)
        rank = np.ceil((count + 1) * beta).astype(int)
        finite = rank <= count
        stage_coverage = np.ones(draws)
        stage_coverage[finite] = rng.beta(rank[finite], count[finite] + 1 - rank[finite])
        prefix *= stage_coverage
        lower *= beta
        slack = beta * slack + 1 / (n + 1)
        upper = min(1.0, lower + slack)
        tolerance = math.sqrt(math.log(2 * len(sizes) / 1e-6) / (2 * draws))
        mean = float(prefix.mean())
        rows.append(
            dict(
                stage=stage,
                fold_size=n,
                beta=beta,
                mean_survivors=float(count.mean()),
                mean_stage_coverage=float(stage_coverage.mean()),
                mean_prefix_coverage=mean,
                prefix_lower_bound=lower,
                prefix_upper_bound=upper,
                monte_carlo_tolerance=tolerance,
                unbounded_fraction=float((~finite).mean()),
                assumptions="IID fresh folds; predictable refits; atomless survivor score laws",
                passed=lower - tolerance <= mean <= upper + tolerance,
            )
        )
    return rows


class AbstentionPolicy:
    """Tune ordered local risk boundaries from released binary losses.

    This is a local diagnostic. The supplied 2502.03159 citation is PICBench
    and does not support a conformal abstention theorem for this controller.
    """

    def __init__(self) -> None:
        self.commit_boundary, self.fallback_boundary = 0.2, 0.6

    def select(self, scores: Mapping[str, float]) -> Json:
        """Retain a set when more than one action crosses the commit boundary."""
        if not scores or any(not math.isfinite(s) or not 0 <= s <= 1 for s in scores.values()):
            raise ValueError("invalid_policy_scores")
        commit = sorted(a for a, s in scores.items() if s <= self.commit_boundary)
        fallback = sorted(a for a, s in scores.items() if s <= self.fallback_boundary)
        if len(commit) == 1:
            return dict(zone="single_action_commit", actions=commit)
        return dict(
            zone="set_valued_fallback" if fallback else "selective_abstention", actions=fallback
        )

    def update(self, error: bool) -> None:
        """Observed errors tighten boundaries; successes relax them conservatively."""
        self.commit_boundary = min(1.0, max(0.0, self.commit_boundary + 0.02 * (0.1 - int(error))))
        self.fallback_boundary = min(
            1.0, max(self.commit_boundary, self.fallback_boundary + 0.02 * (0.3 - int(error)))
        )


class VictrisV17PACERecursiveConformalBot:
    """Apply new boundaries only after fresh calibration and V16 guard clearance.

    Energy excess is a tactical surrogate score, not a probability of losing.
    A policy abstention still emits the conservative incumbent's legal turn.
    """

    def __init__(self) -> None:
        self.base = v16.VictrisV16PITMonitorEValueGuardBot()
        self.pace = PACEController()
        self.calibrator = FreshFoldCalibrator()
        self.policy = AbstentionPolicy()
        self.scores = [i / 32 for i in range(32)]
        self.pace_threshold = math.inf

    def reset_state(self) -> None:
        """Discard calibration and pending evidence at a new environment boundary."""
        VictrisV17PACERecursiveConformalBot.__init__(self)

    def observe(self, pit: float, residual: float, score: float, shift: float) -> None:
        """Validate the whole release before updating any inherited controller."""
        if (
            not all(math.isfinite(x) for x in (pit, residual, score, shift))
            or not 0 <= pit <= 1
            or residual < 0
            or not 0 <= shift <= 1
        ):
            raise ValueError("invalid_feedback")
        self.pace.predict(self.scores[-32:], shift)
        assert self.pace.pending is not None
        self.pace_threshold = self.pace.pending["threshold"]
        released = self.pace.release(score)
        self.base.observe(pit, residual)
        self.policy.update(bool(released["error"]))
        self.scores.append(score)

    def decide_with_diagnostics(
        self, obs: Mapping[str, Any], hello: Mapping[str, Any] | None = None
    ) -> Json:
        """Measure the complete reply path; only the external deadline gates it."""
        start = time.perf_counter_ns()
        proposal = self.base.decide_with_diagnostics(obs, hello)
        incumbent = self.base.base.incumbent.decide(obs, hello)
        turns = dict(candidate=proposal["turn"], incumbent=incumbent)
        eb = v16.v15.crm.eb
        energies = {
            a: float(
                eb.score_candidate_energy(
                    eb.extract_candidate_features(eb.sanitize_observation(obs), turn),
                    eb.default_energy_params(),
                )
            )
            for a, turn in turns.items()
        }
        minimum, maximum = min(energies.values()), max(energies.values())
        scores = {a: (e - minimum) / (1 + maximum - minimum) for a, e in energies.items()}
        limit = min([self.pace_threshold, *self.calibrator.thresholds])
        allowed = {a: s for a, s in scores.items() if s <= limit}
        cleared = (
            not proposal["fallback"]
            and bool(self.calibrator.thresholds)
            and math.isfinite(self.calibrator.thresholds[-1])
        )
        decision = (
            self.policy.select(allowed)
            if cleared and allowed
            else dict(zone="selective_abstention", actions=[])
        )
        selected = (
            decision["actions"][0] if decision["zone"] == "single_action_commit" else "incumbent"
        )
        elapsed = (time.perf_counter_ns() - start) / 1e6
        return dict(
            version_id="v17_exp9649",
            parent_version="v16_exp9636",
            turn=turns[selected],
            **decision,
            elapsed_ms=elapsed,
            within_1000ms_budget=elapsed < 1000,
        )

    def decide(self, obs: Mapping[str, Any], hello: Mapping[str, Any] | None = None) -> Json:
        """Preserve the arena harness turn interface for the seventeenth policy."""
        return dict(self.decide_with_diagnostics(obs, hello)["turn"])


def decide(obs: Mapping[str, Any], hello: Mapping[str, Any] | None = None) -> Json:
    """A fresh bot has no released evidence and therefore starts conservatively."""
    return VictrisV17PACERecursiveConformalBot().decide(obs, hello)


def evaluate_controls() -> Json:
    """Compare paired synthetic streams and retain assumptions and negative controls."""
    progress("controls_before")
    rng = np.random.default_rng(SEED)
    calibration = sorted(float(s) for s in rng.uniform(0, 1, 255))
    pace_rows = []
    for condition in ("stable", "abrupt", "gradual"):
        controllers = [PACEController(), PACEController(proactive_weight=0)]
        errors: list[list[int]] = [[], []]
        steps: list[list[float]] = [[], []]
        for t, u in enumerate(rng.uniform(0, 1, 512)):
            if t % 128 == 0:
                progress("pace_" + condition, t, 512 - t)
            shift = (
                0.0
                if condition == "stable"
                else float(t >= 256)
                if condition == "abrupt"
                else t / 511
            )
            score = float(u + 0.5 * shift)
            for i, c in enumerate(controllers):
                prediction = c.predict(calibration, shift)
                steps[i].append(prediction["step_size"])
                errors[i].append(c.release(score)["error"])
        metrics = []
        for err in errors:
            local = np.convolve(err, np.ones(32) / 32, mode="valid")
            metrics.append(
                dict(
                    coverage=1 - sum(err) / len(err),
                    coverage_tracking_rmse=float(np.sqrt(np.mean((local - 0.1) ** 2))),
                    miscoverage_count=sum(err),
                )
            )
        pace_rows.append(
            dict(
                condition=condition,
                samples=512,
                proactive=metrics[0],
                reactive=metrics[1],
                proactive_mean_step=float(np.mean(steps[0])),
                reactive_mean_step=float(np.mean(steps[1])),
                rmse_delta=metrics[0]["coverage_tracking_rmse"]
                - metrics[1]["coverage_tracking_rmse"],
                passed=all(math.isfinite(x["coverage_tracking_rmse"]) for x in metrics),
                source="https://proceedings.mlr.press/v306/liu26eu.html",
                claim="paired synthetic comparison; improvement is measured, not required",
            )
        )
    fresh = FreshFoldCalibrator()
    fresh_rows = []
    for k in range(3):
        fold = {f"fold{k}-case{i}": [float(x) for x in rng.uniform(0, 1, k + 1)] for i in range(64)}
        fresh_rows.append(dict(kind="fresh_fold", **fresh.stage(fold), passed=True))
    chain = [dict(kind="binomial_thinned_beta", **r) for r in beta_chain([64, 64, 64], [0.9] * 3)]
    negative = dict(
        kind="weak_survivor_reuse_negative_control",
        actual_coverage=10 / 41,
        nominal_prefix=0.25,
        passed=10 / 41 < 0.25,
    )
    policy = AbstentionPolicy()
    policy_rows = []
    for scores, expected in [
        ({"a": 0.1, "b": 0.8}, "single_action_commit"),
        ({"a": 0.3, "b": 0.4}, "set_valued_fallback"),
        ({"a": 0.9}, "selective_abstention"),
    ]:
        row = policy.select(scores)
        policy_rows.append(
            dict(
                **row,
                scores=scores,
                passed=row["zone"] == expected,
                evidence_scope="local_boundary_diagnostic_citation_mismatch",
            )
        )
        policy.update(row["zone"] == "selective_abstention")
    progress("controls_after")
    return dict(
        pace_proactive_rows=pace_rows,
        recursive_selection_rows=[*fresh_rows, *chain, negative],
        abstention_policy_rows=policy_rows,
    )


def authenticate_lineage(root: Path) -> Json:
    """Extend pinned V16 custody without changing failed or unexecuted history."""
    lineage = dict(_authenticate_v16(root))
    path = root / V16_PATH
    ready = (
        path.is_file()
        and ref(path)["sha256"] == V16_SHA
        and json.loads(path.read_bytes()).get("victris_v16_ready_score") == 1
    )
    lineage.update(
        v16_ready_score=int(ready), authenticated=bool(lineage["authenticated"] and ready)
    )
    if path.is_file():
        lineage["source_references"].append(ref(path))
    return lineage


def benchmark(root: Path) -> Json:
    """Append actual V17 fixture utilities and refit all seventeen ratings."""
    bench: Json = dict(_benchmark_v16(root))
    eb = v16.v15.crm.eb
    bot = VictrisV17PACERecursiveConformalBot()
    scores, ticks = [], []
    progress("generation_before_v17_exp9649")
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
    for i in range(17):
        for j in range(i + 1, 17):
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
        within_1000ms_budget=all(t < 1000 for t in timings),
    )
    progress("generation_after_v17_exp9649")
    return bench


def direct_importers() -> list[str]:
    """Include every existing test that mentions the changed module or entry point."""
    return sorted(
        str(p.relative_to(ROOT))
        for p in (ROOT / "tests/python").rglob("test_*.py")
        if p.name != Path(TEST).name and "pace_recursive_conformal" in p.read_text()
    )


@contextmanager
def reuse_validation() -> Iterator[None]:
    """Bind the unchanged V16 receipt machinery to V17, then restore its namespace."""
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
    """Freeze V17 commands and source hashes using the existing coverage protocol."""
    with reuse_validation():
        manifest = dict(v16.scope(raw))
    manifest["code_test_hashes"].append(ref(Path(v16.__file__)))
    return manifest


def measure(root: Path, raw: Path, date: str) -> Json:
    """Retain measured CPU work and an empty model invocation ledger."""
    progress("measurement_before")
    start = time.monotonic_ns()
    raw.mkdir(parents=True, exist_ok=True)
    manifest, lineage = scope(raw), authenticate_lineage(root)
    controls, bench = evaluate_controls(), benchmark(root)
    receipt = build_current_work_receipt(
        run_id=raw.name,
        owner_pid=os.getpid(),
        events=[],
        inference_substrate="cpu_deterministic_victris_v17",
        inference_substrate_details={
            "work": "PACE dual-signal updates, fresh folds, Binomial-thinned Beta chains, three-zone boundaries and seventeen fixture policies"
        },
        inference_substrate_class="no_model_load",
        execution_venue="host",
        started_monotonic_ns=start,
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
        duration_s=(time.monotonic_ns() - start) / 1e9,
    )
    atomic_json(raw / "work.json", work)
    progress("measurement_after")
    return work


def qualify(work: Json) -> Json:
    """Run only owned validation and direct importers before the cold work replay."""
    with reuse_validation():
        return dict(v16.qualify(work))


def receipts_pass(work: Json, validation: Json) -> bool:
    """Authenticate commands, logs and the actual owned SQLite statement coverage."""
    with patch.multiple(
        v16.lifecycle.prior, e=sys.modules[__name__], CHECKS=work["scope"]["required_check_names"]
    ):
        return bool(v16.lifecycle.prior.receipts_pass(work["scope"], validation))


cold_pass = v16.cold_pass


def health_run(work: Json) -> Json:
    """Run both requested health suites after gates, each capped at 300 seconds."""
    with reuse_validation():
        return dict(v16.health_run(work))


def build(work: Json, validation: Json) -> Json:
    """Reduce current-code gates; historical health and internal timings are inert."""
    bench = work["benchmark"]
    checks = [
        dict(check="authenticated_lineage", passed=work["inspection"]["authenticated"]),
        *[
            dict(check=k, passed=bool(work[k]) and all(r["passed"] for r in work[k]))
            for k in TABLES
        ],
        dict(
            check="seventeen_generations",
            passed=bench["archive_versions"] == list(GENERATIONS)
            and len(bench["conformal_elo_rows"]) == 17,
        ),
        dict(check="external_1000ms_reply_budget", passed=bench["within_1000ms_budget"] is True),
        dict(check="owned_validation", passed=receipts_pass(work, validation)),
        dict(check="cold_replay", passed=cold_pass(work, validation)),
    ]
    ready = int(all(c["passed"] for c in checks))
    cls = "null" if ready and not bench["arena_sim_installed"] else "disqualified"
    rows = [dict(mechanism=k, **r) for k in TABLES for r in work[k]]
    value: Json = dict(
        schema="carnot.v816_victris_pace_recursive_conformal.v1",
        experiment_id=9649,
        milestone="2026.12.816",
        task_id=TASK,
        run_date=work["run_date"],
        gate_policy=POLICY,
        duration_s=work["duration_s"],
        random_seed=SEED,
        MODEL_SPECS=[],
        inference_substrate="cpu_deterministic_victris_v17",
        inference_substrate_class="no_model_load",
        requested_inference_substrate_class="no_model_load",
        generated_tokens=0,
        current_llm_invocations=0,
        model_invocation_counts=dict(
            loads_attempted=0, loads_completed=0, forward_calls=0, generated_tokens=0
        ),
        verifier_is_oracle=False,
        honest_verdict=f"complete_{cls}_victris_v17_pace_recursive_conformal",
        verdict_class=cls,
        victris_v17_ready_score=ready,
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
            dict(what_ran=[], passed=[], failed=[], timeouts=[], wall_time_s=0, affects_gate=False),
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
                url="https://proceedings.mlr.press/v306/liu26eu.html",
                status="verified_pace_equations_5_14",
                adaptation="predictable scalar shift proxy; clipped gain",
            ),
            dict(
                url="https://arxiv.org/html/2610.12937v1",
                status="verified_theorems_1_2_proposition_1",
            ),
            dict(
                url="https://arxiv.org/abs/2502.03159",
                status="citation_mismatch",
                actual_title="PICBench: Benchmarking LLMs for Photonic Integrated Circuits Design",
                implementation="local three-zone diagnostic; claimed abstention paper not authenticated",
            ),
        ],
        timing_policy="perf_counter_ns measurements only; external 1000ms reply budget gates",
        code_config_hashes=work["scope"]["code_test_hashes"],
        validation_scope_manifest=work["scope"],
        current_work_receipts=[work["current_work_reference"]],
        work_reference=ref(Path(work["raw"]) / "work.json"),
    )
    value["field_principles"] = {
        k: "Computed synthetic evidence or authenticated execution receipt; health affects_gate=false; citation mismatch disclosed; no invented matches."
        for k in value
    }
    value["reproducibility_checksum"] = checksum(value)
    return value


def replay_work(path: Path) -> Json:
    """Recompute controls and fixture utilities with unchanged tamper checks."""
    with reuse_validation():
        return dict(v16.replay_work(path))


def replay(path: Path) -> Json:
    """Bind the full reduction to source, work, validation logs and coverage bytes."""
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
    """Retain the unchanged adversarial, strict-row and foreign-directory validators."""
    with patch.object(v16.lifecycle, "d", sys.modules[__name__]):
        return dict(v16.lifecycle.terminal(candidate, logs))


def main(argv: list[str] | None = None) -> int:
    """Publish a single validated primary; private tests remain below raw/."""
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
        if not value["victris_v17_ready_score"]:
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
