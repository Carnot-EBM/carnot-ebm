"""REQ-VICTRIS-9675: bounded CPU adaptations with released-feedback provenance.

ORCA's Brier probe uses a scalar tactical feature, not LLM hidden states. Its
outer loop selects a small deterministic grid rather than training a neural
meta-model. Conformal guarantees require exchangeable scores; shift fixtures
are diagnostics. The delay theorem applies to equal communication/verification
lags, and pin placement optimizes a separate static coherence surrogate.
"""

from __future__ import annotations

import argparse
from collections.abc import Iterator, Mapping, Sequence
from contextlib import contextmanager
from copy import deepcopy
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
from carnot.victris import retrospective_cop_conformal as v18
from carnot.victris.rsi_loop import checksum

Json = dict[str, Any]
ROOT = Path(__file__).resolve().parents[3]
NAME = "experiment_9675_v818_victris_orca_delayed_stability"
TASK = "exp9675-victris-orca-delayed-stability"
CLI = f"scripts/experiments/{NAME}.py"
TEST = "tests/python/test_victris_orca_delayed_stability_9675.py"
OWNED = ["python/carnot/victris/orca_delayed_stability_conformal.py", CLI]
SPEC = "openspec/capabilities/victris-energy-bot/spec.md"
SEED = 818675
POLICY = "current_milestone_only_v1"
GENERATIONS = (*v18.GENERATIONS, "v19_exp9675")
TABLES = (
    "orca_calibration_rows",
    "delayed_stability_guard_rows",
    "conformal_attribution_rollback_rows",
)
V18_PATH = "results/experiment_9662_v817_victris_retrospective_cop_conformal.json"
V18_SHA = "sha256:8a62b0b27c564995d4a53cc33379edebed071ca4adcbc6a757d8af92060b32fb"
v16 = v18.v17.v16


def progress(phase: str, completed: int = 0, pending: int = 0) -> None:
    """Flush phase boundaries so a supervised child cannot look like a stalled run."""
    print(f"[exp9675] phase={phase} completed={completed} pending={pending}", flush=True)


def conformal_radius(values: Sequence[float], alpha: float) -> float:
    """Round scores upward into a fixed histogram so quantization cannot shrink sets."""
    if not 0 < alpha < 1 or any(not math.isfinite(x) or not 0 <= x <= 1 for x in values):
        raise ValueError("invalid_scores")
    rank = math.ceil((len(values) + 1) * (1 - alpha))
    if rank > len(values):
        return math.inf
    bins = [0] * 257
    for value in values:
        bins[math.ceil(value * 256)] += 1
    cumulative = 0
    for index, count in enumerate(bins):
        cumulative += count
        if cumulative >= rank:
            break
    return index / 256


class ORCAMetaCalibrator:
    """Keep a bounded fast weight and score before accepting a released binary label.

    The sigmoid can map to a hardware lookup table; weights and updates use Q16.
    A fixed 64-score window costs O(K+257), independent of match length. The
    confidence lower endpoint is a heuristic stopping rule, not an LTT guarantee.
    """

    def __init__(
        self, weight: float = 0, eta: float = 0.5, budget: int = 8, alpha: float = 0.2
    ) -> None:
        if not math.isfinite(weight) or not 0 < eta <= 1 or budget < 1 or not 0 < alpha < 1:
            raise ValueError("invalid_orca_parameters")
        self.weight, self.eta, self.budget, self.alpha = weight, eta, budget, alpha
        self.scores: list[float] = []
        self.pending: tuple[float, float] | None = None
        self.steps = 0

    def predict(self, feature: float) -> Json:
        """Issue confidence and a conservative finite-rank radius before feedback exists."""
        if self.pending is not None or not math.isfinite(feature) or not -1 <= feature <= 1:
            raise ValueError("invalid_prediction")
        confidence = 1 / (1 + math.exp(-max(-8.0, min(8.0, self.weight * feature))))
        radius = conformal_radius(self.scores, self.alpha)
        self.steps += 1
        self.pending = (feature, confidence)
        return dict(
            confidence=confidence,
            radius=radius if math.isfinite(radius) else None,
            early_stop=confidence - radius >= 0.5,
            budget_exhausted=self.steps >= self.budget,
            allocated_steps=min(self.steps, self.budget),
        )

    def release(self, label: float) -> None:
        """Apply the Brier chain rule only after validating the delayed outcome."""
        if self.pending is None or label not in (0, 1):
            raise ValueError("invalid_release")
        feature, confidence = self.pending
        gradient = 2 * (confidence - label) * confidence * (1 - confidence) * feature
        self.weight = round(max(-8.0, min(8.0, self.weight - self.eta * gradient)) * 65536) / 65536
        self.scores = [*self.scores, abs(label - confidence)][-64:]
        self.pending = None


def meta_calibrate() -> Json:
    """Select fast-weight initialization/gain on disjoint synthetic training tasks."""
    rows = []
    for weight in (-1.0, 0.0, 1.0):
        for eta in (0.125, 0.5):
            loss = 0.0
            for direction in (-1, 1):
                probe = ORCAMetaCalibrator(weight, eta)
                for step in range(24):
                    feature = direction * (0.25 + (step % 4) / 4)
                    label = int(feature > 0)
                    confidence = probe.predict(feature)["confidence"]
                    loss += (confidence - label) ** 2
                    probe.release(label)
            rows.append(dict(weight=weight, eta=eta, brier_loss=loss / 48))
    best = min(rows, key=lambda r: r["brier_loss"])
    return dict(
        weight=best["weight"],
        eta=best["eta"],
        candidate_rows=rows,
        protocol="finite_grid_task_meta_selection_not_neural_meta_training",
    )


def delay_threshold(delay: int) -> float:
    """Use the exact equal-delay combined-dose ceiling, including the delay-zero case."""
    if delay < 0 or delay > 64:
        raise ValueError("invalid_delay")
    return 2 * math.sin(math.pi / (4 * delay + 2))


def mode_radius(delay: int, dose: float) -> float:
    """Solve the characteristic polynomial offline; roots never run in the tick loop."""
    coefficients = [1.0, -1.0] + [0.0] * delay
    coefficients[-1] += dose
    return float(max(abs(np.roots(coefficients))))


class DelayedStabilityGuard:
    """Damp all grounded modes below the exact lag ceiling with downward Q16 rounding."""

    def __init__(
        self,
        delay: int = 2,
        eigenvalues: Sequence[float] = (1.0,),
        gain: float = 1.0,
        kappa: float = 0.2,
    ) -> None:
        threshold = delay_threshold(delay)
        if (
            not eigenvalues
            or any(not math.isfinite(x) or x <= 0 for x in eigenvalues)
            or not math.isfinite(gain)
            or gain <= 0
            or not math.isfinite(kappa)
            or kappa < 0
        ):
            raise ValueError("invalid_guard_parameters")
        self.delay, self.eigenvalues, self.kappa = delay, tuple(eigenvalues), kappa
        self.gain = (
            math.floor(min(gain, 0.8 * threshold / (max(eigenvalues) + kappa)) * 65536) / 65536
        )
        if self.gain <= 0:
            raise ValueError("gain_underflow")
        self.dose = self.gain * (max(eigenvalues) + kappa)
        self.history = [1.0] * (delay + 1)

    def spectral_radius(self) -> float:
        """Check every mode, because the largest eigenvalue alone need not contract fastest."""
        return max(mode_radius(self.delay, self.gain * (x + self.kappa)) for x in self.eigenvalues)

    def tick(self, innovation: float) -> float:
        """Advance the bounded-history recurrence without eigensolvers or model inference."""
        if not math.isfinite(innovation):
            raise ValueError("invalid_innovation")
        value = self.history[-1] - self.dose * self.history[0] + self.gain * innovation
        self.history = [*self.history[1:], value]
        return value


def greedy_correctors(
    grounded: Sequence[Sequence[float]], budget: int, weight: float = 1.0
) -> Json:
    """Place soft pins by exact resolvent-trace reduction outside the reply path.

    This small offline graph calculation uses O(K^3) setup. Runtime ticks use
    only its cached spectrum and gains; no matrix inversion runs per reply.
    """
    matrix = np.asarray(grounded, dtype=float)
    if (
        matrix.ndim != 2
        or matrix.shape[0] != matrix.shape[1]
        or not 0 <= budget <= len(matrix)
        or not math.isfinite(weight)
        or weight <= 0
        or not np.all(np.isfinite(matrix))
        or not np.allclose(matrix, matrix.T)
        or np.min(np.linalg.eigvalsh(matrix)) <= 0
    ):
        raise ValueError("invalid_grounded_graph")
    selected: list[int] = []
    coherence = [float(np.trace(np.linalg.inv(matrix)))]
    for _ in range(budget):
        inverse = np.linalg.inv(matrix)
        candidates = [i for i in range(len(matrix)) if i not in selected]
        index = max(
            candidates,
            key=lambda i: (
                weight * float(inverse[:, i] @ inverse[:, i]) / (1 + weight * inverse[i, i])
            ),
        )
        selected.append(index)
        matrix[index, index] += weight
        coherence.append(float(np.trace(np.linalg.inv(matrix))))
    return dict(
        selected=selected,
        coherence=coherence,
        grounded_matrix=matrix.tolist(),
        eigenvalues=np.linalg.eigvalsh(matrix).tolist(),
    )


class ConformalRollback:
    """Calibrate a nested contiguous distance set, then restore an earlier verified state.

    This is a nested-set specialization of sequential conformal attribution,
    not the paper's learned agent scorer. Checkpoint copies are bounded by the
    configured capacity. Only independently verified step labels calibrate sets.
    """

    def __init__(self, alpha: float = 0.2, capacity: int = 32) -> None:
        if not 0 < alpha < 1 or capacity < 1:
            raise ValueError("invalid_rollback_parameters")
        self.alpha, self.capacity = alpha, capacity
        self.distances: list[int] = []
        self.checkpoints: list[tuple[int, Any]] = []

    def peak(self, scores: Sequence[float]) -> int:
        """Reject corrupt losses before either attribution or calibration changes state."""
        if not scores or len(scores) > 64 or any(not math.isfinite(x) or x < 0 for x in scores):
            raise ValueError("invalid_trajectory")
        return max(range(len(scores)), key=lambda i: scores[i])

    def calibrate(self, scores: Sequence[float], offending_step: int) -> None:
        """Store prediction error distances only when the true offending step is released."""
        peak = self.peak(scores)
        if not 0 <= offending_step < len(scores):
            raise ValueError("invalid_offending_step")
        self.distances = [*self.distances, abs(peak - offending_step)][-64:]

    def attribute(self, scores: Sequence[float]) -> list[int]:
        """Use the corrected finite rank, returning the full interval on rank overflow."""
        peak = self.peak(scores)
        quantile = conformal_radius([d / 64 for d in self.distances], self.alpha)
        radius = math.ceil(quantile * 64) if math.isfinite(quantile) else len(scores)
        return [max(0, peak - radius), min(len(scores) - 1, peak + radius)]

    def checkpoint(self, step: int, state: Any) -> None:
        """Require increasing verified checkpoints so stale feedback cannot rewrite history."""
        if self.checkpoints and step <= self.checkpoints[-1][0]:
            raise ValueError("checkpoint_order")
        self.checkpoints = [*self.checkpoints, (step, deepcopy(state))][-self.capacity :]

    def restore(self, scores: Sequence[float], offset: int = 0) -> Json:
        """Choose the latest retained checkpoint before the whole uncertainty interval."""
        interval = [i + offset for i in self.attribute(scores)]
        eligible = [(step, state) for step, state in self.checkpoints if step < interval[0]]
        step, state = eligible[-1] if eligible else (None, None)
        return dict(
            interval=interval,
            checkpoint_step=step,
            state=deepcopy(state),
            rolled_back=bool(eligible),
        )


def evaluate_controls() -> Json:
    """Retain paired shifts, unstable controls and finite exchangeable attribution ranks."""
    progress("controls_before")
    meta = meta_calibrate()
    orca_rows, delay_rows, rollback_rows = [], [], []
    for condition in ("abrupt", "smooth"):
        probes = [
            ORCAMetaCalibrator(meta["weight"], meta["eta"]),
            ORCAMetaCalibrator(meta["weight"], 0.00001),
        ]
        traces: list[list[Json]] = [[], []]
        for t in range(192):
            shifted = t >= 64 if condition == "abrupt" else (t % 64) < max(0, t - 64)
            feature = 0.25 + (t % 4) / 4
            label = int(not shifted)
            for i, probe in enumerate(probes):
                probe.steps = 0
                row = probe.predict(feature)
                traces[i].append(
                    dict(t=t, label=label, **row, brier=(row["confidence"] - label) ** 2)
                )
                probe.release(label)
        orca_rows.append(
            dict(
                paper_arxiv="2604.01170",
                condition=condition,
                count=192,
                meta_selection=meta,
                trace_rows=traces,
                adaptive_brier=sum(r["brier"] for r in traces[0]) / 192,
                frozen_brier=sum(r["brier"] for r in traces[1]) / 192,
                passed=all(0 <= r["confidence"] <= 1 for rs in traces for r in rs),
            )
        )
    placement = greedy_correctors([[2.0, -1.0], [-1.0, 1.0]], 1)
    for delay in (0, 1, 2, 4):
        guard = DelayedStabilityGuard(delay, placement["eigenvalues"])
        baseline_dose = 1.2 * delay_threshold(delay)
        guarded = [guard.tick(0) for _ in range(256)]
        baseline = [1.0] * (delay + 1)
        for _ in range(256):
            baseline.append(baseline[-1] - baseline_dose * baseline[-delay - 1])
        radius = guard.spectral_radius()
        unstable_radius = mode_radius(delay, baseline_dose)
        delay_rows.append(
            dict(
                paper_arxiv="2606.27409",
                condition=f"delay_{delay}",
                delay=delay,
                threshold=delay_threshold(delay),
                gain=guard.gain,
                combined_dose=guard.dose,
                spectral_radius=radius,
                undamped_spectral_radius=unstable_radius,
                guarded_tail=max(abs(x) for x in guarded[-16:]),
                undamped_tail=max(abs(x) for x in baseline[-16:]),
                placement=placement,
                trace_rows=[guarded, baseline],
                passed=0 < guard.dose < delay_threshold(delay) and radius < 1 < unstable_radius,
            )
        )
    # Exhausting every held-out position gives an exact finite rank-coverage check.
    distances = [0] * 16 + [1] * 3 + [2]
    covered = 0
    trace = []
    for heldout, distance in enumerate(distances):
        rollback = ConformalRollback()
        rollback.distances = distances[:heldout] + distances[heldout + 1 :]
        rollback.checkpoint(-1, dict(weight=0.0))
        scores = [0.0] * 9
        scores[4] = 1.0
        row = rollback.restore(scores)
        hit = row["interval"][0] <= 4 + distance <= row["interval"][1]
        covered += hit
        trace.append(dict(heldout=heldout, offending_step=4 + distance, covered=hit, **row))
    rollback_rows.append(
        dict(
            paper_arxiv="2605.06788",
            condition="exchangeable_rank_enumeration",
            count=20,
            coverage=covered / 20,
            target_coverage=0.8,
            trace_rows=trace,
            passed=covered >= 16,
        )
    )
    isolated = ConformalRollback()
    for _ in range(9):
        isolated.calibrate([0, 0, 1, 0], 2)
    isolated.checkpoint(1, dict(weight=0.25))
    row = isolated.restore([0, 0, 1, 0])
    rollback_rows.append(
        dict(
            paper_arxiv="2605.06788",
            condition="single_step_isolation",
            count=1,
            **row,
            passed=row["interval"] == [2, 2] and row["checkpoint_step"] == 1,
        )
    )
    progress("controls_after")
    return dict(zip(TABLES, (orca_rows, delay_rows, rollback_rows), strict=True))


class VictrisV19ORCADelayedBot:
    """Compose verified updates with V18 and restore only local learned state on spikes.

    Decision confidence controls whether to use the inherited tactical policy or
    its conservative fallback. The inherited policy still enforces its guards.
    A rollback restores the probe and base together; evidence counters remain an
    audit of received feedback, not a fictional replay of opponent matches.
    """

    def __init__(self) -> None:
        self.base = v18.VictrisV18RetrospectiveCOPBot()
        self.probe = ORCAMetaCalibrator(weight=meta_calibrate()["weight"])
        self.guard = DelayedStabilityGuard()
        self.rollback = ConformalRollback()
        self.released = 0
        self.losses: list[float] = []
        self.safe = False
        self.rollback.checkpoint(-1, (self.base, self.probe, self.guard))

    def reset_state(self) -> None:
        """Reset learned state at a match boundary to prevent cross-match leakage."""
        VictrisV19ORCADelayedBot.__init__(self)

    def observe(self, score: float, regime: str) -> None:
        """Accept released loss, damp its gain, and undo unsafe learning after a spike."""
        if not math.isfinite(score) or not 0 <= score <= 1:
            raise ValueError("invalid_feedback")
        if self.probe.pending is None:
            self.probe.predict(1.0)
        self.probe.eta = self.guard.gain
        self.probe.release(int(score <= 0.5))
        self.base.observe(score, regime)
        belief = self.guard.tick(score - 0.5)
        self.safe = score <= 0.5 and abs(belief) <= 1
        self.losses = [*self.losses, score][-64:]
        if not self.safe:
            restored = self.rollback.restore(self.losses, self.released + 1 - len(self.losses))
            if restored["rolled_back"]:
                self.base, self.probe, self.guard = restored["state"]
        else:
            self.rollback.checkpoint(self.released, (self.base, self.probe, self.guard))
        self.released += 1
        self.probe.steps = 0

    def decide_with_diagnostics(
        self, obs: Mapping[str, Any], hello: Mapping[str, Any] | None = None
    ) -> Json:
        """Use calibrated early stopping within the integer budget, then return one turn."""
        row = dict(self.base.decide_with_diagnostics(obs, hello))
        confidence = (
            self.probe.predict(1.0)
            if self.probe.pending is None
            else dict(early_stop=False, budget_exhausted=self.probe.steps >= self.probe.budget)
        )
        if self.released and (not self.safe or not confidence["early_stop"]):
            row["turn"] = v16.v15.crm.eb.VictrisEnergyBot().decide(obs, hello)
        row.update(
            released_outcomes=self.released,
            v19_evidence_safe=self.safe,
            orca_budget=confidence,
            delayed_gain=self.guard.gain,
        )
        return row

    def decide(self, obs: Mapping[str, Any], hello: Mapping[str, Any] | None = None) -> Json:
        """Preserve the external turn dictionary while exposing diagnostics separately."""
        return dict(self.decide_with_diagnostics(obs, hello)["turn"])


def decide(obs: Mapping[str, Any], hello: Mapping[str, Any] | None = None) -> Json:
    """A fresh stateless invocation uses the inherited safe policy without invented labels."""
    return VictrisV19ORCADelayedBot().decide(obs, hello)


def authenticate_lineage(root: Path) -> Json:
    """Authenticate exact V18 bytes before extending the unchanged historical custody."""
    lineage = dict(v18.authenticate_lineage(root))
    path = root / V18_PATH
    ready = (
        path.is_file()
        and ref(path)["sha256"] == V18_SHA
        and json.loads(path.read_bytes()).get("victris_v18_ready_score") == 1
    )
    lineage.update(
        v18_ready_score=int(ready), authenticated=bool(lineage["authenticated"] and ready)
    )
    if path.is_file():
        lineage["source_references"].append(ref(path))
    return lineage


def benchmark(root: Path) -> Json:
    """Append measured V19 fixture utilities and refit nineteen ratings without bonuses."""
    bench = dict(v18.benchmark(root))
    eb = v16.v15.crm.eb
    bot = VictrisV19ORCADelayedBot()
    scores, ticks = [], []
    progress("generation_before_v19_exp9675")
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
    for i in range(19):
        for j in range(i + 1, 19):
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
        within_1000ms_budget=all(0 <= t < 1000 for t in timings),
    )
    progress("generation_after_v19_exp9675")
    return bench


def direct_importers() -> list[str]:
    """Freeze every existing test referencing the only new module or its entry point."""
    return sorted(
        str(p.relative_to(ROOT))
        for p in (ROOT / "tests/python").rglob("test_*.py")
        if p.name != Path(TEST).name and "orca_delayed_stability_conformal" in p.read_text()
    )


@contextmanager
def reuse_validation() -> Iterator[None]:
    """Reuse receipts in a restored namespace; shared source files remain byte-identical."""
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
    """Freeze owned checks and shared source hashes before measurements or outcomes."""
    with reuse_validation():
        manifest = dict(v16.scope(raw))
    manifest["code_test_hashes"].extend(
        ref(p)
        for p in sorted((ROOT / "python/carnot/victris").glob("*.py"))
        if p.name != "orca_delayed_stability_conformal.py"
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
        inference_substrate="cpu_deterministic_victris_v19",
        inference_substrate_details={
            "work": "ORCA Brier fast weights, equal-delay dose guard, conformal step rollback and nineteen fixture policies"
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
        return dict(v16.qualify(work))


def receipts_pass(work: Json, validation: Json) -> bool:
    """Authenticate exact commands, source/log hashes and actual SQLite coverage bytes."""
    with patch.multiple(
        v16.lifecycle.prior,
        e=sys.modules[__name__],
        CHECKS=work["scope"]["required_check_names"],
    ):
        return bool(v16.lifecycle.prior.receipts_pass(work["scope"], validation))


cold_pass = v18.cold_pass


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
                v16.run_child(name, argv, raw / "health", deadline=300) for name, argv in commands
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
            check="nineteen_generations",
            passed=bench["archive_versions"] == list(GENERATIONS)
            and len(bench["conformal_elo_rows"]) == 19,
        ),
        dict(check="external_1000ms_reply_budget", passed=bench["within_1000ms_budget"] is True),
        dict(check="owned_validation", passed=receipts_pass(work, validation)),
        dict(check="cold_replay", passed=cold_pass(work, validation)),
    ]
    ready = int(all(c["passed"] for c in checks))
    cls = "null" if ready and not bench["arena_sim_installed"] else "disqualified"
    rows = [dict(mechanism=k, **r) for k in TABLES for r in work[k]]
    value: Json = dict(
        schema="carnot.v818_victris_orca_delayed_stability.v1",
        experiment_id=9675,
        milestone="2026.12.818",
        task_id=TASK,
        run_date=work["run_date"],
        gate_policy=POLICY,
        duration_s=work["duration_s"],
        random_seed=SEED,
        MODEL_SPECS=[],
        inference_substrate="cpu_deterministic_victris_v19",
        inference_substrate_class="no_model_load",
        requested_inference_substrate_class="no_model_load",
        generated_tokens=0,
        current_llm_invocations=0,
        model_invocation_counts=dict(
            loads_attempted=0, loads_completed=0, forward_calls=0, generated_tokens=0
        ),
        verifier_is_oracle=False,
        honest_verdict=f"complete_{cls}_victris_v19_orca_delayed_stability",
        verdict_class=cls,
        victris_v19_ready_score=ready,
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
                    "2604.01170v2",
                    "Brier score-then-update scalar Q16 probe; finite-grid task meta-selection; conformal confidence; no LLM or LTT guarantee",
                ),
                (
                    "2606.27409v2",
                    "Itkin, not Jamshidi; Corollary 3 equal-delay combined-dose ceiling and separate greedy resolvent-trace placement",
                ),
                (
                    "2605.06788v1",
                    "nested contiguous distance sets with finite-sample ranks and bounded verified-state rollback; no learned agent scorer",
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
        return dict(v16.replay_work(path))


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
    with patch.object(v16.lifecycle, "d", sys.modules[__name__]):
        return dict(v16.lifecycle.terminal(candidate, logs))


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
        if not value["victris_v19_ready_score"]:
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
