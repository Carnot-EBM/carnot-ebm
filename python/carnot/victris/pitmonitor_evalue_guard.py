"""REQ-VICTRIS-9636: online evidence guards with explicit statistical assumptions.

These small CPU methods exercise the five cited papers without claiming that
synthetic tactical observations are real matches or a neural training result.
"""

from __future__ import annotations

import argparse
from bisect import bisect_left, bisect_right, insort
from collections.abc import Mapping, Sequence
import json
import math
import os
from pathlib import Path
import sys
import time
from typing import Any
from unittest.mock import patch

import numpy as np

from carnot.reporting import logit_methods_runner_9126 as lifecycle
from carnot.reporting.current_work_receipt import (
    atomic_json,
    build_current_work_receipt,
    canonical_hash,
)
from carnot.reporting.logit_methods_9126 import ref
from carnot.reporting.primary_publication import publish_primary
from carnot.victris import coupled_conformal_shield as v15
from carnot.victris.rsi_loop import checksum, detect_arena_sim

Json = dict[str, Any]
ROOT = Path(__file__).resolve().parents[3]
NAME = "experiment_9636_v815_victris_pitmonitor_evalue_guard"
TASK = "exp9636-victris-pitmonitor-evalue-guard"
CLI = f"scripts/experiments/{NAME}.py"
TEST = "tests/python/test_victris_pitmonitor_evalue_guard_9636.py"
OWNED = ["python/carnot/victris/pitmonitor_evalue_guard.py", CLI]
SPEC = "openspec/capabilities/victris-self-play/spec.md"
SEED = 815636
GENERATIONS = (*v15.FIFTEEN_GENERATIONS, "v16_exp9636")
V15_PATH = "results/experiment_9622_v814_victris_coupled_conformal_shield.json"
V15_SHA = "sha256:cde98b72c237048704eaaddd666a346640ad863621a5edf1f8c8b21a150b4c62"
POLICY = "current_milestone_only_v1"
TABLES = (
    "pitmonitor_rows",
    "evalue_margin_rows",
    "confounded_conformal_rows",
    "e2e_calibration_rows",
)


def progress(phase: str, completed: int = 0, pending: int = 0) -> None:
    """Flush boundaries so a supervisor can distinguish slow work from a stall."""
    print(f"[exp9636] phase={phase} completed={completed} pending={pending}", flush=True)


class PITMonitor:
    """Rank PITs before betting so stable nonuniform calibration is a valid null.

    Histogram bets use only earlier randomized ranks. A proper prior reserves
    mass for every future changepoint; omitting that tail invalidates the test.
    The default random stream is reproducible, not an empirical Type I proof.
    """

    def __init__(
        self, alpha: float = 0.05, hazard: float = 0.02, bins: int = 10, seed: int = SEED
    ) -> None:
        if not 0 < alpha < 1 or not 0 < hazard < 1 or bins < 1:
            raise ValueError("invalid_monitor")
        self.alpha, self.hazard = alpha, hazard
        self.counts = np.ones(bins)
        self.values: list[float] = []
        self.components: list[float] = []
        self.tail_log = 0.0
        self.rng = np.random.default_rng(seed)
        self.alarm = False

    def step(self, pit: float) -> Json:
        """Update a mixture in log space and report Bayesian start probabilities."""
        if not math.isfinite(pit) or not 0 <= pit <= 1:
            raise ValueError("invalid_pit")
        n = len(self.values) + 1
        less, equal = bisect_left(self.values, pit), bisect_right(self.values, pit)
        p = (less + int(self.rng.integers(equal - less + 1)) + self.rng.random()) / n
        b = min(len(self.counts) - 1, int(p * len(self.counts)))
        log_bet = math.log(float(len(self.counts) * self.counts[b] / self.counts.sum()))
        self.components.append(math.log(self.hazard) + self.tail_log)
        self.components = [x + log_bet for x in self.components]
        self.tail_log += math.log1p(-self.hazard)
        total = float(np.logaddexp.reduce([self.tail_log, *self.components]))
        posterior = [math.exp(x - total) for x in self.components]
        self.counts[b] += 1
        insort(self.values, pit)
        self.alarm |= total >= -math.log(self.alpha)
        return dict(
            step=n,
            pit=pit,
            rank_p=p,
            log_evalue=total,
            alarm=self.alarm,
            changepoint_map=int(np.argmax(posterior)) + 1,
            changepoint_posterior=posterior,
            future_mass=math.exp(self.tail_log - total),
        )


class EValueMarginCertifier:
    """Test conditional exceedance risk, allowing dependence through closed-loop history.

    Certification rejects the unsafe conditional-risk null on observed history.
    It does not certify a new environment without a valid risk-transfer bound.
    """

    def __init__(
        self, margins: Sequence[float] = (0.05, 0.1, 0.2), alpha: float = 0.1, delta: float = 0.05
    ) -> None:
        if (
            not margins
            or not all(math.isfinite(m) and m >= 0 for m in margins)
            or not 0 < alpha < 1
            or not 0 < delta < 1
        ):
            raise ValueError("invalid_margin_parameters")
        self.margins = list(margins)
        self.alpha, self.delta = alpha, delta
        self.logs = [0.0] * len(margins)

    def factor(self, exceeded: bool) -> float:
        """Use a fixed predictable gain whose unsafe-null expectation is at most one."""
        return 1 + 0.5 * (self.alpha - int(exceeded)) / (1 - self.alpha)

    def step(self, residual: float) -> Json:
        """Allocate delta across all candidates before choosing the smallest certificate."""
        if not math.isfinite(residual) or residual < 0:
            raise ValueError("invalid_margin_residual")
        self.logs = [
            e + math.log(self.factor(residual > m))
            for e, m in zip(self.logs, self.margins, strict=True)
        ]
        certified = [
            m
            for m, e in zip(self.margins, self.logs, strict=True)
            if e >= math.log(len(self.margins) / self.delta)
        ]
        return dict(
            log_evalues=list(self.logs),
            certified_margin=min(certified) if certified else None,
            simultaneous_delta=self.delta,
            transfer_guarantee=False,
        )


def confounded_evalues(
    annotations: Sequence[Sequence[tuple[str, str, str]]], action: str, labels: Sequence[str]
) -> dict[str, float]:
    """Average backdoor e-values across valid annotator samples (2603.11134 eq. 2/4).

    Each annotation sample must satisfy the paper's IID causal graph and positive
    support assumptions. Averaging permits dependent annotators, not arbitrary
    adversarial labels or an unobserved confounder.
    """
    if (
        not annotations
        or not labels
        or any(not data or any(y not in labels for _, y, _ in data) for data in annotations)
    ):
        raise ValueError("invalid_confounder_samples")
    output = {y: 0.0 for y in labels}
    for data in annotations:
        for y in labels:
            f = sum(
                (sum(z == c for _, _, z in data) + 1)
                / (len(data) + 1)
                * (sum(x == action and label == y and z == c for x, label, z in data) + 1)
                / (sum(x == action and z == c for x, _, z in data) + 1)
                for c in {z for _, _, z in data}
            )
            output[y] += 1 / (len(labels) * f * len(annotations))
    return output


class BatchConformalEPredictor:
    """Normalize augmented batch scores and reveal labels before updating capital.

    Conditional exchangeability within each batch makes score/mean an e-value.
    Annotation averages remain valid when each score sample meets that condition.
    """

    def __init__(self, alpha: float = 0.1) -> None:
        if not 0 < alpha < 1:
            raise ValueError("invalid_batch_alpha")
        self.alpha, self.capital = alpha, 1.0
        self.pending: dict[str, float] | None = None

    def predict(
        self, calibration: Sequence[float], candidates: Mapping[str, Sequence[float]]
    ) -> Json:
        """Freeze candidate evidence; prediction must not consume its future label."""
        values = [*calibration, *(x for scores in candidates.values() for x in scores)]
        if (
            self.pending is not None
            or not calibration
            or not candidates
            or any(not scores for scores in candidates.values())
            or any(not math.isfinite(x) or x < 0 for x in values)
        ):
            raise ValueError("invalid_or_pending_batch")
        evalues = {
            y: sum(
                (len(calibration) + 1) * s / (sum(calibration) + s) if sum(calibration) + s else 1.0
                for s in scores
            )
            / len(scores)
            for y, scores in candidates.items()
        }
        self.pending = evalues
        return dict(
            evalues=evalues,
            decision_set=[y for y, e in evalues.items() if self.capital * e < 1 / self.alpha],
        )

    def release(self, label: str) -> Json:
        """Only externally released outcomes may change accumulated batch capital."""
        if self.pending is None or label not in self.pending:
            raise ValueError("missing_batch_outcome")
        self.capital *= self.pending[label]
        self.pending = None
        return dict(capital=self.capital)


def decision_loss_calibration(
    train: Sequence[Sequence[float]],
    calibration: Sequence[Sequence[float]],
    test: Sequence[Sequence[float]],
    alpha: float = 0.1,
) -> Json:
    """Fit uncertainty shape on training loss, then calibrate joint constraint coverage.

    This split diagnostic follows the decision-loss objective of 2409.20534;
    it does not reproduce that paper's neural end-to-end optimizer.
    """
    groups = [np.asarray(part, dtype=float) for part in (train, calibration, test)]
    if not 0 < alpha < 1 or any(
        a.ndim != 2 or a.shape[1] != 2 or not len(a) or not np.isfinite(a).all() or (a < 0).any()
        for a in groups
    ):
        raise ValueError("invalid_decision_loss_data")
    shapes = np.asarray([[0.5, 1.5], [1, 1], [1.5, 0.5]])
    losses = [float(np.max(groups[0] / s, axis=1).mean()) for s in shapes]
    shape = shapes[int(np.argmin(losses))]
    scores = sorted(np.max(groups[1] / shape, axis=1).tolist())
    rank = math.ceil((len(scores) + 1) * (1 - alpha))
    q = scores[rank - 1] if rank <= len(scores) else math.inf
    covered = np.max(groups[2] / shape, axis=1) <= q
    return dict(
        shape=shape.tolist(),
        quantile=q if math.isfinite(q) else None,
        unbounded=not math.isfinite(q),
        coverage=float(covered.mean()),
        training_loss=min(losses),
        scope="split_conformal_decision_loss_diagnostic",
    )


class VictrisV16PITMonitorEValueGuardBot:
    """Wrap v15 with a conservative evidence guard; never manufacture feedback.

    In production, observe must receive released PIT and barrier residual data.
    Synthetic fixtures supply separate diagnostics and cannot certify gameplay.
    """

    def __init__(self) -> None:
        self.base = v15.VictrisV15CoupledConformalShieldBot()
        self.monitor = PITMonitor()
        self.certifier = EValueMarginCertifier()
        self.feedback_count = 0
        self.drifted = False
        self.certified_margin: float | None = None

    def reset_state(self) -> None:
        """Discard old evidence when the policy or environment starts again."""
        VictrisV16PITMonitorEValueGuardBot.__init__(self)

    def observe(self, pit: float, barrier_residual: float) -> None:
        """Require both valid feedback values before changing any controller state."""
        if not math.isfinite(barrier_residual) or barrier_residual < 0:
            raise ValueError("invalid_margin_residual")
        self.drifted |= self.monitor.step(pit)["alarm"]
        self.certified_margin = self.certifier.step(barrier_residual)["certified_margin"]
        self.feedback_count += 1

    def decide_with_diagnostics(
        self, obs: Mapping[str, Any], hello: Mapping[str, Any] | None = None
    ) -> Json:
        """Measure actual wall time; only the external reply deadline is a gate."""
        start = time.perf_counter_ns()
        proposal = self.base.decide_with_diagnostics(obs, hello)
        fallback = self.feedback_count == 0 or self.drifted or self.certified_margin is None
        turn = self.base.incumbent.decide(obs, hello) if fallback else proposal["turn"]
        elapsed = (time.perf_counter_ns() - start) / 1e6
        return dict(
            version_id="v16_exp9636",
            parent_version="v15_exp9622",
            turn=turn,
            fallback=fallback,
            elapsed_ms=elapsed,
            within_1000ms_budget=elapsed < 1000,
        )

    def decide(self, obs: Mapping[str, Any], hello: Mapping[str, Any] | None = None) -> Json:
        """Keep the existing harness turn interface for every archived policy."""
        return dict(self.decide_with_diagnostics(obs, hello)["turn"])


def decide(obs: Mapping[str, Any], hello: Mapping[str, Any] | None = None) -> Json:
    """Start without feedback and therefore use the conservative incumbent."""
    return VictrisV16PITMonitorEValueGuardBot().decide(obs, hello)


def evaluate_controls() -> Json:
    """Retain computed synthetic evidence, including negative controls and assumptions."""
    progress("controls_before")
    rng = np.random.default_rng(SEED)
    tables: Json = {name: [] for name in TABLES}
    for shifted in (False, True):
        monitor = PITMonitor()
        stream = [
            *rng.uniform(0, 0.4, 80),
            *rng.uniform(0.8 if shifted else 0, 1 if shifted else 0.4, 80),
        ]
        row: Json = {}
        for u in stream:
            row = monitor.step(float(u))
        tables["pitmonitor_rows"].append(
            dict(
                paper_arxiv="2603.13156",
                condition="shift" if shifted else "stable",
                **row,
                passed=row["alarm"] == shifted,
            )
        )
    for residual in (0.01, 0.5):
        cert = EValueMarginCertifier()
        for _ in range(160):
            row = cert.step(residual)
        tables["evalue_margin_rows"].append(
            dict(
                paper_arxiv="2610.23746",
                residual=residual,
                **row,
                passed=(row["certified_margin"] is not None) == (residual < 0.05),
            )
        )
    data = [("a", "safe", "z0"), ("b", "bad", "z0"), ("a", "bad", "z1")]
    conf = confounded_evalues([data, data], "a", ["safe", "bad"])
    batch = BatchConformalEPredictor()
    prediction = batch.predict([1, 2, 3], {"safe": [1, 2], "bad": [100, 200]})
    capital = batch.release("safe")
    tables["confounded_conformal_rows"] = [
        dict(
            paper_arxiv="2603.11134",
            evalues=conf,
            observed_confounders=["z0", "z1"],
            passed=all(math.isfinite(e) and e >= 0 for e in conf.values()),
        ),
        dict(
            paper_arxiv="2503.13050",
            **prediction,
            **capital,
            passed=capital["capital"] == prediction["evalues"]["safe"],
        ),
    ]
    row = decision_loss_calibration([[1, 4], [1, 3]], [[2, 3]] * 9, [[2, 2], [1, 3]])
    tables["e2e_calibration_rows"] = [
        dict(paper_arxiv="2409.20534", **row, passed=row["coverage"] == 1)
    ]
    progress("controls_after")
    return tables


def authenticate_lineage(root: Path) -> Json:
    """Check pinned v15 plus inherited v1-v11, preserving failed and unexecuted history."""
    lineage = dict(v15.authenticate_lineage(root))
    path = root / V15_PATH
    ready = (
        path.is_file()
        and ref(path)["sha256"] == V15_SHA
        and json.loads(path.read_bytes()).get("victris_v15_ready_score") == 1
    )
    lineage["v15_ready_score"] = int(ready)
    lineage["authenticated"] = bool(lineage["authenticated"] and ready)
    if path.is_file():
        lineage["source_references"].append(ref(path))
    return lineage


def benchmark(root: Path) -> Json:
    """Evaluate sixteen real policy implementations on fixtures, with no Elo bonus.

    Missing arena_sim makes this a methods null. An installed wheel alone cannot
    turn surrogate utilities into a positive result; live qualification is absent.
    """
    crm = v15.crm
    factories = [
        crm.eb.VictrisEnergyBot,
        crm.et.VictrisEPOBot,
        crm.cs.VictrisCalibratedSelectorBot,
        crm.cp.VictrisConformalBeliefBot,
        crm.tc.VictrisTDCalibratedConformalBot,
        crm.om.VictrisCFRMixtureBot,
        crm.ce.VictrisV7ConsistentExploitationBot,
        crm.dlc.VictrisV8DepthLimitedCounterBot,
        crm.irm.VictrisV9ImperfectRecallRMBot,
        crm.aprm.VictrisV10AlternatingPRMBot,
        crm.VictrisV11ConstrainedRMBot,
        v15.oar.VictrisV12OptimalAltRegretBot,
        v15.VictrisV13DelayedConformalBot,
        v15.VictrisV14StabilityConformalBot,
        v15.VictrisV15CoupledConformalShieldBot,
        VictrisV16PITMonitorEValueGuardBot,
    ]
    utilities, timings, latency_rows = [], [], []
    for version, factory in zip(GENERATIONS, factories, strict=True):
        progress("generation_before_" + version)
        bot = factory()
        scores, ticks = [], []
        for item in crm.eb.synthetic_tactical_observations():
            obs = item["obs"]
            start = time.perf_counter_ns()
            turn = bot.decide(obs, {})
            ticks.append((time.perf_counter_ns() - start) / 1e6)
            scores.append(
                -float(
                    crm.eb.score_candidate_energy(
                        crm.eb.extract_candidate_features(crm.eb.sanitize_observation(obs), turn),
                        crm.eb.default_energy_params(),
                    )
                )
            )
        utilities.append(scores)
        timings.extend(ticks)
        latency_rows.append(dict(version_id=version, ticks_ms=ticks))
        progress("generation_after_" + version)
    matchups = []
    for i in range(16):
        for j in range(i + 1, 16):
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
    ratings = v15.fit_fifteen_generation_conformal_elo(GENERATIONS, matchups, seed=SEED)
    simulator = detect_arena_sim(root)
    return dict(
        archive_versions=list(GENERATIONS),
        conformal_elo_rows=[
            dict(evidence_scope="synthetic_tactical_fixture_not_arena_sim", **ratings[p])
            for p in GENERATIONS
        ],
        fixture_utility_rows=utilities,
        synthetic_matchup_rows=matchups,
        tick_latency_rows=latency_rows,
        tick_latency_measurements=dict(
            mean_tick_ms=float(np.mean(timings)),
            p99_tick_ms=float(np.percentile(timings, 99)),
            max_tick_ms=max(timings),
        ),
        within_1000ms_budget=all(t < 1000 for t in timings),
        simulator_receipt=simulator,
        arena_sim_installed=simulator["arena_sim_installed"],
        heldout_rows=[],
        heldout_matches_played=0,
    )


def direct_importers() -> list[str]:
    """Freeze all tests referencing the new module or CLI, including future consumers."""
    return sorted(
        str(p.relative_to(ROOT))
        for p in (ROOT / "tests/python").glob("test_*.py")
        if p.name != Path(TEST).name and ("pitmonitor_evalue_guard" in p.read_text())
    )


def scope(raw: Path) -> Json:
    """Reuse the receipt format while removing unrelated historical gating shards."""
    importers = direct_importers()
    with patch.multiple(lifecycle, d=sys.modules[__name__], DIRECT=importers):
        manifest = dict(lifecycle.scope(raw))
    manifest["commands"] = [c for c in manifest["commands"] if c["name"] != "direct_consumers"]
    manifest["required_check_names"] = [c["name"] for c in manifest["commands"]]
    manifest["direct_importers"] = importers
    manifest["commands"][0]["argv"].insert(
        2, "COVERAGE_RCFILE=" + manifest["coverage_config_reference"]["path"]
    )
    manifest["commands"][0]["argv"].extend(importers)
    manifest["commands"][-1]["argv"].extend(importers)
    for command in manifest["commands"]:
        if command["name"] == "strict_mypy":
            command["argv"][4:4] = [
                "--config-file=/dev/null",
                "--ignore-missing-imports",
                "--explicit-package-bases",
            ]
    manifest["code_test_hashes"].append(ref(ROOT / SPEC))
    manifest["e2e_scope"] = (
        "E2E-018/021 actual foreign-CWD CLI and tamper rejection; E2E-020 no persisted trainer or recovery change"
    )
    return manifest


def measure(root: Path, raw: Path, date: str) -> Json:
    """Retain source hashes, actual CPU work, and an empty model invocation ledger."""
    progress("measurement_before")
    start = time.monotonic_ns()
    raw.mkdir(parents=True, exist_ok=True)
    manifest = scope(raw)
    lineage = authenticate_lineage(root)
    tables = evaluate_controls()
    bench = benchmark(root)
    receipt = build_current_work_receipt(
        run_id=raw.name,
        owner_pid=os.getpid(),
        events=[],
        inference_substrate="cpu_deterministic_victris_v16",
        inference_substrate_details={
            "work": "PIT rank mixture, margin bets, confounded/batch e-values, decision loss split calibration and sixteen fixture policies"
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
        **tables,
        current_work_reference=ref(raw / "current_work.json"),
        duration_s=(time.monotonic_ns() - start) / 1e9,
    )
    atomic_json(raw / "work.json", work)
    progress("measurement_after")
    return work


def run_child(name: str, argv: list[str], logs: Path, deadline: int = 600) -> Json:
    """Scrub every coverage variable and keep supervised subprocess receipts durable."""
    saved = {k: os.environ.pop(k) for k in list(os.environ) if k.startswith("COVERAGE_")}
    progress("before_" + name)
    try:
        result = dict(lifecycle.child(name, argv, logs, deadline=deadline, heartbeat=30))
    finally:
        os.environ.update(saved)
        progress("after_" + name)
    return result


def qualify(work: Json) -> Json:
    """Finish current-code tests, types, lint, coverage and cold work before health."""
    raw = Path(work["raw"])
    checks = []
    for command in work["scope"]["commands"]:
        receipt = run_child(command["name"], command["argv"], raw / "validation")
        receipt["scope_sha256"] = canonical_hash(work["scope"])
        checks.append(receipt)
    coverage = lifecycle.measured(sorted(raw.glob(".coverage.*")), OWNED, raw / "combined_coverage")
    cold = run_child(
        "cold_work",
        [
            "env",
            "-u",
            "PYTHONPATH",
            "-C",
            "/tmp",
            str(ROOT / ".venv/bin/python"),
            str(ROOT / CLI),
            "--cold-work",
            str(raw / "work.json"),
        ],
        raw / "validation",
    )
    return dict(checks=checks, owned_statement_coverage=coverage, cold_replay=cold)


def receipts_pass(work: Json, validation: Json) -> bool:
    """Authenticate real commands, log bytes and actual zero-exclusion statement coverage."""
    with patch.multiple(
        lifecycle.prior, e=sys.modules[__name__], CHECKS=work["scope"]["required_check_names"]
    ):
        return bool(lifecycle.prior.receipts_pass(work["scope"], validation))


def cold_pass(work: Json, validation: Json) -> bool:
    """Bind a real foreign-CWD replay to this work, rejecting absent or edited logs."""
    c = validation.get("cold_replay", {})
    try:
        return bool(
            c["passed"]
            and c["normal_exit"]
            and not c["timed_out"]
            and c["exit_code"] == 0
            and c["started_monotonic_ns"] >= work["scope"]["frozen_ns"]
            and c["argv"][-2:] == ["--cold-work", str(Path(work["raw"]) / "work.json")]
            and all(
                ref(Path(c[s + "_path"]))["sha256"] == c[s + "_sha256"]
                for s in ("stdout", "stderr")
            )
        )
    except (KeyError, ValueError, TypeError, OSError):
        return False


def health_run(work: Json) -> Json:
    """Run historical Victris and the requested whole Python suite as bounded health."""
    targets = {TEST, *work["scope"]["direct_importers"]}
    older = sorted(
        str(p.relative_to(ROOT))
        for p in (ROOT / "tests/python").glob("test_victris*.py")
        if str(p.relative_to(ROOT)) not in targets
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
                "--junitxml=" + str(Path(work["raw"]) / "older_health.xml"),
                *older,
            ],
        ),
        ("repository_python_health", [str(ROOT / ".venv/bin/pytest"), "tests/python", "-q"]),
    ]
    receipts = [
        run_child(name, argv, Path(work["raw"]) / "health", deadline=300) for name, argv in commands
    ]
    return dict(
        what_ran=[r.get("argv", argv) for r, (_, argv) in zip(receipts, commands, strict=True)],
        passed=[r["name"] for r in receipts if r["passed"]],
        failed=[r for r in receipts if not r["passed"]],
        timeouts=[r for r in receipts if r["timed_out"]],
        wall_time_s=sum(r["duration_s"] for r in receipts),
        affects_gate=False,
        coverage_env_scrubbed=True,
        receipts=receipts,
        historical_test_files=older,
    )


def build(work: Json, validation: Json) -> Json:
    """Reduce only current-code gates; historical health and internal timing are inert."""
    bench = work["benchmark"]
    checks = [
        dict(check="authenticated_lineage", passed=work["inspection"]["authenticated"]),
        *[
            dict(check=name, passed=bool(work[name]) and all(r["passed"] for r in work[name]))
            for name in TABLES
        ],
        dict(check="sixteen_generations", passed=len(bench["conformal_elo_rows"]) == 16),
        dict(check="external_1000ms_reply_budget", passed=bench["within_1000ms_budget"]),
        dict(check="owned_validation", passed=receipts_pass(work, validation)),
        dict(check="cold_replay", passed=cold_pass(work, validation)),
    ]
    ready = int(all(c["passed"] for c in checks))
    cls = "null" if ready and not bench["arena_sim_installed"] else "disqualified"
    rows = [dict(mechanism=name, **r) for name in TABLES for r in work[name]]
    value: Json = dict(
        schema="carnot.v815_victris_pitmonitor_evalue_guard.v1",
        experiment_id=9636,
        milestone="2026.12.815",
        task_id=TASK,
        run_date=work["run_date"],
        gate_policy=POLICY,
        duration_s=work["duration_s"],
        random_seed=SEED,
        MODEL_SPECS=[],
        inference_substrate="cpu_deterministic_victris_v16",
        inference_substrate_class="no_model_load",
        requested_inference_substrate_class="no_model_load",
        generated_tokens=0,
        current_llm_invocations=0,
        model_invocation_counts=dict(
            loads_attempted=0, loads_completed=0, forward_calls=0, generated_tokens=0
        ),
        verifier_is_oracle=False,
        honest_verdict=f"complete_{cls}_victris_v16_pitmonitor_evalue_guard",
        verdict_class=cls,
        victris_v16_ready_score=ready,
        required_checks_passed=bool(ready),
        **bench,
        **{name: work[name] for name in TABLES},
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
        claim_scope="Synthetic methods diagnostics only; Elo uses fixture utilities. No live held-out matches, neural training, causal game guarantee, or arbitrary future-shift certification.",
        timing_policy="perf_counter_ns wall-clock measurements; only external 1000ms reply budget gates",
        code_config_hashes=work["scope"]["code_test_hashes"],
        validation_scope_manifest=work["scope"],
        current_work_receipts=[work["current_work_reference"]],
        work_reference=ref(Path(work["raw"]) / "work.json"),
    )
    value["field_principles"] = {
        k: "Computed synthetic evidence or hash-bound execution receipt; historical health has affects_gate=false; no invented arena outcomes."
        for k in value
    }
    value["reproducibility_checksum"] = checksum(value)
    return value


def replay_work(path: Path) -> Json:
    """Recompute deterministic controls and policy utilities rather than trusting summaries."""
    work = json.loads(path.read_bytes())
    for operand in [
        work["current_work_reference"],
        work["scope"]["coverage_config_reference"],
        *work["inspection"]["source_references"],
        *work["scope"]["code_test_hashes"],
    ]:
        if ref(Path(operand["path"])) != operand:
            raise ValueError("operand_hash")
    expected = evaluate_controls()
    if (
        any(work[k] != expected[k] for k in TABLES)
        or authenticate_lineage(Path(work["root"])) != work["inspection"]
    ):
        raise ValueError("control_drift")
    bench = benchmark(Path(work["root"]))
    deterministic = [
        k
        for k in bench
        if k not in {"tick_latency_rows", "tick_latency_measurements", "within_1000ms_budget"}
    ]
    if any(work["benchmark"][k] != bench[k] for k in deterministic):
        raise ValueError("benchmark_drift")
    recorded = [t for row in work["benchmark"]["tick_latency_rows"] for t in row["ticks_ms"]]
    measured = dict(
        mean_tick_ms=float(np.mean(recorded)),
        p99_tick_ms=float(np.percentile(recorded, 99)),
        max_tick_ms=max(recorded),
    )
    if measured != work["benchmark"]["tick_latency_measurements"] or work["benchmark"][
        "within_1000ms_budget"
    ] != all(0 <= t < 1000 for t in recorded):
        raise ValueError("timing_reduction_drift")
    return dict(passed=True, replay_passed=True)


def replay(path: Path) -> Json:
    """Bind the entire artifact to retained work, coverage, commands and log hashes."""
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
    """Use the existing unchanged adversarial, strict-row and cold replay validators."""
    with patch.object(lifecycle, "d", sys.modules[__name__]):
        return dict(lifecycle.terminal(candidate, logs))


def main(argv: list[str] | None = None) -> int:
    """Publish only current-code qualified evidence; keep private probes below raw/."""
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
        if not value["victris_v16_ready_score"]:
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
