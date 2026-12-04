"""REQ-VICTRIS-9701: deterministic, causal adaptations of three online safeguards.

These are HONEST_HEURISTIC CPU controls, not reproductions of the papers' training
algorithms. Coverage warnings do not restore arbitrary-shift validity. Ledger's
square-root envelopes are diagnostic scales under bounded, conditionally unbiased
noise, not certified regret bounds for this controller. Released fixture labels
are synthetic evidence; neither the live verifier nor the bot is an oracle.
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
from carnot.victris import cco_probeguard_conformal as v20
from carnot.victris.rsi_loop import checksum

Json = dict[str, Any]
ROOT = Path(__file__).resolve().parents[3]
NAME = "experiment_9701_v820_victris_continual_ledger_verify"
TASK = "exp9701-victris-continual-ledger-verify"
CLI = f"scripts/experiments/{NAME}.py"
TEST = "tests/python/test_victris_continual_ledger_verify_9701.py"
OWNED = ["python/carnot/victris/continual_ledger_verify_conformal.py", CLI]
SPEC = v20.SPEC
SEED = 820701
POLICY = "current_milestone_only_v1"
GENERATIONS = (*v20.GENERATIONS, "v21_exp9701")
TABLES = ("continual_calibration_rows", "ledger_noisy_constraint_rows", "verify_amplify_rows")
V20_PATH = "results/" + v20.NAME + ".json"
V20_SHA = "sha256:7b41cf863d3fd261df33fde69bdeedb43bfd2a758c7e7022ad1c375d17f1c2b5"
v16, eb = v20.v16, v20.eb


def progress(phase: str, completed: int = 0, pending: int = 0) -> None:
    """Flush boundaries so a slow subprocess is distinguishable from a stalled run."""
    print(f"[exp9701] phase={phase} completed={completed} pending={pending}", flush=True)


class CoverageCollapseMonitor:
    """Compare adjacent windows so accuracy retention cannot hide coverage collapse."""

    def __init__(self, window: int = 16, tolerance: float = 0.05) -> None:
        if not 2 <= window <= 512 or not 0 < tolerance < 1:
            raise ValueError("invalid_coverage_parameters")
        self.window, self.tolerance = window, tolerance
        self.labels: list[tuple[bool, bool]] = []

    def update(self, covered: bool, correct: bool) -> Json:
        """Use released booleans only; keep bounded memory across sequential updates."""
        if type(covered) is not bool or type(correct) is not bool:
            raise ValueError("invalid_coverage_labels")
        self.labels = [*self.labels, (covered, correct)][-2 * self.window :]
        warm = len(self.labels) == 2 * self.window
        previous, recent = self.labels[: self.window], self.labels[-self.window :]
        means = [
            [sum(r[i] for r in block) / len(block) for i in (0, 1)] for block in (previous, recent)
        ]
        coverage_drop = max(0.0, means[0][0] - means[1][0]) if warm else 0.0
        accuracy_drop = max(0.0, means[0][1] - means[1][1]) if warm else 0.0
        gap = coverage_drop - accuracy_drop
        return dict(
            coverage=means[1][0],
            accuracy=means[1][1],
            coverage_accuracy_gap=means[1][1] - means[1][0],
            coverage_drop=coverage_drop,
            accuracy_drop=accuracy_drop,
            excess_coverage_drop=gap,
            early_warning=gap > self.tolerance,
            tighten=gap > self.tolerance,
            rollback=gap > 2 * self.tolerance,
            calibrated=warm,
        )


class LedgerGuard:
    """Accumulate signed debt separately from hard violations to avoid a false bound.

    Projection keeps multipliers nonnegative; a variance bound and observed second
    moments damp uncertain feedback without clipping and biasing its signed value.
    Caller-supplied loss/comparator pairs measure regret, not a learned oracle.
    """

    def __init__(self, dim: int = 2, variance_bound: float = 0.04) -> None:
        if not 1 <= dim <= 16 or not math.isfinite(variance_bound) or variance_bound < 0:
            raise ValueError("invalid_ledger_parameters")
        self.variance_bound = variance_bound
        self.multipliers = [0.0] * dim
        self.total = [0.0] * dim
        self.minimum = [0.0] * dim
        self.budget = [0.0] * dim
        self.hard = [0.0] * dim
        self.squares = [0.0] * dim
        self.count = 0
        self.regret = 0.0

    def update(self, constraints: Sequence[float], loss: float, comparator: float) -> Json:
        """Validate the whole release before mutation; signed negative credit is retained."""
        v20.quantize(loss)
        v20.quantize(comparator)
        if len(constraints) != len(self.total) or any(
            not math.isfinite(x) or abs(x) > 1 for x in constraints
        ):
            raise ValueError("invalid_constraint_observation")
        self.count += 1
        self.regret += loss - comparator
        for i, value in enumerate(constraints):
            self.squares[i] += value * value
            eta = 1 / math.sqrt(1 + self.count * (1 + self.variance_bound) + self.squares[i])
            self.multipliers[i] = max(0.0, self.multipliers[i] + eta * value)
            self.total[i] += value
            self.budget[i] = max(self.budget[i], self.total[i] - self.minimum[i])
            self.minimum[i] = min(self.minimum[i], self.total[i])
            self.hard[i] += max(0.0, value)
        scale = math.sqrt(self.count * (1 + self.variance_bound))
        return dict(
            count=self.count,
            multipliers=list(self.multipliers),
            signed_cumulative_violation=list(self.total),
            budget_violation=list(self.budget),
            hard_violation=list(self.hard),
            comparator_regret=self.regret,
            regret_envelope=2 * scale,
            violation_envelope=2 * scale * math.sqrt(math.log(math.e * self.count)),
            envelope_is_guarantee=False,
            noise_assumption="conditionally_unbiased_bounded_variance",
        )


class VerifierGuard:
    """Track asymmetric released errors; lack of evidence widens the escalation region."""

    def __init__(self, window: int = 64) -> None:
        if not 2 <= window <= 512:
            raise ValueError("invalid_verifier_window")
        self.window = window
        self.labels: list[tuple[str, bool]] = []
        self.regime = ""
        self.shift_remaining = 0

    def update(self, decision: str, correct: bool, regime: str) -> None:
        """Record the issued decision and an independent label, never self-label a score."""
        if (
            decision not in ("accept", "reject", "escalate")
            or type(correct) is not bool
            or not regime
        ):
            raise ValueError("invalid_verifier_release")
        self.shift_remaining = (
            self.window if regime != self.regime else max(0, self.shift_remaining - 1)
        )
        self.labels = [*self.labels, (decision, correct)][-self.window :]
        self.regime = regime

    def assess(self, confidence: float, regime: str) -> Json:
        """Tighten accept after false accepts and reject after false rejects or shift."""
        v20.quantize(confidence)
        bad = sum(not truth for _, truth in self.labels)
        good = len(self.labels) - bad
        fa = sum(d == "accept" and not truth for d, truth in self.labels) / max(1, bad)
        fr = sum(d == "reject" and truth for d, truth in self.labels) / max(1, good)
        shift = regime != self.regime or self.shift_remaining > 0
        accept = min(1.0, 0.75 + 0.2 * fa + 0.05 * shift)
        reject = max(0.0, 0.25 - 0.2 * fr - 0.05 * shift)
        decision = "escalate"
        if bad and good:
            decision = (
                "accept"
                if confidence >= accept
                else "reject"
                if confidence <= reject
                else "escalate"
            )
        return dict(
            decision=decision,
            false_accept_rate=fa,
            false_reject_rate=fr,
            incorrect_count=bad,
            correct_count=good,
            accept_margin=accept,
            reject_margin=reject,
            shift=shift,
        )


def evaluate_controls() -> Json:
    """Exercise shift and negative controls without treating fixtures as real matches."""
    progress("controls_before")
    coverage_rows, ledger_rows, verify_rows = [], [], []
    for condition in ("stable", "coverage_collapse", "accuracy_only"):
        monitor = CoverageCollapseMonitor()
        trace = []
        for tick in range(48):
            covered = not (condition == "coverage_collapse" and tick >= 32)
            correct = not (condition == "accuracy_only" and tick >= 32)
            trace.append(monitor.update(covered, correct))
        coverage_rows.append(
            dict(
                paper_arxiv="2604.23987",
                condition=condition,
                trace_rows=trace,
                **trace[-1],
                passed=trace[-1]["rollback"] == (condition == "coverage_collapse"),
            )
        )
    for variance in (0.0, 0.25, 4.0):
        guard = LedgerGuard(variance_bound=variance)
        trace = []
        for tick in range(128):
            risky = guard.multipliers[0] < 0.5
            noise = (-1) ** tick * min(0.1, math.sqrt(variance))
            constraints = [(0.4 if risky else -0.4) + noise, -0.1]
            loss = 0.2 if risky else 0.8
            trace.append(
                dict(
                    constraints=constraints,
                    loss=loss,
                    comparator_loss=0.5,
                    **guard.update(constraints, loss, 0.5),
                )
            )
        ledger_rows.append(
            dict(
                paper_arxiv="2609.06921",
                condition=f"variance_{variance}",
                declared_variance_bound=variance,
                trace_rows=trace,
                **trace[-1],
                passed=all(math.isfinite(x) and x >= 0 for x in guard.multipliers),
            )
        )
    verifier = VerifierGuard()
    for _ in range(16):
        verifier.update("accept", True, "stable")
        verifier.update("reject", False, "stable")
    for condition, decision, truth, regime in [
        ("soundness", "accept", False, "stable"),
        ("completeness", "reject", True, "stable"),
        ("shift", "escalate", True, "shift"),
    ]:
        before = verifier.assess(0.5, regime)
        verifier.update(decision, truth, regime)
        row = verifier.assess(0.5, regime)
        verify_rows.append(
            dict(
                paper_arxiv="2603.03538",
                condition=condition,
                before=before,
                **row,
                passed=row["decision"] == "escalate",
            )
        )
    progress("controls_after")
    return dict(zip(TABLES, (coverage_rows, ledger_rows, verify_rows), strict=True))


class VictrisV21ContinualLedgerVerifyBot:
    """Wrap V20 with causal local state; external labels are required for adaptation."""

    def __init__(self) -> None:
        self.base = v20.VictrisV20CCOProbeGuardBot()
        self.monitor = CoverageCollapseMonitor()
        self.ledger = LedgerGuard()
        self.verifier = VerifierGuard()
        self.signal: Json = dict(rollback=False, tighten=False)
        self.last: Json | None = None

    def reset_state(self) -> None:
        """Prevent held-out games from inheriting learned outcomes from another game."""
        VictrisV21ContinualLedgerVerifyBot.__init__(self)

    def observe(self, loss: float, regime: str, covered: bool, correct: bool) -> None:
        """Accept independently released outcomes only after an actual issued decision."""
        v20.quantize(loss)
        if (
            self.last is None
            or type(covered) is not bool
            or type(correct) is not bool
            or not regime
        ):
            raise ValueError("invalid_bot_release")
        self.signal = self.monitor.update(covered, correct)
        self.ledger.update([loss - 0.25, float(not covered) - 0.2], loss, 0.5)
        self.verifier.update(self.last["verification"]["decision"], correct, regime)
        self.base.observe(loss, regime)
        self.last = None

    def decide_with_diagnostics(
        self, obs: Mapping[str, Any], hello: Mapping[str, Any] | None = None
    ) -> Json:
        """Escalate uncertainty to the inherited conservative policy before feedback."""
        if self.last is not None:
            raise ValueError("unreleased_decision")
        candidate = self.base.decide(obs, hello)
        baseline = eb.VictrisEnergyBot().decide(obs, hello)
        confidence = max(0.0, 0.9 - 0.1 * sum(self.ledger.multipliers))
        verification = self.verifier.assess(confidence, self.verifier.regime)
        fallback = self.signal["tighten"] or verification["decision"] != "accept"
        if self.signal["rollback"]:
            self.base.reset_state()
            candidate = self.base.decide(obs, hello)
        self.last = dict(
            turn=baseline if fallback else candidate,
            verification=verification,
            coverage_signal=dict(self.signal),
            multipliers=list(self.ledger.multipliers),
        )
        return dict(self.last)

    def decide(self, obs: Mapping[str, Any], hello: Mapping[str, Any] | None = None) -> Json:
        """Keep the normal Victris turn contract while exposing diagnostics separately."""
        return dict(self.decide_with_diagnostics(obs, hello)["turn"])


def decide(obs: Mapping[str, Any], hello: Mapping[str, Any] | None = None) -> Json:
    """Use fresh conservative state when the stateless external protocol has no labels."""
    return VictrisV21ContinualLedgerVerifyBot().decide(obs, hello)


def authenticate_lineage(root: Path) -> Json:
    """Authenticate pinned V20 bytes and the inherited custody chain, without rerunning its gates."""
    lineage = dict(v20.authenticate_lineage(root))
    path = root / V20_PATH
    valid = path.is_file() and ref(path)["sha256"] == V20_SHA
    lineage["authenticated"] = bool(lineage["authenticated"] and valid)
    if path.is_file():
        lineage["source_references"].append(ref(path))
    return lineage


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
    """Replay historical policies, append V21 and fit Elo from measured fixture utilities."""
    progress("benchmark_before")
    bench = dict(v20.benchmark(root))
    bot = VictrisV21ContinualLedgerVerifyBot()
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
    for i in range(21):
        for j in range(i + 1, 21):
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
            dict(version_id="v21_heldout", ticks_ms=bench["heldout_ticks_ms"])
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
        if p.name != Path(TEST).name and "continual_ledger_verify_conformal" in p.read_text()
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
        if p.name != "continual_ledger_verify_conformal.py"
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
        inference_substrate="cpu_deterministic_victris_v21",
        inference_substrate_details={
            "work": "sliding coverage, variance-damped duals, typed verification and 21 fixture policies"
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


cold_pass = v20.cold_pass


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
            check="twenty_one_generations",
            passed=bench["archive_versions"] == list(GENERATIONS)
            and len(bench["conformal_elo_rows"]) == 21,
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
        schema="carnot.v820_victris_continual_ledger_verify.v1",
        experiment_id=9701,
        milestone="2026.12.820",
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
        inference_substrate="cpu_deterministic_victris_v21",
        inference_substrate_class="no_model_load",
        requested_inference_substrate_class="no_model_load",
        generated_tokens=0,
        current_llm_invocations=0,
        verifier_is_oracle=False,
        honest_verdict=f"complete_{cls}_victris_v21_continual_ledger_verify",
        verdict_class=cls,
        victris_v21_ready_score=ready,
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
        if not value["victris_v21_ready_score"]:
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
