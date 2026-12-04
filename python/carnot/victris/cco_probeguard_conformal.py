"""REQ-VICTRIS-9688: bounded fixed-point controls with honest synthetic evidence.

CCO assumes a zero-loss conservative baseline. ITCR coverage needs exchangeable
step residuals. ProbeGuard certificates cover its synthetic calibration substrate
only. These small CPU adaptations do not reproduce the papers' LLM experiments.
"""

from __future__ import annotations

import argparse
from collections import Counter
from collections.abc import Callable, Iterator, Mapping, Sequence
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

from carnot.reporting.current_work_receipt import atomic_json, build_current_work_receipt
from carnot.reporting.logit_methods_9126 import ref
from carnot.reporting.primary_publication import publish_primary
from carnot.victris import orca_delayed_stability_conformal as v19
from carnot.victris.rsi_loop import checksum

Json = dict[str, Any]
ROOT = Path(__file__).resolve().parents[3]
NAME = "experiment_9688_v819_victris_cco_probeguard_conformal"
TASK = "exp9688-victris-cco-probeguard-conformal"
CLI = f"scripts/experiments/{NAME}.py"
TEST = "tests/python/test_victris_cco_probeguard_conformal_9688.py"
OWNED = ["python/carnot/victris/cco_probeguard_conformal.py", CLI]
SPEC = "openspec/capabilities/victris-energy-bot/spec.md"
SEED = 819688
POLICY = "current_milestone_only_v1"
GENERATIONS = (*v19.GENERATIONS, "v20_exp9688")
TABLES = ("cco_oversight_rows", "itcr_graph_rows", "probeguard_consensus_rows")
V19_PATH = "results/" + v19.NAME + ".json"
V19_SHA = "sha256:247f84d8ab668267ac0e98e9a13331900975b8f5049d09a52b6e14850c4c17e6"
Q = 65536
v16 = v19.v16
eb = v16.v15.crm.eb


def progress(phase: str, completed: int = 0, pending: int = 0) -> None:
    """Flush boundaries so the operator can distinguish work from a stalled child."""
    print(f"[exp9688] phase={phase} completed={completed} pending={pending}", flush=True)


def quantize(value: float) -> int:
    """Round uncertainty upward so the integer representation never adds confidence."""
    if not math.isfinite(value) or not 0 <= value <= 1:
        raise ValueError("invalid_unit_score")
    return math.ceil(value * Q)


def collective_penalty(baseline: Sequence[float], candidate: Sequence[float]) -> int:
    """Sum absolute overseer changes, without assuming their preferred directions agree."""
    if not baseline or len(baseline) != len(candidate):
        raise ValueError("invalid_overseers")
    total = 0
    for a, b in zip(baseline, candidate, strict=True):
        quantize(a)
        quantize(b)
        total += quantize(abs(a - b))
    return total


class CCOController:
    """Keep a Q32 CDT integral and at most D+1 issued decisions awaiting release.

    Utility advantage is bounded by one. A minimum penalty of 1/8 or a forced
    baseline gives eventual safety at lambda=8. Projection at zero can only
    increase the integral, preserving the upper risk bound. At most D+1 stale
    updates and D+1 unreleased losses add 2(D+1)/T to a conservative bound.
    The baseline-zero-loss contract is checked on every released baseline label.
    """

    def __init__(self, alpha: float = 0.25, eta: float = 0.125, max_delay: int = 4) -> None:
        if not 0 < alpha < 1 or not 0 < eta <= 1 or not 0 <= max_delay <= 64:
            raise ValueError("invalid_cco_parameters")
        self.alpha_q, self.eta_q = math.floor(alpha * Q), quantize(eta)
        self.max_delay = max_delay
        self.lambda_q32 = 0
        self.issued = self.total_loss_q = 0
        self.pending: dict[int, bool] = {}

    def select(self, baseline: Sequence[float], candidate: Sequence[float], gain: float) -> Json:
        """Choose before feedback; ties, tiny margins and excessive debt use baseline."""
        gain_q = quantize(gain)
        penalty_q = collective_penalty(baseline, candidate)
        tick = self.issued
        if any(tick - request > self.max_delay for request in self.pending):
            raise ValueError("overdue_feedback")
        safe = (
            penalty_q < Q // 8
            or self.lambda_q32 >= 8 * Q * Q
            or gain_q * Q * Q <= self.lambda_q32 * penalty_q
        )
        self.pending[tick] = safe
        self.issued += 1
        return dict(request_id=tick, baseline=safe, penalty_q=penalty_q, lambda_q32=self.lambda_q32)

    def release(self, request: int, loss: float, tick: int) -> None:
        """Reject invalid provenance before changing either the queue or learned debt."""
        loss_q = quantize(loss)
        if (
            request not in self.pending
            or not request <= tick <= self.issued
            or tick - request > self.max_delay
            or (self.pending[request] and loss_q)
        ):
            raise ValueError("invalid_delayed_release")
        self.lambda_q32 = max(0, self.lambda_q32 + self.eta_q * (loss_q - self.alpha_q))
        self.total_loss_q += loss_q
        del self.pending[request]

    def risk_bound(self) -> float:
        """Report the finite-time upper bound; pending labels are charged worst-case loss."""
        return min(
            1.0,
            self.alpha_q / Q
            + (8 * Q / self.eta_q + 2 * (self.max_delay + 1)) / max(1, self.issued),
        )


class ITCRGraph:
    """Use preallocated step risks and ancestor closure to keep a nested accepted DAG.

    Binary residual sets have finite-sample marginal coverage at each fixed step.
    The union bound controls the chance of any false accepted node, provided the
    step residuals are exchangeable and the step budget is fixed before data.
    """

    def __init__(self, calibration: Sequence[Sequence[float]], alpha: float = 0.2) -> None:
        if not 1 <= len(calibration) <= 64 or not 0 < alpha < 1:
            raise ValueError("invalid_graph_budget")
        count = len(calibration)
        budget = math.floor(alpha * Q) // count
        self.budgets_q = [budget] * count
        self.radii = [v19.conformal_radius(scores, budget / Q) for scores in calibration]
        self.nodes: list[Json] = []

    def step(self, confidence: float, parents: Sequence[int]) -> Json:
        """Stop unverified paths when the conformal set or any ancestor is uncertain."""
        confidence_q = quantize(confidence)
        index = len(self.nodes)
        if index >= len(self.radii) or any(not 0 <= p < index for p in parents):
            raise ValueError("invalid_graph_dependency")
        radius = self.radii[index]
        prediction = [label for label in (0, 1) if abs(label - confidence_q / Q) <= radius]
        row = dict(
            step=index,
            parents=list(parents),
            prediction_set=prediction,
            radius=radius if math.isfinite(radius) else None,
            alpha_q=self.budgets_q[index],
            accepted=prediction == [1] and all(self.nodes[p]["accepted"] for p in parents),
        )
        self.nodes.append(row)
        return row


class ProbeGuard:
    """Certify a fixed abstention grid per consensus stratum using Learn-then-Test.

    A binomial lower-tail test rejects risk >= alpha. Bonferroni correction covers
    both strata and all three thresholds. Calibration must be exchangeable with
    the future substrate. Rationale IDs are externally supplied semantic clusters;
    Gini diversity is a bounded entropy proxy, not a learned language embedding.
    """

    def __init__(self, alpha: float = 0.1, delta: float = 0.05) -> None:
        if not 0 < alpha < 1 or not 0 < delta < 1:
            raise ValueError("invalid_certification_parameters")
        self.alpha, self.delta = alpha, delta
        self.thresholds: dict[str, float] = {}
        self.certification_rows: list[Json] = []

    def calibrate(self, rows: Sequence[tuple[str, float, int]]) -> None:
        """Fit only on released calibration labels, before applying a certified rule."""
        for stratum, score, label in rows:
            quantize(score)
            if stratum not in ("unanimous", "divided") or label not in (0, 1):
                raise ValueError("invalid_certification_row")
        thresholds: dict[str, float] = {}
        certificates = []
        for stratum in ("unanimous", "divided"):
            for threshold in (0.125, 0.25, 0.5):
                selected = [
                    label for kind, score, label in rows if kind == stratum and score <= threshold
                ]
                n, errors = len(selected), sum(selected)
                pvalue = sum(
                    math.comb(n, k) * self.alpha**k * (1 - self.alpha) ** (n - k)
                    for k in range(errors + 1)
                )
                certified = n > 0 and pvalue <= self.delta / 6
                certificates.append(
                    dict(
                        stratum=stratum,
                        threshold=threshold,
                        count=n,
                        errors=errors,
                        pvalue=pvalue,
                        certified=certified,
                    )
                )
                if certified:
                    thresholds[stratum] = threshold
        self.thresholds, self.certification_rows = thresholds, certificates

    def assess(
        self,
        votes: Sequence[int],
        process: Sequence[float],
        rationales: Sequence[str],
        verified: bool,
        probe: Callable[[], bool] | None = None,
    ) -> Json:
        """Require independent evidence as well as consensus and a calibrated low risk."""
        if not votes or len(votes) != len(process) or len(votes) != len(rationales):
            raise ValueError("invalid_consensus")
        features = [quantize(value) for value in process]
        agreement = max(Counter(votes).values()) / len(votes)
        entropy = 1 - sum((count / len(votes)) ** 2 for count in Counter(rationales).values())
        disagreement = (max(features) - min(features)) / Q
        unanimous = agreement == 1
        escalated = unanimous and not verified
        survived = probe() if escalated and probe is not None else None
        risk = max(1 - agreement, disagreement, entropy, float(escalated and survived is not True))
        stratum = "unanimous" if unanimous else "divided"
        evidence = verified or (escalated and survived is True)
        abstain = not evidence or stratum not in self.thresholds or risk > self.thresholds[stratum]
        return dict(
            stratum=stratum,
            agreement=agreement,
            process_disagreement=disagreement,
            semantic_entropy_proxy=entropy,
            risk_score=risk,
            probe_escalated=escalated,
            probe_survived=survived,
            certified_stratum=stratum in self.thresholds,
            abstain=abstain,
        )


def evaluate_controls() -> Json:
    """Keep adversarial controls and finite-rank diagnostics separate from arena claims."""
    progress("controls_before")
    cco_rows, itcr_rows, probe_rows = [], [], []
    for delay in (0, 1, 4):
        adaptive = CCOController(max_delay=delay)
        losses: list[int] = []
        trace = []
        for tick in range(256):
            if tick % 64 == 0:
                progress("cco_stream", tick, 256 - tick)
            if delay and tick >= delay:
                adaptive.release(tick - delay, losses[tick - delay], tick)
            row = adaptive.select([0, 0], [0.5, 1], 1)
            losses.append(int(not row["baseline"]))
            trace.append(row)
            if not delay:
                adaptive.release(tick, losses[tick], tick)
        for request in list(adaptive.pending):
            adaptive.release(request, losses[request], 255)
        observed = sum(losses) / 256
        cco_rows.append(
            dict(
                paper_arxiv="2605.28807",
                condition=f"delay_{delay}",
                count=256,
                observed_risk=observed,
                risk_bound=adaptive.risk_bound(),
                frozen_risk=1.0,
                trace_rows=trace,
                released_losses=losses,
                passed=observed <= adaptive.risk_bound() and observed < 1,
            )
        )
    residuals = [0.01] * 18 + [0.4, 0.9]
    covered = sum(
        value <= ITCRGraph([residuals[:i] + residuals[i + 1 :]]).radii[0]
        for i, value in enumerate(residuals)
    )
    graph = ITCRGraph([[0.01] * 99] * 3)
    graph.step(0.99, [])
    graph.step(0.5, [0])
    graph.step(1, [1])
    itcr_rows.append(
        dict(
            paper_arxiv="2606.08831",
            condition="finite_rank_and_dependency",
            count=20,
            covered=covered,
            coverage=covered / 20,
            target_coverage=0.8,
            trace_rows=graph.nodes,
            budgets_q=graph.budgets_q,
            passed=covered >= 16 and [r["accepted"] for r in graph.nodes] == [True, False, False],
        )
    )
    guard = ProbeGuard()
    guard.calibrate([("unanimous", 0, 0)] * 128 + [("divided", 0, 0)] * 128)
    for verified, survived in ((True, True), (False, False), (False, True)):
        row = guard.assess([1, 1, 1], [0, 0, 0], ["a"] * 3, verified, lambda: survived)
        probe_rows.append(
            dict(
                paper_arxiv="2610.07570",
                condition=f"{verified}_{survived}",
                **row,
                certification_rows=guard.certification_rows,
                passed=row["abstain"] == (not verified and not survived),
            )
        )
    progress("controls_after")
    return dict(zip(TABLES, (cco_rows, itcr_rows, probe_rows), strict=True))


class VictrisV20CCOProbeGuardBot:
    """Compose new local controls without changing any inherited policy source.

    Tactical safety, zone exposure and engagement are distinct auxiliary scores.
    A deterministic legality/safety countercheck supplies probe evidence. No
    synthetic certificate is installed in the live guard, so it stays conservative
    until a caller supplies calibration from the intended deployment substrate.
    """

    def __init__(self) -> None:
        self.base = v19.VictrisV19ORCADelayedBot()
        self.controller = CCOController()
        self.guard = ProbeGuard()
        self.residuals: list[float] = []
        self.calibration: list[tuple[str, float, int]] = []
        self.last: Json | None = None

    def reset_state(self) -> None:
        """Discard local learned state at a match boundary to prevent outcome leakage."""
        VictrisV20CCOProbeGuardBot.__init__(self)

    def observe(self, loss: float, regime: str) -> None:
        """Release an independently supplied loss; fallback losses remain baseline zero."""
        quantize(loss)
        if self.last is None:
            raise ValueError("missing_decision")
        self.controller.release(
            self.last["request_id"],
            0 if self.last["baseline"] else loss,
            self.controller.issued - 1,
        )
        self.base.observe(loss, regime)
        self.residuals = [*self.residuals, abs(1 - loss - 0.9)][-128:]
        row = self.last["probeguard"]
        self.calibration = [
            *self.calibration,
            (row["stratum"], row["risk_score"], int(loss > 0.5)),
        ][-256:]
        self.guard.calibrate(self.calibration)
        self.last = None

    def decide_with_diagnostics(
        self, obs: Mapping[str, Any], hello: Mapping[str, Any] | None = None
    ) -> Json:
        """Route uncertain branches to the conservative turn and expose all reasons."""
        candidate = self.base.decide(obs, hello)
        baseline = eb.VictrisEnergyBot().decide(obs, hello)
        clean = eb.sanitize_observation(obs)
        a, b = (eb.extract_candidate_features(clean, turn) for turn in (baseline, candidate))
        left, right = ([min(1.0, float(x[i])) for i in (8, 3, 9)] for x in (a, b))
        cco = self.controller.select(left, right, 0.5)
        graph = ITCRGraph([self.residuals, self.residuals])
        graph.step(0.9, [])
        node = graph.step(0.9, [0])
        guard = self.guard.assess(
            [int(x >= 0.5) for x in right],
            right,
            [str(int(x * 4)) for x in right],
            False,
            lambda: bool(b[8] >= a[8]),
        )
        fallback = cco["baseline"] or guard["abstain"] or not node["accepted"]
        self.last = dict(cco, baseline=fallback, probeguard=guard)
        self.controller.pending[cco["request_id"]] = fallback
        return dict(turn=baseline if fallback else candidate, cco=cco, itcr=node, probeguard=guard)

    def decide(self, obs: Mapping[str, Any], hello: Mapping[str, Any] | None = None) -> Json:
        """Preserve the external Victris turn contract while diagnostics remain optional."""
        return dict(self.decide_with_diagnostics(obs, hello)["turn"])


def decide(obs: Mapping[str, Any], hello: Mapping[str, Any] | None = None) -> Json:
    """Start a fresh conservative invocation without inventing historical labels."""
    return VictrisV20CCOProbeGuardBot().decide(obs, hello)


def authenticate_lineage(root: Path) -> Json:
    """Authenticate pinned V19 bytes and retain the complete inherited custody chain."""
    lineage = dict(v19.authenticate_lineage(root))
    path = root / V19_PATH
    ready = (
        path.is_file()
        and ref(path)["sha256"] == V19_SHA
        and json.loads(path.read_bytes()).get("victris_v19_ready_score") == 1
    )
    lineage.update(
        v19_ready_score=int(ready), authenticated=bool(lineage["authenticated"] and ready)
    )
    if path.is_file():
        lineage["source_references"].append(ref(path))
    return lineage


def benchmark(root: Path) -> Json:
    """Replay actual historical policies, append V20 and refit Elo without bonuses."""
    bench = dict(v19.benchmark(root))
    bot = VictrisV20CCOProbeGuardBot()
    scores, ticks, online_rows = [], [], []
    progress("generation_before_v20_exp9688")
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
        online_rows.append(dict(utility=utility, released_fixture_loss=loss, **diagnostic))
        bot.observe(loss, "synthetic_fixture")
    utilities = [*bench["fixture_utility_rows"], scores]
    matchups = []
    for i in range(20):
        for j in range(i + 1, 20):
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
    latency = [dict(version_id=GENERATIONS[-1], ticks_ms=ticks)]
    timings = [tick for row in latency for tick in row["ticks_ms"]]
    bench.update(
        archive_versions=list(GENERATIONS),
        conformal_elo_rows=[
            dict(evidence_scope="synthetic_tactical_fixture_not_arena_sim", **ratings[p])
            for p in GENERATIONS
        ],
        fixture_utility_rows=utilities,
        synthetic_matchup_rows=matchups,
        online_replay_rows=online_rows,
        tick_latency_rows=latency,
        tick_latency_measurements=dict(
            mean_tick_ms=float(np.mean(timings)),
            p99_tick_ms=float(np.percentile(timings, 99)),
            max_tick_ms=max(timings),
        ),
        within_1000ms_budget=all(0 <= tick < 1000 for tick in timings),
    )
    progress("generation_after_v20_exp9688")
    return bench


def direct_importers() -> list[str]:
    """Discover all existing test consumers of either owned production entry point."""
    return sorted(
        str(p.relative_to(ROOT))
        for p in (ROOT / "tests/python").rglob("test_*.py")
        if p.name != Path(TEST).name and "cco_probeguard_conformal" in p.read_text()
    )


@contextmanager
def reuse_validation() -> Iterator[None]:
    """Restore inherited harness bindings after use; shared source bytes stay unchanged."""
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
    """Freeze commands and all shared Victris source hashes before any measurement."""
    with reuse_validation():
        manifest = dict(v16.scope(raw))
    manifest["code_test_hashes"].extend(
        ref(p)
        for p in sorted((ROOT / "python/carnot/victris").glob("*.py"))
        if p.name != "cco_probeguard_conformal.py"
    )
    return manifest


def measure(root: Path, raw: Path, date: str) -> Json:
    """Record real CPU work with zero model loads and a hash-bound source manifest."""
    progress("measurement_before")
    started = time.monotonic_ns()
    raw.mkdir(parents=True, exist_ok=True)
    manifest, lineage = scope(raw), authenticate_lineage(root)
    phase_start = time.monotonic_ns()
    controls = evaluate_controls()
    controls_s = (time.monotonic_ns() - phase_start) / 1e9
    phase_start = time.monotonic_ns()
    bench = benchmark(root)
    benchmark_s = (time.monotonic_ns() - phase_start) / 1e9
    receipt = build_current_work_receipt(
        run_id=raw.name,
        owner_pid=os.getpid(),
        events=[],
        inference_substrate="cpu_deterministic_victris_v20",
        inference_substrate_details={
            "work": "Q32 CDT, DAG conformal sets, stratified binomial certification and twenty fixture policies"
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
        phase_timings_s=dict(controls=controls_s, benchmark=benchmark_s),
    )
    atomic_json(raw / "work.json", work)
    progress("measurement_after")
    return work


def qualify(work: Json) -> Json:
    """Run owned coverage, importer tests, lint/types/spec and cold replay before health."""
    with reuse_validation():
        return dict(v16.qualify(work))


def receipts_pass(work: Json, validation: Json) -> bool:
    """Authenticate command and log hashes plus actual zero-exclusion SQLite coverage."""
    with patch.multiple(
        v16.lifecycle.prior, e=sys.modules[__name__], CHECKS=work["scope"]["required_check_names"]
    ):
        return bool(v16.lifecycle.prior.receipts_pass(work["scope"], validation))


cold_pass = v19.cold_pass


def health_run(work: Json) -> Json:
    """Bound old Victris and repository health independently of current-code gates."""
    with patch.multiple(v19, ROOT=ROOT, TEST=TEST, reuse_validation=reuse_validation):
        # The existing parser retains every JUnit outcome, failed command and timeout.
        return dict(v19.health_run(work))


def build(work: Json, validation: Json) -> Json:
    """Reduce current-code evidence only; health results and internal times are inert."""
    bench = work["benchmark"]
    checks = [
        dict(check="authenticated_lineage", passed=work["inspection"]["authenticated"]),
        *[
            dict(check=k, passed=bool(work[k]) and all(r["passed"] for r in work[k]))
            for k in TABLES
        ],
        dict(
            check="twenty_generations",
            passed=bench["archive_versions"] == list(GENERATIONS)
            and len(bench["conformal_elo_rows"]) == 20,
        ),
        dict(check="zero_preexisting_importers", passed=not work["scope"]["direct_importers"]),
        dict(check="external_1000ms_reply_budget", passed=bench["within_1000ms_budget"] is True),
        dict(check="owned_validation", passed=receipts_pass(work, validation)),
        dict(check="cold_replay", passed=cold_pass(work, validation)),
    ]
    ready = int(all(c["passed"] for c in checks))
    cls = "null" if ready and not bench["arena_sim_installed"] else "disqualified"
    rows = [dict(mechanism=k, **r) for k in TABLES for r in work[k]]
    phases = dict(work["phase_timings_s"])
    phases.update(
        validation=sum(r.get("duration_s", 0) for r in validation.get("checks", [])),
        cold_replay=validation.get("cold_replay", {}).get("duration_s", 0),
        health=validation.get("health_run", {}).get("wall_time_s", 0),
    )
    value: Json = dict(
        schema="carnot.v819_victris_cco_probeguard_conformal.v1",
        experiment_id=9688,
        milestone="2026.12.819",
        task_id=TASK,
        run_date=work["run_date"],
        gate_policy=POLICY,
        duration_s=work["duration_s"]
        + phases["validation"]
        + phases["cold_replay"]
        + phases["health"],
        phase_timings_s=phases,
        random_seed=SEED,
        MODEL_SPECS=[],
        inference_substrate="cpu_deterministic_victris_v20",
        inference_substrate_class="no_model_load",
        requested_inference_substrate_class="no_model_load",
        generated_tokens=0,
        current_llm_invocations=0,
        model_invocation_counts=dict(
            loads_attempted=0, loads_completed=0, forward_calls=0, generated_tokens=0
        ),
        verifier_is_oracle=False,
        honest_verdict=f"complete_{cls}_victris_v20_cco_probeguard_conformal",
        verdict_class=cls,
        victris_v20_ready_score=ready,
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
        claim_scope="Synthetic control diagnostics and fixture Elo only; no live matches, LLM training or arbitrary-shift factuality guarantee.",
        research_reference_audit=[
            dict(
                url="https://arxiv.org/abs/" + paper,
                status="verified_primary_source",
                adaptation=adaptation,
            )
            for paper, adaptation in [
                (
                    "2605.28807",
                    "absolute baseline deviation and delayed Q32 CDT; safe baseline assumption; conservative finite-time bound",
                ),
                (
                    "2606.08831",
                    "fixed step residual sets and dependency closure with union-bound risk allocation; no learned LLM graph scorer",
                ),
                (
                    "2610.07570",
                    "fixed-grid stratified binomial LTT, Gini rationale proxy and explicit active countercheck; synthetic substrate only",
                ),
            ]
        ],
        hardware_acceleration_mapping=dict(
            cpu_complexity="O(K + D) per control tick with D<=64 and bounded graph",
            cpu_control_target_us=10,
            target_is_gate=False,
            fpga="Q16 scores, Q32 integral, absolute-value add tree, LUT thresholds and comparators",
            offline_only="conformal rank calibration, binomial certificate tests and Elo fitting",
            fpga_measured=False,
        ),
        timing_policy="tick and test durations are measurements only; external 1000ms reply budget gates",
        code_config_hashes=work["scope"]["code_test_hashes"],
        validation_scope_manifest=work["scope"],
        current_work_receipts=[work["current_work_reference"]],
        work_reference=ref(Path(work["raw"]) / "work.json"),
    )
    value["field_principles"] = {
        k: "Computed synthetic evidence or hash-bound receipt; health affects_gate=false; no invented matches."
        for k in value
    }
    value["reproducibility_checksum"] = checksum(value)
    return value


def replay_work(path: Path) -> Json:
    """Recompute controls and twenty policy utilities, authenticating frozen operands."""
    with reuse_validation():
        return dict(v16.replay_work(path))


def replay(path: Path) -> Json:
    """Bind the complete reduction to work, commands, source bytes and coverage data."""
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
    """Run actual adversarial/strict-row scanners and a foreign-directory cold replay."""
    with patch.object(v16.lifecycle, "d", sys.modules[__name__]):
        return dict(v16.lifecycle.terminal(candidate, logs))


def main(argv: list[str] | None = None) -> int:
    """Publish only validated primary bytes; private test candidates remain under raw/."""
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
        if not value["victris_v20_ready_score"]:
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
