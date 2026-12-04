"""REQ-VICTRIS-9725: causal CPU adaptations of COMA, ATTS and GMOCP.

Paper links: https://arxiv.org/abs/2403.15527,
https://arxiv.org/abs/2509.15148, https://arxiv.org/abs/2506.20898.
Coverage certificates state their assumptions; drift fixtures establish no
population guarantee. Only independently released outcomes update live state.
"""

from __future__ import annotations

import argparse
from collections.abc import Callable, Iterator, Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from functools import partial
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
from carnot.victris import universal_monotone_harmonic_conformal as v22
from carnot.victris.rsi_loop import checksum, detect_arena_sim

Json = dict[str, Any]
ROOT = Path(__file__).resolve().parents[3]
NAME = "experiment_9725_v822_victris_coma_atts_gmocp"
TASK = "exp9725-victris-coma-atts-gmocp"
CLI = f"scripts/experiments/{NAME}.py"
TEST = "tests/python/test_victris_coma_atts_gmocp_9725.py"
OWNED = ["python/carnot/victris/coma_atts_gmocp_conformal.py", CLI]
SPEC = "openspec/capabilities/victris-energy-bot/spec.md"
SEED = 822725
POLICY = "current_milestone_only_v1"
GENERATIONS = (*v22.GENERATIONS, "v23_exp9725")
TABLES = ("coma_rows", "atts_rows", "gmocp_rows")
V22_PATH = "results/" + v22.NAME + ".json"
V22_SHA = "sha256:1417084ef1dc91db469235aa49b27f06d87a5c2841509ad17dbacd65dc709b10"
v16, eb = v22.v16, v22.eb
probability = v22.probability


def progress(phase: str, completed: int = 0, pending: int = 0) -> None:
    """Flush phase boundaries and supervised subprocess heartbeats."""
    print(f"[exp9725] phase={phase} completed={completed} pending={pending}", flush=True)


class COMAAggregator:
    """Adapt online exponential voting with fixed share to recover under drift."""

    def __init__(self, models: int) -> None:
        if models < 1:
            raise ValueError("invalid_models")
        self.weights = [1 / models] * models
        self.rounds = self.covered = 0
        self.weight_error_pairs: list[tuple[float, float]] = []

    def predict(self, sets: Sequence[set[int]]) -> set[int]:
        """Issue majority votes using only weights learned from earlier releases."""
        if len(sets) != len(self.weights) or any(not s <= {0, 1, 2} for s in sets):
            raise ValueError("invalid_prediction_sets")
        return {
            y
            for y in range(3)
            if sum(w for w, s in zip(self.weights, sets, strict=True) if y in s) >= 0.5
        }

    def observe(self, sets: Sequence[set[int]], label: int) -> Json:
        """Track pre-update errors, then normalize a bounded fixed-share update."""
        prediction = self.predict(sets)
        if label not in range(3):
            raise ValueError("invalid_label")
        before = list(self.weights)
        errors = [float(label not in s) for s in sets]
        self.weight_error_pairs.extend(zip(before, errors, strict=True))
        masses = [w * math.exp(-0.5 * e) for w, e in zip(before, errors, strict=True)]
        self.weights = [0.98 * w / sum(masses) + 0.02 / len(masses) for w in masses]
        self.rounds += 1
        self.covered += label in prediction
        x, y = zip(*self.weight_error_pairs, strict=True)
        dx, dy = [a - sum(x) / len(x) for a in x], [b - sum(y) / len(y) for b in y]
        denom = math.sqrt(sum(a * a for a in dx) * sum(b * b for b in dy))
        corr = sum(a * b for a, b in zip(dx, dy, strict=True)) / denom if denom else 0.0
        return dict(
            weights_before=before,
            weights_after=list(self.weights),
            covered=label in prediction,
            empirical_coverage=self.covered / self.rounds,
            prediction_set=sorted(prediction),
            model_rows=[
                dict(model=i, weight=w, error=e)
                for i, (w, e) in enumerate(zip(before, errors, strict=True))
            ],
            weight_error_correlation=max(-1.0, min(1.0, corr)),
            conditional_miscoverage_bound=0.1,
            guarantee_assumption="past-measurable weights and conditional base miscoverage <=0.05; weighted Markov bound /0.5",
            population_guarantee_verified=False,
        )


class ATTSPruningGuard:
    """Use split conformal ranks for lazy ordinal heuristic/energy/lookahead tiers."""

    def __init__(self) -> None:
        self.calibration: list[list[float]] = [[], [], []]

    def thresholds(self) -> list[float]:
        """Use the n+1 rank with infinite cold-start thresholds and conservative ties."""
        result = []
        for scores in self.calibration:
            rank = math.ceil((len(scores) + 1) * (1 - 0.1 / 3))
            result.append(sorted(scores)[rank - 1] if rank <= len(scores) else math.inf)
        return result

    def evaluate(self, tiers: Sequence[Callable[[], float]]) -> Json:
        """Process one arrival immediately; a rejection never invokes a deeper tier."""
        if len(tiers) != 3:
            raise ValueError("invalid_tiers")
        thresholds, stages = self.thresholds(), []
        for i, callback in enumerate(tiers):
            score = callback()
            probability(score)
            pruned = score > thresholds[i]
            stages.append(
                dict(
                    stage=i,
                    tier=("fast_heuristic", "ising_energy", "deep_lookahead")[i],
                    score=score,
                    threshold=thresholds[i] if math.isfinite(thresholds[i]) else None,
                    pruned=pruned,
                )
            )
            if pruned:
                break
        return dict(
            pruned=pruned,
            prune_stage=i if pruned else None,
            stage_rows=stages,
            saved_evaluations=3 - len(stages),
            certified_false_prune_bound=0.1,
            certificate_assumption="stagewise exchangeable desirable calibration/test scores; union bound 3*(0.1/3)",
            synchronization_waits=0,
            population_guarantee_verified=False,
        )

    def observe(self, scores: Sequence[float], desirable: bool) -> None:
        """Calibrate only from a fully released independently labeled candidate."""
        if len(scores) != 3 or type(desirable) is not bool:
            raise ValueError("invalid_release")
        for score in scores:
            probability(score)
        if desirable:
            for history, score in zip(self.calibration, scores, strict=True):
                history.append(score)


class GraphFeedbackSelector:
    """Keep sparse observation edges and combine coverage loss with set size."""

    def __init__(self, models: int, subset: int) -> None:
        if not 1 <= subset <= models:
            raise ValueError("invalid_subset")
        self.weights = [1.0] * models
        self.subset, self.rounds = subset, 0
        self.edges: list[Json] = []
        self.loss = 0.0

    def select(self) -> list[int]:
        """Rotate one exploration model and fill remaining slots from past weights."""
        probe = self.rounds % len(self.weights)
        ranked = sorted(range(len(self.weights)), key=lambda i: (-self.weights[i], i))
        return [probe, *[i for i in ranked if i != probe][: self.subset - 1]]

    def observe(self, selected: Sequence[int], feedback: Mapping[int, tuple[float, int]]) -> Json:
        """Update graph-connected models only, after validating the complete release."""
        if (
            not selected
            or len(set(selected)) != len(selected)
            or len(selected) > self.subset
            or set(selected) != set(feedback)
            or any(i not in range(len(self.weights)) for i in selected)
            or any(
                not math.isfinite(e) or not 0 <= e <= 1 or not 0 <= size <= 3
                for e, size in feedback.values()
            )
        ):
            raise ValueError("invalid_graph_release")
        edges: list[Json] = [
            dict(model=i, observation=self.rounds, residual=feedback[i][0], set_size=feedback[i][1])
            for i in selected
        ]
        for edge in edges:
            self.weights[edge["model"]] *= math.exp(
                -0.5 * (edge["residual"] + edge["set_size"] / 3)
            )
        self.edges.extend(edges)
        self.loss += sum(feedback[i][0] for i in selected) / len(selected)
        self.rounds += 1
        return dict(
            edge_rows=edges,
            selected_models=list(selected),
            saved_model_evaluations=len(self.weights) - len(selected),
            subset_efficiency=1 - len(selected) / len(self.weights),
            mean_set_size=sum(feedback[i][1] for i in selected) / len(selected),
            coverage_regret=self.loss - 0.1 * self.rounds,
            population_guarantee_verified=False,
        )


def evaluate_controls() -> Json:
    """Replay independent drift and failure controls, retaining every unit trace."""
    progress("controls_before")
    coma_rows, atts_rows, gmocp_rows = [], [], []
    for condition in ("stable", "shift", "collapse_negative_control"):
        aggregator, trace = COMAAggregator(3), []
        for tick in range(96):
            label = (tick // 32 if condition == "shift" else tick) % 3
            sets = [{label}, {label, (label + 1) % 3}, {0, 1, 2}]
            if condition == "collapse_negative_control":
                sets = [{(label + 1) % 3}] * 3
            trace.append(dict(tick=tick, regime=tick // 32, **aggregator.observe(sets, label)))
        coverage = trace[-1]["empirical_coverage"]
        coma_rows.append(
            dict(
                paper_arxiv="2403.15527",
                condition=condition,
                trace_rows=trace,
                empirical_marginal_coverage=coverage,
                coverage_collapse=coverage < 0.9,
                passed=(coverage < 0.9) == (condition == "collapse_negative_control"),
            )
        )
        guard, atts_trace = ATTSPruningGuard(), []
        for _ in range(99):
            guard.observe([0.2, 0.3, 0.4], True)
        for tick in range(60):
            desirable = tick % 4 == 3
            scores = [0.1] * 3
            if not desirable or condition == "collapse_negative_control":
                scores[tick % 3] = 0.95
            issued = guard.evaluate([partial(float, score) for score in scores])
            atts_trace.append(
                dict(
                    tick=tick,
                    desirable=desirable,
                    false_prune=desirable and issued["pruned"],
                    **issued,
                )
            )
            guard.observe(scores, desirable)
        false_prunes = sum(r["false_prune"] for r in atts_trace)
        false_rate = false_prunes / sum(r["desirable"] for r in atts_trace)
        atts_rows.append(
            dict(
                paper_arxiv="2509.15148",
                condition=condition,
                trace_rows=atts_trace,
                candidate_prune_rate=sum(r["pruned"] for r in atts_trace) / 60,
                saved_evaluations=sum(r["saved_evaluations"] for r in atts_trace),
                empirical_false_prune_rate=false_rate,
                false_prunes=false_prunes,
                certified_false_prune_bound=0.1,
                passed=(false_rate > 0.1) == (condition == "collapse_negative_control"),
            )
        )
        selector, graph_trace = GraphFeedbackSelector(3, 2), []
        for tick in range(96):
            selected = selector.select()
            best = (tick // 32) % 3 if condition == "shift" else 0
            feedback = {i: (float(i != best and i != 2), 1 if i == best else 3) for i in selected}
            graph_trace.append(dict(tick=tick, regime=best, **selector.observe(selected, feedback)))
        gmocp_rows.append(
            dict(
                paper_arxiv="2506.20898",
                condition=condition,
                trace_rows=graph_trace,
                mean_set_size=sum(r["mean_set_size"] for r in graph_trace) / 96,
                saved_model_evaluations=sum(r["saved_model_evaluations"] for r in graph_trace),
                coverage_regret=graph_trace[-1]["coverage_regret"],
                passed=len(selector.edges) == 192
                and all(r["subset_efficiency"] > 0 for r in graph_trace),
            )
        )
    progress("controls_after")
    return dict(zip(TABLES, (coma_rows, atts_rows, gmocp_rows), strict=True))


class VictrisV23ComaAttsGmocpBot:
    """Select sparse energy predictors, vote their sets, then prune lazy rollout tiers."""

    def __init__(self) -> None:
        self.coma, self.atts, self.graph = (
            COMAAggregator(3),
            ATTSPruningGuard(),
            GraphFeedbackSelector(3, 2),
        )
        self.last: Json | None = None

    def reset_state(self) -> None:
        """Reset causal learning at each independent held-out game boundary."""
        VictrisV23ComaAttsGmocpBot.__init__(self)

    def observe(self, loss: float, regime: str, covered: bool, correct: bool) -> None:
        """Learn only after an outcome release; validate before any state changes."""
        probability(loss)
        if (
            self.last is None
            or not regime
            or type(covered) is not bool
            or type(correct) is not bool
        ):
            raise ValueError("invalid_bot_release")
        label = 0 if covered and correct else 1 if covered else 2
        self.coma.observe([set(s) for s in self.last["prediction_sets"]], label)
        if len(self.last["tier_scores"]) == 3:
            self.atts.observe(self.last["tier_scores"], correct and covered)
        self.graph.observe(
            self.last["selected_models"],
            {i: (loss, len(self.last["prediction_sets"][i])) for i in self.last["selected_models"]},
        )
        self.last = None

    def lookahead(self, clean: Json, turn: Json, params: Any) -> float:
        """Evaluate a second tactical ply with static opponent and local move geometry.

        This bounded energy surrogate does not simulate an arena game transition.
        The expensive callback runs only after the two cheaper tiers survive.
        """
        tile, _ = eb._resolve_candidate_tile(clean, turn)
        dx, dy = tile[0] - clean["self"]["pos"][0], tile[1] - clean["self"]["pos"][1]
        future = dict(
            clean,
            self=dict(clean["self"], pos=list(tile)),
            moves=[
                dict(move, tile=[move["tile"][0] + dx, move["tile"][1] + dy])
                for move in clean["moves"]
            ],
        )
        energy = min(
            float(
                eb.score_candidate_energy(eb.extract_candidate_features(future, next_turn), params)
            )
            for next_turn in eb.generate_candidate_turns(future)
        )
        return 1 / (1 + math.exp(-max(-50.0, min(50.0, energy))))

    def decide_with_diagnostics(
        self, obs: Mapping[str, Any], hello: Mapping[str, Any] | None = None
    ) -> Json:
        """Evaluate only selected predictors; neutral sets represent unevaluated models."""
        if self.last is not None:
            raise ValueError("unreleased_decision")
        selected = self.graph.select()
        clean = eb.sanitize_observation(obs)
        turns, sets, risks = {}, [{0, 1, 2} for _ in range(3)], {}
        rollouts = []
        for i in selected:
            params = eb.default_energy_params()
            params = params.perturb(i + 1, seed=SEED)
            turn = eb.VictrisEnergyBot(params).decide(obs, hello)
            energy = float(
                eb.score_candidate_energy(eb.extract_candidate_features(clean, turn), params)
            )
            risk = 1 / (1 + math.exp(-max(-50.0, min(50.0, energy))))
            turns[i], risks[i] = turn, risk
            sets[i] = {0, 1} if risk <= 0.5 else {1, 2}
            features = eb.extract_candidate_features(clean, turn)
            heuristic = float(np.clip(0.5 * (1 - features[8]) + features[2] / 2, 0, 1))

            def energy_tier() -> float:
                value = float(eb.score_candidate_energy(features, params))
                return 1 / (1 + math.exp(-max(-50.0, min(50.0, value))))

            rollout = self.atts.evaluate(
                [
                    partial(float, heuristic),
                    energy_tier,
                    partial(self.lookahead, clean, turn, params),
                ]
            )
            rollouts.append(dict(model=i, **rollout))
        votes = self.coma.predict(sets)
        survivors = [row["model"] for row in rollouts if not row["pruned"]]
        chosen = min(survivors or selected, key=lambda i: (risks[i], -self.coma.weights[i]))
        guard = next(row for row in rollouts if row["model"] == chosen)
        tier_scores = [row["score"] for row in guard["stage_rows"]]
        turn = turns[chosen] if 0 in votes and survivors else turns[selected[0]]
        self.last = dict(
            turn=turn,
            selected_models=selected,
            model_evaluations=len(selected),
            prediction_sets=[sorted(s) for s in sets],
            weighted_vote_set=sorted(votes),
            tier_scores=tier_scores,
            atts=guard,
            rollout_rows=rollouts,
        )
        return dict(self.last)

    def decide(self, obs: Mapping[str, Any], hello: Mapping[str, Any] | None = None) -> Json:
        """Return the external protocol turn while keeping causal diagnostics local."""
        return dict(self.decide_with_diagnostics(obs, hello)["turn"])


def decide(obs: Mapping[str, Any], hello: Mapping[str, Any] | None = None) -> Json:
    """Use cold state when the stateless protocol carries no released feedback."""
    return VictrisV23ComaAttsGmocpBot().decide(obs, hello)


def authenticate_lineage(root: Path) -> Json:
    """Authenticate the V22 artifact bytes without gating on its upstream readiness."""
    path = root / V22_PATH
    valid = path.is_file() and ref(path)["sha256"] == V22_SHA
    return dict(
        authenticated=valid,
        source_references=[ref(path)] if path.is_file() else [],
        inherited_versions=list(v22.GENERATIONS),
    )


def prior_benchmark(root: Path) -> Json:
    """Read authenticated historical utilities instead of re-running old algorithms."""
    old = json.loads((root / V22_PATH).read_bytes())
    simulator = detect_arena_sim(root)
    return dict(
        fixture_utility_rows=old["fixture_utility_rows"],
        arena_sim_installed=simulator["arena_sim_installed"],
        simulator_receipt=simulator,
        heldout_rows=[],
        heldout_matches_played=0,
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
    bench = dict(prior_benchmark(root))
    bot = VictrisV23ComaAttsGmocpBot()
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
    for i in range(23):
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
        inherited_archive_entries=json.loads((root / V22_PATH).read_bytes())["conformal_elo_rows"],
        fixture_utility_rows=utilities,
        conformal_elo_rows=[
            *json.loads((root / V22_PATH).read_bytes())["conformal_elo_rows"],
            dict(
                evidence_scope="synthetic_tactical_fixture_not_arena_sim",
                **ratings[GENERATIONS[-1]],
            ),
        ],
        synthetic_matchup_rows=matchups,
        online_replay_rows=online,
        tick_latency_rows=[dict(version_id=GENERATIONS[-1], ticks_ms=ticks)],
    )
    if bench["arena_sim_installed"]:
        bench.update(live_matches())
        ticks.extend(bench["heldout_ticks_ms"])
        bench["tick_latency_rows"].append(
            dict(version_id="v23_heldout", ticks_ms=bench["heldout_ticks_ms"])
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
        if p.name != Path(TEST).name and "coma_atts_gmocp_conformal" in p.read_text()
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
        if p.name != "coma_atts_gmocp_conformal.py"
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
        inference_substrate="cpu_deterministic_victris_v23",
        inference_substrate_details={
            "work": "COMA voting, ATTS ordinal pruning, GMOCP feedback and 23 fixture policies"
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


cold_pass = v22.cold_pass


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
            check="twenty_three_generations",
            passed=bench["archive_versions"] == list(GENERATIONS)
            and len(bench["conformal_elo_rows"]) == 23,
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
        schema="carnot.v822_victris_coma_atts_gmocp.v1",
        experiment_id=9725,
        milestone="2026.12.822",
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
        inference_substrate="cpu_deterministic_victris_v23",
        inference_substrate_class="no_model_load",
        requested_inference_substrate_class="no_model_load",
        generated_tokens=0,
        current_llm_invocations=0,
        verifier_is_oracle=False,
        honest_verdict=f"complete_{cls}_victris_v23_coma_atts_gmocp",
        verdict_class=cls,
        victris_v23_ready_score=ready,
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
        if not value["victris_v23_ready_score"]:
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
