"""REQ-VICTRIS-10021-2/7: bounded, model-free tactical research adaptations.

Calibration certificates require IID bounded scores; SLICE requires conditionally
exchangeable fresh null simulations. Tactical scores are deterministic diagnostics,
so these assumptions do not establish real-game coverage or arena strength.
"""

from __future__ import annotations

import itertools
import json
import math
import random
import time
from typing import Any

from carnot.reporting.victris_config_shift_cram_msm_10007 import (
    Config,
    validate_config,
    validate_scores,
)
from carnot.victris.energy_bot import (
    extract_candidate_features,
    generate_candidate_turns,
    sanitize_observation,
)

Json = dict[str, Any]
SEED = 10021


class ECRCController:
    """Compare finite score-tail certificates without hiding small-window uncertainty."""

    def __init__(self) -> None:
        self.scores: list[float] = []

    def phase_diagram(self, scores: list[float] | None = None) -> Json:
        """Fixed thresholds and a union correction permit calibration-time selection.

        Betting tests the unsafe null E[loss]>=alpha with a fixed mixture of
        nonnegative constant bets. No certificate implies the structural ceiling.
        The Bernstein bound uses unbiased sample variance for bounded IID losses.
        """
        values = self.scores if scores is None else scores
        if values:
            validate_scores(values)
        n, alpha, delta = len(values), 0.2, 0.1
        thresholds, rows = [0.25, 0.5, 0.75, 1.0], []
        correction = math.log(4 / delta)
        for threshold in thresholds:
            losses = [float(v > threshold) for v in values]
            mean = math.fsum(losses) / n if n else 1.0
            variance = math.fsum((v - mean) ** 2 for v in losses) / (n - 1) if n > 1 else 0.0
            hoeffding = min(1.0, mean + math.sqrt(correction / (2 * n))) if n else 1.0
            bernstein = (
                min(
                    1.0,
                    mean
                    + math.sqrt(2 * variance * math.log(8 / delta) / n)
                    + 7 * math.log(8 / delta) / (3 * (n - 1)),
                )
                if n > 1
                else 1.0
            )
            capitals = [
                math.fsum(math.log1p(fraction * (alpha - loss) / (1 - alpha)) for loss in losses)
                for fraction in (0.25, 0.5, 0.75)
            ]
            peak = max(capitals)
            log_e = peak + math.log(math.fsum(math.exp(c - peak) for c in capitals) / 3)
            structural = threshold == 1.0
            rows.append(
                dict(
                    threshold=threshold,
                    calibration_n=n,
                    empirical_risk=mean,
                    hoeffding_upper=0.0 if structural else hoeffding,
                    bernstein_upper=0.0 if structural else bernstein,
                    betting_log_e=log_e,
                    hoeffding_feasible=structural or hoeffding <= alpha,
                    bernstein_feasible=structural or bernstein <= alpha,
                    betting_feasible=structural or log_e >= correction,
                    structural_ceiling=structural,
                )
            )
        selected = {
            method: next(r["threshold"] for r in rows if r[f"{method}_feasible"])
            for method in ("hoeffding", "bernstein", "betting")
        }
        return dict(
            rows=rows,
            calibration_n=n,
            alpha=alpha,
            delta=delta,
            method_thresholds=selected,
            threshold=selected["betting"],
            unresolved=selected["betting"] == 1.0,
            arena_validity_established=False,
            assumption="IID bounded released scores; four fixed thresholds, union corrected",
        )

    def observe(self, score: float) -> None:
        """Only the caller releasing an outcome can add bounded calibration evidence."""
        validate_scores([score])
        self.scores = [*self.scores, score][-64:]


class SliceMartingale:
    """Normalize a frozen positive score against fresh exchangeable null simulations."""

    def __init__(self) -> None:
        self.log_capital = 0.0
        self.log_max_capital = 0.0
        self.steps = 0

    def update(self, observed: float, null_scores: list[float]) -> Json:
        """The score exp(4*x) is fixed before this observation and every future one.

        Under conditional exchangeability, symmetry makes the normalized e-value
        have conditional expectation one. Deterministic fixtures only exercise it.
        """
        validate_scores([observed])
        validate_scores(null_scores)
        weights = [math.exp(4 * x) for x in [observed, *null_scores]]
        e_value = len(weights) * weights[0] / math.fsum(weights)
        self.log_capital += math.log(e_value)
        self.log_max_capital = max(self.log_max_capital, self.log_capital)
        self.steps += 1
        return dict(
            e_value=e_value,
            log_capital=self.log_capital,
            log_max_capital=self.log_max_capital,
            steps=self.steps,
            alarm=self.log_max_capital >= math.log(20),
            null_simulations_n=len(null_scores),
            predictable_score="exp(4*x)",
            assumption="fresh null simulations conditionally exchangeable with observation",
            arena_validity_established=False,
        )


class ModelShiftAuditor:
    """Compare the same tactical candidates under two inference configurations."""

    def evaluate(
        self, baseline: list[float], shifted: list[float], threshold: float, config: Config
    ) -> Json:
        """Coverage here means empirical inclusion of scores, not outcome correctness."""
        validate_scores(baseline)
        validate_scores(shifted)
        validate_scores([threshold])
        validate_config(config)
        if len(baseline) != len(shifted):
            raise ValueError("unmatched_states")
        displacement = max(abs(a - b) for a, b in zip(baseline, shifted, strict=True))
        base_coverage = sum(x <= threshold for x in baseline) / len(baseline)
        coverage = sum(x <= threshold for x in shifted) / len(shifted)
        degradation = max(0.0, base_coverage - coverage)
        triggered = displacement > 0.15 or degradation > 0
        return dict(
            configuration=list(config),
            baseline_configuration=["cpu", 4, 1.0],
            matched_states_n=len(baseline),
            max_displacement=displacement,
            baseline_coverage=base_coverage,
            shifted_coverage=coverage,
            coverage_degradation=degradation,
            triggered=triggered,
            learning_allowed=not triggered,
            risk_threshold=max(0.0, threshold - displacement),
            arena_validity_established=False,
        )


def compiled_transition_guard(energies: list[float], feasible: list[bool], cap: int) -> Json:
    """Compile feasible moves first, so even a very low illegal energy cannot win."""
    validate_scores(energies)
    if (
        len(energies) != len(feasible)
        or not any(feasible)
        or any(type(v) is not bool for v in feasible)
        or type(cap) is not int
        or not 1 <= cap <= 8
    ):
        raise ValueError("invalid_transition_constraints")
    states = [i for i, ok in enumerate(feasible) if ok]
    moves = [[i, j] for i in states for j in states if i != j]
    current, trace = states[0], [states[0]]
    for _ in range(cap):
        better = [j for i, j in moves if i == current and energies[j] < energies[current]]
        if not better:
            break
        current = better[0]
        trace.append(current)
    return dict(
        index=current,
        index_trace=trace,
        energy_trace=[energies[i] for i in trace],
        steps=len(trace) - 1,
        step_cap=cap,
        allowed_moves=moves,
        excluded_states_n=len(energies) - len(states),
        constraint_penalties_used=False,
        hardware_executed=False,
    )


class Policy:
    """Combine all four controls before selection; learn only from released losses."""

    def __init__(self) -> None:
        self.ecrc, self.slice, self.auditor = (
            ECRCController(),
            SliceMartingale(),
            ModelShiftAuditor(),
        )
        self.penalties: dict[str, float] = {}
        self.pending: Json | None = None
        self.trace: list[Json] = []
        self.last_utility = 0.0
        self.null_rng = random.Random(SEED + 100)

    def score(self, obs: Json, turn: Json) -> float:
        """Preserve the tactical baseline while applying only previously released losses."""
        features = extract_candidate_features(sanitize_observation(obs), turn)
        energy = 0.3 * (1 - float(features[9])) + 0.5 * (1 - float(features[8]))
        energy += 0.1 * float(features[3]) + 0.1 * (1 - float(features[0]))
        energy += 0.2 * self.penalties.get(json.dumps(turn, sort_keys=True), 0.0)
        if not math.isfinite(energy):
            raise ValueError("invalid_tactical_energy")
        return min(1.0, max(0.0, energy))

    def decide(self, obs: Json, hello: Json) -> Json:
        """Candidate masks, rather than penalties, enforce the safest available moves."""
        started = time.perf_counter()
        if self.pending is not None:
            raise ValueError("pending_feedback")
        config: Config = (
            hello.get("runtime", "cpu"),
            hello.get("horizon", 4),
            hello.get("temperature", 1.0),
        )
        validate_config(config)
        clean = sanitize_observation(obs)
        turns = sorted(
            generate_candidate_turns(clean), key=lambda t: json.dumps(t, sort_keys=True)
        )[:64]
        raw = [self.score(obs, turn) for turn in turns]
        scores = [min(1.0, max(0.0, s ** (1 / config[2]) + 0.02 * (config[1] - 4))) for s in raw]
        if config[0] == "compact":
            scores = [round(s, 1) for s in scores]
        certification = self.ecrc.phase_diagram()
        audit = self.auditor.evaluate(raw, scores, certification["threshold"], config)
        # These fresh seeded uniform nulls exercise SLICE, but do not model an opponent.
        sequential = self.slice.update(max(scores), [self.null_rng.random() for _ in range(32)])
        threshold = min(certification["threshold"], audit["risk_threshold"])
        if sequential["alarm"]:
            threshold = 0.0
        hazards = [1 - float(extract_candidate_features(clean, turn)[8]) for turn in turns]
        feasible = [
            h == min(hazards) and s <= threshold for h, s in zip(hazards, scores, strict=True)
        ]
        fallback = not any(feasible)
        if fallback:
            feasible = [h == min(hazards) for h in hazards]
        guard = compiled_transition_guard(scores, feasible, config[1])
        chosen = guard["index"]
        turn = dict(turns[chosen])
        state = dict(
            key=json.dumps(turn, sort_keys=True),
            score=scores[chosen],
            learning_allowed=audit["learning_allowed"] and not sequential["alarm"],
        )
        trace = dict(
            ecrc=certification,
            slice=sequential,
            model_shift=audit,
            transition_guard=guard,
            fallback_used=fallback,
            threshold=threshold,
            effective_feasible_mask=feasible,
        )
        tick = (time.perf_counter() - started) * 1000
        if tick >= 1000:
            raise TimeoutError("external_1000ms_reply_budget")
        trace["tick_ms"] = tick
        self.trace = [*self.trace, trace][-32:]
        self.pending = state
        self.last_utility = -raw[chosen]
        return turn

    def observe(self, loss: float | None) -> None:
        """Missing labels or detected shifts cannot silently train calibration or utility."""
        if self.pending is None:
            raise ValueError("no_pending_feedback")
        if loss is not None:
            validate_scores([loss])
        state = self.pending
        applied = loss is not None and state["learning_allowed"]
        if loss is not None and state["learning_allowed"]:
            key = state["key"]
            if key not in self.penalties and len(self.penalties) == 64:
                del self.penalties[next(iter(self.penalties))]
            self.penalties[key] = 0.75 * self.penalties.get(key, 0.0) + 0.25 * float(loss)
            self.ecrc.observe(state["score"])
        self.trace[-1].update(feedback_released=loss is not None, learning_applied=bool(applied))
        self.pending = None


def conformal_elo(versions: list[str], utilities: list[list[float]]) -> Json:
    """Fit Bradley-Terry strengths; calibrate independent synthetic future blocks.

    All match outcomes are seeded draws from frozen utility means. The intervals
    target IID smoothed block values, not true arena Elo or generation progress.
    """
    if (
        len(versions) != 46
        or len(set(versions)) != 46
        or len(utilities) != 46
        or any(not row or any(not math.isfinite(v) for v in row) for row in utilities)
    ):
        raise ValueError("invalid_elo_archive")
    strengths = [math.fsum(row) / len(row) for row in utilities]
    rng, pairs = random.Random(SEED), list(itertools.combinations(range(46), 2))
    matchups: list[Json] = [
        dict(
            player_a=versions[i],
            player_b=versions[j],
            n=64,
            wins_a=sum(
                rng.random()
                < 1 / (1 + math.exp(max(-700, min(700, (strengths[j] - strengths[i]) / 0.8))))
                for _ in range(64)
            ),
        )
        for i, j in pairs
    ]
    fitted = [0.0] * 46
    for _ in range(80):
        gradient = [0.0] * 46
        for (i, j), match in zip(pairs, matchups, strict=True):
            error = match["wins_a"] / 64 - 1 / (1 + math.exp(fitted[j] - fitted[i]))
            gradient[i] += error
            gradient[j] -= error
        fitted = [v + 0.1 * g / 45 for v, g in zip(fitted, gradient, strict=True)]
    cal_rng, eval_rng = random.Random(SEED + 1), random.Random(SEED + 2)
    rows, calibration, evaluation = [], [], []
    for i, version in enumerate(versions):
        if (i + 1) % 10 == 0 or i == 45:
            print(f"[exp10021] generation={i + 1}/46", flush=True)
        opponents = [j for j in range(46) if i != j]
        actual = (
            math.fsum(
                1 / (1 + math.exp(max(-700, min(700, (strengths[j] - strengths[i]) / 0.8))))
                for j in opponents
            )
            / 45
        )
        center = (
            64 * math.fsum(1 / (1 + math.exp(fitted[j] - fitted[i])) for j in opponents) / 45 + 0.5
        ) / 65
        cal = [(sum(cal_rng.random() < actual for _ in range(64)) + 0.5) / 65 for _ in range(31)]
        future = [
            (sum(eval_rng.random() < actual for _ in range(64)) + 0.5) / 65 for _ in range(64)
        ]
        radius = sorted(abs(v - center) for v in cal)[math.ceil(32 * 0.9) - 1]
        lower, upper = max(0.5 / 65, center - radius), min(64.5 / 65, center + radius)
        elo = 1000 + 400 * math.log10(center / (1 - center))
        lo, hi = (
            1000 + 400 * math.log10(lower / (1 - lower)),
            1000 + 400 * math.log10(upper / (1 - upper)),
        )
        rows.append(
            dict(
                unit_id=version,
                version=version,
                generation=i + 1,
                fixture_utility_mean=strengths[i],
                elo=elo,
                interval_lower=lo,
                interval_upper=hi,
                conformal_radius=radius,
                covered_n=sum(lower <= y <= upper for y in future),
                evaluation_n=64,
                passed=lo <= elo <= hi,
                evidence_scope="offline_synthetic_not_arena_strength",
            )
        )
        calibration.append(dict(version=version, values=cal))
        evaluation.append(dict(version=version, values=future))
    return dict(
        rows=rows,
        matchups=matchups,
        calibration_traces=calibration,
        evaluation_traces=evaluation,
        calibration_seed=SEED + 1,
        evaluation_seed=SEED + 2,
        calibration_n=46 * 31,
        evaluation_n=46 * 64,
        assumption="IID future smoothed 64-match blocks; marginal per generation",
        evidence_scope="offline_synthetic_not_arena_strength",
        passed=all(r["passed"] for r in rows),
    )
