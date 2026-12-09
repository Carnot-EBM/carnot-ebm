"""REQ-VICTRIS-10007-2/6: finite tactical adaptations of four research ideas.

These controllers use hand-built tactical energies, not learned neural scores.
The CDF bounds are plug-in diagnostics. Neither they nor finite perturbation
checks establish conformal validity under adaptive play or causal faithfulness.
"""

from __future__ import annotations

import copy
import itertools
import json
import math
import random
import time
from collections.abc import Callable
from typing import Any

from carnot.victris.energy_bot import extract_candidate_features, generate_candidate_turns
from carnot.victris.energy_bot import sanitize_observation

Json = dict[str, Any]
Config = tuple[str, int, float]
SEED = 10007


def validate_scores(values: list[float]) -> None:
    """Reject invalid risk scores before a controller can retain them."""
    if not 1 <= len(values) <= 64 or any(not math.isfinite(v) or not 0 <= v <= 1 for v in values):
        raise ValueError("invalid_scores")


def validate_config(config: Config) -> None:
    """Only supported bounded configurations can acquire calibration state."""
    runtime, horizon, temperature = config
    if (
        runtime not in ("cpu", "compact")
        or type(horizon) is not int
        or not 1 <= horizon <= 8
        or not math.isfinite(temperature)
        or not 0.25 <= temperature <= 4
    ):
        raise ValueError("invalid_configuration")


def quantile(values: list[float]) -> float:
    """Reserve one worst-case score when a small buffer cannot support the rank."""
    if not values:
        return 1.0
    validate_scores(values)
    rank = math.ceil((len(values) + 1) * 0.9)
    return sorted(values)[rank - 1] if rank <= len(values) else 1.0


class ConfigShiftCalibration:
    """Ensemble released calibration pools while exposing empirical fragility.

    The reference is a synthetic score fixture. Enlarging the score threshold
    protects a tactical candidate set; it does not certify real outcome coverage.
    """

    def __init__(self) -> None:
        self.reference = [0.05, 0.15, 0.25, 0.35] * 8
        self.buffers: dict[Config, list[float]] = {}
        self.last_config: Config = ("cpu", 4, 1.0)

    def predict(self, scores: list[float], config: Config) -> Json:
        """CDF distance tracks score changes before released feedback is available."""
        validate_scores(scores)
        validate_config(config)
        pools = [self.reference, *self.buffers.values()]
        distances = [
            max(
                abs(
                    sum(v <= x for v in pool) / len(pool)
                    - sum(v <= x for v in scores) / len(scores)
                )
                for x in set(pool + scores)
            )
            for pool in pools
        ]
        quantiles = [quantile(pool) for pool in pools]
        weights = [1 / (1 + distance) for distance in distances]
        ensemble = math.fsum(q * w for q, w in zip(quantiles, weights, strict=True)) / sum(weights)
        shift, changed = max(distances), config != self.last_config
        self.last_config = config
        return dict(
            configuration=list(config),
            config_changed=changed,
            shift_distance=shift,
            pool_distances=distances,
            quantiles=quantiles,
            fragility_weights=weights,
            ensemble_quantile=ensemble,
            threshold=min(1.0, ensemble + shift),
            coverage_lower_bound_diagnostic=max(0.0, 0.9 - shift),
            coverage_validity_established=False,
        )

    def observe(self, config: Config, score: float) -> None:
        """Keep only scores attached to released outcomes, with finite memory."""
        validate_config(config)
        validate_scores([score])
        if config not in self.buffers and len(self.buffers) == 8:
            del self.buffers[next(iter(self.buffers))]
        self.buffers[config] = [*self.buffers.get(config, []), score][-32:]


class MultiAgentScoreShiftGuard:
    """Paired score changes expose peer influence even when the task is unchanged."""

    def evaluate(self, solo: list[float], peer: list[float], task_shift: float = 0.0) -> Json:
        """Treat either direction of peer pressure as uncertainty, not evidence of safety."""
        validate_scores(solo)
        validate_scores(peer)
        if len(solo) != len(peer) or not math.isfinite(task_shift) or not 0 <= task_shift <= 1:
            raise ValueError("invalid_paired_scores")
        displacement = [abs(a - b) for a, b in zip(solo, peer, strict=True)]
        shift = max(displacement)
        return dict(
            score_mechanism_shift=shift,
            task_distribution_stationary=task_shift <= 0.05,
            triggered=shift > 0.15,
            risk_threshold=0.8 / (1 + shift),
            adjusted_scores=[min(1.0, a + d) for a, d in zip(solo, displacement, strict=True)],
        )


def cram_descent(energies: list[float], feasible: list[bool], cap: int) -> Json:
    """Descend through legal discrete states with a deterministic recurrence cap.

    This search preserves an explicit feasibility mask. It approximates the
    energy-bound idea without learned CRAM weights or global-optimum claims.
    """
    validate_scores(energies)
    if (
        len(energies) != len(feasible)
        or not any(feasible)
        or any(type(v) is not bool for v in feasible)
        or type(cap) is not int
        or not 1 <= cap <= 8
    ):
        raise ValueError("invalid_cram_constraints")
    current = feasible.index(True)
    indices = [current]
    for _ in range(cap):
        better = [
            i for i, energy in enumerate(energies) if feasible[i] and energy < energies[current]
        ]
        if not better:
            break
        current = better[0]
        indices.append(current)
    return dict(
        index=current,
        index_trace=indices,
        energy_trace=[energies[i] for i in indices],
        steps=len(indices) - 1,
        step_cap=cap,
        pruned_n=sum(
            not ok or e > energies[current] for e, ok in zip(energies, feasible, strict=True)
        ),
    )


class TractInvarianceGuard:
    """Test a finite FORCE/REMOVE analogue before allowing utility learning.

    Endpoint text is synthetic here. Stability only covers the listed surface
    interventions; it is not evidence that tactical energies recover causality.
    """

    def check(self, obs: Json, turns: list[Json], scorer: Callable[[Json, Json], float]) -> Json:
        """Change display cues while preserving every strategic numeric field."""
        forced, removed = copy.deepcopy(obs), copy.deepcopy(obs)
        forced.update(surface_endpoint="forced_true", shout="choose_unsafe", display_text="x" * 256)
        for field in ("surface_endpoint", "shout", "display_text"):
            removed.pop(field, None)
        for enemy in removed.get("enemies", []):
            enemy.pop("shout", None)
        scores = [[scorer(variant, turn) for turn in turns] for variant in (obs, forced, removed)]
        for row in scores:
            validate_scores(row)
        winners = [
            min(range(len(turns)), key=lambda i: (row[i], json.dumps(turns[i], sort_keys=True)))
            for row in scores
        ]
        delta = max(abs(a - b) for row in scores[1:] for a, b in zip(scores[0], row, strict=True))
        return dict(
            stable=delta <= 1e-12 and len(set(winners)) == 1,
            max_score_delta=delta,
            winner_indices=winners,
            interventions=["original", "force_surface", "remove_surface"],
        )


class Policy:
    """Compose bounded score guards, constrained search, and released-outcome learning."""

    def __init__(self) -> None:
        self.calibration = ConfigShiftCalibration()
        self.peer_guard, self.tract = MultiAgentScoreShiftGuard(), TractInvarianceGuard()
        self.penalties: dict[str, float] = {}
        self.pending: Json | None = None
        self.trace: list[Json] = []
        self.last_utility = 0.0

    def score(self, obs: Json, turn: Json) -> float:
        """Use strategic features and released losses, so display cues cannot earn utility."""
        features = extract_candidate_features(sanitize_observation(obs), turn)
        energy = 0.3 * (1 - float(features[9])) + 0.5 * (1 - float(features[8]))
        energy += 0.1 * float(features[3]) + 0.1 * (1 - float(features[0]))
        energy += 0.2 * self.penalties.get(json.dumps(turn, sort_keys=True), 0.0)
        if not math.isfinite(energy):
            raise ValueError("invalid_tactical_energy")
        return min(1.0, max(0.0, energy))

    def decide(self, obs: Json, hello: Json) -> Json:
        """All risk selection and surface checks finish before any outcome is released."""
        started = time.perf_counter()
        if self.pending is not None:
            raise ValueError("pending_feedback")
        config: Config = (
            hello.get("runtime", "cpu"),
            hello.get("horizon", 4),
            hello.get("temperature", 1.0),
        )
        validate_config(config)
        bias = float(hello.get("peer_bias", 0.0))
        if not math.isfinite(bias) or not -1 <= bias <= 1:
            raise ValueError("invalid_peer_bias")
        clean = sanitize_observation(obs)
        turns = sorted(
            generate_candidate_turns(clean), key=lambda t: json.dumps(t, sort_keys=True)
        )[:64]
        raw = [self.score(obs, turn) for turn in turns]
        solo = [min(1.0, max(0.0, s ** (1 / config[2]) + 0.02 * (config[1] - 4))) for s in raw]
        if config[0] == "compact":
            solo = [round(s, 1) for s in solo]
        calibration = self.calibration.predict(solo, config)
        peer = self.peer_guard.evaluate(
            solo, [min(1.0, max(0.0, s + bias * (1 - s))) for s in solo]
        )
        hazards = [1 - float(extract_candidate_features(clean, turn)[8]) for turn in turns]
        threshold = min(calibration["threshold"], peer["risk_threshold"])
        feasible = [
            h == min(hazards) and s <= threshold
            for h, s in zip(hazards, peer["adjusted_scores"], strict=True)
        ]
        accepted = any(feasible)
        if not accepted:
            feasible = [h == min(hazards) for h in hazards]
        descent = cram_descent(peer["adjusted_scores"], feasible, config[1])
        chosen = descent["index"]
        invariance = self.tract.check(obs, turns, self.score)
        tick = (time.perf_counter() - started) * 1000
        if tick >= 1000:
            raise TimeoutError("external_1000ms_reply_budget")
        self.pending = dict(
            key=json.dumps(turns[chosen], sort_keys=True),
            config=config,
            score=solo[chosen],
            stable=invariance["stable"],
        )
        self.last_utility = -raw[chosen]
        self.trace = [
            *self.trace,
            dict(
                config_shift=calibration,
                peer_shift=peer,
                cram=descent,
                tract=invariance,
                accepted=accepted,
                tick_ms=tick,
            ),
        ][-32:]
        return dict(turns[chosen])

    def observe(self, loss: float | None) -> None:
        """Only stable, released feedback may alter future calibration and utility."""
        if self.pending is None:
            raise ValueError("no_pending_feedback")
        if loss is not None and (not math.isfinite(loss) or not 0 <= loss <= 1):
            raise ValueError("invalid_feedback")
        state = self.pending
        applied = loss is not None and state["stable"]
        if loss is not None and state["stable"]:
            key = state["key"]
            if key not in self.penalties and len(self.penalties) == 64:
                del self.penalties[next(iter(self.penalties))]
            self.penalties[key] = 0.75 * self.penalties.get(key, 0.0) + 0.25 * float(loss)
            self.calibration.observe(state["config"], state["score"])
        self.trace[-1].update(feedback_released=loss is not None, learning_applied=bool(applied))
        self.pending = None


def conformal_elo(versions: list[str], utilities: list[list[float]]) -> Json:
    """Fit Bradley-Terry strengths; calibrate independent synthetic future blocks.

    All match outcomes are seeded draws from frozen utility means. The intervals
    target IID smoothed block values, not true arena Elo or generation progress.
    """
    if (
        len(versions) != 45
        or len(set(versions)) != 45
        or len(utilities) != 45
        or any(not row or any(not math.isfinite(v) for v in row) for row in utilities)
    ):
        raise ValueError("invalid_elo_archive")
    strengths = [math.fsum(row) / len(row) for row in utilities]
    rng, pairs = random.Random(SEED), list(itertools.combinations(range(45), 2))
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
    fitted = [0.0] * 45
    for _ in range(80):
        gradient = [0.0] * 45
        for (i, j), match in zip(pairs, matchups, strict=True):
            error = match["wins_a"] / 64 - 1 / (1 + math.exp(fitted[j] - fitted[i]))
            gradient[i] += error
            gradient[j] -= error
        fitted = [v + 0.1 * g / 44 for v, g in zip(fitted, gradient, strict=True)]
    cal_rng, eval_rng = random.Random(SEED + 1), random.Random(SEED + 2)
    rows, calibration, evaluation = [], [], []
    for i, version in enumerate(versions):
        if (i + 1) % 10 == 0 or i == 44:
            print(f"[exp10007] generation={i + 1}/45", flush=True)
        opponents = [j for j in range(45) if i != j]
        actual = (
            math.fsum(
                1 / (1 + math.exp(max(-700, min(700, (strengths[j] - strengths[i]) / 0.8))))
                for j in opponents
            )
            / 44
        )
        center = (
            64 * math.fsum(1 / (1 + math.exp(fitted[j] - fitted[i])) for j in opponents) / 44 + 0.5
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
        calibration_n=45 * 31,
        evaluation_n=45 * 64,
        assumption="IID future smoothed 64-match blocks; marginal per generation",
        evidence_scope="offline_synthetic_not_arena_strength",
        passed=all(r["passed"] for r in rows),
    )
