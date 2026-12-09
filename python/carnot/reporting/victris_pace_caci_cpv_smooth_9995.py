"""REQ-VICTRIS-9995-2/6: finite tactical controllers with explicit statistical limits."""

from __future__ import annotations

import hashlib
import itertools
import json
import math
import random
import time
from typing import Any

from carnot.victris.energy_bot import extract_candidate_features, generate_candidate_turns
from carnot.victris.energy_bot import sanitize_observation

Json = dict[str, Any]
SEED = 9995


class PACE:
    """Use fixed diagonal moments to detect input shift before feedback arrives."""

    def __init__(self, variance: list[float] | None = None) -> None:
        self.variance = [0.25, 0.25] if variance is None else list(variance)
        if len(self.variance) != 2 or any(not math.isfinite(v) or v <= 0 for v in self.variance):
            raise ValueError("invalid_variance")
        self.base_step = 0.05

    def predict(self, features: list[float]) -> Json:
        """Subtract broad background distance from in-domain Mahalanobis distance."""
        if len(features) != 2 or any(not math.isfinite(x) for x in features):
            raise ValueError("invalid_features")
        local = math.fsum(x * x / v for x, v in zip(features, self.variance, strict=True))
        background = math.fsum(x * x / 4 for x in features)
        shift = max(0.0, local - background)
        return dict(shift_score=shift, step_size=self.base_step * (1 + shift / (1 + shift)))


class CostAwareACI:
    """A normalized severe miss reduces future acceptance more than a mild miss."""

    def __init__(self) -> None:
        self.level, self.target = 0.2, 0.2

    def update(self, miss: bool | None, severity: float, step: float) -> Json:
        """Missing feedback is distinct from a released successful outcome."""
        if (
            not math.isfinite(severity)
            or not 0 <= severity <= 1
            or not math.isfinite(step)
            or step <= 0
        ):
            raise ValueError("invalid_cost_update")
        loss = severity * float(bool(miss))
        if miss is not None:
            self.level = max(0.01, min(0.99, self.level + step * (self.target - loss)))
        return dict(level=self.level, weighted_loss=loss, released=miss is not None)


class TrajectoryCRC:
    """Learn a grid separately, then test contamination of complete trajectories.

    CRC reserves one worst-case loss. Bonferroni Hoeffding tests control selection
    across the learned grid under IID calibration trajectories. Tactical feedback
    does not establish those assumptions for an arena or for a changing policy.
    """

    def __init__(self) -> None:
        self.training = [0.1, 0.5, 0.9, 0.1]
        self.thresholds = sorted(set(self.training))
        self.history: list[list[tuple[float, bool]]] = []

    def observe(self, trajectory: list[tuple[float, bool]]) -> None:
        """Keep accepted-step failures together instead of pooling individual steps."""
        if not trajectory or any(
            not math.isfinite(score) or not 0 <= score <= 1 or not isinstance(failed, bool)
            for score, failed in trajectory
        ):
            raise ValueError("invalid_trajectory")
        self.history.append(list(trajectory))

    def certify(self) -> Json:
        """Test each learned threshold and abstain when calibration is insufficient."""
        n, bounds, selected = len(self.history), [], None
        for threshold in self.thresholds:
            losses = sum(
                any(s <= threshold and failed for s, failed in row) for row in self.history
            )
            crc = (losses + 1) / (n + 1)
            p = math.exp(-2 * n * max(0.0, 0.2 - losses / max(1, n)) ** 2)
            passed = crc <= 0.2 and p <= 0.05 / len(self.thresholds)
            if passed:
                selected = threshold
            bounds.append(
                dict(
                    threshold=threshold,
                    crc_bound=crc,
                    ltt_p_value=p,
                    trajectory_losses=losses,
                    passed=passed,
                )
            )
        return dict(
            threshold=selected, bounds=bounds, calibration_n=n, training_n=len(self.training)
        )


def smoothed_p(calibration: list[float], score: float, key: str) -> float:
    """Share a seeded hash fraction across ties; do not claim randomized validity."""
    if not math.isfinite(score) or any(not math.isfinite(x) for x in calibration):
        raise ValueError("invalid_smoothed_score")
    if not calibration:
        return 1.0
    raw = hashlib.sha256(f"{SEED}:{key}".encode()).digest()
    u = (int.from_bytes(raw[:6], "big") + 0.5) / 2**48
    greater = sum(x > score for x in calibration)
    equal = sum(x == score for x in calibration)
    return (greater + u * (equal + 1)) / (len(calibration) + 1)


class Policy:
    """Apply all four controls before releasing a label; return a legal plan."""

    def __init__(self) -> None:
        self.pace, self.aci, self.cpv = PACE(), CostAwareACI(), TrajectoryCRC()
        self.calibration: list[float] = []
        self.pending: Json | None = None
        self.trace: list[Json] = []
        self.last_utility = 0.0

    def decide(self, obs: Json, hello: Json) -> Json:
        """Input shift, trajectory certification and smoothed risk guide selection."""
        started = time.perf_counter()
        if self.pending is not None:
            raise ValueError("pending_feedback")
        clean = sanitize_observation(obs)
        candidates: list[Json] = []
        for turn in generate_candidate_turns(clean):
            features = extract_candidate_features(clean, turn)
            energy = 0.3 * (1 - float(features[9])) + 0.5 * (1 - float(features[8]))
            energy += 0.1 * float(features[3])
            candidates.append(
                dict(
                    turn=turn,
                    energy=min(1.0, max(0.0, energy)),
                    hazard=1 - float(features[8]),
                    key=json.dumps(turn, sort_keys=True),
                )
            )
        candidates.sort(key=lambda c: c["key"])
        pace = self.pace.predict(
            [1 - min(1.0, float(clean["self"]["hp"]) / 100), min(c["hazard"] for c in candidates)]
        )
        trajectory = self.cpv.certify()
        for candidate in candidates:
            candidate["p_value"] = smoothed_p(
                self.calibration, candidate["energy"], f"energy:{candidate['energy']:.17g}"
            )
        eligible = [
            c
            for c in candidates
            if trajectory["threshold"] is not None
            and c["energy"] <= trajectory["threshold"]
            and c["p_value"] > self.aci.level
        ]
        chosen = (
            min(eligible, key=lambda c: c["energy"])
            if eligible
            else min(candidates, key=lambda c: (c["hazard"], c["energy"]))
        )
        tick = (time.perf_counter() - started) * 1000
        if tick > 1000:
            raise TimeoutError("external_1000ms_reply_budget")
        self.pending = dict(score=chosen["energy"], step=pace["step_size"])
        self.last_utility = -chosen["energy"]
        self.trace.append(
            dict(
                pace=pace,
                cpv=trajectory,
                p_value=chosen["p_value"],
                aci_level=self.aci.level,
                accepted=bool(eligible),
                tick_ms=tick,
            )
        )
        return dict(chosen["turn"])

    def observe(self, loss: float | None) -> None:
        """Update only after released feedback; preserve state on invalid feedback."""
        if self.pending is None:
            raise ValueError("no_pending_feedback")
        if loss is not None and (not math.isfinite(loss) or not 0 <= loss <= 1):
            raise ValueError("invalid_feedback")
        state = self.pending
        self.trace[-1]["aci_update"] = self.aci.update(
            None if loss is None else loss > state["score"],
            0.0 if loss is None else loss,
            state["step"],
        )
        if loss is not None:
            self.cpv.observe([(state["score"], loss > state["score"])])
            self.calibration = [*self.calibration, abs(loss - state["score"])][-32:]
        self.pending = None


def conformal_elo(versions: list[str], utilities: list[list[float]]) -> Json:
    """Fit Bradley-Terry strengths; calibrate independent synthetic future blocks.

    All match outcomes are seeded draws from frozen utility means. The intervals
    target IID smoothed block values, not true arena Elo or generation progress.
    """
    if (
        len(versions) != 44
        or len(set(versions)) != 44
        or len(utilities) != 44
        or any(not row or any(not math.isfinite(v) for v in row) for row in utilities)
    ):
        raise ValueError("invalid_elo_archive")
    strengths = [math.fsum(row) / len(row) for row in utilities]
    rng, pairs = random.Random(SEED), list(itertools.combinations(range(44), 2))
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
    fitted = [0.0] * 44
    for _ in range(80):
        gradient = [0.0] * 44
        for (i, j), match in zip(pairs, matchups, strict=True):
            error = match["wins_a"] / 64 - 1 / (1 + math.exp(fitted[j] - fitted[i]))
            gradient[i] += error
            gradient[j] -= error
        fitted = [v + 0.1 * g / 43 for v, g in zip(fitted, gradient, strict=True)]
    cal_rng, eval_rng = random.Random(SEED + 1), random.Random(SEED + 2)
    rows, calibration, evaluation = [], [], []
    for i, version in enumerate(versions):
        if (i + 1) % 10 == 0 or i == 43:
            print(f"[exp9995] generation={i + 1}/44", flush=True)
        opponents = [j for j in range(44) if i != j]
        actual = (
            math.fsum(
                1 / (1 + math.exp(max(-700, min(700, (strengths[j] - strengths[i]) / 0.8))))
                for j in opponents
            )
            / 43
        )
        center = (
            64 * math.fsum(1 / (1 + math.exp(fitted[j] - fitted[i])) for j in opponents) / 43 + 0.5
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
        calibration_n=44 * 31,
        evaluation_n=44 * 64,
        assumption="IID future smoothed 64-match blocks; marginal per generation",
        evidence_scope="offline_synthetic_not_arena_strength",
        passed=all(r["passed"] for r in rows),
    )
