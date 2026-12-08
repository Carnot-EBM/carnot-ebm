"""REQ-VICTRIS-9982-2/6: deterministic arithmetic controllers, without model loads.

UP-OCP uses the published closed-form recursion. Localized expert aggregation,
CPC's finite policy grid and prefix energy monitoring are tactical adaptations;
their synthetic checks do not establish neural factuality or arena strength.
"""

from __future__ import annotations

import itertools
import json
import math
import random
import time
from typing import Any

from carnot.victris.energy_bot import extract_candidate_features, generate_candidate_turns
from carnot.victris.energy_bot import sanitize_observation

Json = dict[str, Any]
SEED = 9982


class UniversalPortfolioOCP:
    """Jeffreys two-asset wealth adapts radii without selecting a learning rate."""

    def __init__(self, alpha: float = 0.2) -> None:
        if not math.isfinite(alpha) or not 0 < alpha < 1:
            raise ValueError("invalid_alpha")
        self.alpha, self.wealth, self.n, self.misses = alpha, 1.0, 0, 0

    def predict(self) -> float:
        """Only past misses enter the radius used before the next label arrives."""
        weight = (self.misses + 0.5) / (self.n + 1)
        return max(0.0, self.wealth * (weight - self.alpha) / (self.alpha * (1 - self.alpha)))

    def update(self, score: float) -> Json:
        """Observe a nonconformity score after prediction, then rebalance wealth."""
        if not math.isfinite(score) or score < 0:
            raise ValueError("invalid_score")
        radius, weight = self.predict(), (self.misses + 0.5) / (self.n + 1)
        miss = score > radius
        self.wealth *= weight / self.alpha if miss else (1 - weight) / (1 - self.alpha)
        self.n += 1
        self.misses += int(miss)
        return dict(radius=radius, portfolio_weight=weight, miss=miss, wealth=self.wealth)


class LocalizedOCP:
    """Local neighborhoods avoid pooling easy and difficult covariate regions.

    Finite-window Gaussian quantiles include a worst-score test atom. Projected
    level updates and queue-penalized exponential weights approximate OLCP-Hedge;
    they do not reproduce its AdaHedge proof or promise conditional coverage.
    """

    def __init__(self) -> None:
        self.bandwidths = (0.1, 0.5, 1.0)
        self.levels = [0.2] * 3
        self.log_weights = [0.0] * 3
        self.history: list[tuple[float, float]] = []
        self.n, self.queue = 0, 0.0

    def predict(self, covariate: float) -> Json:
        """The current test atom prevents an empty neighborhood from being certain."""
        if not math.isfinite(covariate) or not 0 <= covariate <= 1:
            raise ValueError("invalid_covariate")
        radii = []
        for h, level in zip(self.bandwidths, self.levels, strict=True):
            points = [(s, math.exp(-0.5 * ((x - covariate) / h) ** 2)) for x, s in self.history]
            points.append((1.0, 1.0))
            target, cumulative, radius = (1 - level) * math.fsum(w for _, w in points), 0.0, 1.0
            for score, weight in sorted(points):
                cumulative += weight
                if cumulative >= target:
                    radius = score
                    break
            radii.append(radius)
        weights = [math.exp(w - max(self.log_weights)) for w in self.log_weights]
        weights = [w / math.fsum(weights) for w in weights]
        return dict(
            radius=math.fsum(w * r for w, r in zip(weights, radii, strict=True)),
            expert_radii=radii,
            weights=weights,
            covariate=covariate,
        )

    def update(self, covariate: float, score: float) -> Json:
        """Released residuals change only future local quantiles and expert weights."""
        if not math.isfinite(score) or not 0 <= score <= 1:
            raise ValueError("invalid_local_score")
        prediction = self.predict(covariate)
        errors = [float(score > r) for r in prediction["expert_radii"]]
        self.queue = max(0.0, self.queue + math.fsum(errors) / 3 - 0.2)
        for i, (radius, error) in enumerate(zip(prediction["expert_radii"], errors, strict=True)):
            self.levels[i] = max(0.01, min(0.99, self.levels[i] + 0.05 * (0.2 - error)))
            self.log_weights[i] -= (radius + self.queue * max(0.0, error - 0.2)) / math.sqrt(
                self.n + 1
            )
        self.history = [*self.history, (covariate, score)][-32:]
        self.n += 1
        return dict(**prediction, misses=errors, queue=self.queue, levels=list(self.levels))


class ConformalPolicyControl:
    """A safe-to-aggressive beta scan cannot skip a non-monotonic risk barrier.

    The correction reserves mass for one worst-case bounded loss. Finite-sample
    interpretation requires valid logging overlap, a safe reference, and CPC's
    sampling/stability assumptions; changing tactical contexts do not prove them.
    """

    def __init__(self) -> None:
        self.history: list[tuple[int, float, float]] = []
        self.betas = (0.05, 0.25, 1.0, 4.0, 20.0)
        self.alpha, self.logging_floor = 0.2, 0.05

    @staticmethod
    def distribution(reference: list[float], optimized: list[float], beta: float) -> list[float]:
        """Exact normalization is possible for this two-action policy family."""
        if (
            len(reference) != 2
            or len(optimized) != 2
            or not math.isfinite(beta)
            or beta <= 0
            or any(not math.isfinite(v) or v <= 0 for v in [*reference, *optimized])
            or not math.isclose(sum(reference), 1)
            or not math.isclose(sum(optimized), 1)
        ):
            raise ValueError("invalid_policy_distribution")
        clipped = [min(p, beta * q) for q, p in zip(reference, optimized, strict=True)]
        return [p / math.fsum(clipped) for p in clipped]

    @staticmethod
    def safe_prefix(bounds: list[float], alpha: float) -> int:
        """Later safe islands cannot justify crossing an earlier unsafe beta."""
        last = -1
        for i, bound in enumerate(bounds):
            if bound > alpha:
                break
            last = i
        return last

    def regulate(self, reference: list[float], optimized: list[float], draw: float) -> Json:
        """A seeded draw makes a probabilistic reference regulator reproducible."""
        if not math.isfinite(draw) or not 0 <= draw < 1:
            raise ValueError("invalid_policy_draw")
        policies = [self.distribution(reference, optimized, beta) for beta in self.betas]
        bounds = []
        for policy in policies:
            weights = [policy[a] / propensity for a, _, propensity in self.history]
            worst_weight = max(policy) / self.logging_floor
            numerator = math.fsum(w * r[1] for w, r in zip(weights, self.history, strict=True))
            bounds.append((numerator + worst_weight) / (math.fsum(weights) + worst_weight))
        selected = self.safe_prefix(bounds, self.alpha)
        probabilities = policies[selected] if selected >= 0 else reference
        return dict(
            probabilities=probabilities,
            choice=int(draw >= probabilities[0]),
            beta=self.betas[selected] if selected >= 0 else None,
            risk_bounds=bounds,
            reference_assumed_safe=True,
            calibration_n=len(self.history),
        )

    def update(self, action: int, loss: float, propensity: float) -> None:
        """Only released bounded losses with declared overlap enter calibration."""
        if (
            action not in (0, 1)
            or not math.isfinite(loss)
            or not 0 <= loss <= 1
            or not math.isfinite(propensity)
            or not self.logging_floor <= propensity <= 1
        ):
            raise ValueError("invalid_policy_feedback")
        self.history.append((action, loss, propensity))


class PrefixDriftGuard:
    """Positive squared drift accumulates, so a reassuring suffix cannot hide it.

    This local energy proxy takes the place of SHARS' semantic detector. It has
    no logits, hidden states or factuality labels and makes no neural claims.
    """

    def __init__(self, limit: float = 0.1) -> None:
        if not math.isfinite(limit) or limit <= 0:
            raise ValueError("invalid_prefix_limit")
        self.limit, self.cumulative = limit, 0.0

    def update(self, energy: float, reference: float) -> Json:
        """The intermediate refinement signal allows action before full abstention."""
        if not math.isfinite(energy) or not math.isfinite(reference):
            raise ValueError("invalid_prefix_energy")
        self.cumulative += max(0.0, energy - reference) ** 2
        route = (
            "abstain"
            if self.cumulative >= self.limit
            else ("refine" if self.cumulative >= self.limit / 2 else "continue")
        )
        return dict(
            energy=energy, reference=reference, cumulative_energy=self.cumulative, route=route
        )


class Policy:
    """Compose the controllers before feedback and check the complete reply clock."""

    def __init__(self) -> None:
        self.ocp, self.local, self.regulator = (
            UniversalPortfolioOCP(),
            LocalizedOCP(),
            ConformalPolicyControl(),
        )
        self.rng = random.Random(SEED)
        self.pending: Json | None = None
        self.trace: list[Json] = []
        self.last_utility = 0.0

    def decide(self, obs: Json, hello: Json) -> Json:
        """Prefix checks inspect analytical plan costs, never unreleased outcomes."""
        started = time.perf_counter()
        if self.pending is not None:
            raise ValueError("pending_feedback")
        clean = sanitize_observation(obs)
        candidates: list[Json] = []
        for turn in generate_candidate_turns(clean):
            features = extract_candidate_features(clean, turn)
            parts = [
                0.3 * (1 - float(features[9])),
                0.5 * (1 - float(features[8])),
                0.1 * float(features[3]),
            ]
            candidates.append(
                dict(
                    turn=turn,
                    key=json.dumps(turn, sort_keys=True),
                    parts=parts,
                    energy=math.fsum(parts),
                    hazard=parts[1],
                )
            )
        candidates.sort(key=lambda c: c["key"])
        covariate = 1 - min(1.0, max(0.0, float(clean["self"]["hp"]) / 100))
        localized, radius = self.local.predict(covariate), self.ocp.predict()
        eligible = [c for c in candidates if c["energy"] <= (radius + localized["radius"]) / 2]
        proposed = min(eligible or candidates, key=lambda c: c["energy"])
        fallback = min(candidates, key=lambda c: (c["hazard"], c["energy"]))
        guard, prefix, running, safe_running = PrefixDriftGuard(), [], 0.0, 0.0
        for part, safe_part in zip(proposed["parts"], fallback["parts"], strict=True):
            running += part
            safe_running += safe_part
            prefix.append(guard.update(running, safe_running))
            if prefix[-1]["route"] != "continue":
                break
        regulated = self.regulator.regulate([0.95, 0.05], [0.3, 0.7], self.rng.random())
        choice = regulated["choice"] if prefix[-1]["route"] == "continue" else 0
        propensity = (
            regulated["probabilities"][choice] if prefix[-1]["route"] == "continue" else 1.0
        )
        chosen = [fallback, proposed][choice]
        tick = (time.perf_counter() - started) * 1000
        if tick > 1000:
            raise TimeoutError("external_1000ms_reply_budget")
        self.last_utility = -chosen["energy"]
        self.pending = dict(
            covariate=covariate, choice=choice, propensity=propensity, prediction=chosen["energy"]
        )
        self.trace.append(
            dict(
                upocp_radius=radius,
                localized=localized,
                cpc=regulated,
                prefix=prefix,
                choice=choice,
                propensity=propensity,
                turn=chosen["turn"],
                tick_ms=tick,
            )
        )
        return dict(chosen["turn"])

    def observe(self, loss: float | None) -> None:
        """Missing feedback advances no learner; invalid feedback preserves pending state."""
        if self.pending is None:
            raise ValueError("no_pending_feedback")
        if loss is not None and (not math.isfinite(loss) or not 0 <= loss <= 1):
            raise ValueError("invalid_feedback")
        if loss is not None:
            state = self.pending
            score = abs(loss - state["prediction"])
            self.trace[-1]["upocp_update"] = self.ocp.update(score)
            self.trace[-1]["local_update"] = self.local.update(state["covariate"], score)
            self.regulator.update(state["choice"], loss, state["propensity"])
        self.trace[-1]["feedback_released"] = loss is not None
        self.pending = None


def conformal_elo(versions: list[str], utilities: list[list[float]]) -> Json:
    """Fit Bradley-Terry strengths; calibrate independent synthetic future blocks.

    All match outcomes are seeded draws from frozen utility means. The intervals
    target IID smoothed block values, not true arena Elo or generation progress.
    """
    if (
        len(versions) != 43
        or len(set(versions)) != 43
        or len(utilities) != 43
        or any(not row or any(not math.isfinite(v) for v in row) for row in utilities)
    ):
        raise ValueError("invalid_elo_archive")
    strengths = [math.fsum(row) / len(row) for row in utilities]
    rng, pairs = random.Random(SEED), list(itertools.combinations(range(43), 2))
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
    fitted = [0.0] * 43
    for _ in range(80):
        gradient = [0.0] * 43
        for (i, j), match in zip(pairs, matchups, strict=True):
            error = match["wins_a"] / 64 - 1 / (1 + math.exp(fitted[j] - fitted[i]))
            gradient[i] += error
            gradient[j] -= error
        fitted = [v + 0.1 * g / 42 for v, g in zip(fitted, gradient, strict=True)]
    cal_rng, eval_rng = random.Random(SEED + 1), random.Random(SEED + 2)
    rows, calibration, evaluation = [], [], []
    for i, version in enumerate(versions):
        if (i + 1) % 10 == 0 or i == 42:
            print(f"[exp9982] generation={i + 1}/43", flush=True)
        opponents = [j for j in range(43) if i != j]
        actual = (
            math.fsum(
                1 / (1 + math.exp(max(-700, min(700, (strengths[j] - strengths[i]) / 0.8))))
                for j in opponents
            )
            / 42
        )
        center = (
            64 * math.fsum(1 / (1 + math.exp(fitted[j] - fitted[i])) for j in opponents) / 42 + 0.5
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
        calibration_n=43 * 31,
        evaluation_n=43 * 64,
        assumption="IID future smoothed 64-match blocks; marginal per generation",
        evidence_scope="offline_synthetic_not_arena_strength",
        passed=all(r["passed"] for r in rows),
    )
