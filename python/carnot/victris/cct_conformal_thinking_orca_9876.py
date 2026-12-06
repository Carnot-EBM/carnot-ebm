"""REQ-VICTRIS-9876: finite conformal controllers; no neural or arena claim.

The additive transport, threshold grid and scalar probe are bounded offline
adaptations of the cited methods. Their assumptions are recorded in the spec.
"""

from __future__ import annotations

import itertools
import math
import random
from typing import Any

from carnot.victris import caocrc_bayesianprm_ocs_9863 as v34
from carnot.victris import energy_bot as eb

Json = dict[str, Any]
SEED = 834876


def quantile(values: list[float], alpha: float) -> float:
    """Use the n+1 split-conformal rank and bounded-score maximum if undersized."""
    if not values or not 0 < alpha < 1 or any(not 0 <= x <= 1 for x in values):
        raise ValueError("invalid_calibration")
    rank = math.ceil((len(values) + 1) * (1 - alpha))
    return sorted(values)[rank - 1] if rank <= len(values) else 1.0


class CCT:
    """Transport source predictions using independent unlabeled paired views.

    Keeping source labels assumes the two views preserve outcomes. Additive
    transport must describe the shift; this is not a guarantee for arbitrary foes.
    """

    def __init__(
        self,
        pairs: list[tuple[float, float]],
        calibration: list[tuple[float, float]],
        alpha: float = 0.1,
    ) -> None:
        if (
            not pairs
            or not calibration
            or any(not 0 <= x <= 1 or not 0 <= y <= 1 for x, y in pairs + calibration)
        ):
            raise ValueError("invalid_transfer")
        self.offset = math.fsum(y - x for x, y in pairs) / len(pairs)
        residuals = [abs(min(1.0, max(0.0, x + self.offset)) - y) for x, y in calibration]
        self.radius = quantile(residuals, alpha)

    def lower(self, target_prediction: float) -> float:
        """Subtract the transferred residual threshold from a target confidence."""
        if not 0 <= target_prediction <= 1:
            raise ValueError("invalid_prediction")
        return max(0.0, target_prediction - self.radius)


class ConformalThinking:
    """Stop confident or hopeless branches while enforcing a finite step budget."""

    def __init__(self, lower: float = 0.15, upper: float = 0.85, budget: int = 16) -> None:
        if not 0 <= lower < upper <= 1 or budget < 1:
            raise ValueError("invalid_thinking_parameters")
        self.lower, self.upper, self.budget = lower, upper, budget
        self.calibration: Json = dict(qualified=False)

    def decide(self, confidence: float, used: int) -> str:
        """The lower threshold rises with consumed steps; budget takes precedence."""
        if not 0 <= confidence <= 1 or used < 0:
            raise ValueError("invalid_search_state")
        if used >= self.budget:
            return "budget"
        if confidence >= self.upper:
            return "accept"
        if confidence <= self.lower * (1 + used / self.budget):
            return "halt"
        return "continue"

    @classmethod
    def calibrate(
        cls, samples: list[tuple[list[float], int]], target: float = 0.2, budget: int = 16
    ) -> ConformalThinking:
        """Select from a fixed grid with a union bound over both loss types.

        An incorrect acceptance and a premature halt are unconditional binary
        losses. The bound assumes IID validation, separate from deployment.
        """
        if (
            not samples
            or not 0 < target < 1
            or any(
                not trace or label not in (0, 1) or any(not 0 <= x <= 1 for x in trace)
                for trace, label in samples
            )
        ):
            raise ValueError("invalid_validation")
        grid = list(itertools.product((0.0, 0.2), (0.8, 0.95)))
        margin = math.sqrt(math.log(2 * len(grid) / 0.05) / (2 * len(samples)))
        best, best_steps = cls(0.0, 1.0, budget), math.inf
        # Budget-only fallback cannot accept or halt before exhaustion.
        best.upper, best.lower = math.inf, -1.0
        for lower, upper in grid:
            candidate = cls(lower, upper, budget)
            accept_errors = halt_errors = total_steps = 0
            for trace, label in samples:
                route = "budget"
                for used, confidence in enumerate(trace[:budget]):
                    route = candidate.decide(confidence, used)
                    if route != "continue":
                        break
                total_steps += used + 1
                accept_errors += int(route == "accept" and label == 0)
                halt_errors += int(route == "halt" and label == 1)
            accept_ucb, halt_ucb = (
                accept_errors / len(samples) + margin,
                halt_errors / len(samples) + margin,
            )
            if max(accept_ucb, halt_ucb) <= target and total_steps < best_steps:
                best, best_steps = candidate, total_steps
                best.calibration = dict(
                    qualified=True,
                    accept_risk_ucb=accept_ucb,
                    halt_risk_ucb=halt_ucb,
                    simultaneous_delta=0.05,
                    validation_n=len(samples),
                    steps=total_steps,
                )
        return best


class ORCA:
    """Update a scalar logistic Brier probe after freezing each confidence.

    This implements a finite fast-weight inner loop, without ORCA meta-training.
    Rolling residuals provide diagnostics under drift, not unconditional validity.
    """

    def __init__(self, eta: float = 0.2, window: int = 32, alpha: float = 0.1) -> None:
        if not 0 < eta < math.inf or window < 1 or not 0 < alpha < 1:
            raise ValueError("invalid_orca_parameters")
        self.eta, self.window, self.alpha = eta, window, alpha
        self.weight = self.bias = 0.0
        self.residuals: list[float] = []
        self.pending: tuple[float, float] | None = None

    def decide(self, feature: float) -> tuple[float, float]:
        """Return a prior-weight score and a conservative residual lower bound."""
        if self.pending is not None or not 0 <= feature <= 1:
            raise ValueError("invalid_orca_decision")
        logit = max(-50.0, min(50.0, self.weight * feature + self.bias))
        score = 1 / (1 + math.exp(-logit))
        radius = quantile(self.residuals, self.alpha) if self.residuals else 1.0
        self.pending = feature, score
        return score, max(0.0, score - radius)

    def observe(self, label: int) -> None:
        """Apply the exact Brier gradient using the released outcome only."""
        if self.pending is None or label not in (0, 1):
            raise ValueError("invalid_orca_feedback")
        feature, score = self.pending
        gradient = 2 * (score - label) * score * (1 - score)
        self.weight -= self.eta * gradient * feature
        self.bias -= self.eta * gradient
        self.residuals = (self.residuals + [abs(score - label)])[-self.window :]
        self.pending = None


class CSPO:
    """Calibrate anchored sequence clipping bands from prior released scores.

    Drift and observed tail risk expand the empirical band. The statistics are
    diagnostics; this finite policy surrogate does not train a neural policy.
    """

    def __init__(self, window: int = 32, alpha: float = 0.1) -> None:
        if window < 1 or not 0 < alpha < 1:
            raise ValueError("invalid_cspo_parameters")
        self.window, self.alpha = window, alpha
        self.values: list[float] = []
        self.drift = self.tail_rate = 0.0

    def score(self, log_ratios: list[float]) -> float:
        """Length normalization gives the geometric mean sequence ratio."""
        if not log_ratios or any(not -20 <= x <= 20 for x in log_ratios):
            raise ValueError("invalid_sequence_ratios")
        return math.exp(math.fsum(log_ratios) / len(log_ratios))

    def bounds(self) -> tuple[float, float]:
        """Round empirical tail ranks outward and anchor at the identity ratio."""
        if not self.values:
            return 0.8, 1.2
        ordered, n = sorted(self.values), len(self.values)
        lo = ordered[max(0, math.floor((n + 1) * self.alpha / 2) - 1)]
        hi = ordered[min(n - 1, math.ceil((n + 1) * (1 - self.alpha / 2)) - 1)]
        margin = self.drift + max(0.0, self.tail_rate - self.alpha)
        return (
            max(0.0, math.nextafter(min(1.0, lo) - margin, -math.inf)),
            math.nextafter(max(1.0, hi) + margin, math.inf),
        )

    def clip(self, log_ratios: list[float]) -> float:
        """Clip using only prior sequence statistics; do not mutate calibration."""
        value, (lower, upper) = self.score(log_ratios), self.bounds()
        return min(upper, max(lower, value))

    def observe(self, log_ratios: list[float]) -> None:
        """Update drift and tail statistics after the sequence is released."""
        value, (lower, upper) = self.score(log_ratios), self.bounds()
        previous = math.fsum(self.values) / len(self.values) if self.values else 1.0
        self.drift = 0.8 * self.drift + 0.2 * abs(value - previous)
        self.tail_rate = 0.8 * self.tail_rate + 0.2 * int(not lower <= value <= upper)
        self.values = (self.values + [value])[-self.window :]


class Policy:
    """Retain v34 lineage and legal fallback while adapting finite turn scores."""

    def __init__(self) -> None:
        self.base = v34.Policy()
        pairs = [(i / 100, i / 100 + 0.05) for i in range(10, 80)]
        self.cct = CCT(pairs, [(i / 100, i / 100) for i in range(10, 80)])
        validation = [([0.95, 0.99], 1), ([0.01, 0.01], 0)] * 500
        self.thinking = ConformalThinking.calibrate(validation)
        self.orca, self.cspo = ORCA(), CSPO()
        self.last_utility = 0.0
        self.last_ratios = [0.0]
        self.routes: list[str] = []
        self.trace: list[Json] = []

    def decide(self, obs: Json, hello: Json) -> Json:
        """Search legal candidates with transferred confidence and adaptive clipping."""
        fallback = self.base.decide(obs, hello)
        clean = eb.sanitize_observation(obs)
        turns = eb.generate_candidate_turns(clean)
        energies = [
            float(
                eb.score_candidate_energy(
                    eb.extract_candidate_features(clean, turn), eb.default_energy_params()
                )
            )
            for turn in turns
        ]
        rewards = [1 / (1 + math.exp(max(-50, min(50, energy)))) for energy in energies]
        _, online_lower = self.orca.decide(max(rewards))
        total = math.fsum(rewards)
        best, best_score, route = 0, -math.inf, "continue"
        for used, reward in enumerate(rewards):
            ratios = [max(-20.0, math.log(max(1e-12, reward / total * len(turns))))]
            clipped = self.cspo.clip(ratios)
            if reward * clipped > best_score:
                best, best_score = used, reward * clipped
            confidence = 0.5 * (self.cct.lower(reward) + online_lower)
            route = self.thinking.decide(confidence, used)
            self.trace.append(
                dict(
                    route=route,
                    confidence=confidence,
                    raw_ratio=self.cspo.score(ratios),
                    clipped_ratio=clipped,
                )
            )
            if route != "continue":
                break
        chosen = turns.index(fallback) if route in ("halt", "budget") else best
        self.routes.append(route)
        self.last_ratios = [max(-20.0, math.log(max(1e-12, rewards[chosen] / total * len(turns))))]
        self.last_utility = -energies[chosen]
        return dict(turns[chosen])

    def observe(self, value: float) -> None:
        """Release feedback to the online probe, sequence buffer and frozen base."""
        if not 0 <= value <= 1:
            raise ValueError("invalid_policy_feedback")
        self.orca.observe(int(value < 0.5))
        self.cspo.observe(self.last_ratios)
        self.base.observe(value)


def controller_checks() -> dict[str, list[Json]]:
    """Record shifted transfer, every search route and released online adaptation."""
    transfer = CCT([(0.1, 0.3), (0.5, 0.7)], [(0.1, 0.0)] * 39)
    thinking, online, clipping = ConformalThinking(), ORCA(), CSPO()
    rows: dict[str, list[Json]] = {
        k: [] for k in ("cct_rows", "thinking_rows", "orca_rows", "cspo_rows")
    }
    for tick in range(80):
        prediction = 0.3 if tick < 40 else 0.7
        label = 0.0 if tick < 40 else 0.4
        rows["cct_rows"].append(
            dict(
                tick=tick,
                prediction=prediction,
                label=label,
                radius=transfer.radius,
                offset=transfer.offset,
                passed=abs(prediction - label) <= transfer.radius + 1e-12,
            )
        )
        confidence, used = ((0.95, 0), (0.01, 0), (0.5, 0), (0.5, 16))[tick % 4]
        route = thinking.decide(confidence, used)
        rows["thinking_rows"].append(
            dict(
                tick=tick,
                route=route,
                used=used,
                passed=route == ("accept", "halt", "continue", "budget")[tick % 4],
            )
        )
        score, lower = online.decide(0.2 if tick < 40 else 0.9)
        feedback = int(tick >= 40)
        online.observe(feedback)
        rows["orca_rows"].append(
            dict(
                tick=tick,
                score=score,
                lower=lower,
                label=feedback,
                bias=online.bias,
                residual_n=len(online.residuals),
                passed=0 <= lower <= score <= 1 and len(online.residuals) <= online.window,
            )
        )
        ratios = [math.log(0.9 if tick < 40 else 1.8)] * (1 + tick % 5)
        lo, hi = clipping.bounds()
        clipped = clipping.clip(ratios)
        rows["cspo_rows"].append(
            dict(
                tick=tick,
                lower=lo,
                upper=hi,
                raw_score=clipping.score(ratios),
                clipped=clipped,
                drift=clipping.drift,
                tail_rate=clipping.tail_rate,
                passed=lo <= clipped <= hi and lo <= 1 <= hi,
            )
        )
        clipping.observe(ratios)
    return rows


def conformal_elo(versions: list[str], utilities: list[list[float]]) -> Json:
    """Fit synthetic Bradley-Terry outcomes and predict independent future blocks.

    Generation indices never add utility. The intervals have marginal future
    synthetic-block coverage under IID sampling, not arena-strength coverage.
    """
    if (
        len(versions) != 35
        or len(set(versions)) != 35
        or len(utilities) != 35
        or any(not row or any(not math.isfinite(v) for v in row) for row in utilities)
    ):
        raise ValueError("invalid_elo_archive")
    print("[exp9876] phase=elo_before", flush=True)
    strengths = [math.fsum(row) / len(row) for row in utilities]
    rng = random.Random(SEED + 5000)
    logistic = v34.v33.v32.v31.v30.logistic
    pairs = list(itertools.combinations(range(35), 2))
    matchups: list[Json] = [
        dict(
            player_a=versions[i],
            player_b=versions[j],
            wins_a=sum(
                rng.random() < logistic((strengths[i] - strengths[j]) / 0.8) for _ in range(64)
            ),
            n=64,
        )
        for i, j in pairs
    ]
    fitted = [0.0] * 35
    for _ in range(80):
        gradient = [0.0] * 35
        for (i, j), row in zip(pairs, matchups, strict=True):
            error = row["wins_a"] / 64 - logistic(fitted[i] - fitted[j])
            gradient[i] += error
            gradient[j] -= error
        fitted = [v + 0.1 * g / 34 for v, g in zip(fitted, gradient, strict=True)]
    cal_rng, eval_rng = random.Random(SEED + 6000), random.Random(SEED + 7000)
    calibration: list[Json] = []
    evaluation: list[Json] = []
    ratings: list[Json] = []
    for i, version in enumerate(versions):
        if (i + 1) % 5 == 0 or i == 34:
            print(f"[exp9876] generation={i + 1}/35", flush=True)
        opponents = [j for j in range(35) if j != i]
        actual = math.fsum(logistic((strengths[i] - strengths[j]) / 0.8) for j in opponents) / 34
        center = (
            64 * math.fsum(logistic(fitted[i] - fitted[j]) for j in opponents) / 34 + 0.5
        ) / 65
        cal = [(sum(cal_rng.random() < actual for _ in range(64)) + 0.5) / 65 for _ in range(31)]
        test = [(sum(eval_rng.random() < actual for _ in range(64)) + 0.5) / 65 for _ in range(64)]
        radius = quantile([abs(y - center) for y in cal], 0.1)
        lower, upper = max(0.5 / 65, center - radius), min(64.5 / 65, center + radius)
        ratings.append(
            dict(
                version=version,
                elo=1000 + 400 * math.log10(center / (1 - center)),
                interval_lower=1000 + 400 * math.log10(lower / (1 - lower)),
                interval_upper=1000 + 400 * math.log10(upper / (1 - upper)),
                conformal_radius=radius,
                covered_n=sum(lower <= y <= upper for y in test),
                evaluation_n=64,
            )
        )
        calibration.extend(
            dict(case_id=f"cal:{i}:{k}", version=version, value=y) for k, y in enumerate(cal)
        )
        evaluation.extend(
            dict(case_id=f"eval:{i}:{k}", version=version, value=y) for k, y in enumerate(test)
        )
    print("[exp9876] phase=elo_after", flush=True)
    return dict(
        evidence_scope="offline_synthetic_elo_not_arena_strength",
        ratings=ratings,
        matchups=matchups,
        calibration_traces=calibration,
        evaluation_traces=evaluation,
        calibration_seed=SEED + 6000,
        evaluation_seed=SEED + 7000,
        calibration_n=35 * 31,
        evaluation_n=35 * 64,
        block_size=64,
        interval_assumption="IID future smoothed 64-match blocks; marginal per generation",
        passed=len(matchups) == 595 and all(math.isfinite(r["elo"]) for r in ratings),
    )
