"""REQ-VICTRIS-9749: CPU operators with explicit finite-sample assumptions.

PW-OCP uses arXiv:2609.30811 equations 11/13; clipping is an explicitly biased
extension below the positivity floor. CRC uses arXiv:2602.20151 Proposition 2's
finite-grid correction. Bandit indices follow arXiv:2512.09850 Algorithm 1 with
fixed independent split calibration, rather than unproved adaptive refitting.
None of these fixture checks establishes an arena performance theorem.
"""

from __future__ import annotations

from collections.abc import Sequence
import math
import random
import time
from typing import Any

from carnot.victris import energy_bot as eb

Json = dict[str, Any]
SEED = 824749


def probability(value: float, *, strict: bool = False) -> None:
    """Reject poisoned inputs before a learner changes its online state."""
    if not math.isfinite(value) or not (0 < value < 1 if strict else 0 <= value <= 1):
        raise ValueError("invalid_probability")


def threshold(scores: list[float], index: float) -> float:
    """Bounded scores allow finite empty/full-set sentinels instead of JSON infinities."""
    if index <= 0 or not scores and index < 1:
        return 1.0
    if index >= 1:
        return -1.0
    return sorted(scores)[max(0, math.ceil(len(scores) * (1 - index)) - 1)]


class CounterfactualIPWOnlineConformalGuard:
    """Correct the error signal for logging selection, rather than imputing hidden labels.

    The ACI index remains unprojected: clipping it to [0,1] would change equation
    13's telescoping identity. Clipping propensities can introduce bias and is
    reported independently from the mathematical recursion.
    """

    def __init__(
        self, arms: int = 2, alpha: float = 0.1, gamma: float = 0.01, clip_floor: float = 0.05
    ) -> None:
        probability(alpha, strict=True)
        probability(gamma, strict=True)
        probability(clip_floor, strict=True)
        if type(arms) is not int or arms < 1:
            raise ValueError("invalid_arms")
        self.alpha, self.gamma, self.clip_floor = alpha, gamma, clip_floor
        self.ipw_indices, self.naive_indices = [alpha] * arms, [alpha] * arms
        self.scores: list[list[float]] = [[] for _ in range(arms)]
        self.pending: Json | None = None

    def issue(self, propensities: Sequence[float]) -> Json:
        """Freeze all sets and propensities before receiving the selected outcome."""
        if self.pending is not None or len(propensities) != len(self.scores):
            raise ValueError("unreleased_or_wrong_arms")
        for p in propensities:
            probability(p)
        if min(propensities) <= 0 or not math.isclose(sum(propensities), 1.0):
            raise ValueError("invalid_logging_policy")
        self.pending = dict(
            propensities=list(propensities),
            ipw_thresholds=[
                threshold(s, a) for s, a in zip(self.scores, self.ipw_indices, strict=True)
            ],
            naive_thresholds=[
                threshold(s, a) for s, a in zip(self.scores, self.naive_indices, strict=True)
            ],
        )
        return {k: list(v) for k, v in self.pending.items()}

    def observe(self, action: int, score: float) -> Json:
        """Every action gets target drift; only one receives an importance-weighted miss."""
        probability(score)
        if self.pending is None or type(action) is not int or not 0 <= action < len(self.scores):
            raise ValueError("invalid_release")
        issued = self.pending
        p = issued["propensities"][action]
        miss = score > issued["ipw_thresholds"][action]
        signals = [
            float(i == action and miss) / max(q, self.clip_floor)
            for i, q in enumerate(issued["propensities"])
        ]
        self.ipw_indices = [
            a + self.gamma * (self.alpha - z)
            for a, z in zip(self.ipw_indices, signals, strict=True)
        ]
        naive_miss = score > issued["naive_thresholds"][action]
        self.naive_indices[action] += self.gamma * (self.alpha - naive_miss)
        self.scores[action].append(score)
        self.pending = None
        return dict(
            signals=signals,
            clipping_active=p < self.clip_floor,
            ipw_indices=list(self.ipw_indices),
            naive_indices=list(self.naive_indices),
        )


class NonMonotonicConformalRiskController:
    """A finite fixed grid controls selection bias without assuming ordered losses.

    The correction bounds expected risk for IID calibration; it is not a confidence
    interval conditional on this dataset. Abstaining is assumed to incur zero loss.
    """

    def __init__(self, grid: Sequence[tuple[float, ...]], alpha: float = 0.3) -> None:
        probability(alpha, strict=True)
        if (
            not grid
            or len(set(grid)) != len(grid)
            or len(grid[0]) < 2
            or any(
                len(point) != len(grid[0]) or not all(math.isfinite(x) for x in point)
                for point in grid
            )
        ):
            raise ValueError("invalid_fixed_grid")
        self.grid, self.alpha = tuple(grid), alpha

    def certify(self, losses: Sequence[Sequence[float]]) -> Json:
        """Solve the lower Lambert-W branch by bisection, then inspect every grid point."""
        if not losses or any(len(row) != len(self.grid) for row in losses):
            raise ValueError("invalid_loss_shape")
        for row in losses:
            for loss in row:
                probability(loss)
        n, cardinality = len(losses), len(self.grid)
        target = math.log(4 * n * cardinality**2)
        low, high = 1.0, 2 * target + 2
        for _ in range(64):
            mid = (low + high) / 2
            if mid - math.log(mid) < target:
                low = mid
            else:
                high = mid
        s = (low + high) / 2
        beta = (math.sqrt(s) + 1 / math.sqrt(s)) / (2 * math.sqrt(n))
        rows = []
        for i, point in enumerate(self.grid):
            mean = math.fsum(row[i] for row in losses) / n
            rows.append(
                dict(
                    parameters=list(point), empirical_loss=mean, eligible=mean <= self.alpha - beta
                )
            )
        selected = next((i for i, row in enumerate(rows) if row["eligible"]), None)
        return dict(
            selected_index=selected,
            abstained=selected is None,
            beta=beta,
            lambert_lower_magnitude=s,
            risk_target=self.alpha,
            grid_rows=rows,
            guarantee="expected risk under IID fixed-grid calibration and zero-loss abstention",
        )


def conformal_radius(scores: Sequence[float], alpha: float) -> float:
    """The n+1 rank correction avoids optimistic intervals from small calibration sets."""
    probability(alpha, strict=True)
    for score in scores:
        probability(score)
    rank = math.ceil((len(scores) + 1) * (1 - alpha))
    return 1.0 if rank > len(scores) else sorted(scores)[rank - 1]


class ConformalBanditArmSelector:
    """Use independently calibrated reward intervals in the paper's selection index.

    Predictors and calibration remain frozen, so adaptive choices do not refit on
    their own calibration labels. Bonferroni covers the selected arm at a fixed
    time under exchangeable per-arm calibration and future rewards. Regret is
    measured empirically; no universal regret improvement is asserted.
    """

    def __init__(
        self,
        centers: Sequence[float],
        calibration: Sequence[Sequence[float]],
        alpha: float = 0.1,
        mixing: float = 0.5,
        exploration: float = 0.05,
        seed: int = SEED,
    ) -> None:
        probability(alpha, strict=True)
        probability(mixing)
        probability(exploration)
        if len(centers) < 2 or len(centers) != len(calibration):
            raise ValueError("invalid_arm_calibration")
        for center in centers:
            probability(center)
        self.centers = tuple(centers)
        self.radii = tuple(conformal_radius(s, alpha / len(centers)) for s in calibration)
        self.mixing, self.exploration = mixing, exploration
        self.rng = random.Random(seed)
        self.counts, self.reward_sums = [0] * len(centers), [0.0] * len(centers)
        self.pending: int | None = None

    def intervals(self) -> list[tuple[float, float]]:
        """Intersect with known reward support while retaining finite-sample coverage."""
        return [
            (max(0.0, c - q), min(1.0, c + q))
            for c, q in zip(self.centers, self.radii, strict=True)
        ]

    def issue(self) -> Json:
        """Warm up twice per arm, then use the calibrated index and seeded exploration."""
        if self.pending is not None:
            raise ValueError("unreleased_reward")
        intervals = self.intervals()
        indices = [(1 - self.mixing) * upper + self.mixing * lower for lower, upper in intervals]
        best = max(range(len(indices)), key=lambda i: indices[i])
        tick = sum(self.counts)
        if tick < 2 * len(indices):
            arm = tick % len(indices)
        elif self.rng.random() < self.exploration:
            arm = self.rng.choice([i for i in range(len(indices)) if i != best])
        else:
            arm = best
        self.pending = arm
        return dict(arm=arm, intervals=intervals, indices=indices)

    def observe(self, reward: float) -> None:
        """Only the issued arm receives feedback; calibration labels remain immutable."""
        probability(reward)
        if self.pending is None:
            raise ValueError("no_issued_arm")
        self.counts[self.pending] += 1
        self.reward_sums[self.pending] += reward
        self.pending = None


def controls() -> Json:
    """Keep evaluator potential outcomes outside learners and report clipping honestly."""
    print("[exp9749] phase=controls_before", flush=True)
    ipw_rows = []
    for floor in (0.05, 0.25):
        guard = CounterfactualIPWOnlineConformalGuard(clip_floor=floor)
        trace, weighted, observed, selected_count = [], 0.0, 0, 0
        for tick in range(400):
            high = tick % 20 < 10
            p = 0.2 if high else 0.8
            action = int(tick % 10 >= round(10 * p))
            scores = [0.8, 0.2] if high else [0.2, 0.8]
            issued = guard.issue([p, 1 - p])
            truths = [s > q for s, q in zip(scores, issued["ipw_thresholds"], strict=True)]
            update = guard.observe(action, scores[action])
            fixed_miss = scores[0] > 0.5
            selected_count += action == 0
            observed += action == 0 and fixed_miss
            weighted += (action == 0 and fixed_miss) / max(p, floor)
            trace.append(
                dict(
                    tick=tick,
                    action=action,
                    propensity=p,
                    released_score=scores[action],
                    evaluator_counterfactual_misses=truths,
                    **update,
                )
            )
        estimate = weighted / len(trace)
        ipw_rows.append(
            dict(
                paper_arxiv="2609.30811",
                clip_floor=floor,
                rounds=len(trace),
                trace=trace,
                naive_logged_miscoverage=observed / selected_count,
                ipw_miscoverage_estimate=estimate,
                evaluator_counterfactual_miscoverage=0.5,
                clipping_bias=estimate - 0.5,
                unbiasedness_claimed=floor <= 0.2,
                passed=abs(estimate - (0.5 if floor <= 0.2 else 0.4)) < 1e-12,
                assumptions="known logging propensities; sequential ignorability; positive support",
            )
        )
    print("[exp9749] phase=crc_controls", flush=True)
    crc = NonMonotonicConformalRiskController([(0.0, 0.0), (0.0, 1.0), (1.0, 0.0), (1.0, 1.0)])
    crc_rows = []
    for unsafe in (False, True):
        outcome = crc.certify([[0.8, 0.05, 0.9, 0.02] if not unsafe else [0.9] * 4] * 400)
        crc_rows.append(
            dict(
                paper_arxiv="2602.20151",
                condition="unsafe" if unsafe else "nonmonotonic",
                **outcome,
                passed=outcome["selected_index"] == (None if unsafe else 1),
            )
        )
    print("[exp9749] phase=bandit_controls", flush=True)
    bandit_rows = []
    for gap in (0.001, 0.01):
        rng = random.Random(SEED)
        centers = [0.5, 0.5 + gap, 0.5 - gap]
        calibration = [[abs(rng.uniform(-0.1, 0.1)) for _ in range(299)] for _ in centers]
        bandit = ConformalBanditArmSelector(centers, calibration)
        trace, regret, covered = [], 0.0, 0
        for tick in range(400):
            issued = bandit.issue()
            arm = issued["arm"]
            reward = centers[arm] + rng.uniform(-0.1, 0.1)
            lower, upper = issued["intervals"][arm]
            covered += lower <= reward <= upper
            regret += max(centers) - centers[arm]
            bandit.observe(reward)
            trace.append(dict(tick=tick, reward=reward, **issued))
        bandit_rows.append(
            dict(
                paper_arxiv="2512.09850",
                gap=gap,
                rounds=len(trace),
                trace=trace,
                covered_count=covered,
                prediction_coverage=covered / len(trace),
                pseudo_regret=regret,
                arm_counts=list(bandit.counts),
                passed=sum(bandit.counts) == len(trace) and min(bandit.counts) >= 2,
                regret_theorem_claimed=False,
                assumptions="independent fixed predictor/calibration; IID per-arm rewards",
            )
        )
    print("[exp9749] phase=controls_after", flush=True)
    return dict(
        counterfactual_ipw_rows=ipw_rows,
        nonmonotonic_crc_rows=crc_rows,
        conformal_bandit_rows=bandit_rows,
    )


def benchmark() -> Json:
    """Measure the full fixture decision path; evaluator feedback arrives after timing."""
    print("[exp9749] phase=benchmark_before", flush=True)
    guard = CounterfactualIPWOnlineConformalGuard()
    crc = NonMonotonicConformalRiskController([(0.0, 0.0), (0.0, 1.0), (1.0, 0.0), (1.0, 1.0)])
    calibration = [[0.8, 0.05, 0.9, 0.02]] * 400
    selector = ConformalBanditArmSelector([0.5, 0.51], [[0.1] * 99] * 2)
    timings, utilities, trace = [], [], []
    for item in eb.synthetic_tactical_observations():
        started = time.perf_counter_ns()
        clean, params = eb.sanitize_observation(item["obs"]), eb.default_energy_params()
        turns = list(eb.generate_candidate_turns(clean))
        energies = [
            float(eb.score_candidate_energy(eb.extract_candidate_features(clean, t), params))
            for t in turns
        ]
        risks = [1 / (1 + math.exp(-max(-50.0, min(50.0, e)))) for e in energies]
        issued = guard.issue([0.5, 0.5])
        certified = crc.certify(calibration)
        arm = selector.issue()["arm"]
        eligible = [
            i
            for i, score in enumerate(risks)
            if certified["selected_index"] is not None and score <= issued["ipw_thresholds"][arm]
        ]
        index = min(eligible or range(len(turns)), key=lambda i: energies[i])
        timings.append((time.perf_counter_ns() - started) / 1e6)
        utility = -energies[index]
        guard.observe(arm, risks[index])
        selector.observe(1 - risks[index])
        utilities.append(utility)
        trace.append(
            dict(
                turn=turns[index],
                utility=utility,
                arm=arm,
                certified_grid_index=certified["selected_index"],
            )
        )
    print("[exp9749] phase=benchmark_after", flush=True)
    return dict(ticks_ms=timings, utilities=utilities, trace=trace)
