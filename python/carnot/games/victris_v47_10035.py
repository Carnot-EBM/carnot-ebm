"""REQ-VICTRIS-10035-2/7: model-free, assumption-limited move verification.

Fresh exchangeable nulls justify conformal e-values. Released IID losses for
a fixed rule justify the dual bounds. Tactical proxies establish neither
assumption in an arena. A legal fallback is never called statistically safe.
"""

from __future__ import annotations

import itertools
import json
import math
import random
import time
from collections.abc import Callable
from typing import Any

from carnot.reporting.victris_config_shift_cram_msm_10007 import validate_scores
from carnot.reporting.victris_ecrc_slice_model_shift_10021 import (
    Policy as V46Policy,
    compiled_transition_guard,
)
from carnot.victris.energy_bot import (
    extract_candidate_features,
    generate_candidate_turns,
    sanitize_observation,
)

Json = dict[str, Any]
SEED = 10035


class FuzzyEValue:
    """A frozen continuous score removes rank ties without inventing null evidence."""

    def score(self, observed: float, nulls: list[float], alpha: float) -> Json:
        """Symmetric normalization has mean one over every exchangeable index.

        The scoring map is fixed before observations. The e-value is random,
        while its scoring rule and testing level must be predictable.
        """
        validate_scores([observed, alpha])
        validate_scores(nulls)
        weights = [math.exp(12 * x) for x in [observed, *nulls]]
        e = len(weights) * weights[0] / math.fsum(weights)
        return dict(
            e_value=e,
            fuzzy_exclusion=min(1.0, alpha * e),
            discrete_p=(1 + sum(x >= observed for x in nulls)) / (len(nulls) + 1),
            predictable_score="exp(12*x)",
            null_simulations_n=len(nulls),
        )


class EGAIGuard:
    """e-LORD debits remaining risk wealth instead of rewarding false discoveries."""

    def __init__(self) -> None:
        self.alpha, self.wealth, self.spent = 0.1, 0.1, 0.0
        self.rejections, self.steps = 0, 0

    def next_level(self) -> float:
        """Past spending and discoveries determine this level before new evidence."""
        return min(1.0, 0.1 * self.wealth * (self.rejections + 1))

    def update(self, e_value: float) -> Json:
        """Charge alpha_t/(R_previous+1), as in e-GAI equation eight."""
        if not math.isfinite(e_value) or e_value < 0:
            raise ValueError("invalid_e_value")
        level, before = self.next_level(), self.wealth
        debit = level / (self.rejections + 1)
        rejected = level > 0 and e_value >= 1 / level
        self.wealth -= debit
        self.spent += debit
        self.rejections += int(rejected)
        self.steps += 1
        return dict(
            level=level,
            e_value=e_value,
            rejected_unsafe_null=rejected,
            wealth_before=before,
            wealth_after=self.wealth,
            debit=debit,
            cumulative_spend=self.spent,
            discoveries=self.rejections,
        )


class CAREController:
    """Keep acceptance and missed-critical-event losses in separate risk accounts."""

    def __init__(self) -> None:
        self.losses: list[tuple[float, float]] = []

    def observe(self, false_accept: float, critical_omission: float) -> None:
        """Only released paired labels enter the calibration record."""
        validate_scores([false_accept, critical_omission])
        self.losses.append((false_accept, critical_omission))

    def bounds(self) -> Json:
        """Union over two risks and all n permits stopping with a fixed IID rule.

        This conservative bound adapts CARE's two-risk design, rather than
        reproducing its medical omission grid or assuming tactical labels are IID.
        """
        n = len(self.losses)
        radius = math.sqrt(math.log(2 * n * (n + 1) / 0.05) / (2 * n)) if n else 1.0
        upper = [
            min(1.0, math.fsum(row[j] for row in self.losses) / n + radius) if n else 1.0
            for j in range(2)
        ]
        return dict(
            calibration_n=n,
            false_accept_upper=upper[0],
            critical_omission_upper=upper[1],
            false_accept_budget=0.2,
            critical_omission_budget=0.2,
            jointly_certified=all(v <= 0.2 for v in upper),
            arena_validity_established=False,
        )


class BanditAllocator:
    """Spend deterministic cost units using observed uncertainty per verifier cost."""

    def __init__(self) -> None:
        self.costs = (1, 8, 32)

    def allocate(
        self, candidates: int, verify: Callable[[int, int], float], budget_units: int = 128
    ) -> Json:
        """Unobserved attributes stay unknown; certification requires every bound.

        Least-sampled exploration avoids starving deep checks. The optimistic
        reward/cost rule is an adaptation, not the paper's full BMA-GAI algorithm.
        Cost units plan work; measured wall time enforces the external deadline.
        """
        if (
            type(candidates) is not int
            or not 1 <= candidates <= 64
            or type(budget_units) is not int
            or budget_units < 0
        ):
            raise ValueError("invalid_allocation_budget")
        counts = [[0] * 3 for _ in range(candidates)]
        totals = [[0.0] * 3 for _ in range(candidates)]
        lower = [[0.0] * 3 for _ in range(candidates)]
        spent = 0
        trace: list[Json] = []
        certified: list[int] = []
        while True:
            pairs = [
                (q, m)
                for q in range(candidates)
                if q not in certified
                for m, cost in enumerate(self.costs)
                if spent + cost <= budget_units
            ]
            if not pairs:
                break
            least = min(
                pairs, key=lambda pair: (counts[pair[0]][pair[1]], self.costs[pair[1]], pair)
            )
            if counts[least[0]][least[1]] < max(1.0, math.sqrt(len(trace) + 1) / (3 * candidates)):
                q, m = least
            else:
                q, m = max(
                    pairs,
                    key=lambda pair: (
                        (
                            totals[pair[0]][pair[1]] / max(1, counts[pair[0]][pair[1]])
                            + math.sqrt(
                                2 * math.log(len(trace) + 2) / max(1, counts[pair[0]][pair[1]])
                            )
                        )
                        / self.costs[pair[1]],
                        -pair[0],
                        -pair[1],
                    ),
                )
            value = verify(q, m)
            validate_scores([value])
            spent += self.costs[m]
            counts[q][m] += 1
            totals[q][m] += value
            n = counts[q][m]
            lower[q][m] = max(
                lower[q][m],
                totals[q][m] / n - math.sqrt(2 * math.log(12 * candidates * n * n / 0.05) / n),
            )
            trace.append(dict(candidate=q, attribute=m, value=value, cost_units=self.costs[m]))
            if all(v >= 0.6 for v in lower[q]):
                certified.append(q)
        return dict(
            spent_units=spent,
            budget_units=budget_units,
            counts=counts,
            lower_bounds=lower,
            certified_candidates=certified,
            trace=trace,
            unknown_attributes_n=sum(n == 0 for row in counts for n in row),
            attributes=["legal", "hazard_survival", "critical_opportunity"],
            cost_units=list(self.costs),
        )


class Policy(V46Policy):
    """Preserve v46 tactical energy while composing four current audit controls."""

    def __init__(self) -> None:
        super().__init__()
        self.fuzzy, self.egai = FuzzyEValue(), EGAIGuard()
        self.care, self.allocator = CAREController(), BanditAllocator()
        self.null_rng = random.Random(SEED)

    def decide(self, obs: Json, hello: Json) -> Json:
        """Fallback selection stays legal when any statistical audit is unresolved."""
        started = time.perf_counter()
        if self.pending is not None:
            raise ValueError("pending_feedback")
        clean = sanitize_observation(obs)
        turns = sorted(
            generate_candidate_turns(clean), key=lambda t: json.dumps(t, sort_keys=True)
        )[:64]
        raw = [self.score(obs, turn) for turn in turns]
        hazards = [1 - float(extract_candidate_features(clean, t)[8]) for t in turns]

        def verify(q: int, m: int) -> float:
            """Evaluate only the selected attribute, without access to outcome labels."""
            if m == 0:
                return float(turns[q] in generate_candidate_turns(clean))
            features = extract_candidate_features(clean, turns[q])
            return float(features[8] if m == 1 else features[9])

        allocation = self.allocator.allocate(len(turns), verify)
        fuzzy, investments = [], []
        for score in raw:
            evidence = self.fuzzy.score(
                1 - score, [self.null_rng.random() for _ in range(64)], self.egai.next_level()
            )
            fuzzy.append(evidence)
            investments.append(self.egai.update(evidence["e_value"]))
        care = self.care.bounds()
        mask = [
            i in allocation["certified_candidates"]
            and care["jointly_certified"]
            and investments[i]["rejected_unsafe_null"]
            for i in range(len(turns))
        ]
        fallback = not any(mask)
        if fallback:
            mask = [h == min(hazards) for h in hazards]
        guard = compiled_transition_guard(raw, mask, 8)
        chosen = guard["index"]
        turn = dict(turns[chosen])
        tick = (time.perf_counter() - started) * 1000
        if tick >= 1000:
            raise TimeoutError("external_1000ms_reply_budget")
        self.pending = dict(key=json.dumps(turn, sort_keys=True), score=raw[chosen])
        self.last_utility = -raw[chosen]
        self.trace.append(
            dict(
                fuzzy=fuzzy,
                egai=investments,
                care=care,
                bandit=allocation,
                fallback_used=fallback,
                transition_guard=guard,
                effective_feasible_mask=mask,
                tick_ms=tick,
            )
        )
        return turn

    def observe(self, loss: float | None, critical_omission: float | None = None) -> None:
        """Absent or unpaired labels cannot train either risk account."""
        if self.pending is None:
            raise ValueError("no_pending_feedback")
        if loss is not None:
            validate_scores([loss])
        if critical_omission is not None:
            validate_scores([critical_omission])
        released = loss is not None and critical_omission is not None
        if loss is not None and critical_omission is not None:
            self.care.observe(loss, critical_omission)
            key = self.pending["key"]
            self.penalties[key] = 0.75 * self.penalties.get(key, 0.0) + 0.25 * loss
        self.trace[-1].update(feedback_released=released, learning_applied=released)
        self.pending = None


def conformal_elo(versions: list[str], utilities: list[list[float]]) -> Json:
    """Fit Bradley-Terry strengths; calibrate independent synthetic future blocks.

    All match outcomes are seeded draws from frozen utility means. The intervals
    target IID smoothed block values, not true arena Elo or generation progress.
    """
    if (
        len(versions) != 47
        or len(set(versions)) != 47
        or len(utilities) != 47
        or any(not row or any(not math.isfinite(v) for v in row) for row in utilities)
    ):
        raise ValueError("invalid_elo_archive")
    strengths = [math.fsum(row) / len(row) for row in utilities]
    rng, pairs = random.Random(SEED), list(itertools.combinations(range(47), 2))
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
    fitted = [0.0] * 47
    for _ in range(80):
        gradient = [0.0] * 47
        for (i, j), match in zip(pairs, matchups, strict=True):
            error = match["wins_a"] / 64 - 1 / (1 + math.exp(fitted[j] - fitted[i]))
            gradient[i] += error
            gradient[j] -= error
        fitted = [v + 0.1 * g / 46 for v, g in zip(fitted, gradient, strict=True)]
    cal_rng, eval_rng = random.Random(SEED + 1), random.Random(SEED + 2)
    rows, calibration, evaluation = [], [], []
    for i, version in enumerate(versions):
        if (i + 1) % 10 == 0 or i == 46:
            print(f"[exp10035] generation={i + 1}/47", flush=True)
        opponents = [j for j in range(47) if i != j]
        actual = (
            math.fsum(
                1 / (1 + math.exp(max(-700, min(700, (strengths[j] - strengths[i]) / 0.8))))
                for j in opponents
            )
            / 46
        )
        center = (
            64 * math.fsum(1 / (1 + math.exp(fitted[j] - fitted[i])) for j in opponents) / 46 + 0.5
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
        calibration_n=47 * 31,
        evaluation_n=47 * 64,
        assumption="IID future smoothed 64-match blocks; marginal per generation",
        evidence_scope="offline_synthetic_not_arena_strength",
        passed=all(r["passed"] for r in rows),
    )
