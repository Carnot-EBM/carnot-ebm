"""REQ-VICTRIS-POLICY-9889: finite offline controllers, without arena claims.

These are bounded adaptations. Strata replace continuous quantile regression;
BH is operator-requested, not a claim about the CiteGuard-RAG paper.
"""

from __future__ import annotations

import itertools
import math
import random
from typing import Any

from carnot.victris import cct_conformal_thinking_orca_9876 as v35
from carnot.victris import energy_bot as eb

Json = dict[str, Any]
SEED = 9889


def scores_valid(values: list[float]) -> bool:
    """Reject missing and nonfinite bounded scores before calibration."""
    return bool(values) and all(0 <= x <= 1 for x in values)


class CFCPAC:
    """Use fixed strata and a simultaneous finite-sample risk margin.

    IID bounded scores within each fixed stratum are assumed. This does not
    implement continuous quantile regression or certify arbitrary shifts.
    """

    def __init__(
        self, groups: dict[str, list[float]], alpha: float = 0.2, delta: float = 0.05
    ) -> None:
        if not groups or not 0 < alpha < 1 or not 0 < delta < 1:
            raise ValueError("invalid_cfc_parameters")
        if any(not scores_valid(values) for values in groups.values()):
            raise ValueError("invalid_cfc_scores")
        self.groups = {key: list(values) for key, values in groups.items()}
        self.alpha, self.delta = alpha, delta

    def margin(self, group: str) -> float:
        """Union-bound the fixed groups instead of pooling their residuals."""
        return math.sqrt(
            math.log(2 * len(self.groups) / self.delta) / (2 * len(self.groups[group]))
        )

    def threshold(self, group: str) -> float:
        """Unknown or undersized groups use the bounded maximum and abstain."""
        if group not in self.groups:
            return 1.0
        adjusted = self.alpha - self.margin(group)
        return v35.quantile(self.groups[group], adjusted) if adjusted > 0 else 1.0


def conformal_p(null_support: list[float], support: float) -> float:
    """Small upper-tail p-values reject unsupportedness, including tied scores.

    The reference must contain independent unsupported-claim support scores.
    It must be exchangeable with future unsupported scores for validity.
    """
    if not scores_valid(null_support) or not 0 <= support <= 1:
        raise ValueError("invalid_claim_scores")
    return (1 + sum(value >= support for value in null_support)) / (len(null_support) + 1)


def bh_filter(pvalues: list[float], q: float = 0.1) -> list[int]:
    """Return rejected unsupported-claim nulls in original claim order.

    BH controls within-action FDR under independent or PRDS null p-values.
    This does not control error across adaptive decisions over time.
    """
    if not 0 < q < 1 or any(not 0 <= p <= 1 for p in pvalues):
        raise ValueError("invalid_bh_parameters")
    ordered = sorted(enumerate(pvalues), key=lambda item: (item[1], item[0]))
    accepted = 0
    for rank, (_, value) in enumerate(ordered, 1):
        if value <= q * rank / len(ordered):
            accepted = rank
    return sorted(index for index, _ in ordered[:accepted])


def paraphrase_uq(values: list[float]) -> Json:
    """Penalize disagreement in variance-stabilized bounded-score space.

    The views must preserve meaning and use aligned calibration/test pipelines.
    This proxy has no learned hidden-state model or test-only shift theorem.
    """
    if not scores_valid(values):
        raise ValueError("invalid_paraphrase_scores")
    transformed = [math.asin(math.sqrt(value)) for value in values]
    mean = math.fsum(transformed) / len(values)
    variance = math.fsum((value - mean) ** 2 for value in transformed) / len(values)
    score = math.sin(min(math.pi / 2, mean + math.sqrt(variance))) ** 2
    return dict(mean=mean, variance=variance, score=score, view_count=len(values))


def dot(left: list[float], right: list[float]) -> float:
    """Keep the small linear fixture independent of a numerical backend."""
    return math.fsum(a * b for a, b in zip(left, right, strict=True))


def duet_project(
    desired: list[float], old: list[list[float]], new: list[list[float]]
) -> list[float]:
    """Alternate normalized old/new affine projections until both agree.

    Old Jacobians require zero response change. New Jacobians preserve their
    response to the desired update. Only compatible linear constraints qualify.
    """
    if not desired or any(not math.isfinite(x) for row in [desired, *old, *new] for x in row):
        raise ValueError("invalid_duet_values")
    if any(len(row) != len(desired) for row in old + new):
        raise ValueError("invalid_duet_shape")
    constraints = [(row, 0.0) for row in old] + [(row, dot(row, desired)) for row in new]
    normalized = [(row, target, dot(row, row)) for row, target in constraints if dot(row, row) > 0]
    value = list(desired)
    for _ in range(256):
        for row, target, norm in normalized:
            correction = (target - dot(row, value)) / norm
            value = [x + correction * direction for x, direction in zip(value, row, strict=True)]
        if all(
            abs(dot(row, value) - target) / math.sqrt(norm) < 1e-12
            for row, target, norm in normalized
        ):
            return value
    raise ValueError("infeasible_or_unconverged_duet")


class Policy:
    """Score legal turns with all four controllers before releasing feedback."""

    def __init__(self) -> None:
        self.base = v35.Policy()
        self.cfc = CFCPAC({"easy": [0.4] * 200, "hard": [0.8] * 200})
        self.null_support = [i / 500 for i in range(99)]
        self.weights = [0.0, 0.0, 0.0]
        self.pending: float | None = None
        self.last_utility = 0.0
        self.trace: list[Json] = []

    def decide(self, obs: Json, hello: Json) -> Json:
        """Equivalent key-order views preserve legal state and action semantics."""
        if self.pending is not None:
            raise ValueError("pending_policy_feedback")
        fallback = self.base.decide(obs, hello)
        clean = eb.sanitize_observation(obs)
        turns = eb.generate_candidate_turns(clean)
        group = "hard" if len(turns) > 8 else "easy"
        views = [clean, dict(reversed(list(clean.items()))), dict(sorted(clean.items()))]
        candidates: list[Json] = []
        for index, turn in enumerate(turns):
            energies = [
                float(
                    eb.score_candidate_energy(
                        eb.extract_candidate_features(view, turn), eb.default_energy_params()
                    )
                )
                for view in views
            ]
            rewards = [1 / (1 + math.exp(max(-50.0, min(50.0, energy)))) for energy in energies]
            uq = paraphrase_uq([1 - reward for reward in rewards])
            pvalues = [
                conformal_p(self.null_support, support) for support in (rewards[0], 1 - uq["score"])
            ]
            claims = bh_filter(pvalues)
            eligible = len(claims) == 2 and uq["score"] <= self.cfc.threshold(group)
            candidates.append(
                dict(
                    index=index,
                    energy=energies[0],
                    uq=uq,
                    pvalues=pvalues,
                    claims=claims,
                    eligible=eligible,
                    score=rewards[0] + self.weights[1] * (index % 3 - 1) - uq["score"],
                )
            )
        allowed = [row for row in candidates if row["eligible"]]
        chosen = (
            max(allowed, key=lambda row: (row["score"], -row["index"]))
            if allowed
            else candidates[turns.index(fallback)]
        )
        self.last_utility = -chosen["energy"]
        self.pending = 1 / (1 + math.exp(max(-50.0, min(50.0, chosen["energy"]))))
        self.trace.append(dict(group=group, threshold=self.cfc.threshold(group), **chosen))
        return dict(turns[chosen["index"]])

    def observe(self, value: float) -> None:
        """Adapt a free response direction while retaining the old energy anchor."""
        if self.pending is None or not 0 <= value <= 1:
            raise ValueError("invalid_policy_feedback")
        desired = [0.1 * (value - self.pending)] * 3
        delta = duet_project(desired, [[1.0, 0, 0]], [[0.0, 1, 0]])
        self.weights = [a + b for a, b in zip(self.weights, delta, strict=True)]
        self.base.observe(value)
        self.pending = None


def controller_checks() -> dict[str, list[Json]]:
    """Exercise nontrivial finite controls separately from the policy trace."""
    cfc = CFCPAC({"easy": [0.1] * 200, "hard": [0.7] * 200})
    rows: dict[str, list[Json]] = {
        key: [] for key in ("cfc_rows", "fdr_rows", "uq_rows", "duet_rows")
    }
    for tick in range(80):
        group, score = ("easy", 0.05) if tick < 40 else ("hard", 0.65)
        threshold = cfc.threshold(group)
        rows["cfc_rows"].append(
            dict(
                tick=tick,
                group=group,
                score=score,
                threshold=threshold,
                margin=cfc.margin(group),
                passed=score <= threshold,
            )
        )
        supports = [0.9, 0.8, 0.1]
        pvalues = [conformal_p([i / 500 for i in range(99)], value) for value in supports]
        accepted = bh_filter(pvalues)
        rows["fdr_rows"].append(
            dict(tick=tick, pvalues=pvalues, accepted=accepted, passed=accepted == [0, 1])
        )
        values = [0.1, 0.2, 0.9] if tick >= 40 else [0.2] * 3
        uq = paraphrase_uq(values)
        rows["uq_rows"].append(
            dict(tick=tick, **uq, passed=uq == paraphrase_uq(list(reversed(values))))
        )
        delta = duet_project([0.3, 0.4, 0.2], [[1.0, 0, 0]], [[1.0, 1, 0]])
        old_residual, new_residual = abs(delta[0]), abs(delta[0] + delta[1] - 0.7)
        rows["duet_rows"].append(
            dict(
                tick=tick,
                delta=delta,
                old_residual=old_residual,
                new_residual=new_residual,
                passed=max(old_residual, new_residual) < 1e-9,
            )
        )
    return rows


def logistic(value: float) -> float:
    """Avoid overflow while converting finite fixture utilities to pair odds."""
    return 1 / (1 + math.exp(max(-50.0, min(50.0, value))))


def conformal_elo(versions: list[str], utilities: list[list[float]]) -> Json:
    """Fit synthetic Bradley-Terry outcomes and predict independent future blocks.

    Generation indices never add utility. The intervals have marginal future
    synthetic-block coverage under IID sampling, not arena-strength coverage.
    """
    if (
        len(versions) != 36
        or len(set(versions)) != 36
        or len(utilities) != 36
        or any(not row or any(not math.isfinite(v) for v in row) for row in utilities)
    ):
        raise ValueError("invalid_elo_archive")
    print("[exp9889] phase=elo_before", flush=True)
    strengths = [math.fsum(row) / len(row) for row in utilities]
    rng = random.Random(SEED + 5000)
    pairs = list(itertools.combinations(range(36), 2))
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
    fitted = [0.0] * 36
    for _ in range(80):
        gradient = [0.0] * 36
        for (i, j), row in zip(pairs, matchups, strict=True):
            error = row["wins_a"] / 64 - logistic(fitted[i] - fitted[j])
            gradient[i] += error
            gradient[j] -= error
        fitted = [v + 0.1 * g / 35 for v, g in zip(fitted, gradient, strict=True)]
    cal_rng, eval_rng = random.Random(SEED + 6000), random.Random(SEED + 7000)
    calibration: list[Json] = []
    evaluation: list[Json] = []
    ratings: list[Json] = []
    for i, version in enumerate(versions):
        if (i + 1) % 5 == 0 or i == 35:
            print(f"[exp9889] generation={i + 1}/36", flush=True)
        opponents = [j for j in range(36) if j != i]
        actual = math.fsum(logistic((strengths[i] - strengths[j]) / 0.8) for j in opponents) / 35
        center = (
            64 * math.fsum(logistic(fitted[i] - fitted[j]) for j in opponents) / 35 + 0.5
        ) / 65
        cal = [(sum(cal_rng.random() < actual for _ in range(64)) + 0.5) / 65 for _ in range(31)]
        test = [(sum(eval_rng.random() < actual for _ in range(64)) + 0.5) / 65 for _ in range(64)]
        radius = v35.quantile([abs(y - center) for y in cal], 0.1)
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
    print("[exp9889] phase=elo_after", flush=True)
    return dict(
        evidence_scope="offline_synthetic_elo_not_arena_strength",
        ratings=ratings,
        matchups=matchups,
        calibration_traces=calibration,
        evaluation_traces=evaluation,
        calibration_seed=SEED + 6000,
        evaluation_seed=SEED + 7000,
        calibration_n=36 * 31,
        evaluation_n=36 * 64,
        block_size=64,
        interval_assumption="IID future smoothed 64-match blocks; marginal per generation",
        passed=len(matchups) == 630 and all(math.isfinite(r["elo"]) for r in ratings),
    )
