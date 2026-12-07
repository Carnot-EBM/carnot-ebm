"""REQ-VICTRIS-9915-2/7: bounded continual controllers and synthetic Elo.

These finite score adaptations do not establish factuality or arena strength.
Proximity weighting requires suitable covariate-shift assumptions for coverage;
confidence pooling and adaptive acquisition do not remove those assumptions.
"""

from __future__ import annotations

import itertools
import math
import random
from typing import Any

from carnot.reporting import victris_span_foretoken_sopo_9902 as v37
from carnot.victris import energy_bot as eb

Json = dict[str, Any]
SEED = 9915


def valid(values: list[float]) -> bool:
    """Require finite bounded scores at calibration and feedback boundaries."""
    return all(0 <= value <= 1 for value in values)


def weighted_quantile(scores: list[float], weights: list[float], alpha: float) -> float:
    """Include unit test-point mass at the bounded worst-case score of one."""
    if (
        not scores
        or len(scores) != len(weights)
        or not valid(scores)
        or not 0 < alpha < 1
        or any(not math.isfinite(w) or w < 0 for w in weights)
        or math.fsum(weights) <= 0
    ):
        raise ValueError("invalid_weighted_calibration")
    target = (math.fsum(weights) + 1) * (1 - alpha)
    cumulative = 0.0
    for score, weight in sorted(zip(scores, weights, strict=True)):
        cumulative += weight
        if cumulative >= target:
            return score
    return 1.0


def dscp(scores: list[float], covariates: list[float], target: float) -> Json:
    """Use a clipped distance kernel; disclose mass instead of assuming IID."""
    if len(scores) != len(covariates) or not valid([*covariates, target]):
        raise ValueError("invalid_covariates")
    weights = [max(0.01, math.exp(-8 * abs(x - target))) for x in covariates]
    return dict(
        threshold=weighted_quantile(scores, weights, 0.1),
        weights=weights,
        effective_mass=math.fsum(weights),
        target=target,
    )


def confidence_pool(trusted: list[float], auxiliary: list[float], confidence: list[float]) -> Json:
    """Cap auxiliary mass at trusted mass; zero-confidence outliers are inert."""
    if (
        not trusted
        or len(auxiliary) != len(confidence)
        or not valid([*trusted, *auxiliary, *confidence])
    ):
        raise ValueError("invalid_confidence_pool")
    scale = min(1.0, len(trusted) / max(1.0, math.fsum(confidence)))
    weights = [c * scale for c in confidence]
    return dict(
        threshold=weighted_quantile(trusted + auxiliary, [1.0] * len(trusted) + weights, 0.1),
        trusted_mass=len(trusted),
        auxiliary_mass=math.fsum(weights),
        weights=weights,
    )


class EvidenceBudget:
    """Bound feature acquisition independently of wall-clock measurements."""

    def __init__(self, budget: int = 8) -> None:
        if type(budget) is not int or budget < 0:
            raise ValueError("invalid_evidence_budget")
        self.remaining, self.spent = budget, 0

    def decide(self, risk: float, threshold: float) -> str:
        """Spend one unit only when more evidence could change the decision."""
        if not valid([risk, threshold]):
            raise ValueError("invalid_evidence_scores")
        if risk <= threshold:
            return "accept"
        if self.remaining:
            self.remaining -= 1
            self.spent += 1
            return "acquire-evidence"
        return "abstain"

    def finish(self, risk: float, post_threshold: float) -> str:
        """Apply post-acquisition calibration without spending another unit."""
        if not valid([risk, post_threshold]):
            raise ValueError("invalid_post_acquisition")
        return "accept" if risk <= post_threshold else "abstain"


class KnotGuard:
    """Local spline updates preserve old support and anchor free coefficients."""

    def __init__(self) -> None:
        self.weights, self.anchors, self.importance = [0.0] * 5, [0.0] * 5, [0.0] * 5

    def basis(self, value: float) -> list[float]:
        """Triangular basis functions touch at most two adjacent knots."""
        if not valid([value]):
            raise ValueError("invalid_knot_input")
        return [max(0.0, 1 - abs(value - i / 4) * 4) for i in range(5)]

    def score(self, value: float) -> float:
        """Only nearby knot coefficients affect the retained score head."""
        return math.fsum(w * b for w, b in zip(self.weights, self.basis(value), strict=True))

    def update(self, value: float, reward: float) -> None:
        """Use squared local gradients for importance and a proximal L2 anchor."""
        if not -1 <= reward <= 1:
            raise ValueError("invalid_knot_reward")
        for i, basis in enumerate(self.basis(value)):
            gradient = reward * basis
            if i > 2:
                self.weights[i] = max(
                    -1.0,
                    min(
                        1.0,
                        (
                            self.weights[i]
                            + 0.05 * gradient
                            + 0.05 * self.importance[i] * self.anchors[i]
                        )
                        / (1 + 0.05 * self.importance[i]),
                    ),
                )
            self.importance[i] += gradient * gradient

    def penalty(self) -> float:
        """Expose importance-weighted deviation from consolidated anchors."""
        return math.fsum(
            i * (w - a) ** 2
            for i, w, a in zip(self.importance, self.weights, self.anchors, strict=True)
        )


class Policy:
    """Compose proximity, trust, evidence and knot guards over legal turns."""

    def __init__(self) -> None:
        self.base, self.head, self.evidence = v37.Policy(), KnotGuard(), EvidenceBudget()
        self.calibration = [0.55, 0.65, 0.75] * 13
        self.post_calibration = [0.5, 0.6, 0.7] * 13
        self.covariates = [i / 38 for i in range(39)]
        self.auxiliary: list[float] = []
        self.confidence: list[float] = []
        self.pending: float | None = None
        self.last_utility = 0.0
        self.trace: list[Json] = []

    def decide(self, obs: Json, hello: Json) -> Json:
        """Acquire full candidate features only after a partial-score refusal."""
        if self.pending is not None:
            raise ValueError("pending_feedback")
        fallback = self.base.decide(obs, hello)
        clean = eb.sanitize_observation(obs)
        turns = eb.generate_candidate_turns(clean)
        pool = confidence_pool(self.calibration, self.auxiliary, self.confidence)
        candidates: list[Json] = []
        for index, turn in enumerate(turns):
            domain = index / max(1, len(turns) - 1)
            proximity = dscp(self.calibration, self.covariates, domain)
            threshold = min(proximity["threshold"], pool["threshold"])
            partial = dict(list(turn.items())[:1])
            energy = float(
                eb.score_candidate_energy(
                    eb.extract_candidate_features(clean, partial), eb.default_energy_params()
                )
            )
            risk = v37.v36.logistic(energy)
            route = self.evidence.decide(risk, threshold)
            acquired = route == "acquire-evidence"
            if acquired:
                energy = float(
                    eb.score_candidate_energy(
                        eb.extract_candidate_features(clean, turn), eb.default_energy_params()
                    )
                )
                risk = v37.v36.logistic(energy)
                post = dscp(self.post_calibration, self.covariates, domain)
                route = self.evidence.finish(risk, post["threshold"])
            candidates.append(
                dict(
                    index=index,
                    domain=domain,
                    risk=risk,
                    route=route,
                    acquired=acquired,
                    energy=energy,
                    proximity=proximity,
                    pool=pool,
                    selection=-energy + self.head.score(domain),
                )
            )
        admitted = [c for c in candidates if c["route"] == "accept"]
        chosen = (
            max(admitted, key=lambda c: (c["selection"], -c["index"]))
            if admitted
            else candidates[turns.index(fallback)]
        )
        selected = turns[chosen["index"]]
        full_energy = float(
            eb.score_candidate_energy(
                eb.extract_candidate_features(clean, selected), eb.default_energy_params()
            )
        )
        self.last_utility = -full_energy
        self.pending = chosen["domain"]
        self.trace.append(
            dict(
                **chosen,
                fallback=not admitted,
                evidence_spent=self.evidence.spent,
                candidates=candidates,
            )
        )
        return dict(selected)

    def observe(self, value: float) -> None:
        """Released feedback updates local importance and bounded auxiliary trust."""
        if self.pending is None or not valid([value]):
            raise ValueError("invalid_feedback")
        self.base.observe(value)
        self.head.update(self.pending, 2 * value - 1)
        self.auxiliary = [*self.auxiliary, 1 - value][-39:]
        self.confidence = [*self.confidence, abs(2 * value - 1)][-39:]
        self.trace[-1]["anchor_residual"] = max(abs(self.head.score(x)) for x in [0, 0.25, 0.5])
        self.trace[-1]["knot_penalty"] = self.head.penalty()
        self.pending = None


def controller_checks() -> list[Json]:
    """Exercise each controller with a counterexample independent of policy luck."""
    near = dscp([0.1] * 30 + [0.9] * 30, [0.0] * 30 + [1.0] * 30, 0.0)
    far = dscp([0.1] * 30 + [0.9] * 30, [0.0] * 30 + [1.0] * 30, 1.0)
    budget = EvidenceBudget(1)
    routes = [
        budget.decide(0.1, 0.2),
        budget.decide(0.8, 0.2),
        budget.finish(0.8, 0.2),
        budget.decide(0.8, 0.2),
    ]
    pool = confidence_pool([0.3] * 39, [1.0] * 100, [0.0] * 100)
    guard = KnotGuard()
    before = [guard.score(x) for x in [0, 0.25, 0.5]]
    guard.update(0.9, 0.4)
    return [
        dict(
            unit_id="dscp_proximity",
            passed=near["threshold"] < far["threshold"],
            evidence=dict(near=near, far=far),
        ),
        dict(
            unit_id="bcea_budget",
            passed=routes == ["accept", "acquire-evidence", "abstain", "abstain"]
            and budget.spent == 1,
            evidence=routes,
        ),
        dict(unit_id="cw_trust", passed=pool["threshold"] == 0.3, evidence=pool),
        dict(
            unit_id="kancl_retention",
            passed=before == [guard.score(x) for x in [0, 0.25, 0.5]]
            and guard.score(0.9) > 0
            and guard.penalty() > 0,
            evidence=guard.weights,
        ),
    ]


def conformal_elo(versions: list[str], utilities: list[list[float]]) -> Json:
    """Fit synthetic Bradley-Terry outcomes and predict independent future blocks.

    Generation indices never add utility. The intervals have marginal future
    synthetic-block coverage under IID sampling, not arena-strength coverage.
    """
    if (
        len(versions) != 38
        or len(set(versions)) != 38
        or len(utilities) != 38
        or any(not row or any(not math.isfinite(v) for v in row) for row in utilities)
    ):
        raise ValueError("invalid_elo_archive")
    print("[exp9915] phase=elo_before", flush=True)
    strengths = [math.fsum(row) / len(row) for row in utilities]
    rng = random.Random(SEED + 5000)
    pairs = list(itertools.combinations(range(38), 2))
    matchups: list[Json] = [
        dict(
            player_a=versions[i],
            player_b=versions[j],
            wins_a=sum(
                rng.random() < v37.v36.logistic((strengths[i] - strengths[j]) / 0.8)
                for _ in range(64)
            ),
            n=64,
        )
        for i, j in pairs
    ]
    fitted = [0.0] * 38
    for _ in range(80):
        gradient = [0.0] * 38
        for (i, j), row in zip(pairs, matchups, strict=True):
            error = row["wins_a"] / 64 - v37.v36.logistic(fitted[i] - fitted[j])
            gradient[i] += error
            gradient[j] -= error
        fitted = [v + 0.1 * g / 37 for v, g in zip(fitted, gradient, strict=True)]
    cal_rng, eval_rng = random.Random(SEED + 6000), random.Random(SEED + 7000)
    calibration: list[Json] = []
    evaluation: list[Json] = []
    ratings: list[Json] = []
    for i, version in enumerate(versions):
        if (i + 1) % 5 == 0 or i == 37:
            print(f"[exp9915] generation={i + 1}/38", flush=True)
        opponents = [j for j in range(38) if j != i]
        actual = (
            math.fsum(v37.v36.logistic((strengths[i] - strengths[j]) / 0.8) for j in opponents) / 37
        )
        center = (
            64 * math.fsum(v37.v36.logistic(fitted[i] - fitted[j]) for j in opponents) / 37 + 0.5
        ) / 65
        cal = [(sum(cal_rng.random() < actual for _ in range(64)) + 0.5) / 65 for _ in range(31)]
        test = [(sum(eval_rng.random() < actual for _ in range(64)) + 0.5) / 65 for _ in range(64)]
        radius = v37.v36.v35.quantile([abs(y - center) for y in cal], 0.1)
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
    print("[exp9915] phase=elo_after", flush=True)
    return dict(
        evidence_scope="offline_synthetic_elo_not_arena_strength",
        per_game_results=[
            dict(
                unit_id=f"{version}:fixture:{k}",
                version=version,
                generation=i + 1,
                fixture_index=k,
                utility=value,
                evidence_scope="frozen_offline_tactical_fixture_not_arena_game",
                passed=math.isfinite(value),
            )
            for i, (version, values) in enumerate(zip(versions, utilities, strict=True))
            for k, value in enumerate(values)
        ],
        ratings=ratings,
        matchups=matchups,
        calibration_traces=calibration,
        evaluation_traces=evaluation,
        calibration_seed=SEED + 6000,
        evaluation_seed=SEED + 7000,
        calibration_n=38 * 31,
        evaluation_n=38 * 64,
        block_size=64,
        interval_assumption="IID future smoothed 64-match blocks; marginal per generation",
        passed=len(matchups) == 703 and all(math.isfinite(r["elo"]) for r in ratings),
    )
