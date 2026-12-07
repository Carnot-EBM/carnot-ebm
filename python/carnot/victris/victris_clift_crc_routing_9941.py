"""REQ-VICTRIS-9941-2/7: finite-score adaptations for offline continuous learning.

The CLIFT bank uses fixed domains and split conformal scores rather than ACI or
language-model questions. CRC controls marginal cheap-acceptance loss only.
Filtration requires exchangeable labelled trajectories. Polynomial moments refer
to raw outputs under independent uniform inputs. None establishes arena strength.
"""

from __future__ import annotations

import itertools
import math
import random
from typing import Any

import numpy as np

from carnot.victris import energy_bot as eb

Json = dict[str, Any]
SEED = 9941


def valid(values: list[float]) -> bool:
    """Bounded finite scores make the conformal worst-case correction meaningful."""
    return all(0 <= v <= 1 for v in values)


def quantile(scores: list[float], alpha: float = 0.1) -> float:
    """An extra worst-case test point prevents small samples claiming certainty."""
    if not scores or not valid(scores) or not 0 < alpha < 1:
        raise ValueError("invalid_calibration")
    rank = math.ceil((len(scores) + 1) * (1 - alpha))
    return sorted([*scores, 1.0])[rank - 1]


class CLIFT:
    """Certify signed question lift within a domain using held-out disagreement.

    This fixed-bank split-conformal adaptation omits web scopes and ACI. A zero
    disagreement quantile certifies the surrogate question, not a semantic judge.
    """

    def __init__(self, calibration: list[Json]) -> None:
        if not calibration or any(
            not valid([r["answer"], r["judge"]]) or r["polarity"] not in (-1, 0, 1)
            for r in calibration
        ):
            raise ValueError("invalid_clift_calibration")
        self.weights: dict[str, float] = {}
        self.certificates: Json = {}
        for domain, question in sorted({(r["domain"], r["question"]) for r in calibration}):
            rows = [r for r in calibration if (r["domain"], r["question"]) == (domain, question)]
            polarity = rows[0]["polarity"]
            yes = [r["judge"] for r in rows if r["answer"] >= 0.5]
            no = [r["judge"] for r in rows if r["answer"] < 0.5]
            lift = math.fsum(yes) / len(yes) - math.fsum(no) / len(no) if yes and no else 0.0
            residuals = [
                abs((r["answer"] if polarity == 1 else 1 - r["answer"]) - r["judge"]) for r in rows
            ]
            radius = quantile(residuals)
            certified = len(rows) >= 32 and radius <= 0.25 and polarity * lift > 0
            weight = polarity * abs(lift) * (1 - radius) if certified else 0.0
            key = f"{domain}:{question}"
            self.weights[key] = weight
            self.certificates[key] = dict(
                n=len(rows), polarity=polarity, lift=lift, radius=radius, certified=certified
            )

    def verify(self, domain: str, answers: dict[str, float]) -> float:
        """Normalize signed YES evidence so multiple questions stay within [-1,1]."""
        if not valid(list(answers.values())):
            raise ValueError("invalid_clift_answers")
        weights = [self.weights.get(f"{domain}:{q}", 0.0) for q in answers]
        return math.fsum(w * a for w, a in zip(weights, answers.values(), strict=True)) / max(
            1.0, math.fsum(abs(w) for w in weights)
        )


def blend(baseline: float, trust: float) -> float:
    """Reliable verifier support can add reward without subtracting the baseline."""
    if not valid([baseline]) or not -1 <= trust <= 1:
        raise ValueError("invalid_reward")
    return baseline + (1 - baseline) * max(0.0, trust)


class CRCRouter:
    """Calibrate the nested loss I[score<=threshold]*loss with CRC's +1 correction.

    Deep search is the unclaimed fallback. The controlled quantity is unconditional
    cheap-acceptance loss under exchangeability, not risk conditional on selection.
    """

    def __init__(
        self,
        calibration: list[tuple[float, float]],
        alpha: float = 0.1,
        grid: tuple[float, ...] = (0.25, 0.5, 0.75),
    ) -> None:
        if (
            not calibration
            or not 0 < alpha < 1
            or not grid
            or tuple(sorted(set(grid))) != grid
            or not valid(list(grid))
            or any(not valid(list(r)) for r in calibration)
        ):
            raise ValueError("invalid_routing_calibration")
        self.bounds = [
            dict(
                threshold=t,
                corrected_risk=(math.fsum(loss for score, loss in calibration if score <= t) + 1)
                / (len(calibration) + 1),
            )
            for t in grid
        ]
        safe = [b["threshold"] for b in self.bounds if b["corrected_risk"] <= alpha]
        self.threshold = max(safe) if safe else None

    def route(self, score: float) -> str:
        """Refuse unsupported cheap decisions before spending on deep candidates."""
        if not valid([score]):
            raise ValueError("invalid_route_score")
        return "cheap" if self.threshold is not None and score <= self.threshold else "deep"


class Filtration:
    """Two-way cumulative filtering yields contiguous nested decisive-step sets.

    A step enters when both excluded prefix and suffix evidence are below q.
    Calibration labels are used only to fit q, keeping inference label-free.
    """

    def __init__(self, calibration: list[tuple[list[float], int]]) -> None:
        if not calibration or any(
            type(i) is not int or not 0 <= i < len(trace) for trace, i in calibration
        ):
            raise ValueError("invalid_attribution_calibration")
        self.threshold = quantile([self.scores(trace)[i] for trace, i in calibration])

    def scores(self, trace: list[float]) -> list[float]:
        """Positive mass makes left and right exclusions monotone along the trace."""
        if not trace or not valid(trace) or math.fsum(trace) <= 0:
            raise ValueError("invalid_attribution_trace")
        total = math.fsum(trace)
        return [
            max(math.fsum(trace[:i]), math.fsum(trace[i + 1 :])) / total for i in range(len(trace))
        ]

    def locate(self, trace: list[float], threshold: float | None = None) -> list[int]:
        """Return an empty set when evidence cannot support any particular step."""
        q = self.threshold if threshold is None else threshold
        if not valid([q]):
            raise ValueError("invalid_attribution_threshold")
        return [i for i, score in enumerate(self.scores(trace)) if score <= q + 1e-15]


class PolynomialKAN:
    """A squared-coordinate leaf sum feeds a fitted degree-two outer polynomial.

    A small exact least-squares fit needs no random optimizer. Binomial moment
    recursion integrates raw outputs under the disclosed uniform product law.
    """

    def __init__(self, calibration: list[tuple[list[float], float]]) -> None:
        if not calibration or any(len(x) != 2 or not valid([*x, y]) for x, y in calibration):
            raise ValueError("invalid_polynomial_calibration")
        design = np.asarray([self.basis(x) for x, _ in calibration])
        self.coefficients = np.linalg.lstsq(
            design, np.asarray([y for _, y in calibration]), rcond=None
        )[0].tolist()

    def basis(self, features: list[float]) -> list[float]:
        """Finite coordinate support avoids overflow and gives known leaf moments."""
        if len(features) != 2 or not valid(features):
            raise ValueError("invalid_polynomial_features")
        s = math.fsum(x * x for x in features) / 2
        return [1.0, s, s * s]

    def predict(self, features: list[float]) -> float:
        """Clip risk predictions; raw polynomial moments remain separately labelled."""
        return max(
            0.0,
            min(
                1.0,
                math.fsum(
                    c * b for c, b in zip(self.coefficients, self.basis(features), strict=True)
                ),
            ),
        )

    def update(self, features: list[float], reward: float) -> None:
        """A bounded gradient uses only feedback released after its prediction."""
        if not valid([reward]):
            raise ValueError("invalid_polynomial_reward")
        error = reward - self.predict(features)
        self.coefficients = [
            max(-1.0, min(1.0, c + 0.02 * error * b))
            for c, b in zip(self.coefficients, self.basis(features), strict=True)
        ]

    def moments(self) -> Json:
        """E[X^(2k)]=1/(2k+1) lets the binomial recursion avoid sampling error."""
        moments = [1.0] + [0.0] * 4
        for _ in range(2):
            moments = [
                math.fsum(
                    math.comb(k, j) * moments[k - j] / (2**j * (2 * j + 1)) for j in range(k + 1)
                )
                for k in range(5)
            ]
        mean = math.fsum(c * moments[i] for i, c in enumerate(self.coefficients))
        second = math.fsum(
            a * b * moments[i + j]
            for i, a in enumerate(self.coefficients)
            for j, b in enumerate(self.coefficients)
        )
        return dict(
            mean=mean,
            variance=max(0.0, second - mean * mean),
            degree=2,
            input_law="independent_uniform_0_1",
            scope="raw_unclipped_polynomial",
        )


class Policy:
    """Route legal search before deep scoring, then learn from released feedback.

    Questions are explicit tactical surrogate predicates. Synthetic calibration
    qualifies these mechanisms without substituting for an external game judge.
    """

    def __init__(self) -> None:
        records = [
            dict(domain=d, question=q, polarity=p, answer=a, judge=float(a if p == 1 else 1 - a))
            for d in ("open", "hazard")
            for q, p in [("safe", 1), ("hazard", -1)]
            for a in (0, 1)
            for _ in range(32)
        ]
        self.clift = CLIFT(records)
        self.router = CRCRouter([(i / 99, float(i > 45)) for i in range(100)])
        self.filtration = Filtration([([0.1, 0.8, 0.1], 1)] * 31)
        self.kan = PolynomialKAN(
            [([x, y], 0.1 + 0.6 * (x * x + y * y) / 2) for x in (0, 0.5, 1) for y in (0, 1)]
        )
        self.pending: Json | None = None
        self.last_utility = 0.0
        self.trace: list[Json] = []

    def decide(self, obs: Json, hello: Json) -> Json:
        """Only a cheap refusal triggers evaluation of the full legal candidate pool."""
        if self.pending is not None:
            raise ValueError("pending_feedback")
        clean = eb.sanitize_observation(obs)
        turns = eb.generate_candidate_turns(clean)
        domain = "hazard" if any(m.get("hazard", False) for m in clean.get("moves", [])) else "open"

        def evaluate(index: int) -> Json:
            """Energy and signed tactical answers jointly select within the routed pool."""
            features = eb.extract_candidate_features(clean, turns[index])
            energy = float(eb.score_candidate_energy(features, eb.default_energy_params()))
            hazard = 1 - float(features[8])
            inputs = [1 / (1 + math.exp(-max(-50.0, min(50.0, energy)))), hazard]
            trust = self.clift.verify(domain, {"safe": 1 - hazard, "hazard": hazard})
            return dict(
                index=index,
                energy=energy,
                inputs=inputs,
                risk=self.kan.predict(inputs),
                trust=trust,
                selection=-energy + trust,
            )

        first = evaluate(0)
        route = self.router.route(first["risk"])
        candidates = (
            [first] if route == "cheap" else [first, *(evaluate(i) for i in range(1, len(turns)))]
        )
        chosen = max(candidates, key=lambda c: (c["selection"], -c["index"]))
        self.last_utility = -chosen["energy"]
        self.pending = chosen
        self.trace.append(
            dict(
                route=route,
                candidates_scored=len(candidates),
                selected_index=chosen["index"],
                trust=chosen["trust"],
                risk=chosen["risk"],
                polynomial_coefficients=list(self.kan.coefficients),
            )
        )
        return dict(turns[chosen["index"]])

    def observe(self, value: float) -> None:
        """Release-only updates avoid leaking a result into its own prediction."""
        if self.pending is None or not valid([value]):
            raise ValueError("invalid_feedback")
        chosen = self.pending
        reward = blend(value, chosen["trust"])
        self.kan.update(chosen["inputs"], 1 - reward)
        self.trace[-1].update(
            released_feedback=value,
            blended_reward=reward,
            attribution=self.filtration.locate(
                [
                    max(0.01, (1 - chosen["trust"]) / 2),
                    max(0.01, chosen["risk"]),
                    max(0.01, 1 - value),
                ]
            ),
        )
        self.pending = None


def controller_checks() -> list[Json]:
    """Independent counterexamples keep integrated legal play from hiding broken guards."""
    policy = Policy()
    good = policy.clift.verify("open", {"safe": 1, "hazard": 0})
    bad = policy.clift.verify("open", {"safe": 0, "hazard": 1})
    safe, unsafe = CRCRouter([(0.1, 0.0)] * 64), CRCRouter([(0.1, 1.0)] * 64)
    indices = policy.filtration.locate([0.1, 0.8, 0.1])
    moments = policy.kan.moments()
    return [
        dict(
            unit_id="clift",
            passed=good > 0 > bad and blend(0.4, bad) == 0.4,
            evidence=policy.clift.certificates,
        ),
        dict(
            unit_id="crc_routing",
            passed=safe.route(0.1) == "cheap" and unsafe.route(0.1) == "deep",
            evidence=[safe.bounds, unsafe.bounds],
        ),
        dict(
            unit_id="filtration",
            passed=indices == [1],
            evidence=dict(indices=indices, threshold=policy.filtration.threshold),
        ),
        dict(
            unit_id="touckan",
            passed=abs(moments["mean"] - 0.3) < 1e-12 and moments["variance"] > 0,
            evidence=moments,
        ),
    ]


def logistic(value: float) -> float:
    """A stable logistic link turns fitted strength differences into match probabilities."""
    return 1 / (1 + math.exp(-max(-50.0, min(50.0, value))))


def conformal_elo(versions: list[str], utilities: list[list[float]]) -> Json:
    """Fit synthetic Bradley-Terry outcomes and predict independent future blocks.

    Generation indices never add utility. The intervals have marginal future
    synthetic-block coverage under IID sampling, not arena-strength coverage.
    """
    if (
        len(versions) != 40
        or len(set(versions)) != 40
        or len(utilities) != 40
        or any(not row or any(not math.isfinite(v) for v in row) for row in utilities)
    ):
        raise ValueError("invalid_elo_archive")
    print("[exp9941] phase=elo_before", flush=True)
    strengths = [math.fsum(row) / len(row) for row in utilities]
    rng = random.Random(SEED + 5000)
    pairs = list(itertools.combinations(range(40), 2))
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
    fitted = [0.0] * 40
    for _ in range(80):
        gradient = [0.0] * 40
        for (i, j), row in zip(pairs, matchups, strict=True):
            error = row["wins_a"] / 64 - logistic(fitted[i] - fitted[j])
            gradient[i] += error
            gradient[j] -= error
        fitted = [v + 0.1 * g / 39 for v, g in zip(fitted, gradient, strict=True)]
    cal_rng, eval_rng = random.Random(SEED + 6000), random.Random(SEED + 7000)
    calibration: list[Json] = []
    evaluation: list[Json] = []
    ratings: list[Json] = []
    for i, version in enumerate(versions):
        if (i + 1) % 5 == 0 or i == 39:
            print(f"[exp9941] generation={i + 1}/40", flush=True)
        opponents = [j for j in range(40) if j != i]
        actual = math.fsum(logistic((strengths[i] - strengths[j]) / 0.8) for j in opponents) / 39
        center = (
            64 * math.fsum(logistic(fitted[i] - fitted[j]) for j in opponents) / 39 + 0.5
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
    print("[exp9941] phase=elo_after", flush=True)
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
        calibration_n=40 * 31,
        evaluation_n=40 * 64,
        block_size=64,
        interval_assumption="IID future smoothed 64-match blocks; marginal per generation",
        passed=len(matchups) == 780 and all(math.isfinite(r["elo"]) for r in ratings),
    )
