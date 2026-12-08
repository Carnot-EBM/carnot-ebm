"""REQ-VICTRIS-9953-2/7: bounded offline adaptations, without arena guarantees.

Separated quantile thresholds enforce nested sets, not nominal coverage on every
adaptive stream. Channel correction assumes known independent binary flips.
Action permutations stand in for paraphrases; DCF learns tactical graph gates.
"""

from __future__ import annotations

import copy
import itertools
import json
import math
import random
from typing import Any

from carnot.victris import energy_bot as eb
from carnot.victris.victris_clift_crc_routing_9941 import logistic as logistic
from carnot.victris.victris_clift_crc_routing_9941 import quantile, valid

Json = dict[str, Any]
SEED = 9953
ALPHAS = (0.10, 0.20, 0.40)


class MonotoneOCP:
    """Project online pinball-loss steps onto separated decreasing thresholds.

    Equal-weight isotonic regression pools crossing neighbors. A fixed 0.01 gap
    ensures threshold order, while finite prediction sets may still be equal.
    """

    def __init__(self) -> None:
        self.thresholds = [0.9, 0.8, 0.6]

    def project(self, values: list[float]) -> list[float]:
        """Shift out the gap before pooling so projection cannot create crossings."""
        if len(values) != 3 or any(not math.isfinite(v) for v in values):
            raise ValueError("invalid_thresholds")
        blocks: list[tuple[float, int]] = []
        for i, v in enumerate(values):
            blocks.append((v + i * 0.01, 1))
            while len(blocks) > 1 and blocks[-2][0] < blocks[-1][0]:
                right, rn = blocks.pop()
                left, ln = blocks.pop()
                blocks.append(((left * ln + right * rn) / (ln + rn), ln + rn))
        expanded = [max(0.02, min(1.0, v)) for v, n in blocks for _ in range(n)]
        return [v - i * 0.01 for i, v in enumerate(expanded)]

    def sets(self, scores: list[float]) -> list[list[int]]:
        """A common score gives inclusion across alpha without looking at labels."""
        if not valid(scores):
            raise ValueError("invalid_scores")
        return [[i for i, s in enumerate(scores) if s <= q] for q in self.thresholds]

    def update(self, misses: list[float]) -> None:
        """Unclipped channel estimates preserve their conditional expectation."""
        if len(misses) != 3 or any(not math.isfinite(v) for v in misses):
            raise ValueError("invalid_misses")
        self.thresholds = self.project(
            [q + 0.05 * (m - a) for q, m, a in zip(self.thresholds, misses, ALPHAS, strict=True)]
        )


class FeedbackGuard:
    """Quarantine unknown feedback; invert a disclosed independent flip channel.

    p01 is P(observed=1|true=0), p10 is P(observed=0|true=1). This does not
    detect arbitrary adversarial lies presented as trusted channel observations.
    """

    def __init__(self, p01: float = 0.1, p10: float = 0.2) -> None:
        if not valid([p01, p10]) or p01 + p10 >= 1:
            raise ValueError("invalid_channel")
        self.p01, self.p10 = p01, p10
        self.accepted = self.rejected = 0

    def filter(self, bit: int | None, trusted: bool = True) -> float | None:
        """Missing or unauthenticated bits must not modify a learner."""
        if bit is None or not trusted:
            self.rejected += 1
            return None
        if type(bit) is not int or bit not in (0, 1):
            raise ValueError("invalid_feedback_bit")
        self.accepted += 1
        return (bit - self.p01) / (1 - self.p01 - self.p10)


def stability(variants: list[dict[str, float]]) -> Json:
    """Align actions by identity so harmless list order cannot hide score drift."""
    if (
        not variants
        or not variants[0]
        or any(r.keys() != variants[0].keys() or not valid(list(r.values())) for r in variants)
    ):
        raise ValueError("unaligned_variants")
    drift = max(max(r[k] for r in variants) - min(r[k] for r in variants) for k in variants[0])
    return dict(stable=drift <= 1e-12, max_score_drift=drift, variant_count=len(variants))


class DCF:
    """Learn a tactical threshold through coherent sigmoid-product gates.

    Each unique ancestor contributes once. Hard deployment requires the entire
    ancestor closure; these tactical labels do not establish semantic factuality.
    """

    def __init__(self) -> None:
        self.threshold = 0.5

    def closures(self, risks: list[float], parents: list[list[int]]) -> list[list[int]]:
        """Topological parent indices reject cycles before differentiable scoring."""
        if (
            not risks
            or len(risks) != len(parents)
            or not valid(risks)
            or any(
                type(j) is not int or not 0 <= j < i for i, row in enumerate(parents) for j in row
            )
        ):
            raise ValueError("invalid_claim_graph")
        ancestors: list[list[int]] = []
        for i, row in enumerate(parents):
            ancestors.append(sorted({i, *(k for j in row for k in ancestors[j])}))
        return ancestors

    def soft(self, risks: list[float], parents: list[list[int]]) -> tuple[list[float], list[float]]:
        """The analytic derivative lets release-only feedback adapt the threshold."""
        closures = self.closures(risks, parents)
        gates = [logistic((self.threshold - r) / 0.1) for r in risks]
        soft = [math.prod(gates[j] for j in row) for row in closures]
        derivatives = [
            s * math.fsum((1 - gates[j]) / 0.1 for j in row)
            for s, row in zip(soft, closures, strict=True)
        ]
        return soft, derivatives

    def hard(self, risks: list[float], parents: list[list[int]]) -> list[int]:
        """A child cannot bypass a rejected parent at deployment."""
        return [
            i
            for i, row in enumerate(self.closures(risks, parents))
            if all(risks[j] <= self.threshold for j in row)
        ]

    def update(self, risks: list[float], parents: list[list[int]], labels: list[float]) -> None:
        """Bounded Brier-loss descent changes only the next decision's threshold."""
        if len(labels) != len(risks) or any(not math.isfinite(y) for y in labels):
            raise ValueError("invalid_claim_labels")
        soft, gradient = self.soft(risks, parents)
        step = math.fsum(2 * (s - y) * g for s, y, g in zip(soft, labels, gradient, strict=True))
        self.threshold = max(0.0, min(1.0, self.threshold - 0.01 * step / len(risks)))


class Policy:
    """Select legal actions through nested score sets and coherent tactical gates."""

    def __init__(self) -> None:
        self.ocp, self.guard, self.dcf = MonotoneOCP(), FeedbackGuard(), DCF()
        self.pending: Json | None = None
        self.last_utility = 0.0
        self.trace: list[Json] = []

    def candidates(self, obs: Json) -> list[Json]:
        """Canonical action identities keep scores and ties independent of order."""
        clean = eb.sanitize_observation(obs)
        rows = []
        for turn in eb.generate_candidate_turns(clean):
            features = eb.extract_candidate_features(clean, turn)
            energy = float(eb.score_candidate_energy(features, eb.default_energy_params()))
            risk = logistic(energy)
            rows.append(
                dict(
                    key=json.dumps(turn, sort_keys=True),
                    turn=turn,
                    energy=energy,
                    risk=risk,
                    risks=[1 - float(features[8]), risk],
                )
            )
        return sorted(rows, key=lambda r: r["key"])

    def decide(self, obs: Json, hello: Json) -> Json:
        """Prediction and symmetry diagnostics finish before any feedback is released."""
        if self.pending is not None:
            raise ValueError("pending_feedback")
        candidates = self.candidates(obs)
        changed = copy.deepcopy(obs)
        for key in ("moves", "enemies"):
            changed[key] = list(reversed(changed.get(key, [])))
        changed["shout"] = "ignored equivalent untrusted text"
        variants = [candidates, self.candidates(changed)]
        diagnostic = stability([{r["key"]: r["risk"] for r in rows} for rows in variants])
        sets = self.ocp.sets([r["risk"] for r in candidates])
        eligible = [
            candidates[i] for i in sets[1] if 1 in self.dcf.hard(candidates[i]["risks"], [[], [0]])
        ]
        chosen = min(eligible or candidates, key=lambda r: (r["energy"], r["key"]))
        self.last_utility = -chosen["energy"]
        self.pending = chosen
        self.trace.append(
            dict(
                thresholds=self.ocp.thresholds[:],
                set_sizes=list(map(len, sets)),
                dcf_threshold=self.dcf.threshold,
                symmetry=diagnostic,
                selected_key=chosen["key"],
                fallback=not bool(eligible),
            )
        )
        return dict(chosen["turn"])

    def observe(self, bit: int | None, trusted: bool = True) -> None:
        """Correct the released loss bit before updating future residual thresholds."""
        if self.pending is None:
            raise ValueError("no_pending_feedback")
        corrected = self.guard.filter(bit, trusted)
        if corrected is not None:
            risk = self.pending["risk"]
            misses = [
                (1 - corrected) * float(risk > q) + corrected * float(1 - risk > q)
                for q in self.ocp.thresholds
            ]
            self.ocp.update(misses)
            self.dcf.update(
                self.pending["risks"], [[], [0]], [1 - self.pending["risks"][0], 1 - corrected]
            )
        self.trace[-1].update(
            released_bit=bit,
            trusted=trusted,
            corrected_loss=corrected,
            next_thresholds=self.ocp.thresholds[:],
            next_dcf_threshold=self.dcf.threshold,
        )
        self.pending = None


def controller_checks() -> list[Json]:
    """Independent controls exercise mechanisms beyond the legal-action fixtures."""
    print("[exp9953] phase=controllers_before", flush=True)
    ocp, guard, dcf = MonotoneOCP(), FeedbackGuard(), DCF()
    rng = random.Random(SEED)
    history: list[Json] = []
    for i in range(256):
        score = rng.random() * (0.5 if i < 128 else 1.0)
        before = ocp.thresholds[:]
        true = [int(score > q) for q in before]
        observed = [1 - b if rng.random() < (0.2 if b else 0.1) else b for b in true]
        corrected = [guard.filter(b) for b in observed]
        ocp.update([float(v) for v in corrected if v is not None])
        history.append(
            dict(
                index=i,
                score=score,
                thresholds=before,
                true_misses=true,
                observed_misses=observed,
                corrected_misses=corrected,
                next_thresholds=ocp.thresholds[:],
            )
        )
    quarantine = guard.filter(None) is None and guard.filter(1, trusted=False) is None
    stable = stability([{"move": 0.1, "idle": 0.4}, {"idle": 0.4, "move": 0.1}])
    unstable = stability([{"move": 0.1}, {"move": 0.3}])
    before_dcf = dcf.threshold
    dcf.update([0.8, 0.1], [[], [0]], [0, 0])
    print("[exp9953] phase=controllers_after", flush=True)
    return [
        dict(
            unit_id="monotone_multialpha_ocp",
            passed=all(
                r["next_thresholds"][0] > r["next_thresholds"][1] > r["next_thresholds"][2]
                for r in history
            ),
            evidence=dict(
                alphas=ALPHAS,
                trace=history,
                miscoverage_counts=[sum(r["true_misses"][j] for r in history) for j in range(3)],
                assumption="empirical diagnostics; projected adaptation has no transferred coverage theorem",
            ),
        ),
        dict(
            unit_id="corrupted_feedback_ocp",
            passed=quarantine,
            evidence=dict(
                p01=guard.p01,
                p10=guard.p10,
                accepted=guard.accepted,
                rejected=guard.rejected,
                estimator="(observed-p01)/(1-p01-p10)",
                assumption="known independent asymmetric binary channel; unknown feedback quarantined",
            ),
        ),
        dict(
            unit_id="paraphrase_stability",
            passed=stable["stable"] and not unstable["stable"],
            evidence=dict(
                stable_control=stable,
                unstable_control=unstable,
                scope="candidate permutations and untrusted text; no language model",
            ),
        ),
        dict(
            unit_id="dcf_threshold",
            passed=dcf.threshold < before_dcf and not dcf.hard([0.8, 0.1], [[], [0]]),
            evidence=dict(
                initial_threshold=before_dcf,
                adapted_threshold=dcf.threshold,
                scope="coherent sigmoid products and tactical Brier gradient; no factuality guarantee",
            ),
        ),
    ]


def conformal_elo(versions: list[str], utilities: list[list[float]]) -> Json:
    """Fit synthetic Bradley-Terry outcomes and predict independent future blocks.

    Generation indices never add utility. The intervals have marginal future
    synthetic-block coverage under IID sampling, not arena-strength coverage.
    """
    if (
        len(versions) != 41
        or len(set(versions)) != 41
        or len(utilities) != 41
        or any(not row or any(not math.isfinite(v) for v in row) for row in utilities)
    ):
        raise ValueError("invalid_elo_archive")
    print("[exp9953] phase=elo_before", flush=True)
    strengths = [math.fsum(row) / len(row) for row in utilities]
    rng = random.Random(SEED + 5000)
    pairs = list(itertools.combinations(range(41), 2))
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
    fitted = [0.0] * 41
    for _ in range(80):
        gradient = [0.0] * 41
        for (i, j), row in zip(pairs, matchups, strict=True):
            error = row["wins_a"] / 64 - logistic(fitted[i] - fitted[j])
            gradient[i] += error
            gradient[j] -= error
        fitted = [v + 0.1 * g / 40 for v, g in zip(fitted, gradient, strict=True)]
    cal_rng, eval_rng = random.Random(SEED + 6000), random.Random(SEED + 7000)
    calibration: list[Json] = []
    evaluation: list[Json] = []
    ratings: list[Json] = []
    for i, version in enumerate(versions):
        if (i + 1) % 5 == 0 or i == 40:
            print(f"[exp9953] generation={i + 1}/41", flush=True)
        opponents = [j for j in range(41) if j != i]
        actual = math.fsum(logistic((strengths[i] - strengths[j]) / 0.8) for j in opponents) / 40
        center = (
            64 * math.fsum(logistic(fitted[i] - fitted[j]) for j in opponents) / 40 + 0.5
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
    print("[exp9953] phase=elo_after", flush=True)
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
        calibration_n=41 * 31,
        evaluation_n=41 * 64,
        block_size=64,
        interval_assumption="IID future smoothed 64-match blocks; marginal per generation",
        passed=len(matchups) == 820 and all(math.isfinite(r["elo"]) for r in ratings),
    )
