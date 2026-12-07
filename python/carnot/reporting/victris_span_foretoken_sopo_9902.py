"""REQ-VICTRIS-9902-2/6: finite span, stream, turn and spline adaptations.

These controllers qualify offline behavior. Their bounded score fixtures do
not measure factuality probabilities or external arena playing strength.
"""

from __future__ import annotations

import itertools
import math
import random
from typing import Any

from carnot.reporting import victris_cfc_citeguard_duet_9889 as v36
from carnot.victris import energy_bot as eb

Json = dict[str, Any]
SEED = 9902


def span_control(calibration: list[list[float]], spans: list[float], alpha: float) -> Json:
    """Calibrate whole-turn maxima so a localized spike cannot average away.

    Add-one ranks give marginal coverage for exchangeable whole turns. A rank
    beyond the finite reference uses the bounded maximum, rather than inventing
    calibration resolution. This is not a trained TokenHD detector.
    """
    if (
        not calibration
        or not v36.scores_valid(spans)
        or not 0 < alpha < 1
        or any(not v36.scores_valid(row) for row in calibration)
    ):
        raise ValueError("invalid_span_scores")
    maxima = sorted(max(row) for row in calibration)
    rank = math.ceil((len(maxima) + 1) * (1 - alpha))
    threshold = maxima[rank - 1] if rank <= len(maxima) else 1.0
    score = max(spans)
    return dict(
        score=score,
        mean=math.fsum(spans) / len(spans),
        threshold=threshold,
        passed=score <= threshold,
    )


class StreamRisk:
    """Spend a predictable summable score envelope and monitor released loss.

    The envelope bounds surrogate spending at every prefix, deterministically.
    The Hoeffding e-process is a supermartingale only when conditional mean
    observed loss is <= alpha; Ville's alarm remains latched after crossing.
    Neither property turns uncalibrated scores into real error probabilities.
    """

    def __init__(self, alpha: float = 0.2, delta: float = 0.05) -> None:
        if not 0 < alpha < 1 or not 0 < delta < 1:
            raise ValueError("invalid_stream_parameters")
        self.alpha, self.delta = alpha, delta
        self.tick, self.spent, self.log_e = 0, 0.0, 0.0
        self.tripped = False
        self.trace: list[Json] = []

    def release(self, risk: float) -> bool:
        """Make admission predictable; rejected actions consume no score budget."""
        if not 0 <= risk <= 1:
            raise ValueError("invalid_stream_risk")
        self.tick += 1
        allowance = self.alpha / (self.tick * (self.tick + 1))
        accepted = not self.tripped and risk <= allowance
        self.spent += risk if accepted else 0.0
        self.trace.append(
            dict(
                tick=self.tick,
                risk=risk,
                allowance=allowance,
                spent=self.spent,
                accepted=accepted,
                tripped=self.tripped,
            )
        )
        return accepted

    def observe(self, loss: float) -> None:
        """Use a fixed unit bet before seeing bounded feedback; never untrip."""
        if not 0 <= loss <= 1:
            raise ValueError("invalid_stream_loss")
        self.log_e += loss - self.alpha - 1 / 8
        self.tripped = self.tripped or self.log_e >= math.log(1 / self.delta)


def turn_advantages(trajectories: list[list[float]]) -> list[float]:
    """Average each trajectory, discount its turn count, then normalize.

    Token length never multiplies reward. Scaling centered rewards before the
    group RMS prevents long dialogues from receiving more update mass merely
    because they contain more turns. No teacher or language model is invoked.
    """
    if not trajectories or any(not v36.scores_valid(row) for row in trajectories):
        raise ValueError("invalid_turn_rewards")
    means = [math.fsum(row) / len(row) for row in trajectories]
    center = math.fsum(means) / len(means)
    scaled = [(r - center) / len(turns) for r, turns in zip(means, trajectories, strict=True)]
    rms = math.sqrt(math.fsum(x * x for x in scaled) / len(scaled))
    return [x / rms if rms else 0.0 for x in scaled]


class SplineGuard:
    """Protect old anchors while adapting a compact piecewise-linear head.

    Triangular spline bases have local support. Coefficients supporting the
    retained [0, .5] domain are frozen; remaining updates receive importance
    regularization. This guarantees head-anchor retention, not full-policy
    competence on arbitrary opponent distributions.
    """

    def __init__(self) -> None:
        self.weights = [0.0] * 5
        self.importance = [100.0, 100.0, 100.0, 1.0, 0.0]

    def basis(self, value: float) -> list[float]:
        """Reject extrapolation so compact support and retention stay explicit."""
        if not 0 <= value <= 1:
            raise ValueError("invalid_spline_input")
        return [max(0.0, 1 - abs(value - i / 4) * 4) for i in range(5)]

    def score(self, value: float) -> float:
        """Only nearby coefficients contribute to an opponent-domain score."""
        return float(v36.dot(self.weights, self.basis(value)))

    def update(self, value: float, reward: float) -> None:
        """Keep old coefficients fixed and damp free coefficients by importance."""
        if not -1 <= reward <= 1:
            raise ValueError("invalid_spline_update")
        for i, basis in enumerate(self.basis(value)):
            if i > 2:
                self.weights[i] += 0.05 * reward * basis / (1 + self.importance[i])


class Policy:
    """Combine legal sub-move controls with released-feedback adaptation."""

    def __init__(self) -> None:
        self.base, self.stream, self.head = v36.Policy(), StreamRisk(), SplineGuard()
        self.calibration = [[0.55, 0.65, 0.75]] * 39
        self.pending: float | None = None
        self.last_utility = 0.0
        self.trace: list[Json] = []

    def decide(self, obs: Json, hello: Json) -> Json:
        """Assess each legal action's components, then release one decision."""
        if self.pending is not None:
            raise ValueError("pending_feedback")
        fallback = self.base.decide(obs, hello)
        clean = eb.sanitize_observation(obs)
        turns = eb.generate_candidate_turns(clean)
        candidates: list[Json] = []
        for index, turn in enumerate(turns):
            parts = [{key: value} for key, value in turn.items()] or [{}]
            energies = [
                float(
                    eb.score_candidate_energy(
                        eb.extract_candidate_features(clean, p), eb.default_energy_params()
                    )
                )
                for p in parts
            ]
            spans = [1 - v36.logistic(e) for e in energies]
            control = span_control(self.calibration, spans, 0.1)
            energy = float(
                eb.score_candidate_energy(
                    eb.extract_candidate_features(clean, turn), eb.default_energy_params()
                )
            )
            candidates.append(
                dict(
                    index=index,
                    energy=energy,
                    spans=spans,
                    **control,
                    selection=-energy + self.head.score(index / max(1, len(turns) - 1)),
                )
            )
        allowed = [c for c in candidates if c["passed"]]
        chosen = (
            max(allowed, key=lambda c: (c["selection"], -c["index"]))
            if allowed
            else candidates[turns.index(fallback)]
        )
        released = self.stream.release(chosen["score"])
        if not released:
            chosen = candidates[turns.index(fallback)]
        self.last_utility = -chosen["energy"]
        self.pending = v36.logistic(chosen["energy"])
        self.trace.append(
            dict(
                **chosen,
                stream_released=released,
                stream=dict(self.stream.trace[-1]),
                fallback=not released,
            )
        )
        return dict(turns[chosen["index"]])

    def observe(self, value: float) -> None:
        """Update the localized head only after the selected turn has feedback."""
        if self.pending is None or not 0 <= value <= 1:
            raise ValueError("invalid_feedback")
        advantage = turn_advantages([[value], [self.pending, self.pending]])[0]
        self.head.update(0.9, max(-1.0, min(1.0, advantage)))
        if self.trace[-1]["stream_released"]:
            self.stream.observe(1 - value)
        self.trace[-1]["turn_advantage"] = advantage
        self.trace[-1]["anchor_residual"] = max(abs(self.head.score(x)) for x in [0, 0.25, 0.5])
        self.base.observe(value)
        self.pending = None


def controller_checks() -> list[Json]:
    """Use explicit counterexamples so a quiet policy trace cannot certify a guard."""
    span = span_control([[0.2, 0.3]] * 39, [0.05, 0.95, 0.05], 0.1)
    stream, head = StreamRisk(), SplineGuard()
    accepted = [stream.release(x) for x in [0.05, 0.9, 0, 0.001]]
    before = [head.score(x) for x in [0, 0.25, 0.5]]
    head.update(0.9, 0.4)
    advantages = turn_advantages([[1], [1, 1, 1], [0]])
    return [
        dict(
            unit_id="span_spike",
            passed=not span["passed"] and span["score"] > span["mean"],
            **{"evidence": span},
        ),
        dict(
            unit_id="stream_prefix",
            passed=accepted == [True, False, True, True]
            and all(r["spent"] <= stream.alpha for r in stream.trace),
            evidence=stream.trace,
        ),
        dict(
            unit_id="turn_scaling",
            passed=advantages[0] > advantages[1] > 0 > advantages[2],
            evidence=advantages,
        ),
        dict(
            unit_id="spline_retention",
            passed=before == [head.score(x) for x in [0, 0.25, 0.5]] and head.score(0.9) > 0,
            evidence=head.weights,
        ),
    ]


def conformal_elo(versions: list[str], utilities: list[list[float]]) -> Json:
    """Fit synthetic Bradley-Terry outcomes and predict independent future blocks.

    Generation indices never add utility. The intervals have marginal future
    synthetic-block coverage under IID sampling, not arena-strength coverage.
    """
    if (
        len(versions) != 37
        or len(set(versions)) != 37
        or len(utilities) != 37
        or any(not row or any(not math.isfinite(v) for v in row) for row in utilities)
    ):
        raise ValueError("invalid_elo_archive")
    print("[exp9902] phase=elo_before", flush=True)
    strengths = [math.fsum(row) / len(row) for row in utilities]
    rng = random.Random(SEED + 5000)
    pairs = list(itertools.combinations(range(37), 2))
    matchups: list[Json] = [
        dict(
            player_a=versions[i],
            player_b=versions[j],
            wins_a=sum(
                rng.random() < v36.logistic((strengths[i] - strengths[j]) / 0.8) for _ in range(64)
            ),
            n=64,
        )
        for i, j in pairs
    ]
    fitted = [0.0] * 37
    for _ in range(80):
        gradient = [0.0] * 37
        for (i, j), row in zip(pairs, matchups, strict=True):
            error = row["wins_a"] / 64 - v36.logistic(fitted[i] - fitted[j])
            gradient[i] += error
            gradient[j] -= error
        fitted = [v + 0.1 * g / 36 for v, g in zip(fitted, gradient, strict=True)]
    cal_rng, eval_rng = random.Random(SEED + 6000), random.Random(SEED + 7000)
    calibration: list[Json] = []
    evaluation: list[Json] = []
    ratings: list[Json] = []
    for i, version in enumerate(versions):
        if (i + 1) % 5 == 0 or i == 36:
            print(f"[exp9902] generation={i + 1}/37", flush=True)
        opponents = [j for j in range(37) if j != i]
        actual = (
            math.fsum(v36.logistic((strengths[i] - strengths[j]) / 0.8) for j in opponents) / 36
        )
        center = (
            64 * math.fsum(v36.logistic(fitted[i] - fitted[j]) for j in opponents) / 36 + 0.5
        ) / 65
        cal = [(sum(cal_rng.random() < actual for _ in range(64)) + 0.5) / 65 for _ in range(31)]
        test = [(sum(eval_rng.random() < actual for _ in range(64)) + 0.5) / 65 for _ in range(64)]
        radius = v36.v35.quantile([abs(y - center) for y in cal], 0.1)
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
    print("[exp9902] phase=elo_after", flush=True)
    return dict(
        evidence_scope="offline_synthetic_elo_not_arena_strength",
        ratings=ratings,
        matchups=matchups,
        calibration_traces=calibration,
        evaluation_traces=evaluation,
        calibration_seed=SEED + 6000,
        evaluation_seed=SEED + 7000,
        calibration_n=37 * 31,
        evaluation_n=37 * 64,
        block_size=64,
        interval_assumption="IID future smoothed 64-match blocks; marginal per generation",
        passed=len(matchups) == 666 and all(math.isfinite(r["elo"]) for r in ratings),
    )
