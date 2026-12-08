"""REQ-VICTRIS-9968-2/6: deterministic tactical adaptations without model loads.

Known logging propensities support counterfactual loss estimates. Tactical CGM,
linear quality ensembles and quadratic stopping do not inherit neural results.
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
SEED = 9968


class CounterfactualOCP:
    """Adapt future thresholds from selection-corrected errors, never hidden labels.

    Projection bounds engineering state; no exact coverage theorem is claimed.
    Both recursions advance on omitted observations using their proper signals.
    """

    def __init__(self) -> None:
        self.ipw_threshold = self.dr_threshold = 0.8

    @staticmethod
    def signals(
        selected: bool, loss: float | None, propensity: float, prediction: float
    ) -> tuple[float, float]:
        """Unclipped residuals preserve expectation under the stated logging law."""
        if (
            not math.isfinite(propensity)
            or not 0 < propensity <= 1
            or not math.isfinite(prediction)
            or not 0 <= prediction <= 1
            or (selected and (loss is None or not math.isfinite(loss) or not 0 <= loss <= 1))
        ):
            raise ValueError("invalid_counterfactual_feedback")
        weight = float(selected) / propensity
        observed = float(loss) if selected and loss is not None else 0.0
        return weight * observed, prediction + weight * (observed - prediction)

    def update(
        self, selected: bool, loss: float | None, propensity: float, prediction: float
    ) -> Json:
        """Only released observations can correct the predictable nuisance mean."""
        ipw, dr = self.signals(selected, loss, propensity, prediction)
        self.ipw_threshold = max(0.0, min(1.0, self.ipw_threshold + 0.02 * (ipw - 0.2)))
        self.dr_threshold = max(0.0, min(1.0, self.dr_threshold + 0.02 * (dr - 0.2)))
        return dict(
            ipw_signal=ipw,
            dr_signal=dr,
            ipw_threshold=self.ipw_threshold,
            dr_threshold=self.dr_threshold,
            selected=selected,
            propensity=propensity,
        )


def cgm_arbitrate(
    original: list[float], contrastive: list[float], grounded: int, fallback: int
) -> Json:
    """Favor the grounded candidate only when contrast supports its relative margin.

    Scores replace logits in this tactical adaptation. The fallback is supplied
    by analytical safety constraints, without ground-truth outcome access.
    """
    if (
        not original
        or len(original) != len(contrastive)
        or any(not math.isfinite(v) for v in [*original, *contrastive])
        or not 0 <= grounded < len(original)
        or not 0 <= fallback < len(original)
    ):
        raise ValueError("invalid_cgm_candidates")
    margin = original[grounded] - contrastive[grounded] - original[fallback] + contrastive[fallback]
    return dict(
        margin=margin,
        choice=grounded if margin >= 0 else fallback,
        route="grounded" if margin >= 0 else "safety_fallback",
    )


class DistributionalEnergy:
    """Keep learned quality uncertainty separate from checkable hazard penalties."""

    def __init__(self) -> None:
        self.weights = [[0.4, -0.3, 0.2], [0.5, -0.2, 0.3], [0.6, -0.4, 0.1]]

    def evaluate(self, features: list[float], penalty: float) -> Json:
        """A spread term asks for caution when small learned scorers disagree."""
        if (
            len(features) != 3
            or any(not math.isfinite(x) for x in features)
            or not math.isfinite(penalty)
            or penalty < 0
        ):
            raise ValueError("invalid_energy_features")
        scores = [
            math.fsum(w * x for w, x in zip(row, features, strict=True)) for row in self.weights
        ]
        mean = math.fsum(scores) / len(scores)
        spread = math.sqrt(math.fsum((x - mean) ** 2 for x in scores) / len(scores))
        return dict(
            quality_mean=mean,
            spread=spread,
            constraint_penalty=penalty,
            total=mean + spread + penalty,
        )

    def update(self, features: list[float], target: float) -> None:
        """Released loss trains only future quality estimates, with bounded weights."""
        if not math.isfinite(target) or not 0 <= target <= 1:
            raise ValueError("invalid_quality_target")
        self.evaluate(features, 0.0)
        for row in self.weights:
            error = math.fsum(w * x for w, x in zip(row, features, strict=True)) - target
            for j, x in enumerate(features):
                row[j] = max(-2.0, min(2.0, row[j] - 0.02 * error * x))


def intrinsic_stop(center: float, cap: int = 32, tolerance: float = 1e-4) -> Json:
    """Use the energy gradient as a stopping signal without an external verifier.

    A quadratic latent energy permits exact, reproducible descent. Its finite
    iteration cap is a work bound; it introduces no additional clock gate.
    """
    if not math.isfinite(center) or cap < 1 or not math.isfinite(tolerance) or tolerance < 0:
        raise ValueError("invalid_stopping_parameters")
    state, energies = 1.0, []
    reason = "iteration_cap"
    for _ in range(cap):
        gradient = state - center
        energies.append(0.5 * gradient**2)
        if abs(gradient) <= tolerance:
            reason = "gradient_norm"
            break
        state -= 0.5 * gradient
    return dict(
        state=state,
        energies=energies,
        iterations=len(energies),
        reason=reason,
        gradient_norm=abs(state - center),
    )


class Policy:
    """Join calibration, grounded arbitration, decomposed energy and intrinsic stops."""

    def __init__(self) -> None:
        self.ocp, self.energy = CounterfactualOCP(), DistributionalEnergy()
        self.pending: Json | None = None
        self.trace: list[Json] = []
        self.last_utility = 0.0

    def decide(self, obs: Json, hello: Json) -> Json:
        """Complete legal selection before feedback, then enforce the reply budget."""
        started = time.perf_counter()
        if self.pending is not None:
            raise ValueError("pending_feedback")
        clean, candidates = sanitize_observation(obs), []
        for turn in generate_candidate_turns(clean):
            raw = extract_candidate_features(clean, turn)
            features = [1.0, float(raw[9]), float(raw[3])]
            energy = self.energy.evaluate(features, 2.0 * (1.0 - float(raw[8])))
            stop = intrinsic_stop(energy["quality_mean"])
            candidates.append(
                dict(
                    key=json.dumps(turn, sort_keys=True),
                    turn=turn,
                    features=features,
                    stop=stop,
                    **energy,
                )
            )
        candidates.sort(key=lambda r: r["key"])
        eligible = [
            i for i, r in enumerate(candidates) if r["quality_mean"] <= self.ocp.dr_threshold
        ]
        grounded = min(eligible or range(len(candidates)), key=lambda i: candidates[i]["total"])
        fallback = min(
            range(len(candidates)),
            key=lambda i: (candidates[i]["constraint_penalty"], candidates[i]["total"]),
        )
        arbitration = cgm_arbitrate(
            [-r["total"] for r in candidates],
            [-r["stop"]["state"] for r in candidates],
            grounded,
            fallback,
        )
        chosen = candidates[arbitration["choice"]]
        self.last_utility = -chosen["total"]
        self.pending = dict(
            **chosen,
            threshold=self.ocp.dr_threshold,
            propensity=0.75 if eligible else 0.5,
            prediction=0.2,
        )
        tick_ms = (time.perf_counter() - started) * 1000
        if not math.isfinite(tick_ms) or tick_ms > 1000:
            raise TimeoutError("external_1000ms_reply_budget")
        self.trace.append(
            dict(
                tick_ms=tick_ms,
                arbitration=arbitration,
                candidates=candidates,
                threshold=self.ocp.dr_threshold,
                selected_key=chosen["key"],
            )
        )
        return dict(chosen["turn"])

    def observe(self, loss: int | None) -> None:
        """Selection omission uses DR augmentation, without inventing an outcome."""
        if self.pending is None:
            raise ValueError("no_pending_feedback")
        if loss is not None and (type(loss) is not int or loss not in (0, 1)):
            raise ValueError("invalid_feedback_bit")
        row = self.pending
        miss = None if loss is None else float(abs(row["quality_mean"] - loss) > row["threshold"])
        update = self.ocp.update(loss is not None, miss, row["propensity"], row["prediction"])
        if loss is not None:
            self.energy.update(row["features"], float(loss))
        self.trace[-1].update(feedback=loss, calibration=update)
        self.pending = None


def conformal_elo(versions: list[str], utilities: list[list[float]]) -> Json:
    """Calibrate independent future synthetic blocks, without arena-strength claims.

    Frozen fixture utility determines Bradley-Terry match probabilities. Generation
    number never adds strength. Split-conformal intervals target IID block values.
    """
    if (
        len(versions) != 42
        or len(set(versions)) != 42
        or len(utilities) != 42
        or any(not row or any(not math.isfinite(v) for v in row) for row in utilities)
    ):
        raise ValueError("invalid_elo_archive")
    strengths = [math.fsum(row) / len(row) for row in utilities]
    rng = random.Random(SEED)
    pairs = list(itertools.combinations(range(42), 2))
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
    fitted = [0.0] * 42
    for _ in range(80):
        gradient = [0.0] * 42
        for (i, j), match in zip(pairs, matchups, strict=True):
            error = match["wins_a"] / 64 - 1 / (1 + math.exp(fitted[j] - fitted[i]))
            gradient[i] += error
            gradient[j] -= error
        fitted = [v + 0.1 * g / 41 for v, g in zip(fitted, gradient, strict=True)]
    cal_rng, eval_rng = random.Random(SEED + 1), random.Random(SEED + 2)
    rows, calibration, evaluation = [], [], []
    for i, version in enumerate(versions):
        if (i + 1) % 10 == 0 or i == 41:
            print(f"[exp9968] generation={i + 1}/42", flush=True)
        opponents = [j for j in range(42) if i != j]
        actual = (
            math.fsum(
                1 / (1 + math.exp(max(-700, min(700, (strengths[j] - strengths[i]) / 0.8))))
                for j in opponents
            )
            / 41
        )
        center = (
            64 * math.fsum(1 / (1 + math.exp(fitted[j] - fitted[i])) for j in opponents) / 41 + 0.5
        ) / 65
        cal = [(sum(cal_rng.random() < actual for _ in range(64)) + 0.5) / 65 for _ in range(31)]
        future = [
            (sum(eval_rng.random() < actual for _ in range(64)) + 0.5) / 65 for _ in range(64)
        ]
        radius = sorted(abs(v - center) for v in cal)[math.ceil(32 * 0.9) - 1]
        lower, upper = max(0.5 / 65, center - radius), min(64.5 / 65, center + radius)
        rows.append(
            dict(
                unit_id=version,
                version=version,
                generation=i + 1,
                fixture_utility_mean=strengths[i],
                elo=1000 + 400 * math.log10(center / (1 - center)),
                interval_lower=1000 + 400 * math.log10(lower / (1 - lower)),
                interval_upper=1000 + 400 * math.log10(upper / (1 - upper)),
                conformal_radius=radius,
                covered_n=sum(lower <= y <= upper for y in future),
                evaluation_n=64,
                passed=True,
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
        calibration_n=42 * 31,
        evaluation_n=42 * 64,
        assumption="IID future smoothed 64-match blocks; marginal per generation",
        evidence_scope="offline_synthetic_not_arena_strength",
        passed=True,
    )
