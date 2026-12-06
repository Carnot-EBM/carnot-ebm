"""REQ-VICTRIS-9863: finite offline adaptations; no neural or arena strength claim.

CA-OCRC follows Algorithm 1 and the IPW update in arXiv:2611.17059.
BayesianPRM uses the finite belief optima in arXiv:2610.23223, not a neural
belief network. The shield implements the supplied online abstention reduction.
"""

from __future__ import annotations

import itertools
import math
import random
from typing import Any

from carnot.victris import eclosure_caea_crt_9850 as v33
from carnot.victris import energy_bot as eb

Json = dict[str, Any]
SEED = 833863


class CAOCRC:
    """Track proxy lifetimes with bounded capacity and delayed risk feedback.

    The declared delivery probability accounts for independent feedback loss.
    Capacity saturation is recorded separately, as in the paper's risk bound;
    IPW is not an unbiased correction for arbitrary outcome-dependent drops.
    The radius is unprojected so the online update remains auditable.
    """

    def __init__(
        self,
        capacity: int = 3,
        survival: tuple[float, ...] = (0.8, 0.6, 0.4),
        target: float = 0.2,
        eta: float = 0.05,
        delivery_probability: float = 0.8,
        seed: int = SEED,
    ) -> None:
        if (
            capacity < 1
            or not survival
            or any(not 0 < p <= 1 for p in survival)
            or any(a < b for a, b in zip(survival, survival[1:]))
            or not 0 < target < 1
            or not 0 < eta < math.inf
            or not 0 < delivery_probability <= 1
        ):
            raise ValueError("invalid_caocrc_parameters")
        self.capacity, self.survival = capacity, survival
        self.target, self.eta = target, eta
        self.delivery_probability = delivery_probability
        self.rng = random.Random(seed)
        self.clock, self.radius = -1, 0.5
        self.pending: dict[int, int] = {}
        self.expired, self.saturated, self.rejected, self.updates = 0, 0, 0, 0

    def survival_at(self, delay: int) -> float:
        """Return the probability that a sampled proxy lifetime covers a delay."""
        if delay < 0:
            raise ValueError("invalid_delay")
        return self.survival[delay] if delay < len(self.survival) else 0.0

    def advance(self) -> int:
        """Expire old tracking before sampling admission, without seeing any loss."""
        self.clock += 1
        expired = [token for token, expiry in self.pending.items() if expiry < self.clock]
        for token in expired:
            del self.pending[token]
        self.expired += len(expired)
        uniform = self.rng.random()
        lifetime = sum(uniform < p for p in self.survival) - 1
        if lifetime >= 0:
            if len(self.pending) < self.capacity:
                self.pending[self.clock] = self.clock + lifetime
            else:
                self.saturated += 1
        return self.clock

    def receive(self, token: int, loss: float) -> bool:
        """Only a still-tracked token can apply one inverse-probability update."""
        if not 0 <= loss <= 1:
            raise ValueError("invalid_loss")
        if token not in self.pending:
            self.rejected += 1
            return False
        del self.pending[token]
        probability = self.delivery_probability * self.survival_at(self.clock - token)
        self.radius += self.eta * (loss - self.target) / probability
        self.updates += 1
        return True


class BayesianPRM:
    """Separate reliability learning from inference-time pessimistic calibration."""

    def __init__(self, size: int = 3, beta: float = 1.0) -> None:
        if size < 1 or not 0 < beta < math.inf:
            raise ValueError("invalid_belief_parameters")
        self.log_belief = [-math.log(size)] * size
        self.beta = beta

    def update(self, predictions: list[float], successes: int, trials: int) -> None:
        """Use the exact tempered binomial posterior, with numerical endpoint guards."""
        if (
            len(predictions) != len(self.log_belief)
            or any(not 0 <= p <= 1 for p in predictions)
            or not 0 <= successes <= trials
            or trials < 1
        ):
            raise ValueError("invalid_supervision")
        logits = []
        for prior, p in zip(self.log_belief, predictions, strict=True):
            p = min(1 - 1e-12, max(1e-12, p))
            likelihood = successes * math.log(p) + (trials - successes) * math.log1p(-p)
            logits.append(prior + likelihood / self.beta)
        peak = max(logits)
        normalizer = peak + math.log(math.fsum(math.exp(x - peak) for x in logits))
        self.log_belief = [x - normalizer for x in logits]

    def weights(self, rewards: list[float], conservatism: float) -> list[float]:
        """Tilt toward lower rewards without feeding policy shift into reliability."""
        if (
            len(rewards) != len(self.log_belief)
            or any(not 0 <= p <= 1 for p in rewards)
            or not 0 <= conservatism < math.inf
        ):
            raise ValueError("invalid_reward_hypotheses")
        logits = [p - conservatism * r for p, r in zip(self.log_belief, rewards, strict=True)]
        peak = max(logits)
        mass = [math.exp(x - peak) for x in logits]
        return [x / math.fsum(mass) for x in mass]

    def estimate(self, rewards: list[float], conservatism: float) -> Json:
        """Report model disagreement separately from conservative policy correction."""
        raw = self.weights(rewards, 0.0)
        tilted = self.weights(rewards, conservatism)
        mean = math.fsum(p * r for p, r in zip(raw, rewards, strict=True))
        return dict(
            raw_mean=mean,
            mean=math.fsum(p * r for p, r in zip(tilted, rewards, strict=True)),
            epistemic_variance=math.fsum(
                p * (r - mean) ** 2 for p, r in zip(raw, rewards, strict=True)
            ),
            weights=tilted,
        )


class OnlineConformalShield:
    """Reduce pre-execution shielding to online abstention on a bounded score.

    With immediate full feedback the update telescopes exactly. Under delayed
    feedback we claim adaptation only. A legal fallback is not a certified
    zero-risk arena action; the measured loss is unsafe acceptance of the proposal.
    """

    def __init__(self, target: float = 0.2, eta: float = 0.1) -> None:
        if not 0 < target < 1 or not 0 < eta < math.inf:
            raise ValueError("invalid_shield_parameters")
        self.target, self.eta, self.cutoff = target, eta, 0.5
        self.pending: bool | None = None

    def decide(self, score: float, exogenous: float = 0.0, endogenous: float = 0.0) -> bool:
        """Freeze an execution decision before any current outcome is available."""
        if (
            self.pending is not None
            or not 0 <= score <= 1
            or not math.isfinite(exogenous + endogenous)
        ):
            raise ValueError("invalid_shield_decision")
        adjusted = min(1.0, score + abs(exogenous) + abs(endogenous))
        self.pending = adjusted <= self.cutoff
        return self.pending

    def observe(self, unsafe: int) -> None:
        """Charge unsafe accepted proposals; abstentions still accrue target credit."""
        if self.pending is None or unsafe not in (0, 1):
            raise ValueError("invalid_shield_feedback")
        self.cutoff -= self.eta * (int(self.pending) * unsafe - self.target)
        self.pending = None


class Policy:
    """Score legal turns with finite reward hypotheses and shield the proposal."""

    def __init__(self) -> None:
        self.base = v33.Policy()
        self.risk = CAOCRC()
        self.belief = BayesianPRM()
        self.shield = OnlineConformalShield()
        self.last_token = -1
        self.last_predictions = [0.5] * 3
        self.last_utility = 0.0
        self.routes: list[str] = []

    def decide(self, obs: Json, hello: Json) -> Json:
        """Retain a legal energy fallback whenever the learned proposal abstains."""
        self.base.decide(obs, hello)
        clean = eb.sanitize_observation(obs)
        turns = eb.generate_candidate_turns(clean)
        energies = [
            float(
                eb.score_candidate_energy(
                    eb.extract_candidate_features(clean, t), eb.default_energy_params()
                )
            )
            for t in turns
        ]
        predictions = []
        estimates = []
        for energy in energies:
            reward = 1 / (1 + math.exp(max(-50, min(50, energy))))
            hypotheses = [0.7 * reward, reward, min(1.0, reward + 0.15)]
            predictions.append(hypotheses)
            estimates.append(self.belief.estimate(hypotheses, 3.0))
        proposal = max(range(len(turns)), key=lambda j: estimates[j]["mean"])
        fallback = min(range(len(turns)), key=lambda j: energies[j])
        accepted = self.shield.decide(
            1 - estimates[proposal]["mean"],
            exogenous=max(0.0, self.risk.radius - 0.5),
            endogenous=estimates[proposal]["raw_mean"] - estimates[proposal]["mean"],
        )
        chosen = proposal if accepted else fallback
        self.routes.append("shield_accepted" if accepted else "legal_fallback")
        self.last_token = self.risk.advance()
        self.last_predictions = predictions[chosen]
        self.last_utility = -energies[chosen]
        return dict(turns[chosen])

    def observe(self, value: float) -> None:
        """Only released feedback trains reliability, tracking risk and shielding."""
        self.risk.receive(self.last_token, value)
        self.belief.update(self.last_predictions, int(value < 0.5), 1)
        self.shield.observe(int(value >= 0.5))
        self.base.observe(value)


def controller_checks() -> dict[str, list[Json]]:
    """Exercise delayed drops, optimism and coupled shifts with auditable traces."""
    risk, belief, shield = CAOCRC(capacity=1), BayesianPRM(), OnlineConformalShield()
    schedule: dict[int, list[tuple[int, float]]] = {}
    caocrc: list[Json] = []
    bayes: list[Json] = []
    ocs: list[Json] = []
    for tick in range(80):
        token = risk.advance()
        delay = tick % 5
        loss = float(tick % 4 == 0)
        if tick % 7:
            schedule.setdefault(tick + delay, []).append((token, loss))
        before = risk.updates
        for old, released_loss in schedule.pop(tick, []):
            risk.receive(old, released_loss)
        caocrc.append(
            dict(
                family="delayed_tracking",
                tick=tick,
                pending=len(risk.pending),
                radius=risk.radius,
                received=risk.updates - before,
                saturated=risk.saturated,
                expired=risk.expired,
                passed=len(risk.pending) <= risk.capacity and math.isfinite(risk.radius),
            )
        )
        rewards = [0.2, 0.5, 0.95]
        belief.update(rewards, int(tick % 5 == 0), 1)
        result = belief.estimate(rewards, 4.0)
        bayes.append(
            dict(
                family="optimistic_shift",
                tick=tick,
                **result,
                passed=result["mean"] <= result["raw_mean"] + 1e-12,
            )
        )
        exogenous, endogenous = (0.2 if tick >= 25 else 0.0), (0.25 if tick >= 50 else 0.0)
        cutoff = shield.cutoff
        executed = shield.decide(0.2, exogenous, endogenous)
        unsafe = int(tick % 3 == 0)
        shield.observe(unsafe)
        ocs.append(
            dict(
                family="coupled_shift",
                tick=tick,
                exogenous=exogenous,
                endogenous=endogenous,
                cutoff_before=cutoff,
                cutoff_after=shield.cutoff,
                executed=executed,
                unsafe=unsafe,
                loss=int(executed) * unsafe,
                passed=executed == (min(1.0, 0.2 + exogenous + endogenous) <= cutoff),
            )
        )
    caocrc.append(
        dict(
            family="tracking_nontrivial",
            updates=risk.updates,
            expired=risk.expired,
            saturated=risk.saturated,
            dropped_by_fixture=12,
            passed=risk.updates > 0 and risk.expired > 0 and risk.saturated > 0,
        )
    )
    return dict(caocrc_rows=caocrc, bayesianprm_rows=bayes, ocs_rows=ocs)


def conformal_elo(versions: list[str], utilities: list[list[float]]) -> Json:
    """Fit synthetic Bradley-Terry outcomes and predict independent future blocks.

    Generation indices never add utility. The intervals have marginal future
    synthetic-block coverage under IID sampling, not arena-strength coverage.
    """
    if (
        len(versions) != 34
        or len(set(versions)) != 34
        or len(utilities) != 34
        or any(not row or any(not math.isfinite(v) for v in row) for row in utilities)
    ):
        raise ValueError("invalid_elo_archive")
    print("[exp9863] phase=elo_before", flush=True)
    strengths = [math.fsum(row) / len(row) for row in utilities]
    rng = random.Random(SEED + 5000)
    logistic = v33.v32.v31.v30.logistic
    pairs = list(itertools.combinations(range(34), 2))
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
    fitted = [0.0] * 34
    for _ in range(80):
        gradient = [0.0] * 34
        for (i, j), row in zip(pairs, matchups, strict=True):
            error = row["wins_a"] / 64 - logistic(fitted[i] - fitted[j])
            gradient[i] += error
            gradient[j] -= error
        fitted = [v + 0.1 * g / 33 for v, g in zip(fitted, gradient, strict=True)]
    cal_rng, eval_rng = random.Random(SEED + 6000), random.Random(SEED + 7000)
    calibration: list[Json] = []
    evaluation: list[Json] = []
    ratings: list[Json] = []
    for i, version in enumerate(versions):
        if (i + 1) % 5 == 0 or i == 33:
            print(f"[exp9863] generation={i + 1}/34", flush=True)
        opponents = [j for j in range(34) if j != i]
        actual = math.fsum(logistic((strengths[i] - strengths[j]) / 0.8) for j in opponents) / 33
        center = (
            64 * math.fsum(logistic(fitted[i] - fitted[j]) for j in opponents) / 33 + 0.5
        ) / 65
        cal = [(sum(cal_rng.random() < actual for _ in range(64)) + 0.5) / 65 for _ in range(31)]
        test = [(sum(eval_rng.random() < actual for _ in range(64)) + 0.5) / 65 for _ in range(64)]
        radius = v33.split_quantile([abs(y - center) for y in cal], 0.1)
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
    print("[exp9863] phase=elo_after", flush=True)
    return dict(
        evidence_scope="offline_synthetic_elo_not_arena_strength",
        ratings=ratings,
        matchups=matchups,
        calibration_traces=calibration,
        evaluation_traces=evaluation,
        calibration_seed=SEED + 6000,
        evaluation_seed=SEED + 7000,
        calibration_n=34 * 31,
        evaluation_n=34 * 64,
        block_size=64,
        interval_assumption="IID future smoothed 64-match blocks; marginal per generation",
        passed=len(matchups) == 561 and all(math.isfinite(r["elo"]) for r in ratings),
    )
