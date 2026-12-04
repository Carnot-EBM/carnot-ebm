"""REQ-VICTRIS-9798: causal CPU self-learning with explicit validity limits.

ExAUL implements the paper's finite-grid feedback-unlocking update. Geometry
uses local distances and simultaneous group risk bounds, an adaptation rather
than internal LM representations. A one-edge 1D KAN uses cubic B-splines and
split-conformal ensemble residuals. Synthetic audits do not establish strength.
"""

from __future__ import annotations

import math
import random
from typing import Any

import numpy as np

from carnot.victris import energy_bot as eb

Json = dict[str, Any]
SEED = 828798


def probability(value: float, strict: bool = False) -> None:
    """Reject nonfinite calibration inputs before they alter learned state."""
    if not math.isfinite(value) or not (0 < value < 1 if strict else 0 <= value <= 1):
        raise ValueError("invalid_probability")


def split_quantile(scores: list[float], alpha: float) -> float:
    """The unseen test point occupies an extra rank; too little data needs full support."""
    probability(alpha, strict=True)
    if any(not math.isfinite(s) or s < 0 for s in scores):
        raise ValueError("invalid_residual")
    rank = math.ceil((len(scores) + 1) * (1 - alpha))
    return sorted(scores)[rank - 1] if rank <= len(scores) else math.inf


class ExAUL:
    """Seeded Exp3-IX with feedback unlocking, following 2506.14067 Algorithm 1.

    The seed makes replay deterministic; guarantees concern randomized draws
    against non-anticipating adversaries, not a single seed or arbitrary foresight.
    Log weights avoid numerical underflow over long feedback histories.
    """

    def __init__(self, horizon: int, alpha: float = 0.1, seed: int = SEED) -> None:
        probability(alpha, strict=True)
        if type(horizon) is not int or horizon < 1:
            raise ValueError("invalid_horizon")
        self.thresholds = (0.0, 0.25, 0.5, 0.75, 1.0)
        self.alpha, self.penalty = alpha, math.sqrt(horizon)
        self.eta = math.sqrt(math.log(5) / horizon)
        self.gamma = self.eta / 2
        self.log_weights = [0.0] * 5
        self.rng = random.Random(seed)
        self.pending: tuple[bool, list[bool], list[float]] | None = None

    def loss(self, answer: bool, error: int) -> float:
        """Normalized risk plus inefficiency maps abstention into a bounded bandit loss."""
        return (self.penalty * error if answer else 1 + self.penalty * self.alpha) / (
            1 + self.penalty
        )

    def issue(self, confidence: float) -> bool:
        """Freeze the decision and its sampling probabilities before seeing feedback."""
        probability(confidence)
        if self.pending is not None or confidence == 1:
            raise ValueError("pending_or_invalid_confidence")
        weights = [math.exp(w) for w in self.log_weights]
        probabilities = [w / sum(weights) for w in weights]
        chosen = self.rng.choices(range(5), weights=probabilities)[0]
        answers = [confidence >= t for t in self.thresholds]
        answer = answers[chosen]
        self.pending = answer, answers, probabilities
        return answer

    def observe(self, error: int | None) -> None:
        """Only labels from answered rounds may unlock losses for answering thresholds."""
        if self.pending is None:
            raise ValueError("no_pending_feedback")
        answer, answers, probabilities = self.pending
        if (answer and (type(error) is not int or error not in (0, 1))) or (
            not answer and error is not None
        ):
            raise ValueError("invalid_partial_feedback")
        mass = sum(p for a, p in zip(answers, probabilities, strict=True) if a == answer)
        loss = self.loss(answer, error or 0)
        updated = [
            w - self.eta * loss / (self.gamma + mass) if a == answer else w
            for w, a in zip(self.log_weights, answers, strict=True)
        ]
        self.log_weights = [w - max(updated) for w in updated]
        self.pending = None


class GeometryGuard:
    """Frozen k-neighbor geometry and simultaneous conditional risk certificates.

    Groups and score thresholds are fixed before calibration labels. Hoeffding
    plus a union bound over eight group/threshold pairs and both bounds permits choosing among
    them. Guarantees need independent IID calibration and test within each group;
    distances alone do not guarantee arbitrary pointwise conditional correctness.
    """

    def __init__(self, reference: list[float], alpha: float = 0.2) -> None:
        probability(alpha, strict=True)
        if not reference:
            raise ValueError("empty_geometry_reference")
        for x in reference:
            probability(x)
        self.reference, self.alpha = list(reference), alpha
        self.certificates: Json = {}

    def adjust(self, score: float, position: float) -> tuple[float, str]:
        """A distant fourth neighbor raises uncertainty even when raw scores look safe."""
        probability(score)
        probability(position)
        distances = sorted(abs(position - x) for x in self.reference)
        distance = distances[min(3, len(distances) - 1)]
        return score + distance, "dense" if distance <= 0.08 else "sparse"

    def calibrate(self, samples: list[tuple[float, float, int]]) -> Json:
        """Certify selective error and participation from actual group sample counts."""
        if not samples or any(type(e) is not int or e not in (0, 1) for _, _, e in samples):
            raise ValueError("invalid_geometry_samples")
        adjusted = [(*self.adjust(s, x), e) for s, x, e in samples]
        certificates: Json = {}
        for group in ("dense", "sparse"):
            chosen = dict(
                threshold=-1.0, risk_upper_bound=1.0, accepted_n=0, participation_lower_bound=0.0
            )
            members = [(s, e) for s, g, e in adjusted if g == group]
            for threshold in (0.15, 0.3, 0.6, 1.5):
                errors = [e for s, e in members if s <= threshold]
                upper = (
                    min(
                        1.0,
                        sum(errors) / len(errors)
                        + math.sqrt(math.log(16 / 0.05) / (2 * len(errors))),
                    )
                    if errors
                    else 1.0
                )
                if upper <= self.alpha:
                    chosen = dict(
                        threshold=threshold,
                        risk_upper_bound=upper,
                        accepted_n=len(errors),
                        participation_lower_bound=max(
                            0.0,
                            len(errors) / len(members)
                            - math.sqrt(math.log(16 / 0.05) / (2 * len(members))),
                        ),
                    )
            certificates[group] = chosen
        self.certificates = certificates
        return certificates

    def accept(self, score: float, position: float) -> bool:
        """Missing group evidence safely abstains instead of borrowing a dense certificate."""
        adjusted, group = self.adjust(score, position)
        return bool(adjusted <= self.certificates.get(group, {}).get("threshold", -1))


def cubic_basis(x: float) -> list[float]:
    """Cox-de Boor recursion builds a clamped cubic basis with exact boundary support."""
    probability(x)
    knots = [0.0] * 4 + [0.2, 0.4, 0.6, 0.8] + [1.0] * 4
    values = [float(knots[i] <= x < knots[i + 1]) for i in range(len(knots) - 1)]
    if x == 1:
        return [0.0] * 7 + [1.0]
    for degree in range(1, 4):
        next_values = []
        for i in range(len(values) - 1):
            left, right = knots[i + degree] - knots[i], knots[i + degree + 1] - knots[i + 1]
            next_values.append(
                (0 if left == 0 else (x - knots[i]) / left * values[i])
                + (0 if right == 0 else (knots[i + degree + 1] - x) / right * values[i + 1])
            )
        values = next_values
    return values


class ConformalKAN:
    """Bootstrap cubic spline ensemble with independent split-conformal calibration.

    A one-input, one-output spline edge is the 1D KAN specialization. Ridge fits
    replace the paper's neural optimization; normalized residual calibration is
    unchanged. The spread floor prevents a near-identical ensemble dividing by zero.
    """

    def __init__(
        self, training: list[tuple[float, float]], alpha: float = 0.1, seed: int = SEED
    ) -> None:
        probability(alpha, strict=True)
        if not training or any(not math.isfinite(y) for _, y in training):
            raise ValueError("invalid_spline_training")
        design = np.asarray([cubic_basis(x) for x, _ in training])
        targets = np.asarray([y for _, y in training])
        rng = random.Random(seed)
        self.coefficients = []
        for _ in range(5):
            indices = [rng.randrange(len(training)) for _ in training]
            matrix = design[indices]
            self.coefficients.append(
                np.linalg.solve(matrix.T @ matrix + 1e-8 * np.eye(8), matrix.T @ targets[indices])
            )
        self.alpha, self.radius = alpha, math.inf

    def predict(self, x: float) -> tuple[float, float]:
        """Ensemble spread is only a scaling heuristic until residuals are calibrated."""
        basis = np.asarray(cubic_basis(x))
        values = np.asarray([basis @ c for c in self.coefficients])
        return float(np.mean(values)), max(0.02, float(np.std(values)))

    def calibrate(self, samples: list[tuple[float, float]], delta: float | None = None) -> float:
        """Freeze the finite-sample residual rank without refitting on calibration labels."""
        scores = []
        for x, y in samples:
            center, scale = self.predict(x)
            scores.append(abs(y - center) / scale)
        effective_alpha = self.alpha
        if delta is not None:
            probability(delta, strict=True)
            effective_alpha -= math.sqrt(math.log(1 / delta) / (2 * max(1, len(scores))))
        self.radius = split_quantile(scores, effective_alpha) if effective_alpha > 0 else math.inf
        return self.radius

    def interval(self, x: float) -> tuple[float, float]:
        """Exchangeable unseen residual ranks imply marginal, not pointwise, coverage."""
        center, scale = self.predict(x)
        return center - self.radius * scale, center + self.radius * scale


def bandit_audit(kind: str, horizon: int, seed: int) -> Json:
    """The auditor sees hidden labels; the learner only receives answered feedback."""
    learner, rng = ExAUL(horizon, seed=seed), random.Random(seed + 100)
    fixed, loss, answered, errors, traces = [0.0] * 5, 0.0, 0, 0, []
    for t in range(horizon):
        confidence = rng.random() * 0.999
        risk = 0.02 + 0.6 * (1 - confidence) ** 2
        if kind == "drifted":
            risk = min(0.95, risk + 0.35 * (t >= horizon // 2))
        elif kind == "adversarial":
            # The adversary uses previous weights, never the current sampled arm.
            risk = min(0.95, risk + 0.5 * (learner.log_weights[0] > -0.5))
        error = int(rng.random() < risk)
        answer = learner.issue(confidence)
        learner.observe(error if answer else None)
        loss += learner.loss(answer, error)
        answered += answer
        errors += answer and error
        for i, threshold in enumerate(learner.thresholds):
            fixed[i] += learner.loss(confidence >= threshold, error)
        if t % max(1, horizon // 16) == 0:
            traces.append([t, confidence, answer, error if answer else None])
    regret = loss - min(fixed)
    delta, log_h = 0.05, math.log(5)
    bound = 4 * math.sqrt(horizon * log_h) + (1 + math.sqrt(horizon / log_h)) * math.log(2 / delta)
    violation = errors - learner.alpha * answered
    conversion = (answered + (1 + learner.penalty) * regret) / learner.penalty
    return dict(
        stream=kind,
        seed=seed,
        n=horizon,
        alpha=learner.alpha,
        answered=answered,
        revealed_labels=answered,
        errors=errors,
        answering_coverage=answered / horizon,
        selective_error_rate=errors / answered if answered else None,
        selective_risk_violation=violation,
        learner_loss=loss,
        fixed_losses=fixed,
        regret=regret,
        regret_per_round=regret / horizon,
        regret_high_probability_bound=bound,
        bound_per_round=bound / horizon,
        risk_conversion_bound=conversion,
        feedback_traces=traces,
        final_log_weights=learner.log_weights,
        passed=regret <= bound and violation <= conversion + 1e-8 and 0 < answered < horizon,
    )


def controls() -> Json:
    """Independent seeds exercise nontrivial risk, participation and interval coverage."""
    bandit_rows, geometry_rows, kan_rows = [], [], []
    for seed in (SEED, SEED + 1, SEED + 2):
        print(f"[exp9798] phase=controls_before seed={seed}", flush=True)
        for kind in ("stationary", "drifted", "adversarial"):
            for horizon in (1024, 4096):
                bandit_rows.append(bandit_audit(kind, horizon, seed))
        rng = random.Random(seed)
        guard = GeometryGuard([i / 100 for i in range(31)] + [0.7, 0.95])
        calibration: list[tuple[float, float, int]] = []
        evaluation: list[tuple[float, float, int]] = []
        for destination in (calibration, evaluation):
            for _ in range(8192):
                position = rng.uniform(0.05, 0.25) if rng.random() < 0.5 else 0.85
                score = rng.random()
                risk = 0.02 + score * (0.25 if position < 0.5 else 1.2)
                destination.append((score, position, int(rng.random() < risk)))
        certificate = guard.calibrate(calibration)
        for group in ("dense", "sparse"):
            rows = [(s, x, e) for s, x, e in evaluation if guard.adjust(s, x)[1] == group]
            accepted = [e for s, x, e in rows if guard.accept(s, x)]
            geometry_rows.append(
                dict(
                    seed=seed,
                    group=group,
                    n=len(rows),
                    calibration=certificate[group],
                    answered=len(accepted),
                    answering_coverage=len(accepted) / len(rows),
                    selective_error_rate=sum(accepted) / len(accepted) if accepted else None,
                    passed=bool(accepted)
                    and certificate[group]["risk_upper_bound"] <= guard.alpha
                    and sum(accepted) / len(accepted) <= guard.alpha,
                )
            )
        training = [(rng.random(), 0.0) for _ in range(256)]
        training = [(x, math.sin(5 * x) + rng.gauss(0, 0.08)) for x, _ in training]
        model = ConformalKAN(training, seed=seed)
        cal = [(rng.random(), rng.gauss(0, 0.08)) for _ in range(1023)]
        cal = [(x, math.sin(5 * x) + noise) for x, noise in cal]
        radius = model.calibrate(cal, delta=0.05)
        covered, widths, raw_covered = 0, [], 0
        for _ in range(2048):
            x = rng.random()
            y = math.sin(5 * x) + rng.gauss(0, 0.08)
            lower, upper = model.interval(x)
            center, scale = model.predict(x)
            covered += lower <= y <= upper
            raw_covered += abs(y - center) <= 1.96 * scale
            widths.append(upper - lower)
        kan_rows.append(
            dict(
                seed=seed,
                n=2048,
                training_n=256,
                calibration_n=1023,
                alpha=model.alpha,
                nominal_target=0.9,
                calibrated_nominal_target=0.9,
                empirical_coverage=covered / 2048,
                raw_ensemble_coverage=raw_covered / 2048,
                conformal_radius=radius,
                mean_width=math.fsum(widths) / len(widths),
                finite_sample_rank=math.ceil(
                    1024 * (1 - model.alpha + math.sqrt(math.log(1 / 0.05) / (2 * len(cal))))
                ),
                calibration_confidence_delta=0.05,
                dkw_quantile_correction=math.sqrt(math.log(1 / 0.05) / (2 * len(cal))),
                coverage_assumption="IID calibration/test independent of training; marginal only",
                passed=covered / 2048 >= 0.9 and 0 < min(widths) <= max(widths) < 2,
            )
        )
        print(f"[exp9798] phase=controls_after seed={seed}", flush=True)
    return dict(exaul_rows=bandit_rows, geometry_rows=geometry_rows, kan_rows=kan_rows)


def logistic(value: float) -> float:
    """Clipping logits avoids overflow while retaining a meaningful probability."""
    return 1 / (1 + math.exp(-max(-50.0, min(50.0, value))))


def conformal_elo(versions: list[str], utilities: list[list[float]]) -> Json:
    """Fit BT on synthetic Bernoulli traces, then split-calibrate probability sets.

    Archived tactical utilities define this artificial environment's strengths.
    IID mixture draws for calibration and evaluation justify split-conformal
    residual ranks within this synthetic world, not in an arena simulator.
    """
    if (
        len(versions) != 29
        or len(set(versions)) != 29
        or len(utilities) != 29
        or any(not row or not all(math.isfinite(v) for v in row) for row in utilities)
    ):
        raise ValueError("invalid_elo_archive")
    print("[exp9798] phase=conformal_elo_before", flush=True)
    rng = random.Random(SEED)
    strength = [math.fsum(row) / len(row) for row in utilities]
    pairs = [(i, j) for i in range(29) for j in range(i + 1, 29)]
    matchups: list[Json] = []
    for i, j in pairs:
        p = logistic((strength[i] - strength[j]) / 0.8)
        wins = sum(rng.random() < p for _ in range(64))
        matchups.append(
            dict(player_a=versions[i], player_b=versions[j], wins_a=wins, wins_b=64 - wins)
        )
    fitted = [0.0] * 29
    for _ in range(160):
        gradient = [0.0] * 29
        for (i, j), row in zip(pairs, matchups, strict=True):
            error = row["wins_a"] / 64 - logistic(fitted[i] - fitted[j])
            gradient[i] += error
            gradient[j] -= error
        fitted = [v + 0.1 * g / 28 for v, g in zip(fitted, gradient, strict=True)]
    residuals: list[float] = []
    calibration: list[list[int]] = []
    evaluation: list[list[int]] = []
    for destination in (calibration, evaluation):
        for _ in range(1024):
            index = rng.randrange(len(pairs))
            i, j = pairs[index]
            label = int(rng.random() < logistic((strength[i] - strength[j]) / 0.8))
            destination.append([index, label])
            if destination is calibration:
                residuals.append(abs(label - logistic(fitted[i] - fitted[j])))
    radius = sorted(residuals)[math.ceil((len(residuals) + 1) * 0.9) - 1]
    covered = sum(
        abs(label - logistic(fitted[pairs[index][0]] - fitted[pairs[index][1]])) <= radius
        for index, label in evaluation
    )
    ratings: list[Json] = [
        dict(version=v, elo=1000 + 400 / math.log(10) * f)
        for v, f in zip(versions, fitted, strict=True)
    ]
    print("[exp9798] phase=conformal_elo_after", flush=True)
    return dict(
        evidence_scope="offline_synthetic_elo_not_arena_strength",
        ratings=ratings,
        matchups=matchups,
        calibration_traces=calibration,
        evaluation_traces=evaluation,
        conformal_probability_radius=radius,
        heldout_interval_coverage=covered / len(evaluation),
        synthetic_training_matches=64 * len(pairs),
        calibration_n=len(calibration),
        evaluation_n=len(evaluation),
        interval_assumption="IID synthetic pair/outcome mixture independent of fitting; no arena guarantee",
        passed=len(matchups) == 406 and all(math.isfinite(r["elo"]) for r in ratings),
    )


class Policy:
    """Use all three learned guards while retaining a legal energy fallback.

    Released feedback here is an explicitly synthetic energy-risk proxy, not a
    true game label. Offline fixture utility cannot certify arena improvement.
    """

    def __init__(self) -> None:
        self.bandit = ExAUL(4096)
        self.geometry = GeometryGuard([i / 100 for i in range(101)])
        self.geometry.calibrate([(i / 2048, i / 2048, int(i % 40 == 0)) for i in range(2048)])
        self.kan = ConformalKAN([(i / 100, (i / 100) ** 2) for i in range(101)])
        self.kan.calibrate([(i / 200, (i / 200) ** 2 + 0.01 * (i % 5)) for i in range(201)])
        self.last_utility = 0.0
        self.proxy_rng = random.Random(SEED)

    def decide(self, obs: Json, hello: Json) -> Json:
        """A frozen decision precedes proxy feedback, and abstentions receive no label."""
        clean = eb.sanitize_observation(obs)
        turns = eb.generate_candidate_turns(clean)
        params = eb.default_energy_params()
        energies = [
            float(eb.score_candidate_energy(eb.extract_candidate_features(clean, t), params))
            for t in turns
        ]
        risks = [logistic(e) for e in energies]
        best = min(range(len(turns)), key=lambda i: energies[i])
        answer = self.bandit.issue(min(0.999, 1 - risks[best]))
        eligible = [
            i
            for i, risk in enumerate(risks)
            if answer and self.geometry.accept(risk, risk) and self.kan.interval(risk)[1] <= 0.5
        ]
        index = min(eligible, key=lambda i: energies[i]) if eligible else best
        self.bandit.observe(int(self.proxy_rng.random() < risks[index]) if answer else None)
        self.last_utility = -energies[index]
        return dict(turns[index])
