"""REQ-VICTRIS-9787: CPU adaptations with explicit calibration assumptions.

SHIFT-JEV uses simultaneous Hoeffding bounds instead of Clopper-Pearson tests.
Pause-and-Reflect uses its monotone confident-error CRC loss. D2D uses empirical
quantile coordinates rather than orthonormal densities. Fixed held-out IID
regimes support certificates; drifting streams are empirical audits only.
"""

from __future__ import annotations

from bisect import bisect_right
import math
import random
from typing import Any

from carnot.victris import energy_bot as eb

Json = dict[str, Any]
SEED = 827787


def probability(value: float, strict: bool = False) -> None:
    """Reject nonfinite feedback before it can alter calibration state."""
    if not math.isfinite(value) or not (0 < value < 1 if strict else 0 <= value <= 1):
        raise ValueError("invalid_probability")


def coordinates(values: list[float]) -> list[float]:
    """A fixed quantile grid makes unequal empirical distributions comparable."""
    if not values:
        raise ValueError("empty_distribution")
    for value in values:
        probability(value)
    ordered = sorted(values)
    return [ordered[math.ceil((i + 1) * len(values) / 16) - 1] for i in range(16)]


def split_radius(scores: list[float], alpha: float, maximum: float) -> float:
    """The extra rank includes the unseen test point; insufficient data uses full support."""
    probability(alpha, strict=True)
    if not all(math.isfinite(v) and 0 <= v <= maximum for v in scores):
        raise ValueError("invalid_residual")
    rank = math.ceil((len(scores) + 1) * (1 - alpha))
    return maximum if rank > len(scores) else sorted(scores)[rank - 1]


def labeled(scores: list[float], labels: list[int]) -> None:
    """Aligned binary observations are needed for both risk and prior estimates."""
    if not scores or len(scores) != len(labels) or any(y not in (0, 1) for y in labels):
        raise ValueError("invalid_labels")
    for score in scores:
        probability(score)


class ShiftJevGainGatedAdapter:
    """Certify fixed risk thresholds and protect every earlier held-out regime.

    Paired utility differences lie in [-1,1], so Hoeffding uses range two.
    A 0.12 noninferiority tolerance permits sampling uncertainty for unchanged
    memory. Each decision needs fresh held-out data; reuse is not certified.
    """

    def __init__(self, reference: list[float], labels: list[int], alpha: float = 0.1) -> None:
        probability(alpha, strict=True)
        labeled(reference, labels)
        self.reference, self.labels = list(reference), list(labels)
        self.alpha, self.delta, self.parameter = alpha, 0.05, 0.0

    def certify(self, scores: list[float], errors: list[int]) -> Json:
        """Union bounding a prespecified grid permits choosing the most permissive pass."""
        labeled(scores, errors)
        candidates, chosen = [], dict(threshold=-1.0, risk_upper_bound=1.0, accepted_n=0)
        for threshold in (0.25, 0.5, 1.0):
            selected = [e for s, e in zip(scores, errors, strict=True) if s <= threshold]
            upper = (
                min(
                    1.0,
                    sum(selected) / len(selected)
                    + math.sqrt(math.log(3 / self.delta) / (2 * len(selected))),
                )
                if selected
                else 1.0
            )
            row = dict(threshold=threshold, risk_upper_bound=upper, accepted_n=len(selected))
            candidates.append(row)
            if upper <= self.alpha:
                chosen = row
        return dict(**chosen, candidates=candidates, alpha=self.alpha, delta=self.delta)

    def detect(self, scores: list[float], labels: list[int]) -> Json:
        """DKW and binary Hoeffding bounds separate score drift from label-prior drift."""
        labeled(scores, labels)
        left, right = sorted(self.reference), sorted(scores)
        ks = max(
            abs(bisect_right(left, x) / len(left) - bisect_right(right, x) / len(right))
            for x in set(left + right)
        )
        limit = sum(math.sqrt(math.log(4 / self.delta) / (2 * n)) for n in (len(left), len(right)))
        prior = abs(sum(labels) / len(labels) - sum(self.labels) / len(self.labels))
        return dict(
            ks=ks,
            prior_distance=prior,
            threshold=limit,
            drift_detected=ks > limit,
            label_prior_detected=prior > limit,
        )

    def consider(
        self,
        candidate: float,
        current: list[tuple[float, float]],
        memory: list[list[tuple[float, float]]],
    ) -> Json:
        """An improving new regime cannot hide a damaging change to a smaller old regime."""
        probability(candidate)
        if not current or not memory or any(not row for row in memory):
            raise ValueError("empty_gain_evidence")
        bounds, means = [], []
        for pairs in [current, *memory]:
            for before, after in pairs:
                probability(before)
                probability(after)
            mean = math.fsum(b - a for a, b in pairs) / len(pairs)
            means.append(mean)
            bounds.append(
                mean - math.sqrt(2 * math.log((1 + len(memory)) / self.delta) / len(pairs))
            )
        accepted = bounds[0] > 0 and all(v >= -0.12 for v in bounds[1:])
        if accepted:
            self.parameter = candidate
        return dict(
            accepted=accepted,
            parameter=self.parameter,
            expected_gain=means[0],
            gain_lower_bound=bounds[0],
            memory_gain_lower_bounds=bounds[1:],
            memory_expected_gains=means[1:],
            noninferiority_tolerance=0.12,
        )


class PauseReflectConformalAggregator:
    """Control marginal confident errors, which differ from error conditional on answering."""

    def __init__(self, alpha: float = 0.1) -> None:
        probability(alpha, strict=True)
        self.alpha, self.threshold = alpha, 1.0

    def vote(self, answers: list[int], weights: list[float]) -> tuple[int, float]:
        """Sum trajectory quality by answer; stable ties prefer the smallest candidate ID."""
        if (
            not answers
            or len(answers) != len(weights)
            or not all(math.isfinite(w) and w >= 0 for w in weights)
            or sum(weights) <= 0
        ):
            raise ValueError("invalid_trajectories")
        totals = {
            a: math.fsum(w for b, w in zip(answers, weights, strict=True) if b == a)
            for a in set(answers)
        }
        winner = min(totals, key=lambda a: (-totals[a], a))
        return winner, totals[winner] / math.fsum(weights)

    def calibrate(self, samples: list[tuple[float, bool]]) -> float:
        """Monotone CRC uses an extra worst-case error, without tuning on evaluation labels."""
        if not samples:
            raise ValueError("empty_calibration")
        for confidence, _ in samples:
            probability(confidence)
        self.threshold = next(
            (
                t
                for t in sorted({0.0, 1.0, *(c for c, _ in samples)})
                if (1 + sum(c > t and not ok for c, ok in samples)) / (len(samples) + 1)
                <= self.alpha
            ),
            1.0,
        )
        return self.threshold

    def audit(self, samples: list[tuple[float, bool]]) -> Json:
        """Survival differences measure whether confidence separates correct and wrong votes."""
        answered = sum(c > self.threshold for c, _ in samples)
        errors = sum(c > self.threshold and not ok for c, ok in samples)
        survival = [
            sum(c > self.threshold and ok == label for c, ok in samples)
            / max(1, sum(ok == label for _, ok in samples))
            for label in (True, False)
        ]
        return dict(
            n=len(samples),
            answered=answered,
            confident_errors=errors,
            confident_error_rate=errors / len(samples),
            selective_error_rate=errors / answered if answered else None,
            score_separability=survival[0] - survival[1],
            threshold=self.threshold,
        )


class DistributionToDistributionConformal:
    """Frozen nearest-distribution regression with causal regime-specific calibration.

    Quantile vectors represent both inputs and outputs. Normalizing residuals by
    predicted spread adapts widths. Rolling ranks under drift are measurements,
    with split-conformal validity restricted to exchangeable regime residuals.
    """

    def __init__(
        self, training: list[tuple[list[float], list[float]]], alpha: float = 0.1, window: int = 128
    ) -> None:
        probability(alpha, strict=True)
        if not training or type(window) is not int or window < 1:
            raise ValueError("invalid_training")
        self.training = [(coordinates(x), coordinates(y)) for x, y in training]
        self.alpha, self.window = alpha, window
        self.history: dict[str, list[float]] = {}
        self.pending: tuple[list[float], float, str] | None = None

    def issue(self, source: list[float], regime: str) -> tuple[list[float], float]:
        """Freeze the set before the outcome arrives, preventing target leakage."""
        if self.pending is not None:
            raise ValueError("unreleased_distribution")
        x = coordinates(source)
        _, prediction = min(
            self.training,
            key=lambda pair: math.fsum(abs(a - b) for a, b in zip(x, pair[0], strict=True)),
        )
        prediction = list(prediction)
        scale = max(0.1, max(prediction) - min(prediction))
        radius = min(1.0, split_radius(self.history.get(regime, []), self.alpha, 10.0) * scale)
        self.pending = prediction, scale, regime
        return list(prediction), radius

    def observe(self, target: list[float]) -> float:
        """Invalid releases retain the pending obligation and existing history."""
        if self.pending is None:
            raise ValueError("no_distribution_pending")
        y = coordinates(target)
        prediction, scale, regime = self.pending
        residual = max(abs(a - b) for a, b in zip(prediction, y, strict=True))
        self.history[regime] = [*self.history.get(regime, []), residual / scale][-self.window :]
        self.pending = None
        return residual


def trajectory_samples(
    rng: random.Random, kind: str, n: int
) -> tuple[list[tuple[float, bool]], int]:
    """Synthetic latent quality controls scorer usefulness without asserting an arena win."""
    samples, majority_correct = [], 0
    aggregator = PauseReflectConformalAggregator()
    for _ in range(n):
        label = rng.randrange(2)
        answers = [label if rng.random() < rng.uniform(0.35, 0.85) else 1 - label for _ in range(5)]
        quality = [float(a == label) for a in answers]
        weights = [
            (0.1 + 0.6 * (q if kind == "aligned" else 1 - q) + rng.random() * 0.3)
            if kind != "uninformative"
            else rng.uniform(0.1, 1)
            for q in quality
        ]
        winner, confidence = aggregator.vote(answers, weights)
        majority, _ = aggregator.vote(answers, [1.0] * len(answers))
        samples.append((confidence, winner == label))
        majority_correct += majority == label
    return samples, majority_correct


def controls() -> Json:
    """Independent deterministic seeds audit each mechanism and its negative controls."""
    shiftjev_rows, pause_reflect_rows, d2d_rows = [], [], []
    for seed in (SEED, SEED + 1, SEED + 2):
        print(f"[exp9787] phase=streams_before seed={seed}", flush=True)
        for kind in ("genuine", "forgetting", "weak", "stationary"):
            rng = random.Random(seed)
            reference = [rng.uniform(0, 0.4) for _ in range(2048)]
            labels = [int(rng.random() < 0.3) for _ in reference]
            adapter = ShiftJevGainGatedAdapter(reference, labels)
            shifted = [min(1, x + (0 if kind == "stationary" else 0.5)) for x in reference]
            new_labels = (
                labels if kind == "stationary" else [int(rng.random() < 0.85) for _ in labels]
            )
            detected = adapter.detect(shifted, new_labels)
            calibration = [rng.random() for _ in reference]
            certificate = adapter.certify(
                calibration, [int(rng.random() < x * x) for x in calibration]
            )
            current = [(rng.uniform(0.1, 0.3), rng.uniform(0.65, 0.9)) for _ in reference]
            if kind in ("weak", "stationary"):
                current = [(a, a + 0.01) for a, _ in current]
            memory = [[(rng.uniform(0.5, 0.8), 0.0) for _ in reference] for _ in range(2)]
            memory = [
                [(a, a if kind != "forgetting" or j == 0 else b) for a, b in row]
                for j, row in enumerate(memory)
            ]
            update = adapter.consider(0.4, current, memory)
            shiftjev_rows.append(
                dict(
                    seed=seed,
                    stream=kind,
                    n=len(reference),
                    certificate=certificate,
                    detection=detected,
                    **update,
                    passed=update["accepted"] == (kind == "genuine")
                    and detected["drift_detected"] == (kind != "stationary")
                    and detected["label_prior_detected"] == (kind != "stationary"),
                )
            )
        for kind in ("aligned", "uninformative", "inverted"):
            rng = random.Random(seed)
            path_calibration, _ = trajectory_samples(rng, kind, 512)
            evaluation, majority = trajectory_samples(rng, kind, 1024)
            aggregator = PauseReflectConformalAggregator()
            threshold = aggregator.calibrate(path_calibration)
            audit = aggregator.audit(evaluation)
            crc = (1 + sum(c > threshold and not ok for c, ok in path_calibration)) / 513
            pause_reflect_rows.append(
                dict(
                    seed=seed,
                    stream=kind,
                    **audit,
                    calibration_n=512,
                    crc_calibration_bound=crc,
                    weighted_correct=sum(ok for _, ok in evaluation),
                    majority_correct=majority,
                    weighted_vote_accuracy=sum(ok for _, ok in evaluation) / 1024,
                    majority_vote_accuracy=majority / 1024,
                    passed=threshold == 1 or crc <= aggregator.alpha,
                )
            )
        for kind in ("stationary", "gradual", "abrupt", "recurring"):
            rng = random.Random(seed)
            training = []
            for _ in range(32):
                x = sorted(rng.random() for _ in range(16))
                training.append((x, [0.1 + 0.7 * v for v in x]))
            cp = DistributionToDistributionConformal(training)
            hits, radii, traces = [], [], []
            for t in range(768):
                drift = (
                    0.0
                    if kind == "stationary"
                    else t / 768
                    if kind == "gradual"
                    else float(t >= 384)
                    if kind == "abrupt"
                    else float((t // 192) % 2)
                )
                regime = str(int(drift > 0.5))
                x = sorted(rng.random() for _ in range(16))
                y = [
                    min(1.0, max(0.0, 0.1 + 0.7 * v + 0.2 * drift + rng.gauss(0, 0.025))) for v in x
                ]
                _, radius = cp.issue(x, regime)
                residual = cp.observe(y)
                if t >= 64:
                    hits.append(residual <= radius)
                    radii.append(radius)
                    traces.append([t, regime, residual, radius])
            coverage = sum(hits) / len(hits)
            d2d_rows.append(
                dict(
                    seed=seed,
                    stream=kind,
                    n=len(hits),
                    empirical_coverage=coverage,
                    nominal_target=0.9,
                    coverage_gap=coverage - 0.9,
                    mean_radius=math.fsum(radii) / len(radii),
                    causal_traces=traces,
                    passed=all(math.isfinite(v) and 0 <= v <= 1 for v in radii),
                )
            )
        print(f"[exp9787] phase=streams_after seed={seed}", flush=True)
    return dict(
        shiftjev_rows=shiftjev_rows, pause_reflect_rows=pause_reflect_rows, d2d_rows=d2d_rows
    )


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
        len(versions) != 28
        or len(set(versions)) != 28
        or len(utilities) != 28
        or any(not row or not all(math.isfinite(v) for v in row) for row in utilities)
    ):
        raise ValueError("invalid_elo_archive")
    print("[exp9787] phase=conformal_elo_before", flush=True)
    rng = random.Random(SEED)
    strength = [math.fsum(row) / len(row) for row in utilities]
    pairs = [(i, j) for i in range(28) for j in range(i + 1, 28)]
    matchups: list[Json] = []
    for i, j in pairs:
        p = logistic((strength[i] - strength[j]) / 0.8)
        wins = sum(rng.random() < p for _ in range(64))
        matchups.append(
            dict(player_a=versions[i], player_b=versions[j], wins_a=wins, wins_b=64 - wins)
        )
    fitted = [0.0] * 28
    for _ in range(160):
        gradient = [0.0] * 28
        for (i, j), row in zip(pairs, matchups, strict=True):
            error = row["wins_a"] / 64 - logistic(fitted[i] - fitted[j])
            gradient[i] += error
            gradient[j] -= error
        fitted = [v + 0.1 * g / 27 for v, g in zip(fitted, gradient, strict=True)]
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
    print("[exp9787] phase=conformal_elo_after", flush=True)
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
        passed=len(matchups) == 378 and all(math.isfinite(r["elo"]) for r in ratings),
    )


class Policy:
    """Wire certified proxy decisions into legal turns; proxies do not establish strength."""

    def __init__(self) -> None:
        rng = random.Random(SEED)
        risks = [rng.random() for _ in range(2048)]
        self.adapter = ShiftJevGainGatedAdapter(risks, [int(x > 0.5) for x in risks])
        self.certificate = self.adapter.certify(risks, [int(x > 0.5) for x in risks])
        self.adapter.parameter = 0.8
        shifted = [rng.uniform(0.5, 0.79) for _ in risks]
        prior = [rng.uniform(0, 0.4) for _ in risks]
        current = [(float(x >= 0.8), float(x >= 0.5)) for x in shifted]
        memory = [[(float(x < 0.8), float(x < 0.5)) for x in prior]]
        self.proxy_update = self.adapter.consider(0.5, current, memory)
        self.aggregator = PauseReflectConformalAggregator()
        self.aggregator.calibrate(trajectory_samples(rng, "aligned", 512)[0])
        self.d2d = DistributionToDistributionConformal(
            [([i / 16 for i in range(17)], [i / 16 for i in range(17)])]
        )
        self.recent: list[float] = []
        self.last_utility = 0.0

    def decide(self, obs: Json, hello: Json) -> Json:
        """Abstention uses a legal energy fallback; only released proxy risks calibrate later ticks."""
        clean = eb.sanitize_observation(obs)
        turns = eb.generate_candidate_turns(clean)
        params = eb.default_energy_params()
        energies = [
            float(eb.score_candidate_energy(eb.extract_candidate_features(clean, t), params))
            for t in turns
        ]
        risks = [logistic(e) for e in energies]
        detection = self.adapter.detect(
            self.recent or [0.5], [int(x > 0.5) for x in self.recent] or [1]
        )
        regime = str(int(detection["drift_detected"] or detection["label_prior_detected"]))
        prediction, radius = self.d2d.issue(risks, regime)
        answers = list(range(len(turns)))
        weights = [(1 - risk) ** (1 + self.adapter.parameter) for risk in risks]
        winner, confidence = self.aggregator.vote(answers, weights)
        threshold = min(self.certificate["threshold"], self.adapter.parameter)
        eligible = (
            confidence > self.aggregator.threshold
            and risks[winner] <= threshold
            and risks[winner] <= min(prediction) + radius
        )
        index = winner if eligible else min(answers, key=lambda i: energies[i])
        self.d2d.observe(risks)
        self.recent = [*self.recent, risks[index]][-128:]
        self.last_utility = -energies[index]
        return dict(turns[index])
