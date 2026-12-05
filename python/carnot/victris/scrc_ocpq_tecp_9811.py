"""REQ-VICTRIS-9811: deterministic CPU conformal guards for offline Victris.

SCRC-I uses the paper's PAC numerator/selection ratio. OCPQ uses query-only
exponential weighting with a hard budget, so its uncapped regret theorem is
not claimed. TECP substitutes legal action-sequence entropy for token entropy.
These finite-sample certificates require their stated sampling assumptions;
energy-derived proxy feedback never establishes live arena strength.
"""

from __future__ import annotations

import math
import random
from typing import Any

from carnot.victris import energy_bot as eb

Json = dict[str, Any]
SEED = 829811


def probability(value: float, strict: bool = False) -> None:
    """Reject invalid probabilities before they can contaminate learned state."""
    if not math.isfinite(value) or not (0 < value < 1 if strict else 0 <= value <= 1):
        raise ValueError("invalid_probability")


def distribution(values: list[float]) -> None:
    """Entropy and threshold comparisons require a complete normalized distribution."""
    if not values or not math.isclose(math.fsum(values), 1.0, abs_tol=1e-10):
        raise ValueError("invalid_distribution")
    for value in values:
        probability(value)


def split_quantile(scores: list[float], alpha: float) -> float:
    """Reserve the unseen case's rank; too little evidence needs full support."""
    probability(alpha, strict=True)
    if any(not math.isfinite(s) or s < 0 for s in scores):
        raise ValueError("invalid_score")
    rank = math.ceil((len(scores) + 1) * (1 - alpha))
    return sorted(scores)[rank - 1] if rank <= len(scores) else math.inf


class SCRC:
    """Inductive selective CRC, arXiv:2512.12844 equations 17–23.

    A fixed score threshold chooses cases before label-dependent certification.
    Uniform numerator bounds account for searching the finite prediction grid.
    IID frozen calibration/deployment scores are required. This controls set
    miscoverage on selected cases, not error after further singleton filtering.
    """

    def __init__(self, alpha: float = 0.2, participation: float = 0.4, delta: float = 0.05) -> None:
        for value in (alpha, participation, delta):
            probability(value, strict=True)
        self.alpha, self.participation, self.delta = alpha, participation, delta
        self.confidences = (0.6, 0.75, 0.9, 0.95)
        self.lambdas = (0.0, 0.1, 0.25, 0.5, 1.0)
        self.certificate: Json = {}

    def calibrate(self, samples: list[tuple[float, int]]) -> Json:
        """Count losses strictly on selected cases; normalize numerator by total n."""
        for confidence, label in samples:
            probability(confidence)
            if type(label) is not int or label not in (0, 1):
                raise ValueError("invalid_label")
        result: Json = dict(certified=False, selected_n=0, risk_upper_bound=1.0)
        n = len(samples)
        if n:
            eps_q = math.sqrt(math.log(4 / self.delta) / (2 * n))
            eps_n = math.sqrt(math.log(4 * 4 * 5 / self.delta) / (2 * n))
            # Largest confidence cutoff satisfying the preregistered participation.
            feasible = [
                t
                for t in self.confidences
                if sum(c >= t for c, _ in samples) / n >= self.participation
            ]
            if feasible:
                threshold = max(feasible)
                selected = [(c, y) for c, y in samples if c >= threshold]
                lower = max(0.0, len(selected) / n - eps_q)
                for lam in self.lambdas:
                    errors = sum((c if y == 0 else 1 - c) < 1 - lam for c, y in selected)
                    upper = min(1.0, (errors / n + eps_n) / lower) if lower else 1.0
                    result = dict(
                        certified=upper <= self.alpha,
                        selected_n=len(selected),
                        selected_errors=errors,
                        calibration_n=n,
                        confidence_threshold=threshold,
                        prediction_lambda=lam,
                        participation_lower_bound=lower,
                        risk_upper_bound=upper,
                        numerator_slack=eps_n,
                        selection_slack=eps_q,
                        alpha=self.alpha,
                        delta=self.delta,
                    )
                    if result["certified"]:
                        break
        self.certificate = result
        return result

    def prediction_set(self, confidence: float) -> list[int]:
        """Uncertain or uncertified cases abstain without consulting a test label."""
        probability(confidence)
        cert = self.certificate
        if not cert.get("certified") or confidence < cert["confidence_threshold"]:
            return []
        return [
            i
            for i, p in enumerate((confidence, 1 - confidence))
            if p >= 1 - cert["prediction_lambda"]
        ]


class OCPQ:
    """Query-only label-efficient forecaster, arXiv:2608.07139 Algorithm 1.

    Seeded random draws reproduce one stochastic trajectory. A declared hard
    budget caps oracle use; exhaustion removes queries and ends any claim to
    the original uncapped algorithm's adversarial regret/coverage theorem.
    Deployed labels are available only to the separate audit, never observe().
    """

    def __init__(self, horizon: int, query_budget: int, seed: int = SEED) -> None:
        if (
            type(horizon) is not int
            or horizon < 1
            or type(query_budget) is not int
            or not 0 <= query_budget <= horizon
        ):
            raise ValueError("invalid_query_budget")
        self.horizon, self.query_budget = horizon, query_budget
        self.query_probability = min(0.5, horizon ** (-1 / 3))
        self.eta = self.query_probability * math.sqrt(math.log(5) / horizon)
        self.thresholds = (0.0, 0.25, 0.5, 0.75, 1.0)
        self.log_weights = [0.0] * 5
        self.rng = random.Random(seed)
        self.rounds, self.queries = 0, 0
        self.pending: tuple[list[float], bool] | None = None

    def issue(self, probabilities: list[float]) -> list[int] | None:
        """Query replaces the prediction set, and is frozen before label release."""
        distribution(probabilities)
        if self.pending is not None or self.rounds >= self.horizon:
            raise ValueError("pending_or_exhausted")
        query = self.queries < self.query_budget and self.rng.random() < self.query_probability
        self.pending = list(probabilities), query
        self.rounds += 1
        if query:
            self.queries += 1
            return None
        weights = [math.exp(w) for w in self.log_weights]
        threshold = self.rng.choices(self.thresholds, weights=weights)[0]
        return [i for i, p in enumerate(probabilities) if p >= max(probabilities) - threshold]

    def observe(self, label: int | None) -> None:
        """Inverse-propensity rewards are reconstructed only on query rounds."""
        if self.pending is None:
            raise ValueError("no_pending_feedback")
        probabilities, query = self.pending
        if (query and (type(label) is not int or label not in range(len(probabilities)))) or (
            not query and label is not None
        ):
            raise ValueError("invalid_partial_feedback")
        if query:
            assert label is not None
            rewards = [
                (1 - m * 0.1) if probabilities[label] >= max(probabilities) - m else 0.0
                for m in self.thresholds
            ]
            updated = [
                w - self.eta * (1 - r) / self.query_probability
                for w, r in zip(self.log_weights, rewards, strict=True)
            ]
            self.log_weights = [w - max(updated) for w in updated]
        self.pending = None

    @property
    def query_rate(self) -> float:
        """Report oracle cost against all issued rounds, including queries."""
        return self.queries / self.rounds if self.rounds else 0.0


class TECP:
    """Entropy-score split conformal, arXiv:2509.00461 equations 4–7.

    Each independent calibration case supplies one correct candidate's summed
    Shannon entropy. Legal action distributions replace token distributions.
    With a complete candidate space and exchangeable cases, the unseen correct
    candidate's rank gives marginal coverage; entropy alone is no risk proof.
    """

    def __init__(self, alpha: float = 0.1) -> None:
        probability(alpha, strict=True)
        self.alpha, self.radius = alpha, math.inf

    def entropy(self, sequence: list[list[float]]) -> float:
        """Summing action entropies follows the paper's cumulative token score."""
        if not sequence:
            raise ValueError("empty_sequence")
        for probabilities in sequence:
            distribution(probabilities)
        return -math.fsum(p * math.log(p) for probs in sequence for p in probs if p > 0)

    def calibrate(self, correct_scores: list[float]) -> float:
        """One score per independent case avoids treating siblings as IID labels."""
        self.radius = split_quantile(correct_scores, self.alpha)
        return self.radius

    def prediction_set(self, candidates: list[list[list[float]]]) -> list[int]:
        """Full support on insufficient calibration preserves the rank guarantee."""
        return [
            i for i, candidate in enumerate(candidates) if self.entropy(candidate) <= self.radius
        ]


def controls() -> Json:
    """Use independent audit labels; only queried ones enter the online learner."""
    scrc_rows, ocpq_rows, tecp_rows = [], [], []
    for seed in (SEED, SEED + 1, SEED + 2):
        print(f"[exp9811] phase=controls_before seed={seed}", flush=True)
        rng, test_rng = random.Random(seed), random.Random(seed + 1000)
        scrc = SCRC()
        calibration = [(rng.uniform(0.5, 1), rng.random()) for _ in range(4096)]
        cert = scrc.calibrate([(c, int(u < (0.02 if c >= 0.75 else 0.5))) for c, u in calibration])
        selected, errors, singletons = 0, 0, 0
        for _ in range(4096):
            confidence = test_rng.uniform(0.5, 1)
            label = int(test_rng.random() < (0.02 if confidence >= 0.75 else 0.5))
            prediction = scrc.prediction_set(confidence)
            if prediction:
                selected += 1
                errors += label not in prediction
                singletons += len(prediction) == 1
        scrc_rows.append(
            dict(
                seed=seed,
                n=4096,
                calibration_n=4096,
                certificate=cert,
                selected_n=selected,
                selected_errors=errors,
                selective_error_rate=errors / max(1, selected),
                singletons=singletons,
                participation=selected / 4096,
                assumption="IID fixed-score calibration/evaluation; SCRC-I PAC",
                passed=cert["certified"]
                and 0 < selected < 4096
                and singletons > 0
                and errors / max(1, selected) <= scrc.alpha,
            )
        )
        for kind in ("stationary", "drifted", "adversarial"):
            learner, audit = OCPQ(2048, 192, seed), random.Random(seed + 2000)
            covered, deployed, trace = 0, 0, []
            for t in range(2048):
                p = audit.uniform(0.05, 0.95)
                risk = p if kind == "stationary" else (1 - p if t >= 1024 else p)
                if kind == "adversarial":
                    risk = float(t % 3 == 0)
                label = int(audit.random() < risk)
                online_prediction = learner.issue([1 - p, p])
                learner.observe(label if online_prediction is None else None)
                if online_prediction is not None:
                    deployed += 1
                    covered += label in online_prediction
                if t % 128 == 0:
                    trace.append(
                        dict(
                            t=t,
                            prediction=online_prediction,
                            revealed_label=label if online_prediction is None else None,
                        )
                    )
            ocpq_rows.append(
                dict(
                    seed=seed,
                    stream=kind,
                    n=2048,
                    query_budget=192,
                    queries=learner.queries,
                    query_rate=learner.query_rate,
                    revealed_labels=learner.queries,
                    deployed_n=deployed,
                    covered_n=covered,
                    empirical_coverage=covered / deployed,
                    feedback_traces=trace,
                    final_log_weights=learner.log_weights,
                    theorem_scope="empirical budget-capped adaptation; no uncapped regret claim",
                    passed=0 < learner.queries <= 192 and deployed > 0,
                )
            )
        tecp = TECP()
        cal_rng, eval_rng = random.Random(seed + 3000), random.Random(seed + 4000)
        scores = [tecp.entropy([[p, 1 - p]]) for p in [cal_rng.random() for _ in range(1023)]]
        radius = tecp.calibrate(scores)
        covered = sum(
            tecp.entropy([[p, 1 - p]]) <= radius for p in [eval_rng.random() for _ in range(2048)]
        )
        tecp_rows.append(
            dict(
                seed=seed,
                n=2048,
                calibration_n=1023,
                radius=radius,
                finite_sample_rank=math.ceil(1024 * 0.9),
                nominal_coverage_lower_bound=0.9,
                empirical_coverage=covered / 2048,
                assumption="one correct action entropy per independent exchangeable case",
                passed=0.85 <= covered / 2048 < 1 and math.isfinite(radius),
            )
        )
        print(f"[exp9811] phase=controls_after seed={seed}", flush=True)
    return dict(scrc_rows=scrc_rows, ocpq_rows=ocpq_rows, tecp_rows=tecp_rows)


def logistic(value: float) -> float:
    """Clipped logits keep finite energy scores numerically stable."""
    return 1 / (1 + math.exp(-max(-50.0, min(50.0, value))))


def conformal_elo(versions: list[str], utilities: list[list[float]]) -> Json:
    """Calibrate future-block performance, not confidence in latent arena strength.

    Archived utilities define an explicitly synthetic Bernoulli matchup model.
    BT fits use a separate stream. Each generation is split-calibrated on IID
    64-match blocks against random archived opponents, then tested on new blocks.
    Elo intervals transform smoothed block win rates, not fitted BT parameters.
    """
    if (
        len(versions) != 30
        or len(set(versions)) != 30
        or len(utilities) != 30
        or any(not row or any(not math.isfinite(v) for v in row) for row in utilities)
    ):
        raise ValueError("invalid_elo_archive")
    print("[exp9811] phase=conformal_elo_before", flush=True)
    strengths = [math.fsum(row) / len(row) for row in utilities]
    rng = random.Random(SEED + 5000)
    pairs = [(i, j) for i in range(30) for j in range(i + 1, 30)]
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
    fitted = [0.0] * 30
    for _ in range(120):
        gradient = [0.0] * 30
        for (i, j), row in zip(pairs, matchups, strict=True):
            error = row["wins_a"] / 64 - logistic(fitted[i] - fitted[j])
            gradient[i] += error
            gradient[j] -= error
        fitted = [v + 0.1 * g / 29 for v, g in zip(fitted, gradient, strict=True)]
    calibration: list[Json] = []
    evaluation: list[Json] = []
    ratings: list[Json] = []
    cal_rng, eval_rng = random.Random(SEED + 6000), random.Random(SEED + 7000)
    for i, version in enumerate(versions):
        opponents = [j for j in range(30) if j != i]
        actual = math.fsum(logistic((strengths[i] - strengths[j]) / 0.8) for j in opponents) / 29
        center = (
            64 * math.fsum(logistic(fitted[i] - fitted[j]) for j in opponents) / 29 + 0.5
        ) / 65
        cal = [(sum(cal_rng.random() < actual for _ in range(64)) + 0.5) / 65 for _ in range(255)]
        test = [(sum(eval_rng.random() < actual for _ in range(64)) + 0.5) / 65 for _ in range(512)]
        radius = split_quantile([abs(y - center) for y in cal], 0.1)
        lower, upper = max(0.5 / 65, center - radius), min(64.5 / 65, center + radius)

        def elo(p: float) -> float:
            return 1000 + 400 * math.log10(p / (1 - p))

        ratings.append(
            dict(
                version=version,
                elo=elo(center),
                interval_lower=elo(lower),
                interval_upper=elo(upper),
                probability_lower=lower,
                probability_upper=upper,
                conformal_radius=radius,
                covered_n=sum(lower <= y <= upper for y in test),
                evaluation_n=512,
            )
        )
        calibration.extend(
            dict(case_id=f"cal:{i}:{k}", version=version, value=y) for k, y in enumerate(cal)
        )
        evaluation.extend(
            dict(case_id=f"eval:{i}:{k}", version=version, value=y) for k, y in enumerate(test)
        )
    print("[exp9811] phase=conformal_elo_after", flush=True)
    return dict(
        evidence_scope="offline_synthetic_elo_not_arena_strength",
        ratings=ratings,
        matchups=matchups,
        calibration_traces=calibration,
        evaluation_traces=evaluation,
        calibration_seed=SEED + 6000,
        evaluation_seed=SEED + 7000,
        calibration_n=30 * 255,
        evaluation_n=30 * 512,
        block_size=64,
        interval_assumption="IID future smoothed 64-match win-rate blocks; marginal per generation, not latent-strength CI",
        passed=len(matchups) == 435 and all(math.isfinite(r["elo"]) for r in ratings),
    )


class Policy:
    """Compose selected-risk, query and entropy decisions with legal fallback.

    Offline oracle labels below are seeded energy-risk proxies. Real arena
    outcomes are unavailable, and further guard intersections inherit no joint
    risk theorem. Every abstention or query still returns a legal fallback turn.
    """

    def __init__(self) -> None:
        self.scrc, self.tecp = SCRC(), TECP()
        rng = random.Random(SEED)
        self.scrc.calibrate(
            [(0.9 + 0.1 * rng.random(), int(rng.random() < 0.01)) for _ in range(4096)]
        )
        self.tecp.calibrate(
            [self.tecp.entropy([[r, 1 - r]]) for r in [rng.random() * 0.15 for _ in range(1023)]]
        )
        self.ocpq = OCPQ(4096, 256)
        self.proxy_rng = random.Random(SEED + 1)
        self.last_utility = 0.0
        self.routes: list[str] = []

    def decide(self, obs: Json, hello: Json) -> Json:
        """Score legal candidates before releasing any synthetic proxy feedback."""
        clean = eb.sanitize_observation(obs)
        turns = eb.generate_candidate_turns(clean)
        params = eb.default_energy_params()
        energies = [
            float(eb.score_candidate_energy(eb.extract_candidate_features(clean, turn), params))
            for turn in turns
        ]
        risks = [logistic(e) for e in energies]
        best = min(range(len(turns)), key=lambda i: energies[i])
        decision = self.ocpq.issue([1 - risks[best], risks[best]])
        entropy_set = self.tecp.prediction_set([[[r, 1 - r]] for r in risks])
        eligible = [
            i
            for i in entropy_set
            if self.scrc.prediction_set(1 - risks[i]) == [0]
            and decision is not None
            and 0 in decision
        ]
        chosen = min(eligible, key=lambda i: energies[i]) if eligible else best
        self.routes.append("query" if decision is None else "guarded" if eligible else "fallback")
        self.ocpq.observe(int(self.proxy_rng.random() < risks[best]) if decision is None else None)
        self.last_utility = -energies[chosen]
        return dict(turns[chosen])
