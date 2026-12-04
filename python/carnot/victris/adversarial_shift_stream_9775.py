"""CPU qualification for REQ-VICTRIS-9775-INJECTION/-SHIFT/-STREAM/-ARCHIVE.

The injection learner is Algorithm 1 of arXiv:2611.28579 specialized to
thresholds with a known uniform clean law, not arbitrary corrupted labels.
The score-shift margin is a conservative heuristic motivated by 2610.28937;
it does not restore exchangeability. RLS and quantile tracking follow
2610.27740 equations 4 and 9-11. All game evidence here is synthetic.
"""

from __future__ import annotations

from bisect import bisect_right
import math
import random
from typing import Any

from carnot.victris import energy_bot as eb

Json = dict[str, Any]
SEED = 826775


def probability(value: float, strict: bool = False) -> None:
    """Invalid feedback must not contaminate later thresholds or predictions."""
    if not math.isfinite(value) or not (0 < value < 1 if strict else 0 <= value <= 1):
        raise ValueError("invalid_probability")


def quantile(values: list[float], level: float) -> float:
    """The empirical inverse CDF is explicit so tied scores have stable ranks."""
    return sorted(values)[max(0, math.ceil(len(values) * level) - 1)]


class AdversarialInjectionAbstentionGuard:
    """Exact VC-one shattering potential under realizable threshold labels.

    Two different points cannot be shattered by monotone thresholds, so only
    rho_0=1 and rho_1=uniform disagreement mass enter the paper's potential.
    Only mistaken predictions update the version space, as Algorithm 1 requires.
    """

    def __init__(self, beta: float = 2, thresholds: tuple[float, ...] = (0.25, 0.5, 0.75)) -> None:
        if (
            not math.isfinite(beta)
            or beta <= 0
            or not thresholds
            or len(set(thresholds)) != len(thresholds)
        ):
            raise ValueError("invalid_guard")
        for threshold in thresholds:
            probability(threshold)
        self.beta, self.versions = beta, tuple(sorted(thresholds))
        self.initial_potential = self.potential(self.versions)
        self.mistakes = self.abstentions = self.n = self.clean_n = self.clean_abstentions = 0
        self.injected_n = self.injected_abstentions = 0
        self.pending: tuple[float, int | None] | None = None

    def potential(self, versions: tuple[float, ...]) -> float:
        """Disagreement has exactly max-minus-min mass under Uniform[0,1]."""
        return 1 + self.beta * (max(versions) - min(versions)) if versions else 0.0

    def prediction(self, x: float) -> int | None:
        """Compare branch potentials using a fixed tie break before label release."""
        branches = [tuple(h for h in self.versions if int(x >= h) == b) for b in (0, 1)]
        p0, p1 = (self.potential(v) for v in branches)
        return None if min(p0, p1) > 0.75 * self.potential(self.versions) else int(p1 > p0)

    def issue(self, x: float) -> int | None:
        """A second decision cannot overwrite an outstanding feedback obligation."""
        probability(x)
        if self.pending is not None:
            raise ValueError("unreleased_guard")
        prediction = self.prediction(x)
        self.pending = x, prediction
        return prediction

    def observe(self, label: int, injected: bool = False) -> None:
        """Regime tags count abstentions but never influence the learner's choice."""
        if self.pending is None or label not in (0, 1):
            raise ValueError("invalid_guard_release")
        x, prediction = self.pending
        surviving = tuple(h for h in self.versions if int(x >= h) == label)
        if not surviving:
            raise ValueError("unrealizable_label")
        self.n += 1
        self.clean_n += not injected
        self.injected_n += injected
        self.abstentions += prediction is None
        self.clean_abstentions += prediction is None and not injected
        self.injected_abstentions += prediction is None and injected
        if prediction is not None and prediction != label:
            self.mistakes += 1
            self.versions = surviving
        self.pending = None

    def clean_abstention_probability(self) -> float:
        """Integrate the piecewise-constant abstention rule exactly, not by sampling."""
        edges = sorted({0.0, 1.0, *self.versions})
        return math.fsum(
            b - a for a, b in zip(edges, edges[1:]) if self.prediction((a + b) / 2) is None
        )

    def summary(self) -> Json:
        """The pathwise mistake bound is separate from expected clean abstentions."""
        bound = math.log(self.initial_potential) / math.log(4 / 3)
        return dict(
            n=self.n,
            mistakes=self.mistakes,
            abstentions=self.abstentions,
            predictions=self.n - self.abstentions,
            mistake_rate=self.mistakes / max(1, self.n),
            abstention_rate=self.abstentions / max(1, self.n),
            clean_n=self.clean_n,
            clean_abstentions=self.clean_abstentions,
            injected_n=self.injected_n,
            injected_abstentions=self.injected_abstentions,
            mistake_bound=bound,
            mistake_bound_compliant=self.mistakes <= bound + 1e-12,
            expected_clean_abstention_bound=2 * self.clean_n / self.beta,
        )


class ModelShiftConformalAuditor:
    """Exact empirical distances detect score changes, without causal attribution.

    Inflating by the largest diagnostic is a bounded-score engineering choice;
    the model-shift paper motivates auditing, not this particular repair rule.
    """

    def __init__(self, reference: list[float], alpha: float = 0.1) -> None:
        probability(alpha, strict=True)
        if not reference:
            raise ValueError("empty_reference")
        for value in reference:
            probability(value)
        self.reference, self.alpha = sorted(reference), alpha

    def audit(self, shifted: list[float], base_margin: float = 0.5) -> Json:
        """KS uses both empirical CDFs; Wasserstein integrates their exact step gap."""
        probability(base_margin)
        if not shifted:
            raise ValueError("empty_shift")
        for value in shifted:
            probability(value)
        shifted = sorted(shifted)
        knots = sorted(set(self.reference + shifted))
        gaps = [
            abs(
                bisect_right(self.reference, x) / len(self.reference)
                - bisect_right(shifted, x) / len(shifted)
            )
            for x in knots
        ]
        ks = max(gaps)
        wasserstein = math.fsum(gaps[i] * (knots[i + 1] - knots[i]) for i in range(len(knots) - 1))
        drift = max(
            0.0, quantile(shifted, 1 - self.alpha) - quantile(self.reference, 1 - self.alpha)
        )
        return dict(
            ks=ks,
            wasserstein=wasserstein,
            quantile_drift=drift,
            base_margin=base_margin,
            adjusted_margin=min(1.0, base_margin + max(ks, wasserstein, drift)),
        )


class StreamingResidualQuantileOCP:
    """Forgetting RLS and projected pinball updates have constant stream memory.

    Identity initialization means a ridge prior discounted with the data.
    Current targets remain unavailable until issue has frozen prediction and q.
    """

    def __init__(
        self, dimension: int = 2, forgetting: float = 0.98, step: float = 0.03, alpha: float = 0.1
    ) -> None:
        probability(alpha, strict=True)
        if (
            type(dimension) is not int
            or dimension < 1
            or not math.isfinite(forgetting)
            or not 0 < forgetting <= 1
            or not math.isfinite(step)
            or step <= 0
        ):
            raise ValueError("invalid_ocp")
        self.dimension, self.forgetting, self.step, self.alpha = dimension, forgetting, step, alpha
        self.theta = [0.0] * dimension
        self.inverse = [[float(i == j) for j in range(dimension)] for i in range(dimension)]
        self.q = 0.5
        self.pending: tuple[list[float], float, float] | None = None

    def issue(self, x: list[float]) -> tuple[float, float]:
        """Copy features so caller mutations cannot rewrite the issued prediction."""
        if (
            self.pending is not None
            or len(x) != self.dimension
            or not all(math.isfinite(v) for v in x)
        ):
            raise ValueError("invalid_ocp_issue")
        prediction = math.fsum(a * b for a, b in zip(x, self.theta, strict=True))
        self.pending = list(x), prediction, self.q
        return prediction, self.q

    def observe(self, target: float) -> float:
        """Sherman-Morrison updates normal equations; pinball uses pre-update residuals."""
        if self.pending is None or not math.isfinite(target):
            raise ValueError("invalid_ocp_release")
        x, prediction, q = self.pending
        px = [math.fsum(a * b for a, b in zip(row, x, strict=True)) for row in self.inverse]
        denominator = self.forgetting + math.fsum(a * b for a, b in zip(x, px, strict=True))
        gain = [v / denominator for v in px]
        self.theta = [w + k * (target - prediction) for w, k in zip(self.theta, gain, strict=True)]
        self.inverse = [
            [(v - gain[i] * px[j]) / self.forgetting for j, v in enumerate(row)]
            for i, row in enumerate(self.inverse)
        ]
        residual = abs(target - prediction)
        self.q = max(0.0, q + self.step * ((residual > q) - self.alpha))
        self.pending = None
        return residual


def controls() -> Json:
    """Paired seeded experiments exercise the mechanisms without requiring a win."""
    injection_rows, shift_rows, stream_rows = [], [], []
    for regime in ("clean", "adaptive_injections"):
        print(f"[exp9775] phase=injection_before regime={regime}", flush=True)
        for beta in (0.5, 2.0, 16.0):
            for seed in (SEED, SEED + 1, SEED + 2):
                rng, guard = random.Random(seed), AdversarialInjectionAbstentionGuard(beta)
                target_threshold = (0.25, 0.5, 0.75)[seed - SEED]
                probabilities = []
                for t in range(256):
                    injected = regime == "adaptive_injections" and t % 3 == 0
                    x = rng.random()
                    if injected:
                        probes = [i / 100 for i in range(101)]
                        x = max(
                            probes,
                            key=lambda z: (
                                guard.prediction(z) is not None
                                and guard.prediction(z) != int(z >= target_threshold),
                                guard.prediction(z) is None,
                            ),
                        )
                    probabilities.append(guard.clean_abstention_probability())
                    guard.issue(x)
                    guard.observe(int(x >= target_threshold), injected)
                summary = guard.summary()
                injection_rows.append(
                    dict(
                        regime=regime,
                        beta=beta,
                        seed=seed,
                        **summary,
                        max_clean_abstention_probability=max(probabilities),
                        passed=summary["mistake_bound_compliant"]
                        and summary["predictions"] > 0
                        and max(probabilities) <= 2 / beta + 1e-12,
                    )
                )
        print(f"[exp9775] phase=injection_after regime={regime}", flush=True)
    for seed in (SEED, SEED + 1, SEED + 2):
        reference = [random.Random(seed + i).random() * 0.6 for i in range(256)]
        auditor = ModelShiftConformalAuditor(reference)
        for configuration, shifted in (
            ("matched", reference),
            ("runtime", [min(1, x + 0.1) for x in reference]),
            ("policy", [min(1, x + 0.25) for x in reference]),
            ("quantization", [round(x * 4) / 4 for x in reference]),
        ):
            audit = auditor.audit(shifted)
            shift_rows.append(
                dict(
                    configuration=configuration,
                    seed=seed,
                    n=len(shifted),
                    **audit,
                    passed=audit["adjusted_margin"] >= audit["base_margin"]
                    and (configuration != "matched" or audit["ks"] == 0),
                )
            )
    print("[exp9775] phase=shift_after", flush=True)
    for kind in ("stationary", "gradual", "abrupt", "recurring"):
        print(f"[exp9775] phase=stream_before kind={kind}", flush=True)
        for seed in (SEED, SEED + 1, SEED + 2):
            rng, model = random.Random(seed), StreamingResidualQuantileOCP()
            history: list[float] = []
            hits, baseline_hits, widths, baseline_widths = [], [], [], []
            for t in range(768):
                x = rng.uniform(-1, 1)
                drift = (
                    0.0
                    if kind == "stationary"
                    else t / 768
                    if kind == "gradual"
                    else float(t >= 384)
                    if kind == "abrupt"
                    else float((t // 192) % 2)
                )
                target = (0.3 + drift) + (0.7 - drift) * x + rng.gauss(0, 0.12 + 0.12 * drift)
                prediction, q = model.issue([1.0, x])
                baseline_q = (
                    sorted(history[-32:])[math.ceil(33 * 0.9) - 1] if len(history) >= 32 else 4.0
                )
                residual = model.observe(target)
                history.append(residual)
                if t >= 64:
                    hits.append(residual <= q)
                    baseline_hits.append(residual <= baseline_q)
                    widths.append(2 * q)
                    baseline_widths.append(2 * baseline_q)
            stream_rows.append(
                dict(
                    stream=kind,
                    seed=seed,
                    n=len(hits),
                    coverage=sum(hits) / len(hits),
                    fixed_window_coverage=sum(baseline_hits) / len(hits),
                    mean_width=math.fsum(widths) / len(hits),
                    fixed_window_mean_width=math.fsum(baseline_widths) / len(hits),
                    released_residual_checksum=math.fsum(history),
                    passed=all(math.isfinite(v) and v >= 0 for v in widths + baseline_widths),
                )
            )
        print(f"[exp9775] phase=stream_after kind={kind}", flush=True)
    return dict(injection_rows=injection_rows, shift_rows=shift_rows, stream_rows=stream_rows)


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
        len(versions) != 27
        or len(set(versions)) != 27
        or len(utilities) != 27
        or any(not row or not all(math.isfinite(v) for v in row) for row in utilities)
    ):
        raise ValueError("invalid_elo_archive")
    print("[exp9775] phase=conformal_elo_before", flush=True)
    rng = random.Random(SEED)
    strength = [math.fsum(row) / len(row) for row in utilities]
    pairs = [(i, j) for i in range(27) for j in range(i + 1, 27)]
    matchups: list[Json] = []
    for i, j in pairs:
        p = logistic((strength[i] - strength[j]) / 0.8)
        wins = sum(rng.random() < p for _ in range(64))
        matchups.append(
            dict(player_a=versions[i], player_b=versions[j], wins_a=wins, wins_b=64 - wins)
        )
    fitted = [0.0] * 27
    for _ in range(160):
        gradient = [0.0] * 27
        for (i, j), row in zip(pairs, matchups, strict=True):
            error = row["wins_a"] / 64 - logistic(fitted[i] - fitted[j])
            gradient[i] += error
            gradient[j] -= error
        fitted = [v + 0.1 * g / 26 for v, g in zip(fitted, gradient, strict=True)]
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
    print("[exp9775] phase=conformal_elo_after", flush=True)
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
        passed=len(matchups) == 351 and all(math.isfinite(r["elo"]) for r in ratings),
    )


class Policy:
    """Apply the new controllers to bounded candidate-risk proxies and legal turns.

    Proxy labels classify energy risks, not unknown future match outcomes.
    Abstention selects the legal minimum-energy fallback. This is deployment
    plumbing for the CPU budget check and does not establish an arena gain.
    """

    def __init__(self) -> None:
        self.guard, self.ocp = AdversarialInjectionAbstentionGuard(), StreamingResidualQuantileOCP()
        self.risks: list[float] = []
        self.last_risk, self.last_utility = 0.5, 0.0

    def decide(self, obs: Json, hello: Json) -> Json:
        """Only preceding proxy releases calibrate the current candidate shortlist."""
        clean = eb.sanitize_observation(obs)
        turns = eb.generate_candidate_turns(clean)
        params = eb.default_energy_params()
        energies = [
            float(eb.score_candidate_energy(eb.extract_candidate_features(clean, t), params))
            for t in turns
        ]
        risks = [logistic(e) for e in energies]
        prediction, radius = self.ocp.issue([1.0, self.last_risk])
        audit = ModelShiftConformalAuditor(self.risks[:32] or [0.5]).audit(
            self.risks[-32:] or [0.5]
        )
        threshold = min(1.0, max(0.0, prediction + radius + audit["adjusted_margin"]))
        proposed = min(range(len(turns)), key=lambda i: energies[i])
        decision = self.guard.issue(risks[proposed])
        eligible = [i for i, risk in enumerate(risks) if decision == 0 and risk <= threshold]
        index = min(eligible or range(len(turns)), key=lambda i: energies[i])
        self.guard.observe(int(risks[proposed] >= 0.5))
        self.ocp.observe(risks[index])
        self.risks = [*self.risks, risks[index]][-64:]
        self.last_risk, self.last_utility = risks[index], -energies[index]
        return dict(turns[index])
