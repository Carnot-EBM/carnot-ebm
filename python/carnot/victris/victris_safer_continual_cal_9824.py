"""REQ-VICTRIS-9824: offline SAFER, labeled calibration replay and shift guards.

These CPU controllers adapt the cited calibration mechanisms to legal actions.
Their guarantees require fixed scores and exchangeable held-out cases within a
regime. Synthetic energy labels and guard intersections do not certify arena
strength or adversarial coverage. No model training or gradient steps occur.
"""

from __future__ import annotations

from collections import OrderedDict, deque
from collections.abc import Callable
import math
import random
from typing import Any

from scipy.special import betaincinv

from carnot.victris import energy_bot as eb
from carnot.victris import scrc_ocpq_tecp_9811 as v30

Json = dict[str, Any]
Cases = list[tuple[str, list[float | None]]]
SEED = 830824


def score(value: float) -> None:
    """Invalid scores must fail before a calibration certificate can change."""
    if not math.isfinite(value) or value < 0:
        raise ValueError("invalid_score")


def clopper_pearson_upper(errors: int, n: int, delta: float) -> float:
    """Invert the binomial tail exactly, retaining one for absent/full errors."""
    v30.probability(delta, strict=True)
    if type(errors) is not int or type(n) is not int or not 0 <= errors <= n:
        raise ValueError("invalid_counts")
    return 1.0 if errors == n else float(betaincinv(errors + 1, n - errors, 1 - delta))


class SaferClopperPearsonController:
    """SAFER equations 4/6/13 adapted to finite legal candidate budgets.

    A simultaneous CP certificate selects the minimum sampling budget. A
    disjoint fold then controls exclusion of every admissible candidate using
    the CRC corrected empirical loss. This separates sampling failure from
    filtering failure; neither certificate proves the chosen singleton safe.
    """

    def __init__(
        self,
        alpha: float = 0.1,
        beta: float = 0.1,
        delta: float = 0.05,
        budgets: tuple[int, ...] = (1, 2, 4),
    ) -> None:
        for value in (alpha, beta, delta):
            v30.probability(value, strict=True)
        if (
            not budgets
            or any(type(b) is not int or b < 1 for b in budgets)
            or tuple(sorted(set(budgets))) != budgets
        ):
            raise ValueError("invalid_budgets")
        self.alpha, self.beta, self.delta, self.budgets = alpha, beta, delta, budgets
        self.certificate: Json = dict(certified=False)

    def calibrate(self, sampling: Cases, filtering: Cases) -> Json:
        """Disjoint identities prevent budget selection from reusing CRC labels."""
        identities: set[str] = set()
        for identity, values in [*sampling, *filtering]:
            if not identity or identity in identities or len(values) != self.budgets[-1]:
                raise ValueError("duplicate_or_invalid_case")
            identities.add(identity)
            for value in values:
                if value is not None:
                    score(value)
        cert: Json = dict(certified=False, risk_upper_bound=1.0, sampling_n=len(sampling))
        for budget in self.budgets:
            errors = sum(all(s is None for s in values[:budget]) for _, values in sampling)
            upper = clopper_pearson_upper(errors, len(sampling), self.delta / len(self.budgets))
            if upper > self.alpha:
                continue
            accepted = [
                min(s for s in values[:budget] if s is not None)
                for _, values in filtering
                if any(s is not None for s in values[:budget])
            ]
            rank = math.ceil((len(accepted) + 1) * (1 - self.beta))
            cert.update(
                sampling_budget=budget,
                risk_upper_bound=upper,
                sampling_errors=errors,
                accepted_n=len(accepted),
                finite_sample_rank=rank,
                allocated_delta=self.delta / len(self.budgets),
            )
            if rank <= len(accepted):
                threshold = sorted(accepted)[rank - 1]
                corrected = (sum(s > threshold for s in accepted) + 1) / (len(accepted) + 1)
                cert.update(
                    certified=corrected <= self.beta,
                    filter_threshold=threshold,
                    crc_corrected_risk=corrected,
                )
            break
        self.certificate = cert
        return dict(cert)

    def prediction_set(self, candidates: list[float]) -> list[int]:
        """Deployment sees scores only; absent calibration abstains."""
        for value in candidates:
            score(value)
        cert = self.certificate
        return (
            [
                i
                for i, value in enumerate(candidates[: cert["sampling_budget"]])
                if value <= cert["filter_threshold"]
            ]
            if cert["certified"]
            else []
        )


class ContinualCalibrationReplayBuffer:
    """Keep labeled held-out examples so changed mechanisms can be rescored.

    Regimes represent opponent, board and pressure context. FIFO examples and
    LRU regimes bound total storage; cached quantiles are bound to a scorer
    version and invalidated on insertion. Exact Mondrian validity requires
    within-regime exchangeability and a scorer not trained on these examples.
    """

    def __init__(self, capacity: int = 127, max_regimes: int = 8, alpha: float = 0.1) -> None:
        v30.probability(alpha, strict=True)
        if any(type(v) is not int or v < 1 for v in (capacity, max_regimes)):
            raise ValueError("invalid_capacity")
        self.capacity, self.max_regimes, self.alpha = capacity, max_regimes, alpha
        self.buffers: OrderedDict[str, deque[tuple[str, float, int]]] = OrderedDict()
        self.calibrations: dict[str, tuple[str, float]] = {}

    def add(self, regime: str, identity: str, feature: float, label: int) -> None:
        """Only released calibration labels enter memory; additions stale the fit."""
        score(feature)
        if not regime or not identity or type(label) is not int or label not in (0, 1):
            raise ValueError("invalid_example")
        if any(identity == row[0] for rows in self.buffers.values() for row in rows):
            raise ValueError("duplicate_retained_identity")
        if regime not in self.buffers:
            if len(self.buffers) == self.max_regimes:
                evicted, _ = self.buffers.popitem(last=False)
                self.calibrations.pop(evicted, None)
            self.buffers[regime] = deque(maxlen=self.capacity)
        self.buffers.move_to_end(regime)
        self.buffers[regime].append((identity, feature, label))
        self.invalidate(regime)

    def invalidate(self, regime: str) -> None:
        """A drift alarm can withdraw thresholds without discarding labeled cases."""
        self.calibrations.pop(regime, None)

    def recalibrate(
        self, regime: str, scorer: Callable[[float, int], float], version: str
    ) -> float:
        """Recompute scores, rather than replaying stale scalar nonconformities."""
        values = [scorer(x, y) for _, x, y in self.buffers.get(regime, [])]
        radius = float(v30.split_quantile(values, self.alpha))
        if regime in self.buffers:
            self.calibrations[regime] = version, radius
        return radius

    def quantile(self, regime: str, version: str) -> float:
        """A missing regime or changed scorer gets full support until refitted."""
        if regime in self.buffers:
            self.buffers.move_to_end(regime)
        fitted_version, radius = self.calibrations.get(regime, ("", math.inf))
        return radius if fitted_version == version else math.inf


class ConformityScoreShiftGuard:
    """Condition-aware diagnostic motivated by arXiv:2609.04445.

    Context changes and paired solo/context displacement trigger immediately;
    a two-sample CDF diagnostic also catches window-level score movement.
    The latch needs fresh labeled condition-specific calibration to clear.
    Repeated monitoring is heuristic, with no anytime false-alarm guarantee.
    """

    def __init__(self, window: int = 16, tolerance: float = 0.25, delta: float = 0.05) -> None:
        v30.probability(delta, strict=True)
        score(tolerance)
        if type(window) is not int or window < 1:
            raise ValueError("invalid_window")
        self.window, self.tolerance, self.delta = window, tolerance, delta
        self.reference: list[float] = []
        self.recent: deque[float] = deque(maxlen=window)
        self.condition, self.reason, self.latched = "", "uncalibrated", True

    def calibrate(self, condition: str, labeled_scores: list[float]) -> bool:
        """Call only after released-label replay under this exact condition."""
        if not condition:
            raise ValueError("invalid_condition")
        for value in labeled_scores:
            score(value)
        self.reference, self.condition = list(labeled_scores), condition
        self.recent.clear()
        self.latched = len(labeled_scores) < self.window
        self.reason = "insufficient_calibration" if self.latched else "stable"
        return not self.latched

    def assess(self, condition: str, solo_score: float, context_score: float) -> Json:
        """Freeze the fallback decision before any new outcome is released."""
        score(solo_score)
        score(context_score)
        if condition != self.condition:
            self.latched, self.reason = True, "condition_change"
        elif abs(solo_score - context_score) > self.tolerance:
            self.latched, self.reason = True, "paired_score_shift"
        self.recent.append(context_score)
        distance = 0.0
        if not self.latched and len(self.recent) == self.window:
            distance = max(
                abs(
                    sum(s <= t for s in self.reference) / len(self.reference)
                    - sum(s <= t for s in self.recent) / self.window
                )
                for t in [*self.reference, *self.recent]
            )
            cutoff = math.sqrt(math.log(4 / self.delta) / (2 * len(self.reference))) + math.sqrt(
                math.log(4 / self.delta) / (2 * self.window)
            )
            if distance > cutoff:
                self.latched, self.reason = True, "score_cdf_shift"
        return dict(fallback=self.latched, reason=self.reason, cdf_distance=distance)


def controls() -> Json:
    """Audit fresh independent synthetic labels without treating them as games."""
    safer_rows, replay_rows, shift_rows = [], [], []
    for seed in (SEED, SEED + 1, SEED + 2):
        print(f"[exp9824] phase=controls seed={seed}", flush=True)
        rng, audit = random.Random(seed), random.Random(seed + 1000)

        def draw(prefix: str, count: int, generator: random.Random) -> Cases:
            return [
                (
                    f"{prefix}:{i}",
                    [
                        generator.uniform(0.1, 0.4) if generator.random() < 0.8 else None
                        for _ in range(4)
                    ],
                )
                for i in range(count)
            ]

        safer = SaferClopperPearsonController()
        cert = safer.calibrate(draw("sample", 255, rng), draw("filter", 255, rng))
        evaluated = draw("eval", 512, audit)
        threshold, budget = cert["filter_threshold"], cert["sampling_budget"]
        misses = sum(
            not any(s is not None and s <= threshold for s in values[:budget])
            for _, values in evaluated
        )
        cp = clopper_pearson_upper(0, 20, 0.05)
        hoeffding = math.sqrt(math.log(1 / 0.05) / 40)
        safer_rows.append(
            dict(
                seed=seed,
                certificate=cert,
                evaluation_n=512,
                missed_n=misses,
                empirical_miscoverage=misses / 512,
                small_set_cp_upper=cp,
                small_set_hoeffding_upper=hoeffding,
                passed=cert["certified"] and cp < hoeffding and 0 < misses < 512,
            )
        )
        buffer = ContinualCalibrationReplayBuffer()
        for regime in ("board_low|solo", "board_high|pressure"):
            for i in range(127):
                buffer.add(regime, f"{regime}:{i}", rng.random() * 0.2, int(rng.random() < 0.1))
        for step, offset in enumerate((0.0, 0.35, 0.7)):
            for regime in list(buffer.buffers):
                stale = buffer.quantile(regime, str(max(0, step - 1)))
                radius = buffer.recalibrate(regime, lambda x, y: x + 0.1 * y + offset, str(step))
                fresh = [
                    audit.random() * 0.2 + 0.1 * int(audit.random() < 0.1) + offset
                    for _ in range(512)
                ]
                covered = sum(s <= radius for s in fresh)
                stale_covered = sum(s <= stale for s in fresh)
                replay_rows.append(
                    dict(
                        seed=seed,
                        regime=regime,
                        adaptation_step=step,
                        calibration_n=127,
                        evaluation_n=512,
                        radius=radius,
                        covered_n=covered,
                        stale_covered_n=stale_covered,
                        empirical_coverage=covered / 512,
                        passed=covered / 512 >= 0.75 and len(buffer.buffers[regime]) <= 127,
                    )
                )
        guard = ConformityScoreShiftGuard()
        guard.calibrate("solo", [0.1] * 127)
        stable = [guard.assess("solo", 0.1, 0.1)["fallback"] for _ in range(32)]
        attacked = guard.assess("pressure", 0.1, 0.8)
        still_latched = guard.assess("solo", 0.1, 0.1)["fallback"]
        guard.calibrate("pressure", [0.8] * 127)
        recovered = guard.assess("pressure", 0.8, 0.8)
        shift_rows.append(
            dict(
                seed=seed,
                stable_n=32,
                stable_fallbacks=sum(stable),
                attack_reason=attacked["reason"],
                immediate_fallback=attacked["fallback"],
                latched=still_latched,
                recovered=not recovered["fallback"],
                passed=not any(stable)
                and attacked["fallback"]
                and still_latched
                and not recovered["fallback"],
            )
        )
    return dict(safer_rows=safer_rows, replay_rows=replay_rows, shift_rows=shift_rows)


def conformal_elo(versions: list[str], utilities: list[list[float]]) -> Json:
    """Predict future synthetic 64-match blocks, not latent arena strength.

    All 465 pairings use archived utility differences without generation bonuses.
    Bradley-Terry fitting, conformal calibration and evaluation use independent
    random streams. Each interval has marginal per-generation scope only.
    """
    if (
        len(versions) != 31
        or len(set(versions)) != 31
        or len(utilities) != 31
        or any(not row or any(not math.isfinite(v) for v in row) for row in utilities)
    ):
        raise ValueError("invalid_elo_archive")
    print("[exp9824] phase=conformal_elo_before", flush=True)
    strengths = [math.fsum(row) / len(row) for row in utilities]
    rng = random.Random(SEED + 5000)
    pairs = [(i, j) for i in range(31) for j in range(i + 1, 31)]
    matchups = [
        dict(
            player_a=versions[i],
            player_b=versions[j],
            wins_a=sum(
                rng.random() < v30.logistic((strengths[i] - strengths[j]) / 0.8) for _ in range(64)
            ),
            n=64,
        )
        for i, j in pairs
    ]
    fitted = [0.0] * 31
    for _ in range(120):
        gradient = [0.0] * 31
        for (i, j), row in zip(pairs, matchups, strict=True):
            error = float(row["wins_a"]) / 64 - v30.logistic(fitted[i] - fitted[j])
            gradient[i] += error
            gradient[j] -= error
        fitted = [v + 0.1 * g / 30 for v, g in zip(fitted, gradient, strict=True)]
    calibration: list[Json] = []
    evaluation: list[Json] = []
    ratings: list[Json] = []
    cal_rng, eval_rng = random.Random(SEED + 6000), random.Random(SEED + 7000)
    for i, version in enumerate(versions):
        opponents = [j for j in range(31) if j != i]
        actual = (
            math.fsum(v30.logistic((strengths[i] - strengths[j]) / 0.8) for j in opponents) / 30
        )
        center = (
            64 * math.fsum(v30.logistic(fitted[i] - fitted[j]) for j in opponents) / 30 + 0.5
        ) / 65
        cal = [(sum(cal_rng.random() < actual for _ in range(64)) + 0.5) / 65 for _ in range(127)]
        test = [(sum(eval_rng.random() < actual for _ in range(64)) + 0.5) / 65 for _ in range(256)]
        radius = v30.split_quantile([abs(y - center) for y in cal], 0.1)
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
                evaluation_n=256,
            )
        )
        calibration.extend(
            dict(case_id=f"cal:{i}:{k}", version=version, value=y) for k, y in enumerate(cal)
        )
        evaluation.extend(
            dict(case_id=f"eval:{i}:{k}", version=version, value=y) for k, y in enumerate(test)
        )
    print("[exp9824] phase=conformal_elo_after", flush=True)
    return dict(
        evidence_scope="offline_synthetic_elo_not_arena_strength",
        ratings=ratings,
        matchups=matchups,
        calibration_traces=calibration,
        evaluation_traces=evaluation,
        calibration_seed=SEED + 6000,
        evaluation_seed=SEED + 7000,
        calibration_n=31 * 127,
        evaluation_n=31 * 256,
        block_size=64,
        interval_assumption="IID future smoothed 64-match blocks; marginal per generation, not latent-strength CI",
        passed=len(matchups) == 465 and all(math.isfinite(r["elo"]) for r in ratings),
    )


class Policy:
    """Compose the frozen v30 policy with conservative v31 action filters.

    Offline proxy calibration exercises integration only. Unknown conditions or
    missing fresh calibration always return the legal minimum-energy fallback.
    All three new modules participate; no joint singleton risk theorem is claimed.
    """

    def __init__(self) -> None:
        self.base, self.safer = v30.Policy(), SaferClopperPearsonController()
        self.replay, self.shift = ContinualCalibrationReplayBuffer(), ConformityScoreShiftGuard()
        self.safer.calibrate(
            [(f"s:{i}", [0.1] * 4) for i in range(127)], [(f"f:{i}", [0.4] * 4) for i in range(127)]
        )
        for i in range(127):
            self.replay.add("solo", f"p:{i}", i / 127, 0)
        self.replay.recalibrate("solo", lambda x, y: x, "v31")
        self.shift.calibrate("solo", [i / 127 for i in range(127)])
        self.last_utility = 0.0
        self.routes: list[str] = []

    def decide(self, obs: Json, hello: Json) -> Json:
        """Score first, check pressure, and preserve a legal action on abstention."""
        inherited = self.base.decide(obs, hello)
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
        risks = [v30.logistic(e) for e in energies]
        best = min(range(len(turns)), key=lambda i: energies[i])
        condition = str(obs.get("calibration_regime", "unknown_opponent_board"))
        context_risk = float(obs.get("context_risk", risks[best]))
        alarm = self.shift.assess(condition, risks[best], context_risk)
        if alarm["fallback"]:
            self.replay.invalidate(condition)
        eligible = self.safer.prediction_set(risks)
        radius = self.replay.quantile(condition, "v31")
        use_inherited = not alarm["fallback"] and any(
            turns[i] == inherited and risks[i] <= radius for i in eligible
        )
        chosen = turns.index(inherited) if use_inherited else best
        self.routes.append("guarded" if use_inherited else "fallback")
        self.last_utility = -energies[chosen]
        return dict(turns[chosen])
