"""REQ-VICTRIS-9837: released-label local, optimistic and retrospective calibration.

LACI uses corrected citation 2611.37953; 2611.36016 is unrelated. COP implements
2512.07770 equations 4/5 without projecting the primary radius. RetroAdj uses
an intercept-only linear smoother, not general KRR. Composing these diagnostics
with legal actions does not establish singleton safety or arena strength.
"""

from __future__ import annotations

from collections import deque
import importlib
import math
import random
import time
from typing import Any

from carnot.victris import energy_bot as eb
from carnot.victris import victris_safer_continual_cal_9824 as v31

Json = dict[str, Any]
SEED = 831837


def finite(value: float) -> None:
    """Reject invalid observations before changing calibration memory."""
    if not math.isfinite(value):
        raise ValueError("nonfinite_value")


def settings(alpha: float, rate: float, window: int, minimum: int = 1) -> None:
    """Validate adaptation controls so empty memory and invalid steps cannot slip in."""
    if not 0 < alpha < 1 or not math.isfinite(rate) or rate <= 0:
        raise ValueError("invalid_adaptation")
    if type(window) is not int or window < minimum:
        raise ValueError("invalid_window")


def quantile(values: list[float], alpha: float) -> float:
    """Finite-sample ranks keep full/empty support instead of clipping adaptive levels."""
    for value in values:
        finite(value)
    if alpha <= 0 or not values:
        return math.inf
    if alpha >= 1:
        return -math.inf
    rank = math.ceil((len(values) + 1) * (1 - alpha))
    return sorted(values)[rank - 1] if rank <= len(values) else math.inf


class LACI:
    """Track operational errors and compute equations 24/25 with constant memory.

    Two exponential accumulators exactly retain the full weighted error history.
    A zero weight denominator uses the current ACI error; partial warmup windows
    use their available labels. These conventions are explicit adaptations.
    """

    def __init__(self, window: int = 16, alpha: float = 0.1, gamma: float = 0.02) -> None:
        settings(alpha, gamma, window)
        self.alpha, self.gamma, self.level = alpha, gamma, alpha
        self.errors: deque[int] = deque(maxlen=window)
        self.n = self.misses = 0
        self.numerator = self.denominator = 0.0

    def record(self, covered: bool) -> Json:
        """Local undercoverage receives more weight than an isolated historical miss."""
        if type(covered) is not bool:
            raise ValueError("invalid_coverage_indicator")
        error = int(not covered)
        self.errors.append(error)
        self.n += 1
        self.misses += error
        local = sum(self.errors) / len(self.errors)
        excess = max(0.0, local - self.alpha)
        self.numerator = 0.95 * self.numerator + excess * error
        self.denominator = 0.95 * self.denominator + excess
        weighted = self.numerator / self.denominator if self.denominator else float(error)
        self.level += self.gamma * (self.alpha - weighted)
        return dict(
            local_miscoverage=local,
            global_miscoverage=self.misses / self.n,
            weighted_error=weighted,
            adaptive_level=self.level,
        )


class COP:
    """Keep OGD feedback intact while refining the next radius with a past-score CDF.

    An alarm sets the optimistic hint to zero. Scores lie in [0,1], hints are
    bounded by eta, and the primary radius is unprojected. Thus its telescoping
    error identity survives inaccurate CDFs. It is a long-run statement only.
    """

    def __init__(
        self, alpha: float = 0.1, eta: float = 0.1, scale: float = 1.0, window: int = 32
    ) -> None:
        settings(alpha, eta, window)
        if not 0 <= scale <= 1:
            raise ValueError("invalid_scale")
        self.alpha, self.eta, self.scale = alpha, eta, scale
        self.primary = 0.5
        self.scores: deque[float] = deque(maxlen=window)
        self.pending: float | None = None

    def predict(self, alarm: bool = False) -> float:
        """Freeze the issued radius before accepting the next label."""
        if self.pending is not None:
            raise ValueError("pending_prediction")
        cdf = sum(s <= self.primary for s in self.scores) / len(self.scores) if self.scores else 0.9
        hint = 0.0 if alarm or not self.scores else self.eta * self.scale * (cdf - (1 - self.alpha))
        self.pending = self.primary - hint
        return self.pending

    def release(self, value: float) -> int:
        """Update from the issued interval, never from a hindsight-refined threshold."""
        finite(value)
        if not 0 <= value <= 1:
            raise ValueError("score_out_of_support")
        if self.pending is None:
            raise ValueError("no_pending_prediction")
        error = int(value > self.pending)
        self.primary += self.eta * (error - self.alpha)
        self.scores.append(value)
        self.pending = None
        return error


class RetrospectiveOCP:
    """Recompute exact LOO residuals for a rolling intercept-only linear smoother.

    Its hat diagonal is 1/n, so (y-mean)/(1-1/n) is the exact LOO residual.
    Jackknife+ endpoints use the corresponding LOO means and corrected ranks.
    This specialization avoids claiming the paper's full KRR implementation.
    """

    def __init__(self, window: int = 31, alpha: float = 0.1, gamma: float = 0.02) -> None:
        settings(alpha, gamma, window, 2)
        self.alpha, self.gamma, self.level = alpha, gamma, alpha
        self.values: deque[float] = deque(maxlen=window)
        self.residuals: list[float] = []
        self.pending: tuple[float, float] | None = None

    def predict(self) -> tuple[float, float]:
        """LOO predictions use only released labels and exclude their own response."""
        if self.pending is not None:
            raise ValueError("pending_prediction")
        n = len(self.values)
        if self.level >= 1:
            self.pending = math.inf, -math.inf
        elif n < 2 or self.level <= 0:
            self.pending = -math.inf, math.inf
        else:
            total = math.fsum(self.values)
            means = [(total - y) / (n - 1) for y in self.values]
            self.pending = (
                -quantile([-m + r for m, r in zip(means, self.residuals, strict=True)], self.level),
                quantile([m + r for m, r in zip(means, self.residuals, strict=True)], self.level),
            )
        return self.pending

    def release(self, value: float) -> int:
        """A new label realigns all retained residuals, not just the newest one."""
        finite(value)
        if self.pending is None:
            raise ValueError("no_pending_prediction")
        error = int(not self.pending[0] <= value <= self.pending[1])
        self.level += self.gamma * (self.alpha - error)
        self.values.append(value)
        n = len(self.values)
        mean = math.fsum(self.values) / n
        self.residuals = [abs((y - mean) / (1 - 1 / n)) for y in self.values] if n > 1 else []
        self.pending = None
        return error


def shift_fixtures() -> list[Json]:
    """Measure local errors, CDF hints and residual realignment on causal streams.

    Each generation replays independent noise under the same four shift shapes;
    the generation number changes seeds only, never grants a utility bonus.
    Measurements describe diagnostics, without asserting a universal gain.
    """
    rows: list[Json] = []
    for generation in range(1, 33):
        for regime in ("stable", "abrupt", "gradual", "recurrent"):
            rng = random.Random(SEED + generation)
            local, cop, retro = LACI(), COP(), RetrospectiveOCP()
            trace, shrink, alarms = [], 0, 0
            for step in range(96):
                alarm = bool(local.errors and sum(local.errors) / len(local.errors) > 0.25)
                primary, radius, interval = cop.primary, cop.predict(alarm), retro.predict()
                offset = {
                    "stable": 0.0,
                    "abrupt": 0.55 * (step >= 32),
                    "gradual": 0.55 * step / 95,
                    "recurrent": 0.55 * ((step // 24) % 2),
                }[regime]
                value = 0.15 + offset + rng.uniform(-0.08, 0.08)
                shrink += int(radius < primary)
                alarms += int(alarm)
                old = list(retro.residuals)
                error = cop.release(value)
                diagnostic = local.record(not bool(error))
                retro_error = retro.release(value)
                trace.append(
                    dict(
                        step=step,
                        released_after_prediction=True,
                        value=value,
                        primary=primary,
                        radius=radius,
                        alarm=alarm,
                        error=error,
                        retro_error=retro_error,
                        retro_interval=[v if math.isfinite(v) else None for v in interval],
                        residuals_changed=old != retro.residuals,
                        **diagnostic,
                    )
                )
            identity_error = abs(
                cop.primary - 0.5 - cop.eta * (cop.alpha * -96 + sum(t["error"] for t in trace))
            )
            rows.append(
                dict(
                    generation=generation,
                    regime=regime,
                    evaluation_n=96,
                    cop_shrunk_n=shrink,
                    adversarial_fallback_n=alarms,
                    max_local_miscoverage=max(t["local_miscoverage"] for t in trace),
                    global_miscoverage=local.misses / local.n,
                    retro_miscoverage=sum(t["retro_error"] for t in trace) / 96,
                    retro_realignments=sum(t["residuals_changed"] for t in trace),
                    cop_identity_error=identity_error,
                    trace=trace,
                    passed=identity_error < 1e-10 and len(retro.values) == 31,
                )
            )
        if generation % 8 == 0:
            print(f"[exp9837] phase=shift_fixtures generation={generation}/32", flush=True)
    return rows


class Policy:
    """Compose frozen v31 decisions with released-feedback diagnostics.

    A local alarm or missing labels preserves a legal minimum-energy fallback.
    Feedback is a bounded proxy during fixtures; arena rewards remain explicitly
    identified as rewards, not certified action-risk labels.
    """

    def __init__(self) -> None:
        self.base, self.laci, self.cop, self.retro = v31.Policy(), LACI(), COP(), RetrospectiveOCP()
        self.last_utility = 0.0
        self.routes: list[str] = []

    def decide(self, obs: Json, hello: Json) -> Json:
        """Freeze both calibrators before choosing among legal candidates."""
        inherited = self.base.decide(obs, hello)
        clean = eb.sanitize_observation(obs)
        turns = eb.generate_candidate_turns(clean)
        energies = [
            float(
                eb.score_candidate_energy(
                    eb.extract_candidate_features(clean, turn), eb.default_energy_params()
                )
            )
            for turn in turns
        ]
        best = min(range(len(turns)), key=lambda i: energies[i])
        alarm = not self.laci.errors or sum(self.laci.errors) / len(self.laci.errors) > 0.25
        radius, interval = self.cop.predict(alarm), self.retro.predict()
        use = not alarm and inherited in turns and radius >= 0 and interval[0] <= 0.5 <= interval[1]
        chosen = turns.index(inherited) if use else best
        self.routes.append("guarded" if use else "fallback")
        self.last_utility = -energies[chosen]
        return dict(turns[chosen])

    def observe(self, value: float) -> None:
        """Release feedback only after the action and its intervals were fixed."""
        error = self.cop.release(value)
        self.retro.release(value)
        self.laci.record(not bool(error))


def live_matches() -> Json:
    """Use the established ArenaEnv API on untouched seeds when installed."""
    arena = importlib.import_module("arena_sim")
    rows, timings = [], []
    for opponent in ("ts-starter", "random"):
        for seed in range(10000, 10008):
            print(f"[exp9837] phase=heldout_before opponent={opponent} seed={seed}", flush=True)
            env, policy = arena.ArenaEnv(opponent), Policy()
            obs, _ = env.reset(seed=seed)
            ended, count, heartbeat = False, 0, time.monotonic()
            try:
                while not ended:
                    started = time.perf_counter_ns()
                    turn = policy.decide(obs, getattr(env, "_hello", {}))
                    timings.append((time.perf_counter_ns() - started) / 1e6)
                    obs, reward, term, trunc, info = env.step(dict(turn, tick=obs["tick"]))
                    policy.observe(v31.v30.logistic(-float(reward)))
                    ended, count = term or trunc, count + 1
                    if time.monotonic() - heartbeat >= 30:
                        print(f"[exp9837] phase=heldout_heartbeat tick={count}", flush=True)
                        heartbeat = time.monotonic()
                rows.append(
                    dict(opponent=opponent, seed=seed, result=info["end"]["result"], ticks=count)
                )
            finally:
                env.close()
            print(f"[exp9837] phase=heldout_after opponent={opponent} seed={seed}", flush=True)
    return dict(heldout_rows=rows, heldout_matches_played=len(rows), heldout_ticks_ms=timings)


def conformal_elo(versions: list[str], utilities: list[list[float]]) -> Json:
    """Predict future synthetic 64-match blocks, not latent arena strength.

    All 496 pairings use archived utility differences without generation bonuses.
    Bradley-Terry fitting, conformal calibration and evaluation use independent
    random streams. Each interval has marginal per-generation scope only.
    """
    if (
        len(versions) != 32
        or len(set(versions)) != 32
        or len(utilities) != 32
        or any(not row or any(not math.isfinite(v) for v in row) for row in utilities)
    ):
        raise ValueError("invalid_elo_archive")
    print("[exp9837] phase=conformal_elo_before", flush=True)
    strengths = [math.fsum(row) / len(row) for row in utilities]
    rng = random.Random(SEED + 5000)
    pairs = [(i, j) for i in range(32) for j in range(i + 1, 32)]
    matchups = [
        dict(
            player_a=versions[i],
            player_b=versions[j],
            wins_a=sum(
                rng.random() < v31.v30.logistic((strengths[i] - strengths[j]) / 0.8)
                for _ in range(64)
            ),
            n=64,
        )
        for i, j in pairs
    ]
    fitted = [0.0] * 32
    for _ in range(120):
        gradient = [0.0] * 32
        for (i, j), row in zip(pairs, matchups, strict=True):
            error = float(row["wins_a"]) / 64 - v31.v30.logistic(fitted[i] - fitted[j])
            gradient[i] += error
            gradient[j] -= error
        fitted = [v + 0.1 * g / 31 for v, g in zip(fitted, gradient, strict=True)]
    calibration: list[Json] = []
    evaluation: list[Json] = []
    ratings: list[Json] = []
    cal_rng, eval_rng = random.Random(SEED + 6000), random.Random(SEED + 7000)
    for i, version in enumerate(versions):
        if (i + 1) % 8 == 0:
            print(f"[exp9837] phase=conformal_elo generation={i + 1}/32", flush=True)
        opponents = [j for j in range(32) if j != i]
        actual = (
            math.fsum(v31.v30.logistic((strengths[i] - strengths[j]) / 0.8) for j in opponents) / 31
        )
        center = (
            64 * math.fsum(v31.v30.logistic(fitted[i] - fitted[j]) for j in opponents) / 31 + 0.5
        ) / 65
        cal = [(sum(cal_rng.random() < actual for _ in range(64)) + 0.5) / 65 for _ in range(63)]
        test = [(sum(eval_rng.random() < actual for _ in range(64)) + 0.5) / 65 for _ in range(128)]
        radius = v31.v30.split_quantile([abs(y - center) for y in cal], 0.1)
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
                evaluation_n=128,
            )
        )
        calibration.extend(
            dict(case_id=f"cal:{i}:{k}", version=version, value=y) for k, y in enumerate(cal)
        )
        evaluation.extend(
            dict(case_id=f"eval:{i}:{k}", version=version, value=y) for k, y in enumerate(test)
        )
    print("[exp9837] phase=conformal_elo_after", flush=True)
    return dict(
        evidence_scope="offline_synthetic_elo_not_arena_strength",
        ratings=ratings,
        matchups=matchups,
        calibration_traces=calibration,
        evaluation_traces=evaluation,
        calibration_seed=SEED + 6000,
        evaluation_seed=SEED + 7000,
        calibration_n=32 * 63,
        evaluation_n=32 * 128,
        block_size=64,
        interval_assumption="IID future smoothed 64-match blocks; marginal per generation, not latent-strength CI",
        passed=len(matchups) == 496 and all(math.isfinite(r["elo"]) for r in ratings),
    )
