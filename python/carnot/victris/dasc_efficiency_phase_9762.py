"""Causal CPU controllers for REQ-VICTRIS-9762-DASC/-EFFICIENCY/-PHASE.

DASC follows arXiv:2606.15953v3 Section 3.3, using four Fourier bands.
Efficiency follows arXiv:2607.26577 Section 3.1's stochastic full-score rule.
The phase guard uses arXiv:2611.21542 equation 22 with eta=c*t**(beta-1).
These are bounded-score synthetic qualifications, not arena coverage theorems.
"""

from __future__ import annotations

import math
import random
from typing import Any

from carnot.victris import energy_bot as eb

Json = dict[str, Any]
SEED = 825762


def unit(value: float, *, strict: bool = False) -> None:
    """Reject nonfinite feedback before it can poison all later online updates."""
    if not math.isfinite(value) or not (0 < value < 1 if strict else 0 <= value <= 1):
        raise ValueError("invalid_probability")


def spectral(window: list[float]) -> tuple[float, ...]:
    """Normalized demeaned Fourier powers compare frequency shape independent of scale."""
    if len(window) < 4 or not all(math.isfinite(x) for x in window):
        raise ValueError("invalid_spectral_window")
    n = len(window)
    mean = math.fsum(window) / n
    powers = [0.0] * 4
    for k in range(1, n // 2 + 1):
        real = math.fsum(
            (x - mean) * math.cos(2 * math.pi * k * t / n) for t, x in enumerate(window)
        )
        imag = math.fsum(
            (x - mean) * math.sin(2 * math.pi * k * t / n) for t, x in enumerate(window)
        )
        powers[min(3, (k - 1) * 4 // (n // 2))] += real * real + imag * imag
    total = math.fsum(powers)
    return tuple(p / total for p in powers) if total > 1e-24 else (0.0,) * 4


def quantile(scores: list[float], weights: list[float], level: float) -> float:
    """Return the left weighted inverse CDF; no unproved test-point correction is added."""
    unit(level)
    if len(scores) != len(weights):
        raise ValueError("weight_shape")
    for score in scores:
        unit(score)
    if any(not math.isfinite(w) or w < 0 for w in weights) or scores and sum(weights) <= 0:
        raise ValueError("invalid_weights")
    if not scores:
        return 1.0
    ordered = sorted(zip(scores, weights, strict=True))
    index, cumulative = 0, ordered[0][1]
    target = level * math.fsum(weights)
    while cumulative + 1e-14 < target and index < len(ordered) - 1:
        index += 1
        cumulative += ordered[index][1]
    return ordered[index][0]


class DASC:
    """Localize past residuals and adapt miscoverage without clipping the ACI identity.

    The transport distance from the active spectral point to the weighted past
    is exact for a point-mass target. The paper's barycentre drift gates history;
    it is not itself a distribution-free bound on future miscoverage.
    """

    def __init__(
        self,
        alpha: float = 0.1,
        gamma: float = 0.015,
        bandwidth: float = 0.55,
        window: int = 128,
        min_window: int = 20,
    ) -> None:
        unit(alpha, strict=True)
        unit(gamma, strict=True)
        if not math.isfinite(bandwidth) or bandwidth <= 0 or not 20 <= min_window <= window:
            raise ValueError("invalid_dasc_parameters")
        self.target, self.alpha_t, self.gamma = alpha, alpha, gamma
        self.bandwidth, self.window, self.min_window = bandwidth, window, min_window
        self.history: list[tuple[tuple[float, ...], float]] = []
        self.pending: tuple[tuple[float, ...], float] | None = None

    def issue(self, context: list[float]) -> Json:
        """Freeze features and threshold before the current residual becomes visible."""
        if self.pending is not None:
            raise ValueError("unreleased_dasc")
        active = spectral(context)
        pool = self.history[-self.window :]
        distances = [math.dist(f, active) for f, _ in pool]
        raw = [-((d / self.bandwidth) ** 2) for d in distances]
        weights = [math.exp(x - max(raw)) for x in raw]
        weights = [w / math.fsum(weights) for w in weights]
        recent = pool[-64:]
        center = (
            tuple(math.fsum(f[k] for f, _ in recent) / len(recent) for k in range(4))
            if recent
            else active
        )
        barycenter = (
            tuple(
                math.fsum(w * f[k] for w, (f, _) in zip(weights, pool, strict=True))
                for k in range(4)
            )
            if pool
            else active
        )
        drift = math.dist(center, barycenter)
        transport = math.fsum(w * d for w, d in zip(weights, distances, strict=True))
        horizon = max(
            20, int(self.window - (self.window - self.min_window) * min(1.0, drift / 0.5))
        )
        pool, raw = pool[-horizon:], raw[-horizon:]
        weights = [math.exp(x - max(raw)) for x in raw]
        weights = [w / math.fsum(weights) for w in weights]
        radius = (
            1.0
            if self.alpha_t <= 0
            else -1.0
            if self.alpha_t >= 1
            else quantile([s for _, s in pool], weights, 1 - self.alpha_t)
        )
        self.pending = active, radius
        return dict(
            radius=radius,
            weights=weights,
            drift=drift,
            transport_distance=transport,
            transport_triangle_bound=math.dist(center, active) + transport,
            n_eff=1 / math.fsum(w * w for w in weights) if weights else 0.0,
            pool_size=len(pool),
            alpha=self.alpha_t,
        )

    def observe(self, score: float) -> bool:
        """Only released feedback updates the target level; features stay pre-outcome."""
        unit(score)
        if self.pending is None:
            raise ValueError("no_dasc_issue")
        feature, radius = self.pending
        miss = score > radius
        self.alpha_t += self.gamma * (self.target - miss)
        self.history = [*self.history[-(self.window - 1) :], (feature, score)]
        self.pending = None
        return miss


class Efficiency:
    """Sliding-window quantiles track moving distributions using only full-score feedback.

    Set width is twice the radius for a zero-centered interval. Absolute
    conditional coverage error requires a known law and is evaluated separately;
    the learner never sees that law or its population quantile.
    """

    def __init__(self, alpha: float = 0.1, window: int = 32) -> None:
        unit(alpha, strict=True)
        if type(window) is not int or window < 1:
            raise ValueError("invalid_window")
        self.alpha, self.window = alpha, window
        self.scores: list[float] = []
        self.pending: float | None = None

    def issue(self) -> float:
        """The empirical CDF contains only the preceding window's released scores."""
        if self.pending is not None:
            raise ValueError("unreleased_efficiency")
        self.pending = quantile(self.scores, [1.0] * len(self.scores), 1 - self.alpha)
        return self.pending

    def observe(self, score: float) -> None:
        """Validate before appending so invalid releases leave the outstanding issue intact."""
        unit(score)
        if self.pending is None:
            raise ValueError("no_efficiency_issue")
        self.scores = [*self.scores, score][-self.window :]
        self.pending = None


class PhaseGuard:
    """Guard the coverage-rate exponent; its matching step decay is 1-beta.

    The recursion is unprojected, preserving the paper's pathwise discrepancy
    bound for scores in [0,1]. beta>0.5 is available only for diagnostics;
    tighter coverage constraints need not make each finite stream unstable.
    """

    def __init__(
        self,
        beta: float = 0.5,
        gamma: float = 0.3,
        alpha: float = 0.1,
        allow_unstable: bool = False,
    ) -> None:
        unit(beta)
        unit(gamma, strict=True)
        unit(alpha, strict=True)
        if beta > 0.5 and not allow_unstable:
            raise ValueError("unsafe_coverage_exponent")
        self.beta, self.gamma, self.alpha = beta, gamma, alpha
        self.q, self.tick, self.pending = 1 - alpha, 0, False

    def issue(self) -> float:
        """Free thresholds outside score support represent full or empty sets exactly."""
        if self.pending:
            raise ValueError("unreleased_phase")
        self.pending = True
        return self.q

    def observe(self, score: float) -> None:
        """The first feedback uses eta=c, then the schedule decays deterministically."""
        unit(score)
        if not self.pending:
            raise ValueError("no_phase_issue")
        self.tick += 1
        self.q += self.gamma * self.tick ** (self.beta - 1) * ((score > self.q) - self.alpha)
        self.pending = False


def stream(kind: str, seed: int, n: int = 512) -> list[tuple[list[float], float, float]]:
    """Independent uniform residuals give the evaluator an exact moving CDF.

    Fourier context is an observed exogenous signal, not the current residual.
    Its frequency revisits earlier regimes, allowing recurrence weighting to be
    exercised without feeding population CDFs into a learner.
    """
    if kind not in ("stationary", "abrupt_shift", "recurring_regime"):
        raise ValueError("unknown_stream")
    rng = random.Random(seed)
    rows = []
    for t in range(n):
        regime = (
            0
            if kind == "stationary"
            else int(t >= n // 2)
            if kind == "abrupt_shift"
            else (t // (n // 4)) % 2
        )
        scale = 1.0 if kind == "stationary" else 0.35 + 0.55 * regime
        context = [math.sin(2 * math.pi * (1 + 4 * regime) * k / 16) for k in range(16)]
        rows.append((context, rng.random() * scale, scale))
    return rows


def metrics(thresholds: list[float], scores: list[float], scales: list[float]) -> Json:
    """Exact synthetic conditional errors distinguish cancellation from validity.

    E|1(miss)-alpha| is NOT conditional coverage error. We instead evaluate
    |F_t(q_t)-(1-alpha)| under the declared uniform law, and separately report
    realized misses, set width, and distance to its dynamic population quantile.
    """
    cdf_errors = [min(1.0, max(0.0, q / s)) - 0.9 for q, s in zip(thresholds, scales, strict=True)]
    n = len(scores)
    return dict(
        miscoverage=sum(s > q for s, q in zip(scores, thresholds, strict=True)) / n,
        signed_conditional_error=math.fsum(cdf_errors) / n,
        absolute_conditional_error=math.fsum(abs(e) for e in cdf_errors) / n,
        mean_width=math.fsum(2 * max(0.0, min(1.0, q)) for q in thresholds) / n,
        dynamic_quantile_error=math.fsum(
            abs(q - 0.9 * s) for q, s in zip(thresholds, scales, strict=True)
        )
        / n,
    )


def controls() -> Json:
    """Record paired fixed-seed diagnostics; mathematical invariants gate qualification.

    An empirical superiority result is not required. The same score stream is
    supplied to all arms, and all thresholds are frozen before feedback arrives.
    """
    print("[exp9762] phase=controllers_before", flush=True)
    dasc_rows, efficiency_rows, phase_rows = [], [], []
    for kind in ("stationary", "abrupt_shift", "recurring_regime"):
        for seed in (SEED, SEED + 1, SEED + 2):
            dasc, efficiency = DASC(), Efficiency()
            ds, es, scores, scales, trace = [], [], [], [], []
            for context, score, scale in stream(kind, seed):
                issued, eq = dasc.issue(context), efficiency.issue()
                ds.append(issued["radius"])
                es.append(eq)
                scores.append(score)
                scales.append(scale)
                trace.append(
                    dict(
                        radius=issued["radius"],
                        drift=issued["drift"],
                        transport=issued["transport_distance"],
                        n_eff=issued["n_eff"],
                    )
                )
                dasc.observe(score)
                efficiency.observe(score)
            dasc_rows.append(
                dict(
                    stream=kind,
                    seed=seed,
                    n=len(scores),
                    **metrics(ds, scores, scales),
                    trace=trace,
                    passed=all(-1 <= q <= 1 for q in ds),
                )
            )
            efficiency_rows.append(
                dict(
                    stream=kind,
                    seed=seed,
                    n=len(scores),
                    **metrics(es, scores, scales),
                    full_set=metrics([1.0] * len(scores), scores, scales),
                    thresholds=es,
                    passed=all(0 <= q <= 1 for q in es),
                )
            )
        for beta in (0.25, 0.5, 0.75, 1.0):
            guard = PhaseGuard(beta=beta, allow_unstable=True)
            qs, scores, scales = [], [], []
            for _, score, scale in stream(kind, SEED, 2048):
                qs.append(guard.issue())
                scores.append(score)
                scales.append(scale)
                guard.observe(score)
            discrepancy = abs(sum(s > q for s, q in zip(scores, qs, strict=True)) - 0.1 * len(qs))
            bound = (1 + guard.gamma) / guard.gamma * len(qs) ** (1 - beta)
            tail = qs[-512:]
            tail_error = metrics(tail, scores[-512:], scales[-512:])["absolute_conditional_error"]
            phase_rows.append(
                dict(
                    stream=kind,
                    beta=beta,
                    production_allowed=beta <= 0.5,
                    n=len(qs),
                    tail_oscillation=max(tail) - min(tail),
                    tail_absolute_conditional_error=tail_error,
                    drift_recovered=tail_error < 0.2,
                    discrepancy=discrepancy,
                    pathwise_bound=bound,
                    **metrics(qs, scores, scales),
                    thresholds=qs,
                    passed=discrepancy <= bound
                    and all(-guard.gamma <= q <= 1 + guard.gamma for q in qs)
                    and (beta > 0.5 or tail_error < 0.2),
                )
            )
        print(f"[exp9762] phase=controllers_stream_after stream={kind}", flush=True)
    return dict(
        dasc_rows=dasc_rows, efficiency_rows=efficiency_rows, phase_transition_rows=phase_rows
    )


class Policy:
    """Compose the guards around the existing bounded CPU energy decision policy.

    Calibration residuals here are observed candidate-risk proxies, not verified
    future match outcomes. The shortlist uses all three thresholds; fallback
    retains a legal energy-minimizing turn. No arena-strength gain is inferred.
    """

    def __init__(self) -> None:
        self.dasc, self.efficiency, self.phase = DASC(), Efficiency(), PhaseGuard()
        self.last_utility = 0.0

    def decide(self, obs: Json, hello: Json) -> Json:
        """Generate legal candidates before guarding their normalized energy risks."""
        clean = eb.sanitize_observation(obs)
        turns = list(eb.generate_candidate_turns(clean))
        params = eb.default_energy_params()
        energies = [
            float(eb.score_candidate_energy(eb.extract_candidate_features(clean, t), params))
            for t in turns
        ]
        risks = [1 / (1 + math.exp(-max(-50.0, min(50.0, e)))) for e in energies]
        dq = self.dasc.issue([risks[i % len(risks)] for i in range(16)])["radius"]
        radius = min(dq, self.efficiency.issue(), self.phase.issue())
        eligible = [i for i, risk in enumerate(risks) if risk <= radius]
        index = min(eligible or range(len(turns)), key=lambda i: energies[i])
        self.last_utility = -energies[index]
        self.dasc.observe(risks[index])
        self.efficiency.observe(risks[index])
        self.phase.observe(risks[index])
        return dict(turns[index])
