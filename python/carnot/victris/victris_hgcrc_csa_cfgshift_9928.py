"""REQ-VICTRIS-9928-2/7: finite risk guards for released-feedback learning.

The bounds require independent calibration or the stated conditional mean null.
Synthetic surrogate feedback does not establish semantic or arena guarantees.
"""

from __future__ import annotations

import itertools
import math
import random
from typing import Any

import numpy as np
from numpy.typing import NDArray

from carnot.victris import energy_bot as eb
from carnot.victris import victris_dscp_bcea_kancl_9915 as v38

Json = dict[str, Any]
SEED = 9928
GRID = (0.25, 0.5, 0.75)


def parameters(alpha: float, delta: float, grid: tuple[float, ...]) -> None:
    """Fixed finite grids permit a simultaneous union bound before selection."""
    if not 0 < alpha < 1 or not 0 < delta < 1 or not grid or not v38.valid(list(grid)):
        raise ValueError("invalid_risk_parameters")


def nodes(board: str, phase: str) -> tuple[str, ...]:
    """Nested keys keep each board/phase distinct in the risk hierarchy."""
    return ("root", f"board:{board}", f"board:{board}/phase:{phase}")


class HGCRC:
    """Intersect simultaneous node certificates so a safe root cannot hide harm."""

    def __init__(
        self,
        calibration: list[Json],
        alpha: float = 0.25,
        delta: float = 0.05,
        grid: tuple[float, ...] = GRID,
    ) -> None:
        parameters(alpha, delta, grid)
        if not calibration or any(not v38.valid([r["score"], r["loss"]]) for r in calibration):
            raise ValueError("invalid_hierarchical_calibration")
        groups = sorted({n for r in calibration for n in nodes(r["board"], r["phase"])})
        self.certificates: Json = {}
        for group in groups:
            rows = [r for r in calibration if group in nodes(r["board"], r["phase"])]
            bounds = []
            for threshold in grid:
                losses = [r["loss"] for r in rows if r["score"] <= threshold]
                upper = (
                    min(
                        1.0,
                        math.fsum(losses) / len(losses)
                        + math.sqrt(math.log(len(groups) * len(grid) / delta) / (2 * len(losses))),
                    )
                    if losses
                    else 1.0
                )
                bounds.append(dict(threshold=threshold, upper_risk=upper, n=len(losses)))
            safe = [b["threshold"] for b in bounds if b["upper_risk"] <= alpha]
            self.certificates[group] = dict(threshold=max(safe) if safe else None, bounds=bounds)

    def decide(self, board: str, phase: str, score: float) -> Json:
        """Unknown or uncertified nodes must refuse rather than inherit root safety."""
        if not v38.valid([score]):
            raise ValueError("invalid_hierarchical_score")
        thresholds = [self.certificates.get(n, {}).get("threshold") for n in nodes(board, phase)]
        accepted = all(t is not None and score <= t for t in thresholds)
        return dict(accepted=accepted, nodes=list(nodes(board, phase)), thresholds=thresholds)


class CSAEProcess:
    """Log wealth avoids overflow; Ville alarms remain latched after a crossing.

    Safe evidence tests E[loss|past,selected]>=alpha. Drift evidence tests the
    reverse null. Selection must precede feedback. Future arbitrary drift is
    not ruled out by past certification.
    """

    def __init__(
        self, alpha: float = 0.25, delta: float = 0.05, grid: tuple[float, ...] = GRID
    ) -> None:
        parameters(alpha, delta, grid)
        self.alpha, self.grid = alpha, grid
        self.boundary = math.log(len(grid) / delta)
        self.safe = [0.0] * len(grid)
        self.drift = [0.0] * len(grid)
        self.alarmed = [False] * len(grid)
        self.counts = [0] * len(grid)

    def update(self, score: float, loss: float, selected: bool = True) -> None:
        """Both bets are fixed before bounded feedback and are nonnegative."""
        if not v38.valid([score, loss]):
            raise ValueError("invalid_eprocess_feedback")
        if not selected:
            return
        for i, threshold in enumerate(self.grid):
            if score <= threshold:
                self.counts[i] += 1
                self.safe[i] += math.log1p(0.5 * (self.alpha - loss))
                self.drift[i] += math.log1p(0.5 * (loss - self.alpha))
                self.alarmed[i] |= self.drift[i] >= self.boundary

    def threshold(self) -> float | None:
        """Use the largest currently certified threshold without a drift alarm."""
        safe = [
            t
            for i, t in enumerate(self.grid)
            if self.safe[i] >= self.boundary and not self.alarmed[i]
        ]
        return max(safe) if safe else None

    def summary(self) -> Json:
        """Expose both hypotheses so certification and drift are not conflated."""
        return dict(
            grid=list(self.grid),
            log_safe=list(self.safe),
            log_drift=list(self.drift),
            alarmed=list(self.alarmed),
            counts=list(self.counts),
            boundary=self.boundary,
            certified_threshold=self.threshold(),
        )


def config_shift(
    calibration: list[float], current: list[float], calibration_config: str, current_config: str
) -> Json:
    """A one-sided CDF gap measures coverage loss; DKW adds sampling uncertainty."""
    if not calibration or not current or not v38.valid(calibration + current):
        raise ValueError("invalid_configuration_scores")
    points = sorted(set(calibration + current))
    gap = max(
        sum(x <= t for x in calibration) / len(calibration)
        - sum(x <= t for x in current) / len(current)
        for t in points
    )
    radius = math.sqrt(math.log(80) / (2 * len(calibration))) + math.sqrt(
        math.log(80) / (2 * len(current))
    )
    plug = max(0.0, 0.9 - gap)
    return dict(
        configuration_changed=calibration_config != current_config,
        cdf_discrepancy=gap,
        plug_in_lower_bound=plug,
        coverage_lower_bound=max(0.0, plug - radius),
        dkw_radius=radius,
        eroded=plug < 0.8,
        target_coverage=0.9,
    )


def entropy_guard(
    policy: list[float], context: list[float], previous: list[float] | None = None
) -> Json:
    """Compare positive probability vectors and their bipartite joint over time."""
    p: NDArray[np.float64] = np.asarray(policy, dtype=float)
    q: NDArray[np.float64] = np.asarray(context, dtype=float)
    if (
        p.size == 0
        or p.shape != q.shape
        or p.ndim != 1
        or not np.all(np.isfinite(p))
        or not np.all(np.isfinite(q))
        or np.any(p <= 0)
        or np.any(q <= 0)
    ):
        raise ValueError("invalid_entropy_distribution")
    p, q = p / p.sum(), q / q.sum()
    joint = np.outer(p, q).ravel()
    temporal = 0.0
    if previous is not None:
        old: NDArray[np.float64] = np.asarray(previous, dtype=float)
        if old.shape != joint.shape or not np.all(np.isfinite(old)) or np.any(old <= 0):
            raise ValueError("invalid_previous_joint")
        old = old / old.sum()
        temporal = max(0.0, float(np.sum(joint * np.log(joint / old))))
    symmetric = max(0.0, float(np.sum((p - q) * np.log(p / q))))
    production = symmetric + temporal
    return dict(
        entropy_production=production,
        symmetric_kl=symmetric,
        temporal_kl=temporal,
        flagged=production > 0.5,
        joint=joint.tolist(),
    )


class Policy:
    """Retain v38 legal behavior while four guards control selective admission."""

    def __init__(self) -> None:
        self.base = v38.Policy()
        calibration = [
            dict(board=b, phase=p, score=0.1, loss=0.0)
            for b in ("open", "hazard")
            for p in ("early", "late")
            for _ in range(512)
        ]
        self.hgcrc = HGCRC(calibration)
        self.csa = CSAEProcess()
        for _ in range(256):
            self.csa.update(0.1, 0.0)
        self.calibration = [0.1, 0.2, 0.3] * 128
        self.recent: list[float] = []
        self.pending: Json | None = None
        self.last_utility = 0.0
        self.trace: list[Json] = []
        self.previous: list[float] | None = None

    def decide(self, obs: Json, hello: Json) -> Json:
        """Refused candidates still use a legal fallback without claiming acceptance."""
        if self.pending is not None:
            raise ValueError("pending_feedback")
        fallback = self.base.decide(obs, hello)
        clean = eb.sanitize_observation(obs)
        turns = eb.generate_candidate_turns(clean)
        board = "hazard" if any(m.get("hazard", False) for m in clean.get("moves", [])) else "open"
        phase = "early" if clean.get("tick", 0) < 50 else "late"
        cfg = str(hello.get("policy_config", "v39_exp9928"))
        diagnostic = config_shift(
            self.calibration, self.recent or self.calibration, "v39_exp9928", cfg
        )
        candidates = self.base.trace[-1]["candidates"]
        weights = [math.exp(max(-50.0, min(50.0, c["selection"]))) for c in candidates]
        context = [math.exp(max(-50.0, min(50.0, -c["energy"]))) for c in candidates]
        previous = (
            self.previous
            if self.previous is not None and len(self.previous) == len(weights) ** 2
            else None
        )
        entropy = entropy_guard(weights, context, previous)
        self.previous = entropy["joint"]
        threshold = self.csa.threshold()
        admitted = [
            c
            for c in candidates
            if self.hgcrc.decide(board, phase, c["risk"])["accepted"]
            and threshold is not None
            and c["risk"] <= threshold
            and not diagnostic["configuration_changed"]
            and not diagnostic["eroded"]
            and not entropy["flagged"]
        ]
        chosen = (
            max(admitted, key=lambda c: (c["selection"], -c["index"]))
            if admitted
            else candidates[turns.index(fallback)]
        )
        turn = turns[chosen["index"]]
        self.base.pending = chosen["domain"]
        energy = float(
            eb.score_candidate_energy(
                eb.extract_candidate_features(clean, turn), eb.default_energy_params()
            )
        )
        self.last_utility = -energy
        self.pending = dict(score=chosen["risk"], selected=bool(admitted))
        self.trace.append(
            dict(
                fallback=not admitted,
                board=board,
                phase=phase,
                hgcrc=self.hgcrc.decide(board, phase, chosen["risk"]),
                csa=self.csa.summary(),
                config_shift=diagnostic,
                entropy=entropy,
                score=chosen["risk"],
                selected_index=chosen["index"],
            )
        )
        return dict(turn)

    def observe(self, value: float) -> None:
        """Only released feedback changes the adaptive head and stream monitors."""
        if self.pending is None or not v38.valid([value]):
            raise ValueError("invalid_feedback")
        self.base.observe(value)
        self.csa.update(self.pending["score"], 1 - value, self.pending["selected"])
        self.recent = [*self.recent, self.pending["score"]][-128:]
        self.pending = None


def controller_checks() -> list[Json]:
    """Independent counterexamples prevent aggregate policy luck hiding a broken guard."""
    records = [dict(board="open", phase="early", score=0.1, loss=0.0) for _ in range(512)]
    safe = HGCRC(records).decide("open", "early", 0.1)
    bad = HGCRC([{**r, "loss": 1.0} for r in records]).decide("open", "early", 0.1)
    csa = CSAEProcess()
    for _ in range(256):
        csa.update(0.1, 0.0)
    certified = csa.threshold()
    for _ in range(1024):
        csa.update(0.1, 1.0)
    shift = config_shift([0.1] * 512, [0.9] * 512, "old", "new")
    entropy = entropy_guard([0.99, 0.01], [0.01, 0.99])
    return [
        dict(
            unit_id="hgcrc", passed=safe["accepted"] and not bad["accepted"], evidence=[safe, bad]
        ),
        dict(
            unit_id="csa",
            passed=certified == 0.75 and csa.threshold() is None,
            evidence=csa.summary(),
        ),
        dict(unit_id="config_shift", passed=shift["eroded"], evidence=shift),
        dict(unit_id="entropy", passed=entropy["flagged"], evidence=entropy),
    ]


def conformal_elo(versions: list[str], utilities: list[list[float]]) -> Json:
    """Fit synthetic Bradley-Terry outcomes and predict independent future blocks.

    Generation indices never add utility. The intervals have marginal future
    synthetic-block coverage under IID sampling, not arena-strength coverage.
    """
    if (
        len(versions) != 39
        or len(set(versions)) != 39
        or len(utilities) != 39
        or any(not row or any(not math.isfinite(v) for v in row) for row in utilities)
    ):
        raise ValueError("invalid_elo_archive")
    print("[exp9928] phase=elo_before", flush=True)
    strengths = [math.fsum(row) / len(row) for row in utilities]
    rng = random.Random(SEED + 5000)
    pairs = list(itertools.combinations(range(39), 2))
    matchups: list[Json] = [
        dict(
            player_a=versions[i],
            player_b=versions[j],
            wins_a=sum(
                rng.random() < v38.v37.v36.logistic((strengths[i] - strengths[j]) / 0.8)
                for _ in range(64)
            ),
            n=64,
        )
        for i, j in pairs
    ]
    fitted = [0.0] * 39
    for _ in range(80):
        gradient = [0.0] * 39
        for (i, j), row in zip(pairs, matchups, strict=True):
            error = row["wins_a"] / 64 - v38.v37.v36.logistic(fitted[i] - fitted[j])
            gradient[i] += error
            gradient[j] -= error
        fitted = [v + 0.1 * g / 38 for v, g in zip(fitted, gradient, strict=True)]
    cal_rng, eval_rng = random.Random(SEED + 6000), random.Random(SEED + 7000)
    calibration: list[Json] = []
    evaluation: list[Json] = []
    ratings: list[Json] = []
    for i, version in enumerate(versions):
        if (i + 1) % 5 == 0 or i == 38:
            print(f"[exp9928] generation={i + 1}/39", flush=True)
        opponents = [j for j in range(39) if j != i]
        actual = (
            math.fsum(v38.v37.v36.logistic((strengths[i] - strengths[j]) / 0.8) for j in opponents)
            / 38
        )
        center = (
            64 * math.fsum(v38.v37.v36.logistic(fitted[i] - fitted[j]) for j in opponents) / 38
            + 0.5
        ) / 65
        cal = [(sum(cal_rng.random() < actual for _ in range(64)) + 0.5) / 65 for _ in range(31)]
        test = [(sum(eval_rng.random() < actual for _ in range(64)) + 0.5) / 65 for _ in range(64)]
        radius = v38.v37.v36.v35.quantile([abs(y - center) for y in cal], 0.1)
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
    print("[exp9928] phase=elo_after", flush=True)
    return dict(
        evidence_scope="offline_synthetic_elo_not_arena_strength",
        per_game_results=[
            dict(
                unit_id=f"{version}:fixture:{k}",
                version=version,
                generation=i + 1,
                fixture_index=k,
                utility=value,
                evidence_scope="frozen_offline_tactical_fixture_not_arena_game",
                passed=math.isfinite(value),
            )
            for i, (version, values) in enumerate(zip(versions, utilities, strict=True))
            for k, value in enumerate(values)
        ],
        ratings=ratings,
        matchups=matchups,
        calibration_traces=calibration,
        evaluation_traces=evaluation,
        calibration_seed=SEED + 6000,
        evaluation_seed=SEED + 7000,
        calibration_n=39 * 31,
        evaluation_n=39 * 64,
        block_size=64,
        interval_assumption="IID future smoothed 64-match blocks; marginal per generation",
        passed=len(matchups) == 741 and all(math.isfinite(r["elo"]) for r in ratings),
    )
