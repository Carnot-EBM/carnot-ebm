"""REQ-V848-VICTRIS-1/2/3/4/5: bounded CPU adaptations for offline Victris controls.

IID calibration and conditional stream assumptions need separate arena validation.
"""

from __future__ import annotations

import itertools
import json
import math
import random
from datetime import UTC, datetime
from typing import Any

from carnot.games.victris_v48_10049 import BlockLockGuard, Policy as V48Policy
from carnot.reporting.victris_config_shift_cram_msm_10007 import validate_scores
from carnot.victris.energy_bot import (
    extract_candidate_features,
    generate_candidate_turns,
    sanitize_observation,
)

Json = dict[str, Any]
SEED = 10063
GRID = (0.0, 0.25, 0.5, 0.75, 1.0)
CEILING = math.nextafter(1.0, math.inf)


class SCRCIController:
    """Apply SCRC-I selection bounds and simultaneous numerator bounds on a frozen finite grid."""

    def __init__(self) -> None:
        self.records: list[tuple[float, float]] = []

    def observe(self, score: float, loss: float) -> None:
        """Store only released bounded labels under the frozen evidence map."""
        validate_scores([score, loss])
        self.records.append((score, loss))

    def stabilize(self) -> Json:
        """Certify actionable loss per first-stage selected item under IID calibration."""
        n, alpha, delta, xi = len(self.records), 0.35, 0.05, 0.5
        selection = next(
            (t for t in reversed(GRID) if n and sum(s >= t for s, _ in self.records) / n >= xi),
            CEILING,
        )
        q = sum(s >= selection for s, _ in self.records) / n if n else 0.0
        eps_q = math.sqrt(math.log(4 / delta) / (2 * n)) if n else 1.0
        eps_n = math.sqrt(math.log(4 * len(GRID) ** 2 / delta) / (2 * n)) if n else 1.0
        lower = max(0.0, q - eps_q)
        rows = [
            dict(
                threshold=t,
                numerator_ucb=min(
                    1.0,
                    (
                        math.fsum(loss * (s >= selection and s >= t) for s, loss in self.records)
                        / n
                        if n
                        else 0.0
                    )
                    + eps_n,
                ),
            )
            for t in GRID
        ]
        feasible = [r for r in rows if lower > 0 and r["numerator_ucb"] <= alpha * lower]
        threshold = feasible[0]["threshold"] if feasible else CEILING
        return dict(
            threshold=threshold,
            selection_threshold=selection,
            selection_lcb=lower,
            selection_probability=q,
            numerator_ucb=feasible[0]["numerator_ucb"] if feasible else 1.0,
            selection_epsilon=eps_q,
            numerator_epsilon=eps_n,
            grid_pairs=len(GRID) ** 2,
            calibration_n=n,
            alpha=alpha,
            delta=delta,
            certified=bool(feasible),
            rows=rows,
            risk_denominator="actionable loss per first-stage selected item",
            assumption="IID calibration; fixed score map; no final-acted conditional-risk claim",
        )


class CTRCController(SCRCIController):
    """Combine exact CVaR L-statistics with a conservative uniform DKW correction."""

    def __init__(self, beta: float = 0.75) -> None:
        super().__init__()
        if not math.isfinite(beta) or not 0 < beta < 1:
            raise ValueError("invalid_tail_level")
        self.beta = beta

    def summarize(self, losses: list[float]) -> Json:
        """Weight the upper loss tail, including its fractional boundary sample."""
        for start in range(0, len(losses), 64):
            validate_scores(losses[start : start + 64])
        ordered, n = sorted(losses), len(losses)
        weights = [
            (max(i / n - self.beta, 0) - max((i - 1) / n - self.beta, 0)) / (1 - self.beta)
            for i in range(1, n + 1)
        ]
        empirical = math.fsum(v * w for v, w in zip(ordered, weights, strict=True))
        epsilon = math.sqrt(math.log(2 * len(GRID) / 0.05) / (2 * n)) if n else 1.0
        return dict(
            sorted_losses=ordered,
            l_weights=weights,
            empirical_cvar=empirical,
            upper_bound=min(1.0, empirical + epsilon / (1 - self.beta)),
            beta=self.beta,
            calibration_n=n,
            delta=0.05,
            dkw_epsilon=epsilon,
        )

    def stabilize(self) -> Json:
        """Select a threshold using bounded actionable loss, with structural abstention as the ceiling."""
        rows = [
            dict(threshold=t, **self.summarize([loss * (s >= t) for s, loss in self.records]))
            for t in GRID
        ]
        threshold = next((r["threshold"] for r in rows if r["upper_bound"] <= 0.5), CEILING)
        return dict(
            threshold=threshold,
            rows=rows,
            alpha=0.5,
            beta=self.beta,
            calibration_n=len(self.records),
            structural_abstention=threshold == CEILING,
            assumption="IID bounded actionable losses; uniform finite-grid DKW bound",
        )


class TBIKGuard:
    """Keep one binary tree across chunk boundaries and retain the BlockLock commit check."""

    def reduce(self, values: list[float], chunk_size: int) -> float:
        """Load leaves by fixed index. Chunk boundaries never change tree associations."""
        if (
            type(chunk_size) is not int
            or not 1 <= chunk_size <= 16
            or not 1 <= len(values) <= 16
            or any(not math.isfinite(v) for v in values)
        ):
            raise ValueError("invalid_tree_geometry")
        tree = [0.0] * 16
        for start in range(0, len(values), chunk_size):
            tree[start : start + len(values[start : start + chunk_size])] = values[
                start : start + chunk_size
            ]
        while len(tree) > 1:
            tree = [tree[i] + tree[i + 1] for i in range(0, len(tree), 2)]
        if not math.isfinite(tree[0]):
            raise ValueError("nonfinite_tree_reduction")
        return tree[0]

    def verify(
        self,
        parts: list[list[float]],
        speculative: list[float],
        feasible: list[bool],
        chunk_size: int = 3,
    ) -> Json:
        """Check partition invariance and commit the canonical feasible move after drift rollback."""
        scores = [self.reduce(row, chunk_size) for row in parts]
        guard = BlockLockGuard().verify(parts, speculative, feasible)
        invariant = all(
            self.reduce(row, chunk).hex() == score.hex()
            for row, score in zip(parts, scores, strict=True)
            for chunk in (1, 2, 3, 5, 8, 16)
        )
        return dict(
            **guard,
            invariant=invariant,
            chunk_size=chunk_size,
            score_bits=[s.hex() for s in scores],
        )


class CSAEProcess:
    """Track per-threshold Ville capital under predictable conditional unsafe-risk nulls."""

    def __init__(self) -> None:
        self.alpha, self.delta = 0.35, 0.05
        self.log_e = [0.0] * len(GRID)
        self.released_n = 0

    def observe(self, score: float, loss: float | None) -> None:
        """Use the fixed pre-label bet. Missing labels do not change capital."""
        validate_scores([score])
        if loss is None:
            return
        validate_scores([loss])
        self.log_e = [
            value + (math.log1p(0.5 * (self.alpha - loss)) if score >= threshold else 0.0)
            for threshold, value in zip(GRID, self.log_e, strict=True)
        ]
        self.released_n += 1

    def snapshot(self) -> Json:
        """Read current capital before acting. A past crossing cannot certify arbitrary future drift."""
        boundary = len(GRID) / self.delta
        rows = [
            dict(threshold=t, log_e=v, certified=v >= math.log(boundary))
            for t, v in zip(GRID, self.log_e, strict=True)
        ]
        certified = [r["threshold"] for r in rows if r["certified"]]
        return dict(
            threshold=min(certified, default=CEILING),
            certified=bool(certified),
            rows=rows,
            ville_boundary=boundary,
            released_n=self.released_n,
            alpha=self.alpha,
            delta=self.delta,
            predictable_bet=0.5,
            assumption="conditional unsafe-risk null; predictable scores; stable frontier within deployment epochs",
            arena_pathwise_validity_established=False,
        )


class Policy(V48Policy):
    """Keep v48 tactical features and paired feedback, with four new controls before move commitment."""

    def __init__(self) -> None:
        super().__init__()
        self.scrc, self.ctrc = SCRCIController(), CTRCController()
        self.tbik, self.csa = TBIKGuard(), CSAEProcess()

    def decide(self, obs: Json, hello: Json) -> Json:
        """Read current certificates, guard score bits, and record whether the legal move uses fallback."""
        if self.pending is not None:
            raise ValueError("pending_feedback")
        clean = sanitize_observation(obs)
        turns = sorted(
            generate_candidate_turns(clean), key=lambda t: json.dumps(t, sort_keys=True)
        )[:64]
        features = [extract_candidate_features(clean, turn) for turn in turns]
        parts = [
            [
                0.3 * (1 - float(x[9])),
                0.5 * (1 - float(x[8])),
                0.1 * float(x[3]),
                0.1 * (1 - float(x[0])),
                0.2 * self.penalties.get(json.dumps(turn, sort_keys=True), 0.0),
            ]
            for turn, x in zip(turns, features, strict=True)
        ]
        # Freeze the evidence score on canonical reductions before calibration and deployment.
        canonical = [self.tbik.reduce(row, 3) for row in parts]
        records = []
        for x, energy in zip(features, canonical, strict=True):

            def acquire(index: int) -> float:
                return float(x[8]) * (0.8 + 0.2 * float(x[9]) * min(index, 1))

            records.append(self.bcea.score(min(1.0, max(0.0, 1 - energy)), acquire))
        scrc, ctrc, csa = self.scrc.stabilize(), self.ctrc.stabilize(), self.csa.snapshot()
        threshold = max(
            scrc["threshold"],
            ctrc["threshold"],
            csa["threshold"],
            scrc.get("selection_threshold", 0.0),
        )
        hazards = [1 - float(x[8]) for x in features]
        mask = [
            r["score"] >= threshold and h == min(hazards)
            for r, h in zip(records, hazards, strict=True)
        ]
        fallback = not any(mask)
        if fallback:
            mask = [h == min(hazards) for h in hazards]
        guard = self.tbik.verify(parts, [sum(row) for row in parts], mask)
        chosen = guard["index"]
        turn = dict(turns[chosen])
        self.pending = dict(
            key=json.dumps(turn, sort_keys=True),
            score=records[chosen]["score"],
            acquisition=records[chosen],
        )
        self.last_utility = -min(1.0, max(0.0, canonical[chosen]))
        self.trace.append(
            dict(
                scrc=scrc,
                ctrc=ctrc,
                tbik=guard,
                csa=csa,
                fallback_used=fallback,
                action_certified=not fallback,
                effective_feasible_mask=mask,
            )
        )
        return turn

    def observe(self, loss: float | None, critical_omission: float | None = None) -> None:
        """Update controls only after paired labels pass validation. Keep inherited feedback behavior."""
        if self.pending is None:
            raise ValueError("no_pending_feedback")
        if loss is not None:
            validate_scores([loss])
        if critical_omission is not None:
            validate_scores([critical_omission])
        if loss is not None and critical_omission is not None:
            worst = max(loss, critical_omission)
            self.scrc.observe(self.pending["score"], worst)
            self.ctrc.observe(self.pending["score"], worst)
            self.csa.observe(self.pending["score"], worst)
        super().observe(loss, critical_omission)


def conformal_elo(versions: list[str], utilities: list[list[float]]) -> Json:
    """Fit synthetic strengths and calibrate independent future blocks.

    These intervals describe synthetic win blocks. They do not estimate arena strength.
    """
    if (
        len(versions) != 49
        or len(set(versions)) != 49
        or len(utilities) != 49
        or any(not row or any(not math.isfinite(v) for v in row) for row in utilities)
    ):
        raise ValueError("invalid_elo_archive")
    strengths = [math.fsum(row) / len(row) for row in utilities]
    rng, pairs = random.Random(SEED), list(itertools.combinations(range(49), 2))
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
    fitted = [0.0] * 49
    for _ in range(80):
        gradient = [0.0] * 49
        for (i, j), match in zip(pairs, matchups, strict=True):
            error = match["wins_a"] / 64 - 1 / (1 + math.exp(fitted[j] - fitted[i]))
            gradient[i] += error
            gradient[j] -= error
        fitted = [v + 0.1 * g / 48 for v, g in zip(fitted, gradient, strict=True)]
    cal_rng, eval_rng = random.Random(SEED + 1), random.Random(SEED + 2)
    rows, calibration, evaluation = [], [], []
    for i, version in enumerate(versions):
        print(f"[{datetime.now(UTC).isoformat()}] exp10063 generation={i + 1}/49", flush=True)
        opponents = [j for j in range(49) if i != j]
        actual = (
            math.fsum(
                1 / (1 + math.exp(max(-700, min(700, (strengths[j] - strengths[i]) / 0.8))))
                for j in opponents
            )
            / 48
        )
        center = (
            64 * math.fsum(1 / (1 + math.exp(fitted[j] - fitted[i])) for j in opponents) / 48 + 0.5
        ) / 65
        cal = [(sum(cal_rng.random() < actual for _ in range(64)) + 0.5) / 65 for _ in range(31)]
        future = [
            (sum(eval_rng.random() < actual for _ in range(64)) + 0.5) / 65 for _ in range(64)
        ]
        radius = sorted(abs(v - center) for v in cal)[math.ceil(32 * 0.9) - 1]
        lower, upper = max(0.5 / 65, center - radius), min(64.5 / 65, center + radius)
        elo = 1000 + 400 * math.log10(center / (1 - center))
        lo, hi = (
            1000 + 400 * math.log10(lower / (1 - lower)),
            1000 + 400 * math.log10(upper / (1 - upper)),
        )
        rows.append(
            dict(
                unit_id=version,
                version=version,
                generation=i + 1,
                fixture_utility_mean=strengths[i],
                elo=elo,
                interval_lower=lo,
                interval_upper=hi,
                conformal_radius=radius,
                covered_n=sum(lower <= y <= upper for y in future),
                evaluation_n=64,
                passed=lo <= elo <= hi,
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
        calibration_n=49 * 31,
        evaluation_n=49 * 64,
        assumption="IID future smoothed 64-match blocks; marginal per generation",
        evidence_scope="offline_synthetic_not_arena_strength",
        passed=all(r["passed"] for r in rows),
    )
