"""REQ-V847-VICTRIS-1/2/3/4: bounded offline controls for the frozen v47 policy.

These CPU adaptations do not establish arena risk control or LLM determinism.
Calibration needs independent batches and exchangeable items. Tactical proxies do not establish these assumptions.
"""

from __future__ import annotations

import itertools
import json
import math
import random
from datetime import UTC, datetime
from collections.abc import Callable
from typing import Any

from carnot.games.victris_v47_10035 import Policy as V47Policy
from carnot.reporting.victris_config_shift_cram_msm_10007 import validate_scores
from carnot.victris.energy_bot import (
    extract_candidate_features,
    generate_candidate_turns,
    sanitize_observation,
)

Json = dict[str, Any]
SEED = 10049


class BCEAController:
    """Freeze the score map before calibration so deployment uses the same evidence rule."""

    def __init__(self, budget_units: int = 2) -> None:
        if type(budget_units) is not int or not 0 <= budget_units <= 8:
            raise ValueError("invalid_evidence_budget")
        self.budget_units = budget_units
        self.policy_id = f"fixed_band_035_075_budget_{budget_units}"

    def score(self, base: float, acquire: Callable[[int], float]) -> Json:
        """Spend only on the fixed borderline band. Never read a released label here."""
        validate_scores([base])
        evidence: list[float] = []
        borderline = 0.35 <= base <= 0.75
        if borderline:
            for index in range(self.budget_units):
                value = acquire(index)
                validate_scores([value])
                evidence.append(value)
        return dict(
            score=max([base, *evidence]),
            base_score=base,
            action="acquire_evidence" if evidence else "answer" if base > 0.75 else "abstain",
            evidence_scores=evidence,
            spent_units=len(evidence),
            budget_units=self.budget_units,
            policy_id=self.policy_id,
        )


class BBCRCController:
    """Use next-batch correction for bounded actionable losses under both seeded weight laws."""

    def __init__(self, policy_id: str) -> None:
        self.policy_id = policy_id
        self.records: list[tuple[float, float]] = []

    def observe(self, record: Json, loss: float) -> None:
        """Reject scores from another acquisition map before adding a released label."""
        validate_scores([record["score"], loss])
        if record["policy_id"] != self.policy_id:
            raise ValueError("acquisition_policy_mismatch")
        self.records.append((record["score"], loss))

    def stabilize(self) -> Json:
        """Bootstrap equal batches and draw independent Dirichlet weights before inspecting losses.

        The loss is outcome_loss times the score acceptance indicator. Larger thresholds can only remove loss.
        The structural ceiling abstains even at score one. Incomplete batches remain pending.
        """
        size, replicates, alpha = 4, 16, 0.2
        groups = len(self.records) // size
        batches = [self.records[i * size : (i + 1) * size] for i in range(groups)]
        rng = random.Random(SEED)
        indices = [[rng.randrange(size) for _ in range(size * replicates)] for _ in batches]
        gamma = [[rng.gammavariate(4.0, 1.0) for _ in range(size)] for _ in batches]
        weights = [[v / math.fsum(row) for v in row] for row in gamma]
        ceiling = math.nextafter(1.0, math.inf)
        rows: list[Json] = []
        for threshold in (0.0, 0.25, 0.5, 0.75, 1.0, ceiling):
            losses = [[loss * (score >= threshold) for score, loss in batch] for batch in batches]
            bb = math.fsum(
                math.fsum(row[j] for j in draw) / len(draw)
                for row, draw in zip(losses, indices, strict=True)
            )
            rb = math.fsum(
                math.fsum(v * w for v, w in zip(row, weight, strict=True))
                for row, weight in zip(losses, weights, strict=True)
            )
            rows.append(
                dict(
                    threshold=threshold,
                    bbcrc_risk=(bb + 1) / (groups + 1),
                    rbwa_risk=(rb + 1) / (groups + 1),
                )
            )
        bb_threshold = next((r["threshold"] for r in rows if r["bbcrc_risk"] <= alpha), ceiling)
        rb_threshold = next((r["threshold"] for r in rows if r["rbwa_risk"] <= alpha), ceiling)
        return dict(
            threshold=max(bb_threshold, rb_threshold),
            bbcrc_threshold=bb_threshold,
            rbwa_threshold=rb_threshold,
            batch_count=groups,
            batch_size=size,
            bootstrap_replicates=replicates,
            bootstrap_indices=indices,
            simplex_weights=weights,
            next_batch_correction=1 / (groups + 1),
            calibration_n=groups * size,
            pending_n=len(self.records) % size,
            rows=rows,
            alpha=alpha,
            policy_id=self.policy_id,
            arena_validity_established=False,
        )


class BlockLockGuard:
    """Replay fixed-width CPU reductions before committing a speculative move."""

    def verify(
        self, parts: list[list[float]], speculative: list[float], feasible: list[bool]
    ) -> Json:
        """Discard speculative selection when reduction bits differ. Replay commits the canonical move."""
        if (
            not 1 <= len(parts) <= 64
            or len(parts) != len(speculative)
            or len(parts) != len(feasible)
            or not any(feasible)
            or any(not row or len(row) > 16 for row in parts)
            or any(not math.isfinite(v) for row in parts for v in row)
            or any(not math.isfinite(v) for v in speculative)
        ):
            raise ValueError("invalid_fixed_geometry")
        fixed = []
        for row in parts:
            padded = [*row, *([0.0] * (16 - len(row)))]
            while len(padded) > 1:
                padded = [padded[i] + padded[i + 1] for i in range(0, len(padded), 2)]
            fixed.append(padded[0])
        allowed = [i for i, ok in enumerate(feasible) if ok]
        proposed = min(allowed, key=lambda i: (speculative[i], i))
        chosen = min(allowed, key=lambda i: (fixed[i], i))
        drift = any(a.hex() != b.hex() for a, b in zip(fixed, speculative, strict=True))
        return dict(
            index=chosen,
            speculative_index=proposed,
            rollback=drift or chosen != proposed,
            reduction_drift=drift,
            fixed_width=16,
            fixed_scores=fixed,
            speculative_scores=speculative,
            committed=True,
        )


class Policy(V47Policy):
    """Keep v47 tactical terms and paired feedback while guarding new threshold and evidence controls."""

    def __init__(self) -> None:
        super().__init__()
        self.bcea = BCEAController()
        self.bbcrc = BBCRCController(self.bcea.policy_id)
        self.blocklock = BlockLockGuard()

    def decide(self, obs: Json, hello: Json) -> Json:
        """Prepare the move without writes. Commit state only after fixed-geometry replay."""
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
        speculative = [sum(row) for row in parts]
        records = []
        for x, energy in zip(features, speculative, strict=True):
            base = min(1.0, max(0.0, 1 - energy))

            # The fixed evidence views check hazard survival and tactical opportunity.
            def acquire(index: int) -> float:
                return float(x[8]) * (0.8 + 0.2 * float(x[9]) * min(index, 1))

            records.append(self.bcea.score(base, acquire))
        threshold = self.bbcrc.stabilize()
        hazards = [1 - float(x[8]) for x in features]
        mask = [
            r["score"] >= threshold["threshold"] and h == min(hazards)
            for r, h in zip(records, hazards, strict=True)
        ]
        fallback = not any(mask)
        if fallback:
            mask = [h == min(hazards) for h in hazards]
        guard = self.blocklock.verify(parts, speculative, mask)
        chosen = guard["index"]
        turn = dict(turns[chosen])
        self.pending = dict(
            key=json.dumps(turn, sort_keys=True),
            score=records[chosen]["score"],
            acquisition=records[chosen],
        )
        self.last_utility = -min(1.0, max(0.0, guard["fixed_scores"][chosen]))
        self.trace.append(
            dict(
                bbcrc=threshold,
                bcea=records,
                blocklock=guard,
                fallback_used=fallback,
                effective_feasible_mask=mask,
            )
        )
        return turn

    def observe(self, loss: float | None, critical_omission: float | None = None) -> None:
        """Add only released paired labels. Missing feedback leaves calibration unchanged."""
        if self.pending is None:
            raise ValueError("no_pending_feedback")
        if loss is not None:
            validate_scores([loss])
        if critical_omission is not None:
            validate_scores([critical_omission])
        if loss is not None and critical_omission is not None:
            self.bbcrc.observe(self.pending["acquisition"], loss)
        super().observe(loss, critical_omission)


def conformal_elo(versions: list[str], utilities: list[list[float]]) -> Json:
    """Fit synthetic strengths and calibrate independent future blocks.

    These intervals describe synthetic smoothed win blocks. They do not estimate arena strength.
    """
    if (
        len(versions) != 48
        or len(set(versions)) != 48
        or len(utilities) != 48
        or any(not row or any(not math.isfinite(v) for v in row) for row in utilities)
    ):
        raise ValueError("invalid_elo_archive")
    strengths = [math.fsum(row) / len(row) for row in utilities]
    rng, pairs = random.Random(SEED), list(itertools.combinations(range(48), 2))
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
    fitted = [0.0] * 48
    for _ in range(80):
        gradient = [0.0] * 48
        for (i, j), match in zip(pairs, matchups, strict=True):
            error = match["wins_a"] / 64 - 1 / (1 + math.exp(fitted[j] - fitted[i]))
            gradient[i] += error
            gradient[j] -= error
        fitted = [v + 0.1 * g / 47 for v, g in zip(fitted, gradient, strict=True)]
    cal_rng, eval_rng = random.Random(SEED + 1), random.Random(SEED + 2)
    rows, calibration, evaluation = [], [], []
    for i, version in enumerate(versions):
        print(f"[{datetime.now(UTC).isoformat()}] exp10049 generation={i + 1}/48", flush=True)
        opponents = [j for j in range(48) if i != j]
        actual = (
            math.fsum(
                1 / (1 + math.exp(max(-700, min(700, (strengths[j] - strengths[i]) / 0.8))))
                for j in opponents
            )
            / 47
        )
        center = (
            64 * math.fsum(1 / (1 + math.exp(fitted[j] - fitted[i])) for j in opponents) / 47 + 0.5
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
        calibration_n=48 * 31,
        evaluation_n=48 * 64,
        assumption="IID future smoothed 64-match blocks; marginal per generation",
        evidence_scope="offline_synthetic_not_arena_strength",
        passed=all(r["passed"] for r in rows),
    )
