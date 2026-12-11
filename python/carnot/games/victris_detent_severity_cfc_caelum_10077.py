"""REQ-V849-VICTRIS-1/2/3/4/5: bounded CPU adaptations, with no arena guarantee.

Fixed feature cells replace continuous CFC regression. Categorical entropy replaces
CAELUM's semantic kernel. Neither adaptation loads or evaluates a language model.
"""

from __future__ import annotations

import itertools
import json
import math
import random
from datetime import UTC, datetime
from typing import Any

from carnot.games.victris_v49_10063 import Policy as V49Policy, TBIKGuard
from carnot.reporting.victris_config_shift_cram_msm_10007 import validate_scores
from carnot.victris.energy_bot import (
    extract_candidate_features,
    generate_candidate_turns,
    sanitize_observation,
)

Json = dict[str, Any]
SEED = 10077
PINS: Json = dict(
    kernel="binary_tree", width=16, dtype="float64", chunk_size=3, candidate_order="canonical_json"
)


class DetentGuard:
    """Reject dispatch drift before a replay can supply training data."""

    def verify(
        self, parts: list[list[float]], dispatch: Json, replay_bits: list[str] | None = None
    ) -> Json:
        """Check the fixed CPU dispatch and bit pattern, not GPU kernel equivalence."""
        if dispatch != PINS:
            raise ValueError("detent_pin_mismatch")
        if not 1 <= len(parts) <= 64:
            raise ValueError("invalid_dispatch_geometry")
        guard = TBIKGuard()
        bits = [guard.reduce(row, 3).hex() for row in parts]
        if replay_bits is not None and replay_bits != bits:
            raise ValueError("detent_replay_mismatch")
        return dict(
            accepted=True,
            pins=dict(PINS),
            score_bits=bits,
            rollback=any(sum(row, 0.0).hex() != bit for row, bit in zip(parts, bits, strict=True)),
        )


class SeverityController:
    """Use bounded severity so severe errors outweigh small tactical slips."""

    def __init__(self) -> None:
        self.losses: list[float] = []

    def weight(self, implausibility: float, impact: float) -> float:
        """Multiply the two released dimensions without changing their [0, 1] scale."""
        validate_scores([implausibility, impact])
        return implausibility * impact

    def observe(self, implausibility: float, impact: float) -> None:
        """Keep a fixed evidence cap so policy memory and work stay bounded."""
        loss = self.weight(implausibility, impact)
        self.losses = [*self.losses, loss][-512:]

    def snapshot(self) -> Json:
        """A conservative mean bound requires IID released labels in this fixed window."""
        n = len(self.losses)
        mean = math.fsum(self.losses) / n if n else 0.0
        epsilon = math.sqrt(math.log(20) / (2 * n)) if n else 1.0
        upper = min(1.0, mean + epsilon)
        return dict(mean=mean, upper_bound=upper, calibration_n=n, certified=upper <= 0.35)


class CFCPACController:
    """Use fixed feature cells and a simultaneous DKW risk shrinkage correction."""

    def __init__(self) -> None:
        self.cells: list[list[float]] = [[] for _ in range(4)]

    def cell(self, feature: float) -> int:
        """Fix cells before labels arrive so feature selection cannot inspect outcomes."""
        validate_scores([feature])
        return min(3, int(feature * 4))

    def observe(self, feature: float, predicted: float, severity: float) -> None:
        """Store residuals only after the caller releases the paired outcome."""
        validate_scores([predicted, severity])
        cell = self.cell(feature)
        self.cells[cell] = [*self.cells[cell], severity - predicted][-512:]

    def threshold(self, feature: float) -> Json:
        """Sparse cells abstain because their finite-sample rank has no observed value."""
        values = sorted(self.cells[self.cell(feature)])
        n = len(values)
        epsilon = math.sqrt(math.log(160) / (2 * n)) if n else 1.0
        alpha = max(0.0, 0.2 - epsilon)
        rank = math.ceil((n + 1) * (1 - alpha))
        certified = rank <= n
        quantile = values[rank - 1] if certified else 1.0
        return dict(
            threshold=0.35 - quantile,
            residual_quantile=quantile,
            calibration_n=n,
            shrunk_alpha=alpha,
            rank=rank,
            pac_epsilon=epsilon,
            certified=certified,
            assumption="IID within fixed cells; frozen predicted-risk map",
        )


class CAELUMController:
    """Separate finite categorical ambiguity from disagreement before choosing an action."""

    def assess(self, ensemble: list[list[float]], matchability: float) -> Json:
        """Use observable proxy distributions; never use heldout correctness labels."""
        validate_scores([matchability])
        if not 1 <= len(ensemble) <= 16 or not 1 <= len(ensemble[0]) <= 16:
            raise ValueError("invalid_clarification_geometry")
        width = len(ensemble[0])
        for row in ensemble:
            validate_scores(row)
            if len(row) != width or not math.isclose(math.fsum(row), 1.0, abs_tol=1e-12):
                raise ValueError("invalid_clarification_distribution")

        def entropy(row: list[float]) -> float:
            return -math.fsum(p * math.log(p) for p in row if p > 0) / math.log(max(2, width))

        mean = [math.fsum(row[j] for row in ensemble) / len(ensemble) for j in range(width)]
        aleatoric = math.fsum(entropy(row) for row in ensemble) / len(ensemble)
        epistemic = max(0.0, entropy(mean) - aleatoric)
        decision = (
            "abstain"
            if matchability < 0.6 or epistemic > 0.2
            else "clarify"
            if aleatoric > 0.5
            else "act"
        )
        return dict(
            aleatoric=aleatoric,
            epistemic=epistemic,
            matchability=matchability,
            decision=decision,
            weight=1 + aleatoric + epistemic,
            scope="categorical feature proxy; no semantic kernel certificate",
        )


class Policy(V49Policy):
    """Keep tactical features and released feedback; gate commitment with the four controls."""

    def __init__(self) -> None:
        super().__init__()
        self.detent, self.severity = DetentGuard(), SeverityController()
        self.cfc, self.caelum = CFCPACController(), CAELUMController()

    def decide(self, obs: Json, hello: Json) -> Json:
        """Use a legal minimum-hazard fallback whenever any current control abstains."""
        if self.pending is not None:
            raise ValueError("pending_feedback")
        clean = sanitize_observation(obs)
        turns = sorted(
            generate_candidate_turns(clean), key=lambda t: json.dumps(t, sort_keys=True)
        )[:64]
        features = [extract_candidate_features(clean, turn) for turn in turns]
        parts = [
            [
                0.5 * (1 - float(x[8])),
                0.3 * (1 - float(x[9])),
                0.1 * float(x[3]),
                0.1 * (1 - float(x[0])),
            ]
            for x in features
        ]
        pin = self.detent.verify(parts, dict(PINS))
        # Replay canonical bits before any policy or calibration state changes.
        self.detent.verify(parts, dict(PINS), pin["score_bits"])
        scores = [float.fromhex(bit) for bit in pin["score_bits"]]
        hazards = [1 - float(x[8]) for x in features]
        severity = self.severity.snapshot()
        cfcs = [self.cfc.threshold(h) for h in hazards]
        risks = [min(1.0, max(0.0, s)) for s in scores]
        uncertainties = [
            self.caelum.assess(
                [[float(x[8]), 1 - float(x[8])], [float(x[9]), 1 - float(x[9])]], float(x[8])
            )
            for x in features
        ]
        mask = [
            severity["certified"]
            and c["certified"]
            and risk <= c["threshold"]
            and u["decision"] == "act"
            for c, risk, u in zip(cfcs, risks, uncertainties, strict=True)
        ]
        fallback = not any(mask)
        if fallback:
            mask = [h == min(hazards) for h in hazards]
        chosen = min(
            (i for i, feasible in enumerate(mask) if feasible), key=lambda i: (scores[i], i)
        )
        turn = dict(turns[chosen])
        record = self.bcea.score(1 - risks[chosen], lambda _: float(features[chosen][8]))
        self.pending = dict(
            key=json.dumps(turn, sort_keys=True),
            score=record["score"],
            acquisition=record,
            feature=hazards[chosen],
            predicted=risks[chosen],
        )
        self.last_utility = -risks[chosen]
        self.trace.append(
            dict(
                detent=pin,
                severity=severity,
                cfc=cfcs[chosen],
                caelum=uncertainties[chosen],
                fallback_used=fallback,
                action_certified=not fallback,
            )
        )
        return turn

    def observe(self, loss: float | None, critical_omission: float | None = None) -> None:
        """Validate paired labels before adding severity or feature calibration data."""
        if self.pending is None:
            raise ValueError("no_pending_feedback")
        for value in (loss, critical_omission):
            if value is not None:
                validate_scores([value])
        if loss is not None and critical_omission is not None:
            severity = self.severity.weight(loss, critical_omission)
            self.severity.observe(loss, critical_omission)
            self.cfc.observe(self.pending["feature"], self.pending["predicted"], severity)
        super().observe(loss, critical_omission)


def conformal_elo(versions: list[str], utilities: list[list[float]]) -> Json:
    """Fit synthetic strengths and calibrate independent future blocks.

    These intervals describe synthetic win blocks. They do not estimate arena strength.
    """
    if (
        len(versions) != 50
        or len(set(versions)) != 50
        or len(utilities) != 50
        or any(not row or any(not math.isfinite(v) for v in row) for row in utilities)
    ):
        raise ValueError("invalid_elo_archive")
    strengths = [math.fsum(row) / len(row) for row in utilities]
    rng, pairs = random.Random(SEED), list(itertools.combinations(range(50), 2))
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
    fitted = [0.0] * 50
    for _ in range(80):
        gradient = [0.0] * 50
        for (i, j), match in zip(pairs, matchups, strict=True):
            error = match["wins_a"] / 64 - 1 / (1 + math.exp(fitted[j] - fitted[i]))
            gradient[i] += error
            gradient[j] -= error
        fitted = [v + 0.1 * g / 49 for v, g in zip(fitted, gradient, strict=True)]
    cal_rng, eval_rng = random.Random(SEED + 1), random.Random(SEED + 2)
    rows, calibration, evaluation = [], [], []
    for i, version in enumerate(versions):
        print(f"[{datetime.now(UTC).isoformat()}] exp10077 generation={i + 1}/50", flush=True)
        opponents = [j for j in range(50) if i != j]
        actual = (
            math.fsum(
                1 / (1 + math.exp(max(-700, min(700, (strengths[j] - strengths[i]) / 0.8))))
                for j in opponents
            )
            / 49
        )
        center = (
            64 * math.fsum(1 / (1 + math.exp(fitted[j] - fitted[i])) for j in opponents) / 49 + 0.5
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
        calibration_n=50 * 31,
        evaluation_n=50 * 64,
        assumption="IID future smoothed 64-match blocks; marginal per generation",
        evidence_scope="offline_synthetic_not_arena_strength",
        passed=all(r["passed"] for r in rows),
    )
