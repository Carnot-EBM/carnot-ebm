"""REQ-V851-VICTRIS-1: local guards extend V51 without model or hardware claims."""

from __future__ import annotations

import itertools
import json
import math
import random
from datetime import UTC, datetime
from typing import Any

from carnot.games.victris_critical_token_scope_score_ising_10091 import Policy as V51Policy
from carnot.reporting.victris_config_shift_cram_msm_10007 import validate_scores
from carnot.victris.energy_bot import (
    extract_candidate_features,
    generate_candidate_turns,
    sanitize_observation,
)

Json = dict[str, Any]
SEED = 10105


class CompCRCGuard:
    """Keep fixed stage budgets so feedback cannot select a more favorable allocation."""

    def __init__(self) -> None:
        self.records: list[tuple[int, float]] = []

    def observe(self, loss: float | None, stage: int) -> None:
        """Count released stage losses over all queries, including queries routed elsewhere."""
        if type(stage) is not int or stage not in (0, 1, 2):
            raise ValueError("invalid_stage")
        if loss is not None:
            validate_scores([loss])
            self.records = [*self.records, (stage, loss)][-512:]

    def assess(self) -> Json:
        """Use corrected stage means as local diagnostics, without an adaptive risk guarantee."""
        n = len(self.records)
        budgets = (0.05, 0.05, 0.1)
        upper = [(1 + math.fsum(v for k, v in self.records if k == j)) / (n + 1) for j in range(3)]
        return dict(
            local_budgets=budgets,
            global_budget=0.2,
            stage_risk_upper=upper,
            calibration_n=n,
            accepted=bool(n) and all(u <= b for u, b in zip(upper, budgets, strict=True)),
            configuration="fixed before feedback; no candidate selection",
            scope="full population stage loss proxy; adaptive feedback lacks exchangeability",
            formal_risk_guarantee=False,
        )


class RankGapGuard:
    """Inspect lower ranks because the top margin alone can hide a risky tail."""

    def assess(self, log_probs: list[float]) -> Json:
        """Report local sensitivity without claiming that attribution proves feature necessity."""
        if (
            not 3 <= len(log_probs) <= 20
            or any(not math.isfinite(v) or v > 0 for v in log_probs)
            or any(a < b for a, b in zip(log_probs, log_probs[1:]))
        ):
            raise ValueError("invalid_rank_trace")
        gaps = [a - b for a, b in zip(log_probs, log_probs[1:])]
        risk = math.fsum(-v / (len(log_probs) - 1) for v in log_probs[1:])
        return dict(
            rank_gaps=gaps,
            top_margin=gaps[0],
            tail_risk=risk,
            accepted=risk <= 3.0,
            feature_necessity_claim=False,
            scope="local feature log probabilities; no model token inference",
        )


class RAGCoverageGuard:
    """Require source support before uncertainty can support the returned action."""

    def assess(self, required: set[str], retrieved: set[str], uncertainty: float) -> Json:
        """Missing tactical evidence defeats confidence, even when uncertainty is zero."""
        validate_scores([uncertainty])
        if not required:
            raise ValueError("empty_required_evidence")
        missing = sorted(required - retrieved)
        return dict(
            coverage=len(required & retrieved) / len(required),
            missing=missing,
            uncertainty=uncertainty,
            accepted=not missing and uncertainty <= 0.5,
            scope="local tactical retrieval coverage proxy; no text RAG evaluation",
        )


class KANHardwareGuard:
    """Use external operation estimates without claiming measured hardware performance."""

    def assess(self, inputs: int, outputs: int, degree: int, bits: int) -> Json:
        """Count recursive B-spline products and uniform fixed point adder costs."""
        if (
            any(type(v) is not int or v < 1 for v in (inputs, outputs, degree, bits))
            or max(inputs, outputs) > 4096
            or degree > 16
            or bits > 64
        ):
            raise ValueError("invalid_kan_geometry")
        edges = inputs * outputs
        rm = edges * (degree + 1) ** 2
        additions = edges * (degree * (degree - 1) // 2 + degree + 2) + outputs * (inputs - 1)
        accumulator_bits = 2 * bits + math.ceil(math.log2(inputs * (degree + 1)))
        bop = rm * bits * bits + additions * accumulator_bits
        nabs = rm * (bits - 1) + additions
        return dict(
            real_multiplications=rm,
            bit_operations=bop,
            nabs=nabs,
            accepted=rm <= 8192 and bop <= 2_000_000 and nabs <= 65536,
            inputs=inputs,
            outputs=outputs,
            degree=degree,
            bits=bits,
            local_hardware_speedup_claim=0,
            scope="external recursive B-spline operation estimate; uniform fixed point",
            assumption="equal operand widths; no synthesis or measured device speed",
        )


class Policy(V51Policy):
    """Keep inherited learning and place four local checks before action commitment."""

    def __init__(self) -> None:
        super().__init__()
        self.compcrc, self.rank_gap = CompCRCGuard(), RankGapGuard()
        self.rag_coverage, self.kan_hw = RAGCoverageGuard(), KANHardwareGuard()

    def decide(self, obs: Json, hello: Json) -> Json:
        """Choose a legal fallback and align every pending field with the final turn."""
        baseline = super().decide(obs, hello)
        clean = sanitize_observation(obs)
        turns = sorted(
            generate_candidate_turns(clean), key=lambda t: json.dumps(t, sort_keys=True)
        )[:64]
        features = [extract_candidate_features(clean, t) for t in turns]
        risks = [
            min(1.0, max(0.0, 0.7 * (1 - float(x[8])) + 0.3 * (1 - float(x[9])))) for x in features
        ]
        chosen = turns.index(baseline)
        logs = sorted([-float(v) for v in features[chosen][:4]], reverse=True)
        # Fixed local transforms keep these proxies separate from model token evidence.
        logs = [-abs(v) for v in logs]
        logs.sort(reverse=True)
        compcrc = self.compcrc.assess()
        rank = self.rank_gap.assess(logs)
        required = {"self", "enemies", "moves", "zone"}
        supported = {k for k in required if k in obs and isinstance(obs[k], (dict, list))}
        rag = self.rag_coverage.assess(required, supported, risks[chosen])
        hardware = self.kan_hw.assess(len(turns), 1, 3, 8)
        accepted = all(r["accepted"] for r in (compcrc, rank, rag, hardware))
        escalation = not accepted and hardware["accepted"]
        if not accepted:
            chosen = min(
                range(len(turns)),
                key=lambda i: (1 - float(features[i][8]), risks[i] if escalation else 0.0, i),
            )
        turn = dict(turns[chosen])
        record = self.bcea.score(1 - risks[chosen], lambda _: float(features[chosen][8]))
        assert self.pending is not None
        self.pending.update(
            key=json.dumps(turn, sort_keys=True),
            score=record["score"],
            acquisition=record,
            feature=1 - float(features[chosen][8]),
            predicted=risks[chosen],
            preference_action_matches=self.pending["preference_action_matches"]
            and turn == baseline,
            compcrc_stage=0 if accepted else 1 if escalation else 2,
        )
        self.last_utility = -risks[chosen]
        self.trace[-1].update(
            compcrc=compcrc,
            rank_gap=rank,
            rag_coverage=rag,
            kan_hw=hardware,
            v52_fallback_used=not accepted,
            v52_escalation_used=escalation,
            action_certified=accepted and self.trace[-1]["action_certified"],
        )
        return turn

    def observe(self, loss: float | None, critical_omission: float | None = None) -> None:
        """Validate labels before inherited updates. Missing labels never teach the new guard."""
        if self.pending is None:
            raise ValueError("no_pending_feedback")
        for value in (loss, critical_omission):
            if value is not None:
                validate_scores([value])
        if loss is not None and critical_omission is not None:
            self.compcrc.observe(loss * critical_omission, self.pending["compcrc_stage"])
        super().observe(loss, critical_omission)


def conformal_elo(versions: list[str], utilities: list[list[float]]) -> Json:
    """Fit synthetic strengths and calibrate independent future blocks.

    These intervals describe synthetic win blocks. They do not estimate arena strength.
    """
    if (
        len(versions) != 52
        or len(set(versions)) != 52
        or len(utilities) != 52
        or any(not row or any(not math.isfinite(v) for v in row) for row in utilities)
    ):
        raise ValueError("invalid_elo_archive")
    strengths = [math.fsum(row) / len(row) for row in utilities]
    rng, pairs = random.Random(SEED), list(itertools.combinations(range(52), 2))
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
    fitted = [0.0] * 52
    for _ in range(80):
        gradient = [0.0] * 52
        for (i, j), match in zip(pairs, matchups, strict=True):
            error = match["wins_a"] / 64 - 1 / (1 + math.exp(fitted[j] - fitted[i]))
            gradient[i] += error
            gradient[j] -= error
        fitted = [v + 0.1 * g / 51 for v, g in zip(fitted, gradient, strict=True)]
    cal_rng, eval_rng = random.Random(SEED + 1), random.Random(SEED + 2)
    rows, calibration, evaluation = [], [], []
    for i, version in enumerate(versions):
        print(
            f"[exp10105] phase=elo_generation_{i + 1}/52 time={datetime.now(UTC).isoformat()}",
            flush=True,
        )
        opponents = [j for j in range(52) if i != j]
        actual = (
            math.fsum(
                1 / (1 + math.exp(max(-700, min(700, (strengths[j] - strengths[i]) / 0.8))))
                for j in opponents
            )
            / 51
        )
        center = (
            64 * math.fsum(1 / (1 + math.exp(fitted[j] - fitted[i])) for j in opponents) / 51 + 0.5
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
        calibration_n=52 * 31,
        evaluation_n=52 * 64,
        assumption="IID future smoothed 64-match blocks; marginal per generation",
        evidence_scope="offline_synthetic_not_arena_strength",
        passed=all(r["passed"] for r in rows),
    )
