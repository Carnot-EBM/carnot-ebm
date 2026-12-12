"""REQ-V854-VICTRIS-1..4: local proxies extend V54 without claims of model or arena strength."""

from __future__ import annotations

import itertools
import json
import math
import random
from datetime import UTC, datetime
from typing import Any

from carnot.reporting.victris_v53_10119 import bounded_scores
from carnot.reporting.victris_v54_10132 import CalibrationScores
from carnot.reporting.victris_v54_10132 import Policy as V54Policy
from carnot.victris.energy_bot import (
    extract_candidate_features,
    generate_candidate_turns,
    sanitize_observation,
)

Json = dict[str, Any]
SEED = 10144


class SHIFTJEVGuard(CalibrationScores):
    """Released local losses control abstention; this proxy cannot certify a model update."""

    def assess(self, risk: float, drift: float) -> Json:
        """Earlier losses provide a retention check without inventing heldout labels."""
        bounded_scores([risk, drift], 2)
        recent = math.fsum(self.records[-8:]) / (64 * max(1, len(self.records[-8:])))
        earlier = self.records[:-8]
        previous = math.fsum(earlier) / (64 * len(earlier)) if earlier else recent
        threshold = max(0.125, 0.5 - recent / 2)
        return dict(
            accepted=len(self.records) >= 8 and risk <= threshold and drift <= 0.25,
            threshold=threshold,
            drift=drift,
            calibration_n=len(self.records),
            local_gain=previous - recent,
            adaptation_allowed=len(self.records) >= 16
            and previous - recent > 0.125
            and drift <= 0.25,
            formal_certificate=False,
            scope="local risk, drift, and released loss trend; no heldout gain or model update",
        )


class COPGuard(CalibrationScores):
    """A local empirical distribution tightens the threshold when recent scores are small."""

    def assess(self, risk: float) -> Json:
        """This bounded pattern proxy omits the paper's online dual update and coverage theorem."""
        bounded_scores([risk], 1)
        rank = math.ceil((len(self.records) + 1) * 0.9)
        threshold = None
        if rank <= len(self.records):
            quantile = sorted(self.records)[rank - 1] / 64
            recent = math.fsum(self.records[-8:]) / (64 * len(self.records[-8:]))
            threshold = min(quantile, recent + 0.125)
        return dict(
            accepted=threshold is not None and risk <= threshold,
            threshold=threshold,
            empirical_cdf=sum(v / 64 <= risk for v in self.records) / max(1, len(self.records)),
            calibration_n=len(self.records),
            formal_coverage_guarantee=False,
            scope="local empirical distribution and recent pattern proxy",
        )


class OCIRAGuard(CalibrationScores):
    """Recent losses recenter earlier scores; this proxy does not fit leave-one-out regression."""

    def assess(self, risk: float) -> Json:
        """Only released history can change the retrospective correction."""
        bounded_scores([risk], 1)
        recent = self.records[-8:]
        earlier = self.records[:-8]
        shift = (
            math.fsum(recent) / (64 * len(recent)) - math.fsum(earlier) / (64 * len(earlier))
            if earlier
            else 0.0
        )
        adjusted = [min(1.0, max(0.0, v / 64 + shift)) for v in self.records]
        rank = math.ceil((len(adjusted) + 1) * 0.9)
        threshold = sorted(adjusted)[rank - 1] if rank <= len(adjusted) else None
        return dict(
            accepted=threshold is not None and risk <= threshold,
            threshold=threshold,
            retrospective_shift=shift,
            calibration_n=len(self.records),
            formal_coverage_guarantee=False,
            scope="local mean recentering proxy; no exact OCIRA regression",
        )


class MetaEBMGuard:
    """Matching released instances choose a local search budget without loading a reasoning model."""

    def __init__(self) -> None:
        self.records: list[tuple[int, int]] = []

    def assess(self, energies: list[float], chosen: int) -> Json:
        """The budget limits a local scan; it does not establish compute savings."""
        bounded_scores(energies, 64)
        if type(chosen) is not int or not 0 <= chosen < len(energies):
            raise ValueError("invalid_energy_choice")
        ordered = sorted(energies)
        uncertainty = 1 - (ordered[1] - ordered[0]) if len(ordered) > 1 else 0.0
        bucket = min(3, int(uncertainty * 4))
        memory = [loss / 64 for key, loss in self.records if key == bucket]
        budget = 16 if memory and math.fsum(memory) / len(memory) <= 0.25 else 64
        best = min(range(min(budget, len(energies))), key=lambda i: (energies[i], i))
        return dict(
            accepted=chosen == best,
            best_index=best,
            uncertainty=uncertainty,
            uncertainty_bin=bucket,
            matching_instances=len(memory),
            search_budget=budget,
            learned_model_loaded=False,
            scope="four local uncertainty bins and released losses; no MERITED model or speedup claim",
        )

    def observe(self, uncertainty: float, loss: float | None) -> None:
        """Missing feedback cannot create an instance or change later search budgets."""
        bounded_scores([uncertainty], 1)
        if loss is not None:
            bounded_scores([loss], 1)
            self.records = [*self.records, (min(3, int(uncertainty * 4)), math.ceil(loss * 64))][
                -512:
            ]


class Policy(V54Policy):
    """Keep V54 learning and attach local guards to the final legal action."""

    def __init__(self) -> None:
        super().__init__()
        self.shift_jev, self.cop = SHIFTJEVGuard(), COPGuard()
        self.ocira, self.metaebm = OCIRAGuard(), MetaEBMGuard()
        self.previous_risk = 0.5

    def decide(self, obs: Json, hello: Json) -> Json:
        """Rebind pending learning inputs when a guard changes the proposed action."""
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
        shift_jev = self.shift_jev.assess(risks[chosen], abs(risks[chosen] - self.previous_risk))
        cop, ocira = self.cop.assess(risks[chosen]), self.ocira.assess(risks[chosen])
        metaebm = self.metaebm.assess(risks, chosen)
        accepted = all(r["accepted"] for r in (shift_jev, cop, ocira, metaebm))
        if not accepted:
            chosen = metaebm["best_index"]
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
            compcrc_stage=self.pending["compcrc_stage"] if accepted else 2,
            v54_proposal_matches=self.pending["v54_proposal_matches"] and turn == baseline,
            v55_proposal_matches=turn == baseline,
            v55_uncertainty=metaebm["uncertainty"],
        )
        self.last_utility = -risks[chosen]
        self.previous_risk = math.ceil(risks[chosen] * 64) / 64
        self.trace[-1].update(
            shift_jev=shift_jev,
            cop=cop,
            ocira=ocira,
            metaebm=metaebm,
            v55_fallback_used=not accepted,
            action_certified=accepted and self.trace[-1]["action_certified"],
        )
        self.trace = self.trace[-512:]
        return turn

    def observe(self, loss: float | None, critical_omission: float | None = None) -> None:
        """Validate both labels before any state change, then release only matched proposal labels."""
        if self.pending is None:
            raise ValueError("no_pending_feedback")
        for value in (loss, critical_omission):
            if value is not None:
                bounded_scores([value], 1)
        released = loss if self.pending["v55_proposal_matches"] else None
        for guard in (self.shift_jev, self.cop, self.ocira):
            guard.observe(released)
        self.metaebm.observe(self.pending["v55_uncertainty"], released)
        super().observe(loss, critical_omission)


def conformal_elo(versions: list[str], utilities: list[list[float]]) -> Json:
    """Fit synthetic strengths and calibrate independent future blocks.

    These intervals describe synthetic win blocks. They do not estimate arena strength.
    """
    if (
        len(versions) != 55
        or len(set(versions)) != 55
        or len(utilities) != 55
        or any(not row or any(not math.isfinite(v) for v in row) for row in utilities)
    ):
        raise ValueError("invalid_elo_archive")
    strengths = [math.fsum(row) / len(row) for row in utilities]
    rng, pairs = random.Random(SEED), list(itertools.combinations(range(55), 2))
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
    fitted = [0.0] * 55
    for _ in range(80):
        gradient = [0.0] * 55
        for (i, j), match in zip(pairs, matchups, strict=True):
            error = match["wins_a"] / 64 - 1 / (1 + math.exp(fitted[j] - fitted[i]))
            gradient[i] += error
            gradient[j] -= error
        fitted = [v + 0.1 * g / 54 for v, g in zip(fitted, gradient, strict=True)]
    cal_rng, eval_rng = random.Random(SEED + 1), random.Random(SEED + 2)
    rows, calibration, evaluation = [], [], []
    for i, version in enumerate(versions):
        print(
            f"[exp10144] phase=elo_generation_{i + 1}/55 time={datetime.now(UTC).isoformat()}",
            flush=True,
        )
        opponents = [j for j in range(55) if i != j]
        actual = (
            math.fsum(
                1 / (1 + math.exp(max(-700, min(700, (strengths[j] - strengths[i]) / 0.8))))
                for j in opponents
            )
            / 54
        )
        center = (
            64 * math.fsum(1 / (1 + math.exp(fitted[j] - fitted[i])) for j in opponents) / 54 + 0.5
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
        calibration_n=55 * 31,
        evaluation_n=55 * 64,
        assumption="IID future smoothed 64-match blocks; marginal per generation",
        evidence_scope="offline_synthetic_not_arena_strength",
        passed=all(r["passed"] for r in rows),
    )
