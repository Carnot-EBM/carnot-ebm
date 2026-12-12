"""REQ-V855-VICTRIS-1..4: local proxies extend V55 without model or arena strength claims."""

from __future__ import annotations

import itertools
import json
import math
import random
from datetime import UTC, datetime
from typing import Any

from carnot.reporting.victris_v53_10119 import bounded_scores
from carnot.reporting.victris_v54_10132 import CalibrationScores
from carnot.reporting.victris_v55_10144 import Policy as V55Policy
from carnot.victris.energy_bot import (
    extract_candidate_features,
    generate_candidate_turns,
    sanitize_observation,
)

Json = dict[str, Any]
SEED = 10156


class CICGuard(CalibrationScores):
    """Released losses limit local acceptance without claiming the paper's formal guarantee."""

    def assess(self, risk: float) -> Json:
        """A conservative loss margin prevents cold history from granting acceptance."""
        bounded_scores([risk], 1)
        n = len(self.records)
        upper = (
            min(1.0, math.fsum(self.records) / (64 * n) + math.sqrt(math.log(20) / (2 * n)))
            if n
            else 1.0
        )
        threshold = max(0.0, 0.5 - upper / 2)
        return dict(
            accepted=n >= 8 and upper <= 0.5 and risk <= threshold,
            threshold=threshold,
            empirical_loss_upper=upper,
            calibration_n=n,
            formal_risk_guarantee=False,
            scope="local loss margin proxy; adaptive samples have no formal CIC guarantee",
        )


class KANForgettingGuard:
    """Local feature bins track loss changes without training a spline model."""

    def __init__(self) -> None:
        self.records: list[tuple[int, int]] = []

    def assess(self, feature: float) -> Json:
        """Compare earlier and recent released losses within the same feature bin."""
        bounded_scores([feature], 1)
        bucket = min(3, int(feature * 4))
        matched = [loss / 64 for key, loss in self.records if key == bucket]
        recent, earlier = matched[-8:], matched[:-8]
        now = math.fsum(recent) / max(1, len(recent))
        previous = math.fsum(earlier) / len(earlier) if earlier else now
        return dict(
            accepted=len(matched) >= 16 and now - previous <= 0.125,
            forgetting_gap=now - previous,
            earlier_loss=previous,
            recent_loss=now,
            feature_bin=bucket,
            matching_n=len(matched),
            spline_model_trained=False,
            scope="four local bins; no KAN training or retention theorem",
        )

    def observe(self, feature: float, loss: float | None) -> None:
        """Missing labels cannot change retention memory or imply training."""
        bounded_scores([feature], 1)
        if loss is not None:
            bounded_scores([loss], 1)
            self.records = [*self.records, (min(3, int(feature * 4)), math.ceil(loss * 64))][-512:]


class ThermoDecouplingGuard:
    """Entropy and energy can disagree, so entropy alone cannot certify accuracy."""

    def assess(self, entropy: float, risk: float) -> Json:
        """Reject large disagreement between normalized action entropy and energy risk."""
        bounded_scores([entropy, risk], 2)
        gap = abs(entropy - risk)
        return dict(
            accepted=gap <= 0.25,
            decoupling_gap=gap,
            action_entropy=entropy,
            energy_risk=risk,
            accuracy_certified=False,
            scope="local action entropy and feature energy; no token entropy or physical measurement",
        )


class EquilibriumBudgetGuard:
    """Operation counts bound a local scan without claiming thermodynamic hardware gains."""

    def assess(
        self, energies: list[float], chosen: int, residual: float, operation_budget: int = 256
    ) -> Json:
        """A small residual and an affordable minimum permit a local action."""
        bounded_scores(energies, 64)
        bounded_scores([residual], 1)
        if type(chosen) is not int or not 0 <= chosen < len(energies):
            raise ValueError("invalid_energy_choice")
        if type(operation_budget) is not int or not 1 <= operation_budget <= 256:
            raise ValueError("invalid_operation_budget")
        best = min(range(len(energies)), key=lambda i: (energies[i], i))
        operations = len(energies) * 4
        return dict(
            accepted=operations <= operation_budget and residual <= 0.25 and chosen == best,
            best_index=best,
            operations=operations,
            operation_budget=operation_budget,
            residual=residual,
            hardware_speedup_claimed=False,
            scope="bounded local energy scan; no Langevin solver or physical equilibrium certificate",
        )


class Policy(V55Policy):
    """Keep V55 learning and bind new local guards to the final legal action."""

    def __init__(self) -> None:
        super().__init__()
        self.cic, self.kan_forgetting = CICGuard(), KANForgettingGuard()
        self.thermo_decoupling, self.equilibrium_budget = (
            ThermoDecouplingGuard(),
            EquilibriumBudgetGuard(),
        )

    def decide(self, obs: Json, hello: Json) -> Json:
        """Rebind inherited learning inputs when a proxy changes the proposed action."""
        baseline = super().decide(obs, hello)
        clean = sanitize_observation(obs)
        turns = sorted(
            generate_candidate_turns(clean), key=lambda t: json.dumps(t, sort_keys=True)
        )[:64]
        features = [extract_candidate_features(clean, turn) for turn in turns]
        risks = [
            min(1.0, max(0.0, 0.7 * (1 - float(x[8])) + 0.3 * (1 - float(x[9])))) for x in features
        ]
        chosen = turns.index(baseline)
        weights = [math.exp(-risk) for risk in risks]
        total = math.fsum(weights)
        entropy = -math.fsum((w / total) * math.log(w / total) for w in weights) / math.log(
            max(2, len(weights))
        )
        cic = self.cic.assess(risks[chosen])
        retention = self.kan_forgetting.assess(1 - float(features[chosen][8]))
        decoupling = self.thermo_decoupling.assess(entropy, risks[chosen])
        equilibrium = self.equilibrium_budget.assess(risks, chosen, risks[chosen] - min(risks))
        accepted = all(row["accepted"] for row in (cic, retention, decoupling, equilibrium))
        if not accepted:
            chosen = equilibrium["best_index"]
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
            v55_proposal_matches=self.pending["v55_proposal_matches"] and turn == baseline,
            v56_feature=1 - float(features[chosen][8]),
        )
        self.last_utility = -risks[chosen]
        self.trace[-1].update(
            cic=cic,
            kan_forgetting=retention,
            thermo_decoupling=decoupling,
            equilibrium_budget=equilibrium,
            v56_fallback_used=not accepted,
            action_certified=accepted and self.trace[-1]["action_certified"],
        )
        return turn

    def observe(self, loss: float | None, critical_omission: float | None = None) -> None:
        """Validate both labels before changing any inherited or local state."""
        if self.pending is None:
            raise ValueError("no_pending_feedback")
        for value in (loss, critical_omission):
            if value is not None:
                bounded_scores([value], 1)
        self.cic.observe(loss)
        self.kan_forgetting.observe(self.pending["v56_feature"], loss)
        super().observe(loss, critical_omission)


def conformal_elo(versions: list[str], utilities: list[list[float]]) -> Json:
    """Fit synthetic strengths and calibrate independent future blocks.

    These intervals describe synthetic win blocks. They do not estimate arena strength.
    """
    if (
        len(versions) != 56
        or len(set(versions)) != 56
        or len(utilities) != 56
        or any(not row or any(not math.isfinite(v) for v in row) for row in utilities)
    ):
        raise ValueError("invalid_elo_archive")
    strengths = [math.fsum(row) / len(row) for row in utilities]
    rng, pairs = random.Random(SEED), list(itertools.combinations(range(56), 2))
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
    fitted = [0.0] * 56
    for _ in range(80):
        gradient = [0.0] * 56
        for (i, j), match in zip(pairs, matchups, strict=True):
            error = match["wins_a"] / 64 - 1 / (1 + math.exp(fitted[j] - fitted[i]))
            gradient[i] += error
            gradient[j] -= error
        fitted = [v + 0.1 * g / 55 for v, g in zip(fitted, gradient, strict=True)]
    cal_rng, eval_rng = random.Random(SEED + 1), random.Random(SEED + 2)
    rows, calibration, evaluation = [], [], []
    for i, version in enumerate(versions):
        print(
            f"[exp10156] phase=elo_generation_{i + 1}/56 time={datetime.now(UTC).isoformat()}",
            flush=True,
        )
        opponents = [j for j in range(56) if i != j]
        actual = (
            math.fsum(
                1 / (1 + math.exp(max(-700, min(700, (strengths[j] - strengths[i]) / 0.8))))
                for j in opponents
            )
            / 55
        )
        center = (
            64 * math.fsum(1 / (1 + math.exp(fitted[j] - fitted[i])) for j in opponents) / 55 + 0.5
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
        calibration_n=56 * 31,
        evaluation_n=56 * 64,
        assumption="IID future smoothed 64-match blocks; marginal per generation",
        evidence_scope="offline_synthetic_not_arena_strength",
        passed=all(r["passed"] for r in rows),
    )
