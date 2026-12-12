"""REQ-V853-VICTRIS-1..5: bounded local guards extend the unchanged V53 policy."""

from __future__ import annotations

import itertools
import json
import math
import random
from collections import Counter
from datetime import UTC, datetime
from typing import Any

from carnot.reporting.victris_v53_10119 import Policy as V53Policy
from carnot.reporting.victris_v53_10119 import bounded_scores
from carnot.victris.energy_bot import (
    extract_candidate_features,
    generate_candidate_turns,
    sanitize_observation,
)

Json = dict[str, Any]
SEED = 10132


class CalibrationScores:
    """Keep finite calibration states for local margin and geometry scores."""

    def __init__(self) -> None:
        self.records: list[int] = []

    def observe(self, score: float | None) -> None:
        """Store only released scores on a fixed 65 point grid."""
        if score is not None:
            bounded_scores([score], 1)
            self.records = [*self.records, math.ceil(score * 64)][-512:]


class GeoCAGuard(CalibrationScores):
    """Check local confidence against released geometry calibration."""

    def assess(self, margins: list[float], distances: list[float]) -> Json:
        """Calibrate a local score without claiming measured model geometry."""
        bounded_scores(margins, 64)
        bounded_scores(distances, 64)
        if len(margins) != len(distances):
            raise ValueError("invalid_geometry")
        score = max((1 - m + d) / 2 for m, d in zip(margins, distances, strict=True))
        rank = math.ceil((len(self.records) + 1) * 0.9)
        threshold = sorted(self.records)[rank - 1] / 64 if rank <= len(self.records) else None
        return dict(
            score=score,
            threshold=threshold,
            calibration_n=len(self.records),
            accepted=threshold is not None and score <= threshold,
            formal_coverage_guarantee=False,
            scope="local margin and feature geometry proxy",
        )


class ExAULGuard:
    """Update one of four thresholds from selected action feedback only."""

    def __init__(self) -> None:
        self.state = 2
        self.pending: int | None = None
        self.records: list[tuple[int, int]] = []

    def assess(self, risk: float) -> Json:
        """Save the selected threshold before feedback can change it."""
        bounded_scores([risk], 1)
        if self.pending is not None:
            raise ValueError("pending_bandit_feedback")
        self.pending = self.state
        threshold = (self.state + 1) / 4
        return dict(
            selected_arm=self.state,
            threshold=threshold,
            accepted=risk <= threshold,
            feedback_n=len(self.records),
            formal_regret_guarantee=False,
            scope="deterministic selected feedback adaptation; no unselected labels",
        )

    def observe(self, loss: float | None) -> None:
        """Missing feedback clears the pending query without changing learned state."""
        if self.pending is None:
            raise ValueError("no_pending_bandit_feedback")
        if loss is not None:
            bounded_scores([loss], 1)
            self.records = [*self.records, (self.pending, math.ceil(loss * 64))][-512:]
            self.state = max(0, self.state - 1) if loss > 0.2 else min(3, self.state + 1)
        self.pending = None


class TECPGuard(CalibrationScores):
    """Calibrate local action token entropy on the same finite score grid."""

    def assess(self, samples: list[list[int]]) -> Json:
        """Use position entropy from local action samples, without model token claims."""
        if (
            not 2 <= len(samples) <= 16
            or not 1 <= len(samples[0]) <= 16
            or any(len(s) != len(samples[0]) for s in samples)
            or any(type(t) is not int or not 0 <= t < 64 for s in samples for t in s)
        ):
            raise ValueError("invalid_token_samples")
        entropies = []
        for column in zip(*samples, strict=True):
            probabilities = [n / len(samples) for n in Counter(column).values()]
            entropies.append(
                -math.fsum(p * math.log(p) for p in probabilities) / math.log(len(samples))
            )
        score = min(1.0, max(0.0, math.fsum(entropies) / len(entropies)))
        rank = math.ceil((len(self.records) + 1) * 0.9)
        threshold = sorted(self.records)[rank - 1] / 64 if rank <= len(self.records) else None
        return dict(
            score=score,
            token_entropies=entropies,
            threshold=threshold,
            calibration_n=len(self.records),
            accepted=threshold is not None and score <= threshold,
            formal_coverage_guarantee=False,
            scope="local action token samples; no model token evidence",
        )


class EnerGNNGuard:
    """Enumerate a bounded feasible set before accepting an energy minimum."""

    def assess(self, energies: list[float], violations: list[float], chosen: int) -> Json:
        """Hard constraints take priority over the unconstrained energy ranking."""
        bounded_scores(energies, 64)
        bounded_scores(violations, 64)
        if (
            len(energies) != len(violations)
            or any(v not in (0, 1) for v in violations)
            or type(chosen) is not int
            or not 0 <= chosen < len(energies)
        ):
            raise ValueError("invalid_constraint_geometry")
        feasible = [i for i, v in enumerate(violations) if v == 0]
        best = min(feasible, key=lambda i: (energies[i], i)) if feasible else None
        return dict(
            best_index=best,
            feasible_n=len(feasible),
            accepted=best is not None
            and violations[chosen] == 0
            and energies[chosen] == energies[best],
            learned_graph_model=False,
            scope="exact bounded local enumeration; no learned solver claim",
        )


class Policy(V53Policy):
    """Preserve inherited learning and guard the final legal action."""

    def __init__(self) -> None:
        super().__init__()
        self.geoca, self.exaul = GeoCAGuard(), ExAULGuard()
        self.tecp, self.energnn = TECPGuard(), EnerGNNGuard()

    def decide(self, obs: Json, hello: Json) -> Json:
        """Realign pending feedback after any guard selects a fallback."""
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
        margin = max(
            0.0, min((v for i, v in enumerate(risks) if i != chosen), default=1.0) - risks[chosen]
        )
        distance = min(1.0, abs(float(features[chosen][8]) - float(features[chosen][9])))
        geoca = self.geoca.assess([margin], [distance])
        exaul = self.exaul.assess(risks[chosen])
        samples = [
            [ord(c) % 64 for c in json.dumps(t, sort_keys=True)[:16].ljust(16)] for t in turns[:16]
        ]
        tecp = self.tecp.assess(samples if len(samples) > 1 else samples * 2)
        energnn = self.energnn.assess(risks, [float(x[8] < 0.5) for x in features], chosen)
        accepted = all(r["accepted"] for r in (geoca, exaul, tecp, energnn))
        if not accepted:
            chosen = (
                energnn["best_index"]
                if energnn["best_index"] is not None
                else min(range(len(turns)), key=lambda i: (risks[i], i))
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
            compcrc_stage=self.pending["compcrc_stage"] if accepted else 2,
            v54_proposal_matches=turn == baseline,
            geoca_score=geoca["score"],
            tecp_score=tecp["score"],
        )
        self.last_utility = -risks[chosen]
        self.trace[-1].update(
            geoca=geoca,
            exaul=exaul,
            tecp=tecp,
            energnn=energnn,
            v54_fallback_used=not accepted,
            action_certified=accepted and self.trace[-1]["action_certified"],
        )
        self.trace = self.trace[-512:]
        return turn

    def observe(self, loss: float | None, critical_omission: float | None = None) -> None:
        """Validate all labels before changing any inherited or new state."""
        if self.pending is None:
            raise ValueError("no_pending_feedback")
        for value in (loss, critical_omission):
            if value is not None:
                bounded_scores([value], 1)
        matched = self.pending["v54_proposal_matches"]
        self.exaul.observe(loss if matched else None)
        if matched and loss == 0.0:
            self.geoca.observe(self.pending["geoca_score"])
            self.tecp.observe(self.pending["tecp_score"])
        super().observe(loss, critical_omission)


def conformal_elo(versions: list[str], utilities: list[list[float]]) -> Json:
    """Fit synthetic strengths and calibrate independent future blocks.

    These intervals describe synthetic win blocks. They do not estimate arena strength.
    """
    if (
        len(versions) != 54
        or len(set(versions)) != 54
        or len(utilities) != 54
        or any(not row or any(not math.isfinite(v) for v in row) for row in utilities)
    ):
        raise ValueError("invalid_elo_archive")
    strengths = [math.fsum(row) / len(row) for row in utilities]
    rng, pairs = random.Random(SEED), list(itertools.combinations(range(54), 2))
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
    fitted = [0.0] * 54
    for _ in range(80):
        gradient = [0.0] * 54
        for (i, j), match in zip(pairs, matchups, strict=True):
            error = match["wins_a"] / 64 - 1 / (1 + math.exp(fitted[j] - fitted[i]))
            gradient[i] += error
            gradient[j] -= error
        fitted = [v + 0.1 * g / 53 for v, g in zip(fitted, gradient, strict=True)]
    cal_rng, eval_rng = random.Random(SEED + 1), random.Random(SEED + 2)
    rows, calibration, evaluation = [], [], []
    for i, version in enumerate(versions):
        print(
            f"[exp10132] phase=elo_generation_{i + 1}/54 time={datetime.now(UTC).isoformat()}",
            flush=True,
        )
        opponents = [j for j in range(54) if i != j]
        actual = (
            math.fsum(
                1 / (1 + math.exp(max(-700, min(700, (strengths[j] - strengths[i]) / 0.8))))
                for j in opponents
            )
            / 53
        )
        center = (
            64 * math.fsum(1 / (1 + math.exp(fitted[j] - fitted[i])) for j in opponents) / 53 + 0.5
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
        calibration_n=54 * 31,
        evaluation_n=54 * 64,
        assumption="IID future smoothed 64-match blocks; marginal per generation",
        evidence_scope="offline_synthetic_not_arena_strength",
        passed=all(r["passed"] for r in rows),
    )
