"""REQ-V850-VICTRIS-1: bounded CPU controls extend the unchanged V849 policy.

Local energy proxies do not measure language model tokens or arena strength.
"""

from __future__ import annotations

import itertools
import json
import math
import random
from datetime import UTC, datetime
from typing import Any

from carnot.games.victris_detent_severity_cfc_caelum_10077 import Policy as V50Policy
from carnot.reporting.victris_config_shift_cram_msm_10007 import validate_scores
from carnot.victris.energy_bot import (
    extract_candidate_features,
    generate_candidate_turns,
    sanitize_observation,
)

Json = dict[str, Any]
SEED = 10091


class CriticalTokenGuard:
    """Find high attributed risk in local decision traces."""

    def assess(self, log_probs: list[float], energies: list[float]) -> Json:
        """Combine surprisal changes and energy changes without model activations."""
        if (
            not 1 <= len(log_probs) <= 64
            or len(log_probs) != len(energies)
            or any(not math.isfinite(v) or v > 0 for v in log_probs)
            or any(not math.isfinite(v) or v < 0 or v > 1 for v in energies)
        ):
            raise ValueError("invalid_attribution_trace")
        weights = [
            abs(p - (log_probs[i - 1] if i else 0.0)) + abs(e - (energies[i - 1] if i else 0.0))
            for i, (p, e) in enumerate(zip(log_probs, energies, strict=True))
        ]
        scale = max(weights)
        weights = [w / scale if scale else 0.0 for w in weights]
        total = math.fsum(weights)
        attribution = [w / total if total else 0.0 for w in weights]
        step = max(range(len(weights)), key=lambda i: (weights[i], -i))
        risk = attribution[step] * energies[step]
        return dict(
            critical_step=step,
            attribution=attribution,
            attributed_risk=risk,
            accepted=risk <= 0.35,
            scope="local feature log-probability and energy proxy",
        )


class SCOPEJudge:
    """Calibrate a fixed entropy grid with released preference surrogates."""

    def __init__(self) -> None:
        self.records: list[tuple[float, float]] = []

    def observe(self, entropy: float, error: float) -> None:
        """Keep binary released errors. Missing feedback never reaches this method."""
        validate_scores([entropy, error])
        if error not in (0.0, 1.0):
            raise ValueError("invalid_preference_error")
        self.records = [*self.records, (entropy, error)][-512:]

    def assess(self, forward_a: float, reverse_first_b: float) -> Json:
        """Map the reverse first-position probability back to candidate A."""
        validate_scores([forward_a, reverse_first_b])
        probability = (forward_a + 1 - reverse_first_b) / 2
        entropy = -math.fsum(p * math.log2(p) for p in (probability, 1 - probability) if p > 0)
        rows = [
            dict(threshold=t, linearized_sum=math.fsum(e - 0.2 for s, e in self.records if s <= t))
            for t in (0.0, 0.25, 0.5, 0.75, 1.0)
        ]
        feasible = [r for r in rows if r["linearized_sum"] <= -1]
        threshold = feasible[-1]["threshold"] if feasible else -1.0
        return dict(
            entropy=entropy,
            preference="a" if probability >= 0.5 else "b",
            threshold=threshold,
            accepted=entropy <= threshold,
            linearized_sum=feasible[-1]["linearized_sum"] if feasible else 0.0,
            calibration_n=len(self.records),
            alpha=0.2,
            rows=rows,
            assumption="exchangeable pairs; fixed proxy; tactical error surrogate",
        )


class SCoREController:
    """Use risk-adjusted e-values and summable spending for continuous loss."""

    def __init__(self) -> None:
        self.losses: list[float] = []
        self.decisions = 0

    def observe(self, loss: float | None) -> None:
        """Store only released bounded losses. Keep the decision counter unchanged."""
        if loss is not None:
            validate_scores([loss])
            self.losses = [*self.losses, loss][-512:]

    def assess(self) -> Json:
        """Bound expected cumulative selected harm under per-time exchangeability."""
        self.decisions += 1
        n = len(self.losses)
        e_value = (n + 1) / (1 + math.fsum(self.losses))
        spend = 0.35 / (self.decisions * (self.decisions + 1))
        return dict(
            e_value=e_value,
            alpha_spent=spend,
            decision_index=self.decisions,
            accepted=bool(n) and e_value >= 1 / spend,
            calibration_n=n,
            assumption="per-time exchangeable bounded losses; expected cumulative selected harm",
            conditional_accepted_risk_claim=False,
            dependent_product_used=False,
        )


class IsingCostGuard:
    """Account for four resources before a bounded CPU escalation."""

    def assess(
        self,
        *,
        compute_ops: float,
        memory_bytes: float,
        sync_steps: float,
        communication_bytes: float,
    ) -> Json:
        """Reject excess costs. The external paper supplies no local hardware evidence."""
        costs = dict(
            compute_ops=compute_ops,
            memory_bytes=memory_bytes,
            sync_steps=sync_steps,
            communication_bytes=communication_bytes,
        )
        limits = dict(
            compute_ops=8192.0, memory_bytes=65536.0, sync_steps=8.0, communication_bytes=4096.0
        )
        if any(not math.isfinite(v) or v < 0 for v in costs.values()):
            raise ValueError("invalid_escalation_cost")
        return dict(
            costs=costs,
            limits=limits,
            accepted=all(v <= limits[k] for k, v in costs.items()),
            local_hardware_speedup_claim=0,
            scope="external cost model; CPU operation estimates",
        )


class Policy(V50Policy):
    """Keep V849 learning. Gate commitment with four new CPU controls."""

    def __init__(self) -> None:
        super().__init__()
        self.critical, self.scope = CriticalTokenGuard(), SCOPEJudge()
        self.score_risk, self.ising = SCoREController(), IsingCostGuard()

    def decide(self, obs: Json, hello: Json) -> Json:
        """Preserve legal actions and align pending feedback with the returned action."""
        baseline = super().decide(obs, hello)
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
        risks = [min(1.0, max(0.0, math.fsum(row))) for row in parts]
        chosen = turns.index(baseline)
        critical = self.critical.assess([-v for v in parts[chosen]], parts[chosen])
        rival = min(
            (i for i in range(len(turns)) if i != chosen), key=lambda i: risks[i], default=chosen
        )
        forward = 1 / (1 + math.exp(8 * (risks[chosen] - risks[rival])))
        reverse = 1 / (1 + math.exp(8 * (risks[rival] - risks[chosen])))
        scope, score = self.scope.assess(forward, reverse), self.score_risk.assess()
        cost = self.ising.assess(
            compute_ops=float(len(turns) * 32),
            memory_bytes=float(len(turns) * 16 * 8),
            sync_steps=1.0,
            communication_bytes=0.0,
        )
        accepted = all(r["accepted"] for r in (critical, scope, score))
        escalation = not accepted and cost["accepted"]
        if not accepted:
            chosen = min(
                range(len(turns)),
                key=lambda i: (1 - float(features[i][8]), risks[i] if escalation else 0.0, i),
            )
        turn = dict(turns[chosen])
        record = self.bcea.score(1 - risks[chosen], lambda _: float(features[chosen][8]))
        self.pending = dict(
            key=json.dumps(turn, sort_keys=True),
            score=record["score"],
            acquisition=record,
            feature=1 - float(features[chosen][8]),
            predicted=risks[chosen],
            preference_entropy=scope["entropy"],
            preference_action_matches=turn == baseline,
        )
        self.last_utility = -risks[chosen]
        self.trace[-1].update(
            critical_token=critical,
            scope=scope,
            score_evalue=score,
            ising_cost=cost,
            escalation_used=escalation,
            v51_fallback_used=not accepted,
            action_certified=accepted and self.trace[-1]["action_certified"],
        )
        return turn

    def observe(self, loss: float | None, critical_omission: float | None = None) -> None:
        """Validate both labels before any inherited or new calibration updates."""
        if self.pending is None:
            raise ValueError("no_pending_feedback")
        for value in (loss, critical_omission):
            if value is not None:
                validate_scores([value])
        if loss is not None and critical_omission is not None:
            if self.pending["preference_action_matches"]:
                self.scope.observe(self.pending["preference_entropy"], float(loss >= 0.5))
            self.score_risk.observe(loss * critical_omission)
        super().observe(loss, critical_omission)


def conformal_elo(versions: list[str], utilities: list[list[float]]) -> Json:
    """Fit synthetic strengths and calibrate independent future blocks.

    These intervals describe synthetic win blocks. They do not estimate arena strength.
    """
    if (
        len(versions) != 51
        or len(set(versions)) != 51
        or len(utilities) != 51
        or any(not row or any(not math.isfinite(v) for v in row) for row in utilities)
    ):
        raise ValueError("invalid_elo_archive")
    strengths = [math.fsum(row) / len(row) for row in utilities]
    rng, pairs = random.Random(SEED), list(itertools.combinations(range(51), 2))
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
    fitted = [0.0] * 51
    for _ in range(80):
        gradient = [0.0] * 51
        for (i, j), match in zip(pairs, matchups, strict=True):
            error = match["wins_a"] / 64 - 1 / (1 + math.exp(fitted[j] - fitted[i]))
            gradient[i] += error
            gradient[j] -= error
        fitted = [v + 0.1 * g / 50 for v, g in zip(fitted, gradient, strict=True)]
    cal_rng, eval_rng = random.Random(SEED + 1), random.Random(SEED + 2)
    rows, calibration, evaluation = [], [], []
    for i, version in enumerate(versions):
        print(
            f"[exp10091] phase=elo_generation_{i + 1}/51 time={datetime.now(UTC).isoformat()}",
            flush=True,
        )
        opponents = [j for j in range(51) if i != j]
        actual = (
            math.fsum(
                1 / (1 + math.exp(max(-700, min(700, (strengths[j] - strengths[i]) / 0.8))))
                for j in opponents
            )
            / 50
        )
        center = (
            64 * math.fsum(1 / (1 + math.exp(fitted[j] - fitted[i])) for j in opponents) / 50 + 0.5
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
        calibration_n=51 * 31,
        evaluation_n=51 * 64,
        assumption="IID future smoothed 64-match blocks; marginal per generation",
        evidence_scope="offline_synthetic_not_arena_strength",
        passed=all(r["passed"] for r in rows),
    )
