"""REQ-V852-VICTRIS-1..5: bounded tactical guards extend the unchanged V52 policy."""

from __future__ import annotations

import cmath
import itertools
import json
import math
import random
from datetime import UTC, datetime
from typing import Any

from carnot.games.victris_compcrc_rankgap_ragcov_kanhw_10105 import Policy as V52Policy
from carnot.victris.energy_bot import (
    extract_candidate_features,
    generate_candidate_turns,
    sanitize_observation,
)

Json = dict[str, Any]
SEED = 10119


def bounded_scores(values: list[float], limit: int) -> None:
    """Reject unsafe inputs before a guard changes state or computes diagnostics."""
    if not 1 <= len(values) <= limit or any(
        type(v) not in (int, float) or not math.isfinite(v) or not 0 <= v <= 1 for v in values
    ):
        raise ValueError("invalid_bounded_scores")


class HalluFieldGuard:
    """Measure temperature sensitivity without claiming access to model logits."""

    def assess(self, energies: list[float]) -> Json:
        """Use fixed temperatures so feedback cannot choose a favorable sweep."""
        bounded_scores(energies, 64)
        rows: list[Json] = []
        for temperature in (0.5, 1.0, 2.0):
            weights = [math.exp(-v / temperature) for v in energies]
            total = math.fsum(weights)
            probabilities = [v / total for v in weights]
            rows.append(
                dict(
                    temperature=temperature,
                    probabilities=probabilities,
                    mean_energy=math.fsum(
                        p * e for p, e in zip(probabilities, energies, strict=True)
                    ),
                    entropy=-math.fsum(p * math.log(p) for p in probabilities),
                )
            )
        drift = (
            math.fsum(
                abs(a - b)
                for a, b in zip(rows[0]["probabilities"], rows[-1]["probabilities"], strict=True)
            )
            / 2
        )
        return dict(
            temperature_rows=rows,
            distribution_drift=drift,
            accepted=drift <= 0.15,
            scope="local candidate energies; no model token evidence",
        )


class CPRGuard:
    """Keep one maximum path score per released query to avoid counting steps as queries."""

    def __init__(self) -> None:
        self.records: list[float] = []

    def observe(self, path_scores: list[float] | None) -> None:
        """Missing feedback must not create calibration labels."""
        if path_scores is not None:
            bounded_scores(path_scores, 16)
            self.records = [*self.records, max(path_scores)][-512:]

    def assess(self, path_scores: list[float]) -> Json:
        """Use a corrected query quantile. Adaptive labels do not prove formal coverage."""
        bounded_scores(path_scores, 16)
        rank = math.ceil((len(self.records) + 1) * 0.9)
        threshold = sorted(self.records)[rank - 1] if rank <= len(self.records) else None
        score = max(path_scores)
        return dict(
            path_score=score,
            threshold=threshold,
            calibration_n=len(self.records),
            accepted=threshold is not None and score <= threshold,
            formal_coverage_guarantee=False,
            scope="query maxima of released tactical loss proxies",
        )


class FunKANLiteGuard:
    """Check factorized edge costs without claiming measured device performance."""

    def assess(self, inputs: int, outputs: int, rank: int, bits: int) -> Json:
        """Compression must reduce parameter count and fit fixed compute and storage limits."""
        if (
            any(type(v) is not int or v < 1 for v in (inputs, outputs, rank, bits))
            or max(inputs, outputs) > 4096
            or rank > 16
            or bits > 64
        ):
            raise ValueError("invalid_funkanlite_geometry")
        parameters = (inputs + outputs) * rank
        operations = parameters * 4
        bit_operations = operations * bits * bits
        storage = math.ceil(parameters * bits / 8)
        return dict(
            parameters=parameters,
            dense_parameters=inputs * outputs,
            operations=operations,
            bit_operations=bit_operations,
            storage_bytes=storage,
            accepted=parameters <= inputs * outputs
            and operations <= 8192
            and bit_operations <= 2_000_000
            and storage <= 65536,
            local_hardware_speedup_claim=0,
            scope="rank factorization with four fixed basis terms; no hardware measurement",
        )


class FesGuard:
    """Inspect bounded proxy spectra without claiming measured attention Laplacians."""

    def assess(self, spectrum: list[float]) -> Json:
        """Heat capacity exposes variation that a mean energy can hide."""
        bounded_scores(spectrum, 64)
        rows = []
        for beta in (0.5, 1.0, 2.0):
            partition = math.fsum(math.exp(-beta * v) for v in spectrum)
            probabilities = [math.exp(-beta * v) / partition for v in spectrum]
            mean = math.fsum(p * e for p, e in zip(probabilities, spectrum, strict=True))
            variance = math.fsum(
                p * (e - mean) ** 2 for p, e in zip(probabilities, spectrum, strict=True)
            )
            form = abs(sum(cmath.exp(1j * beta * e) for e in spectrum)) ** 2 / len(spectrum) ** 2
            rows.append(
                dict(
                    beta=beta,
                    partition=partition,
                    free_energy=-math.log(partition) / beta,
                    entropy=-math.fsum(p * math.log(p) for p in probabilities),
                    heat_capacity=beta * beta * variance,
                    spectral_form_factor=min(1.0, form),
                )
            )
        heat = max(row["heat_capacity"] for row in rows)
        return dict(
            beta_rows=rows,
            max_heat_capacity=heat,
            accepted=heat <= 0.15,
            scope="local candidate spectrum; no model attention evidence",
        )


class Policy(V52Policy):
    """Preserve inherited learning and check four guards before committing each legal action."""

    def __init__(self) -> None:
        super().__init__()
        self.hallufield, self.cpr = HalluFieldGuard(), CPRGuard()
        self.funkanlite, self.fes = FunKANLiteGuard(), FesGuard()

    def decide(self, obs: Json, hello: Json) -> Json:
        """Realign feedback when a new guard replaces the inherited action."""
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
        hallufield = self.hallufield.assess(risks)
        cpr = self.cpr.assess([risks[chosen], 1 - float(features[chosen][8])])
        funkanlite = self.funkanlite.assess(len(features[0]), len(turns), 2, 8)
        fes = self.fes.assess(risks)
        accepted = all(r["accepted"] for r in (hallufield, cpr, funkanlite, fes))
        if not accepted:
            chosen = min(range(len(turns)), key=lambda i: (risks[i], i))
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
        )
        self.last_utility = -risks[chosen]
        self.trace[-1].update(
            hallufield=hallufield,
            cpr=cpr,
            funkanlite=funkanlite,
            fes=fes,
            v53_fallback_used=not accepted,
            action_certified=accepted and self.trace[-1]["action_certified"],
        )
        self.trace = self.trace[-512:]
        return turn

    def observe(self, loss: float | None, critical_omission: float | None = None) -> None:
        """Validate both labels before updating either the new guard or inherited state."""
        if self.pending is None:
            raise ValueError("no_pending_feedback")
        for value in (loss, critical_omission):
            if value is not None:
                bounded_scores([value], 1)
        if loss is not None:
            self.cpr.observe([loss] if critical_omission is None else [loss, critical_omission])
        super().observe(loss, critical_omission)


def conformal_elo(versions: list[str], utilities: list[list[float]]) -> Json:
    """Fit synthetic strengths and calibrate independent future blocks.

    These intervals describe synthetic win blocks. They do not estimate arena strength.
    """
    if (
        len(versions) != 53
        or len(set(versions)) != 53
        or len(utilities) != 53
        or any(not row or any(not math.isfinite(v) for v in row) for row in utilities)
    ):
        raise ValueError("invalid_elo_archive")
    strengths = [math.fsum(row) / len(row) for row in utilities]
    rng, pairs = random.Random(SEED), list(itertools.combinations(range(53), 2))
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
    fitted = [0.0] * 53
    for _ in range(80):
        gradient = [0.0] * 53
        for (i, j), match in zip(pairs, matchups, strict=True):
            error = match["wins_a"] / 64 - 1 / (1 + math.exp(fitted[j] - fitted[i]))
            gradient[i] += error
            gradient[j] -= error
        fitted = [v + 0.1 * g / 52 for v, g in zip(fitted, gradient, strict=True)]
    cal_rng, eval_rng = random.Random(SEED + 1), random.Random(SEED + 2)
    rows, calibration, evaluation = [], [], []
    for i, version in enumerate(versions):
        print(
            f"[exp10119] phase=elo_generation_{i + 1}/53 time={datetime.now(UTC).isoformat()}",
            flush=True,
        )
        opponents = [j for j in range(53) if i != j]
        actual = (
            math.fsum(
                1 / (1 + math.exp(max(-700, min(700, (strengths[j] - strengths[i]) / 0.8))))
                for j in opponents
            )
            / 52
        )
        center = (
            64 * math.fsum(1 / (1 + math.exp(fitted[j] - fitted[i])) for j in opponents) / 52 + 0.5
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
        calibration_n=53 * 31,
        evaluation_n=53 * 64,
        assumption="IID future smoothed 64-match blocks; marginal per generation",
        evidence_scope="offline_synthetic_not_arena_strength",
        passed=all(r["passed"] for r in rows),
    )
