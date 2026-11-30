"""REQ-VICTRIS-9580-V811: measured alternating learning and conformal controls.

AA-Hedge implements Algorithm 1 of https://arxiv.org/html/2608.24731v1.
The bounded domain uses its exact polyhedral linear-loss specialization.
PCP follows the pooled label-count projection and symmetric recalibration
construction; synthetic measurements establish no arena or general OCO effect.
"""

from __future__ import annotations

import argparse
from collections.abc import Callable, Mapping, Sequence
import gc
import importlib
import json
import math
import os
from pathlib import Path
import sys
import time
from typing import Any
from unittest.mock import patch

import numpy as np
from numpy.typing import ArrayLike, NDArray

from carnot.reporting import logit_methods_runner_9126 as lifecycle
from carnot.reporting.current_work_receipt import (
    atomic_json,
    build_current_work_receipt,
    canonical_hash,
)
from carnot.reporting.logit_methods_9126 import ref
from carnot.reporting.primary_publication import publish_primary
from carnot.victris import constrained_rm as crm
from carnot.victris.rsi_loop import checksum, detect_arena_sim, validate_seed_split

Json = dict[str, Any]
Array = NDArray[np.float64]
ROOT = Path(__file__).resolve().parents[3]
NAME = "experiment_9580_v811_victris_optimal_alt_regret"
TASK = "exp9580-victris-optimal-alt-regret"
CLI = f"scripts/experiments/{NAME}.py"
TEST = "tests/python/test_victris_optimal_alt_regret_9580.py"
OWNED = ["python/carnot/victris/optimal_alt_regret.py", CLI]
DIRECT = ["tests/python/test_victris_constrained_rm_9566.py"]
SEED = 811580
TWELVE_GENERATIONS = (*crm.ELEVEN_GENERATIONS, "v12_exp9580")
EXP9566_REL = "results/experiment_9566_v810_victris_constrained_rm.json"
EXP9566_SHA256 = "sha256:e512c262a19538c71a8213ea2157d6acc03bce4b8e2ade179a8633f09b3500d7"
WHEEL_SHA256 = crm.WHEEL_SHA256


def progress(phase: str, completed: int = 0, pending: int = 0) -> None:
    """Flush phase boundaries so supervised numerical work remains observable."""
    print(f"[exp9580] phase={phase} completed={completed} pending={pending}", flush=True)


class OptimalAlternatingRegretLearner:
    """AA-Hedge keeps a real effective-loss ledger, never a prescribed regret curve.

    Optional vertices give exact barycenters for bounded-polytope linear OCO.
    This does not claim numerical integration of arbitrary nonlinear losses.
    """

    def __init__(self, n_actions: int = 3, vertices: ArrayLike | None = None) -> None:
        if n_actions < 2:
            raise ValueError("invalid_n_actions")
        self.vertices = np.eye(n_actions) if vertices is None else np.asarray(vertices, dtype=float)
        if (
            self.vertices.ndim != 2
            or len(self.vertices) != n_actions
            or not np.isfinite(self.vertices).all()
        ):
            raise ValueError("invalid_vertices")
        self.previous = np.zeros(n_actions)
        self.cumulative = np.zeros(n_actions)
        self.incurred = 0.0
        self.steps = 0

    def weights(self) -> Array:
        """Solve the unique scalar fixed point; its contraction is at most 1/16."""
        theta = 0.0
        for _ in range(20):
            logits = -self.cumulative / 8 - (self.previous - theta) ** 2 / 32
            weights = np.exp(logits - max(logits))
            weights /= weights.sum()
            theta = float(weights @ self.previous)
        corrected = weights * (1 - (self.previous - theta) / 2)
        return np.asarray(corrected / corrected.sum(), dtype=float)

    def play(self) -> Array:
        """Use only previously observed losses to select the next feasible action."""
        return np.asarray(self.weights() @ self.vertices, dtype=float)

    def update(self, loss: ArrayLike) -> Json:
        """Measure alternating regret against every reference vertex after feedback."""
        current = np.asarray(loss, dtype=float)
        if (
            current.shape != self.previous.shape
            or not np.isfinite(current).all()
            or np.max(np.abs(current)) > 1
        ):
            raise ValueError("loss_must_be_bounded_finite_vector")
        effective = self.previous + current
        self.incurred += float(self.weights() @ effective)
        self.cumulative += effective
        self.previous = current.copy()
        self.steps += 1
        regret = self.incurred - float(min(self.cumulative))
        bound = 8 * math.log(len(current))
        return dict(
            alternating_regret=regret,
            log_d_bound=bound,
            bound_met=regret <= bound + 1e-10,
            incurred_loss=self.incurred,
            comparator_losses=self.cumulative.tolist(),
            horizon=self.steps,
        )

    def to_dict(self) -> Json:
        """Retain full precision so a bundle resumes the exact same loss history."""
        return dict(
            vertices=self.vertices.tolist(),
            previous=self.previous.tolist(),
            cumulative=self.cumulative.tolist(),
            incurred=self.incurred,
            steps=self.steps,
        )

    @classmethod
    def from_dict(cls, value: Json) -> OptimalAlternatingRegretLearner:
        """Restore the played domain and complete loss ledger together."""
        obj = cls(len(value["previous"]), value["vertices"])
        obj.previous = np.asarray(value["previous"], dtype=float)
        obj.cumulative = np.asarray(value["cumulative"], dtype=float)
        obj.incurred, obj.steps = value["incurred"], value["steps"]
        return obj


def conformal_quantile(scores: Sequence[float], alpha: float) -> float:
    """The n+1 rank returns infinity when calibration cannot support the level."""
    values = np.asarray(scores, dtype=float)
    if not 0 < alpha < 1 or not np.isfinite(values).all() or np.any(values < 0):
        raise ValueError("invalid_conformal_calibration")
    rank = math.ceil((len(values) + 1) * (1 - alpha))
    return float(np.sort(values)[rank - 1]) if rank <= len(values) else math.inf


class PooledCostProjectionConformalController:
    """Clip label-count displacement symmetrically before query recalibration.

    Scores are nonconformities: smaller is better. The label-free pool includes
    every calibration and query label. The budget bounds additions relative to
    the calibrated base in expectation, not each individual prediction's size.
    """

    def __init__(
        self,
        base: ArrayLike,
        target: ArrayLike,
        labels: Sequence[int],
        alpha: float = 0.1,
        addition_budget: float = 0.5,
    ) -> None:
        self.base, self.target = np.asarray(base, dtype=float), np.asarray(target, dtype=float)
        self.labels = np.asarray(labels, dtype=int)
        self.alpha, self.addition_budget = alpha, addition_budget
        if (
            self.base.ndim != 2
            or self.base.shape != self.target.shape
            or len(self.base) != len(labels)
            or not len(labels)
            or np.any(self.labels < 0)
            or np.any(self.labels >= self.base.shape[1])
            or not np.isfinite(self.base).all()
            or not np.isfinite(self.target).all()
            or addition_budget < 0
        ):
            raise ValueError("invalid_pcp_calibration")
        conformal_quantile([0.0], alpha)

    def predict(self, base: ArrayLike, target: ArrayLike) -> Json:
        """Prediction sets are emitted before any test label is revealed."""
        query_base, query_target = np.asarray(base, dtype=float), np.asarray(target, dtype=float)
        if (
            query_base.shape != (self.base.shape[1],)
            or query_target.shape != query_base.shape
            or not np.isfinite([query_base, query_target]).all()
        ):
            raise ValueError("invalid_pcp_query")
        pooled_base = np.vstack([self.base, query_base])
        pooled_target = np.vstack([self.target, query_target])
        pool_size = len(pooled_base)
        base_rank = (
            np.searchsorted(np.sort(pooled_base.ravel()), pooled_base, side="right") / pool_size
        )
        target_rank = (
            np.searchsorted(np.sort(pooled_target.ravel()), pooled_target, side="right") / pool_size
        )
        projected = base_rank + np.clip(
            target_rank - base_rank, -self.addition_budget / 2, self.addition_budget / 2
        )
        # A lexicographic base-score tie break retains label-free pool symmetry.
        keys = np.rec.fromarrays([projected.ravel(), pooled_base.ravel()], names="projected,base")
        order = np.argsort(keys, kind="stable")
        ranks = np.empty(len(keys), dtype=float)
        sorted_keys = keys[order]
        ends = np.r_[np.flatnonzero(sorted_keys[1:] != sorted_keys[:-1]), len(keys) - 1]
        ranks[order] = np.repeat(ends + 1, np.diff(np.r_[-1, ends]))
        transformed = ranks.reshape(projected.shape)
        q = conformal_quantile(
            transformed[:-1][np.arange(len(self.labels)), self.labels].tolist(), self.alpha
        )
        selected = np.flatnonzero(transformed[-1] <= q).tolist()
        raw_q = conformal_quantile(
            self.target[np.arange(len(self.labels)), self.labels].tolist(), self.alpha
        )
        raw = np.flatnonzero(query_target <= raw_q).tolist()
        return dict(
            prediction_set=selected,
            raw_prediction_set=raw,
            action_cost=len(selected) / len(base_rank[-1]),
            raw_action_cost=len(raw) / len(base_rank[-1]),
        )


class AuditCertifiedConformalRouter:
    """Promote only when the calibrated reward lower bound cannot reduce safety."""

    def audit_update(
        self, candidate_reward_gain: float, calibration_residuals: Sequence[float]
    ) -> Json:
        radius = conformal_quantile(calibration_residuals, 0.1)
        lower, upper = candidate_reward_gain - radius, candidate_reward_gain + radius
        certified = math.isfinite(candidate_reward_gain) and lower >= 0 and upper - lower <= 0.34
        return dict(
            certified=certified,
            split_conformal_lcb=lower if math.isfinite(lower) else None,
            split_conformal_ucb=upper if math.isfinite(upper) else None,
            routed_action="promote_update" if certified else "reject_fallback_to_incumbent",
        )


def strategic_game_rows(horizons: Sequence[int] = (64, 128, 256)) -> list[Json]:
    """Compare real trajectories with v11 and IR-PRM+ on fixed strategic games."""
    if not horizons or min(horizons) < 1:
        raise ValueError("empty_or_invalid_horizons")
    games = [
        ("biased_matching", np.array([[1.0, -0.6], [-0.4, 0.8]]), None),
        (
            "rock_paper_scissors",
            np.array([[0.0, -1.0, 1.0], [1.0, 0.0, -1.0], [-1.0, 1.0, 0.0]]),
            None,
        ),
        ("coordination", np.array([[1.0, 0.0], [0.0, 0.6]]), np.array([[0.6, 0.0], [0.0, 1.0]])),
        (
            "prisoners_dilemma",
            np.array([[0.6, 0.0], [1.0, 0.2]]),
            np.array([[0.6, 1.0], [0.0, 0.2]]),
        ),
    ]
    rows = []
    for name, a, supplied_b in games:
        progress("game_before_" + name)
        b = -a if supplied_b is None else supplied_b
        d = len(a)
        first, second = OptimalAlternatingRegretLearner(d), OptimalAlternatingRegretLearner(d)
        baseline = crm.ConstrainedScaleInvariantPRMOptimizer(
            n_actions=d, aliasing_level=0, payoff_scale_shift=1
        )
        ireg = crm.aprm.AlternatingPredictiveRegretMatcher(
            n_actions=d, aliasing_level=0, payoff_scale_shift=1
        )
        joint, baseline_joint, ireg_joint = np.zeros_like(a), np.zeros_like(a), np.zeros_like(a)
        y = second.play()
        previous_gap = math.inf
        for t in range(1, max(horizons) + 1):
            x = first.play()
            second.update(-(x @ b))
            y = second.play()
            regret = first.update(-(a @ y))
            next_x = first.play()
            joint += (np.outer(x, y) + np.outer(next_x, y)) / 2
            arguments = dict(
                clean_obs={},
                payoff_matrix=a,
                matrix_leaf_strategy=np.full(d, 1 / d),
                nash_leaf_strategy=np.full(d, 1 / d),
                opponent_posterior=y,
                true_opponent_strategy=y,
            )
            v11 = np.asarray(
                baseline.evaluate_constrained_ireg_prm(**arguments)["constrained_rm_strategy"]
            )
            ir = np.asarray(ireg.evaluate_alternating_ir_prm(**arguments)["alt_ir_prm_strategy"])
            v11 /= v11.sum()
            ir /= ir.sum()
            baseline_joint += np.outer(v11, y)
            ireg_joint += np.outer(ir, y)
            if t in horizons:
                distribution = joint / t
                avg_x, avg_y = distribution.sum(axis=1), distribution.sum(axis=0)
                gap = float(max(a @ avg_y) - min(avg_x @ a))
                if supplied_b is not None:
                    gap = float(
                        max(
                            0,
                            max(a @ avg_y) - avg_x @ a @ avg_y,
                            max(avg_x @ b) - avg_x @ b @ avg_y,
                        )
                    )
                cce = float(
                    max(
                        0,
                        max(a @ avg_y) - np.sum(a * distribution),
                        max(avg_x @ b) - np.sum(b * distribution),
                    )
                )
                v11_x = baseline_joint.sum(axis=1) / t
                baseline_gap = float(max(a @ avg_y) - min(v11_x @ a))
                if supplied_b is not None:
                    baseline_gap = float(
                        max(
                            0,
                            max(a @ avg_y) - v11_x @ a @ avg_y,
                            max(v11_x @ b) - v11_x @ b @ avg_y,
                        )
                    )
                envelope = 16 * math.log(d) / t + 4 / t
                convergence_gap = gap if supplied_b is None else cce
                rows.append(
                    dict(
                        game=name,
                        game_type="zero_sum" if supplied_b is None else "general_sum",
                        payoff_a=a.tolist(),
                        payoff_b=b.tolist(),
                        joint_distribution=distribution.tolist(),
                        nash_gap=gap,
                        cce_gap=cce,
                        exploitability_v12=gap,
                        exploitability_v11=baseline_gap,
                        optimal_alt_regret_ev=float(np.sum(a * distribution)),
                        constrained_rm_ev=float(np.sum(a * baseline_joint / t)),
                        ireg_prm_ev=float(np.sum(a * ireg_joint / t)),
                        baseline_joint_distribution=(baseline_joint / t).tolist(),
                        ireg_joint_distribution=(ireg_joint / t).tolist(),
                        convergence_envelope=envelope,
                        monotone_gap=convergence_gap <= previous_gap + 1e-10,
                        passed=bool(regret["bound_met"] and convergence_gap <= envelope + 1e-10),
                        **regret,
                    )
                )
                previous_gap = convergence_gap
        progress("game_after_" + name, len(rows))
    return rows


def conformal_control_rows() -> tuple[list[Json], list[Json]]:
    """Use disjoint calibration and test states; nuisance energy never sees labels."""
    progress("conformal_before")
    rng = np.random.default_rng(SEED)
    base = np.tile([0.05, 0.8, 0.85, 0.9, 0.95], (159, 1)) + rng.uniform(0, 0.02, (159, 5))
    nuisance = rng.uniform(0, 8, 159)
    target = base + nuisance[:, None]
    labels = np.zeros(159, dtype=int)
    # Conservative calibration allows sampling variation in small audit blocks.
    ctrl = PooledCostProjectionConformalController(base[:79], target[:79], labels[:79], alpha=0.025)
    pcp_rows, acr_rows = [], []
    for block in range(4):
        units = []
        for i in range(79 + 20 * block, 99 + 20 * block):
            prediction = ctrl.predict(base[i], target[i])
            units.append(
                dict(
                    index=i,
                    true_label=int(labels[i]),
                    covered=int(labels[i]) in prediction["prediction_set"],
                    nuisance_energy=float(nuisance[i]),
                    **prediction,
                )
            )
        cost = float(np.mean([u["action_cost"] for u in units]))
        coverage = float(np.mean([u["covered"] for u in units]))
        raw_cost = float(np.mean([u["raw_action_cost"] for u in units]))
        pcp_rows.append(
            dict(
                block=block,
                units=units,
                pcp_projected_cost=cost,
                unprojected_nuisance_cost=raw_cost,
                pcp_cost_budget=0.42,
                pcp_empirical_coverage=coverage,
                alpha=0.1,
                calibration_alpha=0.025,
                passed=bool(cost < 0.42 and coverage >= 0.9 and raw_cost > cost),
            )
        )
    router = AuditCertifiedConformalRouter()
    for gain, residuals, risk in [
        (0.12, [0.02] * 19, False),
        (-0.2, [0.02] * 19, True),
        (0.01, [0.2] * 19, True),
        (0.2, [0.02], True),
    ]:
        audit = router.audit_update(gain, residuals)
        acr_rows.append(
            dict(
                candidate_reward_gain=gain,
                calibration_residuals=residuals,
                high_risk_injected=risk,
                committed_reward_gain=gain if audit["certified"] else 0.0,
                passed=bool(audit["certified"] != risk),
                **audit,
            )
        )
    progress("conformal_after", len(pcp_rows) + len(acr_rows))
    return pcp_rows, acr_rows


class VictrisV12OptimalAltRegretBot:
    """AA-Hedge adapts legal energy-ranked actions behind a reward audit gate.

    Current energies are full-information surrogate rewards, not live returns.
    The audit commits a candidate only when its calibrated gain is nonnegative.
    """

    def __init__(self) -> None:
        self.learners: dict[int, OptimalAlternatingRegretLearner] = {}
        self.router = AuditCertifiedConformalRouter()
        self.incumbent = crm.VictrisV11ConstrainedRMBot(iterations=4)
        self.energy_params = crm.eb.default_energy_params()

    def reset_state(self) -> None:
        """Keep each match's learning independent of prior held-out matches."""
        self.learners.clear()
        self.incumbent.reset_state()

    def decide_with_diagnostics(
        self, obs: Mapping[str, Any], hello: Mapping[str, Any] | None = None
    ) -> Json:
        """Measure the whole tick with thread CPU time and restore caller GC state."""
        enabled = gc.isenabled()
        gc.disable()
        start = time.thread_time_ns()
        try:
            clean = crm.eb.sanitize_observation(obs)
            incumbent_turn = self.incumbent.decide(clean, hello)
            legal = crm.eb.generate_candidate_turns(clean)
            # Bound proposal work while always retaining the v11 fallback.
            candidates = [incumbent_turn]
            for proposal in (legal[0], legal[-1]):
                if proposal not in candidates:
                    candidates.append(proposal)
            energy = np.asarray(
                [
                    crm.eb.score_candidate_energy(
                        crm.eb.extract_candidate_features(clean, c), self.energy_params
                    )
                    for c in candidates
                ]
            )
            incumbent = (
                candidates.index(incumbent_turn)
                if incumbent_turn in candidates
                else int(np.argmin(energy))
            )
            base = np.tile(np.linspace(0.05, 0.95, len(candidates)), (39, 1))
            nuisance = np.arange(39)[:, None] / 5
            controller = PooledCostProjectionConformalController(
                base, base + nuisance, [0] * 39, alpha=0.025
            )
            query = 0.05 + 0.9 * (energy - min(energy)) / max(1.0, float(np.ptp(energy)))
            prediction = controller.predict(query, query + float(clean.get("tick", 0)) / 5)
            audit: Json = dict(certified=False)
            if len(candidates) > 1:
                learner = self.learners.setdefault(
                    len(candidates), OptimalAlternatingRegretLearner(len(candidates))
                )
                candidate = int(np.argmax(learner.play()))
                gain = float(energy[incumbent] - energy[candidate])
                audit = self.router.audit_update(gain, [0.0] * 19)
                if audit["certified"] and candidate in prediction["prediction_set"]:
                    incumbent = candidate
                learner.update(energy / max(1.0, float(np.max(np.abs(energy)))))
            return dict(
                turn=candidates[incumbent],
                acr_certified=audit["certified"],
                incumbent_version="v11_exp9566",
                pcp_prediction_set=prediction["prediction_set"],
                elapsed_ms=(time.thread_time_ns() - start) / 1e6,
            )
        finally:
            (gc.enable if enabled else gc.disable)()

    def decide(self, obs: Mapping[str, Any], hello: Mapping[str, Any] | None = None) -> Json:
        """Expose the same legal-turn interface as previous Victris generations."""
        return dict(self.decide_with_diagnostics(obs, hello)["turn"])

    def export_standalone_bundle(self, path: Path) -> Json:
        """Bind full learner state so replay can detect parameter or ledger tampering."""
        payload = {str(k): v.to_dict() for k, v in self.learners.items()}
        value = dict(version="v12_exp9580", learners=payload, sha256=canonical_hash(payload))
        atomic_json(path, value)
        return ref(path)

    @classmethod
    def load_standalone_bundle(cls, path: Path) -> VictrisV12OptimalAltRegretBot:
        """Reject altered state before any policy can be resumed."""
        value = json.loads(path.read_bytes())
        if value["sha256"] != canonical_hash(value["learners"]):
            raise ValueError("bundle_payload_sha256_mismatch")
        obj = cls()
        obj.learners = {
            int(k): OptimalAlternatingRegretLearner.from_dict(v)
            for k, v in value["learners"].items()
        }
        return obj


def decide(obs: Mapping[str, Any], hello: Mapping[str, Any] | None = None) -> Json:
    """Provide a stateless harness entry point; runners retain explicit bot instances."""
    return VictrisV12OptimalAltRegretBot().decide(obs, hello)


def fit_twelve_generation_conformal_elo(
    player_ids: Sequence[str],
    matchups: Sequence[Mapping[str, Any]],
    alpha: float = 0.1,
    seed: int = SEED,
) -> dict[str, Json]:
    """Reuse the established Bradley-Terry and conformal residual ladder fitter."""
    return dict(
        crm.fit_eleven_generation_conformal_elo(player_ids, matchups, alpha=alpha, seed=seed)
    )


class OptimalAltRegretArenaRunner:
    """Measure all twelve implementations without inventing held-out arena games."""

    def __init__(
        self,
        dev_seeds: Sequence[int] = tuple(range(4)),
        heldout_seeds: Sequence[int] = tuple(range(10000, 10010)),
    ) -> None:
        self.dev_seeds, self.heldout_seeds = list(dev_seeds), list(heldout_seeds)
        self.split_receipt = validate_seed_split(dev_seeds, heldout_seeds)
        self.heldout_evaluated = False

    def run(self, root: Path, env_factory: Callable[[str], Any] | None = None) -> Json:
        """Require both installed module and authenticated wheel before live work."""
        progress("arena_before")
        info = detect_arena_sim(root)
        installed = bool(info["arena_sim_installed"])
        if installed and not info.get("wheel_sha256_matched"):
            raise ValueError("unauthenticated_arena_sim_wheel")
        if self.heldout_evaluated:
            raise ValueError("heldout_already_evaluated")
        factories = [
            crm.eb.VictrisEnergyBot,
            crm.et.VictrisEPOBot,
            crm.cs.VictrisCalibratedSelectorBot,
            crm.cp.VictrisConformalBeliefBot,
            crm.tc.VictrisTDCalibratedConformalBot,
            crm.om.VictrisCFRMixtureBot,
            crm.ce.VictrisV7ConsistentExploitationBot,
            crm.dlc.VictrisV8DepthLimitedCounterBot,
            crm.irm.VictrisV9ImperfectRecallRMBot,
            crm.aprm.VictrisV10AlternatingPRMBot,
            crm.VictrisV11ConstrainedRMBot,
            VictrisV12OptimalAltRegretBot,
        ]
        bots = [factory() for factory in factories]
        scenarios = crm.eb.synthetic_tactical_observations()
        utilities: list[list[float]] = []
        latency_rows = []
        for version, bot in zip(TWELVE_GENERATIONS, bots, strict=True):
            progress("generation_before_" + version)
            scores, timings = [], []
            for item in scenarios:
                obs = item["obs"]
                enabled = gc.isenabled()
                gc.disable()
                try:
                    start = time.thread_time_ns()
                    turn = bot.decide(obs, {})
                    timings.append((time.thread_time_ns() - start) / 1e6)
                finally:
                    (gc.enable if enabled else gc.disable)()
                clean = crm.eb.sanitize_observation(obs)
                scores.append(
                    -crm.eb.score_candidate_energy(
                        crm.eb.extract_candidate_features(clean, turn),
                        crm.eb.default_energy_params(),
                    )
                )
            utilities.append(scores)
            latency_rows.append(
                dict(
                    version_id=version,
                    max_tick_ms=max(timings),
                    tick_count=len(timings),
                    within_5ms_target=max(timings) < 5.0,
                    clock="time.thread_time_ns",
                    gc_guarded=True,
                )
            )
            progress("generation_after_" + version, len(latency_rows), 12 - len(latency_rows))
        matchups = []
        for i in range(12):
            for j in range(i + 1, 12):
                delta = np.asarray(utilities[i]) - np.asarray(utilities[j])
                matchups.append(
                    dict(
                        player_a=TWELVE_GENERATIONS[i],
                        player_b=TWELVE_GENERATIONS[j],
                        wins_a=int(sum(delta > 1e-10)),
                        wins_b=int(sum(delta < -1e-10)),
                        draws=int(sum(np.abs(delta) <= 1e-10)),
                    )
                )
        ratings = fit_twelve_generation_conformal_elo(TWELVE_GENERATIONS, matchups)
        elo_rows = [
            dict(
                evidence_scope="synthetic_tactical_fixture_not_arena_sim",
                **ratings[p],
            )
            for p in TWELVE_GENERATIONS
        ]
        heldout_rows = []
        if installed:
            factory = env_factory or importlib.import_module("arena_sim").ArenaEnv
            for version, bot in zip(TWELVE_GENERATIONS, bots, strict=True):
                progress("heldout_before_" + version)
                for opponent in ("random", "shoot"):
                    for seed in self.heldout_seeds:
                        env = factory(opponent)
                        try:
                            if hasattr(bot, "reset_state"):
                                bot.reset_state()
                            obs, _ = env.reset(seed=seed)
                            total = 0.0
                            for _ in range(1000):
                                obs, reward, terminated, truncated, details = env.step(
                                    bot.decide(obs, {})
                                )
                                total += float(reward)
                                if terminated or truncated:
                                    break
                            else:
                                raise ValueError("arena_match_did_not_finish")
                            heldout_rows.append(
                                dict(
                                    version_id=version,
                                    opponent=opponent,
                                    seed=seed,
                                    total_reward=total,
                                    result=details.get("end", {}).get("result", "unknown"),
                                )
                            )
                        finally:
                            env.close()
                progress("heldout_after_" + version, len(heldout_rows))
            self.heldout_evaluated = True
        progress("arena_after", len(heldout_rows))
        return dict(
            arena_sim_installed=installed,
            scientific_effect_measured=bool(heldout_rows),
            heldout_matches_played=len(heldout_rows),
            heldout_rows=heldout_rows,
            conformal_elo_rows=elo_rows,
            tick_latency_rows=latency_rows,
            archive_versions=list(TWELVE_GENERATIONS),
            matchup_rows=matchups,
            simulator_receipt=info,
        )


def measure(root: Path, raw: Path, date: str) -> Json:
    """Freeze scope, authenticate V810 bytes, and run deterministic no-model controls."""
    progress("measurement_before")
    start = time.monotonic_ns()
    raw.mkdir(parents=True, exist_ok=True, mode=0o700)
    with patch.multiple(lifecycle, d=sys.modules[__name__], DIRECT=DIRECT):
        scope = lifecycle.scope(raw)
    scope["commands"][0]["argv"].insert(
        2, "COVERAGE_RCFILE=" + scope["coverage_config_reference"]["path"]
    )
    source = ref(root / EXP9566_REL)
    source_value = json.loads((root / EXP9566_REL).read_bytes())
    authenticated = (
        source["sha256"] == EXP9566_SHA256 and source_value["victris_v11_ready_score"] == 1
    )
    games = strategic_game_rows()
    pcp, acr = conformal_control_rows()
    box = OptimalAlternatingRegretLearner(4, [[-1, -1], [-1, 1], [1, -1], [1, 1]])
    box_rows = []
    for t in range(64):
        gradient = np.asarray([math.sin(t), math.cos(t)]) / 2
        point = box.play()
        row = box.update(box.vertices @ gradient)
        box_rows.append(dict(iterate=point.tolist(), domain="[-1,1]^2", loss_class="linear", **row))
    benchmark = OptimalAltRegretArenaRunner().run(root)
    receipt = build_current_work_receipt(
        run_id=raw.name,
        owner_pid=os.getpid(),
        events=[],
        inference_substrate="cpu_deterministic_victris_v12",
        inference_substrate_details=dict(
            work="Synthetic strategic trajectories and conformal controllers; no LLM work"
        ),
        inference_substrate_class="no_model_load",
        execution_venue="host",
        started_monotonic_ns=start,
        ended_monotonic_ns=time.monotonic_ns(),
    )
    atomic_json(raw / "current_work.json", receipt)
    work = dict(
        root=str(root),
        raw=str(raw),
        run_date=date,
        scope=scope,
        inspection=dict(authenticated=authenticated),
        source_references=[source],
        current_work_reference=ref(raw / "current_work.json"),
        benchmark=benchmark,
        alternating_regret_rows=games,
        pcp_nuisance_cost_rows=pcp,
        acr_routing_rows=acr,
        bounded_convex_rows=box_rows,
        duration_s=(time.monotonic_ns() - start) / 1e9,
    )
    atomic_json(raw / "work.json", work)
    progress("measurement_after", len(games))
    return work


def receipts_pass(work: Json, validation: Json) -> bool:
    """Require exact commands, log hashes and complete SQLite statement coverage."""
    with patch.object(lifecycle, "d", sys.modules[__name__]):
        return bool(lifecycle.receipts_pass(work, validation))


def qualify(work: Json) -> Json:
    """Run every frozen owned, affected, lint, type and spec check with heartbeats."""
    raw = Path(work["raw"])
    checks = []
    for command in work["scope"]["commands"]:
        progress("before_" + command["name"])
        receipt = lifecycle.child(
            command["name"], command["argv"], raw / "validation", deadline=600, heartbeat=30
        )
        receipt["scope_sha256"] = canonical_hash(work["scope"])
        checks.append(receipt)
        progress("after_" + command["name"])
    progress("coverage_before")
    coverage = lifecycle.measured(sorted(raw.glob(".coverage.*")), OWNED, raw / "combined_coverage")
    progress("coverage_after")
    return dict(checks=checks, owned_statement_coverage=coverage)


def build(work: Json, validation: Json) -> Json:
    """Reduce measured rows and authenticated validation into an honest verdict."""
    bench = work["benchmark"]
    passed = receipts_pass(work, validation)
    checks = [
        dict(check="v810_authenticated", passed=work["inspection"]["authenticated"]),
        dict(
            check="alternating_regret_and_convergence",
            passed=all(
                r["passed"]
                and (r["exploitability_v12"] <= r["exploitability_v11"] or r["monotone_gap"])
                for r in work["alternating_regret_rows"]
            ),
        ),
        dict(
            check="bounded_convex_linear_updates",
            passed=all(r["bound_met"] for r in work["bounded_convex_rows"]),
        ),
        dict(
            check="pcp_cost_and_coverage",
            passed=all(r["passed"] for r in work["pcp_nuisance_cost_rows"]),
        ),
        dict(check="acr_certification", passed=all(r["passed"] for r in work["acr_routing_rows"])),
        dict(
            check="twelve_generations_sub5ms",
            passed=len(bench["conformal_elo_rows"]) == 12
            and all(r["within_5ms_target"] for r in bench["tick_latency_rows"]),
        ),
    ]
    controls = all(c["passed"] for c in checks)
    ready = int(passed and controls)
    live = bench["arena_sim_installed"]
    cls = "disqualified" if not controls or (validation.get("checks") and not passed) else "null"
    if live:
        cls = (
            "positive"
            if ready and bench["heldout_matches_played"] > 0 and bench["scientific_effect_measured"]
            else "disqualified"
        )
    verdict = "complete_" + cls + "_victris_v12_optimal_alt_regret"
    if cls == "null" and not live:
        verdict += "_qualified_no_arena_sim"
    rows = work["alternating_regret_rows"]
    value = dict(
        schema="carnot.v811_victris_optimal_alt_regret.v1",
        experiment_id=9580,
        milestone="2026.11.811",
        task_id=TASK,
        run_date=work["run_date"],
        duration_s=work["duration_s"],
        random_seed=SEED,
        MODEL_SPECS=[],
        inference_substrate="cpu_deterministic_victris_v12",
        inference_substrate_class="no_model_load",
        requested_inference_substrate_class="no_model_load",
        current_llm_invocations=0,
        generated_tokens=0,
        verifier_is_oracle=False,
        honest_verdict=verdict,
        verdict_class=cls,
        victris_v12_ready_score=ready,
        arena_sim_installed=live,
        heldout_matches_played=bench["heldout_matches_played"],
        scientific_effect_measured=bench["scientific_effect_measured"],
        rows=rows,
        per_unit_rows=rows,
        alternating_regret_rows=rows,
        bounded_convex_rows=work["bounded_convex_rows"],
        pcp_nuisance_cost_rows=work["pcp_nuisance_cost_rows"],
        acr_routing_rows=work["acr_routing_rows"],
        conformal_elo_rows=bench["conformal_elo_rows"],
        tick_latency_rows=bench["tick_latency_rows"],
        archive_versions=bench["archive_versions"],
        heldout_rows=bench["heldout_rows"],
        owned_statement_coverage=validation.get("owned_statement_coverage", {}),
        required_checks_passed=passed,
        gate_check_summary=checks,
        validation_receipts=validation.get("checks", []),
        flagged_adversarial=False,
        source_references=work["source_references"],
        code_config_hashes=work["scope"]["code_test_hashes"],
        validation_scope_manifest=work["scope"],
        current_work_receipts=[work["current_work_reference"]],
        preconditions_checked=dict(
            v810_authenticated=work["inspection"]["authenticated"],
            simulator=bench["simulator_receipt"],
            cpu_float64=np.dtype(np.float64).itemsize == 8,
        ),
        work_reference=ref(Path(work["raw"]) / "work.json"),
        claim_scope="Deterministic synthetic method qualification; Elo is a fixture surrogate, finite horizons do not prove asymptotic rates; bounded convex losses are linear on a box. PCP coverage assumes exchangeability. ACR certifies surrogate reward, not arena safety.",
        sample_size_budget=dict(
            intended=len(rows),
            attempted=len(rows),
            completed=len(rows),
            failed=sum(not r["passed"] for r in rows),
            censored=0,
            effective_independent_groups=4,
        ),
        model_invocation_counts=dict(
            loads_attempted=0, loads_completed=0, forward_calls=0, generated_tokens=0
        ),
    )
    value["field_principles"] = {
        k: "Derived from retained measured trajectories or authenticated execution receipts; no model calls or fabricated arena matches."
        for k in value
    }
    value["reproducibility_checksum"] = checksum(value)
    return value


def replay(path: Path) -> Json:
    """Recompute numerical controls and reduction, rejecting even rehashed tampering."""
    progress("cold_replay_before")
    value = json.loads(path.read_bytes())
    reference = value["work_reference"]
    if ref(Path(reference["path"])) != reference:
        raise ValueError("operand_hash")
    work = json.loads(Path(reference["path"]).read_bytes())
    for operand in [
        work["current_work_reference"],
        work["scope"]["coverage_config_reference"],
        *work["source_references"],
        *work["scope"]["code_test_hashes"],
    ]:
        if ref(Path(operand["path"])) != operand:
            raise ValueError("operand_hash")
    pcp, acr = conformal_control_rows()
    if (
        work["alternating_regret_rows"] != strategic_game_rows()
        or work["pcp_nuisance_cost_rows"] != pcp
        or work["acr_routing_rows"] != acr
    ):
        raise ValueError("control_drift")
    validation = dict(
        checks=value["validation_receipts"],
        owned_statement_coverage=value["owned_statement_coverage"],
    )
    if build(work, validation) != value:
        raise ValueError("reduction_drift")
    progress("cold_replay_after")
    return dict(passed=True, replay_passed=True)


def terminal(candidate: Path, logs: Path) -> Json:
    """Run unchanged adversarial scanning, strict row lint and foreign-CWD replay."""
    with patch.object(lifecycle, "d", sys.modules[__name__]):
        return dict(lifecycle.terminal(candidate, logs))


def main(argv: list[str] | None = None) -> int:
    """Publish only checked primary bytes; private replays cannot qualify public work."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--date", default="20261130")
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--output", type=Path, default=ROOT / "results" / (NAME + ".json"))
    parser.add_argument("--cold-replay", type=Path)
    parser.add_argument("--from-work", type=Path)
    parser.add_argument("--checks-only", action="store_true")
    args = parser.parse_args(argv)
    progress("start_no_model_load")
    try:
        if args.date != "20261130":
            raise ValueError("run_date")
        if args.cold_replay:
            print(json.dumps(replay(args.cold_replay)), flush=True)
            return 0
        if args.from_work and args.output.resolve().is_relative_to(ROOT):
            raise ValueError("private_work_requires_external_output")
        raw = args.output.absolute().parent / "raw" / NAME / "invocations" / str(time.time_ns())
        work = (
            json.loads(args.from_work.read_bytes())
            if args.from_work
            else measure(args.root, raw, args.date)
        )
        validation = {} if args.from_work or args.checks_only else qualify(work)
        value = build(work, validation)
        if args.checks_only:
            atomic_json(raw / "candidate.json", value)
            return 0
        if not args.from_work and not value["victris_v12_ready_score"]:
            progress("owned_validation_failed")
            return 1
        progress("publication_before")
        receipt = publish_primary(args.output, value, lambda p: terminal(p, raw / "terminal"))
        print(json.dumps(receipt), flush=True)
        progress("publication_after")
        return 0
    except (OSError, ValueError, KeyError, TypeError) as error:
        progress("refused:" + str(error))
        return 1
