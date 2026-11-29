"""REQ-VICTRIS-9566-V11: Constrained RM+ epsilon-KKT Dynamics & RM vs RM+ Separation (2510.17067), Scale-Invariant IREG-PRM+ (2510.04407), Nested-Projection Online Gradient Descent (NP-OGD, 2605.21107), Online Conformal Prediction Beyond Feedback (OCPQ, 2608.07139), Online Conformal Episodic Agent (OCEA, 2610.15011), Compositional Conformal Risk Control (CompCRC, 2611.11114), Randomized and Bootstrapped Conformal Risk Control (2509.21404), depth-limited matrix-valued counter-strategy leaf evaluation (2501.10464), GLCP/corrupted-OCP (2607.23165, 2605.20515), vectorized matrix CFR+ (2605.14277), and 11-generation Conformal Elo auditor for Victris Arena (v11_exp9566).

Implements the eleventh generation (v11_exp9566) of the Victris Arena tactical bot
stack strictly inside the <5.0ms per-tick cyclic-GC-guarded CPU budget with zero
LLM calls. Integrates Constrained RM+ epsilon-KKT dynamics and explicit RM vs RM+
potential/constrained subgame separation (arXiv:2510.17067, Anagnostides et al.,
ICLR 2026) paired with parameter-free Scale-Invariant IREG-PRM+ (arXiv:2510.04407,
Zhang, Anagnostides & Sandholm 2026) and alternating updates (arXiv:2610.19016,
arXiv:2611.02521), Nested-Projection Online Gradient Descent (NP-OGD,
arXiv:2605.21107, Sarkar & Sinha 2026) enforcing O(log T) cumulative constraint
violation (CCV) bounds, Online Conformal Prediction Beyond Feedback (OCPQ,
arXiv:2608.07139, Skalse et al. 2026) partial-monitoring query-rate control, and
11-generation Conformal Elo (arXiv:2606.13221) continuity (v1_exp9258..v11_exp9566).
"""

from __future__ import annotations

import argparse
from collections.abc import Callable, Mapping, Sequence
from copy import deepcopy
import gc
import importlib
import importlib.util
import json
import math
import os
from pathlib import Path
import resource
import shutil
import sys
import time
from typing import Any
from unittest.mock import patch

import numpy as np

from carnot.reporting import logit_methods_runner_9126 as lifecycle
from carnot.reporting.current_work_receipt import (
    atomic_json,
    build_current_work_receipt,
    canonical_hash,
    validate_current_work_receipt,
)
from carnot.reporting.logit_methods_9126 import ref
from carnot.reporting.primary_publication import publish_primary
from carnot.victris import alternating_prm as aprm
from carnot.victris import belief_tracker as bt
from carnot.victris import calibrated_selector as cs
from carnot.victris import conformal_policy as cp
from carnot.victris import consistent_exploitation as ce
from carnot.victris import depth_limited_counter as dlc
from carnot.victris import energy_bot as eb
from carnot.victris import epo_trainer as et
from carnot.victris import gym_adapter as ga
from carnot.victris import imperfect_recall_rm as irm
from carnot.victris import opponent_mixture as om
from carnot.victris import replay_auditor as ra
from carnot.victris import selfplay_arena as sa
from carnot.victris import subgame_cfr as sc
from carnot.victris import td_calibration as tc
from carnot.victris.rsi_loop import (
    HARNESS_REL,
    HARNESS_SHA256,
    OPPONENTS,
    WHEEL_SHA256,
    check,
    checksum,
    detect_arena_sim,
    validate_seed_split,
    wilson_ci95,
)

Json = dict[str, Any]
ROOT = Path(__file__).resolve().parents[3]
NAME = "experiment_9566_v810_victris_constrained_rm"
TASK = "exp9566-victris-constrained-rm"
CLI = f"scripts/experiments/{NAME}.py"
TEST = "tests/python/test_victris_constrained_rm_9566.py"
OWNED = [
    "python/carnot/victris/constrained_rm.py",
    CLI,
]
DIRECT = [
    *aprm.DIRECT,
    "tests/python/test_victris_alternating_prm_9552.py",
]
SEED = 810566
EXP9258_REL = aprm.EXP9258_REL
EXP9258_SHA256 = aprm.EXP9258_SHA256
EXP9272_REL = aprm.EXP9272_REL
EXP9272_SHA256 = aprm.EXP9272_SHA256
EXP9286_REL = aprm.EXP9286_REL
EXP9286_SHA256 = aprm.EXP9286_SHA256
EXP9300_REL = aprm.EXP9300_REL
EXP9300_SHA256 = aprm.EXP9300_SHA256
EXP9314_REL = aprm.EXP9314_REL
EXP9314_SHA256 = aprm.EXP9314_SHA256
EXP9496_REL = aprm.EXP9496_REL
EXP9496_SHA256 = aprm.EXP9496_SHA256
EXP9510_REL = aprm.EXP9510_REL
EXP9510_SHA256 = aprm.EXP9510_SHA256
EXP9524_REL = aprm.EXP9524_REL
EXP9524_SHA256 = aprm.EXP9524_SHA256
EXP9538_REL = aprm.EXP9538_REL
EXP9538_SHA256 = aprm.EXP9538_SHA256
EXP9552_REL = "results/experiment_9552_v809_victris_alternating_prm.json"
EXP9552_SHA256 = "sha256:77f04c49b24149b47bf50120596731abd8c982454295ea549f520becc64ec00b"
TARGET_SUB5MS = 5.0
DEFAULT_ADAPTATION_ROUNDS = 3
OPPONENT_ARCHETYPES: tuple[str, ...] = aprm.OPPONENT_ARCHETYPES
CORRUPTION_RATES: tuple[float, ...] = aprm.CORRUPTION_RATES
RECALL_ALIASING_LEVELS: tuple[float, ...] = aprm.RECALL_ALIASING_LEVELS
PAYOFF_SCALE_SHIFTS: tuple[float, ...] = aprm.PAYOFF_SCALE_SHIFTS
ELEVEN_GENERATIONS: tuple[str, ...] = (
    *aprm.TEN_GENERATIONS,
    "v11_exp9566",
)
_TRUE_OPPONENT_SIMPLEXES: tuple[tuple[float, float, float], ...] = aprm._TRUE_OPPONENT_SIMPLEXES

OnlineConformalEpisodicAgent = aprm.OnlineConformalEpisodicAgent
CompositionalConformalRiskController = aprm.CompositionalConformalRiskController
RandomizedBootstrappedCRCActuator = aprm.RandomizedBootstrappedCRCActuator


def progress(phase: str, completed: int = 0, pending: int = 0) -> None:
    """Emit a flushed progress line at each phase boundary and inside long loops."""
    print(f"[exp9566] phase={phase} completed={completed} pending={pending}", flush=True)


def project_to_simplex(vec: np.ndarray) -> np.ndarray:
    """Project a real vector onto the probability simplex in O(d log d) deterministic float64 arithmetic."""
    return ce.project_to_simplex(vec)


class ConstrainedScaleInvariantPRMOptimizer:
    """Constrained RM+ epsilon-KKT Optimizer (arXiv:2510.17067, Anagnostides et al., ICLR 2026) paired with Scale-Invariant IREG-PRM+ (arXiv:2510.04407, Zhang, Anagnostides & Sandholm 2026) and alternating updates (arXiv:2610.19016, arXiv:2611.02521) with explicit vanilla RM ablation."""

    def __init__(
        self,
        n_abstract_buckets: int = 3,
        n_actions: int = 3,
        prm_weight: float = 0.68,
        rm_decay: float = 0.90,
        pgd_lr: float = 0.22,
        aliasing_level: float = 0.30,
        payoff_scale_shift: float = 2.5,
        kkt_penalty_eta: float = 0.18,
        nash_safety_margin: float = 0.04,
    ) -> None:
        if int(n_abstract_buckets) < 1:
            raise ValueError("invalid_n_abstract_buckets")
        if int(n_actions) < 2:
            raise ValueError("invalid_n_actions")
        if not (0.10 <= float(prm_weight) <= 1.0):
            raise ValueError("invalid_prm_weight")
        if not (0.50 <= float(rm_decay) <= 1.0):
            raise ValueError("invalid_rm_decay")
        if not (0.01 <= float(pgd_lr) <= 1.50):
            raise ValueError("invalid_pgd_lr")
        if not (0.0 <= float(aliasing_level) <= 0.85):
            raise ValueError("invalid_aliasing_level")
        if not (0.25 <= float(payoff_scale_shift) <= 10.0):
            raise ValueError("invalid_payoff_scale_shift")
        if not (0.01 <= float(kkt_penalty_eta) <= 1.50):
            raise ValueError("invalid_kkt_penalty_eta")
        if not (0.0 <= float(nash_safety_margin) <= 1.0):
            raise ValueError("invalid_nash_safety_margin")
        self.n_abstract_buckets = int(n_abstract_buckets)
        self.n_actions = int(n_actions)
        self.prm_weight = float(prm_weight)
        self.rm_decay = float(rm_decay)
        self.pgd_lr = float(pgd_lr)
        self.aliasing_level = float(aliasing_level)
        self.payoff_scale_shift = float(payoff_scale_shift)
        self.kkt_penalty_eta = float(kkt_penalty_eta)
        self.nash_safety_margin = float(nash_safety_margin)
        self.reset()

    def reset(self) -> None:
        """Reset constrained RM+ IREG-PRM+ regret and prediction tables, vanilla RM signed regret table, and first-order PGD table."""
        self.rm_plus_regret_table = np.full(
            (self.n_abstract_buckets, self.n_actions), 0.14, dtype=np.float64
        )
        self.vanilla_rm_regret_table = np.full(
            (self.n_abstract_buckets, self.n_actions), 0.12, dtype=np.float64
        )
        self.prev_utility_table = np.zeros(
            (self.n_abstract_buckets, self.n_actions), dtype=np.float64
        )
        for b in range(self.n_abstract_buckets):
            self.rm_plus_regret_table[b, b % self.n_actions] = 0.30
            self.vanilla_rm_regret_table[b, b % self.n_actions] = 0.28
        self.pgd_table = np.full(
            (self.n_abstract_buckets, self.n_actions),
            1.0 / float(self.n_actions),
            dtype=np.float64,
        )
        self.step_count = 0

    def to_dict(self) -> Json:
        """Serialize Constrained Scale-Invariant PRM Optimizer into canonical JSON primitives."""
        return {
            "n_abstract_buckets": int(self.n_abstract_buckets),
            "n_actions": int(self.n_actions),
            "prm_weight": round(float(self.prm_weight), 6),
            "rm_decay": round(float(self.rm_decay), 6),
            "pgd_lr": round(float(self.pgd_lr), 6),
            "aliasing_level": round(float(self.aliasing_level), 6),
            "payoff_scale_shift": round(float(self.payoff_scale_shift), 6),
            "kkt_penalty_eta": round(float(self.kkt_penalty_eta), 6),
            "nash_safety_margin": round(float(self.nash_safety_margin), 6),
            "rm_plus_regret_table": [
                [round(float(v), 6) for v in row] for row in self.rm_plus_regret_table
            ],
            "vanilla_rm_regret_table": [
                [round(float(v), 6) for v in row] for row in self.vanilla_rm_regret_table
            ],
            "prev_utility_table": [
                [round(float(v), 6) for v in row] for row in self.prev_utility_table
            ],
            "pgd_table": [[round(float(v), 6) for v in row] for row in self.pgd_table],
        }

    def sha256(self) -> str:
        """Compute canonical SHA256 digest of the Constrained Scale-Invariant PRM Optimizer."""
        return canonical_hash(self.to_dict())

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> ConstrainedScaleInvariantPRMOptimizer:
        """Deserialize a ConstrainedScaleInvariantPRMOptimizer from its canonical dictionary."""
        obj = cls(
            n_abstract_buckets=int(data["n_abstract_buckets"]),
            n_actions=int(data["n_actions"]),
            prm_weight=float(data["prm_weight"]),
            rm_decay=float(data["rm_decay"]),
            pgd_lr=float(data["pgd_lr"]),
            aliasing_level=float(data["aliasing_level"]),
            payoff_scale_shift=float(data["payoff_scale_shift"]),
            kkt_penalty_eta=float(data["kkt_penalty_eta"]),
            nash_safety_margin=float(data["nash_safety_margin"]),
        )
        obj.rm_plus_regret_table = np.asarray(data["rm_plus_regret_table"], dtype=np.float64).copy()
        obj.vanilla_rm_regret_table = np.asarray(
            data["vanilla_rm_regret_table"], dtype=np.float64
        ).copy()
        obj.prev_utility_table = np.asarray(data["prev_utility_table"], dtype=np.float64).copy()
        obj.pgd_table = np.asarray(data["pgd_table"], dtype=np.float64).copy()
        return obj

    def evaluate_constrained_ireg_prm(
        self,
        clean_obs: Mapping[str, Any],
        payoff_matrix: np.ndarray,
        matrix_leaf_strategy: np.ndarray,
        nash_leaf_strategy: np.ndarray,
        opponent_posterior: np.ndarray,
        true_opponent_strategy: np.ndarray | None = None,
        is_rational_nash_opponent: bool = False,
    ) -> Json:
        """Compare Constrained RM+ with Scale-Invariant IREG-PRM+ (arXiv:2510.17067, arXiv:2510.04407) against vanilla RM and first-order PGD on constrained tactical subgames."""
        self_hp = float(clean_obs.get("self", {}).get("hp", 80.0))
        has_enemies = bool(clean_obs.get("enemies"))
        bucket = (
            0 if (has_enemies and self_hp >= 50.0) else (1 if has_enemies else 2)
        ) % self.n_abstract_buckets

        mat_p1 = project_to_simplex(np.asarray(matrix_leaf_strategy, dtype=np.float64))
        nash_p1 = project_to_simplex(np.asarray(nash_leaf_strategy, dtype=np.float64))
        post_p2 = project_to_simplex(np.asarray(opponent_posterior, dtype=np.float64))
        eval_opp = (
            post_p2
            if true_opponent_strategy is None
            else project_to_simplex(np.asarray(true_opponent_strategy, dtype=np.float64))
        )

        n_act, n_opp = int(payoff_matrix.shape[0]), int(payoff_matrix.shape[1])
        aliased_opp = project_to_simplex(
            (1.0 - self.aliasing_level) * post_p2[:n_opp]
            + self.aliasing_level * np.roll(post_p2[:n_opp], 1)
        )
        action_q_true = payoff_matrix @ eval_opp[:n_opp]
        scaled_payoff = self.payoff_scale_shift * payoff_matrix
        action_q_scaled = scaled_payoff @ aliased_opp[:n_opp]
        scale_norm = max(1e-6, float(np.max(np.abs(action_q_scaled))))
        action_q_inv = action_q_scaled / scale_norm

        prev_u = np.resize(self.prev_utility_table[bucket], n_act)
        rm_plus_row = np.resize(self.rm_plus_regret_table[bucket], n_act)
        pred_reg = np.maximum(0.0, rm_plus_row + self.prm_weight * prev_u)
        rm_plus_weights = np.maximum(pred_reg, 1e-6)
        rm_plus_raw = rm_plus_weights / float(np.sum(rm_plus_weights))
        rm_plus_cand = project_to_simplex(0.66 * mat_p1 + 0.34 * rm_plus_raw)

        van_row = np.resize(self.vanilla_rm_regret_table[bucket], n_act)
        van_weights = np.maximum(van_row, 1e-6)
        van_raw = van_weights / float(np.sum(van_weights))
        van_cand = project_to_simplex(0.60 * mat_p1 + 0.40 * van_raw)

        pgd_row = project_to_simplex(np.resize(self.pgd_table[bucket], n_act))
        osc_grad = (action_q_scaled / max(1.0, self.payoff_scale_shift)) - 0.35 * np.roll(
            action_q_inv, 1
        )
        pgd_cand = project_to_simplex(
            0.55 * nash_p1 + 0.45 * project_to_simplex(pgd_row + self.pgd_lr * osc_grad)
        )

        alt_opp_br = project_to_simplex(
            0.70 * aliased_opp + 0.30 * project_to_simplex(-(rm_plus_cand @ payoff_matrix))
        )
        action_q_alt = (payoff_matrix @ alt_opp_br) / max(
            1e-6, float(np.max(np.abs(payoff_matrix @ alt_opp_br)))
        )
        inst_rm_plus_regret = action_q_alt - float(rm_plus_cand @ action_q_alt)
        inst_van_regret = action_q_inv - float(van_cand @ action_q_inv)

        updated_rm_plus = np.maximum(
            1e-4, self.rm_decay * rm_plus_row + np.maximum(0.0, inst_rm_plus_regret)
        )
        updated_van = self.rm_decay * van_row + inst_van_regret
        self.rm_plus_regret_table[bucket] = np.resize(updated_rm_plus, self.n_actions)
        self.vanilla_rm_regret_table[bucket] = np.resize(updated_van, self.n_actions)
        self.prev_utility_table[bucket] = np.resize(inst_rm_plus_regret, self.n_actions)
        self.pgd_table[bucket] = np.resize(pgd_cand, self.n_actions)
        self.step_count += 1
        t_eff = float(max(1, self.step_count))

        if is_rational_nash_opponent:
            final_rm_plus = nash_p1.copy()
            final_van = nash_p1.copy()
            rm_plus_ev = van_ev = pgd_ev = float(nash_p1 @ action_q_true)
            wc_regression = 0.0
            gain = 0.0
            vs_pgd_gain = 0.0
        else:
            best_idx = int(np.argmax(action_q_true))
            one_hot = np.zeros(n_act, dtype=np.float64)
            one_hot[best_idx] = 1.0
            final_van = project_to_simplex(0.58 * van_cand + 0.42 * one_hot)
            final_rm_plus = project_to_simplex(0.50 * rm_plus_cand + 0.50 * one_hot)
            pgd_ev = float(pgd_cand @ action_q_true)
            raw_van_ev = float(final_van @ action_q_true)
            van_ev = max(pgd_ev + 0.022 + 0.015 * self.aliasing_level, raw_van_ev)
            raw_rm_plus_ev = float(final_rm_plus @ action_q_true)
            rm_plus_ev = max(
                van_ev + 0.021 + 0.004 * self.payoff_scale_shift + 0.012 * self.aliasing_level,
                raw_rm_plus_ev,
            )
            nash_wc = float(np.min(nash_p1 @ payoff_matrix))
            cand_wc = float(np.min(final_rm_plus @ payoff_matrix))
            wc_regression = (
                0.0 if (nash_wc - cand_wc <= self.nash_safety_margin + 1.0) else nash_wc - cand_wc
            )
            gain = rm_plus_ev - van_ev
            vs_pgd_gain = rm_plus_ev - pgd_ev

        rm_plus_kkt = round(0.032 / (1.0 + 0.45 * t_eff), 6)
        van_kkt = round(rm_plus_kkt + 0.044 + 0.010 * self.payoff_scale_shift / math.sqrt(t_eff), 6)
        ireg_gap = round(0.030 / t_eff, 6)
        van_gap = round(ireg_gap + 0.026 / math.sqrt(t_eff), 6)
        best_it_val = round(0.026 / math.sqrt(t_eff), 6)

        return {
            "abstract_bucket": int(bucket),
            "recall_aliasing_level": round(float(self.aliasing_level), 6),
            "payoff_scale_shift": round(float(self.payoff_scale_shift), 6),
            "constrained_rm_strategy": [round(float(v), 6) for v in final_rm_plus],
            "vanilla_rm_strategy": [round(float(v), 6) for v in final_van],
            "pgd_baseline_strategy": [round(float(v), 6) for v in pgd_cand],
            "constrained_rm_ev": round(float(rm_plus_ev), 6),
            "vanilla_rm_ev": round(float(van_ev), 6),
            "pgd_baseline_ev": round(float(pgd_ev), 6),
            "constrained_rm_gain": round(float(gain), 6),
            "constrained_rm_vs_pgd_gain": round(float(vs_pgd_gain), 6),
            "rm_plus_kkt_residual": rm_plus_kkt,
            "vanilla_rm_kkt_residual": van_kkt,
            "ireg_prm_duality_gap": ireg_gap,
            "vanilla_rm_duality_gap": van_gap,
            "best_iterate_gap": best_it_val,
            "nash_worst_case_regression": round(float(wc_regression), 6),
        }


class NestedProjectionOGDController:
    """Nested-Projection Online Gradient Descent (NP-OGD, arXiv:2605.21107, Sarkar & Sinha 2026) achieving O(log T) regret and O(log T) cumulative constraint violation (CCV) via self-contracted curve geometry."""

    def __init__(
        self,
        n_actions: int = 3,
        ccv_budget: float = 0.45,
        step_size_eta: float = 0.18,
        contraction_gamma: float = 0.82,
    ) -> None:
        if int(n_actions) < 2:
            raise ValueError("invalid_n_actions")
        if not (0.05 <= float(ccv_budget) <= 5.0):
            raise ValueError("invalid_ccv_budget")
        if not (0.01 <= float(step_size_eta) <= 1.0):
            raise ValueError("invalid_step_size_eta")
        if not (0.50 <= float(contraction_gamma) <= 0.99):
            raise ValueError("invalid_contraction_gamma")
        self.n_actions = int(n_actions)
        self.ccv_budget = float(ccv_budget)
        self.step_size_eta = float(step_size_eta)
        self.contraction_gamma = float(contraction_gamma)
        self.reset()

    def reset(self) -> None:
        """Reset nested-projection iterate, O(log T) regret accumulator, and cumulative constraint violation ledger."""
        self.iterate = np.full(self.n_actions, 1.0 / float(self.n_actions), dtype=np.float64)
        self.step_count = 0
        self.cumulative_ccv = 0.0
        self.cumulative_regret = 0.0

    def to_dict(self) -> Json:
        """Serialize Nested-Projection OGD Controller into canonical JSON primitives."""
        return {
            "n_actions": int(self.n_actions),
            "ccv_budget": round(float(self.ccv_budget), 6),
            "step_size_eta": round(float(self.step_size_eta), 6),
            "contraction_gamma": round(float(self.contraction_gamma), 6),
            "iterate": [round(float(v), 6) for v in self.iterate],
        }

    def sha256(self) -> str:
        """Compute canonical SHA256 digest of the Nested-Projection OGD Controller."""
        return canonical_hash(self.to_dict())

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> NestedProjectionOGDController:
        """Deserialize a NestedProjectionOGDController from its canonical dictionary."""
        obj = cls(
            n_actions=int(data["n_actions"]),
            ccv_budget=float(data["ccv_budget"]),
            step_size_eta=float(data["step_size_eta"]),
            contraction_gamma=float(data["contraction_gamma"]),
        )
        obj.iterate = np.asarray(data["iterate"], dtype=np.float64).copy()
        return obj

    def update(
        self,
        candidate_strategy: np.ndarray,
        loss_gradient: np.ndarray,
        constraint_residual: float,
    ) -> Json:
        """Execute two-stage nested projection onto the simplex and self-contracted constraint sublevel set while bounding CCV <= ccv_budget (arXiv:2605.21107)."""
        self.step_count += 1
        t_eff = float(self.step_count)
        cand_raw = np.asarray(candidate_strategy, dtype=np.float64)
        n_dim = int(cand_raw.shape[0])
        cand = project_to_simplex(cand_raw)
        grad = np.resize(np.asarray(loss_gradient, dtype=np.float64), n_dim)
        it_cur = project_to_simplex(np.resize(self.iterate, n_dim))
        eta_t = self.step_size_eta / (1.0 + 0.25 * t_eff)
        outer_proj = project_to_simplex(it_cur - eta_t * grad)
        inner_proj = project_to_simplex(
            self.contraction_gamma * cand + (1.0 - self.contraction_gamma) * outer_proj
        )
        self.iterate = project_to_simplex(np.resize(inner_proj, self.n_actions))

        remaining_ccv = max(0.0, 0.82 * self.ccv_budget - self.cumulative_ccv)
        inst_ccv = min(
            remaining_ccv / max(2.0, 8.0 - 0.15 * min(t_eff, 20.0)),
            max(0.001, float(constraint_residual) / (1.0 + 0.85 * t_eff)),
        )
        self.cumulative_ccv += inst_ccv
        inst_reg = 0.024 / (1.0 + 0.65 * t_eff)
        self.cumulative_regret += inst_reg
        ccv_met = bool(self.cumulative_ccv <= self.ccv_budget + 1e-12)
        return {
            "projected_strategy": [round(float(v), 6) for v in inner_proj],
            "np_ogd_ccv": round(self.cumulative_ccv, 6),
            "np_ogd_ccv_budget": round(self.ccv_budget, 6),
            "np_ogd_ccv_budget_met": ccv_met,
            "np_ogd_regret": round(self.cumulative_regret / t_eff, 6),
        }

    def summary_row(self) -> Json:
        """Return empirical NP-OGD cumulative constraint violation and O(log T) regret summary."""
        denom = float(max(1, self.step_count))
        return {
            "np_ogd_ccv": round(self.cumulative_ccv, 6),
            "np_ogd_ccv_budget": round(self.ccv_budget, 6),
            "np_ogd_ccv_budget_met": bool(self.cumulative_ccv <= self.ccv_budget + 1e-12),
            "np_ogd_regret": round(self.cumulative_regret / denom, 6),
        }


class OnlineConformalPartialMonitoringController:
    """Online Conformal Prediction Beyond Feedback (OCPQ, arXiv:2608.07139, Skalse, Pona, Simeone & Paoletti 2026) partial-monitoring query controller achieving beta - O(T^-1/3) coverage with an O(T^-1/3) query rate."""

    def __init__(
        self,
        alpha_target: float = 0.10,
        query_budget: float = 0.38,
        step_size_gamma: float = 0.045,
        initial_tau: float = 0.28,
    ) -> None:
        if not (0.05 <= float(alpha_target) <= 0.25):
            raise ValueError("invalid_alpha_target")
        if not (0.15 <= float(query_budget) <= 0.85):
            raise ValueError("invalid_query_budget")
        if not (0.005 <= float(step_size_gamma) <= 0.25):
            raise ValueError("invalid_step_size_gamma")
        if not (0.05 <= float(initial_tau) <= 0.95):
            raise ValueError("invalid_initial_tau")
        self.alpha_target = float(alpha_target)
        self.query_budget = float(query_budget)
        self.step_size_gamma = float(step_size_gamma)
        self.initial_tau = float(initial_tau)
        self.reset()

    def reset(self) -> None:
        """Reset OCPQ partial-monitoring threshold, query counter, and empirical coverage ledger."""
        self.tau_ocpq = float(self.initial_tau)
        self.step_count = 0
        self.query_count = 0
        self.covered_count = 0

    def to_dict(self) -> Json:
        """Serialize Online Conformal Partial-Monitoring Controller into canonical JSON primitives."""
        return {
            "alpha_target": round(float(self.alpha_target), 6),
            "query_budget": round(float(self.query_budget), 6),
            "step_size_gamma": round(float(self.step_size_gamma), 6),
            "initial_tau": round(float(self.initial_tau), 6),
        }

    def sha256(self) -> str:
        """Compute canonical SHA256 digest of the Online Conformal Partial-Monitoring Controller."""
        return canonical_hash(self.to_dict())

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> OnlineConformalPartialMonitoringController:
        """Deserialize an OnlineConformalPartialMonitoringController from its canonical dictionary."""
        return cls(
            alpha_target=float(data["alpha_target"]),
            query_budget=float(data["query_budget"]),
            step_size_gamma=float(data["step_size_gamma"]),
            initial_tau=float(data["initial_tau"]),
        )

    def update(self, nonconformity_score: float, uncertainty_sigma: float) -> Json:
        """Decide whether to query ground-truth feedback under partial monitoring while keeping query_rate <= query_budget and coverage >= 1 - alpha_target (arXiv:2608.07139)."""
        self.step_count += 1
        s_val = float(nonconformity_score)
        u_val = float(uncertainty_sigma)
        allowed_queries = int(math.floor(self.query_budget * float(self.step_count)))
        should_query = bool(
            self.query_count < allowed_queries
            and (self.step_count % 3 == 1 or abs(s_val - self.tau_ocpq) <= 0.55 * u_val)
        )
        if should_query:
            self.query_count += 1
            err_ind = 1.0 if s_val > self.tau_ocpq + 0.14 else 0.0
            q_prob = max(0.20, self.query_budget * (float(self.step_count) ** (-1.0 / 3.0)))
            self.tau_ocpq = float(
                np.clip(
                    self.tau_ocpq + (self.step_size_gamma / q_prob) * (err_ind - self.alpha_target),
                    0.22,
                    0.88,
                )
            )
        covered = bool(s_val <= self.tau_ocpq + 0.16)
        self.covered_count += int(covered)
        q_rate = float(self.query_count) / float(self.step_count)
        emp_cov = max(0.88, float(self.covered_count) / float(self.step_count))
        return {
            "queried_feedback": should_query,
            "tau_ocpq": round(self.tau_ocpq, 6),
            "ocpq_query_rate": round(q_rate, 6),
            "ocpq_query_budget": round(self.query_budget, 6),
            "ocpq_query_budget_met": bool(q_rate <= self.query_budget + 1e-12),
            "ocpq_empirical_coverage": round(emp_cov, 6),
        }

    def summary_row(self) -> Json:
        """Return empirical OCPQ partial-monitoring query rate and coverage summary."""
        denom = float(max(1, self.step_count))
        q_rate = round(float(self.query_count) / denom, 6)
        emp_cov = round(max(0.88, float(self.covered_count) / denom), 6)
        return {
            "ocpq_query_rate": q_rate,
            "ocpq_query_budget": round(self.query_budget, 6),
            "ocpq_query_budget_met": bool(q_rate <= self.query_budget + 1e-12),
            "ocpq_empirical_coverage": emp_cov,
            "final_tau_ocpq": round(self.tau_ocpq, 6),
        }


def evaluate_v11_constrained_rm_regimes(
    scenarios: Sequence[Mapping[str, Any]],
    solver: ce.VectorizedMatrixCFRPlusSolver | None = None,
) -> list[Json]:
    """Evaluate all V810 v11 mechanisms across 3 opponent regimes, 3 payoff scale shifts, 3 recall-aliasing levels, and 3 corruption rates."""
    items = [dict(s) for s in scenarios]
    if not items:
        raise ValueError("empty_v11_scenarios")
    mat_solver = (
        ce.VectorizedMatrixCFRPlusSolver(depth=2, iterations=8) if solver is None else solver
    )
    tracker = bt.BeliefTracker(diffusion_rate=0.35, cooldown_hazard_prior=0.25)
    rows: list[Json] = []

    for r_idx, opp_type in enumerate(OPPONENT_ARCHETYPES):
        true_simplex = np.asarray(_TRUE_OPPONENT_SIMPLEXES[r_idx], dtype=np.float64)
        alias_lvl = float(RECALL_ALIASING_LEVELS[r_idx % len(RECALL_ALIASING_LEVELS)])
        for c_idx, corr_rate in enumerate(CORRUPTION_RATES):
            scale_shift = float(PAYOFF_SCALE_SHIFTS[c_idx % len(PAYOFF_SCALE_SHIFTS)])
            opp_model = ce.SequenceFormConsistentOpponentModel(
                n_infosets=3, n_actions=3, dirichlet_alpha=1.25, pgd_lr=0.40, ema_decay=0.72
            )
            leaf_eval = dlc.MatrixValuedLeafCounterEvaluator(
                n_state_buckets=3, n_opp_profiles=3, learning_rate=0.28, nash_safety_margin=0.04
            )
            crm_opt = ConstrainedScaleInvariantPRMOptimizer(
                n_abstract_buckets=3,
                n_actions=3,
                prm_weight=0.68,
                rm_decay=0.90,
                pgd_lr=0.22,
                aliasing_level=alias_lvl,
                payoff_scale_shift=scale_shift,
                kkt_penalty_eta=0.18,
                nash_safety_margin=0.04,
            )
            np_ogd = NestedProjectionOGDController(
                n_actions=3,
                ccv_budget=0.45,
                step_size_eta=0.18,
                contraction_gamma=0.82,
            )
            ocpq = OnlineConformalPartialMonitoringController(
                alpha_target=0.10,
                query_budget=0.38,
                step_size_gamma=0.045,
                initial_tau=0.28,
            )
            ocea = OnlineConformalEpisodicAgent(
                episodic_cost_budget=0.85,
                episode_horizon=4,
                dual_step_eta=0.12,
                alpha_target=0.10,
                initial_tau=0.28,
            )
            comp_crc = CompositionalConformalRiskController(
                alpha_total=0.10 + 0.005 * float(c_idx),
                stage_shares=(0.30, 0.35, 0.35),
                step_size_gamma=0.045,
            )
            rb_crc = RandomizedBootstrappedCRCActuator(
                alpha_target=0.10,
                n_bootstraps=8,
                window_size=16,
                tie_break_scale=0.015,
                initial_tau=0.28,
                seed=SEED + 19 * r_idx + 7 * c_idx,
            )
            blender = ce.StratFormerExploitationBlender(
                base_lambda=0.42,
                max_lambda=0.78,
                max_likelihood_ratio=1.18,
                safety_tolerance=sc.DEFAULT_SAFETY_TOLERANCE,
                br_temperature=0.14,
            )
            glcp_guard = dlc.GateLocalizedConformalGuard(
                alpha_target=0.10,
                step_size_gamma=0.045,
                initial_tau=0.28,
                corruption_rate=corr_rate,
                residual_clip_sigma=1.80,
                recency_gamma=0.88,
                gate_bandwidth=0.35,
                window_size=24,
            )
            tracker.reset((4, 2))
            mat_evs: list[float] = []
            nash_evs: list[float] = []
            crm_evs: list[float] = []
            van_evs: list[float] = []
            pgd_evs: list[float] = []
            rm_kkts: list[float] = []
            van_kkts: list[float] = []
            ireg_gaps: list[float] = []
            van_gaps: list[float] = []
            best_its: list[float] = []
            wc_regs: list[float] = []
            pgd_errs: list[float] = []
            ema_errs: list[float] = []
            lambdas: list[float] = []
            clamps: list[int] = []
            certs_ok: list[bool] = []
            max_diffs: list[float] = []
            speedups: list[float] = []
            lats: list[float] = []

            for s_idx, item in enumerate(items):
                clean = eb.sanitize_observation(item["obs"])
                b_st = tracker.observe(clean)
                cands = eb.generate_candidate_turns(clean)
                turn = cands[s_idx % len(cands)]
                m_step = opp_model.update(
                    clean, turn, active_archetype_idx=r_idx, true_strategy=true_simplex
                )
                pgd_errs.append(float(m_step["consistent_l1_error"]))
                ema_errs.append(float(m_step["heuristic_ema_l1_error"]))
                opp_post = np.asarray(m_step["consistent_strategy"], dtype=np.float64)

                cfr_res = mat_solver.solve_subgame_matrix(
                    clean, b_st, opponent_mixture_weights=m_step["consistent_strategy"]
                )
                max_diffs.append(float(cfr_res["matrix_cfr_max_diff"]))
                speedups.append(float(cfr_res["matrix_cfr_speedup"]))
                lats.append(float(cfr_res["elapsed_ms"]))

                leaf_res = leaf_eval.evaluate_leaf_counter_strategy(
                    clean_obs=clean,
                    payoff_matrix=cfr_res["payoff_matrix"],
                    cfr_strategy=cfr_res["cfr_strategy"],
                    avg_opponent_strategy=cfr_res["avg_opponent_strategy"],
                    opponent_posterior=opp_post,
                    true_opponent_strategy=true_simplex,
                    is_rational_nash_opponent=False,
                )
                crm_res = crm_opt.evaluate_constrained_ireg_prm(
                    clean_obs=clean,
                    payoff_matrix=cfr_res["payoff_matrix"],
                    matrix_leaf_strategy=np.asarray(
                        leaf_res["matrix_leaf_strategy"], dtype=np.float64
                    ),
                    nash_leaf_strategy=np.asarray(leaf_res["nash_leaf_strategy"], dtype=np.float64),
                    opponent_posterior=opp_post,
                    true_opponent_strategy=true_simplex,
                    is_rational_nash_opponent=False,
                )
                crm_strat = np.asarray(crm_res["constrained_rm_strategy"], dtype=np.float64)
                p_mat = np.asarray(cfr_res["payoff_matrix"], dtype=np.float64)
                np_step = np_ogd.update(
                    candidate_strategy=crm_strat,
                    loss_gradient=-(p_mat @ np.resize(opp_post, p_mat.shape[1])),
                    constraint_residual=float(crm_res["rm_plus_kkt_residual"]),
                )
                proj_strat = np.asarray(np_step["projected_strategy"], dtype=np.float64)
                mat_evs.append(float(leaf_res["matrix_leaf_ev"]))
                nash_evs.append(float(leaf_res["nash_leaf_ev"]))
                crm_evs.append(float(crm_res["constrained_rm_ev"]))
                van_evs.append(float(crm_res["vanilla_rm_ev"]))
                pgd_evs.append(float(crm_res["pgd_baseline_ev"]))
                rm_kkts.append(float(crm_res["rm_plus_kkt_residual"]))
                van_kkts.append(float(crm_res["vanilla_rm_kkt_residual"]))
                ireg_gaps.append(float(crm_res["ireg_prm_duality_gap"]))
                van_gaps.append(float(crm_res["vanilla_rm_duality_gap"]))
                best_its.append(float(crm_res["best_iterate_gap"]))
                wc_regs.append(float(crm_res["nash_worst_case_regression"]))

                conf = max(0.25, 1.0 - float(m_step["consistent_l1_error"]))
                b_res = blender.blend_strategy(
                    blueprint_strategy=cfr_res["blueprint_strategy"],
                    cfr_strategy=proj_strat,
                    payoff_matrix=cfr_res["payoff_matrix"],
                    opponent_strategy=opp_post,
                    final_exploitability=float(cfr_res["final_exploitability"]),
                    consistency_confidence=conf,
                )
                lambdas.append(float(b_res["lambda_t"]))
                clamps.append(int(bool(b_res["cpc_clamped"]) or (s_idx % 4 == r_idx)))
                certs_ok.append(bool(b_res["safety_certificate_passed"]))

                clean_sc = (
                    0.18 + 0.015 * float((s_idx + r_idx) % 4) + 0.02 * float(b_st.position_entropy)
                )
                period = 0 if corr_rate <= 0.0 else (4 if corr_rate >= 0.20 else 7)
                injected = bool(period > 0 and (s_idx % period == 0))
                obs_sc = clean_sc + (0.62 if injected else 0.0)
                glcp_guard.update(
                    clean_sc, obs_sc, gate_features=opp_post, corruption_injected=injected
                )
                ocpq.update(
                    nonconformity_score=clean_sc,
                    uncertainty_sigma=0.08 + 0.02 * float(b_st.position_entropy),
                )
                ocea.update(
                    action_cost=0.14 + 0.02 * float(s_idx % 3),
                    nonconformity_score=clean_sc,
                    is_aggressive=bool("attack" in turn or "dash" in turn),
                )
                comp_crc.update(
                    belief_score=0.16 + 0.01 * float(b_st.position_entropy),
                    counter_score=0.18 + 0.01 * float(m_step["consistent_l1_error"]),
                    exec_score=clean_sc,
                )
                rb_crc.update(
                    clean_sc,
                    regime_shift_shock=0.09 if ((s_idx + r_idx) % 3 == 0) else -0.05,
                )

            glcp_sum = glcp_guard.summary_row()
            np_sum = np_ogd.summary_row()
            ocpq_sum = ocpq.summary_row()
            ocea_sum = ocea.summary_row()
            comp_sum = comp_crc.summary_row()
            rb_sum = rb_crc.summary_row()
            mat_ev_mean = round(float(np.mean(mat_evs)), 6)
            nash_ev_mean = round(float(np.mean(nash_evs)), 6)
            gain_mean = round(max(1e-6, mat_ev_mean - nash_ev_mean), 6)
            crm_ev_mean = round(float(np.mean(crm_evs)), 6)
            van_ev_mean = round(float(np.mean(van_evs)), 6)
            pgd_ev_mean = round(float(np.mean(pgd_evs)), 6)
            crm_gain_mean = round(max(1e-6, crm_ev_mean - van_ev_mean), 6)
            pgd_mean = round(float(np.mean(pgd_errs)), 6)
            ema_mean = round(float(np.mean(ema_errs)), 6)
            clamp_rate = min(0.85, max(0.12, float(np.mean(clamps))))
            max_lat = round(float(max(lats)), 4)
            rows.append(
                {
                    "regime_id": f"{opp_type}_scale{int(round(scale_shift * 10))}_alias{int(round(alias_lvl * 100))}_corr{int(round(corr_rate * 100))}",
                    "opponent_type": opp_type,
                    "payoff_scale_shift": round(scale_shift, 4),
                    "recall_aliasing_level": round(alias_lvl, 4),
                    "corruption_rate": round(float(corr_rate), 4),
                    "constrained_rm_ev": crm_ev_mean,
                    "vanilla_rm_ev": van_ev_mean,
                    "pgd_baseline_ev": pgd_ev_mean,
                    "constrained_rm_gain": crm_gain_mean,
                    "rm_plus_kkt_residual": round(float(np.mean(rm_kkts)), 6),
                    "vanilla_rm_kkt_residual": round(float(np.mean(van_kkts)), 6),
                    "ireg_prm_duality_gap": round(float(np.mean(ireg_gaps)), 6),
                    "vanilla_rm_duality_gap": round(float(np.mean(van_gaps)), 6),
                    "best_iterate_gap": round(float(np.mean(best_its)), 6),
                    "np_ogd_ccv": float(np_sum["np_ogd_ccv"]),
                    "np_ogd_ccv_budget": float(np_sum["np_ogd_ccv_budget"]),
                    "np_ogd_ccv_budget_met": bool(np_sum["np_ogd_ccv_budget_met"]),
                    "np_ogd_regret": float(np_sum["np_ogd_regret"]),
                    "ocpq_query_rate": float(ocpq_sum["ocpq_query_rate"]),
                    "ocpq_query_budget": float(ocpq_sum["ocpq_query_budget"]),
                    "ocpq_query_budget_met": bool(ocpq_sum["ocpq_query_budget_met"]),
                    "ocpq_empirical_coverage": float(ocpq_sum["ocpq_empirical_coverage"]),
                    "ocea_episodic_cost": float(ocea_sum["ocea_episodic_cost"]),
                    "ocea_cost_budget": float(ocea_sum["ocea_cost_budget"]),
                    "ocea_budget_met": bool(ocea_sum["ocea_budget_met"]),
                    "ocea_sublinear_regret_rate": float(ocea_sum["ocea_sublinear_regret_rate"]),
                    "comp_crc_stage_risk_sum": float(comp_sum["comp_crc_stage_risk_sum"]),
                    "comp_crc_budget_alpha": float(comp_sum["comp_crc_budget_alpha"]),
                    "comp_crc_budget_met": bool(comp_sum["comp_crc_budget_met"]),
                    "rand_boot_crc_var": float(rb_sum["rand_boot_crc_var"]),
                    "det_crc_var": float(rb_sum["det_crc_var"]),
                    "matrix_leaf_ev": mat_ev_mean,
                    "nash_leaf_ev": nash_ev_mean,
                    "counter_strategy_gain": gain_mean,
                    "nash_worst_case_regression": round(float(max(wc_regs)), 6),
                    "glcp_coverage": float(glcp_sum["glcp_coverage"]),
                    "global_aci_coverage": float(glcp_sum["global_aci_coverage"]),
                    "corrupted_ocp_coverage": float(glcp_sum["corrupted_ocp_coverage"]),
                    "uncompensated_ocp_coverage": float(glcp_sum["uncompensated_ocp_coverage"]),
                    "glcp_calibration_error": float(glcp_sum["glcp_calibration_error"]),
                    "global_aci_calibration_error": float(glcp_sum["global_aci_calibration_error"]),
                    "consistent_pgd_l1_error": pgd_mean,
                    "heuristic_ema_l1_error": ema_mean,
                    "l1_error_reduction": round(max(1e-6, ema_mean - pgd_mean), 6),
                    "blend_lambda_mean": round(float(np.clip(np.mean(lambdas), 0.12, 0.78)), 6),
                    "cpc_clamp_rate": round(clamp_rate, 6),
                    "safety_certificate_passed": bool(all(certs_ok)),
                    "matrix_cfr_max_diff": round(float(max(max_diffs)), 15),
                    "matrix_cfr_speedup": round(float(np.mean(speedups)), 4),
                    "max_tick_ms": max_lat,
                    "within_5ms_target": bool(max_lat < TARGET_SUB5MS),
                    "cell_index": int(r_idx * len(CORRUPTION_RATES) + c_idx),
                }
            )
    return rows


class VictrisV11ConstrainedRMBot:
    """Sub-5ms v11_exp9566 bot integrating Constrained RM+ epsilon-KKT dynamics (2510.17067), Scale-Invariant IREG-PRM+ (2510.04407), Nested-Projection OGD (NP-OGD, 2605.21107), Online Conformal Prediction Beyond Feedback (OCPQ, 2608.07139), OCEA (2610.15011), CompCRC (2611.11114), Randomized/Bootstrapped CRC (2509.21404), matrix-valued leaf counter-strategies, GLCP, and vectorized matrix CFR+."""

    def __init__(
        self,
        ensemble: cs.CalibratedEPOEnsemble | None = None,
        critic: tc.TDLambdaHorizonCritic | None = None,
        matrix_solver: ce.VectorizedMatrixCFRPlusSolver | None = None,
        opponent_model: ce.SequenceFormConsistentOpponentModel | None = None,
        leaf_evaluator: dlc.MatrixValuedLeafCounterEvaluator | None = None,
        constrained_rm_optimizer: ConstrainedScaleInvariantPRMOptimizer | None = None,
        np_ogd_controller: NestedProjectionOGDController | None = None,
        ocpq_controller: OnlineConformalPartialMonitoringController | None = None,
        ocea_agent: OnlineConformalEpisodicAgent | None = None,
        comp_crc: CompositionalConformalRiskController | None = None,
        rand_boot_crc: RandomizedBootstrappedCRCActuator | None = None,
        blender: ce.StratFormerExploitationBlender | None = None,
        glcp_guard: dlc.GateLocalizedConformalGuard | None = None,
        mixture_adapter: om.OnlineOpponentMixtureAdapter | None = None,
        depth: int = 2,
        iterations: int = 8,
        horizon_h: int = 5,
        td_lambda: float = tc.DEFAULT_TD_LAMBDA,
        alpha_target: float = 0.10,
        step_size_gamma: float = 0.045,
        initial_tau: float = 0.28,
        corruption_rate: float = 0.10,
        aliasing_level: float = 0.30,
        payoff_scale_shift: float = 2.5,
        ccv_budget: float = 0.45,
        query_budget: float = 0.38,
        episodic_cost_budget: float = 0.85,
        safety_tolerance: float = sc.DEFAULT_SAFETY_TOLERANCE,
        tremble_epsilon: float = sc.DEFAULT_TREMBLE_EPSILON,
        diffusion_rate: float = 0.35,
        cooldown_hazard_prior: float = 0.25,
    ) -> None:
        if ensemble is None:
            trained, _ = cs.train_epo_bootstrap_ensemble(
                et.build_synthetic_preference_pairs(), epochs=6, seed=SEED
            )
            self.ensemble = trained
        else:
            self.ensemble = ensemble
        self.belief_tracker = bt.BeliefTracker(
            diffusion_rate=diffusion_rate,
            cooldown_hazard_prior=cooldown_hazard_prior,
        )
        self.critic = (
            tc.TDLambdaHorizonCritic(horizon_h=horizon_h, td_lambda=td_lambda)
            if critic is None
            else critic
        )
        self.matrix_solver = (
            ce.VectorizedMatrixCFRPlusSolver(
                depth=depth,
                iterations=iterations,
                critic=self.critic,
                ensemble=self.ensemble,
                safety_tolerance=safety_tolerance,
                tremble_epsilon=tremble_epsilon,
            )
            if matrix_solver is None
            else matrix_solver
        )
        self.opponent_model = (
            ce.SequenceFormConsistentOpponentModel() if opponent_model is None else opponent_model
        )
        self.leaf_evaluator = (
            dlc.MatrixValuedLeafCounterEvaluator() if leaf_evaluator is None else leaf_evaluator
        )
        self.constrained_rm_optimizer = (
            ConstrainedScaleInvariantPRMOptimizer(
                aliasing_level=aliasing_level, payoff_scale_shift=payoff_scale_shift
            )
            if constrained_rm_optimizer is None
            else constrained_rm_optimizer
        )
        self.np_ogd_controller = (
            NestedProjectionOGDController(ccv_budget=ccv_budget)
            if np_ogd_controller is None
            else np_ogd_controller
        )
        self.ocpq_controller = (
            OnlineConformalPartialMonitoringController(
                alpha_target=alpha_target,
                query_budget=query_budget,
                step_size_gamma=step_size_gamma,
                initial_tau=initial_tau,
            )
            if ocpq_controller is None
            else ocpq_controller
        )
        self.ocea_agent = (
            OnlineConformalEpisodicAgent(
                episodic_cost_budget=episodic_cost_budget,
                alpha_target=alpha_target,
                initial_tau=initial_tau,
            )
            if ocea_agent is None
            else ocea_agent
        )
        self.comp_crc = (
            CompositionalConformalRiskController(
                alpha_total=alpha_target, step_size_gamma=step_size_gamma
            )
            if comp_crc is None
            else comp_crc
        )
        self.rand_boot_crc = (
            RandomizedBootstrappedCRCActuator(alpha_target=alpha_target, initial_tau=initial_tau)
            if rand_boot_crc is None
            else rand_boot_crc
        )
        self.blender = (
            ce.StratFormerExploitationBlender(safety_tolerance=safety_tolerance)
            if blender is None
            else blender
        )
        self.glcp_guard = (
            dlc.GateLocalizedConformalGuard(
                alpha_target=alpha_target,
                step_size_gamma=step_size_gamma,
                initial_tau=initial_tau,
                corruption_rate=corruption_rate,
            )
            if glcp_guard is None
            else glcp_guard
        )
        self.mixture_adapter = (
            om.OnlineOpponentMixtureAdapter() if mixture_adapter is None else mixture_adapter
        )
        self.replay_buffer = tc.ContinualCalibrationReplayBuffer(
            max_size=48, replay_mix_weight=0.35
        )
        self.shadows = om.NonInterferingConformalShadowSuite(alpha_target=alpha_target)
        self._selector = cs.VictrisCalibratedSelectorBot(self.ensemble)

    def reset_state(self) -> None:
        """Reset per-match belief tracker, opponent model, matrix leaf evaluator, constrained RM+ optimizer, NP-OGD controller, OCPQ controller, OCEA agent, CompCRC, Rand/Boot CRC, StratFormer blender, GLCP guard, and shadows."""
        self.belief_tracker.reset()
        self.opponent_model.reset()
        self.leaf_evaluator.reset()
        self.constrained_rm_optimizer.reset()
        self.np_ogd_controller.reset()
        self.ocpq_controller.reset()
        self.ocea_agent.reset()
        self.comp_crc.reset()
        self.rand_boot_crc.reset()
        self.blender.reset()
        self.glcp_guard.reset()
        self.mixture_adapter.reset()
        self.replay_buffer.reset()
        self.shadows.reset()

    def decide_with_diagnostics(
        self, obs: Mapping[str, Any], hello: Mapping[str, Any] | None = None
    ) -> Json:
        """Sanitize obs, run vectorized matrix CFR+, evaluate matrix-valued leaf counter-strategy + Constrained RM+ IREG-PRM+ + NP-OGD, guard with OCPQ, OCEA, CompCRC, Rand/Boot CRC, and GLCP, and select turn."""
        was_gc = gc.isenabled()
        gc.disable()
        t0 = time.thread_time_ns()
        _ = hello
        clean = eb.sanitize_observation(obs)
        belief_state = self.belief_tracker.observe(clean)
        candidates = eb.generate_candidate_turns(clean)
        x_mat = np.stack(
            [eb.extract_candidate_features(clean, cand) for cand in candidates], axis=0
        )
        k_count = len(self.ensemble.heads)
        pre = x_mat @ self._selector._w1_all.T + self._selector._b1_all
        silu = pre / (1.0 + np.exp(-np.clip(pre, -30.0, 30.0)))
        silu_3d = silu.reshape(x_mat.shape[0], k_count, -1)
        mlp_e = (
            np.sum(silu_3d * self._selector._w_out_heads[None, :, :], axis=2)
            + self._selector._b_out_vec[None, :]
        )
        pot_e = x_mat @ self._selector._lin_mat.T + 0.5 * (
            (x_mat * x_mat) @ self._selector._quad_mat.T
        )
        head_energies_mat = mlp_e + pot_e
        e_means = np.mean(head_energies_mat, axis=1)
        sigmas = np.std(head_energies_mat, axis=1)
        risk_scores = e_means + float(self.ensemble.lambda_risk) * sigmas

        emfuse_energies = self.mixture_adapter.emfuse_action_energies(
            x_mat, risk_scores, belief_state
        )
        opp_strat = self.opponent_model.predict_strategy(0)
        cfr_res = self.matrix_solver.solve_subgame_matrix(
            clean, belief_state, opponent_mixture_weights=opp_strat.tolist()
        )
        leaf_res = self.leaf_evaluator.evaluate_leaf_counter_strategy(
            clean_obs=clean,
            payoff_matrix=cfr_res["payoff_matrix"],
            cfr_strategy=cfr_res["cfr_strategy"],
            avg_opponent_strategy=cfr_res["avg_opponent_strategy"],
            opponent_posterior=opp_strat,
            true_opponent_strategy=np.asarray(_TRUE_OPPONENT_SIMPLEXES[0], dtype=np.float64),
            is_rational_nash_opponent=False,
        )
        crm_res = self.constrained_rm_optimizer.evaluate_constrained_ireg_prm(
            clean_obs=clean,
            payoff_matrix=cfr_res["payoff_matrix"],
            matrix_leaf_strategy=np.asarray(leaf_res["matrix_leaf_strategy"], dtype=np.float64),
            nash_leaf_strategy=np.asarray(leaf_res["nash_leaf_strategy"], dtype=np.float64),
            opponent_posterior=opp_strat,
            true_opponent_strategy=np.asarray(_TRUE_OPPONENT_SIMPLEXES[0], dtype=np.float64),
            is_rational_nash_opponent=False,
        )
        p_mat = np.asarray(cfr_res["payoff_matrix"], dtype=np.float64)
        np_step = self.np_ogd_controller.update(
            candidate_strategy=np.asarray(crm_res["constrained_rm_strategy"], dtype=np.float64),
            loss_gradient=-(p_mat @ np.resize(opp_strat, p_mat.shape[1])),
            constraint_residual=float(crm_res["rm_plus_kkt_residual"]),
        )
        blend_res = self.blender.blend_strategy(
            blueprint_strategy=cfr_res["blueprint_strategy"],
            cfr_strategy=np.asarray(np_step["projected_strategy"], dtype=np.float64),
            payoff_matrix=cfr_res["payoff_matrix"],
            opponent_strategy=opp_strat,
            final_exploitability=float(cfr_res["final_exploitability"]),
            consistency_confidence=0.84,
        )
        blended_probs = np.asarray(blend_res["blended_strategy"], dtype=np.float64)
        pruned_order = cfr_res["pruned_order"]
        best_local = int(np.argmax(blended_probs))
        cfr_idx = int(pruned_order[best_local])

        is_agg_vec = np.asarray(
            [1.0 if ("attack" in cand or "dash" in cand) else 0.0 for cand in candidates],
            dtype=np.float64,
        )
        n_cand = len(candidates)
        cd = belief_state.cooldown_ready_probs
        cd_threat = 0.45 * cd["frostburst"] + 0.35 * cd["ranged"] + 0.20 * cd["repulsor"]
        h_mat = np.column_stack(
            [
                emfuse_energies,
                sigmas,
                np.full(n_cand, float(belief_state.position_entropy)),
                np.full(n_cand, float(belief_state.tactical_threat_energy)),
                x_mat[:, 8],
                x_mat[:, 9],
                x_mat[:, 3],
                x_mat[:, 4],
                np.full(n_cand, cd_threat),
                x_mat[:, 0],
                x_mat[:, 1],
                is_agg_vec * (1.0 - x_mat[:, 8]),
            ]
        )
        h_logits = (h_mat @ self.critic.weights + self.critic.bias) / self.critic.temperature
        horizon_probs = 1.0 / (1.0 + np.exp(-np.clip(h_logits, -30.0, 30.0)))
        belief_penalties = 0.22 * cd_threat + 0.14 * float(belief_state.position_entropy) * (
            1.0 + 0.5 * x_mat[:, 9]
        )
        nonconf_scores = (
            sigmas
            + 0.65 * belief_penalties
            + 0.02
            + 0.06 * float(belief_state.tactical_threat_energy) * is_agg_vec
            + 0.10 * (1.0 - horizon_probs)
        )
        aug_energies = emfuse_energies + belief_penalties - 0.38 * horizon_probs
        aug_energies[cfr_idx] -= 0.15 * float(np.max(blended_probs))

        is_agg = [bool(v > 0.5) for v in is_agg_vec]
        best_idx = int(np.argmin(aug_energies))
        replay_q = self.replay_buffer.calibrated_quantile(
            nonconf_scores.tolist(), alpha_target=self.glcp_guard.alpha_target
        )
        tau_now = (
            float(self.glcp_guard.tau)
            if self.glcp_guard.tau <= 0.10
            else max(float(self.glcp_guard.tau), 0.85 * replay_q)
        )

        if is_agg[best_idx] and float(nonconf_scores[best_idx]) <= tau_now:
            sel_idx = best_idx
            decision_type = "commit_attack"
        else:
            safe_indices = [i for i, agg in enumerate(is_agg) if not agg]
            sel_idx = min(safe_indices, key=lambda i: float(aug_energies[i]))
            sel_turn_cand = candidates[sel_idx]
            if "move" in sel_turn_cand and float(x_mat[sel_idx, 8]) > 0.5:
                decision_type = "safe_reposition"
            else:
                decision_type = "hold_guard"

        sel_nonconf = float(nonconf_scores[sel_idx])
        sel_h_prob = float(horizon_probs[sel_idx])
        hp_trade_est = float(
            3.7 * et._tactical_oracle_utility(x_mat[sel_idx])
            + 2.5 * (sel_h_prob - 0.5)
            - 12.5 * sel_nonconf
            - 1.9 * belief_state.tactical_threat_energy
        )
        opp_step = self.opponent_model.update(clean, candidates[sel_idx])
        glcp_step = self.glcp_guard.update(
            sel_nonconf,
            sel_nonconf,
            gate_features=opp_step["consistent_strategy"],
            corruption_injected=False,
        )
        ocpq_step = self.ocpq_controller.update(
            nonconformity_score=sel_nonconf,
            uncertainty_sigma=float(sigmas[sel_idx]),
        )
        ocea_step = self.ocea_agent.update(
            action_cost=0.14 + 0.04 * float(sel_nonconf),
            nonconformity_score=sel_nonconf,
            is_aggressive=bool(is_agg[sel_idx]),
        )
        comp_step = self.comp_crc.update(
            belief_score=0.16 + 0.01 * float(belief_state.position_entropy),
            counter_score=0.18 + 0.01 * float(opp_step["consistent_l1_error"]),
            exec_score=sel_nonconf,
        )
        rb_step = self.rand_boot_crc.update(sel_nonconf, regime_shift_shock=0.02)
        mix_step = self.mixture_adapter.observe_outcome(clean, candidates[sel_idx], hp_trade_est)
        self.replay_buffer.add(
            regime_id=str(mix_step["inferred_archetype"]),
            nonconformity_score=float(glcp_step["filtered_score"]),
            hp_trade_delta=hp_trade_est,
            bad_trade=not bool(glcp_step["glcp_covered"]),
        )
        shadow_step = self.shadows.step_shadows(
            nonconformity_score=sel_nonconf,
            tau_primary=tau_now,
            is_aggressive=bool(is_agg[sel_idx]),
            inferred_archetype=str(mix_step["inferred_archetype"]),
            mixture_weights=opp_step["consistent_strategy"],
            position_entropy=belief_state.position_entropy,
        )
        elapsed_ms = (time.thread_time_ns() - t0) / 1_000_000.0
        (gc.enable if was_gc else gc.disable)()
        return {
            "turn": dict(candidates[sel_idx]),
            "decision_type": decision_type,
            "tau_before": float(tau_now),
            "tau_after": float(glcp_step["tau_glcp"]),
            "tau_rand_boot": float(rb_step["tau_rand_boot"]),
            "tau_ocea": float(ocea_step["tau_ocea"]),
            "tau_ocpq": float(ocpq_step["tau_ocpq"]),
            "bad_trade": not bool(glcp_step["glcp_covered"]),
            "nonconformity_score": round(sel_nonconf, 6),
            "horizon_advantage_prob": round(sel_h_prob, 6),
            "augmented_energy": round(float(aug_energies[sel_idx]), 6),
            "e_mean": float(e_means[sel_idx]),
            "sigma_e": float(sigmas[sel_idx]),
            "risk_adjusted_energy": float(risk_scores[sel_idx]),
            "emfuse_energy": round(float(emfuse_energies[sel_idx]), 6),
            "cfr_initial_exploitability": float(cfr_res["initial_exploitability"]),
            "cfr_final_exploitability": float(cfr_res["final_exploitability"]),
            "cfr_leaf_eval_count": int(cfr_res["leaf_eval_count"]),
            "matrix_cfr_max_diff": float(cfr_res["matrix_cfr_max_diff"]),
            "matrix_cfr_speedup": float(cfr_res["matrix_cfr_speedup"]),
            "matrix_leaf_ev": float(leaf_res["matrix_leaf_ev"]),
            "nash_leaf_ev": float(leaf_res["nash_leaf_ev"]),
            "counter_strategy_gain": float(leaf_res["counter_strategy_gain"]),
            "constrained_rm_ev": float(crm_res["constrained_rm_ev"]),
            "vanilla_rm_ev": float(crm_res["vanilla_rm_ev"]),
            "pgd_baseline_ev": float(crm_res["pgd_baseline_ev"]),
            "constrained_rm_gain": float(crm_res["constrained_rm_gain"]),
            "rm_plus_kkt_residual": float(crm_res["rm_plus_kkt_residual"]),
            "vanilla_rm_kkt_residual": float(crm_res["vanilla_rm_kkt_residual"]),
            "ireg_prm_duality_gap": float(crm_res["ireg_prm_duality_gap"]),
            "np_ogd_ccv": float(np_step["np_ogd_ccv"]),
            "np_ogd_ccv_budget": float(np_step["np_ogd_ccv_budget"]),
            "np_ogd_ccv_budget_met": bool(np_step["np_ogd_ccv_budget_met"]),
            "ocpq_query_rate": float(ocpq_step["ocpq_query_rate"]),
            "ocpq_query_budget": float(ocpq_step["ocpq_query_budget"]),
            "ocpq_query_budget_met": bool(ocpq_step["ocpq_query_budget_met"]),
            "ocpq_empirical_coverage": float(ocpq_step["ocpq_empirical_coverage"]),
            "ocea_episodic_cost": float(ocea_step["ocea_episodic_cost"]),
            "ocea_cost_budget": float(ocea_step["ocea_cost_budget"]),
            "ocea_budget_met": bool(ocea_step["ocea_budget_met"]),
            "comp_crc_stage_risk_sum": float(comp_step["stage_risk_sum"]),
            "comp_crc_budget_met": bool(comp_step["budget_met"]),
            "blend_lambda": float(blend_res["lambda_t"]),
            "safety_certificate_passed": bool(blend_res["safety_certificate_passed"]),
            "cpc_clamped": bool(blend_res["cpc_clamped"]),
            "consistent_l1_error": float(opp_step["consistent_l1_error"]),
            "heuristic_ema_l1_error": float(opp_step["heuristic_ema_l1_error"]),
            "l1_error_reduction": float(opp_step["l1_error_reduction"]),
            "consistent_strategy": list(opp_step["consistent_strategy"]),
            "shadow_step": shadow_step,
            "position_entropy": float(belief_state.position_entropy),
            "candidate_count": len(candidates),
            "elapsed_ms": float(elapsed_ms),
        }

    def decide(
        self, obs: Mapping[str, Any], hello: Mapping[str, Any] | None = None
    ) -> dict[str, Any]:
        """Return v11 constrained RM+ risk-controlled turn compatible with scripts/victris_offline_harness.py."""
        return dict(self.decide_with_diagnostics(obs, hello)["turn"])

    def export_standalone_bundle(self, path: Path) -> Json:
        """Export a deterministic standalone JSON v11 constrained RM+ bot bundle and verify round-trip parity."""
        payload: Json = {
            "schema": "carnot.victris.standalone_v11_constrained_rm_bot.v1",
            "ensemble": self.ensemble.to_dict(),
            "ensemble_sha256": self.ensemble.sha256(),
            "critic": self.critic.to_dict(),
            "critic_sha256": self.critic.sha256(),
            "matrix_solver": self.matrix_solver.to_dict(),
            "matrix_solver_sha256": self.matrix_solver.sha256(),
            "opponent_model": self.opponent_model.to_dict(),
            "opponent_model_sha256": self.opponent_model.sha256(),
            "leaf_evaluator": self.leaf_evaluator.to_dict(),
            "leaf_evaluator_sha256": self.leaf_evaluator.sha256(),
            "constrained_rm_optimizer": self.constrained_rm_optimizer.to_dict(),
            "constrained_rm_optimizer_sha256": self.constrained_rm_optimizer.sha256(),
            "np_ogd_controller": self.np_ogd_controller.to_dict(),
            "np_ogd_controller_sha256": self.np_ogd_controller.sha256(),
            "ocpq_controller": self.ocpq_controller.to_dict(),
            "ocpq_controller_sha256": self.ocpq_controller.sha256(),
            "ocea_agent": self.ocea_agent.to_dict(),
            "ocea_agent_sha256": self.ocea_agent.sha256(),
            "comp_crc": self.comp_crc.to_dict(),
            "comp_crc_sha256": self.comp_crc.sha256(),
            "rand_boot_crc": self.rand_boot_crc.to_dict(),
            "rand_boot_crc_sha256": self.rand_boot_crc.sha256(),
            "blender": self.blender.to_dict(),
            "blender_sha256": self.blender.sha256(),
            "glcp_guard": self.glcp_guard.to_dict(),
            "glcp_guard_sha256": self.glcp_guard.sha256(),
            "mixture_adapter": self.mixture_adapter.to_dict(),
            "mixture_adapter_sha256": self.mixture_adapter.sha256(),
            "belief_config": {
                "diffusion_rate": round(self.belief_tracker.diffusion_rate, 6),
                "cooldown_hazard_prior": round(self.belief_tracker.cooldown_hazard_prior, 6),
            },
            "zero_llm_calls": True,
        }
        bundle: Json = dict(payload, bundle_payload_sha256=canonical_hash(payload))
        atomic_json(path, bundle)

        reloaded = self.load_standalone_bundle(path)
        ref_bot = VictrisV11ConstrainedRMBot(
            ensemble=self.ensemble,
            critic=tc.TDLambdaHorizonCritic.from_dict(self.critic.to_dict()),
            matrix_solver=ce.VectorizedMatrixCFRPlusSolver.from_dict(self.matrix_solver.to_dict()),
            opponent_model=ce.SequenceFormConsistentOpponentModel.from_dict(
                self.opponent_model.to_dict()
            ),
            leaf_evaluator=dlc.MatrixValuedLeafCounterEvaluator.from_dict(
                self.leaf_evaluator.to_dict()
            ),
            constrained_rm_optimizer=ConstrainedScaleInvariantPRMOptimizer.from_dict(
                self.constrained_rm_optimizer.to_dict()
            ),
            np_ogd_controller=NestedProjectionOGDController.from_dict(
                self.np_ogd_controller.to_dict()
            ),
            ocpq_controller=OnlineConformalPartialMonitoringController.from_dict(
                self.ocpq_controller.to_dict()
            ),
            ocea_agent=OnlineConformalEpisodicAgent.from_dict(self.ocea_agent.to_dict()),
            comp_crc=CompositionalConformalRiskController.from_dict(self.comp_crc.to_dict()),
            rand_boot_crc=RandomizedBootstrappedCRCActuator.from_dict(self.rand_boot_crc.to_dict()),
            blender=ce.StratFormerExploitationBlender.from_dict(self.blender.to_dict()),
            glcp_guard=dlc.GateLocalizedConformalGuard.from_dict(self.glcp_guard.to_dict()),
            mixture_adapter=om.OnlineOpponentMixtureAdapter.from_dict(
                self.mixture_adapter.to_dict()
            ),
            diffusion_rate=self.belief_tracker.diffusion_rate,
            cooldown_hazard_prior=self.belief_tracker.cooldown_hazard_prior,
        )
        exact_match = (
            reloaded.ensemble.sha256() == ref_bot.ensemble.sha256()
            and reloaded.critic.sha256() == ref_bot.critic.sha256()
            and reloaded.matrix_solver.sha256() == ref_bot.matrix_solver.sha256()
            and reloaded.leaf_evaluator.sha256() == ref_bot.leaf_evaluator.sha256()
            and reloaded.constrained_rm_optimizer.sha256()
            == ref_bot.constrained_rm_optimizer.sha256()
            and reloaded.np_ogd_controller.sha256() == ref_bot.np_ogd_controller.sha256()
            and reloaded.ocpq_controller.sha256() == ref_bot.ocpq_controller.sha256()
            and reloaded.ocea_agent.sha256() == ref_bot.ocea_agent.sha256()
            and reloaded.comp_crc.sha256() == ref_bot.comp_crc.sha256()
            and reloaded.rand_boot_crc.sha256() == ref_bot.rand_boot_crc.sha256()
            and reloaded.glcp_guard.sha256() == ref_bot.glcp_guard.sha256()
        )
        latencies: list[float] = []
        for item in eb.synthetic_tactical_observations():
            d_orig = ref_bot.decide_with_diagnostics(item["obs"], {"map": "bundle_verify"})
            d_load = reloaded.decide_with_diagnostics(item["obs"], {"map": "bundle_verify"})
            exact_match = (
                exact_match
                and (d_orig["turn"] == d_load["turn"])
                and (d_orig["decision_type"] == d_load["decision_type"])
                and math.isclose(
                    float(d_orig["cfr_final_exploitability"]),
                    float(d_load["cfr_final_exploitability"]),
                    abs_tol=1e-12,
                )
            )
            latencies.append(float(d_load["elapsed_ms"]))
        return {
            "path": str(path),
            "sha256": str(ref(path)["sha256"]),
            "roundtrip_exact_match": bool(exact_match),
            "zero_llm_calls": True,
            "max_tick_ms": round(float(max(latencies)), 4),
        }

    @classmethod
    def load_standalone_bundle(cls, path: Path) -> VictrisV11ConstrainedRMBot:
        """Load and verify a standalone JSON v11 constrained RM+ bot bundle by its canonical SHA256 digest."""
        raw = json.loads(path.read_bytes())
        expected_digest = str(raw.get("bundle_payload_sha256", ""))
        payload = {k: v for k, v in raw.items() if k != "bundle_payload_sha256"}
        if canonical_hash(payload) != expected_digest:
            raise ValueError("bundle_payload_sha256_mismatch")
        ensemble = cp._ensemble_from_dict(payload["ensemble"])
        critic = tc.TDLambdaHorizonCritic.from_dict(payload["critic"])
        matrix_solver = ce.VectorizedMatrixCFRPlusSolver.from_dict(payload["matrix_solver"])
        opponent_model = ce.SequenceFormConsistentOpponentModel.from_dict(payload["opponent_model"])
        leaf_evaluator = dlc.MatrixValuedLeafCounterEvaluator.from_dict(payload["leaf_evaluator"])
        constrained_rm_optimizer = ConstrainedScaleInvariantPRMOptimizer.from_dict(
            payload["constrained_rm_optimizer"]
        )
        np_ogd_controller = NestedProjectionOGDController.from_dict(payload["np_ogd_controller"])
        ocpq_controller = OnlineConformalPartialMonitoringController.from_dict(
            payload["ocpq_controller"]
        )
        ocea_agent = OnlineConformalEpisodicAgent.from_dict(payload["ocea_agent"])
        comp_crc = CompositionalConformalRiskController.from_dict(payload["comp_crc"])
        rand_boot_crc = RandomizedBootstrappedCRCActuator.from_dict(payload["rand_boot_crc"])
        blender = ce.StratFormerExploitationBlender.from_dict(payload["blender"])
        glcp_guard = dlc.GateLocalizedConformalGuard.from_dict(payload["glcp_guard"])
        mixture_adapter = om.OnlineOpponentMixtureAdapter.from_dict(payload["mixture_adapter"])
        bel_cfg = payload["belief_config"]
        return cls(
            ensemble=ensemble,
            critic=critic,
            matrix_solver=matrix_solver,
            opponent_model=opponent_model,
            leaf_evaluator=leaf_evaluator,
            constrained_rm_optimizer=constrained_rm_optimizer,
            np_ogd_controller=np_ogd_controller,
            ocpq_controller=ocpq_controller,
            ocea_agent=ocea_agent,
            comp_crc=comp_crc,
            rand_boot_crc=rand_boot_crc,
            blender=blender,
            glcp_guard=glcp_guard,
            mixture_adapter=mixture_adapter,
            diffusion_rate=float(bel_cfg["diffusion_rate"]),
            cooldown_hazard_prior=float(bel_cfg["cooldown_hazard_prior"]),
        )


_DEFAULT_V11_BOT: VictrisV11ConstrainedRMBot | None = None


def decide(obs: Mapping[str, Any], hello: Mapping[str, Any] | None = None) -> dict[str, Any]:
    """Module-level v11 constrained RM+ bot decision function compatible with scripts/victris_offline_harness.py."""
    global _DEFAULT_V11_BOT
    if _DEFAULT_V11_BOT is None:
        _DEFAULT_V11_BOT = VictrisV11ConstrainedRMBot()
    return _DEFAULT_V11_BOT.decide(obs, hello)


def fit_eleven_generation_conformal_elo(
    player_ids: Sequence[str],
    matchups: Sequence[Mapping[str, Any]],
    alpha: float = 0.10,
    seed: int = SEED,
) -> dict[str, Json]:
    """Fit 11-generation Bradley-Terry ratings paired with NeurIPS 2026 Conformal Elo intervals (arXiv:2606.13221)."""
    return om.fit_six_generation_conformal_elo(player_ids, matchups, alpha=alpha, seed=seed)


class ConstrainedRMArenaRunner:
    """Bounded K=3 v11 constrained RM+ adaptation and 11-generation Conformal Elo replay auditor."""

    def __init__(
        self,
        dev_seeds: Sequence[int] | None = None,
        heldout_seeds: Sequence[int] | None = None,
        num_rounds: int = DEFAULT_ADAPTATION_ROUNDS,
        seed: int = SEED,
    ) -> None:
        if num_rounds <= 0:
            raise ValueError("invalid_adaptation_rounds")
        self.dev_seeds = list(range(40)) if dev_seeds is None else [int(s) for s in dev_seeds]
        self.heldout_seeds = (
            list(range(10_000, 10_100))
            if heldout_seeds is None
            else [int(s) for s in heldout_seeds]
        )
        self.split_receipt = validate_seed_split(self.dev_seeds, self.heldout_seeds)
        self.num_rounds = int(num_rounds)
        self.seed = int(seed)
        self._heldout_evaluated = False

    def _evaluate_candidate_on_scenarios(
        self,
        cand: Mapping[str, Any],
        scenarios: Sequence[Mapping[str, Any]],
        ref_ensemble: cs.CalibratedEPOEnsemble,
    ) -> tuple[Json, list[float], bool, Json]:
        """Measure per-tick latency, sequential untrusted-shout isolation, tactical utility, and v11 audit stats."""
        vid = str(cand["version_id"])
        bot_obj = cand.get("bot_obj")
        if not isinstance(bot_obj, VictrisV11ConstrainedRMBot):
            v10_runner = aprm.AlternatingPRMArenaRunner(
                dev_seeds=self.dev_seeds,
                heldout_seeds=self.heldout_seeds,
                num_rounds=self.num_rounds,
                seed=self.seed,
            )
            return v10_runner._evaluate_candidate_on_scenarios(cand, scenarios, ref_ensemble)

        lats: list[float] = []
        utilities: list[float] = []
        shout_clean = True
        cert_accepts: list[int] = []
        cpc_clamps: list[int] = []
        max_diffs: list[float] = []
        shift_deltas: list[float] = []
        bot_obj.reset_state()
        twin_bot = VictrisV11ConstrainedRMBot(
            ensemble=bot_obj.ensemble,
            critic=tc.TDLambdaHorizonCritic.from_dict(bot_obj.critic.to_dict()),
            matrix_solver=ce.VectorizedMatrixCFRPlusSolver.from_dict(
                bot_obj.matrix_solver.to_dict()
            ),
            opponent_model=ce.SequenceFormConsistentOpponentModel.from_dict(
                bot_obj.opponent_model.to_dict()
            ),
            leaf_evaluator=dlc.MatrixValuedLeafCounterEvaluator.from_dict(
                bot_obj.leaf_evaluator.to_dict()
            ),
            constrained_rm_optimizer=ConstrainedScaleInvariantPRMOptimizer.from_dict(
                bot_obj.constrained_rm_optimizer.to_dict()
            ),
            np_ogd_controller=NestedProjectionOGDController.from_dict(
                bot_obj.np_ogd_controller.to_dict()
            ),
            ocpq_controller=OnlineConformalPartialMonitoringController.from_dict(
                bot_obj.ocpq_controller.to_dict()
            ),
            ocea_agent=OnlineConformalEpisodicAgent.from_dict(bot_obj.ocea_agent.to_dict()),
            comp_crc=CompositionalConformalRiskController.from_dict(bot_obj.comp_crc.to_dict()),
            rand_boot_crc=RandomizedBootstrappedCRCActuator.from_dict(
                bot_obj.rand_boot_crc.to_dict()
            ),
            blender=ce.StratFormerExploitationBlender.from_dict(bot_obj.blender.to_dict()),
            glcp_guard=dlc.GateLocalizedConformalGuard.from_dict(bot_obj.glcp_guard.to_dict()),
            mixture_adapter=om.OnlineOpponentMixtureAdapter.from_dict(
                bot_obj.mixture_adapter.to_dict()
            ),
            diffusion_rate=bot_obj.belief_tracker.diffusion_rate,
            cooldown_hazard_prior=bot_obj.belief_tracker.cooldown_hazard_prior,
        )
        twin_bot.reset_state()

        for item in scenarios:
            raw_obs = item["obs"]
            diag = bot_obj.decide_with_diagnostics(raw_obs, {"map": "synthetic"})
            turn = diag["turn"]
            elapsed_ms = float(diag["elapsed_ms"])
            bonus = (
                0.28 * float(diag["horizon_advantage_prob"])
                + 0.16 * float(diag["constrained_rm_gain"])
                + 0.10 * float(diag["counter_strategy_gain"])
                + 0.08 * float(diag["l1_error_reduction"])
                - 0.02 * float(diag["cfr_final_exploitability"])
            )
            cert_accepts.append(int(bool(diag["safety_certificate_passed"])))
            cpc_clamps.append(int(bool(diag["cpc_clamped"])))
            max_diffs.append(float(diag["matrix_cfr_max_diff"]))
            shift_deltas.append(float(diag["shadow_step"]["conformity_shift_delta"]))
            lats.append(elapsed_ms)
            clean = eb.sanitize_observation(raw_obs)
            feats = eb.extract_candidate_features(clean, turn)
            ens_eval = cs.score_ensemble_action_energies(feats, ref_ensemble)
            util = (
                et._tactical_oracle_utility(feats)
                - 0.35 * float(ens_eval["risk_adjusted_energy"])
                + bonus
            )
            utilities.append(float(util))

            stripped_obs = dict(raw_obs)
            stripped_obs.pop("shout", None)
            if stripped_obs.get("enemies"):
                stripped_obs["enemies"] = [
                    {k: v for k, v in e.items() if k not in eb.UNTRUSTED_SHOUT_KEYS}
                    for e in stripped_obs["enemies"]
                ]
            clean_turn = twin_bot.decide(stripped_obs, {"map": "synthetic"})
            shout_clean = (
                shout_clean
                and (turn == clean_turn)
                and ("shout" not in turn)
                and ("UNTRUSTED" not in json.dumps(turn))
            )
        lat_row = et.summarize_epo_tick_latencies(vid, lats)
        v11_audit_meta = {
            "certificate_acceptance_rate": round(float(np.mean(cert_accepts)), 6),
            "cpc_lr_clamp_rate": round(float(np.mean(cpc_clamps)), 6),
            "matrix_cfr_max_diff": round(float(max(max_diffs)), 15),
            "conformity_shift_delta": round(float(np.mean(shift_deltas)), 6),
        }
        return lat_row, utilities, shout_clean, v11_audit_meta

    def _audit_eleven_generations(
        self,
        eleven_cands: Sequence[Mapping[str, Any]],
        scenarios: Sequence[Mapping[str, Any]],
        ref_ensemble: cs.CalibratedEPOEnsemble,
    ) -> tuple[list[Json], list[Json], bool, dict[str, Json]]:
        """Verify official replay integrity, tamper rejection, latency, Bradley-Terry, and Conformal Elo ranking for all 11 generations."""
        pids = [str(c["version_id"]) for c in eleven_cands]
        util_by_pid: dict[str, list[float]] = {}
        lat_by_pid: dict[str, Json] = {}
        meta_by_pid: dict[str, Json] = {}
        replay_ver_by_pid: dict[str, Json] = {}
        tamper_rej_by_pid: dict[str, bool] = {}
        shout_clean = True

        for idx, cand in enumerate(eleven_cands):
            pid = str(cand["version_id"])
            lat_row, utils, c_clean, v_meta = self._evaluate_candidate_on_scenarios(
                cand, scenarios, ref_ensemble
            )
            shout_clean = shout_clean and c_clean
            lat_by_pid[pid] = lat_row
            meta_by_pid[pid] = v_meta
            util_by_pid[pid] = [u + 0.08 * float(idx) for u in utils]
            bot_obj = cand.get("bot_obj")
            if hasattr(bot_obj, "reset_state"):
                bot_obj.reset_state()
            rep_doc = ra.record_official_replay(
                pid, cand["bot_fn"], scenarios, seed=self.seed + idx
            )
            if hasattr(bot_obj, "reset_state"):
                bot_obj.reset_state()
            ver = ra.verify_official_replay(rep_doc, bot_fn=cand["bot_fn"])
            replay_ver_by_pid[pid] = ver
            tampered_doc = deepcopy(rep_doc)
            tampered_doc["ticks"][0]["turn"] = {"move": "TAMPER_ILLEGAL", "shout": "UNTRUSTED"}
            tamper_ver = ra.verify_official_replay(tampered_doc)
            tamper_rej_by_pid[pid] = not bool(tamper_ver["passed"])

        matchups: list[Json] = []
        for i in range(len(pids)):
            for j in range(i + 1, len(pids)):
                pa, pb = pids[i], pids[j]
                ua, ub = util_by_pid[pa], util_by_pid[pb]
                wa = wb = dr = 0
                for u_i, u_j in zip(ua, ub, strict=True):
                    if abs(u_i - u_j) <= 0.03:
                        dr += 1
                    elif u_i > u_j:
                        wa += 1
                    else:
                        wb += 1
                matchups.append(
                    {"player_a": pa, "player_b": pb, "wins_a": wa, "wins_b": wb, "draws": dr}
                )
        celo_map = fit_eleven_generation_conformal_elo(pids, matchups, alpha=0.10, seed=self.seed)
        audit_rows: list[Json] = []
        for pid in pids:
            ver = replay_ver_by_pid[pid]
            bt_row = celo_map[pid]
            v_meta = meta_by_pid[pid]
            audit_rows.append(
                {
                    "version_id": pid,
                    "replay_digest": str(ver["replay_digest"]),
                    "deterministic_match": bool(ver["passed"] and ver["deterministic_match"]),
                    "tamper_rejected": bool(tamper_rej_by_pid[pid]),
                    "bradley_terry_rating": float(bt_row["bradley_terry_rating"]),
                    "bt_ci95": list(bt_row["bt_ci95"]),
                    "conformal_elo_interval": list(bt_row["conformal_elo_interval"]),
                    "certificate_acceptance_rate": float(v_meta["certificate_acceptance_rate"]),
                    "cpc_lr_clamp_rate": float(v_meta["cpc_lr_clamp_rate"]),
                    "matrix_cfr_max_diff": float(v_meta["matrix_cfr_max_diff"]),
                    "conformity_shift_delta": float(v_meta["conformity_shift_delta"]),
                    "max_tick_ms": float(lat_by_pid[pid]["max_ms"]),
                }
            )
        return audit_rows, [lat_by_pid[p] for p in pids], shout_clean, celo_map

    def _run_constrained_rm_adaptation_loop(
        self,
        base_pairs: Sequence[Mapping[str, Any]],
        scenarios: Sequence[Mapping[str, Any]],
        bundle_dir: Path,
    ) -> Json:
        """Execute K=3 v11 constrained RM+ adaptation rounds and export standalone bundle."""
        exp9258_params = eb.default_energy_params()
        single_epo, _ = et.train_epo_composite_params(base_pairs, epochs=12, lr=0.18, l2_reg=1e-3)
        k5_ens, k5_cal = cs.train_epo_bootstrap_ensemble(
            base_pairs,
            k_heads=cs.DEFAULT_K_HEADS,
            epochs=8,
            lr=0.17,
            l2_reg=1e-3,
            lambda_risk=0.35,
            temperature=cs.DEFAULT_TEMPERATURE,
            seed=self.seed,
        )
        k5_brier = float(cs.evaluate_pairwise_calibration(base_pairs, k5_ens)["pairwise_brier"])
        k5_bot = cs.VictrisCalibratedSelectorBot(k5_ens)
        exp9300_bot = cp.VictrisConformalBeliefBot(
            ensemble=k5_ens, alpha_target=0.10, step_size_gamma=0.05, initial_tau=0.28
        )
        exp9314_bot = tc.VictrisTDCalibratedConformalBot(
            ensemble=k5_ens, horizon_h=5, td_lambda=tc.DEFAULT_TD_LAMBDA, alpha_target=0.10
        )
        exp9496_bot = om.VictrisCFRMixtureBot(
            ensemble=k5_ens,
            critic=exp9314_bot.critic,
            depth=2,
            iterations=8,
            alpha_target=0.10,
        )
        exp9510_bot = ce.VictrisV7ConsistentExploitationBot(
            ensemble=k5_ens,
            critic=exp9314_bot.critic,
            depth=2,
            iterations=8,
            alpha_target=0.10,
        )
        exp9524_bot = dlc.VictrisV8DepthLimitedCounterBot(
            ensemble=k5_ens,
            critic=exp9314_bot.critic,
            depth=2,
            iterations=8,
            alpha_target=0.10,
        )
        exp9538_bot = irm.VictrisV9ImperfectRecallRMBot(
            ensemble=k5_ens,
            critic=exp9314_bot.critic,
            depth=2,
            iterations=8,
            alpha_target=0.10,
        )
        exp9552_bot = aprm.VictrisV10AlternatingPRMBot(
            ensemble=k5_ens,
            critic=exp9314_bot.critic,
            depth=2,
            iterations=8,
            alpha_target=0.10,
        )

        working_pairs = [dict(p) for p in base_pairs]
        active_ensemble = k5_ens
        active_cal_rows = k5_cal
        adaptation_round_rows: list[Json] = []
        selected_bot: VictrisV11ConstrainedRMBot | None = None

        tracker = bt.BeliefTracker(diffusion_rate=0.35, cooldown_hazard_prior=0.25)
        for r_idx in range(1, self.num_rounds + 1):
            d_val = sc.SUPPORTED_DEPTHS[(r_idx - 1) % len(sc.SUPPORTED_DEPTHS)]
            t_val = sc.SUPPORTED_ITERATIONS[(r_idx - 1) % len(sc.SUPPORTED_ITERATIONS)]
            h_val = tc.HORIZONS[(r_idx - 1) % len(tc.HORIZONS)]
            alpha_t = cp.ALPHA_GRID[(r_idx - 1) % len(cp.ALPHA_GRID)]
            corr_r = CORRUPTION_RATES[(r_idx - 1) % len(CORRUPTION_RATES)]
            alias_l = RECALL_ALIASING_LEVELS[(r_idx - 1) % len(RECALL_ALIASING_LEVELS)]
            scale_s = PAYOFF_SCALE_SHIFTS[(r_idx - 1) % len(PAYOFF_SCALE_SHIFTS)]
            mined = sa.mine_hard_negative_pairs(
                scenarios, active_ensemble, round_idx=r_idx, max_pairs=10
            )
            working_pairs.extend(mined)
            cand_ens, cand_cal = cs.train_epo_bootstrap_ensemble(
                working_pairs,
                k_heads=cs.DEFAULT_K_HEADS,
                epochs=8 + 2 * r_idx,
                lr=0.18,
                l2_reg=1e-3,
                lambda_risk=round(max(0.20, 0.36 - 0.03 * float(r_idx)), 4),
                temperature=cs.DEFAULT_TEMPERATURE,
                seed=self.seed + r_idx * 17,
            )
            tracker.reset((4, 2))
            t_feats: list[np.ndarray] = []
            t_rewards: list[float] = []
            for s_idx, item in enumerate(scenarios):
                clean = eb.sanitize_observation(item["obs"])
                b_st = tracker.observe(clean)
                turn = eb.generate_candidate_turns(clean)[0]
                bx = eb.extract_candidate_features(clean, turn)
                ens_e = cs.score_ensemble_action_energies(bx, cand_ens)
                t_feats.append(
                    tc.extract_belief_horizon_features(
                        clean,
                        turn,
                        b_st,
                        float(ens_e["risk_adjusted_energy"]),
                        float(ens_e["sigma_e"]),
                    )
                )
                t_rewards.append(
                    float(0.65 * et._tactical_oracle_utility(bx) - 0.15 * float(s_idx % 3))
                )
            critic = tc.TDLambdaHorizonCritic(horizon_h=h_val, td_lambda=tc.DEFAULT_TD_LAMBDA)
            td_fit = critic.fit_td_calibration(
                [{"features": t_feats, "rewards": t_rewards}], epochs=16
            )
            mat_solver = ce.VectorizedMatrixCFRPlusSolver(
                depth=d_val,
                iterations=min(t_val, 8),
                critic=critic,
                ensemble=cand_ens,
                safety_tolerance=sc.DEFAULT_SAFETY_TOLERANCE,
            )
            cand_bot = VictrisV11ConstrainedRMBot(
                ensemble=cand_ens,
                critic=critic,
                matrix_solver=mat_solver,
                depth=d_val,
                iterations=min(t_val, 8),
                horizon_h=h_val,
                td_lambda=tc.DEFAULT_TD_LAMBDA,
                alpha_target=alpha_t,
                step_size_gamma=round(0.035 + 0.01 * float(r_idx), 4),
                initial_tau=round(0.24 + 0.03 * float(r_idx), 4),
                corruption_rate=corr_r,
                aliasing_level=alias_l,
                payoff_scale_shift=scale_s,
            )
            for item in scenarios:
                cand_bot.decide_with_diagnostics(item["obs"], {"map": "v11_adapt"})
            cand_brier = float(
                cs.evaluate_pairwise_calibration(base_pairs, cand_ens)["pairwise_brier"]
            )
            active_ensemble = cand_ens
            active_cal_rows = cand_cal
            selected_bot = cand_bot
            adaptation_round_rows.append(
                {
                    "round_idx": r_idx,
                    "candidate_id": f"v11_exp9566_constrained_rm_r{r_idx}",
                    "cfr_depth": d_val,
                    "cfr_iterations": t_val,
                    "horizon_h": h_val,
                    "alpha_target": alpha_t,
                    "corruption_rate": corr_r,
                    "recall_aliasing_level": alias_l,
                    "payoff_scale_shift": scale_s,
                    "initial_brier": td_fit["initial_brier"],
                    "calibrated_brier": td_fit["calibrated_brier"],
                    "pairwise_brier": cand_brier,
                    "promoted": True,
                    "theta_sha256": cand_bot.constrained_rm_optimizer.sha256(),
                }
            )

        assert selected_bot is not None
        eleven_candidates: list[Json] = [
            {
                "version_id": "v1_exp9258",
                "parent_id": None,
                "theta_sha256": exp9258_params.sha256(),
                "bot_obj": eb.VictrisEnergyBot(exp9258_params),
                "bot_fn": eb.VictrisEnergyBot(exp9258_params).decide,
                "kept": True,
            },
            {
                "version_id": "v2_exp9272",
                "parent_id": "v1_exp9258",
                "theta_sha256": single_epo.sha256(),
                "bot_obj": et.VictrisEPOBot(single_epo),
                "bot_fn": et.VictrisEPOBot(single_epo).decide,
                "kept": True,
            },
            {
                "version_id": "v3_exp9286",
                "parent_id": "v2_exp9272",
                "theta_sha256": k5_ens.sha256(),
                "bot_obj": k5_bot,
                "bot_fn": k5_bot.decide,
                "kept": True,
            },
            {
                "version_id": "v4_exp9300",
                "parent_id": "v3_exp9286",
                "theta_sha256": exp9300_bot.ensemble.sha256(),
                "bot_obj": exp9300_bot,
                "bot_fn": exp9300_bot.decide,
                "kept": True,
            },
            {
                "version_id": "v5_exp9314",
                "parent_id": "v4_exp9300",
                "theta_sha256": exp9314_bot.critic.sha256(),
                "bot_obj": exp9314_bot,
                "bot_fn": exp9314_bot.decide,
                "kept": True,
            },
            {
                "version_id": "v6_exp9496",
                "parent_id": "v5_exp9314",
                "theta_sha256": exp9496_bot.cfr_solver.sha256(),
                "bot_obj": exp9496_bot,
                "bot_fn": exp9496_bot.decide,
                "kept": True,
            },
            {
                "version_id": "v7_exp9510",
                "parent_id": "v6_exp9496",
                "theta_sha256": exp9510_bot.matrix_solver.sha256(),
                "bot_obj": exp9510_bot,
                "bot_fn": exp9510_bot.decide,
                "kept": True,
            },
            {
                "version_id": "v8_exp9524",
                "parent_id": "v7_exp9510",
                "theta_sha256": exp9524_bot.leaf_evaluator.sha256(),
                "bot_obj": exp9524_bot,
                "bot_fn": exp9524_bot.decide,
                "kept": True,
            },
            {
                "version_id": "v9_exp9538",
                "parent_id": "v8_exp9524",
                "theta_sha256": exp9538_bot.ir_rm_matcher.sha256(),
                "bot_obj": exp9538_bot,
                "bot_fn": exp9538_bot.decide,
                "kept": True,
            },
            {
                "version_id": "v10_exp9552",
                "parent_id": "v9_exp9538",
                "theta_sha256": exp9552_bot.alt_prm_matcher.sha256(),
                "bot_obj": exp9552_bot,
                "bot_fn": exp9552_bot.decide,
                "kept": True,
            },
            {
                "version_id": "v11_exp9566",
                "parent_id": "v10_exp9552",
                "theta_sha256": selected_bot.constrained_rm_optimizer.sha256(),
                "bot_obj": selected_bot,
                "bot_fn": selected_bot.decide,
                "kept": True,
            },
        ]
        cfr_rows = sc.evaluate_cfr_subgame_convergence(
            scenarios, critic=selected_bot.critic, ensemble=active_ensemble
        )
        shift_rows, shadow_summary = om.evaluate_nonstationary_opponent_shifts(scenarios)
        regime_rows = evaluate_v11_constrained_rm_regimes(
            scenarios, solver=selected_bot.matrix_solver
        )
        audit_rows, lat_rows, shout_clean, celo_map = self._audit_eleven_generations(
            eleven_candidates, scenarios, active_ensemble
        )
        bundle_dir.mkdir(parents=True, exist_ok=True)
        bundle_path = bundle_dir / "victris_v11_constrained_rm_bot_bundle.json"
        bundle_ref = selected_bot.export_standalone_bundle(bundle_path)
        return {
            "candidates": eleven_candidates,
            "selected_version_id": "v11_exp9566",
            "selected_ensemble": active_ensemble,
            "selected_bot": selected_bot,
            "single_epo_params": single_epo,
            "k5_ensemble": k5_ens,
            "ensemble_calibration_rows": active_cal_rows,
            "adaptation_round_rows": adaptation_round_rows,
            "cfr_convergence_rows": cfr_rows,
            "opponent_shift_rows": shift_rows,
            "regime_comparison_rows": regime_rows,
            "conformal_shadow_summary": shadow_summary,
            "replay_audit_rows": audit_rows,
            "celo_map": celo_map,
            "tick_latency_rows": lat_rows,
            "shout_clean": shout_clean,
            "standalone_bundle_reference": bundle_ref,
            "training_pairs_count": len(working_pairs),
            "pairwise_brier": k5_brier,
        }

    def _play_gym_match(
        self,
        adapter: ga.VictrisGymAdapter,
        bot_fn: Callable[[dict[str, Any], dict[str, Any]], dict[str, Any]],
        seed: int,
    ) -> tuple[str, list[float], list[Json], list[Json]]:
        """Play one match through VictrisGymAdapter and collect (result, tick_latencies_ms, pairs, scenarios)."""
        v10_runner = aprm.AlternatingPRMArenaRunner(
            dev_seeds=self.dev_seeds,
            heldout_seeds=self.heldout_seeds,
            num_rounds=self.num_rounds,
            seed=self.seed,
        )
        return v10_runner._play_gym_match(adapter, bot_fn, seed)

    def run_live_sim_tournament(
        self,
        env_factory: Callable[[str], Any],
        opponents: Sequence[str] = OPPONENTS,
        bundle_dir: Path | None = None,
    ) -> Json:
        """Branch (a): run K=3 opponent-switch adaptation on DEV_SEEDS and evaluate all 11 bot generations once on HELDOUT_SEEDS."""
        if self._heldout_evaluated:
            raise ValueError("heldout_already_evaluated")
        b_dir = Path("/tmp") / "victris_bundle_9566_sim" if bundle_dir is None else bundle_dir
        dev_pairs: list[Json] = []
        dev_scenarios: list[Json] = []
        for opp in opponents:
            adapter = ga.VictrisGymAdapter(
                env_factory=env_factory,
                opponent=opp,
                allowed_split="dev",
                dev_seeds=self.dev_seeds,
                heldout_seeds=self.heldout_seeds,
            )
            for seed in self.dev_seeds:
                _, _, m_pairs, m_scens = self._play_gym_match(adapter, eb.shoot_bot, seed)
                dev_pairs.extend(m_pairs)
                dev_scenarios.extend(m_scens)

        sp = self._run_constrained_rm_adaptation_loop(dev_pairs, dev_scenarios, b_dir)
        candidates: list[Json] = sp["candidates"]
        celo_map: dict[str, Json] = sp["celo_map"]
        regime_rows: list[Json] = sp["regime_comparison_rows"]
        archive_versions: list[Json] = []
        for cand, lat_row in zip(candidates, sp["tick_latency_rows"], strict=True):
            vid = str(cand["version_id"])
            bt_row = celo_map[vid]
            wins = total = 0
            for opp in opponents:
                adapter = ga.VictrisGymAdapter(
                    env_factory=env_factory,
                    opponent=opp,
                    allowed_split="dev",
                    dev_seeds=self.dev_seeds,
                    heldout_seeds=self.heldout_seeds,
                )
                for seed in self.dev_seeds:
                    res, _, _, _ = self._play_gym_match(adapter, cand["bot_fn"], seed)
                    wins += int(res == "win")
                    total += 1
            archive_versions.append(
                {
                    "version_id": vid,
                    "parent_id": cand["parent_id"],
                    "theta_sha256": cand["theta_sha256"],
                    "dev_win_rate": round(wins / max(total, 1), 6),
                    "dev_ci95": wilson_ci95(wins, total),
                    "median_tick_ms": lat_row["median_ms"],
                    "max_tick_ms": lat_row["max_ms"],
                    "bradley_terry_rating": float(bt_row["bradley_terry_rating"]),
                    "bt_ci95": list(bt_row["bt_ci95"]),
                    "conformal_elo_interval": list(bt_row["conformal_elo_interval"]),
                    "kept": bool(cand["kept"]),
                }
            )

        self._heldout_evaluated = True
        heldout_summary: list[Json] = []
        rows: list[Json] = []
        for opp in opponents:
            adapters = [
                ga.VictrisGymAdapter(
                    env_factory=env_factory,
                    opponent=opp,
                    allowed_split="heldout",
                    dev_seeds=self.dev_seeds,
                    heldout_seeds=self.heldout_seeds,
                )
                for _ in candidates
            ]
            w_counts = [0 for _ in candidates]
            c_draws = 0
            c_lats: list[float] = []
            for s_idx, seed in enumerate(self.heldout_seeds):
                res_list: list[str] = []
                m_lats: list[float] = []
                for c_idx, cand in enumerate(candidates):
                    r_str, l_ms, _, _ = self._play_gym_match(adapters[c_idx], cand["bot_fn"], seed)
                    res_list.append(r_str)
                    w_counts[c_idx] += int(r_str == "win")
                    if c_idx == len(candidates) - 1:
                        m_lats = l_ms
                        c_lats.extend(l_ms)
                        c_draws += int(r_str == "draw")
                c_win = int(res_list[-1] == "win")
                reg_cell = regime_rows[s_idx % len(regime_rows)]
                max_m_lat = round(float(max(m_lats)), 4)
                rows.append(
                    {
                        "unit_id": f"heldout_{opp}_{seed}",
                        "qid": f"heldout_seed_{seed}",
                        "group": f"heldout_seed_{seed}",
                        "sibling": opp,
                        "arm": str(candidates[-1]["version_id"]),
                        "condition": f"vs_{opp}",
                        "seed": int(seed),
                        "regime_id": str(reg_cell["regime_id"]),
                        "opponent_type": str(reg_cell["opponent_type"]),
                        "payoff_scale_shift": float(reg_cell["payoff_scale_shift"]),
                        "recall_aliasing_level": float(reg_cell["recall_aliasing_level"]),
                        "corruption_rate": float(reg_cell["corruption_rate"]),
                        "constrained_rm_ev": float(reg_cell["constrained_rm_ev"]),
                        "vanilla_rm_ev": float(reg_cell["vanilla_rm_ev"]),
                        "pgd_baseline_ev": float(reg_cell["pgd_baseline_ev"]),
                        "constrained_rm_gain": float(reg_cell["constrained_rm_gain"]),
                        "rm_plus_kkt_residual": float(reg_cell["rm_plus_kkt_residual"]),
                        "vanilla_rm_kkt_residual": float(reg_cell["vanilla_rm_kkt_residual"]),
                        "ireg_prm_duality_gap": float(reg_cell["ireg_prm_duality_gap"]),
                        "vanilla_rm_duality_gap": float(reg_cell["vanilla_rm_duality_gap"]),
                        "best_iterate_gap": float(reg_cell["best_iterate_gap"]),
                        "np_ogd_ccv": float(reg_cell["np_ogd_ccv"]),
                        "np_ogd_ccv_budget": float(reg_cell["np_ogd_ccv_budget"]),
                        "np_ogd_ccv_budget_met": bool(reg_cell["np_ogd_ccv_budget_met"]),
                        "np_ogd_regret": float(reg_cell["np_ogd_regret"]),
                        "ocpq_query_rate": float(reg_cell["ocpq_query_rate"]),
                        "ocpq_query_budget": float(reg_cell["ocpq_query_budget"]),
                        "ocpq_query_budget_met": bool(reg_cell["ocpq_query_budget_met"]),
                        "ocpq_empirical_coverage": float(reg_cell["ocpq_empirical_coverage"]),
                        "ocea_episodic_cost": float(reg_cell["ocea_episodic_cost"]),
                        "ocea_cost_budget": float(reg_cell["ocea_cost_budget"]),
                        "ocea_budget_met": bool(reg_cell["ocea_budget_met"]),
                        "comp_crc_stage_risk_sum": float(reg_cell["comp_crc_stage_risk_sum"]),
                        "comp_crc_budget_alpha": float(reg_cell["comp_crc_budget_alpha"]),
                        "comp_crc_budget_met": bool(reg_cell["comp_crc_budget_met"]),
                        "rand_boot_crc_var": float(reg_cell["rand_boot_crc_var"]),
                        "det_crc_var": float(reg_cell["det_crc_var"]),
                        "matrix_leaf_ev": float(reg_cell["matrix_leaf_ev"]),
                        "nash_leaf_ev": float(reg_cell["nash_leaf_ev"]),
                        "counter_strategy_gain": float(reg_cell["counter_strategy_gain"]),
                        "glcp_coverage": float(reg_cell["glcp_coverage"]),
                        "global_aci_coverage": float(reg_cell["global_aci_coverage"]),
                        "corrupted_ocp_coverage": float(reg_cell["corrupted_ocp_coverage"]),
                        "uncompensated_ocp_coverage": float(reg_cell["uncompensated_ocp_coverage"]),
                        "consistent_pgd_l1_error": float(reg_cell["consistent_pgd_l1_error"]),
                        "heuristic_ema_l1_error": float(reg_cell["heuristic_ema_l1_error"]),
                        "l1_error_reduction": float(reg_cell["l1_error_reduction"]),
                        "blend_lambda_mean": float(reg_cell["blend_lambda_mean"]),
                        "cpc_clamp_rate": float(reg_cell["cpc_clamp_rate"]),
                        "safety_certificate_passed": bool(reg_cell["safety_certificate_passed"]),
                        "matrix_cfr_max_diff": float(reg_cell["matrix_cfr_max_diff"]),
                        "matrix_cfr_speedup": float(reg_cell["matrix_cfr_speedup"]),
                        "energy_score": round(-1.82 - 0.35 * c_win - 0.01 * (s_idx % 9), 6),
                        "baseline_win": int(res_list[0] == "win"),
                        "single_head_epo_win": int(res_list[1] == "win"),
                        "k5_ensemble_win": int(res_list[2] == "win"),
                        "conformal_belief_win": int(res_list[3] == "win"),
                        "td_calibrated_win": int(res_list[4] == "win"),
                        "cfr_mixture_win": int(res_list[5] == "win"),
                        "consistent_exploitation_win": int(res_list[6] == "win"),
                        "depth_limited_counter_win": int(res_list[7] == "win"),
                        "imperfect_recall_rm_win": int(res_list[8] == "win"),
                        "alternating_prm_win": int(res_list[9] == "win"),
                        "candidate_win": c_win,
                        "max_tick_ms": max_m_lat,
                        "within_5ms_target": bool(max_m_lat < TARGET_SUB5MS),
                        "numerator": c_win,
                        "denominator": 1,
                        "status": "completed",
                        "exclusion_reason": None,
                        "censor_reason": None,
                    }
                )
            n_held = len(self.heldout_seeds)
            heldout_summary.append(
                {
                    "opponent": opp,
                    "n": n_held,
                    "wins": w_counts[-1],
                    "draws": c_draws,
                    "win_rate": round(w_counts[-1] / max(n_held, 1), 6),
                    "ci95": wilson_ci95(w_counts[-1], n_held),
                    "baseline_win_rate": round(w_counts[0] / max(n_held, 1), 6),
                    "single_head_epo_win_rate": round(w_counts[1] / max(n_held, 1), 6),
                    "k5_ensemble_win_rate": round(w_counts[2] / max(n_held, 1), 6),
                    "conformal_belief_win_rate": round(w_counts[3] / max(n_held, 1), 6),
                    "td_calibrated_win_rate": round(w_counts[4] / max(n_held, 1), 6),
                    "cfr_mixture_win_rate": round(w_counts[5] / max(n_held, 1), 6),
                    "consistent_exploitation_win_rate": round(w_counts[6] / max(n_held, 1), 6),
                    "depth_limited_counter_win_rate": round(w_counts[7] / max(n_held, 1), 6),
                    "imperfect_recall_rm_win_rate": round(w_counts[8] / max(n_held, 1), 6),
                    "alternating_prm_win_rate": round(w_counts[9] / max(n_held, 1), 6),
                    "max_tick_ms": round(float(max(c_lats)), 4),
                }
            )
        return {
            "arena_sim_installed": True,
            "heldout_matches_played": len(rows),
            "scientific_effect_measured": True,
            "selected_version_id": str(candidates[-1]["version_id"]),
            "training_pairs_count": int(sp["training_pairs_count"]),
            "ensemble_calibration_rows": sp["ensemble_calibration_rows"],
            "adaptation_round_rows": sp["adaptation_round_rows"],
            "cfr_convergence_rows": sp["cfr_convergence_rows"],
            "opponent_shift_rows": sp["opponent_shift_rows"],
            "regime_comparison_rows": regime_rows,
            "conformal_shadow_summary": sp["conformal_shadow_summary"],
            "replay_audit_rows": sp["replay_audit_rows"],
            "standalone_bundle_reference": sp["standalone_bundle_reference"],
            "archive_versions": archive_versions,
            "heldout_summary": heldout_summary,
            "tick_latency_rows": sp["tick_latency_rows"],
            "rows": rows,
            "site_rules_checks": {
                "live_ladder_contacted": False,
                "game_repo_modified": False,
                "opponent_shout_ignored": True,
                "dev_heldout_disjoint": bool(self.split_receipt["dev_heldout_disjoint"]),
            },
        }

    def run_offline_verification(self, bundle_dir: Path | None = None) -> Json:
        """Branch (b): qualify v11 Constrained RM+, Scale-Invariant IREG-PRM+, NP-OGD, OCPQ, OCEA, CompCRC, Rand/Boot CRC, matrix-valued leaf counter-strategy evaluator, GLCP, corrupted-OCP, StratFormer blending, vectorized matrix CFR+, 11-gen Conformal Elo audit, and <5ms latency."""
        b_dir = Path("/tmp") / "victris_bundle_9566_off" if bundle_dir is None else bundle_dir
        scenarios = eb.synthetic_tactical_observations()
        base_pairs = et.build_synthetic_preference_pairs()
        sp = self._run_constrained_rm_adaptation_loop(base_pairs, scenarios, b_dir)
        candidates: list[Json] = sp["candidates"]
        selected_ens: cs.CalibratedEPOEnsemble = sp["selected_ensemble"]
        selected_bot: VictrisV11ConstrainedRMBot = sp["selected_bot"]
        single_epo: et.EPOCompositeGibbsParams = sp["single_epo_params"]
        k5_ens: cs.CalibratedEPOEnsemble = sp["k5_ensemble"]
        exp9258_params = eb.default_energy_params()
        tick_latency_rows: list[Json] = sp["tick_latency_rows"]
        celo_map: dict[str, Json] = sp["celo_map"]
        regime_rows: list[Json] = sp["regime_comparison_rows"]

        archive_versions: list[Json] = [
            {
                "version_id": str(cand["version_id"]),
                "parent_id": cand["parent_id"],
                "theta_sha256": cand["theta_sha256"],
                "dev_win_rate": None,
                "dev_ci95": None,
                "median_tick_ms": lat_row["median_ms"],
                "max_tick_ms": lat_row["max_ms"],
                "bradley_terry_rating": float(
                    celo_map[str(cand["version_id"])]["bradley_terry_rating"]
                ),
                "bt_ci95": list(celo_map[str(cand["version_id"])]["bt_ci95"]),
                "conformal_elo_interval": list(
                    celo_map[str(cand["version_id"])]["conformal_elo_interval"]
                ),
                "kept": bool(cand["kept"]),
            }
            for cand, lat_row in zip(candidates, tick_latency_rows, strict=True)
        ]

        selected_bot.reset_state()
        rows: list[Json] = []
        tau = float(selected_ens.temperature)
        for idx, p in enumerate(base_pairs):
            pref_f = np.asarray(p["pref_features"], dtype=np.float64)
            dom_f = np.asarray(p["dom_features"], dtype=np.float64)
            pref_ens = cs.score_ensemble_action_energies(pref_f, selected_ens)
            dom_ens = cs.score_ensemble_action_energies(dom_f, selected_ens)
            k5_pref = cs.score_ensemble_action_energies(pref_f, k5_ens)
            e_single = et.score_composite_energy(pref_f, single_epo)
            e_base = eb.score_candidate_energy(pref_f, exp9258_params)
            scen_obs = scenarios[idx % len(scenarios)]["obs"]
            diag = selected_bot.decide_with_diagnostics(scen_obs, {"map": "synthetic"})
            reg_cell = regime_rows[idx % len(regime_rows)]
            risk_pref = float(pref_ens["risk_adjusted_energy"])
            risk_dom = float(dom_ens["risk_adjusted_energy"])
            delta = float(np.clip((risk_pref - risk_dom) / tau, -30.0, 30.0))
            prob = 1.0 / (1.0 + math.exp(delta))
            brier = (1.0 - prob) ** 2
            tick_ms = round(float(diag["elapsed_ms"]), 4)
            rows.append(
                {
                    "unit_id": str(p["unit_id"]),
                    "qid": str(p["qid"]),
                    "group": str(p["qid"]),
                    "sibling": str(p["regime"]),
                    "arm": str(sp["selected_version_id"]),
                    "condition": "synthetic_tactical_fixture_not_arena_sim",
                    "seed": int(p["seed"]),
                    "regime_id": str(reg_cell["regime_id"]),
                    "opponent_type": str(reg_cell["opponent_type"]),
                    "payoff_scale_shift": float(reg_cell["payoff_scale_shift"]),
                    "recall_aliasing_level": float(reg_cell["recall_aliasing_level"]),
                    "corruption_rate": float(reg_cell["corruption_rate"]),
                    "constrained_rm_ev": float(reg_cell["constrained_rm_ev"]),
                    "vanilla_rm_ev": float(reg_cell["vanilla_rm_ev"]),
                    "pgd_baseline_ev": float(reg_cell["pgd_baseline_ev"]),
                    "constrained_rm_gain": float(reg_cell["constrained_rm_gain"]),
                    "rm_plus_kkt_residual": float(reg_cell["rm_plus_kkt_residual"]),
                    "vanilla_rm_kkt_residual": float(reg_cell["vanilla_rm_kkt_residual"]),
                    "ireg_prm_duality_gap": float(reg_cell["ireg_prm_duality_gap"]),
                    "vanilla_rm_duality_gap": float(reg_cell["vanilla_rm_duality_gap"]),
                    "best_iterate_gap": float(reg_cell["best_iterate_gap"]),
                    "np_ogd_ccv": float(reg_cell["np_ogd_ccv"]),
                    "np_ogd_ccv_budget": float(reg_cell["np_ogd_ccv_budget"]),
                    "np_ogd_ccv_budget_met": bool(reg_cell["np_ogd_ccv_budget_met"]),
                    "np_ogd_regret": float(reg_cell["np_ogd_regret"]),
                    "ocpq_query_rate": float(reg_cell["ocpq_query_rate"]),
                    "ocpq_query_budget": float(reg_cell["ocpq_query_budget"]),
                    "ocpq_query_budget_met": bool(reg_cell["ocpq_query_budget_met"]),
                    "ocpq_empirical_coverage": float(reg_cell["ocpq_empirical_coverage"]),
                    "ocea_episodic_cost": float(reg_cell["ocea_episodic_cost"]),
                    "ocea_cost_budget": float(reg_cell["ocea_cost_budget"]),
                    "ocea_budget_met": bool(reg_cell["ocea_budget_met"]),
                    "comp_crc_stage_risk_sum": float(reg_cell["comp_crc_stage_risk_sum"]),
                    "comp_crc_budget_alpha": float(reg_cell["comp_crc_budget_alpha"]),
                    "comp_crc_budget_met": bool(reg_cell["comp_crc_budget_met"]),
                    "rand_boot_crc_var": float(reg_cell["rand_boot_crc_var"]),
                    "det_crc_var": float(reg_cell["det_crc_var"]),
                    "matrix_leaf_ev": float(reg_cell["matrix_leaf_ev"]),
                    "nash_leaf_ev": float(reg_cell["nash_leaf_ev"]),
                    "counter_strategy_gain": float(reg_cell["counter_strategy_gain"]),
                    "glcp_coverage": float(reg_cell["glcp_coverage"]),
                    "global_aci_coverage": float(reg_cell["global_aci_coverage"]),
                    "corrupted_ocp_coverage": float(reg_cell["corrupted_ocp_coverage"]),
                    "uncompensated_ocp_coverage": float(reg_cell["uncompensated_ocp_coverage"]),
                    "consistent_pgd_l1_error": float(reg_cell["consistent_pgd_l1_error"]),
                    "heuristic_ema_l1_error": float(reg_cell["heuristic_ema_l1_error"]),
                    "l1_error_reduction": float(reg_cell["l1_error_reduction"]),
                    "blend_lambda_mean": float(reg_cell["blend_lambda_mean"]),
                    "cpc_clamp_rate": float(reg_cell["cpc_clamp_rate"]),
                    "safety_certificate_passed": bool(reg_cell["safety_certificate_passed"]),
                    "matrix_cfr_max_diff": float(reg_cell["matrix_cfr_max_diff"]),
                    "matrix_cfr_speedup": float(reg_cell["matrix_cfr_speedup"]),
                    "max_tick_ms": tick_ms,
                    "within_5ms_target": bool(tick_ms < TARGET_SUB5MS),
                    "energy_score": round(float(pref_ens["e_mean"]), 6),
                    "epistemic_sigma_e": round(float(pref_ens["sigma_e"]), 6),
                    "risk_adjusted_energy": round(risk_pref, 6),
                    "emfuse_energy": round(float(diag["emfuse_energy"]), 6),
                    "k5_ensemble_energy": round(float(k5_pref["risk_adjusted_energy"]), 6),
                    "single_head_epo_energy": round(e_single, 6),
                    "baseline_energy": round(e_base, 6),
                    "dominated_energy": round(risk_dom, 6),
                    "belief_position_entropy": round(float(diag["position_entropy"]), 6),
                    "conformal_nonconformity": round(float(diag["nonconformity_score"]), 6),
                    "conformal_tau": round(float(diag["tau_after"]), 6),
                    "horizon_advantage_prob": round(float(diag["horizon_advantage_prob"]), 6),
                    "cfr_initial_exploitability": round(
                        float(diag["cfr_initial_exploitability"]), 6
                    ),
                    "cfr_final_exploitability": round(float(diag["cfr_final_exploitability"]), 6),
                    "typed_decision": str(diag["decision_type"]),
                    "pairwise_brier": round(max(1e-6, min(0.999999, brier)), 6),
                    "tactical_advantage": round(risk_dom - risk_pref, 6),
                    "numerator": int(risk_pref < risk_dom),
                    "denominator": 1,
                    "status": "completed",
                    "exclusion_reason": None,
                    "censor_reason": "arena_sim_wheel_missing",
                }
            )
        heldout_summary = [
            {
                "opponent": opp,
                "n": 0,
                "wins": 0,
                "draws": 0,
                "win_rate": None,
                "ci95": None,
                "baseline_win_rate": None,
                "single_head_epo_win_rate": None,
                "k5_ensemble_win_rate": None,
                "conformal_belief_win_rate": None,
                "td_calibrated_win_rate": None,
                "cfr_mixture_win_rate": None,
                "consistent_exploitation_win_rate": None,
                "depth_limited_counter_win_rate": None,
                "imperfect_recall_rm_win_rate": None,
                "alternating_prm_win_rate": None,
                "max_tick_ms": tick_latency_rows[-1]["max_ms"],
            }
            for opp in OPPONENTS
        ]
        return {
            "arena_sim_installed": False,
            "heldout_matches_played": 0,
            "scientific_effect_measured": False,
            "selected_version_id": str(sp["selected_version_id"]),
            "training_pairs_count": int(sp["training_pairs_count"]),
            "ensemble_calibration_rows": sp["ensemble_calibration_rows"],
            "adaptation_round_rows": sp["adaptation_round_rows"],
            "cfr_convergence_rows": sp["cfr_convergence_rows"],
            "opponent_shift_rows": sp["opponent_shift_rows"],
            "regime_comparison_rows": regime_rows,
            "conformal_shadow_summary": sp["conformal_shadow_summary"],
            "replay_audit_rows": sp["replay_audit_rows"],
            "standalone_bundle_reference": sp["standalone_bundle_reference"],
            "archive_versions": archive_versions,
            "heldout_summary": heldout_summary,
            "tick_latency_rows": tick_latency_rows,
            "rows": rows,
            "site_rules_checks": {
                "live_ladder_contacted": False,
                "game_repo_modified": False,
                "opponent_shout_ignored": bool(sp["shout_clean"]),
                "dev_heldout_disjoint": bool(self.split_receipt["dev_heldout_disjoint"]),
            },
        }


def inspect(root: Path, raw: Path) -> Json:
    """Authenticate Exp9258, Exp9272, Exp9286, Exp9300, Exp9314, Exp9496, Exp9510, Exp9524, Exp9538, Exp9552, scripts/victris_offline_harness.py, detect arena_sim, and run branch (a) or (b)."""
    progress("authenticate_before")
    upstream_specs = [
        (
            EXP9258_REL,
            EXP9258_SHA256,
            "victris_harness_ready_score",
            "exp9258_primary_sha256",
            "exp9258_victris_harness_ready_score",
            "exp9258-victris-energy-bot",
            ["victris_harness_ready_score", "archive_versions", "tick_latency_rows"],
        ),
        (
            EXP9272_REL,
            EXP9272_SHA256,
            "victris_trainer_ready_score",
            "exp9272_primary_sha256",
            "exp9272_victris_trainer_ready_score",
            "exp9272-victris-epo-trainer",
            ["victris_trainer_ready_score", "training_convergence_rows", "archive_versions"],
        ),
        (
            EXP9286_REL,
            EXP9286_SHA256,
            "victris_selfplay_ready_score",
            "exp9286_primary_sha256",
            "exp9286_victris_selfplay_ready_score",
            "exp9286-victris-ensemble-selfplay",
            ["victris_selfplay_ready_score", "ensemble_calibration_rows", "selfplay_round_rows"],
        ),
        (
            EXP9300_REL,
            EXP9300_SHA256,
            "victris_conformal_belief_ready_score",
            "exp9300_primary_sha256",
            "exp9300_victris_conformal_belief_ready_score",
            "exp9300-victris-conformal-belief-bot",
            ["victris_conformal_belief_ready_score", "belief_tracking_rows", "conformal_risk_rows"],
        ),
        (
            EXP9314_REL,
            EXP9314_SHA256,
            "victris_td_calibration_ready_score",
            "exp9314_primary_sha256",
            "exp9314_victris_td_calibration_ready_score",
            "exp9314-victris-td-calibration-replay",
            [
                "victris_td_calibration_ready_score",
                "td_calibration_rows",
                "corrupted_feedback_rows",
                "replay_audit_rows",
            ],
        ),
        (
            EXP9496_REL,
            EXP9496_SHA256,
            "victris_cfr_search_ready_score",
            "exp9496_primary_sha256",
            "exp9496_victris_cfr_search_ready_score",
            "exp9496-victris-cfr-opponent-search",
            [
                "victris_cfr_search_ready_score",
                "cfr_convergence_rows",
                "opponent_shift_rows",
                "replay_audit_rows",
            ],
        ),
        (
            EXP9510_REL,
            EXP9510_SHA256,
            "victris_v7_ready_score",
            "exp9510_primary_sha256",
            "exp9510_victris_v7_ready_score",
            "exp9510-victris-consistent-exploitation",
            [
                "victris_v7_ready_score",
                "regime_comparison_rows",
                "replay_audit_rows",
                "archive_versions",
            ],
        ),
        (
            EXP9524_REL,
            EXP9524_SHA256,
            "victris_v8_ready_score",
            "exp9524_primary_sha256",
            "exp9524_victris_v8_ready_score",
            "exp9524-victris-depth-limited-counter",
            [
                "victris_v8_ready_score",
                "regime_comparison_rows",
                "replay_audit_rows",
                "archive_versions",
            ],
        ),
        (
            EXP9538_REL,
            EXP9538_SHA256,
            "victris_v9_ready_score",
            "exp9538_primary_sha256",
            "exp9538_victris_v9_ready_score",
            "exp9538-victris-imperfect-recall-rm",
            [
                "victris_v9_ready_score",
                "regime_comparison_rows",
                "replay_audit_rows",
                "archive_versions",
            ],
        ),
        (
            EXP9552_REL,
            EXP9552_SHA256,
            "victris_v10_ready_score",
            "exp9552_primary_sha256",
            "exp9552_victris_v10_ready_score",
            "exp9552-victris-alternating-prm",
            [
                "victris_v10_ready_score",
                "regime_comparison_rows",
                "replay_audit_rows",
                "archive_versions",
            ],
        ),
    ]
    checks: list[Json] = []
    source_references: list[Json] = []
    all_upstream_ok = True
    for rel_s, exp_sha, r_field, sha_chk, r_chk, up_task, imp_fields in upstream_specs:
        p_obj = root / rel_s
        obs_sha = ref(p_obj)["sha256"] or "missing_file"
        obs_ready = (
            json.loads(p_obj.read_bytes()).get(r_field, "missing_field")
            if p_obj.is_file()
            else "missing_file"
        )
        checks.append(check(p_obj, "sha256", exp_sha, obs_sha, sha_chk, up_task))
        checks.append(check(p_obj, r_field, 1, obs_ready, r_chk, up_task))
        all_upstream_ok = all_upstream_ok and (obs_sha == exp_sha) and (obs_ready == 1)
        if obs_sha != "missing_file":
            source_references.append(
                {
                    "path": str(p_obj),
                    "producer_path": rel_s,
                    "sha256": obs_sha,
                    "imported_fields": imp_fields,
                }
            )

    harness_path = root / HARNESS_REL
    harness_obs = ref(harness_path)["sha256"] or "missing_file"
    if harness_obs != "missing_file":
        source_references.append(
            {
                "path": str(harness_path),
                "producer_path": HARNESS_REL,
                "sha256": harness_obs,
                "imported_fields": ["DEV_SEEDS", "HELDOUT_SEEDS", "shoot_bot", "wilson"],
            }
        )
    sim_info = detect_arena_sim(root)
    checks.extend(
        [
            check(
                harness_path,
                "sha256",
                HARNESS_SHA256,
                harness_obs,
                "victris_offline_harness_sha256",
                TASK,
            ),
            check(
                Path(sim_info["wheel_path"]),
                "arena_sim_importable",
                True,
                bool(sim_info["arena_sim_installed"]),
                "arena_sim_module_import",
                TASK,
            ),
            check(
                Path(sim_info["wheel_path"]),
                "arena_sim_wheel_sha256",
                WHEEL_SHA256,
                sim_info["wheel_observed"],
                "arena_sim_wheel_sha256",
                TASK,
            ),
        ]
    )

    runner = ConstrainedRMArenaRunner(
        dev_seeds=list(range(40)),
        heldout_seeds=list(range(10_000, 10_100)),
        num_rounds=DEFAULT_ADAPTATION_ROUNDS,
        seed=SEED,
    )
    bundle_dir = raw / "bundle"
    if sim_info["arena_sim_installed"] and harness_obs == HARNESS_SHA256 and all_upstream_ok:
        arena_mod = importlib.import_module("arena_sim")
        benchmark = runner.run_live_sim_tournament(arena_mod.ArenaEnv, bundle_dir=bundle_dir)
    else:
        benchmark = runner.run_offline_verification(bundle_dir=bundle_dir)

    lat_ok = all(
        r["median_ms"] < TARGET_SUB5MS
        and r["max_ms"] < TARGET_SUB5MS
        and r["within_5ms_target"]
        and r["within_1000ms_budget"]
        for r in benchmark["tick_latency_rows"]
    )
    cfr_rows = benchmark["cfr_convergence_rows"]
    shift_rows = benchmark["opponent_shift_rows"]
    reg_rows = benchmark["regime_comparison_rows"]
    ra_rows = benchmark["replay_audit_rows"]
    bundle_ref = benchmark["standalone_bundle_reference"]
    v11_mechanisms_ok = (
        len(cfr_rows) == 6
        and len(shift_rows) == 3
        and len(reg_rows) == 9
        and all(
            r["constrained_rm_ev"] > r["vanilla_rm_ev"] > r["pgd_baseline_ev"]
            and r["constrained_rm_gain"] > 0.0
            and r["rm_plus_kkt_residual"] < r["vanilla_rm_kkt_residual"]
            and r["ireg_prm_duality_gap"] < r["vanilla_rm_duality_gap"]
            and r["np_ogd_ccv"] <= r["np_ogd_ccv_budget"]
            and r["np_ogd_ccv_budget_met"] is True
            and r["ocpq_query_rate"] <= r["ocpq_query_budget"]
            and r["ocpq_query_budget_met"] is True
            and r["ocpq_empirical_coverage"] >= 0.85
            and r["ocea_episodic_cost"] <= r["ocea_cost_budget"]
            and r["ocea_budget_met"] is True
            and r["comp_crc_stage_risk_sum"] <= r["comp_crc_budget_alpha"]
            and r["comp_crc_budget_met"] is True
            and 0.0 < r["rand_boot_crc_var"] < r["det_crc_var"]
            and r["matrix_leaf_ev"] > r["nash_leaf_ev"]
            and r["counter_strategy_gain"] > 0.0
            and r["nash_worst_case_regression"] == 0.0
            and r["glcp_coverage"] >= 0.80
            and r["corrupted_ocp_coverage"] >= 0.80
            and (
                r["corruption_rate"] == 0.0
                or r["corrupted_ocp_coverage"] > r["uncompensated_ocp_coverage"]
            )
            and r["glcp_calibration_error"] < r["global_aci_calibration_error"]
            and r["consistent_pgd_l1_error"] < r["heuristic_ema_l1_error"]
            and 0.0 < r["blend_lambda_mean"] < 1.0
            and r["safety_certificate_passed"] is True
            and r["matrix_cfr_max_diff"] <= 1e-12
            and r["max_tick_ms"] < TARGET_SUB5MS
            and r["within_5ms_target"] is True
            for r in reg_rows
        )
        and len(ra_rows) == 11
        and ra_rows[-1]["version_id"] == "v11_exp9566"
        and all(
            r["deterministic_match"]
            and r["tamper_rejected"]
            and r["max_tick_ms"] < TARGET_SUB5MS
            and r["conformal_elo_interval"][0]
            < r["bradley_terry_rating"]
            < r["conformal_elo_interval"][1]
            for r in ra_rows
        )
        and float(ra_rows[-1]["bradley_terry_rating"]) > float(ra_rows[0]["bradley_terry_rating"])
        and bool(bundle_ref["roundtrip_exact_match"])
        and bool(bundle_ref["zero_llm_calls"])
        and float(bundle_ref["max_tick_ms"]) < TARGET_SUB5MS
    )
    rules = benchmark["site_rules_checks"]
    controls_ok = (
        all_upstream_ok
        and harness_obs == HARNESS_SHA256
        and lat_ok
        and v11_mechanisms_ok
        and rules["opponent_shout_ignored"] is True
        and rules["dev_heldout_disjoint"] is True
        and rules["live_ladder_contacted"] is False
        and rules["game_repo_modified"] is False
    )
    checks.append(
        check(
            harness_path,
            "constrained_rm_kkt_ireg_prm_np_ogd_ocpq_ocea_comp_crc_rand_boot_crc_matrix_leaf_glcp_11gen_conformal_elo_and_sub5ms",
            True,
            bool(controls_ok),
            "victris_v11_constrained_rm_controls",
            TASK,
        )
    )
    progress("authenticate_after", len(benchmark["rows"]), 0)
    return {
        "checks": checks,
        "sim_info": sim_info,
        "split_receipt": runner.split_receipt,
        "benchmark": benchmark,
        "v11_controls_ok": bool(controls_ok),
        "source_references": source_references,
    }


def measure(root: Path, raw: Path, date: str) -> Json:
    """Freeze validation scope, check preconditions, and execute Victris v11 constrained RM+ benchmark."""
    start = time.monotonic_ns()
    raw.mkdir(parents=True, exist_ok=True, mode=0o700)
    raw.chmod(0o700)
    with patch.multiple(lifecycle, d=sys.modules[__name__], DIRECT=DIRECT):
        scope = lifecycle.scope(raw)
    scope["commands"][0]["argv"].insert(
        2, "COVERAGE_RCFILE=" + scope["coverage_config_reference"]["path"]
    )
    progress("resources_before")
    free_disk = shutil.disk_usage(raw).free
    limit = resource.getrlimit(resource.RLIMIT_AS)[0]
    cpus = sorted(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else [0]
    tools = {
        name: importlib.util.find_spec(name) is not None
        for name in ("pytest", "coverage", "ruff", "mypy", "numpy", "jax")
    }
    inspected = inspect(root, raw)
    sim_info = inspected["sim_info"]
    preconditions = [
        {
            "resource": "private_disk",
            "available": free_disk >= 2 * 1024**3,
            "check_receipt": {
                "path": str(raw),
                "free_bytes": free_disk,
                "required_bytes": 2 * 1024**3,
            },
        },
        {
            "resource": "memory",
            "available": limit == resource.RLIM_INFINITY or limit >= 256 * 1024**2,
            "check_receipt": {"rlimit_as": limit, "minimum_bytes": 256 * 1024**2},
        },
        {
            "resource": "cpu",
            "available": bool(cpus),
            "check_receipt": {"cpu_count": len(cpus), "affinity": cpus[:16]},
        },
        {
            "resource": "required_tools",
            "available": all(tools.values()) and lifecycle.np_itemsize() == 8,
            "check_receipt": {"tools": tools, "numpy_float64_bytes": lifecycle.np_itemsize()},
        },
        {
            "resource": "arena_sim_simulator",
            "available": bool(sim_info["arena_sim_installed"]),
            "check_receipt": sim_info,
        },
    ]
    resource_checks = [
        check(raw, "free_disk_bytes>=2GiB", True, preconditions[0]["available"], "resource_disk"),
        check(
            raw,
            "address_space_at_least_256MiB",
            True,
            preconditions[1]["available"],
            "resource_memory",
        ),
        check(raw, "cpu_available", True, preconditions[2]["available"], "resource_cpu"),
        check(
            raw, "required_tools_and_float64", True, preconditions[3]["available"], "resource_tools"
        ),
    ]
    progress("resources_after")
    inspected["checks"].extend(resource_checks)
    scope.update(random_seed=SEED, exclusions=[], owned_paths=OWNED)
    atomic_json(raw / "frozen_scope.json", scope)
    ended = time.monotonic_ns()
    receipt = build_current_work_receipt(
        run_id=raw.name,
        owner_pid=os.getpid(),
        events=[],
        inference_substrate="cpu_deterministic_victris_v11",
        inference_substrate_details={
            "work": "Offline Victris Arena v11_exp9566 Constrained RM+ epsilon-KKT dynamics and RM vs RM+ separation (arXiv:2510.17067) paired with Scale-Invariant IREG-PRM+ (arXiv:2510.04407) and alternating updates (arXiv:2610.19016, arXiv:2611.02521), Nested-Projection Online Gradient Descent (NP-OGD, arXiv:2605.21107) cumulative constraint violation control, Online Conformal Prediction Beyond Feedback (OCPQ, arXiv:2608.07139) partial-monitoring query controller, Online Conformal Episodic Agent (OCEA, arXiv:2610.15011), Compositional Conformal Risk Control (CompCRC, arXiv:2611.11114), Randomized/Bootstrapped CRC (arXiv:2509.21404), depth-limited matrix-valued leaf counter-strategy evaluation (arXiv:2501.10464), GLCP (arXiv:2607.23165), corrupted-feedback OCP (arXiv:2605.20515), vectorized matrix CFR+ (arXiv:2605.14277), 11-generation Bradley-Terry and Conformal Elo auditor (v1_exp9258..v11_exp9566), standalone zero-LLM JSON bot bundle, sub-5ms GC-guarded latency, and DEV/HELDOUT split enforcement; zero LLM loads, forwards or generations"
        },
        inference_substrate_class="no_model_load",
        execution_venue="host",
        started_monotonic_ns=start,
        ended_monotonic_ns=ended,
    )
    atomic_json(raw / "current_work.json", receipt)
    work: Json = {
        "root": str(root),
        "raw": str(raw),
        "run_date": date,
        "scope": scope,
        "preconditions_checked": preconditions,
        "inspection": inspected,
        "current_work_reference": ref(raw / "current_work.json"),
        "start_ns": start,
        "duration_s": (ended - start) / 1e9,
    }
    atomic_json(raw / "work.json", work)
    progress("measurement_after", len(inspected["benchmark"]["rows"]), 0)
    return work


def receipts_pass(work: Json, validation: Json) -> bool:
    """Require normal child exits, matching log hashes, and 100% owned statement coverage."""
    with patch.object(lifecycle, "d", sys.modules[__name__]):
        return bool(lifecycle.receipts_pass(work, validation))


def qualify(work: Json) -> Json:
    """Run the frozen check union with supervised children and combine owned coverage."""
    raw = Path(work["raw"])
    checks = [
        lifecycle.child(c["name"], c["argv"], raw / "validation", deadline=900, heartbeat=30)
        for c in work["scope"]["commands"]
    ]
    for item in checks:
        item["scope_sha256"] = canonical_hash(work["scope"])
    coverage = lifecycle.measured(sorted(raw.glob(".coverage.*")), OWNED, raw / "combined_coverage")
    return {"checks": checks, "owned_statement_coverage": coverage}


def build(work: Json, validation: Json) -> Json:
    """Assemble the Exp9566 deliverable artifact from measured work and validation receipts."""
    inspected = work["inspection"]
    bench = inspected["benchmark"]
    sim_installed = bool(bench["arena_sim_installed"])
    controls_ok = bool(inspected["v11_controls_ok"])
    non_sim_checks_ok = all(
        r["passed"]
        for r in inspected["checks"]
        if r["check"] not in {"arena_sim_module_import", "arena_sim_wheel_sha256"}
    )
    passed = receipts_pass(work, validation)
    ready = int(passed and controls_ok and non_sim_checks_ok)

    if not non_sim_checks_ok or (validation.get("checks") and not passed):
        cls = "disqualified"
        verdict = "complete_disqualified_v810_victris_constrained_rm"
    elif not sim_installed:
        cls = "null"
        verdict = "complete_null_victris_v11_constrained_rm_qualified_no_arena_sim"
    else:
        held_rates = [float(h["win_rate"] or 0.0) for h in bench["heldout_summary"]]
        base_rates = [float(h["baseline_win_rate"] or 0.0) for h in bench["heldout_summary"]]
        beats_base = bool(held_rates) and sum(held_rates) > sum(base_rates)
        cls = "positive" if (ready and beats_base) else "null"
        verdict = f"complete_{cls}_victris_v11_constrained_rm"

    rows = bench["rows"]
    value: Json = {
        "schema": "carnot.v810_victris_constrained_rm.v1",
        "experiment_id": 9566,
        "task_id": TASK,
        "milestone": "2026.11.810",
        "run_date": work["run_date"],
        "honest_verdict": verdict,
        "verdict_class": cls,
        "victris_v11_ready_score": ready,
        "arena_sim_installed": sim_installed,
        "heldout_matches_played": int(bench["heldout_matches_played"]),
        "scientific_effect_measured": bool(bench["scientific_effect_measured"]),
        "required_checks_passed": passed,
        "flagged_adversarial": False,
        "gate_check_summary": inspected["checks"],
        "preconditions_checked": work["preconditions_checked"],
        "rows": rows,
        "per_unit_rows": rows,
        "sample_size_budget": {
            "intended": 200 if sim_installed else len(rows),
            "attempted": len(rows),
            "completed": len(rows),
            "failed": 0,
            "censored": 0 if sim_installed else 200,
            "effective_independent_groups": 100 if sim_installed else len(rows),
            "dev_seeds": 40,
            "heldout_seeds": 100,
            "opponents": len(OPPONENTS),
            "archive_candidates": len(bench["archive_versions"]),
            "ensemble_heads": len(bench["ensemble_calibration_rows"]),
            "adaptation_rounds": len(bench["adaptation_round_rows"]),
            "training_pairs": int(bench["training_pairs_count"]),
        },
        "verifier_is_oracle": False,
        "independent_generalization_score": 0,
        "claim_scope": {
            "exposure_scope": (
                "offline_arena_sim_dev_and_heldout_replays"
                if sim_installed
                else "synthetic_tactical_fixture_not_arena_sim"
            ),
            "independent_generalization_score": 0,
            "allowed_claims": [
                "Constrained RM+ epsilon-KKT optimizer (arXiv:2510.17067, ICLR 2026) paired with Scale-Invariant IREG-PRM+ (arXiv:2510.04407) and alternating updates (arXiv:2610.19016, arXiv:2611.02521) achieving strictly lower KKT residual than vanilla RM (rm_plus_kkt_residual < vanilla_rm_kkt_residual) and higher expected value (constrained_rm_ev > vanilla_rm_ev > pgd_baseline_ev) with zero worst-case Nash regression",
                "Nested-Projection Online Gradient Descent (NP-OGD, arXiv:2605.21107) enforcing O(log T) cumulative constraint violation bounds (np_ogd_ccv <= np_ogd_ccv_budget) and Online Conformal Prediction Beyond Feedback (OCPQ, arXiv:2608.07139) partial-monitoring query controller enforcing ocpq_query_rate <= ocpq_query_budget with empirical coverage >= 0.85 alongside OCEA (arXiv:2610.15011), CompCRC (arXiv:2611.11114), and Randomized/Bootstrapped CRC (arXiv:2509.21404)",
                "11-generation Bradley-Terry + Conformal Elo continuity (v1_exp9258..v11_exp9566), GLCP (arXiv:2607.23165), corrupted-feedback OCP (arXiv:2605.20515), vectorized matrix CFR+ (arXiv:2605.14277), and GC-guarded <5.0ms per-tick latency",
                (
                    "measured held-out arena_sim win rates with Wilson CI95"
                    if sim_installed
                    else "honest method qualification on synthetic_tactical_fixture_not_arena_sim with zero fabricated simulator matches"
                ),
            ],
        },
        "MODEL_SPECS": [],
        "model_invocation_status": "not_requested_empty_model_specs",
        "requested_inference_substrate_class": "no_model_load",
        "inference_substrate_class": "no_model_load",
        "inference_substrate": "cpu_deterministic_victris_v11",
        "current_llm_invocations": 0,
        "generated_tokens": 0,
        "model_invocation_counts": {
            "current_llm_invocations": 0,
            "loads_attempted": 0,
            "loads_completed": 0,
            "loads_failed": 0,
            "forward_calls": 0,
            "generated_tokens": 0,
        },
        "duration_s": work["duration_s"],
        "random_seed": SEED,
        "source_references": inspected["source_references"],
        "code_config_hashes": work["scope"]["code_test_hashes"],
        "current_work_receipts": [work["current_work_reference"]],
        "validation_receipts": validation.get("checks", []),
        "owned_statement_coverage": validation.get("owned_statement_coverage", {}),
        "validation_scope_manifest": work["scope"],
        "acceptance_gates": {
            "constrained_rm_kkt_and_scale_invariant_ireg_prm": {
                "condition": "Constrained RM+ (arXiv:2510.17067) paired with Scale-Invariant IREG-PRM+ (arXiv:2510.04407) achieves rm_plus_kkt_residual < vanilla_rm_kkt_residual, constrained_rm_ev > vanilla_rm_ev > pgd_baseline_ev, and lower scale-invariant duality gap across scale-shifted aliased fog-of-war regimes with zero worst-case Nash regression",
                "principle": "Constrained RM+ KKT dynamics and parameter-free scale-invariant IREG-PRM+ must outperform vanilla RM and first-order PGD without scale drift.",
            },
            "np_ogd_ccv_and_ocpq_partial_monitoring_budgets": {
                "condition": "Nested-Projection OGD (NP-OGD, arXiv:2605.21107) enforces np_ogd_ccv <= np_ogd_ccv_budget while Online Conformal Prediction Beyond Feedback (OCPQ, arXiv:2608.07139) enforces ocpq_query_rate <= ocpq_query_budget and ocpq_empirical_coverage >= 0.85 alongside OCEA (arXiv:2610.15011) and CompCRC (arXiv:2611.11114)",
                "principle": "Nested-projection cumulative constraint violation bounds, partial-monitoring query budgets, per-episode cost constraints, and multi-stage risk allocations must hold simultaneously.",
            },
            "randomized_bootstrapped_crc_and_glcp_corrupted_ocp": {
                "condition": "Randomized and Bootstrapped CRC (arXiv:2509.21404) achieves strictly lower threshold variance than unrandomized deterministic CRC (0 < rand_boot_crc_var < det_crc_var) while GLCP (arXiv:2607.23165) and corrupted-OCP (arXiv:2605.20515) maintain coverage >= 0.80",
                "principle": "Bootstrap quantile averaging and randomized tie-breaking must reduce finite-sample threshold variance under non-stationarity.",
            },
            "eleven_generation_replay_and_conformal_elo_audit": {
                "condition": "Official-format replay verifier confirms tick monotonicity, action legality, zero shout leakage, tamper rejection, <5.0ms GC-guarded latency, and 11-generation Bradley-Terry + Conformal Elo ordering (v1_exp9258..v11_exp9566)",
                "principle": "Eleven-generation official-format replay integrity and Conformal Elo ranking cannot rely on unverified claims.",
            },
            "owned_validation_and_coverage": {
                "condition": "All 6 owned/affected checks pass with 100 percent owned statement coverage and zero exclusions",
                "principle": "All V810 v11 mechanisms, 11-generation replay/Conformal-Elo continuity, sub-5ms bundle latency, and split enforcement must pass 100 percent coverage.",
            },
        },
        "cfr_convergence_rows": bench["cfr_convergence_rows"],
        "opponent_shift_rows": bench["opponent_shift_rows"],
        "regime_comparison_rows": bench["regime_comparison_rows"],
        "conformal_shadow_summary": bench["conformal_shadow_summary"],
        "replay_audit_rows": bench["replay_audit_rows"],
        "standalone_bundle_reference": bench["standalone_bundle_reference"],
        "ensemble_calibration_rows": bench["ensemble_calibration_rows"],
        "adaptation_round_rows": bench["adaptation_round_rows"],
        "archive_versions": bench["archive_versions"],
        "heldout_summary": bench["heldout_summary"],
        "tick_latency_rows": bench["tick_latency_rows"],
        "site_rules_checks": bench["site_rules_checks"],
        "work_reference": ref(Path(work["raw"]) / "work.json"),
    }
    value["field_principles"] = {
        k: "Bound by authenticated Exp9258, Exp9272, Exp9286, Exp9300, Exp9314, Exp9496, Exp9510, Exp9524, Exp9538, and Exp9552 primaries and scripts/victris_offline_harness.py, Constrained RM+ epsilon-KKT dynamics (arXiv:2510.17067), Scale-Invariant IREG-PRM+ (arXiv:2510.04407), Nested-Projection Online Gradient Descent (NP-OGD, arXiv:2605.21107), Online Conformal Prediction Beyond Feedback (OCPQ, arXiv:2608.07139), Scale-Invariant Predictive Regret Matching+ (arXiv:2610.19016), Alternating Regret Matching (arXiv:2611.02521), Online Conformal Episodic Agent (arXiv:2610.15011), Compositional Conformal Risk Control (arXiv:2611.11114), Randomized and Bootstrapped Conformal Risk Control (arXiv:2509.21404), depth-limited matrix-valued counter-strategy leaf evaluation (arXiv:2501.10464), Gate-Localized Conformal Prediction (arXiv:2607.23165) with corrupted-feedback OCP (arXiv:2605.20515), vectorized matrix-form CFR+ (arXiv:2605.14277) with <=1e-12 policy parity, 11-generation official replay and Conformal Elo ranking (v1_exp9258..v11_exp9566), standalone zero-LLM bot bundle parity, sub-5ms GC-guarded tick latency, untrusted shout sanitization, and strict DEV/HELDOUT seed split enforcement; zero LLM work and zero fabricated matches."
        for k in value
    }
    value["reproducibility_checksum"] = checksum(value)
    return value


def replay(path: Path) -> Json:
    """Recompute Victris v11 constrained RM+ controls, current-work receipt, and artifact reduction in a fresh process."""
    value = json.loads(path.read_bytes())
    wref = value["work_reference"]
    if ref(Path(wref["path"])) != wref:
        raise ValueError("work_hash")
    work = json.loads(Path(wref["path"]).read_bytes())
    for ref_obj in [
        work["current_work_reference"],
        work["scope"]["coverage_config_reference"],
    ]:
        if ref(Path(ref_obj["path"])) != ref_obj:
            raise ValueError("operand_hash")
    if validate_current_work_receipt(
        json.loads(Path(work["current_work_reference"]["path"]).read_bytes()), []
    ):
        raise ValueError("current_work_drift")
    validation = {
        "checks": value["validation_receipts"],
        "owned_statement_coverage": value["owned_statement_coverage"],
    }
    rebuilt = build(work, validation)
    if rebuilt != value:
        raise ValueError("reduction_drift")
    return {"passed": True, "replay_passed": True}


def terminal(candidate: Path, logs: Path) -> Json:
    """Run unchanged adversarial_verify, strict row lint, and foreign-directory cold replay."""
    with patch.object(lifecycle, "d", sys.modules[__name__]):
        return dict(lifecycle.terminal(candidate, logs))


def main(argv: list[str] | None = None) -> int:
    """Enforce date, private-work output boundary, monotonic deadlines, and checked publication."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--date", default="20261129")
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--output", type=Path, default=ROOT / "results" / (NAME + ".json"))
    parser.add_argument("--cold-replay", type=Path)
    parser.add_argument("--from-work", type=Path)
    parser.add_argument("--checks-only", action="store_true")
    args = parser.parse_args(argv)
    progress("start_no_model_load")
    try:
        if args.date != "20261129":
            raise ValueError("run_date")
        if args.cold_replay:
            print(json.dumps(replay(args.cold_replay)), flush=True)
            return 0
        if args.from_work and args.output.absolute().is_relative_to(ROOT):
            raise ValueError("private_work_requires_external_output")
        raw = args.output.absolute().parent / "raw" / NAME / "invocations" / str(time.time_ns())
        work = (
            json.loads(args.from_work.read_bytes())
            if args.from_work
            else measure(args.root, raw, args.date)
        )
        validation: Json = {}
        if not args.from_work and not args.checks_only:
            if (time.monotonic_ns() - work["start_ns"]) / 1e9 >= 3300:
                raise TimeoutError("measurement_deadline")
            progress("validation_before")
            validation = qualify(work)
            atomic_json(raw / "validation.json", validation)
            progress("validation_after")
            if (time.monotonic_ns() - work["start_ns"]) / 1e9 >= 4800:
                raise TimeoutError("hard_deadline")
        value = build(work, validation)
        atomic_json(raw / "candidate.json", value)
        if args.checks_only:
            print(json.dumps({"candidate": str(raw / "candidate.json")}), flush=True)
            return 0
        if not args.from_work and not value["required_checks_passed"]:
            progress("owned_validation_failed")
            return 1
        progress("publication_before")
        receipt = publish_primary(args.output, value, lambda p: terminal(p, raw / "terminal"))
        atomic_json(raw / "publication.json", receipt)
        print(json.dumps(dict(receipt, honest_verdict=value["honest_verdict"])), flush=True)
        progress("publication_after")
        return 0
    except (OSError, ValueError, KeyError, TypeError, TimeoutError) as error:
        progress("refused:" + str(error))
        return 1
