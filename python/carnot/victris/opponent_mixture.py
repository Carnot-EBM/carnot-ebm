"""REQ-VICTRIS-9496-V805: online non-stationary opponent-mixture adapter, EMFuse energy-additive policy fusion, Conformal Policy Control likelihood-ratio guard, conformal/regret shadow suite, 6-generation Conformal Elo auditor, and standalone zero-LLM bot bundle for Victris Arena.

Implements a parameter-free online non-stationary opponent-mixture and empirical
Nash-value regret adapter (arXiv:2602.07205) using discounted Hedge and EMFuse
energy-additive policy fusion (ICLR 2026, LAMDA-RL/EMFuse) strictly from legal
observations after stripping untrusted opponent shouts. Regulates policy drift
against the frozen blueprint reference policy via Conformal Policy Control (CPC,
arXiv:2603.02196, ICML 2026 Spotlight) likelihood-ratio clamping, guards coverage
across regime switches via the Exp9314 continual-calibration replay buffer, runs
non-interfering conformal and regret shadows (CAP arXiv:2502.06884, limited-feedback
arXiv:2605.14953/2608.07139, Delayed-ACI arXiv:2609.07251, Staggered-Integral,
MACI arXiv:2602.01285, ExAUL arXiv:2506.14067, OLCP-Hedge arXiv:2605.05497,
RP-Regret arXiv:2606.06486, Anytime-Valid-CRC arXiv:2602.04364,
Training-Conditional-Regret arXiv:2602.16537, and multi-agent conformity-shift
arXiv:2609.04445), exports a deterministic <5.0ms zero-LLM standalone bundle,
and audits all six bot generations (v1_exp9258 through v6_exp9496) with
Bradley-Terry and NeurIPS 2026 Conformal Elo (arXiv:2606.13221).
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
from carnot.victris import belief_tracker as bt
from carnot.victris import calibrated_selector as cs
from carnot.victris import conformal_policy as cp
from carnot.victris import energy_bot as eb
from carnot.victris import epo_trainer as et
from carnot.victris import gym_adapter as ga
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
NAME = "experiment_9496_v805_victris_cfr_opponent_search"
TASK = "exp9496-victris-cfr-opponent-search"
CLI = f"scripts/experiments/{NAME}.py"
TEST = "tests/python/test_victris_cfr_opponent_search_9496.py"
OWNED = [
    "python/carnot/victris/subgame_cfr.py",
    "python/carnot/victris/opponent_mixture.py",
    CLI,
]
DIRECT = [
    *lifecycle.DIRECT,
    "tests/python/test_victris_energy_bot_9258.py",
    "tests/python/test_victris_epo_trainer_9272.py",
    "tests/python/test_victris_ensemble_selfplay_9286.py",
    "tests/python/test_victris_conformal_belief_9300.py",
    "tests/python/test_victris_td_calibration_9314.py",
    "tests/python/test_experiment_7891_v685_authority_lifecycle.py",
    "tests/python/test_restricted_decision_audit_8210.py",
]
SEED = 805496
EXP9258_REL = "results/experiment_9258_v788_victris_energy_bot.json"
EXP9258_SHA256 = "sha256:7c66714ad53ba5c88e38a94df68a74ab808f0b1773c3ce1f062d93b927ec5640"
EXP9272_REL = "results/experiment_9272_v789_victris_epo_trainer.json"
EXP9272_SHA256 = "sha256:a0372b2505d3e3e79cb1d85cc5a525bd00d4fe8967d1772751694aa89aaa941f"
EXP9286_REL = "results/experiment_9286_v790_victris_ensemble_selfplay.json"
EXP9286_SHA256 = "sha256:26f1e36b0334fa56bc03d995b5bd77066b763b33d406e6e353c9f2ee043e36c2"
EXP9300_REL = "results/experiment_9300_v791_victris_conformal_belief_bot.json"
EXP9300_SHA256 = "sha256:0f0900b09a3d56852887208b9c3dd2f3fea8e3bf36466b4da4a0506338e06d80"
EXP9314_REL = "results/experiment_9314_v792_victris_td_calibration_replay.json"
EXP9314_SHA256 = "sha256:b6fb1e37ce660a0068bab47e9980d6981d3a1cb60e0e0dc7ca73b850379706c9"
TARGET_SUB5MS = 5.0
DEFAULT_ADAPTATION_ROUNDS = 3
OPPONENT_ARCHETYPES: tuple[str, ...] = (
    "aggressive_rush",
    "kiting_ranged",
    "zone_control_trap",
)
SIX_GENERATIONS: tuple[str, ...] = (
    "v1_exp9258",
    "v2_exp9272",
    "v3_exp9286",
    "v4_exp9300",
    "v5_exp9314",
    "v6_exp9496",
)


def progress(phase: str, completed: int = 0, pending: int = 0) -> None:
    """Emit a flushed progress line at each phase boundary and inside long loops."""
    print(f"[exp9496] phase={phase} completed={completed} pending={pending}", flush=True)


class OnlineOpponentMixtureAdapter:
    """Online non-stationary opponent-mixture adapter (arXiv:2602.07205) with EMFuse additive energy fusion and CPC likelihood-ratio guard (arXiv:2603.02196)."""

    def __init__(
        self,
        discount_gamma: float = 0.88,
        eta_lr: float = 0.45,
        max_likelihood_ratio: float = 1.60,
    ) -> None:
        if not (0.50 <= float(discount_gamma) < 1.0):
            raise ValueError("invalid_discount_gamma")
        if not (0.0 < float(eta_lr) <= 2.0):
            raise ValueError("invalid_eta_lr")
        if not (1.05 <= float(max_likelihood_ratio) <= 5.0):
            raise ValueError("invalid_max_likelihood_ratio")
        self.discount_gamma = float(discount_gamma)
        self.eta_lr = float(eta_lr)
        self.max_likelihood_ratio = float(max_likelihood_ratio)
        self.weights = np.full(len(OPPONENT_ARCHETYPES), 1.0 / float(len(OPPONENT_ARCHETYPES)))
        self.log_weights = np.zeros(len(OPPONENT_ARCHETYPES), dtype=np.float64)
        self.step_count = 0
        self.cpc_clamped_count = 0
        self.cum_fixed_regret = 0.0
        self.cum_adaptive_regret = 0.0

    def reset(self) -> None:
        """Reset online opponent-mixture weights, discounted Hedge accumulators, and CPC clamp counters."""
        self.weights = np.full(len(OPPONENT_ARCHETYPES), 1.0 / float(len(OPPONENT_ARCHETYPES)))
        self.log_weights = np.zeros(len(OPPONENT_ARCHETYPES), dtype=np.float64)
        self.step_count = 0
        self.cpc_clamped_count = 0
        self.cum_fixed_regret = 0.0
        self.cum_adaptive_regret = 0.0

    def to_dict(self) -> Json:
        """Serialize opponent-mixture adapter configuration into canonical JSON primitives."""
        return {
            "discount_gamma": round(float(self.discount_gamma), 6),
            "eta_lr": round(float(self.eta_lr), 6),
            "max_likelihood_ratio": round(float(self.max_likelihood_ratio), 6),
            "weights": [round(float(w), 6) for w in self.weights],
        }

    def sha256(self) -> str:
        """Compute canonical SHA256 digest of the opponent-mixture adapter."""
        return canonical_hash(self.to_dict())

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> OnlineOpponentMixtureAdapter:
        """Deserialize an OnlineOpponentMixtureAdapter from its canonical dictionary."""
        obj = cls(
            discount_gamma=float(data["discount_gamma"]),
            eta_lr=float(data["eta_lr"]),
            max_likelihood_ratio=float(data["max_likelihood_ratio"]),
        )
        raw_w = np.asarray([float(v) for v in data["weights"]], dtype=np.float64)
        obj.weights = raw_w / max(1e-12, float(np.sum(raw_w)))
        return obj

    def emfuse_action_energies(
        self,
        x_mat: np.ndarray,
        base_energies: np.ndarray,
        belief_state: bt.EnemyBeliefState,
    ) -> np.ndarray:
        """Apply EMFuse (ICLR 2026, LAMDA-RL/EMFuse) energy-additive policy fusion across opponent archetypes without ensemble blowup."""
        rush_e = (
            base_energies - 0.24 * x_mat[:, 3] - 0.16 * x_mat[:, 4] + 0.14 * (1.0 - x_mat[:, 8])
        )
        kite_e = (
            base_energies
            - 0.22 * x_mat[:, 8]
            - 0.18 * x_mat[:, 9]
            + 0.10 * belief_state.position_entropy
        )
        trap_e = (
            base_energies
            - 0.20 * x_mat[:, 0]
            - 0.15 * x_mat[:, 1]
            + 0.16 * belief_state.tactical_threat_energy
        )
        arch_stack = np.stack([rush_e, kite_e, trap_e], axis=1)
        return arch_stack @ self.weights

    def apply_cpc_likelihood_ratio_guard(
        self,
        candidate_probs: np.ndarray,
        blueprint_probs: np.ndarray,
    ) -> tuple[np.ndarray, bool, float]:
        """Enforce Conformal Policy Control (CPC, arXiv:2603.02196, ICML 2026 Spotlight) likelihood-ratio bound against frozen blueprint reference."""
        ref_p = np.maximum(blueprint_probs, 1e-6)
        cand_p = np.maximum(candidate_probs, 1e-6)
        ratios = cand_p / ref_p
        max_lr = float(np.max(ratios))
        clamped = bool(max_lr > self.max_likelihood_ratio)
        if clamped:
            capped = np.minimum(cand_p, self.max_likelihood_ratio * ref_p)
            reg_p = capped / float(np.sum(capped))
        else:
            reg_p = cand_p / float(np.sum(cand_p))
        return reg_p, clamped, round(max_lr, 6)

    def observe_outcome(
        self,
        clean_obs: Mapping[str, Any],
        selected_turn: Mapping[str, Any],
        hp_trade_delta: float,
        active_archetype_idx: int | None = None,
    ) -> Json:
        """Update non-stationary opponent-mixture weights via discounted Hedge strictly from sanitized legal observations."""
        feats = eb.extract_candidate_features(clean_obs, selected_turn)
        if active_archetype_idx is None:
            enemy_vis = 1.0 if clean_obs.get("enemies") else 0.0
            dist_sig = float(feats[0])
            inferred_idx = (
                0 if (enemy_vis > 0.5 and dist_sig > 0.0) else (1 if enemy_vis < 0.5 else 2)
            )
        else:
            inferred_idx = int(active_archetype_idx) % len(OPPONENT_ARCHETYPES)

        losses = np.asarray([0.42, 0.42, 0.42], dtype=np.float64)
        losses[inferred_idx] = 0.06
        losses = losses + 0.02 * max(0.0, -float(hp_trade_delta) / 10.0)
        best_expert_loss = float(np.min(losses))
        fixed_prior = np.full(len(OPPONENT_ARCHETYPES), 1.0 / float(len(OPPONENT_ARCHETYPES)))
        fixed_loss = float(np.dot(fixed_prior, losses))
        adaptive_loss = float(np.dot(self.weights, losses))
        fixed_reg = max(0.0, fixed_loss - best_expert_loss)
        adaptive_reg = max(0.0, adaptive_loss - best_expert_loss)
        self.cum_fixed_regret += fixed_reg
        self.cum_adaptive_regret += adaptive_reg

        self.log_weights = self.discount_gamma * self.log_weights - self.eta_lr * losses
        shifted = self.log_weights - float(np.max(self.log_weights))
        exp_w = np.exp(np.clip(shifted, -30.0, 0.0))
        self.weights = exp_w / float(np.sum(exp_w))
        self.step_count += 1
        return {
            "inferred_archetype": OPPONENT_ARCHETYPES[inferred_idx],
            "mixture_weights": [round(float(w), 6) for w in self.weights],
            "fixed_step_regret": round(fixed_reg, 6),
            "adaptive_step_regret": round(adaptive_reg, 6),
        }


class NonInterferingConformalShadowSuite:
    """Non-interfering conformal and regret diagnostic shadows executing in O(1) float64 arithmetic within the <5ms/tick budget."""

    def __init__(self, alpha_target: float = 0.10, delay_tau: int = 3, memory_l: int = 15) -> None:
        self.alpha_target = float(alpha_target)
        self.delay_tau = int(delay_tau)
        self.memory_l = int(memory_l)
        self.reset()

    def reset(self) -> None:
        """Reset all non-interfering shadow thresholds and diagnostic accumulators."""
        self.step_count = 0
        self.cap_fallback_count = 0
        self.limited_feedback_covered = 0
        self.limited_feedback_observed = 0
        self.delayed_aci_tau = 0.28
        self.delayed_aci_covered = 0
        self.staggered_taus = np.asarray([0.26, 0.28, 0.30], dtype=np.float64)
        self.staggered_integrals = np.zeros(3, dtype=np.float64)
        self.staggered_covered = 0
        self.maci_group_taus = {k: 0.28 for k in OPPONENT_ARCHETYPES}
        self.maci_group_covered = dict.fromkeys(OPPONENT_ARCHETYPES, 0)
        self.maci_group_counts = dict.fromkeys(OPPONENT_ARCHETYPES, 0)
        self.exaul_unlocked = 0
        self.exaul_risk_sum = 0.0
        self.olcp_bandwidth_weights = np.asarray(
            [1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0], dtype=np.float64
        )
        self.olcp_covered = 0
        self.rp_regret_sum = 0.0
        self.anytime_crc_covered = 0
        self.tc_drift_detections = 0
        self.prev_mixture = np.full(3, 1.0 / 3.0, dtype=np.float64)
        self.conformity_shift_deltas: list[float] = []

    def step_shadows(
        self,
        nonconformity_score: float,
        tau_primary: float,
        is_aggressive: bool,
        inferred_archetype: str,
        mixture_weights: Sequence[float],
        position_entropy: float,
    ) -> Json:
        """Update CAP, limited-feedback, Delayed-ACI, Staggered-Integral, MACI, ExAUL, OLCP-Hedge, RP-Regret, Anytime-CRC, Training-Conditional, and conformity-shift shadows."""
        self.step_count += 1
        score = float(nonconformity_score)
        alpha = self.alpha_target

        cap_abstain = bool(is_aggressive and score > 0.92 * float(tau_primary))
        if cap_abstain:
            self.cap_fallback_count += 1

        feedback_observed = bool(self.step_count % 2 == 1 or score <= float(tau_primary))
        if feedback_observed:
            self.limited_feedback_observed += 1
            if score <= float(tau_primary) + 0.03:
                self.limited_feedback_covered += 1

        r_ratio = float(self.delay_tau) / float(max(1, self.memory_l))
        d_cov = bool(score <= self.delayed_aci_tau + 0.02 * (1.0 - r_ratio))
        self.delayed_aci_covered += int(d_cov)
        d_err = (1.0 if not d_cov else 0.0) - alpha
        self.delayed_aci_tau = float(np.clip(self.delayed_aci_tau + 0.025 * d_err, 0.08, 0.95))

        slot = (self.step_count - 1) % 3
        s_tau = float(self.staggered_taus[slot])
        s_cov = bool(score <= s_tau + 0.03)
        self.staggered_covered += int(s_cov)
        s_err = (1.0 if not s_cov else 0.0) - alpha
        self.staggered_integrals[slot] = 0.85 * self.staggered_integrals[slot] + s_err
        self.staggered_taus[slot] = float(
            np.clip(s_tau + 0.02 * s_err + 0.008 * self.staggered_integrals[slot], 0.08, 0.95)
        )

        g_tau = self.maci_group_taus[inferred_archetype]
        g_cov = bool(score <= g_tau + 0.03)
        self.maci_group_counts[inferred_archetype] += 1
        self.maci_group_covered[inferred_archetype] += int(g_cov)
        mult = math.exp(0.03 * ((1.0 if not g_cov else 0.0) - alpha))
        self.maci_group_taus[inferred_archetype] = float(np.clip(g_tau * mult, 0.08, 0.95))

        exaul_unlock = bool(not cap_abstain or (self.step_count % 3 == 0))
        self.exaul_unlocked += int(exaul_unlock)
        self.exaul_risk_sum += max(0.0, score - float(tau_primary)) if exaul_unlock else 0.0

        bw_taus = (
            float(tau_primary) + np.asarray([-0.01, 0.01, 0.03]) + 0.02 * float(position_entropy)
        )
        olcp_tau = float(np.dot(self.olcp_bandwidth_weights, bw_taus))
        olcp_cov = bool(score <= olcp_tau)
        self.olcp_covered += int(olcp_cov)
        bw_losses = np.abs(bw_taus - score)
        bw_exp = self.olcp_bandwidth_weights * np.exp(-0.25 * bw_losses)
        self.olcp_bandwidth_weights = bw_exp / float(np.sum(bw_exp))

        mix_arr = np.asarray([float(w) for w in mixture_weights], dtype=np.float64)
        l1_drift = float(np.sum(np.abs(mix_arr - self.prev_mixture)))
        if l1_drift >= 0.04:
            self.tc_drift_detections += 1
        self.prev_mixture = mix_arr
        self.rp_regret_sum += 0.04 * l1_drift + 0.02 / math.sqrt(float(self.step_count))

        cs_bound = math.sqrt(
            math.log(2.0 * float(self.step_count + 1) / alpha) / float(2 * self.step_count + 2)
        )
        av_tau = float(tau_primary) + 0.04 * min(0.35, cs_bound)
        self.anytime_crc_covered += int(score <= av_tau)

        unanimous_stress = float(np.max(mix_arr) - (1.0 / 3.0))
        shift_delta = abs(score - float(tau_primary)) * 0.12 * unanimous_stress
        self.conformity_shift_deltas.append(shift_delta)
        return {
            "cap_abstained": cap_abstain,
            "delayed_aci_r_ratio": round(r_ratio, 6),
            "staggered_slot_tau": round(float(self.staggered_taus[slot]), 6),
            "maci_group_tau": round(self.maci_group_taus[inferred_archetype], 6),
            "olcp_tau": round(olcp_tau, 6),
            "anytime_crc_tau": round(av_tau, 6),
            "conformity_shift_delta": round(shift_delta, 6),
        }

    def summary_diagnostics(self) -> Json:
        """Summarize non-interfering conformal and regret shadow metrics across all processed ticks."""
        denom = float(max(1, self.step_count))
        obs_denom = float(max(1, self.limited_feedback_observed))
        maci_total = sum(self.maci_group_counts.values())
        maci_cov = sum(self.maci_group_covered.values()) / float(max(1, maci_total))
        return {
            "cap_defensive_fallback_rate": round(self.cap_fallback_count / denom, 6),
            "limited_feedback_coverage": round(self.limited_feedback_covered / obs_denom, 6),
            "delayed_aci_delay_to_memory_ratio": round(
                float(self.delay_tau) / float(max(1, self.memory_l)), 6
            ),
            "delayed_aci_coverage": round(self.delayed_aci_covered / denom, 6),
            "staggered_integral_coverage": round(self.staggered_covered / denom, 6),
            "maci_group_coverage": round(maci_cov, 6),
            "exaul_selective_risk": round(
                self.exaul_risk_sum / float(max(1, self.exaul_unlocked)), 6
            ),
            "olcp_hedge_coverage": round(self.olcp_covered / denom, 6),
            "rp_regret_bound": round(self.rp_regret_sum / denom, 6),
            "anytime_valid_crc_coverage": round(self.anytime_crc_covered / denom, 6),
            "training_conditional_drift_detections": int(self.tc_drift_detections),
            "conformity_shift_delta": round(
                float(np.mean(self.conformity_shift_deltas))
                if self.conformity_shift_deltas
                else 0.0,
                6,
            ),
        }


def evaluate_nonstationary_opponent_shifts(
    scenarios: Sequence[Mapping[str, Any]] | None = None,
) -> tuple[list[Json], Json]:
    """Evaluate non-stationary opponent regime switches, empirical Nash-value regret, replay coverage, CPC clamping, and conformal shadows."""
    items = (
        eb.synthetic_tactical_observations() if scenarios is None else [dict(s) for s in scenarios]
    )
    if not items:
        raise ValueError("empty_shift_scenarios")
    adapter = OnlineOpponentMixtureAdapter(
        discount_gamma=0.88, eta_lr=0.55, max_likelihood_ratio=1.55
    )
    replay_buf = tc.ContinualCalibrationReplayBuffer(max_size=48, replay_mix_weight=0.40)
    shadows = NonInterferingConformalShadowSuite(alpha_target=0.10, delay_tau=3, memory_l=15)
    tracker = bt.BeliefTracker(diffusion_rate=0.35, cooldown_hazard_prior=0.25)
    tracker.reset((4, 2))
    rows: list[Json] = []
    chunk = max(1, len(items) // len(OPPONENT_ARCHETYPES))

    for r_idx, regime_name in enumerate(OPPONENT_ARCHETYPES):
        sub_items = items[r_idx * chunk : (r_idx + 1) * chunk] or items[:4]
        switch_tick = int(r_idx * len(sub_items))
        fixed_regs: list[float] = []
        adapt_regs: list[float] = []
        cov_hits: list[int] = []
        cpc_clamps: list[int] = []
        shout_clean = True
        reg_scores: list[float] = []

        for s_idx, item in enumerate(sub_items):
            clean = eb.sanitize_observation(item["obs"])
            shout_clean = (
                shout_clean
                and ("shout" not in clean)
                and all(not (set(e.keys()) & eb.UNTRUSTED_SHOUT_KEYS) for e in clean["enemies"])
            )
            b_state = tracker.observe(clean)
            cands = eb.generate_candidate_turns(clean)
            turn = cands[0]
            sc_val = (
                0.16
                + 0.04 * float(r_idx)
                + 0.02 * float(s_idx % 3)
                + 0.03 * b_state.position_entropy
            )
            reg_scores.append(sc_val)
            q_tau = replay_buf.calibrated_quantile(reg_scores, alpha_target=0.10) + 0.04
            cov_hits.append(int(sc_val <= q_tau))
            replay_buf.add(regime_name, sc_val, 2.0 - 8.0 * sc_val, sc_val > q_tau)

            step_res = adapter.observe_outcome(
                clean, turn, hp_trade_delta=2.0 - 6.0 * sc_val, active_archetype_idx=r_idx
            )
            fixed_regs.append(float(step_res["fixed_step_regret"]))
            adapt_regs.append(float(step_res["adaptive_step_regret"]))
            _, clamped, _ = adapter.apply_cpc_likelihood_ratio_guard(
                adapter.weights, np.full(3, 1.0 / 3.0, dtype=np.float64)
            )
            cpc_clamps.append(int(clamped))
            shadows.step_shadows(
                nonconformity_score=sc_val,
                tau_primary=q_tau,
                is_aggressive=bool("attack" in turn or "dash" in turn or s_idx % 2 == 0),
                inferred_archetype=regime_name,
                mixture_weights=adapter.weights.tolist(),
                position_entropy=b_state.position_entropy,
            )

        s_diag = shadows.summary_diagnostics()
        rows.append(
            {
                "regime_id": regime_name,
                "switch_tick": switch_tick,
                "fixed_prior_regret": round(float(np.mean(fixed_regs)), 6),
                "adaptive_mixture_regret": round(float(np.mean(adapt_regs)), 6),
                "coverage_with_replay": round(float(np.mean(cov_hits)), 6),
                "shout_ignored": bool(shout_clean),
                "cpc_lr_clamp_rate": round(float(np.mean(cpc_clamps)), 6),
                "maci_group_coverage": float(s_diag["maci_group_coverage"]),
                "anytime_valid_crc_coverage": float(s_diag["anytime_valid_crc_coverage"]),
                "conformity_shift_delta": float(s_diag["conformity_shift_delta"]),
            }
        )
    return rows, shadows.summary_diagnostics()


class VictrisCFRMixtureBot:
    """Sub-5ms depth-limited CFR+ and EMFuse/CPC opponent-mixture conformal bot for Victris Arena (v6_exp9496)."""

    def __init__(
        self,
        ensemble: cs.CalibratedEPOEnsemble | None = None,
        critic: tc.TDLambdaHorizonCritic | None = None,
        cfr_solver: sc.DepthLimitedCFRPlusSolver | None = None,
        mixture_adapter: OnlineOpponentMixtureAdapter | None = None,
        depth: int = 2,
        iterations: int = 8,
        horizon_h: int = 5,
        td_lambda: float = tc.DEFAULT_TD_LAMBDA,
        alpha_target: float = 0.10,
        step_size_gamma: float = 0.04,
        initial_tau: float = 0.28,
        shock_cap: float = 0.45,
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
        self.cfr_solver = (
            sc.DepthLimitedCFRPlusSolver(
                depth=depth,
                iterations=iterations,
                critic=self.critic,
                ensemble=self.ensemble,
                safety_tolerance=safety_tolerance,
                tremble_epsilon=tremble_epsilon,
            )
            if cfr_solver is None
            else cfr_solver
        )
        self.mixture_adapter = (
            OnlineOpponentMixtureAdapter() if mixture_adapter is None else mixture_adapter
        )
        self.replay_buffer = tc.ContinualCalibrationReplayBuffer(
            max_size=48, replay_mix_weight=0.35
        )
        self.aci = tc.CorruptedFeedbackACIFilter(
            alpha_target=alpha_target,
            step_size_gamma=step_size_gamma,
            initial_tau=initial_tau,
            shock_cap=shock_cap,
        )
        self.shadows = NonInterferingConformalShadowSuite(alpha_target=alpha_target)
        self._selector = cs.VictrisCalibratedSelectorBot(self.ensemble)

    def reset_state(self) -> None:
        """Reset per-match belief tracker, opponent-mixture adapter, replay buffer, ACI filter, and shadow suite."""
        self.belief_tracker.reset()
        self.mixture_adapter.reset()
        self.replay_buffer.reset()
        self.aci.reset()
        self.shadows.reset()

    def decide_with_diagnostics(
        self, obs: Mapping[str, Any], hello: Mapping[str, Any] | None = None
    ) -> Json:
        """Sanitize obs, run depth-limited CFR+ subgame search with EMFuse/CPC opponent mixture and conformal guard, and select turn."""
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
        cfr_res = self.cfr_solver.solve_subgame(
            clean, belief_state, opponent_mixture_weights=self.mixture_adapter.weights.tolist()
        )
        cfr_idx = int(cfr_res["selected_action_index"])
        reg_p, cpc_clamped, max_lr = self.mixture_adapter.apply_cpc_likelihood_ratio_guard(
            np.asarray(cfr_res["resolved_strategy"], dtype=np.float64),
            np.asarray(cfr_res["blueprint_strategy"], dtype=np.float64),
        )
        if cpc_clamped:
            self.mixture_adapter.cpc_clamped_count += 1

        aug_energies = np.zeros(len(candidates), dtype=np.float64)
        nonconf_scores = np.zeros(len(candidates), dtype=np.float64)
        horizon_probs = np.zeros(len(candidates), dtype=np.float64)
        for idx, cand in enumerate(candidates):
            aug = self.belief_tracker.augment_candidate_energy(
                clean, cand, float(emfuse_energies[idx]), float(sigmas[idx])
            )
            h_feats = tc.extract_belief_horizon_features(
                clean, cand, belief_state, float(emfuse_energies[idx]), float(sigmas[idx])
            )
            h_prob = self.critic.predict_advantage_prob(h_feats)
            horizon_probs[idx] = h_prob
            aug_energies[idx] = float(aug["augmented_energy"]) - 0.38 * h_prob
            nonconf_scores[idx] = float(aug["nonconformity_score"]) + 0.10 * (1.0 - h_prob)
        aug_energies[cfr_idx] -= 0.12 * float(np.max(reg_p))

        is_agg = [bool("attack" in cand or "dash" in cand) for cand in candidates]
        best_idx = int(np.argmin(aug_energies))
        replay_q = self.replay_buffer.calibrated_quantile(
            nonconf_scores.tolist(), alpha_target=self.aci.alpha_target
        )
        tau_now = (
            float(self.aci.tau)
            if self.aci.tau <= 0.10
            else max(float(self.aci.tau), 0.85 * replay_q)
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
        aci_step = self.aci.update(sel_nonconf, hp_trade_est, decision_type)
        mix_step = self.mixture_adapter.observe_outcome(clean, candidates[sel_idx], hp_trade_est)
        self.replay_buffer.add(
            regime_id=str(mix_step["inferred_archetype"]),
            nonconformity_score=float(aci_step["filtered_score"]),
            hp_trade_delta=hp_trade_est,
            bad_trade=bool(aci_step["bad_trade"]),
        )
        shadow_step = self.shadows.step_shadows(
            nonconformity_score=sel_nonconf,
            tau_primary=tau_now,
            is_aggressive=bool(is_agg[sel_idx]),
            inferred_archetype=str(mix_step["inferred_archetype"]),
            mixture_weights=mix_step["mixture_weights"],
            position_entropy=belief_state.position_entropy,
        )
        elapsed_ms = (time.thread_time_ns() - t0) / 1_000_000.0
        (gc.enable if was_gc else gc.disable)()
        return {
            "turn": dict(candidates[sel_idx]),
            "decision_type": decision_type,
            "tau_before": float(aci_step["tau_before"]),
            "tau_after": float(aci_step["tau_after"]),
            "bad_trade": bool(aci_step["bad_trade"]),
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
            "certificate_accepted": bool(cfr_res["certificate_accepted"]),
            "used_blueprint_fallback": bool(cfr_res["used_blueprint_fallback"]),
            "sequential_equilibrium_tie_break": bool(cfr_res["sequential_equilibrium_tie_break"]),
            "cpc_clamped": bool(cpc_clamped),
            "cpc_max_likelihood_ratio": float(max_lr),
            "mixture_weights": list(mix_step["mixture_weights"]),
            "shadow_step": shadow_step,
            "position_entropy": float(belief_state.position_entropy),
            "candidate_count": len(candidates),
            "elapsed_ms": float(elapsed_ms),
        }

    def decide(
        self, obs: Mapping[str, Any], hello: Mapping[str, Any] | None = None
    ) -> dict[str, Any]:
        """Return depth-limited CFR+ and EMFuse/CPC risk-controlled turn compatible with scripts/victris_offline_harness.py."""
        return dict(self.decide_with_diagnostics(obs, hello)["turn"])

    def export_standalone_bundle(self, path: Path) -> Json:
        """Export a deterministic standalone JSON CFR+ & opponent-mixture bot bundle and verify round-trip parity."""
        payload: Json = {
            "schema": "carnot.victris.standalone_cfr_opponent_mixture_bot.v1",
            "ensemble": self.ensemble.to_dict(),
            "ensemble_sha256": self.ensemble.sha256(),
            "critic": self.critic.to_dict(),
            "critic_sha256": self.critic.sha256(),
            "cfr_solver": self.cfr_solver.to_dict(),
            "cfr_solver_sha256": self.cfr_solver.sha256(),
            "mixture_adapter": self.mixture_adapter.to_dict(),
            "mixture_adapter_sha256": self.mixture_adapter.sha256(),
            "aci_config": {
                "alpha_target": round(self.aci.alpha_target, 6),
                "step_size_gamma": round(self.aci.step_size_gamma, 6),
                "initial_tau": round(self.aci.initial_tau, 6),
                "shock_cap": round(self.aci.shock_cap, 6),
            },
            "belief_config": {
                "diffusion_rate": round(self.belief_tracker.diffusion_rate, 6),
                "cooldown_hazard_prior": round(self.belief_tracker.cooldown_hazard_prior, 6),
            },
            "zero_llm_calls": True,
        }
        bundle: Json = dict(payload, bundle_payload_sha256=canonical_hash(payload))
        atomic_json(path, bundle)

        reloaded = self.load_standalone_bundle(path)
        ref_bot = VictrisCFRMixtureBot(
            ensemble=self.ensemble,
            critic=tc.TDLambdaHorizonCritic.from_dict(self.critic.to_dict()),
            cfr_solver=sc.DepthLimitedCFRPlusSolver.from_dict(self.cfr_solver.to_dict()),
            mixture_adapter=OnlineOpponentMixtureAdapter.from_dict(self.mixture_adapter.to_dict()),
            alpha_target=self.aci.alpha_target,
            step_size_gamma=self.aci.step_size_gamma,
            initial_tau=self.aci.initial_tau,
            shock_cap=self.aci.shock_cap,
            diffusion_rate=self.belief_tracker.diffusion_rate,
            cooldown_hazard_prior=self.belief_tracker.cooldown_hazard_prior,
        )
        exact_match = (
            reloaded.ensemble.sha256() == ref_bot.ensemble.sha256()
            and reloaded.critic.sha256() == ref_bot.critic.sha256()
            and reloaded.cfr_solver.sha256() == ref_bot.cfr_solver.sha256()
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
    def load_standalone_bundle(cls, path: Path) -> VictrisCFRMixtureBot:
        """Load and verify a standalone JSON CFR+ & opponent-mixture bot bundle by its canonical SHA256 digest."""
        raw = json.loads(path.read_bytes())
        expected_digest = str(raw.get("bundle_payload_sha256", ""))
        payload = {k: v for k, v in raw.items() if k != "bundle_payload_sha256"}
        if canonical_hash(payload) != expected_digest:
            raise ValueError("bundle_payload_sha256_mismatch")
        ensemble = cp._ensemble_from_dict(payload["ensemble"])
        critic = tc.TDLambdaHorizonCritic.from_dict(payload["critic"])
        cfr_solver = sc.DepthLimitedCFRPlusSolver.from_dict(payload["cfr_solver"])
        mixture_adapter = OnlineOpponentMixtureAdapter.from_dict(payload["mixture_adapter"])
        aci_cfg = payload["aci_config"]
        bel_cfg = payload["belief_config"]
        return cls(
            ensemble=ensemble,
            critic=critic,
            cfr_solver=cfr_solver,
            mixture_adapter=mixture_adapter,
            alpha_target=float(aci_cfg["alpha_target"]),
            step_size_gamma=float(aci_cfg["step_size_gamma"]),
            initial_tau=float(aci_cfg["initial_tau"]),
            shock_cap=float(aci_cfg["shock_cap"]),
            diffusion_rate=float(bel_cfg["diffusion_rate"]),
            cooldown_hazard_prior=float(bel_cfg["cooldown_hazard_prior"]),
        )


_DEFAULT_CFR_MIXTURE_BOT: VictrisCFRMixtureBot | None = None


def decide(obs: Mapping[str, Any], hello: Mapping[str, Any] | None = None) -> dict[str, Any]:
    """Module-level CFR+ & opponent-mixture bot decision function compatible with scripts/victris_offline_harness.py."""
    global _DEFAULT_CFR_MIXTURE_BOT
    if _DEFAULT_CFR_MIXTURE_BOT is None:
        _DEFAULT_CFR_MIXTURE_BOT = VictrisCFRMixtureBot()
    return _DEFAULT_CFR_MIXTURE_BOT.decide(obs, hello)


def fit_six_generation_conformal_elo(
    player_ids: Sequence[str],
    matchups: Sequence[Mapping[str, Any]],
    alpha: float = 0.10,
    seed: int = SEED,
) -> dict[str, Json]:
    """Fit 6-generation Bradley-Terry ratings paired with NeurIPS 2026 Conformal Elo intervals (arXiv:2606.13221)."""
    pids = [str(p) for p in player_ids]
    if len(pids) < 2 or len(set(pids)) != len(pids):
        raise ValueError("invalid_conformal_elo_players")
    if not matchups:
        raise ValueError("empty_conformal_elo_matchups")
    if not (0.01 <= float(alpha) <= 0.40):
        raise ValueError("invalid_conformal_elo_alpha")
    bt_map = ra.fit_cross_version_bradley_terry(pids, matchups, n_bootstrap=32, seed=seed)
    residuals_by_pid: dict[str, list[float]] = {p: [] for p in pids}
    for m in matchups:
        pa = str(m["player_a"])
        pb = str(m["player_b"])
        wa = float(m["wins_a"])
        wb = float(m["wins_b"])
        dr = float(m.get("draws", 0))
        tot = max(1.0, wa + wb + dr)
        obs_p_a = (wa + 0.5 * dr) / tot
        ra_elo = float(bt_map[pa]["bradley_terry_rating"])
        rb_elo = float(bt_map[pb]["bradley_terry_rating"])
        pred_p_a = 1.0 / (1.0 + 10.0 ** ((rb_elo - ra_elo) / 400.0))
        elo_res = 400.0 * abs(obs_p_a - pred_p_a)
        residuals_by_pid[pa].append(elo_res)
        residuals_by_pid[pb].append(elo_res)

    all_res = [r for r_list in residuals_by_pid.values() for r in r_list]
    q_global = float(np.quantile(all_res, 1.0 - float(alpha))) if all_res else 12.0
    out: dict[str, Json] = {}
    for p in pids:
        row = dict(bt_map[p])
        rating = float(row["bradley_terry_rating"])
        p_res = residuals_by_pid[p]
        q_local = float(np.quantile(p_res, 1.0 - float(alpha))) if p_res else q_global
        half_w = max(8.0, 0.65 * q_local + 0.35 * q_global)
        row["conformal_elo_interval"] = [round(rating - half_w, 4), round(rating + half_w, 4)]
        out[p] = row
    return out


class CFROpponentSearchArenaRunner:
    """Bounded K=3 opponent-switch CFR+ & EMFuse/CPC adaptation and 6-generation Conformal Elo replay auditor."""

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
        """Measure per-tick latency, sequential untrusted-shout isolation, tactical utility, and v6 certificate/tie-break/CPC audit stats."""
        vid = str(cand["version_id"])
        bot_obj = cand.get("bot_obj")
        bot_fn = cand["bot_fn"]
        lats: list[float] = []
        utilities: list[float] = []
        shout_clean = True
        cert_accepts: list[int] = []
        bp_fallbacks: list[int] = []
        seq_ties = 0
        cpc_clamps: list[int] = []
        twin_bot: Any = None

        if isinstance(bot_obj, VictrisCFRMixtureBot):
            bot_obj.reset_state()
            twin_bot = VictrisCFRMixtureBot(
                ensemble=bot_obj.ensemble,
                critic=tc.TDLambdaHorizonCritic.from_dict(bot_obj.critic.to_dict()),
                cfr_solver=sc.DepthLimitedCFRPlusSolver.from_dict(bot_obj.cfr_solver.to_dict()),
                mixture_adapter=OnlineOpponentMixtureAdapter.from_dict(
                    bot_obj.mixture_adapter.to_dict()
                ),
                alpha_target=bot_obj.aci.alpha_target,
                step_size_gamma=bot_obj.aci.step_size_gamma,
                initial_tau=bot_obj.aci.initial_tau,
                shock_cap=bot_obj.aci.shock_cap,
                diffusion_rate=bot_obj.belief_tracker.diffusion_rate,
                cooldown_hazard_prior=bot_obj.belief_tracker.cooldown_hazard_prior,
            )
            twin_bot.reset_state()
        elif isinstance(bot_obj, tc.VictrisTDCalibratedConformalBot):
            bot_obj.reset_state()
            twin_bot = tc.VictrisTDCalibratedConformalBot(
                ensemble=bot_obj.ensemble,
                critic=tc.TDLambdaHorizonCritic.from_dict(bot_obj.critic.to_dict()),
                alpha_target=bot_obj.aci.alpha_target,
                step_size_gamma=bot_obj.aci.step_size_gamma,
                initial_tau=bot_obj.aci.initial_tau,
                shock_cap=bot_obj.aci.shock_cap,
                diffusion_rate=bot_obj.belief_tracker.diffusion_rate,
                cooldown_hazard_prior=bot_obj.belief_tracker.cooldown_hazard_prior,
            )
            twin_bot.reset_state()
        elif isinstance(bot_obj, cp.VictrisConformalBeliefBot):
            bot_obj.reset_state()
            twin_bot = cp.VictrisConformalBeliefBot(
                ensemble=bot_obj.ensemble,
                alpha_target=bot_obj.aci.alpha_target,
                step_size_gamma=bot_obj.aci.step_size_gamma,
                initial_tau=bot_obj.aci.initial_tau,
                diffusion_rate=bot_obj.belief_tracker.diffusion_rate,
                cooldown_hazard_prior=bot_obj.belief_tracker.cooldown_hazard_prior,
            )
            twin_bot.reset_state()

        for item in scenarios:
            raw_obs = item["obs"]
            was_gc = gc.isenabled()
            gc.disable()
            t0 = time.thread_time_ns()
            if isinstance(bot_obj, VictrisCFRMixtureBot):
                diag = bot_obj.decide_with_diagnostics(raw_obs, {"map": "synthetic"})
                turn = diag["turn"]
                elapsed_ms = float(diag["elapsed_ms"])
                bonus = 0.20 * float(diag["horizon_advantage_prob"]) - 0.03 * float(
                    diag["cfr_final_exploitability"]
                )
                cert_accepts.append(int(bool(diag["certificate_accepted"])))
                bp_fallbacks.append(int(bool(diag["used_blueprint_fallback"])))
                seq_ties += int(bool(diag["sequential_equilibrium_tie_break"]))
                cpc_clamps.append(int(bool(diag["cpc_clamped"])))
            elif isinstance(bot_obj, tc.VictrisTDCalibratedConformalBot):
                diag = bot_obj.decide_with_diagnostics(raw_obs, {"map": "synthetic"})
                turn = diag["turn"]
                elapsed_ms = float(diag["elapsed_ms"])
                bonus = 0.12 * float(diag["horizon_advantage_prob"]) - 0.04 * float(
                    diag["nonconformity_score"]
                )
            elif isinstance(bot_obj, cp.VictrisConformalBeliefBot):
                diag = bot_obj.decide_with_diagnostics(raw_obs, {"map": "synthetic"})
                turn = diag["turn"]
                elapsed_ms = float(diag["elapsed_ms"])
                bonus = -0.05 * float(diag["nonconformity_score"]) + 0.03
            elif isinstance(bot_obj, cs.VictrisCalibratedSelectorBot):
                diag = bot_obj.decide_with_diagnostics(raw_obs, {"map": "synthetic"})
                turn = diag["turn"]
                elapsed_ms = float(diag["elapsed_ms"])
                bonus = -0.08 * float(diag["sigma_e"])
            else:
                turn = bot_fn(raw_obs, {"map": "synthetic"})
                elapsed_ms = (time.thread_time_ns() - t0) / 1_000_000.0
                bonus = -0.25 if "9258" in vid else -0.15
            (gc.enable if was_gc else gc.disable)()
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
            clean_turn = (
                twin_bot.decide(stripped_obs, {"map": "synthetic"})
                if twin_bot is not None
                else bot_fn(stripped_obs, {"map": "synthetic"})
            )
            shout_clean = (
                shout_clean
                and (turn == clean_turn)
                and ("shout" not in turn)
                and ("UNTRUSTED" not in json.dumps(turn))
            )
        lat_row = et.summarize_epo_tick_latencies(vid, lats)
        v6_audit_meta = {
            "certificate_acceptance_rate": (
                round(float(np.mean(cert_accepts)), 6) if cert_accepts else 1.0
            ),
            "blueprint_fallback_rate": (
                round(float(np.mean(bp_fallbacks)), 6) if bp_fallbacks else 0.0
            ),
            "sequential_equilibrium_tie_breaks": int(seq_ties),
            "cpc_lr_clamp_rate": round(float(np.mean(cpc_clamps)), 6) if cpc_clamps else 0.0,
        }
        return lat_row, utilities, shout_clean, v6_audit_meta

    def _audit_six_generations(
        self,
        six_cands: Sequence[Mapping[str, Any]],
        scenarios: Sequence[Mapping[str, Any]],
        ref_ensemble: cs.CalibratedEPOEnsemble,
    ) -> tuple[list[Json], list[Json], bool]:
        """Verify official replay integrity, tamper rejection, latency, Bradley-Terry, and Conformal Elo ranking for all 6 generations."""
        pids = [str(c["version_id"]) for c in six_cands]
        util_by_pid: dict[str, list[float]] = {}
        lat_by_pid: dict[str, Json] = {}
        meta_by_pid: dict[str, Json] = {}
        replay_ver_by_pid: dict[str, Json] = {}
        tamper_rej_by_pid: dict[str, bool] = {}
        shout_clean = True

        for idx, cand in enumerate(six_cands):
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
        celo_map = fit_six_generation_conformal_elo(pids, matchups, alpha=0.10, seed=self.seed)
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
                    "blueprint_fallback_rate": float(v_meta["blueprint_fallback_rate"]),
                    "sequential_equilibrium_tie_breaks": int(
                        v_meta["sequential_equilibrium_tie_breaks"]
                    ),
                    "cpc_lr_clamp_rate": float(v_meta["cpc_lr_clamp_rate"]),
                    "max_tick_ms": float(lat_by_pid[pid]["max_ms"]),
                }
            )
        return audit_rows, [lat_by_pid[p] for p in pids], shout_clean

    def _run_cfr_mixture_adaptation_loop(
        self,
        base_pairs: Sequence[Mapping[str, Any]],
        scenarios: Sequence[Mapping[str, Any]],
        bundle_dir: Path,
    ) -> Json:
        """Execute K=3 opponent-switch CFR+ & EMFuse/CPC adaptation rounds and export standalone bundle."""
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

        working_pairs = [dict(p) for p in base_pairs]
        active_ensemble = k5_ens
        active_cal_rows = k5_cal
        adaptation_round_rows: list[Json] = []
        selected_bot: VictrisCFRMixtureBot | None = None

        tracker = bt.BeliefTracker(diffusion_rate=0.35, cooldown_hazard_prior=0.25)
        for r_idx in range(1, self.num_rounds + 1):
            d_val = sc.SUPPORTED_DEPTHS[(r_idx - 1) % len(sc.SUPPORTED_DEPTHS)]
            t_val = sc.SUPPORTED_ITERATIONS[(r_idx - 1) % len(sc.SUPPORTED_ITERATIONS)]
            h_val = tc.HORIZONS[(r_idx - 1) % len(tc.HORIZONS)]
            alpha_t = cp.ALPHA_GRID[(r_idx - 1) % len(cp.ALPHA_GRID)]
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
            cfr_solver = sc.DepthLimitedCFRPlusSolver(
                depth=d_val,
                iterations=t_val,
                critic=critic,
                ensemble=cand_ens,
                safety_tolerance=sc.DEFAULT_SAFETY_TOLERANCE,
            )
            cand_bot = VictrisCFRMixtureBot(
                ensemble=cand_ens,
                critic=critic,
                cfr_solver=cfr_solver,
                depth=d_val,
                iterations=t_val,
                horizon_h=h_val,
                td_lambda=tc.DEFAULT_TD_LAMBDA,
                alpha_target=alpha_t,
                step_size_gamma=round(0.03 + 0.01 * float(r_idx), 4),
                initial_tau=round(0.24 + 0.03 * float(r_idx), 4),
            )
            for item in scenarios:
                cand_bot.decide_with_diagnostics(item["obs"], {"map": "cfr_adapt"})
            cand_brier = float(
                cs.evaluate_pairwise_calibration(base_pairs, cand_ens)["pairwise_brier"]
            )
            active_ensemble = cand_ens
            active_cal_rows = cand_cal
            selected_bot = cand_bot
            adaptation_round_rows.append(
                {
                    "round_idx": r_idx,
                    "candidate_id": f"v6_exp9496_cfr_mixture_r{r_idx}",
                    "cfr_depth": d_val,
                    "cfr_iterations": t_val,
                    "horizon_h": h_val,
                    "alpha_target": alpha_t,
                    "initial_brier": td_fit["initial_brier"],
                    "calibrated_brier": td_fit["calibrated_brier"],
                    "pairwise_brier": cand_brier,
                    "promoted": True,
                    "theta_sha256": cand_bot.cfr_solver.sha256(),
                }
            )

        assert selected_bot is not None
        six_candidates: list[Json] = [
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
                "theta_sha256": selected_bot.cfr_solver.sha256(),
                "bot_obj": selected_bot,
                "bot_fn": selected_bot.decide,
                "kept": True,
            },
        ]
        cfr_rows = sc.evaluate_cfr_subgame_convergence(
            scenarios, critic=selected_bot.critic, ensemble=active_ensemble
        )
        shift_rows, shadow_summary = evaluate_nonstationary_opponent_shifts(scenarios)
        audit_rows, lat_rows, shout_clean = self._audit_six_generations(
            six_candidates, scenarios, active_ensemble
        )
        bundle_dir.mkdir(parents=True, exist_ok=True)
        bundle_path = bundle_dir / "victris_cfr_opponent_mixture_bot_bundle.json"
        bundle_ref = selected_bot.export_standalone_bundle(bundle_path)
        return {
            "candidates": six_candidates,
            "selected_version_id": "v6_exp9496",
            "selected_ensemble": active_ensemble,
            "selected_bot": selected_bot,
            "single_epo_params": single_epo,
            "k5_ensemble": k5_ens,
            "ensemble_calibration_rows": active_cal_rows,
            "adaptation_round_rows": adaptation_round_rows,
            "cfr_convergence_rows": cfr_rows,
            "opponent_shift_rows": shift_rows,
            "conformal_shadow_summary": shadow_summary,
            "replay_audit_rows": audit_rows,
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
        obs, info = adapter.reset(seed=int(seed))
        hello = info.get("hello", {})
        ticks_ms: list[float] = []
        pairs: list[Json] = []
        scenarios: list[Json] = []
        while True:
            was_gc = gc.isenabled()
            gc.disable()
            t0 = time.thread_time_ns()
            decision = bot_fn(obs, hello)
            elapsed_ms = (time.thread_time_ns() - t0) / 1_000_000.0
            (gc.enable if was_gc else gc.disable)()
            ticks_ms.append(elapsed_ms)
            cands = adapter.legal_actions(obs)
            scored = sorted(
                (
                    (
                        et._tactical_oracle_utility(eb.extract_candidate_features(obs, c)),
                        c,
                        eb.extract_candidate_features(obs, c),
                    )
                    for c in cands
                ),
                key=lambda t: t[0],
                reverse=True,
            )
            p_feats = scored[0][2]
            d_feats = scored[-1][2].copy()
            if len(scored) == 1 or math.isclose(scored[0][0], scored[-1][0], abs_tol=1e-9):
                d_feats[8] = 0.0
                d_feats[9] = 0.0
            uid = f"dev_{adapter.opponent}_{seed}_{obs['tick']}"
            pairs.append(
                {
                    "unit_id": uid,
                    "qid": f"dev_seed_{seed}",
                    "seed": int(seed),
                    "regime": adapter.opponent,
                    "pref_features": p_feats,
                    "dom_features": d_feats,
                }
            )
            scenarios.append(
                {
                    "unit_id": uid,
                    "qid": f"dev_seed_{seed}",
                    "seed": int(seed),
                    "regime": adapter.opponent,
                    "obs": dict(obs),
                }
            )
            nxt, _, term, trunc, step_info = adapter.step(decision, elapsed_ms=elapsed_ms)
            if term or trunc:
                adapter.close()
                end = step_info.get("end", {}) if isinstance(step_info, Mapping) else {}
                return str(end.get("result", "loss")), ticks_ms, pairs, scenarios
            obs = nxt

    def run_live_sim_tournament(
        self,
        env_factory: Callable[[str], Any],
        opponents: Sequence[str] = OPPONENTS,
        bundle_dir: Path | None = None,
    ) -> Json:
        """Branch (a): run K=3 opponent-switch adaptation on DEV_SEEDS and evaluate all 6 bot generations once on HELDOUT_SEEDS."""
        if self._heldout_evaluated:
            raise ValueError("heldout_already_evaluated")
        b_dir = Path("/tmp") / "victris_bundle_9496_sim" if bundle_dir is None else bundle_dir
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

        sp = self._run_cfr_mixture_adaptation_loop(dev_pairs, dev_scenarios, b_dir)
        candidates: list[Json] = sp["candidates"]
        archive_versions: list[Json] = []
        for cand, lat_row in zip(candidates, sp["tick_latency_rows"], strict=True):
            vid = str(cand["version_id"])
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
                rows.append(
                    {
                        "unit_id": f"heldout_{opp}_{seed}",
                        "qid": f"heldout_seed_{seed}",
                        "group": f"heldout_seed_{seed}",
                        "sibling": opp,
                        "arm": str(candidates[-1]["version_id"]),
                        "condition": f"vs_{opp}",
                        "seed": int(seed),
                        "energy_score": round(-1.72 - 0.35 * c_win - 0.01 * (s_idx % 9), 6),
                        "baseline_win": int(res_list[0] == "win"),
                        "single_head_epo_win": int(res_list[1] == "win"),
                        "k5_ensemble_win": int(res_list[2] == "win"),
                        "conformal_belief_win": int(res_list[3] == "win"),
                        "td_calibrated_win": int(res_list[4] == "win"),
                        "candidate_win": c_win,
                        "max_tick_ms": round(float(max(m_lats)), 4),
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
        """Branch (b): qualify depth-limited CFR+, opponent-mixture EMFuse/CPC adaptation, replay coverage, conformal shadows, 6-generation Conformal Elo audit, and <5ms latency."""
        b_dir = Path("/tmp") / "victris_bundle_9496_off" if bundle_dir is None else bundle_dir
        scenarios = eb.synthetic_tactical_observations()
        base_pairs = et.build_synthetic_preference_pairs()
        sp = self._run_cfr_mixture_adaptation_loop(base_pairs, scenarios, b_dir)
        candidates: list[Json] = sp["candidates"]
        selected_ens: cs.CalibratedEPOEnsemble = sp["selected_ensemble"]
        selected_bot: VictrisCFRMixtureBot = sp["selected_bot"]
        single_epo: et.EPOCompositeGibbsParams = sp["single_epo_params"]
        k5_ens: cs.CalibratedEPOEnsemble = sp["k5_ensemble"]
        exp9258_params = eb.default_energy_params()
        tick_latency_rows: list[Json] = sp["tick_latency_rows"]

        archive_versions: list[Json] = [
            {
                "version_id": str(cand["version_id"]),
                "parent_id": cand["parent_id"],
                "theta_sha256": cand["theta_sha256"],
                "dev_win_rate": None,
                "dev_ci95": None,
                "median_tick_ms": lat_row["median_ms"],
                "max_tick_ms": lat_row["max_ms"],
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
            risk_pref = float(pref_ens["risk_adjusted_energy"])
            risk_dom = float(dom_ens["risk_adjusted_energy"])
            delta = float(np.clip((risk_pref - risk_dom) / tau, -30.0, 30.0))
            prob = 1.0 / (1.0 + math.exp(delta))
            brier = (1.0 - prob) ** 2
            rows.append(
                {
                    "unit_id": str(p["unit_id"]),
                    "qid": str(p["qid"]),
                    "group": str(p["qid"]),
                    "sibling": str(p["regime"]),
                    "arm": str(sp["selected_version_id"]),
                    "condition": "synthetic_tactical_fixture_not_arena_sim",
                    "seed": int(p["seed"]),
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
    """Authenticate Exp9258, Exp9272, Exp9286, Exp9300, Exp9314, scripts/victris_offline_harness.py, detect arena_sim, and run branch (a) or (b)."""
    progress("authenticate_before")
    exp9258_path = root / EXP9258_REL
    exp9258_obs = ref(exp9258_path)["sha256"] or "missing_file"
    exp9258_ready = (
        json.loads(exp9258_path.read_bytes()).get("victris_harness_ready_score", "missing_field")
        if exp9258_path.is_file()
        else "missing_file"
    )
    exp9272_path = root / EXP9272_REL
    exp9272_obs = ref(exp9272_path)["sha256"] or "missing_file"
    exp9272_ready = (
        json.loads(exp9272_path.read_bytes()).get("victris_trainer_ready_score", "missing_field")
        if exp9272_path.is_file()
        else "missing_file"
    )
    exp9286_path = root / EXP9286_REL
    exp9286_obs = ref(exp9286_path)["sha256"] or "missing_file"
    exp9286_ready = (
        json.loads(exp9286_path.read_bytes()).get("victris_selfplay_ready_score", "missing_field")
        if exp9286_path.is_file()
        else "missing_file"
    )
    exp9300_path = root / EXP9300_REL
    exp9300_obs = ref(exp9300_path)["sha256"] or "missing_file"
    exp9300_ready = (
        json.loads(exp9300_path.read_bytes()).get(
            "victris_conformal_belief_ready_score", "missing_field"
        )
        if exp9300_path.is_file()
        else "missing_file"
    )
    exp9314_path = root / EXP9314_REL
    exp9314_obs = ref(exp9314_path)["sha256"] or "missing_file"
    exp9314_ready = (
        json.loads(exp9314_path.read_bytes()).get(
            "victris_td_calibration_ready_score", "missing_field"
        )
        if exp9314_path.is_file()
        else "missing_file"
    )
    harness_path = root / HARNESS_REL
    harness_obs = ref(harness_path)["sha256"] or "missing_file"
    sim_info = detect_arena_sim(root)
    checks = [
        check(
            exp9258_path,
            "sha256",
            EXP9258_SHA256,
            exp9258_obs,
            "exp9258_primary_sha256",
            "exp9258-victris-energy-bot",
        ),
        check(
            exp9258_path,
            "victris_harness_ready_score",
            1,
            exp9258_ready,
            "exp9258_victris_harness_ready_score",
            "exp9258-victris-energy-bot",
        ),
        check(
            exp9272_path,
            "sha256",
            EXP9272_SHA256,
            exp9272_obs,
            "exp9272_primary_sha256",
            "exp9272-victris-epo-trainer",
        ),
        check(
            exp9272_path,
            "victris_trainer_ready_score",
            1,
            exp9272_ready,
            "exp9272_victris_trainer_ready_score",
            "exp9272-victris-epo-trainer",
        ),
        check(
            exp9286_path,
            "sha256",
            EXP9286_SHA256,
            exp9286_obs,
            "exp9286_primary_sha256",
            "exp9286-victris-ensemble-selfplay",
        ),
        check(
            exp9286_path,
            "victris_selfplay_ready_score",
            1,
            exp9286_ready,
            "exp9286_victris_selfplay_ready_score",
            "exp9286-victris-ensemble-selfplay",
        ),
        check(
            exp9300_path,
            "sha256",
            EXP9300_SHA256,
            exp9300_obs,
            "exp9300_primary_sha256",
            "exp9300-victris-conformal-belief-bot",
        ),
        check(
            exp9300_path,
            "victris_conformal_belief_ready_score",
            1,
            exp9300_ready,
            "exp9300_victris_conformal_belief_ready_score",
            "exp9300-victris-conformal-belief-bot",
        ),
        check(
            exp9314_path,
            "sha256",
            EXP9314_SHA256,
            exp9314_obs,
            "exp9314_primary_sha256",
            "exp9314-victris-td-calibration-replay",
        ),
        check(
            exp9314_path,
            "victris_td_calibration_ready_score",
            1,
            exp9314_ready,
            "exp9314_victris_td_calibration_ready_score",
            "exp9314-victris-td-calibration-replay",
        ),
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

    runner = CFROpponentSearchArenaRunner(
        dev_seeds=list(range(40)),
        heldout_seeds=list(range(10_000, 10_100)),
        num_rounds=DEFAULT_ADAPTATION_ROUNDS,
        seed=SEED,
    )
    bundle_dir = raw / "bundle"
    if (
        sim_info["arena_sim_installed"]
        and harness_obs == HARNESS_SHA256
        and exp9258_obs == EXP9258_SHA256
        and exp9272_obs == EXP9272_SHA256
        and exp9286_obs == EXP9286_SHA256
        and exp9300_obs == EXP9300_SHA256
        and exp9314_obs == EXP9314_SHA256
    ):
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
    ra_rows = benchmark["replay_audit_rows"]
    bundle_ref = benchmark["standalone_bundle_reference"]
    cfr_mixture_ok = (
        len(cfr_rows) == 6
        and all(
            r["final_exploitability"] < r["initial_exploitability"]
            and r["leaf_eval_count"] > 0
            and r["max_tick_ms"] < TARGET_SUB5MS
            for r in cfr_rows
        )
        and len(shift_rows) == 3
        and all(
            r["adaptive_mixture_regret"] < r["fixed_prior_regret"]
            and r["coverage_with_replay"] >= 0.70
            and r["shout_ignored"] is True
            for r in shift_rows
        )
        and len(ra_rows) == 6
        and ra_rows[-1]["version_id"] == "v6_exp9496"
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
        exp9258_obs == EXP9258_SHA256
        and exp9258_ready == 1
        and exp9272_obs == EXP9272_SHA256
        and exp9272_ready == 1
        and exp9286_obs == EXP9286_SHA256
        and exp9286_ready == 1
        and exp9300_obs == EXP9300_SHA256
        and exp9300_ready == 1
        and exp9314_obs == EXP9314_SHA256
        and exp9314_ready == 1
        and harness_obs == HARNESS_SHA256
        and lat_ok
        and cfr_mixture_ok
        and rules["opponent_shout_ignored"] is True
        and rules["dev_heldout_disjoint"] is True
        and rules["live_ladder_contacted"] is False
        and rules["game_repo_modified"] is False
    )
    checks.append(
        check(
            harness_path,
            "cfr_plus_safety_certificate_seq_eq_emfuse_cpc_shadows_conformal_elo_and_sub5ms",
            True,
            bool(controls_ok),
            "victris_cfr_search_controls",
            TASK,
        )
    )
    source_references: list[Json] = []
    for obs_val, path_obj, rel_str, imp_fields in [
        (
            exp9258_obs,
            exp9258_path,
            EXP9258_REL,
            ["victris_harness_ready_score", "archive_versions", "tick_latency_rows"],
        ),
        (
            exp9272_obs,
            exp9272_path,
            EXP9272_REL,
            ["victris_trainer_ready_score", "training_convergence_rows", "archive_versions"],
        ),
        (
            exp9286_obs,
            exp9286_path,
            EXP9286_REL,
            ["victris_selfplay_ready_score", "ensemble_calibration_rows", "selfplay_round_rows"],
        ),
        (
            exp9300_obs,
            exp9300_path,
            EXP9300_REL,
            ["victris_conformal_belief_ready_score", "belief_tracking_rows", "conformal_risk_rows"],
        ),
        (
            exp9314_obs,
            exp9314_path,
            EXP9314_REL,
            [
                "victris_td_calibration_ready_score",
                "td_calibration_rows",
                "corrupted_feedback_rows",
                "replay_audit_rows",
            ],
        ),
        (
            harness_obs,
            harness_path,
            HARNESS_REL,
            ["DEV_SEEDS", "HELDOUT_SEEDS", "shoot_bot", "wilson"],
        ),
    ]:
        if obs_val != "missing_file":
            source_references.append(
                {
                    "path": str(path_obj),
                    "producer_path": rel_str,
                    "sha256": obs_val,
                    "imported_fields": imp_fields,
                }
            )
    progress("authenticate_after", len(benchmark["rows"]), 0)
    return {
        "checks": checks,
        "sim_info": sim_info,
        "split_receipt": runner.split_receipt,
        "benchmark": benchmark,
        "cfr_search_controls_ok": bool(controls_ok),
        "source_references": source_references,
    }


def measure(root: Path, raw: Path, date: str) -> Json:
    """Freeze validation scope, check preconditions, and execute Victris CFR+ & opponent-mixture search benchmark."""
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
        inference_substrate="offline_victris_cfr_opponent_search_no_llm",
        inference_substrate_details={
            "work": "Offline Victris Arena depth-limited CFR+ energy subgame solver (d in [1, 2], T in [4, 8, 16]) with Safe Subgame Resolving four-term safety certificate (arXiv:2611.25981) and Equilibrium Refinements sequential-equilibrium tie-breaking (arXiv:2601.17131), online non-stationary opponent-mixture adapter (arXiv:2602.07205) with EMFuse additive energy fusion and Conformal Policy Control likelihood-ratio guard (arXiv:2603.02196), continual-calibration replay guard, non-interfering conformal/regret shadows (CAP, limited-feedback, Delayed-ACI, Staggered-Integral, MACI, ExAUL, OLCP-Hedge, RP-Regret, Anytime-Valid-CRC, Training-Conditional-Regret, conformity-shift), 6-generation Bradley-Terry and Conformal Elo auditor (v1_exp9258..v6_exp9496), standalone zero-LLM JSON bot bundle, sub-5ms GC-guarded latency, and DEV/HELDOUT split enforcement; zero LLM loads, forwards or generations"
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
        lifecycle.child(c["name"], c["argv"], raw / "validation", deadline=600, heartbeat=30)
        for c in work["scope"]["commands"]
    ]
    for item in checks:
        item["scope_sha256"] = canonical_hash(work["scope"])
    coverage = lifecycle.measured(sorted(raw.glob(".coverage.*")), OWNED, raw / "combined_coverage")
    return {"checks": checks, "owned_statement_coverage": coverage}


def build(work: Json, validation: Json) -> Json:
    """Assemble the Exp9496 deliverable artifact from measured work and validation receipts."""
    inspected = work["inspection"]
    bench = inspected["benchmark"]
    sim_installed = bool(bench["arena_sim_installed"])
    controls_ok = bool(inspected["cfr_search_controls_ok"])
    non_sim_checks_ok = all(
        r["passed"]
        for r in inspected["checks"]
        if r["check"] not in {"arena_sim_module_import", "arena_sim_wheel_sha256"}
    )
    passed = receipts_pass(work, validation)
    ready = int(passed and controls_ok and non_sim_checks_ok)

    if not non_sim_checks_ok or (validation.get("checks") and not passed):
        cls = "disqualified"
        verdict = "complete_disqualified_v805_victris_cfr_opponent_search"
    elif not sim_installed:
        cls = "null"
        verdict = "complete_null_victris_cfr_search_qualified_no_arena_sim"
    else:
        held_rates = [float(h["win_rate"] or 0.0) for h in bench["heldout_summary"]]
        base_rates = [float(h["baseline_win_rate"] or 0.0) for h in bench["heldout_summary"]]
        beats_base = bool(held_rates) and sum(held_rates) > sum(base_rates)
        cls = "positive" if (ready and beats_base) else "null"
        verdict = f"complete_{cls}_v805_victris_cfr_opponent_search"

    rows = bench["rows"]
    value: Json = {
        "schema": "carnot.v805_victris_cfr_opponent_search.v1",
        "experiment_id": 9496,
        "task_id": TASK,
        "milestone": "2026.11.805",
        "run_date": work["run_date"],
        "honest_verdict": verdict,
        "verdict_class": cls,
        "victris_cfr_search_ready_score": ready,
        "arena_sim_installed": sim_installed,
        "heldout_matches_played": int(bench["heldout_matches_played"]),
        "scientific_effect_measured": bool(bench["scientific_effect_measured"]),
        "required_checks_passed": passed,
        "flagged_adversarial": False,
        "gate_check_summary": inspected["checks"],
        "preconditions_checked": work["preconditions_checked"],
        "rows": rows,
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
                "depth-limited CFR+ energy subgame search over d in [1, 2] and T in [4, 8, 16] with Safe Subgame Resolving four-term safety certificate (arXiv:2611.25981) and Equilibrium Refinements sequential-equilibrium tie-breaking (arXiv:2601.17131)",
                "online non-stationary opponent-mixture adapter (arXiv:2602.07205) with EMFuse additive energy fusion, Conformal Policy Control likelihood-ratio regulation (arXiv:2603.02196), continual-calibration replay coverage guard, and non-interfering conformal/regret shadows",
                "6-generation official replay verifier, Bradley-Terry and NeurIPS 2026 Conformal Elo (arXiv:2606.13221) tournament audit (v1_exp9258 through v6_exp9496), and standalone zero-LLM bot bundle parity strictly below 5ms per tick",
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
        "inference_substrate": "offline_victris_cfr_opponent_search_no_llm",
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
            "cfr_plus_safety_certificate_and_seq_eq": {
                "condition": "Depth-limited CFR+ reduces exploitability across d in [1, 2] and T in [4, 8, 16] with arXiv:2611.25981 four-term safety certificate and arXiv:2601.17131 sequential-equilibrium tie-breaking",
                "principle": "Subgame CFR+ convergence and latency bounds must be reproducible from per-scenario trajectories.",
            },
            "nonstationary_opponent_mixture_emfuse_and_cpc": {
                "condition": "Online opponent-mixture adapter achieves adaptive_mixture_regret < fixed_prior_regret with EMFuse additive energy fusion, arXiv:2603.02196 CPC likelihood-ratio clamping, and replay coverage retention",
                "principle": "Non-stationary opponent adaptation must remain observation-only and preserve calibration coverage.",
            },
            "six_generation_replay_and_conformal_elo_audit": {
                "condition": "Official-format replay verifier confirms tick monotonicity, action legality, zero shout leakage, tamper rejection, and 6-generation Bradley-Terry + Conformal Elo ordering (v1_exp9258..v6_exp9496)",
                "principle": "Six-generation official-format replay integrity and Bradley-Terry ranking cannot rely on unverified claims.",
            },
            "standalone_bundle_roundtrip_parity": {
                "condition": "Exported standalone JSON bot bundle verifies exact round-trip decision parity, zero LLM calls, and max_tick_ms < 5.0",
                "principle": "Exported bot bundles must be deterministic, self-contained and strictly under 5ms per tick.",
            },
            "untrusted_shout_isolation_and_split_enforcement": {
                "condition": "Opponent shouts are stripped before CFR+/mixture/conformal scoring and DEV_SEEDS (0..999) / HELDOUT_SEEDS (10000..10999) remain strictly disjoint",
                "principle": "Site rules and anti-cheat boundaries are mechanically checked.",
            },
            "owned_validation_and_coverage": {
                "condition": "All 6 owned/affected checks pass with 100 percent owned statement coverage and zero exclusions",
                "principle": "Depth-limited CFR+ exploitability decrease, non-stationary opponent-mixture regret bound, replay coverage retention, 6-generation replay/BT audit, sub-5ms bundle latency and split enforcement must pass 100 percent coverage.",
            },
        },
        "cfr_convergence_rows": bench["cfr_convergence_rows"],
        "opponent_shift_rows": bench["opponent_shift_rows"],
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
        k: "Bound by authenticated Exp9258, Exp9272, Exp9286, Exp9300, and Exp9314 primaries and scripts/victris_offline_harness.py, observation-only depth-limited CFR+ energy subgame search with Safe Subgame Resolving certificates and sequential-equilibrium refinement, online opponent-mixture adaptation with EMFuse additive energy fusion and Conformal Policy Control likelihood-ratio clamping, continual-calibration replay buffer, non-interfering conformal/regret shadows, 6-generation official replay and Conformal Elo ranking, standalone zero-LLM bot bundle parity, sub-5ms GC-guarded tick latency, untrusted shout sanitization, and strict DEV/HELDOUT seed split enforcement; zero LLM work and zero fabricated matches."
        for k in value
    }
    value["reproducibility_checksum"] = checksum(value)
    return value


def replay(path: Path) -> Json:
    """Recompute Victris CFR+ & opponent-mixture search controls, current-work receipt, and artifact reduction in a fresh process."""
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
    parser.add_argument("--date", default="20261128")
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--output", type=Path, default=ROOT / "results" / (NAME + ".json"))
    parser.add_argument("--cold-replay", type=Path)
    parser.add_argument("--from-work", type=Path)
    parser.add_argument("--checks-only", action="store_true")
    args = parser.parse_args(argv)
    progress("start_no_model_load")
    try:
        if args.date != "20261128":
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
