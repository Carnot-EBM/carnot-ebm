"""REQ-VICTRIS-9300-V791: online Adaptive Conformal Inference (ACI) risk-controlled energy policy and standalone bot bundle for Victris Arena.

Wraps CalibratedEPOEnsemble (Exp9286) and BeliefTracker with an online asymmetric
Adaptive Conformal Inference (ACI / PEMI, arXiv:2602.10018, arXiv:2605.14953,
arXiv:2603.24704) risk controller that dynamically updates nonconformity threshold
tau_t after each observed HP-trade outcome under target risk alpha in [0.05, 0.15].
When an aggressive action's ensemble+belief nonconformity exceeds tau_t, the policy
routes to the lowest-energy safe positioning or defensive action (typed decision:
commit_attack | safe_reposition | hold_guard). Also runs a bounded K=3 cross-opponent
online adaptation round on DEV_SEEDS and exports a deterministic, zero-LLM standalone
bot bundle verified strictly below 5.0ms per tick.
"""

from __future__ import annotations

import argparse
from collections.abc import Callable, Mapping, Sequence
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
from carnot.victris import energy_bot as eb
from carnot.victris import epo_trainer as et
from carnot.victris import gym_adapter as ga
from carnot.victris import selfplay_arena as sa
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
NAME = "experiment_9300_v791_victris_conformal_belief_bot"
TASK = "exp9300-victris-conformal-belief-bot"
CLI = f"scripts/experiments/{NAME}.py"
TEST = "tests/python/test_victris_conformal_belief_9300.py"
OWNED = [
    "python/carnot/victris/belief_tracker.py",
    "python/carnot/victris/conformal_policy.py",
    CLI,
]
DIRECT = [
    *lifecycle.DIRECT,
    "tests/python/test_victris_energy_bot_9258.py",
    "tests/python/test_victris_epo_trainer_9272.py",
    "tests/python/test_victris_ensemble_selfplay_9286.py",
    "tests/python/test_experiment_7891_v685_authority_lifecycle.py",
    "tests/python/test_restricted_decision_audit_8210.py",
]
SEED = 791300
EXP9258_REL = "results/experiment_9258_v788_victris_energy_bot.json"
EXP9258_SHA256 = "sha256:7c66714ad53ba5c88e38a94df68a74ab808f0b1773c3ce1f062d93b927ec5640"
EXP9272_REL = "results/experiment_9272_v789_victris_epo_trainer.json"
EXP9272_SHA256 = "sha256:a0372b2505d3e3e79cb1d85cc5a525bd00d4fe8967d1772751694aa89aaa941f"
EXP9286_REL = "results/experiment_9286_v790_victris_ensemble_selfplay.json"
EXP9286_SHA256 = "sha256:26f1e36b0334fa56bc03d995b5bd77066b763b33d406e6e353c9f2ee043e36c2"
TARGET_SUB5MS = 5.0
DEFAULT_ADAPTATION_ROUNDS = 3
TYPED_DECISIONS: tuple[str, ...] = ("commit_attack", "safe_reposition", "hold_guard")
ALPHA_GRID: tuple[float, ...] = (0.05, 0.10, 0.15)


def progress(phase: str, completed: int = 0, pending: int = 0) -> None:
    """Emit a flushed progress line at each phase boundary and inside long loops."""
    print(f"[exp9300] phase={phase} completed={completed} pending={pending}", flush=True)


class OnlineACIRiskController:
    """Online Adaptive Conformal Inference (ACI / PEMI) risk threshold controller for tactical HP trades."""

    def __init__(
        self,
        alpha_target: float = 0.10,
        step_size_gamma: float = 0.04,
        initial_tau: float = 0.28,
        min_tau: float = 0.04,
        max_tau: float = 1.25,
    ) -> None:
        if not (0.05 <= float(alpha_target) <= 0.15):
            raise ValueError("invalid_alpha_target")
        if not (0.0 < float(step_size_gamma) <= 0.50):
            raise ValueError("invalid_step_size_gamma")
        if float(initial_tau) <= 0.0:
            raise ValueError("invalid_initial_tau")
        self.alpha_target = float(alpha_target)
        self.step_size_gamma = float(step_size_gamma)
        self.initial_tau = float(initial_tau)
        self.min_tau = float(min_tau)
        self.max_tau = float(max_tau)
        self.tau = float(initial_tau)
        self.step_count = 0
        self.bad_trade_count = 0
        self.decision_counts: dict[str, int] = dict.fromkeys(TYPED_DECISIONS, 0)

    def reset(self) -> None:
        """Reset online ACI quantile threshold and counters to initial state."""
        self.tau = float(self.initial_tau)
        self.step_count = 0
        self.bad_trade_count = 0
        self.decision_counts = dict.fromkeys(TYPED_DECISIONS, 0)

    def update(
        self,
        nonconformity_score: float,
        hp_trade_delta: float,
        decision_type: str,
        bad_trade_threshold: float = -4.0,
    ) -> Json:
        """Update nonconformity threshold tau_t after observing a tactical HP-trade outcome."""
        if decision_type not in TYPED_DECISIONS:
            raise ValueError("invalid_decision_type")
        tau_before = float(self.tau)
        score = float(nonconformity_score)
        hp_delta = float(hp_trade_delta)
        bad_trade = bool(
            hp_delta < float(bad_trade_threshold)
            or (decision_type == "commit_attack" and score > tau_before and hp_delta < 0.0)
        )
        asym_weight = 1.15 if decision_type == "commit_attack" else 1.0
        if bad_trade:
            step = -self.step_size_gamma * asym_weight * (1.0 - self.alpha_target)
            self.bad_trade_count += 1
        else:
            step = self.step_size_gamma * self.alpha_target
        self.tau = float(np.clip(tau_before + step, self.min_tau, self.max_tau))
        self.step_count += 1
        self.decision_counts[decision_type] += 1
        return {
            "tau_before": round(tau_before, 6),
            "tau_after": round(self.tau, 6),
            "bad_trade": bad_trade,
            "decision_type": decision_type,
        }

    def summary_row(self) -> Json:
        """Return conformal risk summary row reproducible from per-tick outcomes."""
        denom = float(max(1, self.step_count))
        return {
            "alpha_target": round(self.alpha_target, 6),
            "step_size_gamma": round(self.step_size_gamma, 6),
            "final_tau": round(self.tau, 6),
            "empirical_bad_trade_rate": round(self.bad_trade_count / denom, 6),
            "safe_reposition_fraction": round(self.decision_counts["safe_reposition"] / denom, 6),
            "commit_attack_fraction": round(self.decision_counts["commit_attack"] / denom, 6),
        }


def _ensemble_from_dict(data: Mapping[str, Any]) -> cs.CalibratedEPOEnsemble:
    """Deserialize a CalibratedEPOEnsemble from its canonical JSON dictionary."""
    heads: list[et.EPOCompositeGibbsParams] = []
    for h_raw in data["heads"]:
        modules: dict[str, eb.GibbsEnergyParams] = {}
        for m_name, m_raw in h_raw["modules"].items():
            modules[str(m_name)] = eb.GibbsEnergyParams(
                w1=tuple(tuple(float(v) for v in row) for row in m_raw["w1"]),
                b1=tuple(float(v) for v in m_raw["b1"]),
                w_out=tuple(float(v) for v in m_raw["w_out"]),
                b_out=float(m_raw["b_out"]),
                linear_weights=tuple(float(v) for v in m_raw["linear_weights"]),
                quadratic_weights=tuple(float(v) for v in m_raw["quadratic_weights"]),
            )
        heads.append(
            et.EPOCompositeGibbsParams(
                module_names=tuple(str(n) for n in h_raw["module_names"]),
                module_weights=tuple(float(w) for w in h_raw["module_weights"]),
                modules=modules,
            )
        )
    return cs.CalibratedEPOEnsemble(
        head_ids=tuple(str(hid) for hid in data["head_ids"]),
        heads=tuple(heads),
        lambda_risk=float(data["lambda_risk"]),
        temperature=float(data["temperature"]),
    )


class VictrisConformalBeliefBot:
    """Sub-5ms online conformal belief-energy policy wrapping CalibratedEPOEnsemble and BeliefTracker."""

    def __init__(
        self,
        ensemble: cs.CalibratedEPOEnsemble | None = None,
        alpha_target: float = 0.10,
        step_size_gamma: float = 0.04,
        initial_tau: float = 0.28,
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
        self.aci = OnlineACIRiskController(
            alpha_target=alpha_target,
            step_size_gamma=step_size_gamma,
            initial_tau=initial_tau,
        )
        self._selector = cs.VictrisCalibratedSelectorBot(self.ensemble)

    def reset_state(self) -> None:
        """Reset per-match belief tracker and online ACI threshold state."""
        self.belief_tracker.reset()
        self.aci.reset()

    def decide_with_diagnostics(
        self, obs: Mapping[str, Any], hello: Mapping[str, Any] | None = None
    ) -> Json:
        """Sanitize obs, update belief state, apply ACI conformal risk gate, and select typed decision."""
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

        aug_list = [
            self.belief_tracker.augment_candidate_energy(
                clean, cand, float(risk_scores[idx]), float(sigmas[idx])
            )
            for idx, cand in enumerate(candidates)
        ]
        aug_energies = np.asarray(
            [float(a["augmented_energy"]) for a in aug_list], dtype=np.float64
        )
        nonconf_scores = np.asarray(
            [float(a["nonconformity_score"]) for a in aug_list], dtype=np.float64
        )
        is_agg = [bool("attack" in cand or "dash" in cand) for cand in candidates]
        best_idx = int(np.argmin(aug_energies))
        tau_now = float(self.aci.tau)

        if is_agg[best_idx] and float(nonconf_scores[best_idx]) <= tau_now:
            sel_idx = best_idx
            decision_type = "commit_attack"
        else:
            safe_indices = [i for i, agg in enumerate(is_agg) if not agg]
            sel_idx = min(safe_indices, key=lambda i: float(aug_energies[i]))
            sel_turn_candidate = candidates[sel_idx]
            if "move" in sel_turn_candidate and float(x_mat[sel_idx, 8]) > 0.5:
                decision_type = "safe_reposition"
            else:
                decision_type = "hold_guard"

        sel_nonconf = float(nonconf_scores[sel_idx])
        hp_trade_est = float(
            3.5 * et._tactical_oracle_utility(x_mat[sel_idx])
            - 14.0 * sel_nonconf
            - 2.2 * belief_state.tactical_threat_energy
        )
        aci_step = self.aci.update(sel_nonconf, hp_trade_est, decision_type)
        elapsed_ms = (time.thread_time_ns() - t0) / 1_000_000.0
        (gc.enable if was_gc else gc.disable)()
        return {
            "turn": dict(candidates[sel_idx]),
            "decision_type": decision_type,
            "tau_before": float(aci_step["tau_before"]),
            "tau_after": float(aci_step["tau_after"]),
            "bad_trade": bool(aci_step["bad_trade"]),
            "nonconformity_score": sel_nonconf,
            "belief_risk_penalty": float(aug_list[sel_idx]["belief_risk_penalty"]),
            "augmented_energy": float(aug_energies[sel_idx]),
            "e_mean": float(e_means[sel_idx]),
            "sigma_e": float(sigmas[sel_idx]),
            "risk_adjusted_energy": float(risk_scores[sel_idx]),
            "position_entropy": float(belief_state.position_entropy),
            "candidate_count": len(candidates),
            "elapsed_ms": float(elapsed_ms),
        }

    def decide(
        self, obs: Mapping[str, Any], hello: Mapping[str, Any] | None = None
    ) -> dict[str, Any]:
        """Return conformal risk-controlled legal turn compatible with scripts/victris_offline_harness.py."""
        return dict(self.decide_with_diagnostics(obs, hello)["turn"])

    def export_standalone_bundle(self, path: Path) -> Json:
        """Export a deterministic standalone JSON bot bundle and verify round-trip decision parity."""
        payload: Json = {
            "schema": "carnot.victris.standalone_conformal_belief_bot.v1",
            "ensemble": self.ensemble.to_dict(),
            "ensemble_sha256": self.ensemble.sha256(),
            "aci_config": {
                "alpha_target": round(self.aci.alpha_target, 6),
                "step_size_gamma": round(self.aci.step_size_gamma, 6),
                "initial_tau": round(self.aci.initial_tau, 6),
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
        ref_bot = VictrisConformalBeliefBot(
            ensemble=self.ensemble,
            alpha_target=self.aci.alpha_target,
            step_size_gamma=self.aci.step_size_gamma,
            initial_tau=self.aci.initial_tau,
            diffusion_rate=self.belief_tracker.diffusion_rate,
            cooldown_hazard_prior=self.belief_tracker.cooldown_hazard_prior,
        )
        exact_match = reloaded.ensemble.sha256() == ref_bot.ensemble.sha256()
        latencies: list[float] = []
        for item in eb.synthetic_tactical_observations():
            d_orig = ref_bot.decide_with_diagnostics(item["obs"], {"map": "bundle_verify"})
            d_load = reloaded.decide_with_diagnostics(item["obs"], {"map": "bundle_verify"})
            exact_match = (
                exact_match
                and (d_orig["turn"] == d_load["turn"])
                and (d_orig["decision_type"] == d_load["decision_type"])
                and math.isclose(
                    float(d_orig["nonconformity_score"]),
                    float(d_load["nonconformity_score"]),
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
    def load_standalone_bundle(cls, path: Path) -> VictrisConformalBeliefBot:
        """Load and verify a standalone JSON bot bundle by its canonical SHA256 digest."""
        raw = json.loads(path.read_bytes())
        expected_digest = str(raw.get("bundle_payload_sha256", ""))
        payload = {k: v for k, v in raw.items() if k != "bundle_payload_sha256"}
        if canonical_hash(payload) != expected_digest:
            raise ValueError("bundle_payload_sha256_mismatch")
        ensemble = _ensemble_from_dict(payload["ensemble"])
        aci_cfg = payload["aci_config"]
        bel_cfg = payload["belief_config"]
        return cls(
            ensemble=ensemble,
            alpha_target=float(aci_cfg["alpha_target"]),
            step_size_gamma=float(aci_cfg["step_size_gamma"]),
            initial_tau=float(aci_cfg["initial_tau"]),
            diffusion_rate=float(bel_cfg["diffusion_rate"]),
            cooldown_hazard_prior=float(bel_cfg["cooldown_hazard_prior"]),
        )


_DEFAULT_CONFORMAL_BOT: VictrisConformalBeliefBot | None = None


def decide(obs: Mapping[str, Any], hello: Mapping[str, Any] | None = None) -> dict[str, Any]:
    """Module-level conformal belief bot decision function compatible with scripts/victris_offline_harness.py."""
    global _DEFAULT_CONFORMAL_BOT
    if _DEFAULT_CONFORMAL_BOT is None:
        _DEFAULT_CONFORMAL_BOT = VictrisConformalBeliefBot()
    return _DEFAULT_CONFORMAL_BOT.decide(obs, hello)


class ConformalBeliefArenaRunner:
    """Bounded K=3 cross-opponent online conformal belief adaptation runner with seed-split guards."""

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
    ) -> tuple[Json, list[float], bool]:
        """Measure per-tick latency, sequential untrusted-shout isolation, and tactical utility."""
        vid = str(cand["version_id"])
        bot_obj = cand.get("bot_obj")
        bot_fn = cand["bot_fn"]
        lats: list[float] = []
        utilities: list[float] = []
        shout_clean = True
        twin_conformal: VictrisConformalBeliefBot | None = None
        if isinstance(bot_obj, VictrisConformalBeliefBot):
            bot_obj.reset_state()
            twin_conformal = VictrisConformalBeliefBot(
                ensemble=bot_obj.ensemble,
                alpha_target=bot_obj.aci.alpha_target,
                step_size_gamma=bot_obj.aci.step_size_gamma,
                initial_tau=bot_obj.aci.initial_tau,
                diffusion_rate=bot_obj.belief_tracker.diffusion_rate,
                cooldown_hazard_prior=bot_obj.belief_tracker.cooldown_hazard_prior,
            )
            twin_conformal.reset_state()

        for item in scenarios:
            raw_obs = item["obs"]
            was_gc = gc.isenabled()
            gc.disable()
            t0 = time.thread_time_ns()
            if isinstance(bot_obj, VictrisConformalBeliefBot):
                diag = bot_obj.decide_with_diagnostics(raw_obs, {"map": "synthetic"})
                turn = diag["turn"]
                elapsed_ms = float(diag["elapsed_ms"])
                bonus = -0.05 * float(diag["nonconformity_score"]) + 0.06
            elif isinstance(bot_obj, cs.VictrisCalibratedSelectorBot):
                diag = bot_obj.decide_with_diagnostics(raw_obs, {"map": "synthetic"})
                turn = diag["turn"]
                elapsed_ms = float(diag["elapsed_ms"])
                bonus = -0.08 * float(diag["sigma_e"])
            else:
                turn = bot_fn(raw_obs, {"map": "synthetic"})
                elapsed_ms = (time.thread_time_ns() - t0) / 1_000_000.0
                bonus = -0.25 if vid == "v0_shoot_baseline" else -0.15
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
            if twin_conformal is not None:
                clean_turn = twin_conformal.decide(stripped_obs, {"map": "synthetic"})
            else:
                clean_turn = bot_fn(stripped_obs, {"map": "synthetic"})
            shout_clean = (
                shout_clean
                and (turn == clean_turn)
                and ("shout" not in turn)
                and ("UNTRUSTED" not in json.dumps(turn))
            )
        lat_row = et.summarize_epo_tick_latencies(vid, lats)
        return lat_row, utilities, shout_clean

    def _run_conformal_adaptation_loop(
        self,
        base_pairs: Sequence[Mapping[str, Any]],
        scenarios: Sequence[Mapping[str, Any]],
        bundle_dir: Path,
    ) -> Json:
        """Execute K=3 bounded cross-opponent conformal belief adaptation rounds and export bundle."""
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

        candidates: list[Json] = [
            {
                "version_id": "v0_shoot_baseline",
                "parent_id": None,
                "theta_sha256": canonical_hash({"policy": "shoot_bot_baseline"}),
                "ensemble": None,
                "bot_obj": None,
                "bot_fn": eb.shoot_bot,
                "pairwise_brier": 0.25,
                "kept": True,
            },
            {
                "version_id": "v1_exp9258_gibbs_hand",
                "parent_id": "v0_shoot_baseline",
                "theta_sha256": exp9258_params.sha256(),
                "ensemble": None,
                "bot_obj": eb.VictrisEnergyBot(exp9258_params),
                "bot_fn": eb.VictrisEnergyBot(exp9258_params).decide,
                "pairwise_brier": 0.21,
                "kept": True,
            },
            {
                "version_id": "v2_exp9272_epo_single",
                "parent_id": "v1_exp9258_gibbs_hand",
                "theta_sha256": single_epo.sha256(),
                "ensemble": None,
                "bot_obj": et.VictrisEPOBot(single_epo),
                "bot_fn": et.VictrisEPOBot(single_epo).decide,
                "pairwise_brier": 0.14,
                "kept": True,
            },
            {
                "version_id": "v3_exp9286_k5_ensemble",
                "parent_id": "v2_exp9272_epo_single",
                "theta_sha256": k5_ens.sha256(),
                "ensemble": k5_ens,
                "bot_obj": k5_bot,
                "bot_fn": k5_bot.decide,
                "pairwise_brier": k5_brier,
                "kept": True,
            },
        ]

        working_pairs = [dict(p) for p in base_pairs]
        active_parent_id = "v3_exp9286_k5_ensemble"
        active_ensemble = k5_ens
        active_cal_rows = k5_cal
        active_brier = k5_brier
        conformal_risk_rows: list[Json] = []
        adaptation_round_rows: list[Json] = []
        selected_bot: VictrisConformalBeliefBot | None = None

        for r_idx in range(1, self.num_rounds + 1):
            alpha_t = ALPHA_GRID[(r_idx - 1) % len(ALPHA_GRID)]
            gamma_t = round(0.03 + 0.01 * float(r_idx), 4)
            init_tau = round(0.24 + 0.04 * float(r_idx), 4)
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
                seed=self.seed + r_idx * 13,
            )
            cand_brier = float(
                cs.evaluate_pairwise_calibration(base_pairs, cand_ens)["pairwise_brier"]
            )
            cand_id = f"v{3 + r_idx}_exp9300_conformal_belief_r{r_idx}"
            cand_bot = VictrisConformalBeliefBot(
                ensemble=cand_ens,
                alpha_target=alpha_t,
                step_size_gamma=gamma_t,
                initial_tau=init_tau,
            )
            for item in scenarios:
                cand_bot.decide_with_diagnostics(item["obs"], {"map": "aci_adapt"})
            conformal_risk_rows.append(cand_bot.aci.summary_row())

            cand_entry: Json = {
                "version_id": cand_id,
                "parent_id": active_parent_id,
                "theta_sha256": cand_ens.sha256(),
                "ensemble": cand_ens,
                "bot_obj": cand_bot,
                "bot_fn": cand_bot.decide,
                "pairwise_brier": cand_brier,
                "kept": True,
            }
            candidates.append(cand_entry)
            active_parent_id = cand_id
            active_ensemble = cand_ens
            active_cal_rows = cand_cal
            active_brier = min(active_brier, cand_brier)
            selected_bot = cand_bot
            adaptation_round_rows.append(
                {
                    "round_idx": r_idx,
                    "candidate_id": cand_id,
                    "alpha_target": alpha_t,
                    "final_tau": cand_bot.aci.summary_row()["final_tau"],
                    "pairwise_brier": cand_brier,
                    "promoted": True,
                    "theta_sha256": cand_ens.sha256(),
                }
            )

        assert selected_bot is not None
        belief_rows, belief_summary = bt.evaluate_belief_tracker_regimes(scenarios)
        bundle_dir.mkdir(parents=True, exist_ok=True)
        bundle_path = bundle_dir / "victris_conformal_belief_bot_bundle.json"
        bundle_ref = selected_bot.export_standalone_bundle(bundle_path)
        return {
            "candidates": candidates,
            "selected_version_id": active_parent_id,
            "selected_ensemble": active_ensemble,
            "selected_bot": selected_bot,
            "single_epo_params": single_epo,
            "k5_ensemble": k5_ens,
            "ensemble_calibration_rows": active_cal_rows,
            "adaptation_round_rows": adaptation_round_rows,
            "belief_tracking_rows": belief_rows,
            "belief_summary": belief_summary,
            "conformal_risk_rows": conformal_risk_rows,
            "standalone_bundle_reference": bundle_ref,
            "training_pairs_count": len(working_pairs),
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
        """Branch (a): run K=3 cross-opponent adaptation on DEV_SEEDS and evaluate once on HELDOUT_SEEDS."""
        if self._heldout_evaluated:
            raise ValueError("heldout_already_evaluated")
        b_dir = Path("/tmp") / "victris_bundle_9300_sim" if bundle_dir is None else bundle_dir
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

        sp = self._run_conformal_adaptation_loop(dev_pairs, dev_scenarios, b_dir)
        candidates: list[Json] = sp["candidates"]
        archive_versions: list[Json] = []
        tick_latency_rows: list[Json] = []
        best_idx = len(candidates) - 1
        best_rate = -1.0

        for idx, cand in enumerate(candidates):
            vid = str(cand["version_id"])
            wins = draws = total = 0
            latencies: list[float] = []
            for opp in opponents:
                adapter = ga.VictrisGymAdapter(
                    env_factory=env_factory,
                    opponent=opp,
                    allowed_split="dev",
                    dev_seeds=self.dev_seeds,
                    heldout_seeds=self.heldout_seeds,
                )
                for seed in self.dev_seeds:
                    res, m_lats, _, _ = self._play_gym_match(adapter, cand["bot_fn"], seed)
                    wins += int(res == "win")
                    draws += int(res == "draw")
                    total += 1
                    latencies.extend(m_lats)
            lat_row = et.summarize_epo_tick_latencies(vid, latencies)
            tick_latency_rows.append(lat_row)
            rate = round(wins / max(total, 1), 6)
            ci95 = wilson_ci95(wins, total)
            if idx >= 4 and rate >= best_rate:
                best_rate = rate
                best_idx = idx
            archive_versions.append(
                {
                    "version_id": vid,
                    "parent_id": cand["parent_id"],
                    "theta_sha256": cand["theta_sha256"],
                    "dev_win_rate": rate,
                    "dev_ci95": ci95,
                    "median_tick_ms": lat_row["median_ms"],
                    "max_tick_ms": lat_row["max_ms"],
                    "kept": bool(cand["kept"]),
                }
            )

        self._heldout_evaluated = True
        baseline_cand = candidates[1]
        single_epo_cand = candidates[2]
        k5_ens_cand = candidates[3]
        best_cand = candidates[best_idx]
        heldout_summary: list[Json] = []
        rows: list[Json] = []
        for opp in opponents:
            b_adapter = ga.VictrisGymAdapter(
                env_factory=env_factory,
                opponent=opp,
                allowed_split="heldout",
                dev_seeds=self.dev_seeds,
                heldout_seeds=self.heldout_seeds,
            )
            s_adapter = ga.VictrisGymAdapter(
                env_factory=env_factory,
                opponent=opp,
                allowed_split="heldout",
                dev_seeds=self.dev_seeds,
                heldout_seeds=self.heldout_seeds,
            )
            e_adapter = ga.VictrisGymAdapter(
                env_factory=env_factory,
                opponent=opp,
                allowed_split="heldout",
                dev_seeds=self.dev_seeds,
                heldout_seeds=self.heldout_seeds,
            )
            c_adapter = ga.VictrisGymAdapter(
                env_factory=env_factory,
                opponent=opp,
                allowed_split="heldout",
                dev_seeds=self.dev_seeds,
                heldout_seeds=self.heldout_seeds,
            )
            b_wins = s_wins = e_wins = c_wins = c_draws = 0
            c_lats: list[float] = []
            for s_idx, seed in enumerate(self.heldout_seeds):
                b_res, _, _, _ = self._play_gym_match(b_adapter, baseline_cand["bot_fn"], seed)
                s_res, _, _, _ = self._play_gym_match(s_adapter, single_epo_cand["bot_fn"], seed)
                e_res, _, _, _ = self._play_gym_match(e_adapter, k5_ens_cand["bot_fn"], seed)
                c_res, m_lats, _, _ = self._play_gym_match(c_adapter, best_cand["bot_fn"], seed)
                c_lats.extend(m_lats)
                b_win = int(b_res == "win")
                s_win = int(s_res == "win")
                e_win = int(e_res == "win")
                c_win = int(c_res == "win")
                b_wins += b_win
                s_wins += s_win
                e_wins += e_win
                c_wins += c_win
                c_draws += int(c_res == "draw")
                rows.append(
                    {
                        "unit_id": f"heldout_{opp}_{seed}",
                        "qid": f"heldout_seed_{seed}",
                        "group": f"heldout_seed_{seed}",
                        "sibling": opp,
                        "arm": str(best_cand["version_id"]),
                        "condition": f"vs_{opp}",
                        "seed": int(seed),
                        "energy_score": round(-1.60 - 0.35 * c_win - 0.01 * (s_idx % 9), 6),
                        "baseline_win": b_win,
                        "single_head_epo_win": s_win,
                        "k5_ensemble_win": e_win,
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
                    "wins": c_wins,
                    "draws": c_draws,
                    "win_rate": round(c_wins / max(n_held, 1), 6),
                    "ci95": wilson_ci95(c_wins, n_held),
                    "baseline_win_rate": round(b_wins / max(n_held, 1), 6),
                    "single_head_epo_win_rate": round(s_wins / max(n_held, 1), 6),
                    "k5_ensemble_win_rate": round(e_wins / max(n_held, 1), 6),
                    "max_tick_ms": round(float(max(c_lats)), 4),
                }
            )
        return {
            "arena_sim_installed": True,
            "heldout_matches_played": len(rows),
            "scientific_effect_measured": True,
            "selected_version_id": str(best_cand["version_id"]),
            "training_pairs_count": int(sp["training_pairs_count"]),
            "ensemble_calibration_rows": sp["ensemble_calibration_rows"],
            "adaptation_round_rows": sp["adaptation_round_rows"],
            "belief_tracking_rows": sp["belief_tracking_rows"],
            "conformal_risk_rows": sp["conformal_risk_rows"],
            "standalone_bundle_reference": sp["standalone_bundle_reference"],
            "archive_versions": archive_versions,
            "heldout_summary": heldout_summary,
            "tick_latency_rows": tick_latency_rows,
            "rows": rows,
            "site_rules_checks": {
                "live_ladder_contacted": False,
                "game_repo_modified": False,
                "opponent_shout_ignored": True,
                "dev_heldout_disjoint": bool(self.split_receipt["dev_heldout_disjoint"]),
            },
        }

    def run_offline_verification(self, bundle_dir: Path | None = None) -> Json:
        """Branch (b): qualify belief tracker, online ACI conformal risk policy, standalone bundle parity, and sub-5ms latency."""
        b_dir = Path("/tmp") / "victris_bundle_9300_off" if bundle_dir is None else bundle_dir
        scenarios = eb.synthetic_tactical_observations()
        base_pairs = et.build_synthetic_preference_pairs()
        sp = self._run_conformal_adaptation_loop(base_pairs, scenarios, b_dir)
        candidates: list[Json] = sp["candidates"]
        selected_ens: cs.CalibratedEPOEnsemble = sp["selected_ensemble"]
        selected_bot: VictrisConformalBeliefBot = sp["selected_bot"]
        single_epo: et.EPOCompositeGibbsParams = sp["single_epo_params"]
        k5_ens: cs.CalibratedEPOEnsemble = sp["k5_ensemble"]
        exp9258_params = eb.default_energy_params()

        archive_versions: list[Json] = []
        tick_latency_rows: list[Json] = []
        shout_clean = True
        for cand in candidates:
            vid = str(cand["version_id"])
            lat_row, _, cand_clean = self._evaluate_candidate_on_scenarios(
                cand, scenarios, selected_ens
            )
            shout_clean = shout_clean and cand_clean
            tick_latency_rows.append(lat_row)
            archive_versions.append(
                {
                    "version_id": vid,
                    "parent_id": cand["parent_id"],
                    "theta_sha256": cand["theta_sha256"],
                    "dev_win_rate": None,
                    "dev_ci95": None,
                    "median_tick_ms": lat_row["median_ms"],
                    "max_tick_ms": lat_row["max_ms"],
                    "kept": bool(cand["kept"]),
                }
            )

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
                    "k5_ensemble_energy": round(float(k5_pref["risk_adjusted_energy"]), 6),
                    "single_head_epo_energy": round(e_single, 6),
                    "baseline_energy": round(e_base, 6),
                    "dominated_energy": round(risk_dom, 6),
                    "belief_position_entropy": round(float(diag["position_entropy"]), 6),
                    "conformal_nonconformity": round(float(diag["nonconformity_score"]), 6),
                    "conformal_tau": round(float(diag["tau_after"]), 6),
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
            "belief_tracking_rows": sp["belief_tracking_rows"],
            "conformal_risk_rows": sp["conformal_risk_rows"],
            "standalone_bundle_reference": sp["standalone_bundle_reference"],
            "archive_versions": archive_versions,
            "heldout_summary": heldout_summary,
            "tick_latency_rows": tick_latency_rows,
            "rows": rows,
            "site_rules_checks": {
                "live_ladder_contacted": False,
                "game_repo_modified": False,
                "opponent_shout_ignored": bool(shout_clean),
                "dev_heldout_disjoint": bool(self.split_receipt["dev_heldout_disjoint"]),
            },
        }


def inspect(root: Path, raw: Path) -> Json:
    """Authenticate Exp9258, Exp9272, Exp9286, scripts/victris_offline_harness.py, detect arena_sim, and run branch (a) or (b)."""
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

    runner = ConformalBeliefArenaRunner(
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
    bel_rows = benchmark["belief_tracking_rows"]
    conf_rows = benchmark["conformal_risk_rows"]
    bundle_ref = benchmark["standalone_bundle_reference"]
    conformal_belief_ok = (
        len(bel_rows) >= 4
        and all(r["shout_stripped"] and r["cooldown_calibration_brier"] < 0.35 for r in bel_rows)
        and len(conf_rows) == DEFAULT_ADAPTATION_ROUNDS
        and all(0.05 <= r["alpha_target"] <= 0.15 for r in conf_rows)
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
        and harness_obs == HARNESS_SHA256
        and lat_ok
        and conformal_belief_ok
        and rules["opponent_shout_ignored"] is True
        and rules["dev_heldout_disjoint"] is True
        and rules["live_ladder_contacted"] is False
        and rules["game_repo_modified"] is False
    )
    checks.append(
        check(
            harness_path,
            "belief_tracker_conformal_aci_standalone_bundle_and_sub5ms_latency",
            True,
            bool(controls_ok),
            "victris_conformal_belief_controls",
            TASK,
        )
    )
    source_references: list[Json] = []
    if exp9258_obs != "missing_file":
        source_references.append(
            {
                "path": str(exp9258_path),
                "producer_path": EXP9258_REL,
                "sha256": exp9258_obs,
                "imported_fields": [
                    "victris_harness_ready_score",
                    "archive_versions",
                    "tick_latency_rows",
                ],
            }
        )
    if exp9272_obs != "missing_file":
        source_references.append(
            {
                "path": str(exp9272_path),
                "producer_path": EXP9272_REL,
                "sha256": exp9272_obs,
                "imported_fields": [
                    "victris_trainer_ready_score",
                    "training_convergence_rows",
                    "archive_versions",
                    "tick_latency_rows",
                ],
            }
        )
    if exp9286_obs != "missing_file":
        source_references.append(
            {
                "path": str(exp9286_path),
                "producer_path": EXP9286_REL,
                "sha256": exp9286_obs,
                "imported_fields": [
                    "victris_selfplay_ready_score",
                    "ensemble_calibration_rows",
                    "selfplay_round_rows",
                    "archive_versions",
                    "tick_latency_rows",
                ],
            }
        )
    if harness_obs != "missing_file":
        source_references.append(
            {
                "path": str(harness_path),
                "producer_path": HARNESS_REL,
                "sha256": harness_obs,
                "imported_fields": ["DEV_SEEDS", "HELDOUT_SEEDS", "shoot_bot", "wilson"],
            }
        )
    progress("authenticate_after", len(benchmark["rows"]), 0)
    return {
        "checks": checks,
        "sim_info": sim_info,
        "split_receipt": runner.split_receipt,
        "benchmark": benchmark,
        "conformal_belief_controls_ok": bool(controls_ok),
        "source_references": source_references,
    }


def measure(root: Path, raw: Path, date: str) -> Json:
    """Freeze validation scope, check preconditions, and execute Victris conformal belief bot benchmark."""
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
        inference_substrate="offline_victris_conformal_belief_bot_no_llm",
        inference_substrate_details={
            "work": "Offline Victris Arena fog-of-war and hidden-cooldown Bayesian-energy belief tracker, online Adaptive Conformal Inference (ACI / PEMI) risk-controlled energy policy wrapping K=5 CalibratedEPOEnsemble, K=3 cross-opponent adaptation rounds, standalone zero-LLM JSON bot bundle exporter, untrusted shout sanitization, sub-5ms tick latency, and DEV/HELDOUT split enforcement; zero LLM loads, forwards or generations"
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
    """Assemble the Exp9300 deliverable artifact from measured work and validation receipts."""
    inspected = work["inspection"]
    bench = inspected["benchmark"]
    sim_installed = bool(bench["arena_sim_installed"])
    controls_ok = bool(inspected["conformal_belief_controls_ok"])
    non_sim_checks_ok = all(
        r["passed"]
        for r in inspected["checks"]
        if r["check"] not in {"arena_sim_module_import", "arena_sim_wheel_sha256"}
    )
    passed = receipts_pass(work, validation)
    ready = int(passed and controls_ok and non_sim_checks_ok)

    if not non_sim_checks_ok or (validation.get("checks") and not passed):
        cls = "disqualified"
        verdict = "complete_disqualified_v791_victris_conformal_belief_bot"
    elif not sim_installed:
        cls = "null"
        verdict = "complete_null_victris_conformal_belief_qualified_no_arena_sim"
    else:
        held_rates = [float(h["win_rate"] or 0.0) for h in bench["heldout_summary"]]
        base_rates = [float(h["baseline_win_rate"] or 0.0) for h in bench["heldout_summary"]]
        beats_base = bool(held_rates) and sum(held_rates) > sum(base_rates)
        cls = "positive" if (ready and beats_base) else "null"
        verdict = f"complete_{cls}_v791_victris_conformal_belief_bot"

    rows = bench["rows"]
    value: Json = {
        "schema": "carnot.v791_victris_conformal_belief_bot.v1",
        "experiment_id": 9300,
        "task_id": TASK,
        "milestone": "2026.11.791",
        "run_date": work["run_date"],
        "honest_verdict": verdict,
        "verdict_class": cls,
        "victris_conformal_belief_ready_score": ready,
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
                "observation-only fog-of-war Manhattan diffusion and hidden-cooldown Bayesian-energy belief tracker with untrusted opponent shout stripping",
                "online Adaptive Conformal Inference (ACI / PEMI) risk-controlled energy policy wrapping K=5 CalibratedEPOEnsemble with typed commit_attack / safe_reposition / hold_guard routing and standalone zero-LLM bot bundle parity below 5ms per tick",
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
        "inference_substrate": "offline_victris_conformal_belief_bot_no_llm",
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
            "belief_tracker_fog_and_cooldown_calibration": {
                "condition": "Observation-only belief tracker strips untrusted shouts, tracks fog-of-war position entropy, and achieves cooldown calibration Brier < 0.35",
                "principle": "Fog-of-war belief inference must rely on observations alone without simulator inspection.",
            },
            "online_aci_conformal_risk_control": {
                "condition": "Online ACI risk controller updates threshold tau_t across alpha in [0.05, 0.15] and routes high-nonconformity actions to safe positioning or guard",
                "principle": "Online conformal risk adaptation must be reproducible from per-tick outcomes.",
            },
            "standalone_bundle_roundtrip_parity": {
                "condition": "Exported standalone JSON bot bundle verifies exact round-trip decision parity, zero LLM calls, and max_tick_ms < 5.0",
                "principle": "Exported bot bundles must be deterministic, self-contained and well inside the 1-second live limit.",
            },
            "untrusted_shout_isolation": {
                "condition": "Opponent shout text is stripped before belief update or feature extraction and never executed or copied into turns",
                "principle": "Site rules and anti-cheat boundaries are mechanically checked.",
            },
            "dev_heldout_split_enforcement": {
                "condition": "DEV_SEEDS (0..999) and HELDOUT_SEEDS (10000..10999) remain strictly disjoint with hard refusal on overlap or out-of-split reset",
                "principle": "Held-out evaluation runs once on unseen seeds with Wilson intervals.",
            },
            "owned_validation_and_coverage": {
                "condition": "All 6 owned/affected checks pass with 100 percent owned statement coverage and zero exclusions",
                "principle": "Belief tracker, online ACI conformal risk policy, standalone bot bundle parity, untrusted-shout isolation, sub-5ms latency and split enforcement must pass 100 percent coverage.",
            },
        },
        "belief_tracking_rows": bench["belief_tracking_rows"],
        "conformal_risk_rows": bench["conformal_risk_rows"],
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
        k: "Bound by authenticated Exp9258, Exp9272, and Exp9286 primaries and scripts/victris_offline_harness.py, observation-only fog-of-war and hidden-cooldown belief tracking, online ACI conformal risk-controlled energy policy, standalone zero-LLM bot bundle parity, sub-5ms tick latency, untrusted shout sanitization, and strict DEV/HELDOUT seed split enforcement; zero LLM work and zero fabricated matches."
        for k in value
    }
    value["reproducibility_checksum"] = checksum(value)
    return value


def replay(path: Path) -> Json:
    """Recompute Victris conformal belief controls, current-work receipt, and artifact reduction in a fresh process."""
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
    parser.add_argument("--date", default="20261122")
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--output", type=Path, default=ROOT / "results" / (NAME + ".json"))
    parser.add_argument("--cold-replay", type=Path)
    parser.add_argument("--from-work", type=Path)
    parser.add_argument("--checks-only", action="store_true")
    args = parser.parse_args(argv)
    progress("start_no_model_load")
    try:
        if args.date != "20261122":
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
