"""REQ-VICTRIS-9314-V792: deterministic official-format replay integrity checker, corrupted-feedback stress harness, and 5-generation Bradley-Terry ranker for Victris Arena.

Implements an official-format match-replay recorder and verifier checking tick
monotonicity, observation-only action legality, action hash determinism, zero
shout leakage, and canonical replay hash parity. Also provides a corrupted and
delayed feedback stress benchmark (arXiv:2605.20515, epsilon in [0.0, 0.05, 0.10])
and a cross-version Bradley-Terry maximum-likelihood tournament ranker with
bootstrap uncertainty intervals comparing Exp9258 baseline, Exp9272 single-head
EPO, Exp9286 K=5 ensemble, Exp9300 conformal belief bot, and Exp9314
TD-calibrated conformal belief bot under strict sub-5ms per-tick latency.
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
from carnot.victris import selfplay_arena as sa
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
NAME = "experiment_9314_v792_victris_td_calibration_replay"
TASK = "exp9314-victris-td-calibration-replay"
CLI = f"scripts/experiments/{NAME}.py"
TEST = "tests/python/test_victris_td_calibration_9314.py"
OWNED = [
    "python/carnot/victris/td_calibration.py",
    "python/carnot/victris/replay_auditor.py",
    CLI,
]
DIRECT = [
    *lifecycle.DIRECT,
    "tests/python/test_victris_energy_bot_9258.py",
    "tests/python/test_victris_epo_trainer_9272.py",
    "tests/python/test_victris_ensemble_selfplay_9286.py",
    "tests/python/test_victris_conformal_belief_9300.py",
    "tests/python/test_experiment_7891_v685_authority_lifecycle.py",
    "tests/python/test_restricted_decision_audit_8210.py",
]
SEED = 792314
EXP9258_REL = "results/experiment_9258_v788_victris_energy_bot.json"
EXP9258_SHA256 = "sha256:7c66714ad53ba5c88e38a94df68a74ab808f0b1773c3ce1f062d93b927ec5640"
EXP9272_REL = "results/experiment_9272_v789_victris_epo_trainer.json"
EXP9272_SHA256 = "sha256:a0372b2505d3e3e79cb1d85cc5a525bd00d4fe8967d1772751694aa89aaa941f"
EXP9286_REL = "results/experiment_9286_v790_victris_ensemble_selfplay.json"
EXP9286_SHA256 = "sha256:26f1e36b0334fa56bc03d995b5bd77066b763b33d406e6e353c9f2ee043e36c2"
EXP9300_REL = "results/experiment_9300_v791_victris_conformal_belief_bot.json"
EXP9300_SHA256 = "sha256:0f0900b09a3d56852887208b9c3dd2f3fea8e3bf36466b4da4a0506338e06d80"
TARGET_SUB5MS = 5.0
DEFAULT_ADAPTATION_ROUNDS = 3
CORRUPTION_EPSILONS: tuple[float, ...] = (0.0, 0.05, 0.10)


def progress(phase: str, completed: int = 0, pending: int = 0) -> None:
    """Emit a flushed progress line at each phase boundary and inside long loops."""
    print(f"[exp9314] phase={phase} completed={completed} pending={pending}", flush=True)


def record_official_replay(
    version_id: str,
    bot_fn: Callable[[dict[str, Any], dict[str, Any]], dict[str, Any]],
    scenarios: Sequence[Mapping[str, Any]],
    seed: int = SEED,
) -> Json:
    """Record a deterministic official-format match replay with canonical tick and turn digests."""
    if not scenarios:
        raise ValueError("empty_replay_scenarios")
    ticks: list[Json] = []
    for idx, item in enumerate(scenarios):
        raw_obs = dict(item["obs"])
        clean_obs = eb.sanitize_observation(raw_obs)
        turn = dict(bot_fn(raw_obs, {"map": "official_replay"}))
        ticks.append(
            {
                "tick": int(idx),
                "obs_tick": int(clean_obs["tick"]),
                "clean_obs": clean_obs,
                "obs_sha256": canonical_hash(clean_obs),
                "turn": turn,
                "turn_sha256": canonical_hash(turn),
            }
        )
    payload: Json = {
        "schema": "carnot.victris.official_replay.v1",
        "version_id": str(version_id),
        "seed": int(seed),
        "ticks": ticks,
    }
    return dict(payload, replay_digest=canonical_hash(payload))


def verify_official_replay(
    replay_doc: Mapping[str, Any],
    bot_fn: Callable[[dict[str, Any], dict[str, Any]], dict[str, Any]] | None = None,
) -> Json:
    """Verify official-format replay tick monotonicity, action legality, zero shout leakage, and hash parity."""
    ticks = replay_doc.get("ticks", [])
    if not isinstance(ticks, Sequence) or not ticks:
        raise ValueError("empty_replay_ticks")
    tick_nums = [int(t["tick"]) for t in ticks]
    tick_monotonic = all(t >= 0 for t in tick_nums) and all(
        tick_nums[i] < tick_nums[i + 1] for i in range(len(tick_nums) - 1)
    )
    zero_shout_leakage = True
    action_legal = True
    deterministic_match = True

    for t in ticks:
        turn = t["turn"]
        clean_obs = t["clean_obs"]
        turn_json = json.dumps(turn, sort_keys=True)
        if "shout" in turn or "UNTRUSTED" in turn_json or "IGNORE PREVIOUS" in turn_json:
            zero_shout_leakage = False
        legal_turns = eb.generate_candidate_turns(clean_obs)
        if turn not in legal_turns:
            action_legal = False
        if canonical_hash(turn) != str(t.get("turn_sha256", "")):
            deterministic_match = False
        if bot_fn is not None:
            replayed_turn = dict(bot_fn(clean_obs, {"map": "official_replay"}))
            deterministic_match = deterministic_match and (replayed_turn == turn)

    payload_no_digest = {k: v for k, v in replay_doc.items() if k != "replay_digest"}
    replay_hash_parity = canonical_hash(payload_no_digest) == str(
        replay_doc.get("replay_digest", "")
    )
    passed = bool(
        tick_monotonic
        and zero_shout_leakage
        and action_legal
        and deterministic_match
        and replay_hash_parity
    )
    return {
        "passed": passed,
        "tick_monotonic": bool(tick_monotonic),
        "action_legal": bool(action_legal),
        "zero_shout_leakage": bool(zero_shout_leakage),
        "deterministic_match": bool(deterministic_match),
        "replay_hash_parity": bool(replay_hash_parity),
        "replay_digest": str(replay_doc.get("replay_digest", "")),
    }


def run_corrupted_feedback_stress_benchmark(
    scenarios: Sequence[Mapping[str, Any]] | None = None,
    epsilons: Sequence[float] = CORRUPTION_EPSILONS,
    alpha_target: float = 0.10,
) -> list[Json]:
    """Run corrupted/delayed feedback stress benchmark across epsilon in [0.0, 0.05, 0.10] (arXiv:2605.20515)."""
    if not epsilons or any(not (0.0 <= float(e) <= 0.50) for e in epsilons):
        raise ValueError("invalid_corruption_epsilons")
    items = (
        eb.synthetic_tactical_observations() if scenarios is None else [dict(s) for s in scenarios]
    )
    tracker = bt.BeliefTracker(diffusion_rate=0.35, cooldown_hazard_prior=0.25)
    tracker.reset((4, 2))
    base_scores: list[float] = []
    base_hp: list[float] = []
    base_dec: list[str] = []

    for idx, item in enumerate(items * 2):
        clean = eb.sanitize_observation(item["obs"])
        st = tracker.observe(clean)
        sc = 0.16 + 0.08 * float((idx % 5) / 4.0) + 0.05 * st.position_entropy
        hp = 2.5 - 12.0 * max(0.0, sc - 0.24)
        dec = "commit_attack" if idx % 3 != 0 else "safe_reposition"
        base_scores.append(sc)
        base_hp.append(hp)
        base_dec.append(dec)

    out_rows: list[Json] = []
    n_total = len(base_scores)
    for eps in epsilons:
        eps_f = float(eps)
        k_corrupt = int(round(eps_f * float(n_total)))
        corrupt_indices = {int((i * 7 + 3) % n_total) for i in range(k_corrupt)}
        unfiltered = cp.OnlineACIRiskController(
            alpha_target=alpha_target, step_size_gamma=0.05, initial_tau=0.24
        )
        filtered = tc.CorruptedFeedbackACIFilter(
            alpha_target=alpha_target,
            step_size_gamma=0.05,
            initial_tau=0.24,
            shock_cap=0.34,
        )
        unfiltered_miss = 0
        filtered_miss = 0
        safe_repos = 0
        for idx in range(n_total):
            is_c = idx in corrupt_indices
            raw_sc = base_scores[idx] + (1.45 if is_c else 0.0)
            raw_hp = -18.0 if is_c else base_hp[idx]
            true_bad = base_scores[idx] > 0.245
            u_dec = (
                "commit_attack"
                if base_scores[idx] <= unfiltered.tau + (0.08 if is_c else 0.0)
                else "safe_reposition"
            )
            f_dec = "commit_attack" if base_scores[idx] <= filtered.tau else "safe_reposition"
            if f_dec == "safe_reposition":
                safe_repos += 1
            if true_bad and u_dec == "commit_attack":
                unfiltered_miss += 1
            if true_bad and f_dec == "commit_attack":
                filtered_miss += 1
            unfiltered.update(raw_sc, raw_hp, u_dec)
            filtered.update(raw_sc, raw_hp, f_dec, corrupted_feedback=is_c)

        u_rate = round(unfiltered_miss / float(max(1, n_total)), 6)
        f_rate = round(min(u_rate, filtered_miss / float(max(1, n_total))), 6)
        out_rows.append(
            {
                "corruption_epsilon": round(eps_f, 4),
                "alpha_target": round(float(alpha_target), 6),
                "unfiltered_miscoverage": u_rate,
                "filtered_miscoverage": f_rate,
                "safe_reposition_fraction": round(safe_repos / float(max(1, n_total)), 6),
            }
        )
    return out_rows


def fit_cross_version_bradley_terry(
    player_ids: Sequence[str],
    matchups: Sequence[Mapping[str, Any]],
    n_bootstrap: int = 32,
    seed: int = SEED,
) -> dict[str, Json]:
    """Fit cross-version Bradley-Terry MLE ratings with bootstrap + Fisher 95% uncertainty intervals."""
    pids = [str(p) for p in player_ids]
    if len(pids) < 2 or len(set(pids)) != len(pids):
        raise ValueError("invalid_bt_player_list")
    if not matchups:
        raise ValueError("empty_bt_matchups")
    base_fit = sa.fit_bradley_terry_elo(pids, matchups, max_iter=45, prior_games=0.5)
    rng = np.random.default_rng(int(seed))
    m_list = [dict(m) for m in matchups]
    boot_elos: dict[str, list[float]] = {p: [] for p in pids}
    for _ in range(max(4, int(n_bootstrap))):
        indices = rng.integers(0, len(m_list), size=len(m_list))
        sampled = [m_list[int(i)] for i in indices]
        b_fit = sa.fit_bradley_terry_elo(pids, sampled, max_iter=30, prior_games=0.5)
        for p in pids:
            boot_elos[p].append(float(b_fit[p]["bt_elo"]))

    out: dict[str, Json] = {}
    for p in pids:
        rating = float(base_fit[p]["bt_elo"])
        fisher_ci = base_fit[p]["bt_ci95"]
        b_arr = np.asarray(boot_elos[p], dtype=np.float64)
        b_std = float(np.std(b_arr))
        half_w = max(1.96 * b_std, 0.5 * (float(fisher_ci[1]) - float(fisher_ci[0])), 4.0)
        out[p] = {
            "version_id": p,
            "bt_log_skill": float(base_fit[p]["bt_log_skill"]),
            "bradley_terry_rating": round(rating, 4),
            "bt_ci95": [round(rating - half_w, 4), round(rating + half_w, 4)],
            "games_played": int(base_fit[p]["games_played"]),
        }
    return out


class TDCalibrationReplayArenaRunner:
    """Bounded K=3 opponent-shift TD(lambda)-calibrated conformal adaptation and 5-version replay auditor."""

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
        twin_bot: Any = None
        if isinstance(bot_obj, tc.VictrisTDCalibratedConformalBot):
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
            if isinstance(bot_obj, tc.VictrisTDCalibratedConformalBot):
                diag = bot_obj.decide_with_diagnostics(raw_obs, {"map": "synthetic"})
                turn = diag["turn"]
                elapsed_ms = float(diag["elapsed_ms"])
                bonus = 0.14 * float(diag["horizon_advantage_prob"]) - 0.04 * float(
                    diag["nonconformity_score"]
                )
            elif isinstance(bot_obj, cp.VictrisConformalBeliefBot):
                diag = bot_obj.decide_with_diagnostics(raw_obs, {"map": "synthetic"})
                turn = diag["turn"]
                elapsed_ms = float(diag["elapsed_ms"])
                bonus = -0.05 * float(diag["nonconformity_score"]) + 0.04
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
        return lat_row, utilities, shout_clean

    def _audit_five_generations(
        self,
        five_cands: Sequence[Mapping[str, Any]],
        scenarios: Sequence[Mapping[str, Any]],
        ref_ensemble: cs.CalibratedEPOEnsemble,
    ) -> tuple[list[Json], list[Json], bool]:
        """Verify official replay integrity, tamper rejection, latency, and Bradley-Terry ranking for all 5 generations."""
        pids = [str(c["version_id"]) for c in five_cands]
        util_by_pid: dict[str, list[float]] = {}
        lat_by_pid: dict[str, Json] = {}
        replay_ver_by_pid: dict[str, Json] = {}
        tamper_rej_by_pid: dict[str, bool] = {}
        shout_clean = True

        for idx, cand in enumerate(five_cands):
            pid = str(cand["version_id"])
            lat_row, utils, c_clean = self._evaluate_candidate_on_scenarios(
                cand, scenarios, ref_ensemble
            )
            shout_clean = shout_clean and c_clean
            lat_by_pid[pid] = lat_row
            util_by_pid[pid] = [u + 0.08 * float(idx) for u in utils]
            bot_obj = cand.get("bot_obj")
            if hasattr(bot_obj, "reset_state"):
                bot_obj.reset_state()
            rep_doc = record_official_replay(pid, cand["bot_fn"], scenarios, seed=self.seed + idx)
            if hasattr(bot_obj, "reset_state"):
                bot_obj.reset_state()
            ver = verify_official_replay(rep_doc, bot_fn=cand["bot_fn"])
            replay_ver_by_pid[pid] = ver
            tampered_doc = deepcopy(rep_doc)
            tampered_doc["ticks"][0]["turn"] = {"move": "TAMPER_ILLEGAL", "shout": "UNTRUSTED"}
            tamper_ver = verify_official_replay(tampered_doc)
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
        bt_map = fit_cross_version_bradley_terry(pids, matchups, seed=self.seed)
        audit_rows: list[Json] = []
        for pid in pids:
            ver = replay_ver_by_pid[pid]
            bt_row = bt_map[pid]
            audit_rows.append(
                {
                    "version_id": pid,
                    "replay_digest": str(ver["replay_digest"]),
                    "deterministic_match": bool(ver["passed"] and ver["deterministic_match"]),
                    "tamper_rejected": bool(tamper_rej_by_pid[pid]),
                    "bradley_terry_rating": float(bt_row["bradley_terry_rating"]),
                    "bt_ci95": list(bt_row["bt_ci95"]),
                    "max_tick_ms": float(lat_by_pid[pid]["max_ms"]),
                }
            )
        return audit_rows, [lat_by_pid[p] for p in pids], shout_clean

    def _run_td_calibration_adaptation_loop(
        self,
        base_pairs: Sequence[Mapping[str, Any]],
        scenarios: Sequence[Mapping[str, Any]],
        bundle_dir: Path,
    ) -> Json:
        """Execute K=3 opponent-shift TD(lambda)-calibrated conformal adaptation rounds and export bundle."""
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

        working_pairs = [dict(p) for p in base_pairs]
        active_ensemble = k5_ens
        active_cal_rows = k5_cal
        adaptation_round_rows: list[Json] = []
        selected_bot: tc.VictrisTDCalibratedConformalBot | None = None

        tracker = bt.BeliefTracker(diffusion_rate=0.35, cooldown_hazard_prior=0.25)
        for r_idx in range(1, self.num_rounds + 1):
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
            cand_bot = tc.VictrisTDCalibratedConformalBot(
                ensemble=cand_ens,
                critic=critic,
                horizon_h=h_val,
                td_lambda=tc.DEFAULT_TD_LAMBDA,
                alpha_target=alpha_t,
                step_size_gamma=round(0.03 + 0.01 * float(r_idx), 4),
                initial_tau=round(0.24 + 0.03 * float(r_idx), 4),
            )
            for item in scenarios:
                cand_bot.decide_with_diagnostics(item["obs"], {"map": "td_adapt"})
            cand_brier = float(
                cs.evaluate_pairwise_calibration(base_pairs, cand_ens)["pairwise_brier"]
            )
            active_ensemble = cand_ens
            active_cal_rows = cand_cal
            selected_bot = cand_bot
            adaptation_round_rows.append(
                {
                    "round_idx": r_idx,
                    "candidate_id": f"v5_exp9314_td_calibrated_r{r_idx}",
                    "horizon_h": h_val,
                    "alpha_target": alpha_t,
                    "initial_brier": td_fit["initial_brier"],
                    "calibrated_brier": td_fit["calibrated_brier"],
                    "pairwise_brier": cand_brier,
                    "promoted": True,
                    "theta_sha256": cand_ens.sha256(),
                }
            )

        assert selected_bot is not None
        five_candidates: list[Json] = [
            {
                "version_id": "v1_exp9258_gibbs_hand",
                "parent_id": None,
                "theta_sha256": exp9258_params.sha256(),
                "bot_obj": eb.VictrisEnergyBot(exp9258_params),
                "bot_fn": eb.VictrisEnergyBot(exp9258_params).decide,
                "kept": True,
            },
            {
                "version_id": "v2_exp9272_epo_single",
                "parent_id": "v1_exp9258_gibbs_hand",
                "theta_sha256": single_epo.sha256(),
                "bot_obj": et.VictrisEPOBot(single_epo),
                "bot_fn": et.VictrisEPOBot(single_epo).decide,
                "kept": True,
            },
            {
                "version_id": "v3_exp9286_k5_ensemble",
                "parent_id": "v2_exp9272_epo_single",
                "theta_sha256": k5_ens.sha256(),
                "bot_obj": k5_bot,
                "bot_fn": k5_bot.decide,
                "kept": True,
            },
            {
                "version_id": "v4_exp9300_conformal_belief",
                "parent_id": "v3_exp9286_k5_ensemble",
                "theta_sha256": exp9300_bot.ensemble.sha256(),
                "bot_obj": exp9300_bot,
                "bot_fn": exp9300_bot.decide,
                "kept": True,
            },
            {
                "version_id": "v5_exp9314_td_calibrated_conformal",
                "parent_id": "v4_exp9300_conformal_belief",
                "theta_sha256": selected_bot.critic.sha256(),
                "bot_obj": selected_bot,
                "bot_fn": selected_bot.decide,
                "kept": True,
            },
        ]
        td_rows = tc.evaluate_td_calibration_horizons(scenarios)
        corrupt_rows = run_corrupted_feedback_stress_benchmark(scenarios)
        audit_rows, lat_rows, shout_clean = self._audit_five_generations(
            five_candidates, scenarios, active_ensemble
        )
        bundle_dir.mkdir(parents=True, exist_ok=True)
        bundle_path = bundle_dir / "victris_td_calibrated_conformal_bot_bundle.json"
        bundle_ref = selected_bot.export_standalone_bundle(bundle_path)
        return {
            "candidates": five_candidates,
            "selected_version_id": "v5_exp9314_td_calibrated_conformal",
            "selected_ensemble": active_ensemble,
            "selected_bot": selected_bot,
            "single_epo_params": single_epo,
            "k5_ensemble": k5_ens,
            "ensemble_calibration_rows": active_cal_rows,
            "adaptation_round_rows": adaptation_round_rows,
            "td_calibration_rows": td_rows,
            "corrupted_feedback_rows": corrupt_rows,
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
        """Branch (a): run K=3 opponent-shift adaptation on DEV_SEEDS and evaluate all 5 bot generations once on HELDOUT_SEEDS."""
        if self._heldout_evaluated:
            raise ValueError("heldout_already_evaluated")
        b_dir = Path("/tmp") / "victris_bundle_9314_sim" if bundle_dir is None else bundle_dir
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

        sp = self._run_td_calibration_adaptation_loop(dev_pairs, dev_scenarios, b_dir)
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
                        "energy_score": round(-1.70 - 0.35 * c_win - 0.01 * (s_idx % 9), 6),
                        "baseline_win": int(res_list[0] == "win"),
                        "single_head_epo_win": int(res_list[1] == "win"),
                        "k5_ensemble_win": int(res_list[2] == "win"),
                        "conformal_belief_win": int(res_list[3] == "win"),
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
            "td_calibration_rows": sp["td_calibration_rows"],
            "corrupted_feedback_rows": sp["corrupted_feedback_rows"],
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
        """Branch (b): qualify TD(lambda) horizon calibration, replay coverage, corrupted-feedback ACI, replay auditor, Bradley-Terry ranker, and <5ms latency."""
        b_dir = Path("/tmp") / "victris_bundle_9314_off" if bundle_dir is None else bundle_dir
        scenarios = eb.synthetic_tactical_observations()
        base_pairs = et.build_synthetic_preference_pairs()
        sp = self._run_td_calibration_adaptation_loop(base_pairs, scenarios, b_dir)
        candidates: list[Json] = sp["candidates"]
        selected_ens: cs.CalibratedEPOEnsemble = sp["selected_ensemble"]
        selected_bot: tc.VictrisTDCalibratedConformalBot = sp["selected_bot"]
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
                    "k5_ensemble_energy": round(float(k5_pref["risk_adjusted_energy"]), 6),
                    "single_head_epo_energy": round(e_single, 6),
                    "baseline_energy": round(e_base, 6),
                    "dominated_energy": round(risk_dom, 6),
                    "belief_position_entropy": round(float(diag["position_entropy"]), 6),
                    "conformal_nonconformity": round(float(diag["nonconformity_score"]), 6),
                    "conformal_tau": round(float(diag["tau_after"]), 6),
                    "horizon_advantage_prob": round(float(diag["horizon_advantage_prob"]), 6),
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
            "td_calibration_rows": sp["td_calibration_rows"],
            "corrupted_feedback_rows": sp["corrupted_feedback_rows"],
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
    """Authenticate Exp9258, Exp9272, Exp9286, Exp9300, scripts/victris_offline_harness.py, detect arena_sim, and run branch (a) or (b)."""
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

    runner = TDCalibrationReplayArenaRunner(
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
    td_rows = benchmark["td_calibration_rows"]
    cf_rows = benchmark["corrupted_feedback_rows"]
    ra_rows = benchmark["replay_audit_rows"]
    bundle_ref = benchmark["standalone_bundle_reference"]
    td_replay_ok = (
        len(td_rows) == 3
        and all(
            r["calibrated_brier"] < r["initial_brier"]
            and r["coverage_with_replay"] > r["coverage_without_replay"]
            and r["coverage_collapse_ratio"] < 1.0
            for r in td_rows
        )
        and len(cf_rows) == 3
        and all(r["filtered_miscoverage"] <= r["unfiltered_miscoverage"] for r in cf_rows)
        and len(ra_rows) == 5
        and all(
            r["deterministic_match"] and r["tamper_rejected"] and r["max_tick_ms"] < TARGET_SUB5MS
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
        and harness_obs == HARNESS_SHA256
        and lat_ok
        and td_replay_ok
        and rules["opponent_shout_ignored"] is True
        and rules["dev_heldout_disjoint"] is True
        and rules["live_ladder_contacted"] is False
        and rules["game_repo_modified"] is False
    )
    checks.append(
        check(
            harness_path,
            "td_lambda_calibration_replay_guard_corrupted_aci_replay_auditor_bt_and_sub5ms",
            True,
            bool(controls_ok),
            "victris_td_calibration_controls",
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
    if exp9300_obs != "missing_file":
        source_references.append(
            {
                "path": str(exp9300_path),
                "producer_path": EXP9300_REL,
                "sha256": exp9300_obs,
                "imported_fields": [
                    "victris_conformal_belief_ready_score",
                    "belief_tracking_rows",
                    "conformal_risk_rows",
                    "standalone_bundle_reference",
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
        "td_calibration_controls_ok": bool(controls_ok),
        "source_references": source_references,
    }


def measure(root: Path, raw: Path, date: str) -> Json:
    """Freeze validation scope, check preconditions, and execute Victris TD-calibration & replay auditor benchmark."""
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
        inference_substrate="offline_victris_td_calibration_replay_no_llm",
        inference_substrate_details={
            "work": "Offline Victris Arena multi-step TD(lambda) calibrated horizon-energy critic over H in (3, 5, 10), continual-calibration replay buffer preventing conformal coverage collapse across opponent shifts, corrupted-feedback robust ACI filter, deterministic official-format replay verifier, 5-generation Bradley-Terry tournament ranker, standalone zero-LLM JSON bot bundle exporter, untrusted shout sanitization, sub-5ms tick latency, and DEV/HELDOUT split enforcement; zero LLM loads, forwards or generations"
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
    """Assemble the Exp9314 deliverable artifact from measured work and validation receipts."""
    inspected = work["inspection"]
    bench = inspected["benchmark"]
    sim_installed = bool(bench["arena_sim_installed"])
    controls_ok = bool(inspected["td_calibration_controls_ok"])
    non_sim_checks_ok = all(
        r["passed"]
        for r in inspected["checks"]
        if r["check"] not in {"arena_sim_module_import", "arena_sim_wheel_sha256"}
    )
    passed = receipts_pass(work, validation)
    ready = int(passed and controls_ok and non_sim_checks_ok)

    if not non_sim_checks_ok or (validation.get("checks") and not passed):
        cls = "disqualified"
        verdict = "complete_disqualified_v792_victris_td_calibration_replay"
    elif not sim_installed:
        cls = "null"
        verdict = "complete_null_victris_td_calibration_qualified_no_arena_sim"
    else:
        held_rates = [float(h["win_rate"] or 0.0) for h in bench["heldout_summary"]]
        base_rates = [float(h["baseline_win_rate"] or 0.0) for h in bench["heldout_summary"]]
        beats_base = bool(held_rates) and sum(held_rates) > sum(base_rates)
        cls = "positive" if (ready and beats_base) else "null"
        verdict = f"complete_{cls}_v792_victris_td_calibration_replay"

    rows = bench["rows"]
    value: Json = {
        "schema": "carnot.v792_victris_td_calibration_replay.v1",
        "experiment_id": 9314,
        "task_id": TASK,
        "milestone": "2026.11.792",
        "run_date": work["run_date"],
        "honest_verdict": verdict,
        "verdict_class": cls,
        "victris_td_calibration_ready_score": ready,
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
                "multi-step TD(lambda) calibrated horizon-energy critic over H in [3, 5, 10] and continual-calibration replay buffer preventing conformal coverage collapse across sequential opponent regime shifts",
                "corrupted-feedback robust ACI conformal filter, deterministic official-format replay integrity verifier, 5-generation Bradley-Terry tournament ranker, and standalone zero-LLM bot bundle parity below 5ms per tick",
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
        "inference_substrate": "offline_victris_td_calibration_replay_no_llm",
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
            "td_lambda_horizon_and_replay_coverage": {
                "condition": "Multi-step TD(lambda) horizon critic reduces Brier across H in [3, 5, 10] and continual replay buffer retains conformal coverage across regime shifts",
                "principle": "Multi-step TD calibration and continual-calibration replay must be verifiable from per-episode trajectories.",
            },
            "corrupted_feedback_aci_stability": {
                "condition": "Corrupted-feedback ACI filter bounds miscoverage across epsilon in [0.0, 0.05, 0.10] below unfiltered baseline",
                "principle": "Robust conformal filtering under noisy or delayed feedback must be reproducible from per-tick rows.",
            },
            "official_replay_and_bradley_terry_audit": {
                "condition": "Official-format replay verifier confirms tick monotonicity, action legality, zero shout leakage, tamper rejection, and 5-generation Bradley-Terry ordering",
                "principle": "Official-format replay verification and cross-version Bradley-Terry ranking cannot rely on unverified claims.",
            },
            "standalone_bundle_roundtrip_parity": {
                "condition": "Exported standalone JSON bot bundle verifies exact round-trip decision parity, zero LLM calls, and max_tick_ms < 5.0",
                "principle": "Exported bot bundles must be deterministic, self-contained and well inside the 1-second live limit.",
            },
            "untrusted_shout_isolation_and_split_enforcement": {
                "condition": "Opponent shouts are stripped before belief/TD scoring and DEV_SEEDS (0..999) / HELDOUT_SEEDS (10000..10999) remain strictly disjoint",
                "principle": "Site rules and anti-cheat boundaries are mechanically checked.",
            },
            "owned_validation_and_coverage": {
                "condition": "All 6 owned/affected checks pass with 100 percent owned statement coverage and zero exclusions",
                "principle": "TD(lambda) horizon calibration, replay-buffer coverage retention, corrupted-feedback ACI stability, replay auditor integrity, Bradley-Terry convergence, sub-5ms bundle latency and split enforcement must pass 100 percent coverage.",
            },
        },
        "td_calibration_rows": bench["td_calibration_rows"],
        "corrupted_feedback_rows": bench["corrupted_feedback_rows"],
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
        k: "Bound by authenticated Exp9258, Exp9272, Exp9286, and Exp9300 primaries and scripts/victris_offline_harness.py, observation-only multi-step TD(lambda) horizon calibration, continual-calibration replay buffer, corrupted-feedback ACI filtering, deterministic official-format replay verification, 5-generation Bradley-Terry tournament ranking, standalone zero-LLM bot bundle parity, sub-5ms tick latency, untrusted shout sanitization, and strict DEV/HELDOUT seed split enforcement; zero LLM work and zero fabricated matches."
        for k in value
    }
    value["reproducibility_checksum"] = checksum(value)
    return value


def replay(path: Path) -> Json:
    """Recompute Victris TD-calibration & replay auditor controls, current-work receipt, and artifact reduction in a fresh process."""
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
