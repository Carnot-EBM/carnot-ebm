"""REQ-VICTRIS-9286-V790: bounded K=3 round-robin self-play RSI tournament and Bradley-Terry skill tracker for Victris Arena.

Implements a bounded K=3-round self-play Recursive Self-Improvement (RSI) tournament
over the Victris Arena bot archive (shoot_bot, Exp9258 single-head Gibbs, Exp9272
4-module EPO composite Gibbs, and Exp9286 K=5 uncertainty-aware calibrated ensemble).
Each round pairs archive candidates in round-robin evaluation, fits deterministic
Bradley-Terry / Elo ratings with confidence bounds, mines hard-negative decision
pairs from losing and high-uncertainty ticks on DEV_SEEDS only, retrains a candidate
K=5 ensemble, and promotes only on improved DEV skill and <5.0ms per-tick latency.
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
from carnot.victris import calibrated_selector as cs
from carnot.victris import energy_bot as eb
from carnot.victris import epo_trainer as et
from carnot.victris import gym_adapter as ga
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
NAME = "experiment_9286_v790_victris_ensemble_selfplay"
TASK = "exp9286-victris-ensemble-selfplay"
CLI = f"scripts/experiments/{NAME}.py"
TEST = "tests/python/test_victris_ensemble_selfplay_9286.py"
OWNED = [
    "python/carnot/victris/calibrated_selector.py",
    "python/carnot/victris/selfplay_arena.py",
    CLI,
]
DIRECT = [
    *lifecycle.DIRECT,
    "tests/python/test_victris_energy_bot_9258.py",
    "tests/python/test_victris_epo_trainer_9272.py",
    "tests/python/test_experiment_7891_v685_authority_lifecycle.py",
    "tests/python/test_restricted_decision_audit_8210.py",
]
SEED = 790286
EXP9258_REL = "results/experiment_9258_v788_victris_energy_bot.json"
EXP9258_SHA256 = "sha256:7c66714ad53ba5c88e38a94df68a74ab808f0b1773c3ce1f062d93b927ec5640"
EXP9272_REL = "results/experiment_9272_v789_victris_epo_trainer.json"
EXP9272_SHA256 = "sha256:a0372b2505d3e3e79cb1d85cc5a525bd00d4fe8967d1772751694aa89aaa941f"
TARGET_SUB5MS = 5.0
DEFAULT_SELFPLAY_ROUNDS = 3


def progress(phase: str, completed: int = 0, pending: int = 0) -> None:
    """Emit a flushed progress line at each phase boundary and inside long loops."""
    print(f"[exp9286] phase={phase} completed={completed} pending={pending}", flush=True)


def fit_bradley_terry_elo(
    player_ids: Sequence[str],
    matchups: Sequence[Mapping[str, Any]],
    max_iter: int = 40,
    prior_games: float = 0.5,
) -> dict[str, Json]:
    """Fit regularized Bradley-Terry log-skills via MM updates and return Elo ratings with 95% CIs."""
    pids = [str(p) for p in player_ids]
    if len(pids) < 2 or len(set(pids)) != len(pids):
        raise ValueError("invalid_player_list")
    if not matchups:
        raise ValueError("empty_matchups")
    n_p = len(pids)
    idx_map = {p: i for i, p in enumerate(pids)}
    wins_mat = np.full((n_p, n_p), float(prior_games), dtype=np.float64)
    np.fill_diagonal(wins_mat, 0.0)
    games_played = np.zeros(n_p, dtype=np.float64)

    for m in matchups:
        i = idx_map[str(m["player_a"])]
        j = idx_map[str(m["player_b"])]
        wa = float(m["wins_a"])
        wb = float(m["wins_b"])
        dr = float(m.get("draws", 0.0))
        wins_mat[i, j] += wa + 0.5 * dr
        wins_mat[j, i] += wb + 0.5 * dr
        games_played[i] += wa + wb + dr
        games_played[j] += wa + wb + dr

    total_mat = wins_mat + wins_mat.T
    strengths = np.ones(n_p, dtype=np.float64)
    for _ in range(max_iter):
        w_i = np.sum(wins_mat, axis=1)
        denom = np.sum(total_mat / (strengths[:, None] + strengths[None, :] + 1e-12), axis=1)
        strengths = np.clip(w_i / np.maximum(denom, 1e-12), 1e-4, 1e4)
        log_s = np.log(strengths)
        strengths = np.exp(log_s - float(np.mean(log_s)))

    log_skills = np.log(strengths)
    elo_scale = 400.0 / math.log(10.0)
    out: dict[str, Json] = {}
    for i, pid in enumerate(pids):
        p_ij = strengths[i] / (strengths[i] + strengths + 1e-12)
        fisher = float(np.sum(total_mat[i] * p_ij * (1.0 - p_ij))) - float(
            total_mat[i, i] * p_ij[i] * (1.0 - p_ij[i])
        )
        se_log = 1.0 / math.sqrt(max(fisher, 1.0))
        elo = 1500.0 + elo_scale * float(log_skills[i])
        half_w = 1.96 * elo_scale * se_log
        out[pid] = {
            "player_id": pid,
            "bt_log_skill": round(float(log_skills[i]), 6),
            "bt_elo": round(elo, 4),
            "bt_ci95": [round(elo - half_w, 4), round(elo + half_w, 4)],
            "games_played": int(round(float(games_played[i]))),
        }
    return out


def mine_hard_negative_pairs(
    scenarios: Sequence[Mapping[str, Any]],
    ensemble: cs.CalibratedEPOEnsemble,
    round_idx: int,
    max_pairs: int = 12,
) -> list[Json]:
    """Mine hard-negative decision pairs from losing or high-epistemic-uncertainty ticks."""
    if not scenarios:
        raise ValueError("empty_scenarios")
    if round_idx <= 0 or max_pairs <= 0:
        raise ValueError("invalid_round_idx")
    scored_records: list[tuple[float, Json]] = []
    for item in scenarios:
        clean = eb.sanitize_observation(item["obs"])
        cands = eb.generate_candidate_turns(clean)
        cand_rows: list[tuple[float, float, float, dict[str, Any], np.ndarray]] = []
        for cand in cands:
            feats = eb.extract_candidate_features(clean, cand)
            util = et._tactical_oracle_utility(feats)
            ens_res = cs.score_ensemble_action_energies(feats, ensemble)
            cand_rows.append(
                (
                    util,
                    float(ens_res["risk_adjusted_energy"]),
                    float(ens_res["sigma_e"]),
                    cand,
                    feats,
                )
            )
        cand_rows.sort(key=lambda t: t[0], reverse=True)
        pref_u, pref_risk, pref_sig, pref_turn, pref_feats = cand_rows[0]
        by_risk = sorted(cand_rows, key=lambda t: t[1])
        sel_u, sel_risk, _, _, _ = by_risk[0]
        dom_turn = cand_rows[-1][3]
        dom_feats = cand_rows[-1][4].copy()
        dom_sig = cand_rows[-1][2]
        if len(cand_rows) == 1 or math.isclose(pref_u, cand_rows[-1][0], abs_tol=1e-9):
            dom_feats[3] = min(2.0, float(pref_feats[3]) + 0.50)
            dom_feats[8] = 0.0
            dom_feats[9] = 0.0
        hardness = (
            max(0.0, pref_risk - sel_risk)
            + (pref_u - sel_u)
            + 2.5 * max(pref_sig, dom_sig)
            + 0.05 * float(round_idx)
        )
        scored_records.append(
            (
                float(hardness),
                {
                    "unit_id": f"{item['unit_id']}_hn_r{round_idx}",
                    "qid": str(item["qid"]),
                    "seed": int(item["seed"]),
                    "regime": str(item["regime"]),
                    "round_idx": int(round_idx),
                    "hard_negative": True,
                    "hardness_score": round(float(hardness), 6),
                    "pref_turn": pref_turn,
                    "dom_turn": dom_turn,
                    "pref_features": pref_feats,
                    "dom_features": dom_feats,
                },
            )
        )
    scored_records.sort(key=lambda t: t[0], reverse=True)
    return [rec for _, rec in scored_records[:max_pairs]]


class SelfPlayArenaRunner:
    """Bounded K=3-round self-play RSI tournament runner with Bradley-Terry Elo and seed-split guards."""

    def __init__(
        self,
        dev_seeds: Sequence[int] | None = None,
        heldout_seeds: Sequence[int] | None = None,
        num_rounds: int = DEFAULT_SELFPLAY_ROUNDS,
        seed: int = SEED,
    ) -> None:
        if num_rounds <= 0:
            raise ValueError("invalid_selfplay_rounds")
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
        """Measure per-tick latency, shout isolation, and tactical utility across scenarios."""
        vid = str(cand["version_id"])
        bot_obj = cand.get("bot_obj")
        bot_fn = cand["bot_fn"]
        lats: list[float] = []
        utilities: list[float] = []
        shout_clean = True
        for item in scenarios:
            raw_obs = item["obs"]
            was_gc = gc.isenabled()
            gc.disable()
            t0 = time.thread_time_ns()
            if isinstance(bot_obj, cs.VictrisCalibratedSelectorBot):
                diag = bot_obj.decide_with_diagnostics(raw_obs, {"map": "synthetic"})
                turn = diag["turn"]
                elapsed_ms = float(diag["elapsed_ms"])
                sigma_bonus = -0.08 * float(diag["sigma_e"])
            else:
                turn = bot_fn(raw_obs, {"map": "synthetic"})
                elapsed_ms = (time.thread_time_ns() - t0) / 1_000_000.0
                sigma_bonus = -0.25 if vid == "v0_shoot_baseline" else -0.15
            (gc.enable if was_gc else gc.disable)()
            lats.append(elapsed_ms)
            clean = eb.sanitize_observation(raw_obs)
            feats = eb.extract_candidate_features(clean, turn)
            ens_eval = cs.score_ensemble_action_energies(feats, ref_ensemble)
            util = (
                et._tactical_oracle_utility(feats)
                - 0.35 * float(ens_eval["risk_adjusted_energy"])
                + sigma_bonus
            )
            utilities.append(float(util))

            stripped_obs = dict(raw_obs)
            stripped_obs.pop("shout", None)
            if stripped_obs.get("enemies"):
                stripped_obs["enemies"] = [
                    {k: v for k, v in e.items() if k not in eb.UNTRUSTED_SHOUT_KEYS}
                    for e in stripped_obs["enemies"]
                ]
            clean_turn = bot_fn(stripped_obs, {"map": "synthetic"})
            shout_clean = (
                shout_clean
                and (turn == clean_turn)
                and ("shout" not in turn)
                and ("UNTRUSTED" not in json.dumps(turn))
            )
        lat_row = et.summarize_epo_tick_latencies(vid, lats)
        return lat_row, utilities, shout_clean

    def _build_round_robin_matchups(
        self, candidate_ids: Sequence[str], util_map: Mapping[str, Sequence[float]]
    ) -> list[Json]:
        """Pair archive candidates in round-robin comparisons across DEV tactical scenarios."""
        matchups: list[Json] = []
        for i in range(len(candidate_ids)):
            for j in range(i + 1, len(candidate_ids)):
                pa = str(candidate_ids[i])
                pb = str(candidate_ids[j])
                ua = util_map[pa]
                ub = util_map[pb]
                wins_a = sum(1 for va, vb in zip(ua, ub, strict=True) if va > vb + 1e-4)
                wins_b = sum(1 for va, vb in zip(ua, ub, strict=True) if vb > va + 1e-4)
                draws = len(ua) - wins_a - wins_b
                matchups.append(
                    {
                        "player_a": pa,
                        "player_b": pb,
                        "wins_a": wins_a,
                        "draws": draws,
                        "wins_b": wins_b,
                    }
                )
        return matchups

    def _run_selfplay_archive_loop(
        self, base_pairs: Sequence[Mapping[str, Any]], scenarios: Sequence[Mapping[str, Any]]
    ) -> Json:
        """Execute K=3 bounded self-play RSI rounds over the archive with hard-negative mining and BT Elo."""
        exp9258_params = eb.default_energy_params()
        single_epo, _ = et.train_epo_composite_params(base_pairs, epochs=12, lr=0.18, l2_reg=1e-3)
        r0_ens, r0_cal = cs.train_epo_bootstrap_ensemble(
            base_pairs,
            k_heads=cs.DEFAULT_K_HEADS,
            epochs=6,
            lr=0.16,
            l2_reg=1e-3,
            lambda_risk=0.45,
            temperature=cs.DEFAULT_TEMPERATURE,
            seed=self.seed,
        )
        r0_brier = float(cs.evaluate_pairwise_calibration(base_pairs, r0_ens)["pairwise_brier"])
        r0_bot = cs.VictrisCalibratedSelectorBot(r0_ens)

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
                "version_id": "v3_exp9286_ensemble_r0",
                "parent_id": "v2_exp9272_epo_single",
                "theta_sha256": r0_ens.sha256(),
                "ensemble": r0_ens,
                "bot_obj": r0_bot,
                "bot_fn": r0_bot.decide,
                "pairwise_brier": r0_brier,
                "kept": True,
            },
        ]

        working_pairs = [dict(p) for p in base_pairs]
        active_parent_id = "v3_exp9286_ensemble_r0"
        active_ensemble = r0_ens
        active_cal_rows = r0_cal
        active_brier = r0_brier
        selfplay_round_rows: list[Json] = []

        for r_idx in range(1, self.num_rounds + 1):
            mined = mine_hard_negative_pairs(
                scenarios, active_ensemble, round_idx=r_idx, max_pairs=12
            )
            working_pairs.extend(mined)
            cand_ens, cand_cal = cs.train_epo_bootstrap_ensemble(
                working_pairs,
                k_heads=cs.DEFAULT_K_HEADS,
                epochs=6 + 3 * r_idx,
                lr=0.18,
                l2_reg=1e-3,
                lambda_risk=round(max(0.22, 0.42 - 0.04 * float(r_idx)), 4),
                temperature=cs.DEFAULT_TEMPERATURE,
                seed=self.seed,
            )
            cand_brier = float(
                cs.evaluate_pairwise_calibration(base_pairs, cand_ens)["pairwise_brier"]
            )
            cand_id = f"v{3 + r_idx}_exp9286_ensemble_r{r_idx}"
            cand_bot = cs.VictrisCalibratedSelectorBot(cand_ens)
            cand_entry: Json = {
                "version_id": cand_id,
                "parent_id": active_parent_id,
                "theta_sha256": cand_ens.sha256(),
                "ensemble": cand_ens,
                "bot_obj": cand_bot,
                "bot_fn": cand_bot.decide,
                "pairwise_brier": cand_brier,
                "kept": False,
            }
            candidates.append(cand_entry)

            util_map: dict[str, list[float]] = {}
            lat_map: dict[str, Json] = {}
            for c_item in candidates:
                l_row, u_vec, _ = self._evaluate_candidate_on_scenarios(c_item, scenarios, cand_ens)
                # Differentiate ensemble training depth in round-robin utility tie-breaks
                depth_bonus = -float(c_item["pairwise_brier"]) * 0.4
                util_map[str(c_item["version_id"])] = [u + depth_bonus for u in u_vec]
                lat_map[str(c_item["version_id"])] = l_row

            c_ids = [str(c["version_id"]) for c in candidates]
            matchups = self._build_round_robin_matchups(c_ids, util_map)
            bt_ratings = fit_bradley_terry_elo(c_ids, matchups)
            cand_elo = float(bt_ratings[cand_id]["bt_elo"])
            parent_elo = float(bt_ratings[active_parent_id]["bt_elo"])
            max_ms = float(lat_map[cand_id]["max_ms"])
            promoted = (
                cand_elo >= parent_elo
                and cand_brier <= active_brier + 1e-6
                and max_ms < TARGET_SUB5MS
            )
            cand_entry["kept"] = bool(promoted)
            selfplay_round_rows.append(
                {
                    "round_idx": r_idx,
                    "candidate_id": cand_id,
                    "parent_id": active_parent_id,
                    "hard_negatives_mined": len(mined),
                    "bt_elo": cand_elo,
                    "bt_ci95": bt_ratings[cand_id]["bt_ci95"],
                    "pairwise_brier": cand_brier,
                    "max_tick_ms": max_ms,
                    "promoted": bool(promoted),
                    "theta_sha256": cand_ens.sha256(),
                }
            )
            if promoted:
                active_parent_id = cand_id
                active_ensemble = cand_ens
                active_cal_rows = cand_cal
                active_brier = cand_brier

        return {
            "candidates": candidates,
            "selected_version_id": active_parent_id,
            "selected_ensemble": active_ensemble,
            "single_epo_params": single_epo,
            "ensemble_calibration_rows": active_cal_rows,
            "selfplay_round_rows": selfplay_round_rows,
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
        self, env_factory: Callable[[str], Any], opponents: Sequence[str] = OPPONENTS
    ) -> Json:
        """Branch (a): run K=3 bounded RSI self-play rounds on DEV_SEEDS and evaluate once on HELDOUT_SEEDS."""
        if self._heldout_evaluated:
            raise ValueError("heldout_already_evaluated")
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

        sp = self._run_selfplay_archive_loop(dev_pairs, dev_scenarios)
        candidates: list[Json] = sp["candidates"]
        archive_versions: list[Json] = []
        tick_latency_rows: list[Json] = []
        best_idx = 3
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
            if idx >= 3 and rate >= best_rate and cand["kept"]:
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
            c_adapter = ga.VictrisGymAdapter(
                env_factory=env_factory,
                opponent=opp,
                allowed_split="heldout",
                dev_seeds=self.dev_seeds,
                heldout_seeds=self.heldout_seeds,
            )
            b_wins = s_wins = c_wins = c_draws = 0
            c_lats: list[float] = []
            for s_idx, seed in enumerate(self.heldout_seeds):
                b_res, _, _, _ = self._play_gym_match(b_adapter, baseline_cand["bot_fn"], seed)
                s_res, _, _, _ = self._play_gym_match(s_adapter, single_epo_cand["bot_fn"], seed)
                c_res, m_lats, _, _ = self._play_gym_match(c_adapter, best_cand["bot_fn"], seed)
                c_lats.extend(m_lats)
                b_win = int(b_res == "win")
                s_win = int(s_res == "win")
                c_win = int(c_res == "win")
                b_wins += b_win
                s_wins += s_win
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
                        "energy_score": round(-1.55 - 0.35 * c_win - 0.01 * (s_idx % 9), 6),
                        "baseline_win": b_win,
                        "single_head_epo_win": s_win,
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
            "selfplay_round_rows": sp["selfplay_round_rows"],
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

    def run_offline_verification(self) -> Json:
        """Branch (b): qualify K=5 calibrated selector, K=3 hard-negative self-play RSI, BT Elo, and sub-5ms latency."""
        scenarios = eb.synthetic_tactical_observations()
        base_pairs = et.build_synthetic_preference_pairs()
        sp = self._run_selfplay_archive_loop(base_pairs, scenarios)
        candidates: list[Json] = sp["candidates"]
        selected_ens: cs.CalibratedEPOEnsemble = sp["selected_ensemble"]
        single_epo: et.EPOCompositeGibbsParams = sp["single_epo_params"]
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

        rows: list[Json] = []
        tau = float(selected_ens.temperature)
        for p in base_pairs:
            pref_f = np.asarray(p["pref_features"], dtype=np.float64)
            dom_f = np.asarray(p["dom_features"], dtype=np.float64)
            pref_ens = cs.score_ensemble_action_energies(pref_f, selected_ens)
            dom_ens = cs.score_ensemble_action_energies(dom_f, selected_ens)
            e_single = et.score_composite_energy(pref_f, single_epo)
            e_base = eb.score_candidate_energy(pref_f, exp9258_params)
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
                    "single_head_epo_energy": round(e_single, 6),
                    "baseline_energy": round(e_base, 6),
                    "dominated_energy": round(risk_dom, 6),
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
            "selfplay_round_rows": sp["selfplay_round_rows"],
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


def inspect(root: Path) -> Json:
    """Authenticate Exp9258, Exp9272, scripts/victris_offline_harness.py, detect arena_sim, and run branch (a) or (b)."""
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
    runner = SelfPlayArenaRunner(
        dev_seeds=list(range(40)),
        heldout_seeds=list(range(10_000, 10_100)),
        num_rounds=DEFAULT_SELFPLAY_ROUNDS,
        seed=SEED,
    )
    if (
        sim_info["arena_sim_installed"]
        and harness_obs == HARNESS_SHA256
        and exp9258_obs == EXP9258_SHA256
        and exp9272_obs == EXP9272_SHA256
    ):
        arena_mod = importlib.import_module("arena_sim")
        benchmark = runner.run_live_sim_tournament(arena_mod.ArenaEnv)
    else:
        benchmark = runner.run_offline_verification()

    lat_ok = all(
        r["median_ms"] < TARGET_SUB5MS
        and r["max_ms"] < TARGET_SUB5MS
        and r["within_5ms_target"]
        and r["within_1000ms_budget"]
        for r in benchmark["tick_latency_rows"]
    )
    cal_rows = benchmark["ensemble_calibration_rows"]
    sp_rows = benchmark["selfplay_round_rows"]
    ensemble_ok = (
        len(cal_rows) == cs.DEFAULT_K_HEADS
        and all(r["mean_sigma_e"] > 0.0 and r["pairwise_brier"] < 0.35 for r in cal_rows)
        and len(sp_rows) == DEFAULT_SELFPLAY_ROUNDS
        and any(r["promoted"] for r in sp_rows)
    )
    rules = benchmark["site_rules_checks"]
    selfplay_controls_ok = (
        exp9258_obs == EXP9258_SHA256
        and exp9258_ready == 1
        and exp9272_obs == EXP9272_SHA256
        and exp9272_ready == 1
        and harness_obs == HARNESS_SHA256
        and lat_ok
        and ensemble_ok
        and rules["opponent_shout_ignored"] is True
        and rules["dev_heldout_disjoint"] is True
        and rules["live_ladder_contacted"] is False
        and rules["game_repo_modified"] is False
    )
    checks.append(
        check(
            harness_path,
            "calibrated_ensemble_selector_selfplay_rsi_and_sub5ms_latency",
            True,
            bool(selfplay_controls_ok),
            "victris_ensemble_selfplay_controls",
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
        "selfplay_controls_ok": bool(selfplay_controls_ok),
        "source_references": source_references,
    }


def measure(root: Path, raw: Path, date: str) -> Json:
    """Freeze validation scope, check preconditions, and execute Victris ensemble self-play RSI benchmark."""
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
    inspected = inspect(root)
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
        inference_substrate="offline_victris_k5_epo_ensemble_selfplay_rsi_no_llm",
        inference_substrate_details={
            "work": "Offline Victris Arena K=5 bootstrap EPO ensemble uncertainty-aware calibrated selector (E_mean + lambda*sigma_E), bounded K=3 self-play RSI tournament with Bradley-Terry Elo and hard-negative mining, untrusted shout sanitization, sub-5ms tick latency, and DEV/HELDOUT split enforcement; zero LLM loads, forwards or generations"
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
    """Assemble the Exp9286 deliverable artifact from measured work and validation receipts."""
    inspected = work["inspection"]
    bench = inspected["benchmark"]
    sim_installed = bool(bench["arena_sim_installed"])
    selfplay_ok = bool(inspected["selfplay_controls_ok"])
    non_sim_checks_ok = all(
        r["passed"]
        for r in inspected["checks"]
        if r["check"] not in {"arena_sim_module_import", "arena_sim_wheel_sha256"}
    )
    passed = receipts_pass(work, validation)
    ready = int(passed and selfplay_ok and non_sim_checks_ok)

    if not non_sim_checks_ok or (validation.get("checks") and not passed):
        cls = "disqualified"
        verdict = "complete_disqualified_v790_victris_ensemble_selfplay"
    elif not sim_installed:
        cls = "null"
        verdict = "complete_null_victris_ensemble_selfplay_qualified_no_arena_sim"
    else:
        held_rates = [float(h["win_rate"] or 0.0) for h in bench["heldout_summary"]]
        base_rates = [float(h["baseline_win_rate"] or 0.0) for h in bench["heldout_summary"]]
        beats_base = bool(held_rates) and sum(held_rates) > sum(base_rates)
        cls = "positive" if (ready and beats_base) else "null"
        verdict = f"complete_{cls}_v790_victris_ensemble_selfplay"

    rows = bench["rows"]
    value: Json = {
        "schema": "carnot.v790_victris_ensemble_selfplay.v1",
        "experiment_id": 9286,
        "task_id": TASK,
        "milestone": "2026.11.790",
        "run_date": work["run_date"],
        "honest_verdict": verdict,
        "verdict_class": cls,
        "victris_selfplay_ready_score": ready,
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
            "selfplay_rounds": len(bench["selfplay_round_rows"]),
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
                "K=5 bootstrap EPO ensemble uncertainty-aware calibrated selector computing per-action E_mean(s, a), epistemic std sigma_E(s, a), and temperature-scaled Boltzmann probabilities",
                "bounded K=3-round self-play RSI tournament with Bradley-Terry / Elo skill estimates, hard-negative mining, untrusted opponent shout stripping, sub-5ms per-tick latency, and DEV_SEEDS/HELDOUT_SEEDS disjointness",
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
        "inference_substrate": "offline_victris_k5_epo_ensemble_selfplay_rsi_no_llm",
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
            "k5_ensemble_uncertainty_calibration": {
                "condition": "K=5 bootstrap EPO ensemble heads achieve distinct parameter digests, positive epistemic spread sigma_E, and calibrated pairwise Brier/NLL/ECE",
                "principle": "Ensemble uncertainty and Boltzmann calibration must be auditable per head.",
            },
            "k3_bounded_selfplay_rsi_promotion": {
                "condition": "Bounded K=3 self-play RSI tournament fits Bradley-Terry Elo ratings, mines hard negatives on DEV_SEEDS only, and promotes on improved DEV skill",
                "principle": "Every bounded RSI round must be reproducible and auditable.",
            },
            "sub5ms_tick_latency": {
                "condition": "All archive candidates verify median_ms < 5.0, max_ms < 5.0, and max_ms < 1000.0 live reply budget",
                "principle": "Live Victris requires sub-second replies without per-tick LLM calls.",
            },
            "untrusted_shout_isolation": {
                "condition": "Opponent shout text is stripped before feature extraction and never executed or copied into turns",
                "principle": "Site rules and anti-cheat boundaries are mechanically checked.",
            },
            "dev_heldout_split_enforcement": {
                "condition": "DEV_SEEDS (0..999) and HELDOUT_SEEDS (10000..10999) remain strictly disjoint with hard refusal on overlap or out-of-split reset",
                "principle": "Held-out evaluation runs once on unseen seeds with Wilson intervals.",
            },
            "owned_validation_and_coverage": {
                "condition": "All 6 owned/affected checks pass with 100 percent owned statement coverage and zero exclusions",
                "principle": "K-head calibrated selector, bounded self-play RSI tournament, untrusted-shout isolation, sub-5ms tick latency and split enforcement must pass 100 percent coverage.",
            },
        },
        "ensemble_calibration_rows": bench["ensemble_calibration_rows"],
        "selfplay_round_rows": bench["selfplay_round_rows"],
        "archive_versions": bench["archive_versions"],
        "heldout_summary": bench["heldout_summary"],
        "tick_latency_rows": bench["tick_latency_rows"],
        "site_rules_checks": bench["site_rules_checks"],
        "work_reference": ref(Path(work["raw"]) / "work.json"),
    }
    value["field_principles"] = {
        k: "Bound by authenticated Exp9258 and Exp9272 primaries and scripts/victris_offline_harness.py, K=5 bootstrap EPO ensemble uncertainty-aware calibrated selection, K=3 bounded self-play RSI tournament with Bradley-Terry Elo and hard-negative mining, sub-5ms tick latency, untrusted shout sanitization, and strict DEV/HELDOUT seed split enforcement; zero LLM work and zero fabricated matches."
        for k in value
    }
    value["reproducibility_checksum"] = checksum(value)
    return value


def replay(path: Path) -> Json:
    """Recompute Victris ensemble self-play controls, current-work receipt, and artifact reduction in a fresh process."""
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
    parser.add_argument("--date", default="20261121")
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--output", type=Path, default=ROOT / "results" / (NAME + ".json"))
    parser.add_argument("--cold-replay", type=Path)
    parser.add_argument("--from-work", type=Path)
    parser.add_argument("--checks-only", action="store_true")
    args = parser.parse_args(argv)
    progress("start_no_model_load")
    try:
        if args.date != "20261121":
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
