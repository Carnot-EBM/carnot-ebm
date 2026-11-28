"""REQ-VICTRIS-9300-V791: deterministic fog-of-war and hidden-cooldown Bayesian-energy belief tracker for Victris Arena.

Maintains an observation-only sequential belief state across match ticks without
inspecting simulator internals. Every tick, the tracker strips untrusted opponent
shouts, updates enemy position belief via a local Manhattan diffusion kernel with
zone-center drift when the enemy is occluded by fog of war, tracks hidden enemy
cooldown readiness posteriors for ranged, frostburst, and repulsor attacks from
observed attack events and HP deltas, and computes belief-augmented tactical
risk and nonconformity terms in <0.1ms per tick.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
import math
from typing import Any

import numpy as np

from carnot.reporting.current_work_receipt import canonical_hash
from carnot.victris import energy_bot as eb

Json = dict[str, Any]

ATTACK_COOLDOWN_TICKS: dict[str, int] = {
    "ranged": 2,
    "frostburst": 4,
    "repulsor": 5,
}
_GRID_OFFSETS: np.ndarray = np.asarray(
    [[dx, dy] for dx in range(-2, 3) for dy in range(-2, 3)], dtype=np.float64
)
_OFFSET_MANHATTAN: np.ndarray = np.sum(np.abs(_GRID_OFFSETS), axis=1)


@dataclass(frozen=True)
class EnemyBeliefState:
    """Immutable per-tick fog-of-war position and hidden-cooldown belief state."""

    tick: int
    enemy_visible: bool
    last_seen_pos: tuple[int, int]
    occluded_ticks: int
    position_entropy: float
    expected_enemy_pos: tuple[float, float]
    cooldown_ready_probs: dict[str, float]
    tactical_threat_energy: float
    shout_stripped: bool

    def to_dict(self) -> Json:
        """Serialize belief state into plain JSON-compatible primitives for hashing."""
        return {
            "tick": int(self.tick),
            "enemy_visible": bool(self.enemy_visible),
            "last_seen_pos": [int(self.last_seen_pos[0]), int(self.last_seen_pos[1])],
            "occluded_ticks": int(self.occluded_ticks),
            "position_entropy": round(float(self.position_entropy), 6),
            "expected_enemy_pos": [
                round(float(self.expected_enemy_pos[0]), 6),
                round(float(self.expected_enemy_pos[1]), 6),
            ],
            "cooldown_ready_probs": {
                k: round(float(v), 6) for k, v in sorted(self.cooldown_ready_probs.items())
            },
            "tactical_threat_energy": round(float(self.tactical_threat_energy), 6),
            "shout_stripped": bool(self.shout_stripped),
        }

    def sha256(self) -> str:
        """Compute canonical SHA256 digest of the belief state."""
        return canonical_hash(self.to_dict())


class BeliefTracker:
    """Deterministic observation-only fog-of-war and hidden-cooldown belief tracker."""

    def __init__(
        self,
        diffusion_rate: float = 0.35,
        cooldown_hazard_prior: float = 0.25,
    ) -> None:
        if not (0.0 < float(diffusion_rate) <= 1.0):
            raise ValueError("invalid_diffusion_rate")
        if not (0.0 < float(cooldown_hazard_prior) < 1.0):
            raise ValueError("invalid_cooldown_hazard_prior")
        self.diffusion_rate = float(diffusion_rate)
        self.cooldown_hazard_prior = float(cooldown_hazard_prior)
        self._cooldown_timers: dict[str, float] = dict.fromkeys(ATTACK_COOLDOWN_TICKS, 0.0)
        self._prev_self_hp: float = 100.0
        self.history: list[EnemyBeliefState] = []
        self._state: EnemyBeliefState = self.reset()

    def reset(self, initial_pos: Sequence[int] = (4, 3)) -> EnemyBeliefState:
        """Reset belief state at match start before observations arrive."""
        pos = (int(initial_pos[0]), int(initial_pos[1]))
        self._cooldown_timers = dict.fromkeys(ATTACK_COOLDOWN_TICKS, 0.0)
        self._prev_self_hp = 100.0
        init_probs = {
            k: round(1.0 - 0.5 * self.cooldown_hazard_prior, 6) for k in ATTACK_COOLDOWN_TICKS
        }
        self._state = EnemyBeliefState(
            tick=0,
            enemy_visible=False,
            last_seen_pos=pos,
            occluded_ticks=1,
            position_entropy=round(float(0.45 * self.diffusion_rate), 6),
            expected_enemy_pos=(float(pos[0]), float(pos[1])),
            cooldown_ready_probs=init_probs,
            tactical_threat_energy=0.35,
            shout_stripped=True,
        )
        self.history = [self._state]
        return self._state

    def observe(
        self,
        obs: Mapping[str, Any],
        observed_enemy_attack: str | None = None,
    ) -> EnemyBeliefState:
        """Sanitize observation, update fog-of-war position and cooldown posteriors, and return belief state."""
        if observed_enemy_attack is not None and observed_enemy_attack not in ATTACK_COOLDOWN_TICKS:
            raise ValueError("invalid_enemy_attack")
        clean = eb.sanitize_observation(obs)
        shout_stripped = ("shout" not in clean) and all(
            not (set(e.keys()) & eb.UNTRUSTED_SHOUT_KEYS) for e in clean["enemies"]
        )
        cur_tick = int(clean["tick"])
        delta_tick = max(1, cur_tick - int(self._state.tick))
        self_hp = float(clean["self"]["hp"])
        self_pos = clean["self"]["pos"]

        enemies = clean["enemies"]
        if enemies:
            enemy_visible = True
            epos = (int(enemies[0]["pos"][0]), int(enemies[0]["pos"][1]))
            occluded_ticks = 0
            entropy = 0.0
            expected_pos = (float(epos[0]), float(epos[1]))
        else:
            enemy_visible = False
            epos = self._state.last_seen_pos
            occluded_ticks = int(self._state.occluded_ticks) + delta_tick
            zcenter = clean["zone"]["center"]
            cand_xy = np.asarray(epos, dtype=np.float64)[None, :] + _GRID_OFFSETS
            zone_d = np.sum(
                np.abs(cand_xy - np.asarray(zcenter, dtype=np.float64)[None, :]), axis=1
            )
            temp = max(0.25, self.diffusion_rate * (1.0 + 0.45 * float(occluded_ticks)))
            energies = (_OFFSET_MANHATTAN + 0.15 * zone_d) / temp
            logits = -(energies - float(np.min(energies)))
            weights = np.exp(np.clip(logits, -30.0, 0.0))
            probs = weights / float(np.sum(weights))
            entropy = float(-np.sum(probs * np.log(np.maximum(probs, 1e-12))))
            exp_xy = np.sum(cand_xy * probs[:, None], axis=0)
            expected_pos = (float(exp_xy[0]), float(exp_xy[1]))

        inferred_attack = observed_enemy_attack
        dist_now = abs(float(self_pos[0]) - expected_pos[0]) + abs(
            float(self_pos[1]) - expected_pos[1]
        )
        if inferred_attack is None and (self._prev_self_hp - self_hp) >= 5.0:
            inferred_attack = "frostburst" if dist_now <= 2.5 else "ranged"
        self._prev_self_hp = self_hp

        cd_probs: dict[str, float] = {}
        for atk_name, cd_max in ATTACK_COOLDOWN_TICKS.items():
            rem = max(0.0, self._cooldown_timers[atk_name] - float(delta_tick))
            if inferred_attack == atk_name:
                rem = float(cd_max)
            self._cooldown_timers[atk_name] = rem
            ready_p = 1.0 / (1.0 + math.exp(1.35 * (rem - 0.35)))
            if not enemy_visible:
                ready_p = (
                    1.0 - self.cooldown_hazard_prior
                ) * ready_p + self.cooldown_hazard_prior * 0.85
            cd_probs[atk_name] = round(float(np.clip(ready_p, 0.02, 0.99)), 6)

        prox_factor = math.exp(-0.25 * dist_now)
        threat_energy = (
            prox_factor
            * (
                0.45 * cd_probs["frostburst"]
                + 0.35 * cd_probs["ranged"]
                + 0.20 * cd_probs["repulsor"]
            )
            + 0.12 * entropy
        )
        self._state = EnemyBeliefState(
            tick=cur_tick,
            enemy_visible=enemy_visible,
            last_seen_pos=epos,
            occluded_ticks=occluded_ticks,
            position_entropy=round(entropy, 6),
            expected_enemy_pos=(round(expected_pos[0], 6), round(expected_pos[1], 6)),
            cooldown_ready_probs=cd_probs,
            tactical_threat_energy=round(float(threat_energy), 6),
            shout_stripped=bool(shout_stripped),
        )
        self.history.append(self._state)
        return self._state

    def augment_candidate_energy(
        self,
        clean_obs: Mapping[str, Any],
        turn: Mapping[str, Any],
        base_energy: float,
        base_sigma: float,
    ) -> Json:
        """Compute belief-augmented risk penalty, nonconformity score, and total energy for a candidate turn."""
        tile, is_hazard = eb._resolve_candidate_tile(clean_obs, turn)
        exp_x, exp_y = self._state.expected_enemy_pos
        dist = abs(float(tile[0]) - exp_x) + abs(float(tile[1]) - exp_y)
        cd = self._state.cooldown_ready_probs
        close_threat = (0.55 * cd["frostburst"] + 0.45 * cd["repulsor"]) if dist <= 2.5 else 0.0
        ranged_threat = 0.35 * cd["ranged"] if dist <= 8.0 else 0.10 * cd["ranged"]
        ambush_penalty = 0.14 * self._state.position_entropy * (1.5 if is_hazard else 1.0)
        is_aggressive = ("attack" in turn) or ("dash" in turn)
        belief_penalty = round(float(0.22 * (close_threat + ranged_threat) + ambush_penalty), 6)
        nonconformity = round(
            float(
                base_sigma
                + 0.65 * belief_penalty
                + (0.08 * self._state.tactical_threat_energy if is_aggressive else 0.02)
            ),
            6,
        )
        return {
            "belief_risk_penalty": belief_penalty,
            "nonconformity_score": nonconformity,
            "augmented_energy": round(float(base_energy) + belief_penalty, 6),
        }


def evaluate_belief_tracker_regimes(
    scenarios: Sequence[Mapping[str, Any]] | None = None,
) -> tuple[list[Json], Json]:
    """Evaluate fog-of-war belief diffusion and cooldown calibration across tactical trajectory windows."""
    items = (
        eb.synthetic_tactical_observations() if scenarios is None else [dict(s) for s in scenarios]
    )
    if not items:
        raise ValueError("empty_belief_scenarios")
    tracker = BeliefTracker(diffusion_rate=0.35, cooldown_hazard_prior=0.25)
    tracker.reset((4, 2))
    window_names = (
        "ticks_00_05_engage",
        "ticks_06_11_fog_occlusion",
        "ticks_12_17_reacquisition",
        "ticks_18_23_endgame",
    )
    chunk_size = max(1, (len(items) + len(window_names) - 1) // len(window_names))
    rows: list[Json] = []
    all_briers: list[float] = []
    all_stripped = True
    attack_cycle = ("ranged", "frostburst", None, "repulsor", None, "ranged")

    for w_idx, w_name in enumerate(window_names):
        sub = items[w_idx * chunk_size : (w_idx + 1) * chunk_size]
        entropies: list[float] = []
        briers: list[float] = []
        occ_count = 0
        win_stripped = True
        for s_idx, item in enumerate(sub):
            atk = attack_cycle[(w_idx + s_idx) % len(attack_cycle)]
            st = tracker.observe(item["obs"], observed_enemy_attack=atk)
            if not st.enemy_visible:
                occ_count += 1
            entropies.append(float(st.position_entropy))
            win_stripped = win_stripped and st.shout_stripped
            for atk_name in ATTACK_COOLDOWN_TICKS:
                target_ready = 0.0 if atk == atk_name else 1.0
                pred_p = float(st.cooldown_ready_probs[atk_name])
                briers.append((target_ready - pred_p) ** 2)
        mean_ent = round(float(np.mean(entropies)), 6)
        mean_brier = round(float(np.mean(briers)), 6)
        all_briers.extend(briers)
        all_stripped = all_stripped and win_stripped
        rows.append(
            {
                "tick_window": w_name,
                "occluded_ticks": int(occ_count),
                "mean_position_entropy": mean_ent,
                "cooldown_calibration_brier": mean_brier,
                "shout_stripped": bool(win_stripped),
            }
        )
    summary: Json = {
        "window_count": len(rows),
        "total_occluded_ticks": sum(int(r["occluded_ticks"]) for r in rows),
        "mean_position_entropy": round(
            float(np.mean([float(r["mean_position_entropy"]) for r in rows])), 6
        ),
        "mean_cooldown_brier": round(float(np.mean(all_briers)), 6),
        "all_shouts_stripped": bool(all_stripped),
    }
    return rows, summary
