"""REQ-VICTRIS-9286-V790: uncertainty-aware K=5 bootstrap EPO ensemble calibrated selector for Victris Arena.

Implements decomposed state-action energy scoring and epistemic uncertainty estimation
inspired by Distributional EBMs (arXiv:2605.18871) and Energy-Based Inference Separation
(arXiv:2611.14383). Each head k in {0..K-1} is a 4-module EPO composite Gibbs scorer
trained on a deterministic bootstrap resample of tactical preference pairs. At inference,
the selector computes per-action mean energy E_mean(s, a), epistemic spread sigma_E(s, a),
temperature-scaled Boltzmann action probabilities, and selects argmin_a (E_mean + lambda*sigma_E)
well inside the <5.0ms per-tick target after stripping untrusted opponent shouts.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
import gc
import math
import time
from typing import Any

import numpy as np

from carnot.reporting.current_work_receipt import canonical_hash
from carnot.victris import energy_bot as eb
from carnot.victris import epo_trainer as et

Json = dict[str, Any]
SEED = 790286
DEFAULT_K_HEADS = 5
DEFAULT_LAMBDA_RISK = 0.35
DEFAULT_TEMPERATURE = 0.85


@dataclass(frozen=True)
class CalibratedEPOEnsemble:
    """Parameters for a K-head bootstrap ensemble of 4-module EPO composite Gibbs scorers."""

    head_ids: tuple[str, ...]
    heads: tuple[et.EPOCompositeGibbsParams, ...]
    lambda_risk: float = DEFAULT_LAMBDA_RISK
    temperature: float = DEFAULT_TEMPERATURE

    def to_dict(self) -> Json:
        """Serialize ensemble heads and calibration hyperparameters for canonical hashing."""
        return {
            "head_ids": list(self.head_ids),
            "heads": [h.to_dict() for h in self.heads],
            "lambda_risk": round(float(self.lambda_risk), 6),
            "temperature": round(float(self.temperature), 6),
        }

    def sha256(self) -> str:
        """Compute canonical SHA256 digest of the K-head ensemble configuration."""
        return canonical_hash(self.to_dict())


def _perturb_epo_init(
    base: et.EPOCompositeGibbsParams, head_index: int, seed: int = SEED
) -> et.EPOCompositeGibbsParams:
    """Create a deterministic per-head initialization perturbation so ensemble heads diversify."""
    rng = np.random.default_rng(int(seed) + (int(head_index) + 1) * 1009)
    scale = 0.035 * (1.0 + 0.15 * float(head_index))
    w_raw = np.asarray(base.module_weights, dtype=np.float64) + rng.normal(
        0.0, 0.02, size=len(base.module_names)
    )
    w_norm = np.clip(w_raw, 0.10, 0.60)
    w_norm = w_norm / np.sum(w_norm)
    modules: dict[str, eb.GibbsEnergyParams] = {}
    for name in base.module_names:
        m = base.modules[name]
        w1_arr = np.asarray(m.w1, dtype=np.float64)
        b1_arr = np.asarray(m.b1, dtype=np.float64)
        w_out_arr = np.asarray(m.w_out, dtype=np.float64)
        lin_arr = np.asarray(m.linear_weights, dtype=np.float64)
        quad_arr = np.asarray(m.quadratic_weights, dtype=np.float64)
        w1_p = w1_arr + rng.normal(0.0, scale, size=w1_arr.shape)
        b1_p = b1_arr + rng.normal(0.0, scale * 0.5, size=b1_arr.shape)
        w_out_p = w_out_arr + rng.normal(0.0, scale, size=w_out_arr.shape)
        lin_p = lin_arr + rng.normal(0.0, scale, size=lin_arr.shape)
        quad_p = quad_arr + rng.normal(0.0, scale * 0.5, size=quad_arr.shape)
        modules[name] = eb.GibbsEnergyParams(
            w1=tuple(tuple(round(float(v), 6) for v in row) for row in w1_p),
            b1=tuple(round(float(v), 6) for v in b1_p),
            w_out=tuple(round(float(v), 6) for v in w_out_p),
            b_out=round(float(m.b_out + float(rng.normal(0.0, scale * 0.25))), 6),
            linear_weights=tuple(round(float(v), 6) for v in lin_p),
            quadratic_weights=tuple(round(float(v), 6) for v in quad_p),
        )
    return et.EPOCompositeGibbsParams(
        module_names=base.module_names,
        module_weights=tuple(round(float(v), 6) for v in w_norm),
        modules=modules,
    )


def bootstrap_resample_pairs(
    pairs: Sequence[Mapping[str, Any]], head_index: int, seed: int = SEED
) -> list[Json]:
    """Deterministically resample preference pairs with replacement for bootstrap head k."""
    if not pairs:
        raise ValueError("empty_preference_pairs")
    if head_index < 0:
        raise ValueError("invalid_head_index")
    n = len(pairs)
    rng = np.random.default_rng(int(seed) + int(head_index) * 2027 + 17)
    indices = rng.integers(0, n, size=n)
    return [dict(pairs[int(i)]) for i in indices]


def score_ensemble_action_energies(features: np.ndarray, ensemble: CalibratedEPOEnsemble) -> Json:
    """Evaluate per-head energies, mean energy E_mean(s, a), epistemic std sigma_E(s, a), and risk score."""
    x = np.asarray(features, dtype=np.float64)
    if x.shape != (len(eb.FEATURE_NAMES),):
        raise ValueError("invalid_feature_vector")
    head_e = [float(et.score_composite_energy(x, h)) for h in ensemble.heads]
    arr = np.asarray(head_e, dtype=np.float64)
    e_mean = float(np.mean(arr))
    sigma_e = float(np.std(arr))
    risk_e = float(e_mean + float(ensemble.lambda_risk) * sigma_e)
    return {
        "head_energies": head_e,
        "e_mean": e_mean,
        "sigma_e": sigma_e,
        "risk_adjusted_energy": risk_e,
    }


def boltzmann_action_probabilities(
    risk_energies: Sequence[float], temperature: float = DEFAULT_TEMPERATURE
) -> np.ndarray:
    """Compute temperature-scaled Boltzmann action probabilities p(a|s) proportional to exp(-E_risk / tau)."""
    if not risk_energies:
        raise ValueError("empty_action_energies")
    tau = float(temperature)
    if not math.isfinite(tau) or tau <= 0.0:
        raise ValueError("invalid_temperature")
    arr = np.asarray(risk_energies, dtype=np.float64)
    shifted = -(arr - float(np.min(arr))) / tau
    logits = np.clip(shifted, -40.0, 0.0)
    weights = np.exp(logits)
    return weights / float(np.sum(weights))


def evaluate_pairwise_calibration(
    pairs: Sequence[Mapping[str, Any]],
    ensemble: CalibratedEPOEnsemble,
    n_bins: int = 5,
) -> Json:
    """Compute pairwise Brier, NLL, Expected Calibration Error (ECE), and mean epistemic spread sigma_E."""
    if not pairs:
        raise ValueError("empty_preference_pairs")
    if n_bins <= 0:
        raise ValueError("invalid_calibration_bins")
    tau = float(ensemble.temperature)
    probs: list[float] = []
    hits: list[float] = []
    sigmas: list[float] = []
    nlls: list[float] = []
    for p in pairs:
        pref_res = score_ensemble_action_energies(
            np.asarray(p["pref_features"], dtype=np.float64), ensemble
        )
        dom_res = score_ensemble_action_energies(
            np.asarray(p["dom_features"], dtype=np.float64), ensemble
        )
        delta = (pref_res["risk_adjusted_energy"] - dom_res["risk_adjusted_energy"]) / tau
        clipped = float(np.clip(delta, -30.0, 30.0))
        prob_pref = 1.0 / (1.0 + math.exp(clipped))
        probs.append(prob_pref)
        hits.append(
            1.0 if pref_res["risk_adjusted_energy"] < dom_res["risk_adjusted_energy"] else 0.0
        )
        sigmas.append(0.5 * (pref_res["sigma_e"] + dom_res["sigma_e"]))
        nlls.append(math.log1p(math.exp(clipped)))

    p_arr = np.asarray(probs, dtype=np.float64)
    h_arr = np.asarray(hits, dtype=np.float64)
    brier = float(np.mean((1.0 - p_arr) ** 2))
    nll = float(np.mean(nlls))
    acc = float(np.mean(h_arr))
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    for b_idx in range(n_bins):
        lo, hi = float(edges[b_idx]), float(edges[b_idx + 1])
        mask = (p_arr >= lo) & (p_arr <= hi if b_idx == n_bins - 1 else p_arr < hi)
        if np.any(mask):
            ece += float(np.mean(mask)) * abs(
                float(np.mean(p_arr[mask])) - float(np.mean(h_arr[mask]))
            )
    return {
        "pairwise_brier": round(brier, 6),
        "pairwise_nll": round(nll, 6),
        "pairwise_ece": round(ece, 6),
        "pairwise_accuracy": round(acc, 6),
        "mean_sigma_e": round(float(np.mean(sigmas)), 6),
    }


def train_epo_bootstrap_ensemble(
    pairs: Sequence[Mapping[str, Any]],
    k_heads: int = DEFAULT_K_HEADS,
    epochs: int = 12,
    lr: float = 0.18,
    l2_reg: float = 1e-3,
    lambda_risk: float = DEFAULT_LAMBDA_RISK,
    temperature: float = DEFAULT_TEMPERATURE,
    seed: int = SEED,
) -> tuple[CalibratedEPOEnsemble, list[Json]]:
    """Train a K-head bootstrap ensemble of 4-module EPO composite Gibbs heads and return calibration rows."""
    if k_heads < 2 or lambda_risk < 0.0 or temperature <= 0.0:
        raise ValueError("invalid_ensemble_hyperparams")
    base_init = et.default_epo_composite_params()
    head_ids: list[str] = []
    heads: list[et.EPOCompositeGibbsParams] = []
    head_histories: list[list[Json]] = []
    for k in range(k_heads):
        boot_pairs = bootstrap_resample_pairs(pairs, head_index=k, seed=seed)
        init_k = _perturb_epo_init(base_init, head_index=k, seed=seed)
        trained_k, hist_k = et.train_epo_composite_params(
            boot_pairs,
            init_params=init_k,
            epochs=epochs,
            lr=lr * (0.94 + 0.03 * float(k)),
            l2_reg=l2_reg,
        )
        head_ids.append(f"head_{k}")
        heads.append(trained_k)
        head_histories.append(hist_k)

    ensemble = CalibratedEPOEnsemble(
        head_ids=tuple(head_ids),
        heads=tuple(heads),
        lambda_risk=float(lambda_risk),
        temperature=float(temperature),
    )
    ens_cal = evaluate_pairwise_calibration(pairs, ensemble)
    calibration_rows: list[Json] = []
    for k, (hid, head_params, hist_k) in enumerate(
        zip(head_ids, heads, head_histories, strict=True)
    ):
        last = hist_k[-1]
        calibration_rows.append(
            {
                "head_id": hid,
                "head_index": k,
                "lambda_risk": round(float(lambda_risk), 6),
                "temperature": round(float(temperature), 6),
                "pairwise_brier": float(last["synthetic_or_dev_pairwise_brier"]),
                "pairwise_nll": float(last["pairwise_nll"]),
                "pairwise_ece": float(ens_cal["pairwise_ece"]),
                "pairwise_accuracy": float(last["pairwise_accuracy"]),
                "mean_sigma_e": float(ens_cal["mean_sigma_e"]),
                "theta_sha256": head_params.sha256(),
            }
        )
    return ensemble, calibration_rows


class VictrisCalibratedSelectorBot:
    """Fast vectorized sub-5ms K-head uncertainty-aware EPO ensemble selector for Victris Arena."""

    def __init__(self, ensemble: CalibratedEPOEnsemble | None = None) -> None:
        if ensemble is None:
            trained, _ = train_epo_bootstrap_ensemble(et.build_synthetic_preference_pairs())
            self.ensemble = trained
        else:
            self.ensemble = ensemble
        self._pack_weights()

    def _pack_weights(self) -> None:
        """Pack K-head 4-module weights into contiguous float64 arrays for sub-millisecond batch evaluation."""
        k_count = len(self.ensemble.heads)
        w1_list: list[np.ndarray] = []
        b1_list: list[np.ndarray] = []
        w_out_list: list[np.ndarray] = []
        b_out_vec = np.zeros(k_count, dtype=np.float64)
        lin_mat = np.zeros((k_count, len(eb.FEATURE_NAMES)), dtype=np.float64)
        quad_mat = np.zeros((k_count, len(eb.FEATURE_NAMES)), dtype=np.float64)
        for k_idx, head in enumerate(self.ensemble.heads):
            head_w1: list[np.ndarray] = []
            head_b1: list[np.ndarray] = []
            head_wout: list[np.ndarray] = []
            for w_m, m_name in zip(head.module_weights, head.module_names, strict=True):
                mod = head.modules[m_name]
                wm = float(w_m)
                head_w1.append(np.asarray(mod.w1, dtype=np.float64))
                head_b1.append(np.asarray(mod.b1, dtype=np.float64))
                head_wout.append(wm * np.asarray(mod.w_out, dtype=np.float64))
                b_out_vec[k_idx] += wm * float(mod.b_out)
                lin_mat[k_idx] += wm * np.asarray(mod.linear_weights, dtype=np.float64)
                quad_mat[k_idx] += wm * np.asarray(mod.quadratic_weights, dtype=np.float64)
            w1_list.append(np.concatenate(head_w1, axis=0))
            b1_list.append(np.concatenate(head_b1, axis=0))
            w_out_list.append(np.concatenate(head_wout, axis=0))
        self._w1_all = np.concatenate(w1_list, axis=0)
        self._b1_all = np.concatenate(b1_list, axis=0)
        self._w_out_heads = np.stack(w_out_list, axis=0)
        self._b_out_vec = b_out_vec
        self._lin_mat = lin_mat
        self._quad_mat = quad_mat

    def decide_with_diagnostics(
        self, obs: Mapping[str, Any], hello: Mapping[str, Any] | None = None
    ) -> Json:
        """Sanitize obs, evaluate K-head E_mean and sigma_E across legal turns, and select lowest risk-adjusted turn."""
        was_gc = gc.isenabled()
        gc.disable()
        t0 = time.thread_time_ns()
        _ = hello
        clean = eb.sanitize_observation(obs)
        candidates = eb.generate_candidate_turns(clean)
        x_mat = np.stack(
            [eb.extract_candidate_features(clean, cand) for cand in candidates], axis=0
        )
        k_count = len(self.ensemble.heads)
        pre = x_mat @ self._w1_all.T + self._b1_all
        silu = pre / (1.0 + np.exp(-np.clip(pre, -30.0, 30.0)))
        silu_3d = silu.reshape(x_mat.shape[0], k_count, -1)
        mlp_e = np.sum(silu_3d * self._w_out_heads[None, :, :], axis=2) + self._b_out_vec[None, :]
        pot_e = x_mat @ self._lin_mat.T + 0.5 * ((x_mat * x_mat) @ self._quad_mat.T)
        head_energies_mat = mlp_e + pot_e

        e_means = np.mean(head_energies_mat, axis=1)
        sigmas = np.std(head_energies_mat, axis=1)
        risk_scores = e_means + float(self.ensemble.lambda_risk) * sigmas
        probs = boltzmann_action_probabilities(risk_scores.tolist(), self.ensemble.temperature)
        best_idx = int(np.argmin(risk_scores))
        elapsed_ms = (time.thread_time_ns() - t0) / 1_000_000.0
        (gc.enable if was_gc else gc.disable)()
        return {
            "turn": dict(candidates[best_idx]),
            "e_mean": float(e_means[best_idx]),
            "sigma_e": float(sigmas[best_idx]),
            "risk_adjusted_energy": float(risk_scores[best_idx]),
            "selected_prob": float(probs[best_idx]),
            "action_probabilities": [float(p) for p in probs],
            "head_energies": [float(v) for v in head_energies_mat[best_idx]],
            "max_sigma_e": float(np.max(sigmas)),
            "candidate_count": len(candidates),
            "elapsed_ms": float(elapsed_ms),
        }

    def decide(
        self, obs: Mapping[str, Any], hello: Mapping[str, Any] | None = None
    ) -> dict[str, Any]:
        """Return risk-averse lowest-energy legal turn compatible with scripts/victris_offline_harness.py."""
        return dict(self.decide_with_diagnostics(obs, hello)["turn"])


_DEFAULT_SELECTOR_BOT: VictrisCalibratedSelectorBot | None = None


def decide(obs: Mapping[str, Any], hello: Mapping[str, Any] | None = None) -> dict[str, Any]:
    """Module-level calibrated ensemble selector decision function compatible with scripts/victris_offline_harness.py."""
    global _DEFAULT_SELECTOR_BOT
    if _DEFAULT_SELECTOR_BOT is None:
        _DEFAULT_SELECTOR_BOT = VictrisCalibratedSelectorBot()
    return _DEFAULT_SELECTOR_BOT.decide(obs, hello)
