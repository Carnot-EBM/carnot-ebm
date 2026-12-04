"""REQ-REPORT-9756-SHADOW-4: descriptive paper-inspired traces, never certificates.

These small diagnostics expose their formulas. They do not reproduce the papers'
full algorithms, assumptions or guarantees and cannot influence primary updates.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np

Json = dict[str, Any]
TRACKS = [
    (
        "2609.30811",
        "Counterfactual IPW OCP",
        "IPW residual with full-feedback propensity=1; q <- clip(q+.05*(miscoverage-.1),0,1)",
    ),
    (
        "2602.20151",
        "Non-Monotonic CRC",
        "post-release selective risk over threshold grid [.1,.3,.5,.7,.9]; no monotonicity assumption or certificate",
    ),
    (
        "2512.09850",
        "Conformal Bandits",
        "prior-block minimum mean Brier arm, observed full-feedback regret against block best; no bandit or coverage claim",
    ),
    (
        "2603.24704",
        "SCoRE",
        "descriptive bounded e-style factor (1-p)/.9 on accepted rows; no exchangeability or risk certificate",
    ),
    (
        "2604.17984",
        "Semi-bandit OCP",
        "full-information exponential weights exp(-cumulative mean Brier), no semi-bandit censoring",
    ),
    (
        "2605.20515",
        "Corrupted Feedback OCP",
        "risk sensitivity interval [max(0,risk-.1),min(1,risk+.1)] for declared corruption budget .1",
    ),
    (
        "2605.20270",
        "CSA",
        "descriptive Ville-style product 1+.5*(.1-observed_error) on accepted cases; no anytime guarantee",
    ),
    (
        "2602.13110",
        "SCOPE",
        "binary entropy selection <=.3 nats; no pairwise judge or bidirectional preference measurement",
    ),
]


def summarize(state: Json) -> Json:
    """Read sealed stream rows and released outcomes without mutating learner state."""
    rows = state["rows"]
    arms = sorted({r["arm"] for r in rows})
    cumulative = {a: 0.0 for a in arms}
    q, score_log, csa_log = 0.9, 0.0, 0.0
    traces: dict[str, list[Json]] = {paper: [] for paper, _, _ in TRACKS}
    for block in sorted({r["block"] for r in rows}):
        selected = min(arms, key=lambda a: (cumulative[a], a))
        losses = {}
        for arm in arms:
            subset = [r for r in rows if r["block"] == block and r["arm"] == arm]
            p = np.asarray([r["p_error"] for r in subset])
            y = np.asarray([state["outcomes"][r["unit_id"]] for r in subset])
            losses[arm] = float(np.mean((p - y) ** 2))
        primary = [r for r in rows if r["block"] == block and r["arm"] == "adaptive_raw_energy"]
        p = np.asarray([r["p_error"] for r in primary])
        y = np.asarray([state["outcomes"][r["unit_id"]] for r in primary])
        residual = np.abs(p - y)
        miscoverage = float(np.mean(residual > q))
        before_q = q
        q = float(np.clip(q + 0.05 * (miscoverage - 0.1), 0, 1))
        accepted = p <= 0.1
        count = int(accepted.sum())
        risk = float(y[accepted].mean()) if count else None
        grid = []
        for threshold in [0.1, 0.3, 0.5, 0.7, 0.9]:
            mask = p <= threshold
            grid.append(
                dict(
                    threshold=threshold,
                    accepted=int(mask.sum()),
                    risk=float(y[mask].mean()) if mask.any() else None,
                )
            )
        score_log += float(np.log(np.maximum((1 - p[accepted]) / 0.9, 1e-15)).sum())
        csa_log += float(np.log(1 + 0.5 * (0.1 - y[accepted])).sum())
        entropy = -(p * np.log(np.maximum(p, 1e-15)) + (1 - p) * np.log(np.maximum(1 - p, 1e-15)))
        scope_mask = entropy <= 0.3
        weights = np.exp(-np.asarray([cumulative[a] for a in arms]))
        weights /= weights.sum()
        values: list[Json] = [
            dict(
                propensity=1.0,
                ipw_weight=1.0,
                threshold_before=before_q,
                threshold_after=q,
                miscoverage=miscoverage,
            ),
            dict(threshold_grid=grid),
            dict(
                selected_from_prior_blocks=selected,
                chosen_brier=losses[selected],
                block_best_brier=min(losses.values()),
                regret=losses[selected] - min(losses.values()),
            ),
            dict(accepted=count, observed_risk=risk, descriptive_log_e=score_log),
            dict(arms=arms, prior_weights=weights.tolist(), full_feedback=True),
            dict(
                accepted=count,
                observed_risk=risk,
                corruption_budget=0.1,
                risk_interval=[max(0.0, risk - 0.1), min(1.0, risk + 0.1)]
                if risk is not None
                else None,
            ),
            dict(
                accepted=count, descriptive_log_wealth=csa_log, descriptive_wealth=math.exp(csa_log)
            ),
            dict(
                accepted=int(scope_mask.sum()),
                observed_risk=float(y[scope_mask].mean()) if scope_mask.any() else None,
                entropy_cutoff=0.3,
            ),
        ]
        for (paper, _, _), value in zip(TRACKS, values, strict=True):
            traces[paper].append(dict(block=block, **value))
        for arm in arms:
            cumulative[arm] += losses[arm]
    return dict(
        non_interfering=True,
        test_label_access_count=0,
        methodology="HONEST_HEURISTIC: post hoc descriptive proxies on released stream outcomes; no paper implementation or formal coverage claim",
        tracks=[
            dict(
                paper_arxiv=p,
                source_url="https://arxiv.org/abs/" + p,
                name=n,
                formula=f,
                descriptive_only=True,
                affects_updates=False,
                affects_promotion=False,
                trace=traces[p],
            )
            for p, n, f in TRACKS
        ],
    )
