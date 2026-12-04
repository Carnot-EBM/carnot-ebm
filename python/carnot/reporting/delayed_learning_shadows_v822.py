"""REQ-REPORT-9517-V812: separate masked learners and descriptive diagnostics.

HONEST_HEURISTIC: the named literature tracks below expose simple, reproducible
proxies. They do not implement or certify the papers' theoretical guarantees.
Each row names its exact measured formula. No shadow can promote a primary head.
"""

from __future__ import annotations

from copy import deepcopy
import math
from typing import Any

import numpy as np
from scipy.special import expit

from carnot.memory import human_online_9099 as learner
from carnot.reporting.current_work_receipt import canonical_hash

Json = dict[str, Any]
TRACKS = [
    ("PITMonitor", "2603.13156", "pit_e"),
    ("E-Value Robustness Margin", "2610.23746", "margin"),
    ("Confounded E-Prediction", "2603.11134", "group_loss"),
    ("Batch E-Prediction", "2503.13050", "pit_e"),
    ("End-to-End Decision Calibration", "2409.20534", "accepted_loss"),
    ("GLCP", "2607.23165", "localized"),
    ("CRC Feasibility", "2606.29054", "floor"),
    ("KAN-CL", "2605.12306", "knot_penalty"),
    ("CSA", "2605.20270", "ville"),
    ("Dense-Sparse Knots", "2503.01195,2511.08570", "sparse"),
    ("KAC", "2503.21076", "rbf_gap"),
    ("Limited Feedback", "2605.14953,2608.07139", "loss"),
    ("Tau-ACI DMR", "2609.07251", "dmr"),
    ("Conformalized-KAN", "2504.15240", "interval"),
    ("Staggered Integral", "October 2026", "staggered"),
    ("LACE", "Tathe March 2026", "boundary"),
    ("Spline Activation Spectrum", "2610.00985", "spectrum"),
    ("MACI", "2602.01285", "group_loss"),
    ("ExAUL", "2506.14067", "regret"),
    ("Multilevel-KAN", "2603.04827", "conditioning"),
    ("Spline Locality", "2602.02056", "update_sparse"),
    ("OLCP-Hedge", "2605.05497", "localized"),
    ("Anytime-Valid CRC", "2602.04364", "ville"),
    ("Training-Conditional Regret", "2602.16537", "regret"),
    ("Tail-CRC", "2611.31065", "tail"),
    ("Sobolev Smoothness", "2509.19830", "smoothness"),
    ("Nonlinear Risk Regime", "OpenReview 2026", "margin"),
    ("CPC", "2603.02196", "likelihood"),
    ("E2-LoRA", "2605.27482", "concentration"),
    ("Corrupted OCP", "2605.20515", "corrupted"),
    ("Selective-CRC", "2512.12844", "accepted_loss"),
    ("MKAN", "2606.17886", "monotone"),
    ("CompCRC", "2611.11114", "cascade"),
    ("Randomized CRC", "2509.21404", "threshold_variance"),
    ("LEDGER", "2609.06921", "ccv"),
    ("OCEA", "2610.15011", "accepted_loss"),
    ("ORCA", "2604.01170", "quantile_shift"),
    ("NP-OGD", "2605.21107", "ccv"),
    ("OCPQ", "2608.07139", "loss"),
    ("Helmholtz", "2602.19498", "energy"),
    ("Audit-Certified Routing", "OpenReview 2026", "certification"),
    ("PCP", "OpenReview 2026", "efficiency"),
    ("Structured CRC Feasibility", "2606.29054", "floor"),
    ("Blackwell ACI", "2510.15824", "vector_norm"),
    ("Semi-Bandit OCP", "2604.17984", "accepted_loss"),
    ("Conformal Regret Sets", "2611.11973", "regret"),
    ("Stability-Compensated Calibration", "2611.21384", "drift"),
    ("Smoothed Small-Set", "2611.27315", "interval"),
    ("CA-OCRC", "2611.17059", "dmr"),
    ("Universal Delayed OCO", "2610.28058", "regret"),
    ("OCS", "NeurIPS 2026 OpenReview", "quantile_shift"),
    ("CES", "2611.10335", "interval"),
    ("CAELUM", "2611.10738", "margin"),
    ("CARM", "2611.06151", "accepted_loss"),
    ("TRACE", "2611.34954", "ccv"),
    ("PACE", "OpenReview ICML 2026", "quantile_shift"),
    ("Recursive Selection", "2610.12937", "thinned"),
    ("Abstention Policy", "2502.03159", "floor"),
    ("Delayed Verification Instability", "2606.27409", "oscillation"),
    ("Sequential Error Attribution", "step-rollback descriptive", "certification"),
    ("CCO", "2605.28807", "cco"),
    ("ITCR", "2606.08831", "cascade"),
    ("ProbeGuard", "2610.07570", "unanimous_wrong"),
    ("Retrospective", "2511.04275", "regret"),
    ("COP", "2512.07770", "accepted_loss"),
    ("Swap-Regret", "carried descriptive", "regret"),
    ("Coverage-Collapse", "2604.23987", "collapse"),
    ("Verify-to-Amplify", "2603.03538", "soundness"),
    ("UP-OCP", "2602.03168", "portfolio"),
    ("Nested Multi-Level", "2605.12668", "nested"),
    ("Harmonic-Weight Calibration", "2610.07740", "harmonic"),
    ("SCoRE", "2603.24704", "ville"),
    ("p-to-e", "carried descriptive", "pit_e"),
    ("COMA", "2403.15527", "portfolio"),
    ("ATTS", "2509.15148", "cascade"),
    ("GMOCP", "2506.20898", "group_loss"),
]


def abstention_floor(errors: int, n: int, alpha: float) -> float:
    """Count the fewest discarded errors that can meet alpha in a finite panel."""
    return max(0, math.ceil((errors - alpha * n) / (1 - alpha))) / n


def replay(request: Json, labels: list[list[int]], audit: Any, tracking: Any) -> list[Json]:
    """Replay queried siblings on isolated heads; account for actual capacity availability."""
    configs = (
        []
        if audit is None
        else [
            ("escalation_only", 0.0, None, 1),
            ("audited_deferral", 0.1, None, 1),
            ("audited_deferral", 0.25, None, 1),
        ]
    )
    configs += (
        []
        if tracking is None
        else [("ca_ocrc", 0.0, c, delay) for c in [1, 2, 5] for delay in [1, 3]]
    )
    rows = []
    for arm in ["adaptive_spline", "temperature_only_spline"]:
        for regime, alpha, capacity, delay in configs:
            print(
                f"[exp9731-shadow] before arm={arm} regime={regime} alpha={alpha} C={capacity} delay={delay}",
                flush=True,
            )
            theta = np.array(request["initial"][arm])
            acc = np.zeros_like(theta)
            cal = expit(np.asarray(request["guard_design"]["spline"]) @ theta)
            residuals = np.max(np.abs(cal - request["guard_labels"]).reshape(50, 3), axis=1)
            threshold = float(np.sort(residuals)[math.ceil(51 * 0.9) - 1])
            u, total = 0.0, 0.0
            pending: list[tuple[int, list[int]]] = []
            for tick in range(5 + delay):
                if tick < 5:
                    phi = np.asarray(request["online_design"]["spline"])[tick]
                    probabilities = expit(np.exp(-u) * (phi @ theta))
                    chosen = []
                    available = capacity is None or len(pending) < capacity
                    for j, p in enumerate(probabilities):
                        qid = request["online_qids"][tick]
                        pi = (
                            min(1.0, capacity / (5 * delay))
                            if capacity
                            else (1.0 if 0.1 < p < 0.9 else alpha)
                        )
                        pi = pi if available else 0.0
                        uniform = tracking[qid, j] if capacity else audit[qid, j]
                        queried = uniform < pi
                        if queried:
                            chosen.append(j)
                        loss = float((p - labels[tick][j]) ** 2)
                        rows.append(
                            dict(
                                stream_id=request["stream_id"],
                                qid=qid,
                                group=tick,
                                sibling=j,
                                arm=arm,
                                regime=regime,
                                alpha=alpha,
                                capacity=capacity,
                                delay=delay,
                                seed=787245 if capacity else 785225,
                                value=float(p),
                                raw_logit=float(np.exp(-u) * (phi[j] @ theta)),
                                pi_i=float(pi),
                                queried=queried,
                                loss=loss,
                                ipw_loss=loss / pi if queried else 0.0,
                                query_numerator=int(queried),
                                query_denominator=1,
                                preserved_conformal_set=[
                                    y for y in [0, 1] if abs(float(p) - y) <= threshold
                                ],
                                set_scope="frozen_initial_CAL50_qid_max_residual_alpha_010",
                                label_cost_scope="counterfactual queries; scoring uses released primary labels",
                                pending_after=len(pending) + int(bool(chosen)),
                                state_hash=canonical_hash([theta.tolist(), acc.tolist(), u, total]),
                                parameters=theta.tolist(),
                                accumulator=acc.tolist(),
                                temperature=u,
                                status="completed",
                                exclusion_reason=None,
                                censor_reason=None,
                            )
                        )
                    if chosen:
                        pending.append((tick, chosen))
                due = [(g, js) for g, js in pending if g + delay <= tick]
                for group, selected in due:
                    candidate, memory, v, memory_u = theta.copy(), acc.copy(), u, total
                    for j in selected:
                        phi = request["online_design"]["spline"][group][j]
                        if arm == "adaptive_spline":
                            candidate, memory = learner.step(
                                candidate,
                                memory,
                                request["initial"][arm],
                                phi,
                                labels[group][j],
                                False,
                            )
                        else:
                            v, memory_u = learner.temperature_step(
                                v, memory_u, float(candidate @ phi), labels[group][j]
                            )
                    guard = learner.guard(
                        np.exp(-v) * candidate,
                        request["initial"][arm],
                        request["guard_design"]["spline"],
                        request["guard_labels"],
                    )
                    if guard["passed"]:
                        theta, acc, u, total = candidate, memory, v, memory_u
                    pending.remove((group, selected))
            print(f"[exp9731-shadow] after arm={arm} regime={regime}", flush=True)
    return rows


def diagnostics(request: Json, state: Json, labels: list[list[int]]) -> list[Json]:
    """Expose paper-inspired quantities with formulas, without a certification claim."""
    result = []
    phi = np.asarray(request["online_design"]["spline"])
    initial = state["snapshots"][0]
    cal = expit(
        np.asarray(request["guard_design"]["spline"]) @ request["initial"]["adaptive_spline"]
    )
    residual = np.abs(cal - request["guard_labels"])
    quantile = float(np.quantile(residual, 0.9, method="higher"))
    for group in range(5):
        before, after = state["snapshots"][1 + 2 * group : 3 + 2 * group]
        theta = np.asarray(after["coefficients"]["adaptive_spline"])
        delta = theta - before["coefficients"]["adaptive_spline"]
        p = np.array(
            [
                r["value"]
                for r in state["rows"]
                if r["arm"] == "adaptive_spline" and r["group"] <= group
            ]
        ).reshape(-1, 3)
        y = np.asarray(labels[: group + 1])
        losses = (p - y) ** 2
        accepted = p <= 0.1
        base = expit(np.asarray(initial["logits"]["adaptive_spline"]["online"])[: group + 1])
        knots = phi[: group + 1, :, 8:].reshape(-1, 49)
        eigen = np.linalg.svd(knots, compute_uv=False)
        norms = np.sum(knots * knots, axis=0)
        sparse = norms < np.median(norms)
        pit = (1 + np.sum(residual[:, None] <= np.abs(p.ravel() - y.ravel()), axis=0)) / 151
        factors = np.cumprod(1 + 0.5 * (pit - 0.5))
        domain = request.get("online_domains", ["fixture"] * 5)[group]
        domains = np.array(request.get("guard_domains", ["fixture"] * 150))
        weights = (
            np.exp(-np.abs(cal - p[-1].mean()))
            * np.where(domains == domain, 1, 0.25)
            * np.exp(-np.arange(150, 0, -1) / 150)
        )
        token_tail = request.get("online_token_surprise", [[[0.0]] * 3] * 5)[group]
        metrics = {
            "loss": (float(losses.mean()), "mean((p-y)^2) on released online labels"),
            "pit_e": (
                float(factors[-1]),
                "product(1+0.5*(CAL_residual_rank/151-0.5)); diagnostic only",
            ),
            "margin": (
                float(np.mean(np.abs(p - 0.5)) - quantile),
                "mean(abs(p-0.5))-CAL_residual_q90",
            ),
            "group_loss": (float(np.max(losses.mean(axis=1))), "max released-qid mean Brier"),
            "accepted_loss": (
                float(np.sum(accepted * y) / max(1, accepted.sum())),
                "sum(accepted*y)/max(1,accepted_count)",
            ),
            "localized": (
                float(np.average(residual, weights=weights)),
                "CAL residual weighted by exp(-score_distance), same_domain=1/other=.25, exp(-fixed_CAL_age/150); descriptive",
            ),
            "floor": (
                abstention_floor(int(y.sum()), y.size, 0.1),
                "max(0,ceil((errors-alpha*n)/(1-alpha)))/n; exact best-case discarded fraction, alpha=.1",
            ),
            "knot_penalty": (
                float(
                    np.sum(
                        norms
                        * (theta[8:] - np.asarray(initial["coefficients"]["adaptive_spline"])[8:])
                        ** 2
                    )
                ),
                "sum(active_knot_squared_mass*coefficient_shift^2)",
            ),
            "ville": (
                float(max(factors) / (20 * 3)),
                "max diagnostic e_proxy/(20*3), grid=[.05,.1,.25]; no anytime guarantee",
            ),
            "sparse": (
                float(np.sum(norms[sparse]) / max(1e-12, norms.sum())),
                "sparse_knot_activation_mass/total_mass",
            ),
            "rbf_gap": (
                float(np.mean((np.exp(-(phi[group, :, 1:8] ** 2)) - phi[group, :, 1:8]) ** 2)),
                "mean((RBF(x)-linear_spline_coordinates)^2); no fitted RBF arm",
            ),
            "dmr": (float(3 / (group + 1)), "tau/L with tau=3 and released memory L"),
            "interval": (
                float(min(1, p[-1].mean() + quantile) - max(0, p[-1].mean() - quantile)),
                "clipped CAL residual interval width; not claimed paper coverage",
            ),
            "staggered": (
                float(np.mean(losses[::2])),
                "mean Brier on staggered even feedback horizon",
            ),
            "boundary": (
                float(losses[-1].mean() - losses[0].mean()),
                "current minus first qid Brier; domain-boundary proxy",
            ),
            "spectrum": (
                float(eigen[0]),
                "largest singular value of occupied frozen knot activations",
            ),
            "regret": (
                float(np.sum(losses - (base - y) ** 2)),
                "cumulative Brier minus frozen-reference Brier",
            ),
            "conditioning": (
                float(eigen[0] / max(eigen[-1], 1e-12)),
                "largest/min singular value, denominator floor1e-12; no knot refinement",
            ),
            "update_sparse": (
                float(np.mean(np.abs(delta[8:]) > 1e-12)),
                "fraction knot coefficient shifts above1e-12",
            ),
            "tail": (
                float(
                    np.mean(
                        [np.mean(sorted(z)[-max(1, math.ceil(len(z) / 10)) :]) for z in token_tail]
                    )
                ),
                "mean sibling upper-decile retained token surprise; fixtures explicitly carry zero-only tails",
            ),
            "smoothness": (
                float(np.linalg.norm(np.diff(theta[8:].reshape(7, 7), n=2, axis=1))),
                "L2 second difference of frozen-knot coefficients",
            ),
            "likelihood": (
                float(np.mean(np.log(np.clip(p, 1e-12, 1) / np.clip(base, 1e-12, 1)))),
                "mean log current/reference error-probability ratio",
            ),
            "concentration": (
                float(np.max(delta**2) / max(1e-12, np.sum(delta**2))),
                "largest coordinate energy/total update energy",
            ),
            "corrupted": (
                float(np.mean((p.ravel() - (y.ravel() ^ (np.arange(y.size) % 20 == 0))) ** 2)),
                "Brier with fixed every20th released label flipped; no primary mutation",
            ),
            "monotone": (
                float(
                    np.mean(np.diff(np.exp(np.clip(theta[8:].reshape(7, 7), -50, 50)), axis=1) >= 0)
                ),
                "fraction nondecreasing exponential knot coefficient pairs",
            ),
            "cascade": (
                float(y[accepted].sum() / max(1, y.size) + 0.05),
                "screening accepted-error mass plus fixed delayed-head risk budget .05",
            ),
            "threshold_variance": (
                float(
                    np.var(
                        [
                            np.quantile(
                                residual[np.random.default_rng(8229731 + j).integers(0, 150, 150)],
                                0.9,
                            )
                            for j in range(16)
                        ]
                    )
                ),
                "variance of16 frozen-seed bootstrap CAL q90 thresholds",
            ),
            "ccv": (
                float(np.maximum(0, losses.mean(axis=1) - 0.1).sum()),
                "sum positive released-qid Brier-alpha, alpha=.1",
            ),
            "quantile_shift": (
                float(np.quantile(np.abs(p - y), 0.9) - quantile),
                "released residual q90 minus initial CAL q90",
            ),
            "energy": (
                float(
                    np.mean(-np.logaddexp(0, before["logits"]["adaptive_spline"]["online"][group]))
                ),
                "mean binary pre-softmax energy -logaddexp(0,z), T=1",
            ),
            "certification": (
                float(state["rollback_checks"][group * 5]["passed"]),
                "observed original CAL guard decision; no new certification",
            ),
            "efficiency": (
                float(accepted.mean() / (1 + np.linalg.norm(theta))),
                "acceptance fraction/(1+coefficient L2), no measured joules",
            ),
            "vector_norm": (
                float(np.linalg.norm([losses.mean() - 0.1, accepted.mean()])),
                "norm([mean_Brier-alpha, acceptance_fraction])",
            ),
            "drift": (
                float(after["label_free_changes"]["adaptive_spline"]["mean_probability_drift"]),
                "mean absolute retained TEST probability change, no TEST labels",
            ),
            "thinned": (
                float(np.mean(losses.ravel()[::2])),
                "fixed even-index thinning mean Brier; not Beta-chain replication",
            ),
            "oscillation": (
                float(np.mean(np.sign(p[-1] - base[-1]) != np.sign(p[0] - base[0]))),
                "fraction sibling update-direction sign changes",
            ),
            "cco": (
                float(losses.mean() + np.mean((p - base) ** 2)),
                "mean Brier+mean squared conservative-baseline deviation, bounded delay1",
            ),
            "unanimous_wrong": (
                float(np.mean(np.all(p >= 0.5, axis=1) & np.all(y == 0, axis=1))),
                "fraction qids with unanimous predicted error but all labels correct",
            ),
            "collapse": (
                float(np.mean(np.abs(p - y) > quantile)),
                "released residual exceedance fraction against initial CAL q90",
            ),
            "soundness": (
                float(1 - y[accepted].sum() / max(1, accepted.sum())),
                "observed accepted correctness, denominator floor1; report counts separately",
            ),
            "portfolio": (
                float(np.mean((0.5 * p + 0.5 * base - y) ** 2)),
                "equal-weight current/frozen portfolio Brier",
            ),
            "nested": (
                float(np.mean(np.abs(p - y) <= quantile)),
                "empirical membership in fixed nested residual interval",
            ),
            "harmonic": (
                float(np.average(losses.mean(axis=1), weights=1 / np.arange(1, group + 2))),
                "harmonic-weight released-qid Brier",
            ),
        }
        for name, paper, key in TRACKS:
            value, formula = metrics[key]
            result.append(
                dict(
                    track=name,
                    paper=paper,
                    stream_id=request["stream_id"],
                    group=group,
                    qid=request["online_qids"][group],
                    value=value,
                    formula=formula,
                    numerator=value,
                    denominator=1,
                    status="completed",
                    non_interfering=True,
                    implementation_scope="descriptive_proxy_not_paper_replication",
                )
            )
    return result
