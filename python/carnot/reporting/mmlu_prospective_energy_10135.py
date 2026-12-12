"""REQ-V853-MMLU-STAT-1: fit small selectors before unopened TEST evaluation.

Frozen logits support proxy calibration. They do not establish deployment guarantees.
"""

from __future__ import annotations

import argparse
from copy import deepcopy
from datetime import UTC, datetime
import json
import math
import os
from pathlib import Path
import platform
import sys
import threading
import time
from typing import Any

from coverage import Coverage
import numpy as np
import pyarrow.parquet as pq
from scipy.optimize import minimize
from scipy.special import expit

from carnot.reporting.acl_prospective_energy_9987 import probability, raw_score
from carnot.reporting.ai2science_prospective_energy_10069 import (
    bcea_actions as bcea_actions,
    prefix,
    tail_statistic as tail_statistic,
)
from carnot.reporting.codeagent_prospective_energy_10040 import ebh
from carnot.reporting.current_work_receipt import canonical_hash
from carnot.reporting.dialogue_prospective_energy_9812 import matrix, metrics, publish, ref
from carnot.reporting.halueval_admission_9788 import require
from carnot.reporting.mmlu_admission_10134 import (
    clock_state as clock_state,
    read,
    verifier_check as verifier_check,
)
from carnot.reporting.mmlupro_prospective_energy_9958 import touckan_loss
from carnot.reporting.pad512_runtime_runner_9774 import command
from carnot.reporting.qa_prospective_energy_9825 import cp_upper
from carnot.reporting.static_energy_v822 import objective, temperature
from carnot.testing.code_importers import code_importers

Json = dict[str, Any]
ROOT = Path(__file__).resolve().parents[3]
EXPERIMENT, TASK, MILESTONE = 10135, "exp10135-mmlu-prospective-energy", "2026.12.853"
NAME = "experiment_10135_v853_mmlu_prospective_energy"
CLI = f"scripts/experiments/{NAME}.py"
TEST = "tests/python/test_v853_mmlu_prospective_energy_10135.py"
SPEC = "openspec/capabilities/v853-mmlu-prospective-energy-10135/spec.md"
OWNED = ["python/carnot/reporting/mmlu_prospective_energy_10135.py", CLI]
POLICY, SEED = "current_milestone_only_v1", 10135
PRIMARY, CONTROL = "localized_contrastive_energy", "probability_length_rich"
TRAINED = [
    PRIMARY,
    CONTROL,
    "combined_rich",
    "legacy_raw_energy",
    "cgm_semantic_energy",
    "cgm_prob_control",
    "touckan_energy",
    "spilled_energy_control",
    "rank_gap_energy",
    "fes_free_energy_proxy",
    "hallufield_thermo_energy",
]
SOURCES = dict(
    ragtruth_qa=10112,
    ragtruth_summary=10098,
    ragtruth_data2txt=10084,
    ai2science=10069,
    codeagent=10040,
    truthfulqa=10026,
    wiki=10012,
    acl=9987,
    mmlupro=9958,
    nlifever=9933,
    tool=9920,
    readme=9907,
    summ=9894,
    gsmplus=9881,
    prmbench=9868,
    fever=9838,
    qa=9825,
    dialogue=9812,
    general=9799,
)
TRANSFERS = {d + "_localized_transfer": (d, PRIMARY) for d in SOURCES}
ARMS = [*TRAINED, *TRANSFERS]
ALPHAS = [0.1, 0.2, 0.4]
QA = ["cold_replay", "verifier_check", "row_lint"]
REQUIRED = [
    "ast_importers",
    "owned_pytest",
    "ruff",
    "format",
    "mypy",
    "spec",
    "owned_statement_coverage",
    *QA,
]
PINS = dict(
    admission=(
        "results/experiment_10134_v853_mmlu_admission.json",
        "sha256:a377a70c915d1a252f8b3e3c58c969b2d319660e9c0c23b0eb0263bfdff685f8",
    ),
    authority=(
        "results/experiment_10118_v852_mmlu_cohort_authority.json",
        "sha256:25134d4b92c026dc6009086be664c5dad98c0c5b50ae0274ebd9af685d06d418",
    ),
    contract=(
        "results/experiment_10131_v853_contract.json",
        "sha256:e52818659dcdb7837fdc83a5bd4c505dc5bc1c4ae0106ee0add42374e21c5c93",
    ),
)


def progress(phase: str) -> None:
    """Flush phases so the operator can detect stalled calls."""
    print(f"[exp10135] phase={phase} timestamp={datetime.now(UTC).isoformat()}", flush=True)


def mark(clock: Json, name: str) -> None:
    """Keep measured spans separate from pass or fail decisions."""
    require(name not in clock["phases"], "duplicate_phase")
    end = time.monotonic() - clock["began"]
    clock["phases"][name] = dict(
        start_s=clock["boundary"], end_s=end, duration_s=end - clock["boundary"]
    )
    clock["boundary"] = end
    progress(name + "_after")


def heartbeat(stop: Any, clock: Json) -> None:
    """Keep native calls visible during long work."""
    while not stop.wait(45):
        progress(f"heartbeat elapsed_s={time.monotonic() - clock['began']:.1f}")


def population(rows: list[Json]) -> None:
    """Keep independent questions in their sealed role order."""
    require(
        len(rows)
        == len({r["item_id"] for r in rows})
        == len({r["question_sha256"] for r in rows})
        == 900
        and [r["selection_order"] for r in rows] == list(range(900))
        and [r["static_role"] for r in rows]
        == ["TRAIN360"] * 360 + ["CAL240"] * 240 + ["TEST300"] * 300,
        "population_drift",
    )


def source(root: Path) -> Json:
    """Authenticate public inputs without following the TEST source or vault."""
    progress("input_authentication_before")
    refs = {k: dict(path=str(root / p), sha256=h) for k, (p, h) in PINS.items()}
    admitted, authority, contract = [read(refs[k]) for k in PINS]
    require(
        all(
            type(v["experiment_id"]) is int and v["experiment_id"] == n
            for v, n in [(admitted, 10134), (authority, 10118), (contract, 10131)]
        )
        and admitted["milestone"] == contract["milestone"] == MILESTONE
        and authority["milestone"] == "2026.12.852",
        "source_identity_drift",
    )
    require(
        admitted["mmlu_admission_ready_score"] == contract["contract_ready_score"] == 1
        and admitted["label_access_count"] == 0
        and admitted["evaluator_vault_unopened"] is authority["evaluator_vault_unopened"] is True,
        "admission_not_ready",
    )
    refs.update(
        static=admitted["admitted_views_reference"]["static"],
        roster=authority["public_roster_reference"],
        role_seal=authority["role_seal_reference"],
    )
    static, public, sealed = [read(refs[k]) for k in ["static", "roster", "role_seal"]]
    require(
        sealed["public_roster_reference"] == refs["roster"]
        and sealed["roles_sealed_timestamp_ns"]
        == authority["roles_sealed_timestamp_ns"]
        < authority["label_materialization_timestamp_ns"],
        "role_seal_drift",
    )
    rows = [
        deepcopy(r)
        for role in ["TRAIN360", "CAL240", "TEST300"]
        for r in static["splits"][role]["rows"]
    ]
    population(rows)
    population(public["rows"])
    cuts = np.quantile([r["answer_token_count"] for r in rows[:360]], [1 / 3, 2 / 3])
    for row, pub in zip(rows, public["rows"], strict=True):
        require(
            all(
                row[k] == pub[k]
                for k in [
                    "item_id",
                    "static_role",
                    "selection_order",
                    "question_sha256",
                    "answer_token_count",
                    "subject",
                    "macro_discipline",
                ]
            )
            and pub["source_split"] == ("validation" if row["selection_order"] < 600 else "test")
            and all(np.isfinite(v).all() for v in row["features"].values()),
            "alignment_drift",
        )
        row.update({k: pub[k] for k in ["source_split", "source_row_id", "answer", "question"]})
        row["answer_length_tertile"] = ["short", "medium", "long"][
            int(np.searchsorted(cuts, row["answer_token_count"], side="right"))
        ]
        f = row["features"]
        f["spilled_energy_control"] = [f[PRIMARY][i] for i in [0, 7, 8, 9, 10]]
        f["rank_gap_energy"] = [
            v
            for mode in ["conditional", "unconditional"]
            for rank in range(1, 5)
            for v in f[f"{mode}_rank_gap_{rank}"]
        ]
        f["fes_free_energy_proxy"] = [
            v for mode in ["conditional", "unconditional"] for v in f[mode + "_T1.0_free_energy_t"]
        ]
        f["hallufield_thermo_energy"] = [
            v
            for mode in ["conditional", "unconditional"]
            for field in ["energy_range_t", "entropy_range_t"]
            for v in f[mode + "_hallufield_" + field]
        ]
    frozen = {}
    for domain, number in SOURCES.items():
        refs[domain + "_authority"] = contract[f"retained_exp{number}_reference"]
        prior = read(refs[domain + "_authority"])
        require(
            type(prior["experiment_id"]) is int
            and prior["experiment_id"] == number
            and prior["verdict_class"] == "positive",
            "retained_authority_drift",
        )
        refs[domain] = prior["fitted_heads_reference"]
        frozen[domain] = read(refs[domain])["heads"]
        progress("authority_authenticated_" + domain)
    progress("input_authentication_after")
    return dict(
        root=str(root),
        rows=rows,
        sources=refs,
        frozen_heads=frozen,
        target_model=admitted["target_model"],
        vault=dict(source=authority["source_references"]["validation"], authorized_rows=rows[:600]),
        evaluator_vault_reference=authority["evaluator_vault_reference"],
    )


def authorized_annotations(rows: list[Json], vault: Json) -> Any:
    """Authorize selectors before decoding official validation answer keys."""
    require(
        bool(rows)
        and len({r["static_role"] for r in rows}) == 1
        and len({r["item_id"] for r in rows}) == len(rows)
        and all(
            r["source_split"] == "validation"
            and (
                r["static_role"] == "TRAIN360"
                and 0 <= r["selection_order"] < 360
                or r["static_role"] == "CAL240"
                and 360 <= r["selection_order"] < 600
            )
            for r in rows
        ),
        "annotation_role_forbidden",
    )
    allowed = {r["item_id"]: r for r in vault["authorized_rows"]}
    require(all(r == allowed.get(r["item_id"]) for r in rows), "annotation_authorization")
    receipt = vault["source"]
    require(ref(Path(receipt["path"])) == receipt, "annotation_source_hash_drift")
    indices = [int(r["source_row_id"].split(":")[1]) for r in rows]
    reader: Any = pq.read_table
    selected = (
        reader(receipt["path"], columns=["question", "subject", "choices", "answer"])
        .take(indices)
        .to_pylist()
    )
    labels = []
    for row, raw in zip(rows, selected, strict=True):
        require(
            raw["question"] == row["question"]
            and raw["subject"] == row["subject"]
            and row["answer"] in raw["choices"]
            and 0 <= raw["answer"] < len(raw["choices"]),
            "annotation_identity_drift",
        )
        labels.append(int(row["answer"] != raw["choices"][raw["answer"]]))
    return np.asarray(labels, dtype=int)


def train(arm: str, rows: list[Json], y: Any, primary: Json) -> Json:
    """Fit transforms inside each TRAIN fold to keep validation independent."""
    require(
        arm in TRAINED
        and bool(rows)
        and all(r["static_role"] == "TRAIN360" and r["selection_order"] < 360 for r in rows)
        and np.asarray(y).shape == (len(rows),)
        and np.isin(y, [0, 1]).all(),
        "train_only_required",
    )
    groups = (
        [PRIMARY, CONTROL]
        if arm == "combined_rich"
        else [
            {
                "legacy_raw_energy": "raw_energy",
                "cgm_semantic_energy": "cgm_energy",
                "cgm_prob_control": "cgm_probability_control",
                "touckan_energy": PRIMARY,
            }.get(arm, arm)
        ]
    )
    x = matrix(rows, groups, arm == "combined_rich")
    mean, std = x.mean(0), x.std(0)
    std[std == 0] = 1.0
    z = (x - mean) / std
    phi = np.column_stack((np.ones(len(rows)), z))
    head: Json = dict(
        kind="linear",
        feature_groups=groups,
        drop_shared_length=arm == "combined_rich",
        mean=mean.tolist(),
        std=std.tolist(),
    )
    fun: Any = objective
    args: tuple[Any, ...] = (phi, y)
    initial = np.zeros(phi.shape[1])
    if arm == "touckan_energy":
        head.update(
            kind=arm,
            citation="https://arxiv.org/abs/2610.29909",
            adaptation="Small tanh and Chebyshev binary selector on frozen logits",
        )
        initial = np.r_[
            np.random.default_rng(SEED).normal(0, 0.5, size=x.shape[1] * 3), np.zeros(10)
        ]
        fun, args = touckan_loss, (z, y)
    result = minimize(
        fun,
        initial,
        args=args,
        method="L-BFGS-B",
        jac=True,
        options=dict(maxiter=2000, gtol=1e-7, ftol=1e-12),
    )
    require(
        result.success and np.isfinite(result.x).all() and np.isfinite(result.fun),
        "nonconvergence:" + arm,
    )
    if arm == "touckan_energy":
        head.update(
            scales=result.x[:-10].reshape(x.shape[1], 3).tolist(),
            coefficients=result.x[-10:].tolist(),
        )
    else:
        head.update(weights=result.x[1:].tolist(), bias=float(result.x[0]))
    head.update(
        fit_role="TRAIN360",
        fit_item_ids=[r["item_id"] for r in rows],
        training_support=len(rows),
        optimizer_success=True,
        optimizer_loss=float(result.fun),
        iterations=int(result.nit),
    )
    return head


def pure_fit(rows: list[Json], y: Any, frozen: Json, clock: Json) -> tuple[Json, Json]:
    """Choose temperatures and ordered candidate cuts using TRAIN360 alone."""
    require(
        len(rows) == 360 and all(r["static_role"] == "TRAIN360" for r in rows), "pure_train_only"
    )
    folds = np.empty(360, dtype=int)
    counts: dict[tuple[int, str], int] = {}
    for i, row in enumerate(rows):
        key = int(y[i]), row["answer_length_tertile"]
        counts[key] = counts.get(key, 0) + 1
        folds[i] = (counts[key] - 1) % 5
    oof = {a: np.empty(360) for a in TRAINED}
    fold_rows = []
    for fold in range(5):
        progress(f"OOF_fold_{fold}_before")
        ti, vi = np.flatnonzero(folds != fold), np.flatnonzero(folds == fold)
        tr, vr = [rows[i] for i in ti], [rows[i] for i in vi]
        local: Json = {}
        for arm in TRAINED:
            progress(f"OOF_fold_{fold}_arm_{arm}_before")
            local[arm] = train(arm, tr, y[ti], local.get(PRIMARY, {}))
            oof[arm][vi] = raw_score(local[arm], vr)
        fold_rows.append(dict(train_indices=ti.tolist(), validation_indices=vi.tolist()))
        progress(f"OOF_fold_{fold}_after")
    heads: Json = {}
    choices: Json = {}
    for arm in TRAINED:
        progress("in_domain_fit_before_" + arm)
        chosen, losses = temperature(oof[arm], y)
        head = train(arm, rows, y, heads.get(PRIMARY, {}))
        head["calibration"] = dict(temperature=chosen, calibration_role="TRAIN360_OOF5")
        p = expit(oof[arm] / chosen)
        heads[arm] = head
        choices[arm] = dict(
            temperature=chosen,
            temperature_logloss=losses,
            oof_raw_logits=oof[arm].tolist(),
            threshold_sequence=np.unique(np.quantile(p, np.arange(4, 19) / 20)).tolist(),
        )
    progress("in_domain_fitting_after")
    progress("11_head_TRAIN360_fit_after")
    progress("19_authority_zero_shot_scoring_before")
    for arm, (domain, name) in TRANSFERS.items():
        heads[arm] = deepcopy(frozen[domain][name])
        p = probability(heads[arm], rows)
        choices[arm] = dict(
            zero_refitting=True,
            calibration_source="unchanged retained source",
            threshold_sequence=np.unique(np.quantile(p, np.arange(4, 19) / 20)).tolist(),
        )
        progress("transfer_scored_" + arm)
    for choice in choices.values():
        choice.update(folds=fold_rows, selection_role="TRAIN360 only", cal240_access=False)
    progress("19_authority_zero_shot_scoring_after heads=19")
    return heads, choices


def betting(scores: Any, labels: Any, alpha: float) -> Json:
    """Use predictable bounded bets in 22 fixed score and random orders."""
    p, y = np.asarray(scores), np.asarray(labels)
    rng = np.random.default_rng(SEED)
    orders = [np.argsort(p, kind="stable"), np.argsort(-p, kind="stable")]
    orders += [rng.permutation(len(y)) for _ in range(20)]
    ordered = np.asarray([y[o] for o in orders])
    prior = (np.cumsum(ordered, axis=1) - ordered) / np.maximum(np.arange(len(y)), 1)
    stakes = np.clip((alpha - prior) / (alpha * (1 - alpha)), 0, 0.5)
    stakes[:, :1] = 0.0
    wealth = np.log1p(stakes * (alpha - ordered)).sum(axis=1)
    return dict(
        final_logwealths=wealth.tolist(),
        minimum_final_logwealth=float(wealth.min()),
        passed=bool(wealth.min() >= math.log(20)),
        maximum_bet=0.5,
        initial_bet=0.0,
        orderings=22,
    )


def calibrate(p: Any, y: Any, cuts: list[float], all_p: Any) -> Json:
    """Freeze CAL-only risk lanes and retain each lane's loss scope."""
    p, y, all_p = np.asarray(p), np.asarray(y), np.asarray(all_p)
    require(
        p.shape == y.shape == (240,)
        and np.isfinite(p).all()
        and np.isin(y, [0, 1]).all()
        and ((p >= 0) & (p <= 1)).all()
        and bool(cuts)
        and cuts == sorted(set(cuts))
        and all(0 <= c <= 1 for c in cuts),
        "invalid_calibration",
    )
    n, delta, tau = 240, 0.05, 0.8
    epsilon = math.sqrt(math.log(2 / delta) / (2 * n))
    stage_cut = float(np.quantile(p, 0.8, method="higher"))
    stage = p <= stage_cut
    rate = float(stage.mean())
    lower = max(0.0, rate - epsilon)
    rng = np.random.default_rng(SEED)
    batches = rng.permutation(n).reshape(24, 10)
    bootstrap = rng.integers(0, 10, size=(24, 32, 10))
    weights = rng.dirichlet(np.ones(10), size=24)
    result: Json = {
        lane: dict(targets={}, calibration_role="CAL240", target_certificate_claimed=False)
        for lane in ["fst_cp", "scrc_i", "ctrc", "ecrc"]
    }
    result["scrc_i"].update(
        selection_threshold=stage_cut,
        selection_rate=rate,
        coverage_lcb=lower,
        dkw_half_width=epsilon,
        citation="https://arxiv.org/abs/2512.12844",
        risk_scope="Augmented error per stage-one selected item; final accepted risk is separate",
    )
    result["ctrc"].update(
        tail_level=tau,
        dkw_half_width=epsilon,
        citation="https://arxiv.org/abs/2502.20285",
        risk_scope="Unconditional error with zero loss on abstention",
    )
    result["bbcrc"] = dict(
        batch_count=24,
        batch_size=10,
        bootstrap_replicates=32,
        batch_indices=batches.tolist(),
        rbwa_weights=weights.tolist(),
        random_seed=SEED,
        bootstrap_indices_checksum=canonical_hash(bootstrap.tolist()),
        bb_crc=dict(targets={}),
        rbwa_crc=dict(targets={}),
        citation="https://arxiv.org/abs/2509.23007",
        target_certificate_claimed=False,
        risk_scope="Unconditional error with zero loss on abstention",
    )
    for alpha in ALPHAS:
        grids: Json = {k: [] for k in ["fst_cp", "scrc_i", "ctrc", "bb_crc", "rbwa_crc", "ecrc"]}
        for cut in cuts:
            accepted = p <= cut
            count, errors = int(accepted.sum()), int(y[accepted].sum())
            base = dict(threshold=cut, accepted_count=count, errors=errors)
            losses = y * accepted
            empirical_tail = tail_statistic(losses, tau)
            batch_losses = losses[batches]
            boot = np.take_along_axis(batch_losses[:, None, :], bootstrap, axis=2).mean(axis=(1, 2))
            weighted = (batch_losses * weights).sum(axis=1)
            grids["fst_cp"].append(dict(base, cp_upper=cp_upper(errors, count, delta)))
            if cut <= stage_cut:
                grids["scrc_i"].append(
                    dict(
                        base,
                        upper=(int((losses * stage).sum()) + 1) / ((n + 1) * lower)
                        if lower
                        else 1.0,
                    )
                )
            grids["ctrc"].append(
                dict(
                    base,
                    l_statistic=empirical_tail,
                    upper=min(1.0, empirical_tail + epsilon / (1 - tau)),
                )
            )
            grids["bb_crc"].append(dict(base, upper=float((boot.sum() + 1) / 25)))
            grids["rbwa_crc"].append(dict(base, upper=float((weighted.sum() + 1) / 25)))
            bet = betting(p[accepted], y[accepted], alpha)
            grids["ecrc"].append(dict(base, betting=bet, upper=0.0 if bet["passed"] else 1.0))
        for lane, field, minimum in [
            ("fst_cp", "cp_upper", 29),
            ("scrc_i", "upper", 0),
            ("ctrc", "upper", 0),
            ("ecrc", "upper", 29),
        ]:
            result[lane]["targets"][str(alpha)] = prefix(grids[lane], alpha, field, minimum)
        for lane in ["bb_crc", "rbwa_crc"]:
            result["bbcrc"][lane]["targets"][str(alpha)] = prefix(grids[lane], alpha, "upper")
    residual = np.abs(y - p)
    q = float(np.sort(residual)[math.ceil((n + 1) * 0.9) - 1])
    result["bcea"] = dict(
        residual_quantile=q,
        conformal_rank=217,
        miscoverage=0.1,
        request_budget_fraction=0.2,
        evidence_acquired=False,
        threshold_source="Pure-CAL240 FST-CP alpha=0.1",
        citation="https://arxiv.org/abs/2606.16667",
        target_certificate_claimed=False,
    )
    positive = np.exp(4 * residual)
    pairs = positive[rng.permutation(n)].reshape(120, 2)
    factors = 2 * pairs[:, 0] / pairs.sum(axis=1)
    scores = np.exp(4 * all_p)
    result["ecrc_and_slice"] = dict(
        ecrc=result.pop("ecrc"),
        kotte=dict(
            citation="https://arxiv.org/abs/2606.29054v3",
            base_risk=float(y.mean()),
            abstention_floor={str(a): max(0.0, (float(y.mean()) - a) / (1 - a)) for a in ALPHAS},
            sampling_assumptions_established=False,
        ),
        slice=dict(
            citation="https://arxiv.org/abs/2610.13855v2",
            paired_factors=factors.tolist(),
            paired_final_logwealth=float(np.log(factors).sum()),
            disjoint_reference_pairs=120,
            marginal_evalues=((n + 1) * scores / (positive.sum() + scores)).tolist(),
            fresh_null_simulations=False,
            anytime_valid_claimed=False,
            target_certificate_claimed=False,
            method="Positive residual score normalization; reused CAL references",
        ),
    )
    result["fst_cp"].update(
        n_min=29,
        delta=delta,
        q_start=0.20,
        threshold_source="TRAIN360 OOF or unchanged transfer TRAIN scores",
    )
    return result


def compcrc(
    p: Any, entropy: Any, y: Any, candidates: list[Json], all_p: Any, all_entropy: Any
) -> Json:
    """Keep selection separate from stage checks so certification cannot choose its own policy."""
    p, entropy, y, all_p, all_entropy = map(np.asarray, (p, entropy, y, all_p, all_entropy))
    require(
        p.shape == entropy.shape == y.shape == (240,)
        and all_p.ndim == all_entropy.ndim == 1
        and all_p.shape == all_entropy.shape
        and all(
            np.isfinite(v).all() and ((v >= 0) & (v <= 1)).all()
            for v in [p, entropy, all_p, all_entropy]
        )
        and np.isin(y, [0, 1]).all()
        and bool(candidates)
        and all(0 <= c["item_cut"] <= 1 and 0 <= c["entropy_cut"] <= 1 for c in candidates),
        "invalid_compcrc_calibration",
    )
    progress("CompCRC_selection_before")
    targets = {}
    for alpha in ALPHAS:
        grid = []
        for candidate in candidates:
            first = p[:80] <= candidate["item_cut"]
            second = (~first) & (entropy[:80] <= candidate["entropy_cut"])
            correct_rate = float(np.mean((first | second) * (1 - y[:80])))
            cost = 1 + 0.25 * float(np.mean(~first))
            for share in [0.25, 0.5, 0.75]:
                grid.append(
                    dict(
                        **candidate,
                        budgets=[alpha * share, alpha * (1 - share)],
                        selection_correct_accept_rate=correct_rate,
                        selection_cost_proxy=cost,
                        cost_efficiency_index=cost / max(correct_rate, 1e-12),
                    )
                )
        chosen_index = min(range(len(grid)), key=lambda i: (grid[i]["cost_efficiency_index"], i))
        chosen = grid[chosen_index]
        chosen_sha256 = canonical_hash(chosen)
        first = p <= chosen["item_cut"]
        second = (~first) & (entropy <= chosen["entropy_cut"])
        require(not (first & second).any(), "compcrc_stage_overlap")
        stages = []
        for index, (mask, lo, hi) in enumerate([(first, 80, 160), (second, 160, 240)]):
            errors = int(np.sum(mask[lo:hi] * y[lo:hi]))
            corrected = (errors + 1) / 81
            stages.append(
                dict(
                    stage=index + 1,
                    name=["item", "entropy"][index],
                    support=80,
                    errors=errors,
                    empirical_risk=errors / 80,
                    corrected_risk=corrected,
                    local_budget=chosen["budgets"][index],
                    passed=bool(corrected <= chosen["budgets"][index]),
                    loss_scope="Accepted item error per full certification population",
                )
            )
        certified = all(s["passed"] for s in stages)
        item_accepts = (all_p <= chosen["item_cut"]) & certified
        entropy_accepts = (
            (all_p > chosen["item_cut"]) & (all_entropy <= chosen["entropy_cut"]) & certified
        )
        require(canonical_hash(chosen) == chosen_sha256, "compcrc_selection_changed")
        targets[str(alpha)] = dict(
            alpha=alpha,
            selected_candidate=chosen,
            selected_candidate_sha256=chosen_sha256,
            candidate_grid=grid,
            selected_index=chosen_index,
            stages=stages,
            certified=certified,
            summed_corrected_risk=sum(s["corrected_risk"] for s in stages),
            selection_stage_error_sum=int(np.sum(y[:80] * (first[:80] | second[:80]))),
            selection_additive_stage_error_sum=int(
                np.sum(y[:80] * first[:80]) + np.sum(y[:80] * second[:80])
            ),
            item_accepts=item_accepts.tolist(),
            entropy_accepts=entropy_accepts.tolist(),
            accepts=(item_accepts | entropy_accepts).tolist(),
        )
    progress("CompCRC_certification_after")
    return dict(
        citation="https://arxiv.org/abs/2611.11114",
        calibration_role="Pure-CAL240",
        candidate_source="TRAIN360 frozen scores",
        candidate_thresholds=candidates,
        selection_indices=list(range(80)),
        stage_certification_indices=[list(range(80, 160)), list(range(160, 240))],
        stage_count=2,
        stage_names=["item_acceptance", "unresolved_entropy_screen"],
        routing_rule="Stage one accepts low item risk. Stage two screens remaining answers by frozen entropy.",
        stage_loss_formula="Z1=y*I(item<=cut); Z2=y*I(item>cut)*I(entropy<=cut)",
        certification_formula="(errors+1)/(n_stage+1)<=local_budget",
        budget_shares=[0.25, 0.5, 0.75],
        invocation_cost_proxy=[1.0, 0.25],
        certification_failure_fallback="abstain",
        terminal_fallback="abstain",
        certification_can_reselect=False,
        target_certificate_claimed=False,
        sampling_assumptions_established=False,
        adaptation="Static item and entropy screening reuse one answer. No new generation or deployment guarantee is claimed. The second score uses frozen token entropy.",
        targets=targets,
    )


def entropy_scores(p: Any) -> Any:
    """Use fixed binary entropy for the static judge proxy."""
    p = np.clip(np.asarray(p), 1e-15, 1 - 1e-15)
    return -(p * np.log(p) + (1 - p) * np.log1p(-p))


def selective_policies(p: Any, loss: Any, all_p: Any, cuts: list[float], errors: Any) -> Json:
    """Calibrate generalized risk e-values and the SCOPE linear loss."""
    p, loss, all_p, errors = map(np.asarray, (p, loss, all_p, errors))
    require(
        p.shape == loss.shape == errors.shape == (240,)
        and np.isfinite(p).all()
        and np.isfinite(loss).all()
        and ((loss >= 0) & (loss <= 1)).all()
        and np.isin(errors, [0, 1]).all(),
        "invalid_selective_calibration",
    )
    weight = np.exp(-4 * all_p)
    denominator = float(np.sum(loss * np.exp(-4 * p)))
    evalues = 241 * weight / (denominator + weight)
    score: Json = dict(
        citation="https://arxiv.org/abs/2603.24704",
        adaptation="Fixed positive weights use the risk-adjusted e-value construction in Section 4.1.",
        formula="(n+1)*g_test/(sum(loss_cal*g_cal)+g_test)",
        score_rule="g=exp(-4*p); fixed before CAL240",
        risk_scope="Binary item error. No severity labels exist.",
        loss_range=[0, 1],
        calibration_role="CAL240",
        generalized_evalues=evalues.tolist(),
        calibration_weighted_loss_sum=denominator,
        targets={str(a): dict(test_ebh=ebh(evalues[600:].tolist(), a)) for a in ALPHAS},
        target_certificate_claimed=False,
        sampling_assumptions_established=False,
    )
    scope: Json = dict(
        citation="https://arxiv.org/abs/2602.13110",
        score_rule="Binary entropy of frozen item probability",
        risk_scope="Error of binary judge p>=0.5, conditional on accepted judgments",
        formula="sum(accepted*(judge_error-alpha))<=-1",
        adaptation="Static entropy proxy. No pairwise preference prompts were collected.",
        bidirectional_judge_run=False,
        calibration_role="CAL240",
        target_certificate_claimed=False,
        targets={},
    )
    uncertainty = entropy_scores(p)
    for alpha in ALPHAS:
        grid = []
        threshold = None
        for cut in cuts:
            accepted = uncertainty <= cut
            linear = float(np.sum(accepted * (errors - alpha)))
            grid.append(
                dict(threshold=cut, accepted_count=int(accepted.sum()), linearized_sum=linear)
            )
            if linear <= -1:
                threshold = cut
        scope["targets"][str(alpha)] = dict(threshold=threshold, grid=grid, fixed_sequence=False)
    return dict(score=score, scope=scope)


def conditional(rows: list[Json], p: Any, y: Any, choice: Json) -> Json:
    """Use fixed TRAIN length strata and simultaneous CAL bounds; no continuous CFC theorem is claimed."""
    groups = {}
    for name in ["short", "medium", "long"]:
        mask = np.asarray([r["answer_length_tertile"] == name for r in rows])
        grid = []
        n = int(mask.sum())
        penalty = math.sqrt(math.log(120) / (2 * max(1, n)))
        for cut in choice["cfc_thresholds"][name]:
            selected = mask & (p <= cut)
            count = int(selected.sum())
            errors = int(y[selected].sum())
            upper = cp_upper(errors, count, 0.05 / 3)
            grid.append(
                dict(
                    threshold=cut,
                    accepted_count=count,
                    errors=errors,
                    cp_upper=upper,
                    upper=min(1.0, upper + penalty) if upper is not None else 1.0,
                )
            )
        groups[name] = dict(support=n, stability_penalty=penalty, **prefix(grid, 0.1, "upper", 29))
    return dict(
        groups=groups,
        calibration_role="Pure-CAL240",
        citation="https://arxiv.org/abs/2603.27403",
        adaptation="Categorical feature quantiles with simultaneous CP and stability margin; not continuous fixed-point CFC-PAC",
        target_certificate_claimed=False,
    )


def split_quantile(values: Any, alpha: float) -> float:
    """Use the finite sample rank, with infinity for insufficient support."""
    ordered = np.sort(np.asarray(values))
    rank = math.ceil((len(ordered) + 1) * (1 - alpha))
    return float(ordered[rank - 1]) if rank <= len(ordered) else float("inf")


def proxy_scores(rows: list[Json], p: Any, choice: Json) -> Json:
    """Use frozen transforms because no representation states or new answers exist."""
    x = matrix(rows, ["fes_free_energy_proxy", "rank_gap_energy"])
    distance = np.sqrt(
        np.mean(((x - choice["geometry_mean"]) / choice["geometry_std"]) ** 2, axis=1)
    )
    clipped = np.clip(p, 1e-15, 1 - 1e-15)
    geoca = expit(np.log(clipped / (1 - clipped)) + 0.25 * distance)
    ale = np.asarray([r["features"]["conditional_tecp_entropy"][0] for r in rows])
    uncond = np.asarray([r["features"]["unconditional_tecp_entropy"][0] for r in rows])
    entropy = expit((ale - choice["entropy_mean"]) / choice["entropy_std"])
    match = np.exp(-np.minimum(np.abs(ale - uncond), 30))
    odds = np.asarray(p) * (1 + ale + choice["caelum_weight"] * np.abs(ale - uncond)) / match
    return dict(geoca=geoca, tecp=entropy, caelum=odds / (1 + odds))


def freeze_choices(rows: list[Json], y: Any, heads: Json, choices: Json) -> None:
    """Freeze score transforms and candidate grids before opening CAL240 labels."""
    x = matrix(rows, ["fes_free_energy_proxy", "rank_gap_energy"])
    mean, std = x.mean(0), x.std(0)
    std[std == 0] = 1.0
    entropy = np.asarray([r["features"]["conditional_tecp_entropy"][0] for r in rows])
    for arm, head in heads.items():
        c = choices[arm]
        p = probability(head, rows)
        if arm in TRAINED:
            p = expit(np.asarray(c["oof_raw_logits"]) / c["temperature"])
        c.update(
            geometry_mean=mean.tolist(),
            geometry_std=std.tolist(),
            entropy_mean=float(entropy.mean()),
            entropy_std=float(entropy.std()) or 1.0,
            caelum_weight=0.0,
        )
        losses = []
        for weight in [0.0, 0.5, 1.0, 2.0]:
            c["caelum_weight"] = weight
            losses.append(float(np.mean((proxy_scores(rows, p, c)["caelum"] - y) ** 2)))
        c["caelum_weight"] = [0.0, 0.5, 1.0, 2.0][int(np.argmin(losses))]
        c["caelum_train_brier_grid"] = losses
        scores = proxy_scores(rows, p, c)
        c["proxy_thresholds"] = {
            k: np.unique(np.quantile(v, np.arange(4, 19) / 20)).tolist() for k, v in scores.items()
        }
        c["scope_thresholds"] = np.unique(
            np.quantile(entropy_scores(p), np.arange(4, 19) / 20)
        ).tolist()
        c["cfc_thresholds"] = {
            name: np.unique(
                np.quantile(
                    p[np.asarray([r["answer_length_tertile"] == name for r in rows])],
                    np.arange(4, 19) / 20,
                )
            ).tolist()
            for name in ["short", "medium", "long"]
        }
        c["compcrc_candidates"] = [
            dict(
                item_cut=float(np.quantile(p, q)), entropy_cut=float(np.quantile(scores["tecp"], q))
            )
            for q in [0.2, 0.4, 0.6, 0.8]
        ]
        progress("choices_frozen_" + arm)


def extra_policies(rows: list[Json], p: Any, y: Any, choice: Json) -> Json:
    """Keep each paper adaptation explicit because the available signals differ."""
    scores = proxy_scores(rows, p, choice)
    result = selective_policies(
        p[360:600], y, p, choice["scope_thresholds"], (p[360:600] >= 0.5) != y
    )
    result["cfc_pac"] = conditional(rows[360:600], p[360:600], y, choice)
    result["compcrc"] = compcrc(
        p[360:600], scores["tecp"][360:600], y, choice["compcrc_candidates"], p, scores["tecp"]
    )
    for name, citation, adaptation in [
        (
            "geoca",
            "2604.27914",
            "Frozen logit-space geometry proxy only; no representation geometry",
        ),
        (
            "caelum",
            "2611.10738",
            "Two-context entropy and matchability proxy; no clarification ensemble",
        ),
    ]:
        values = scores[name]
        lane = calibrate(values[360:600], y, choice["proxy_thresholds"][name], values)["fst_cp"]
        result[name] = dict(
            lane,
            citation="https://arxiv.org/abs/" + citation,
            adaptation=adaptation,
            representation_states_used=False,
            target_certificate_claimed=False,
        )
        result[name]["accepts"] = (
            (values <= lane["targets"]["0.1"]["threshold"]).tolist()
            if lane["targets"]["0.1"]["threshold"] is not None
            else [False] * len(rows)
        )
    q = split_quantile(scores["tecp"][360:600], 0.1)
    result["tecp"] = dict(
        citation="https://arxiv.org/abs/2509.00461",
        quantile_rank=217,
        entropy_cutoff=q,
        accepts=(scores["tecp"] <= q).tolist(),
        sampled_generations=0,
        adaptation="Frozen vocabulary token entropy proxy; no sampled generation entropy or correctness guarantee",
        target_certificate_claimed=False,
    )
    groups = {}
    cpr_accepts = [False] * len(rows)
    for group in sorted({r["macro_discipline"] for r in rows}):
        mask = np.asarray([r["macro_discipline"] == group for r in rows[360:600]])
        cp = p[360:600][mask]
        nonconformity = np.where(y[mask] == 1, 1 - cp, cp)
        q = split_quantile(nonconformity, 0.1)
        groups[group] = dict(
            support=int(mask.sum()),
            quantile_rank=math.ceil((len(cp) + 1) * 0.9),
            cutoff=q if math.isfinite(q) else None,
            empty_support_fallback="both labels",
        )
        for i, row in enumerate(rows):
            if row["macro_discipline"] == group:
                cpr_accepts[i] = bool(p[i] <= q and 1 - p[i] > q)
    result["cpr"] = dict(
        citation="https://arxiv.org/abs/2605.08077",
        groups=groups,
        accepts=cpr_accepts,
        knowledge_graph_paths_used=False,
        adaptation="Macro-discipline paths use query-level binary conformal sets; no RCVNet or graph search",
        target_certificate_claimed=False,
    )
    for lane in result.values():
        lane["calibration_role"] = "Pure-CAL240"
    return result


def fit(work: Json, clock: Json) -> Json:
    """Freeze TRAIN choices before decoding CAL once; never request TEST labels."""
    rows = work["rows"]
    progress("fitting_before")
    y = authorized_annotations(rows[:360], work["vault"])
    heads, choices = pure_fit(rows[:360], y, work["frozen_heads"], clock)
    freeze_choices(rows[:360], y, heads, choices)
    frozen = canonical_hash(dict(heads=heads, choices=choices))
    audit = [
        dict(phase="TRAIN360", label_item_ids=[r["item_id"] for r in rows[:360]]),
        dict(phase="parameters_frozen", parameter_sha256=frozen, cal240_accessed=False),
    ]
    progress("fitting_after")
    progress("calibration_before")
    cy = authorized_annotations(rows[360:600], work["vault"])
    audit.append(dict(phase="CAL240", label_item_ids=[r["item_id"] for r in rows[360:600]]))
    predictions = [dict(item_id=r["item_id"], static_role=r["static_role"], arms={}) for r in rows]
    policies, diagnostics = {}, {}
    for arm, head in heads.items():
        progress("calibration_arm_before_" + arm)
        p = probability(head, rows)
        policy = calibrate(p[360:600], cy, choices[arm]["threshold_sequence"], p)
        policy.update(extra_policies(rows, p, cy, choices[arm]))
        policies[arm] = policy
        diagnostics[arm] = metrics(cy, p[360:600])
        threshold = policy["fst_cp"]["targets"]["0.1"]["threshold"]
        actions = [
            a
            for lo, hi in [(0, 360), (360, 600), (600, 900)]
            for a in bcea_actions(p[lo:hi], threshold, policy["bcea"]["residual_quantile"])
        ]
        lanes = {k: policy[k] for k in ["fst_cp", "scrc_i", "ctrc"]}
        lanes.update({k: policy["bbcrc"][k] for k in ["bb_crc", "rbwa_crc"]})
        lanes["ecrc"] = policy["ecrc_and_slice"]["ecrc"]
        selected = set(policy["score"]["targets"]["0.1"]["test_ebh"]["rejected_indices"])
        for i, (row, score, action) in enumerate(zip(predictions, p, actions, strict=True)):
            accepts = {
                k: bool(
                    c["targets"]["0.1"]["threshold"] is not None
                    and score <= c["targets"]["0.1"]["threshold"]
                )
                for k, c in lanes.items()
            }
            for lane in ["geoca", "tecp", "cpr", "caelum"]:
                accepts[lane] = policy[lane]["accepts"][i]
            cut = policy["cfc_pac"]["groups"][rows[i]["answer_length_tertile"]]["threshold"]
            accepts["cfc_pac"] = bool(cut is not None and score <= cut)
            cut = policy["scope"]["targets"]["0.1"]["threshold"]
            accepts["scope"] = bool(cut is not None and entropy_scores(score) <= cut)
            accepts["compcrc"] = policy["compcrc"]["targets"]["0.1"]["accepts"][i]
            accepts["score"] = i - 600 in selected if i >= 600 else False
            row["arms"][arm] = dict(
                probability=float(score),
                bcea=action,
                accepts=accepts,
                slice_evalue=policy["ecrc_and_slice"]["slice"]["marginal_evalues"][i],
                score_generalized_evalue=policy["score"]["generalized_evalues"][i],
            )
        progress("calibration_arm_after_" + arm)
    require(
        canonical_hash(dict(heads=heads, choices=choices)) == frozen, "calibration_changed_heads"
    )
    progress("calibration_after")
    return dict(
        heads=heads,
        choices=choices,
        policies=policies,
        predictions=predictions,
        diagnostics=diagnostics,
        frozen_parameters_sha256=frozen,
        audit=audit,
        test_label_access_count=0,
        evaluator_vault_opened=False,
    )


def envelope(work: Json, clock: Json) -> Json:
    """Bind task identity and runner-entry clocks to every sidecar."""
    return dict(
        experiment_id=EXPERIMENT,
        task_id=TASK,
        milestone=MILESTONE,
        gate_policy=POLICY,
        random_seed=SEED,
        target_model=work["target_model"],
        MODEL_SPECS=[],
        inference_substrate="cpu_fitted_selectors_on_authenticated_frozen_logits",
        inference_substrate_class="no_model_load",
        verifier_is_oracle=False,
        test_label_access_count=0,
        evaluator_vault_opened=False,
        evaluator_vault_unopened=True,
        generated_tokens=0,
        runner_identity=dict(
            cli=CLI,
            executable=sys.executable,
            numpy_version=np.__version__,
            host=platform.node(),
            pid=os.getpid(),
        ),
        phase_timings_s=deepcopy(clock["phases"]),
        task_timestamps=dict(
            started_at_utc=clock["started_at"],
            ended_at_utc=datetime.fromtimestamp(
                datetime.fromisoformat(clock["started_at"]).timestamp() + clock["boundary"], UTC
            ).isoformat(),
            wall_time_s=clock["boundary"],
        ),
        task_clock_reference=dict(
            clock="time.monotonic", origin_s=clock["began"], utc_origin=clock["started_at"]
        ),
    )


def seal(work: Json, data: Json, raw: Path, clock: Json) -> Json:
    """Seal fitted policies and label-free TEST predictions before evaluator access."""
    progress("seal_before")
    meta = envelope(work, clock)
    refs = {}
    for field, filename, payload in [
        (
            "fitted_heads_reference",
            "fitted_heads.json",
            {
                k: data[k]
                for k in ["heads", "choices", "policies", "audit", "frozen_parameters_sha256"]
            },
        ),
        ("full_prediction_reference", "predictions.json", dict(rows=data["predictions"])),
        (
            "sealed_predictions_reference",
            "sealed_test300_predictions.json",
            dict(rows=data["predictions"][600:]),
        ),
    ]:
        sidecar_publish(raw / filename, dict(meta, **payload))
        refs[field] = ref(raw / filename)
    sidecar_publish(
        raw / "prediction_seal.json",
        dict(
            meta,
            **refs,
            source_references=work["sources"],
            evaluator_vault_reference=work["evaluator_vault_reference"],
            sealed_timestamp_ns=time.time_ns(),
            payload_sha256=canonical_hash(data["predictions"]),
            fitted_parameters_sha256=data["frozen_parameters_sha256"],
            test_evaluation_performed=False,
        ),
    )
    refs["prediction_seal_reference"] = ref(raw / "prediction_seal.json")
    progress("seal_after TEST300_labels=0 evaluator_vault_opened=false")
    return refs


def ready(data: Json, checks: list[Json], coverage: Json) -> int:
    """Require every owned gate; repository health has no vote."""
    return int(
        len(data["predictions"]) == 900
        and len(data["heads"]) == 30
        and all(len(r["arms"]) == 30 for r in data["predictions"])
        and data["test_label_access_count"] == 0
        and data["evaluator_vault_opened"] is False
        and len(checks) == len(REQUIRED)
        and {r["name"] for r in checks} == set(REQUIRED)
        and all(r["passed"] for r in checks)
        and coverage.get("percent_covered") == 100.0
        and coverage.get("missing") == coverage.get("excluded") == 0
    )


def build(
    work: Json,
    data: Json,
    refs: Json,
    checks: list[Json],
    coverage: Json,
    health: Json,
    date: str,
    clock: Json,
) -> Json:
    """Publish calibrated policies separately from unmeasured TEST efficacy."""
    score = ready(data, checks, coverage)
    verdict = "positive" if score else "disqualified"
    summaries = {
        name + "_calibration_summary": {
            a: {
                k: v
                for k, v in p[name].items()
                if k
                in [
                    "citation",
                    "adaptation",
                    "calibration_role",
                    "target_certificate_claimed",
                    "entropy_cutoff",
                    "quantile_rank",
                    "groups",
                    "representation_states_used",
                    "sampled_generations",
                    "knowledge_graph_paths_used",
                ]
            }
            for a, p in data["policies"].items()
        }
        for name in ["geoca", "tecp", "cpr"]
    }
    return dict(
        envelope(work, clock),
        **refs,
        **summaries,
        conformal_policy_summary=dict(
            calibration_role="Pure-CAL240",
            policy_names=sorted(data["policies"][PRIMARY]),
            details_reference=refs["fitted_heads_reference"],
            test_efficacy_measured=False,
            target_certificate_claimed=False,
        ),
        verdict_class=verdict,
        honest_verdict="complete_" + verdict + "_v853_mmlu_prospective_static",
        mmlu_static_predictions_ready_score=score,
        arm_count=30,
        in_domain_arm_count=11,
        zero_shot_transfer_arm_count=19,
        transfer_authority_count=19,
        label_access_count=600,
        label_access_roles=["TRAIN360", "CAL240"],
        scientific_efficacy_measured=False,
        target_certificate_claimed=False,
        sampling_assumptions_established=False,
        primary_confirmatory_arm=PRIMARY,
        primary_alpha=0.1,
        primary_delta=0.05,
        secondary_targets_diagnostic_only=True,
        source_root=work["root"],
        source_references=work["sources"],
        code_references=[ref(ROOT / p) for p in [*OWNED, TEST, SPEC]],
        run_date=date,
        duration_s=clock["boundary"],
        health_run=health,
        owned_statement_coverage=coverage,
        gate_check_summary=checks,
        rows=[
            dict(arm=a, calibration_role="CAL240", heldout_efficacy_evaluated=False, **v)
            for a, v in data["diagnostics"].items()
        ],
        per_unit_rows=[
            dict(
                item_id=r["item_id"],
                static_role=r["static_role"],
                primary_probability=r["arms"][PRIMARY]["probability"],
                primary_action=r["arms"][PRIMARY]["bcea"]["action"],
                prediction_row=i,
            )
            for i, r in enumerate(data["predictions"])
        ],
        access_audit=data["audit"],
        methodology="Eleven TRAIN360 heads use five-fold temperatures. Nineteen source heads remain unchanged. CAL240 alone calibrates all policies. SCRC-I uses DKW selection correction and augmented-loss CRC. CTRC uses upper-tail L-statistics and a conservative DKW envelope. BB-CRC and RBWA-CRC use unconditional actionable loss and a batch correction. BCEA requests evidence without acquiring it. Betting and SLICE remain diagnostics. SLICE reuses CAL references and has no anytime guarantee. The balanced cohort does not establish deployment assumptions. TEST300 labels remain unopened. GeoCA uses frozen logit geometry only. TECP uses vocabulary entropy without sampled generations. CPR uses macro-discipline paths without knowledge graph search.",
    )


def replay(path: Path) -> Json:
    """Refit evidence so rehashed changes cannot validate themselves."""
    progress("cold_replay_before")
    try:
        value = json.loads(path.read_bytes())
        checksum = value.pop("reproducibility_checksum")
        require(checksum == canonical_hash(value), "artifact_checksum_drift")
        require(
            value["code_references"] == [ref(ROOT / p) for p in [*OWNED, TEST, SPEC]], "code_drift"
        )
        work = source(Path(value["source_root"]))
        require(value["source_references"] == work["sources"], "source_drift")
        data = fit(work, clock_state())
        fitted = read(value["fitted_heads_reference"])
        require(
            all(
                fitted[k] == data[k]
                for k in ["heads", "choices", "policies", "audit", "frozen_parameters_sha256"]
            ),
            "fitted_drift",
        )
        for field, start in [
            ("full_prediction_reference", 0),
            ("sealed_predictions_reference", 600),
        ]:
            require(read(value[field])["rows"] == data["predictions"][start:], "prediction_drift")
        sealed = read(value["prediction_seal_reference"])
        fields = [
            "fitted_heads_reference",
            "full_prediction_reference",
            "sealed_predictions_reference",
            "prediction_seal_reference",
        ]
        require(
            all(sealed[k] == value[k] for k in fields[:-1])
            and sealed["payload_sha256"] == canonical_hash(data["predictions"])
            and sealed["fitted_parameters_sha256"] == data["frozen_parameters_sha256"]
            and sealed["source_references"] == work["sources"]
            and sealed["sealed_timestamp_ns"] > 0
            and sealed["evaluator_vault_reference"] == work["evaluator_vault_reference"],
            "seal_drift",
        )
        clock = dict(
            began=value["task_clock_reference"]["origin_s"],
            started_at=value["task_clock_reference"]["utc_origin"],
            boundary=value["duration_s"],
            phases=value["phase_timings_s"],
        )
        expected = build(
            work,
            data,
            {k: value[k] for k in fields},
            value["gate_check_summary"],
            value["owned_statement_coverage"],
            value["health_run"],
            value["run_date"],
            clock,
        )
        require(
            type(value["random_seed"]) is int
            and type(value["experiment_id"]) is int
            and all(value.get(k) == v for k, v in expected.items() if k != "runner_identity")
            and value["health_run"]["affects_gate"] is False,
            "aggregate_drift",
        )
        boundary = 0.0
        for span in sorted(clock["phases"].values(), key=lambda s: s["start_s"]):
            require(
                span["start_s"] == boundary
                and span["end_s"] >= boundary
                and span["duration_s"] == span["end_s"] - boundary,
                "phase_drift",
            )
            boundary = span["end_s"]
        require(boundary == value["duration_s"], "clock_drift")
        for field in fields:
            side = read(value[field])
            side_hash = side.pop("reproducibility_checksum")
            require(
                side_hash == canonical_hash(side)
                and all(
                    side[k] == value[k]
                    for k in [
                        "experiment_id",
                        "task_id",
                        "milestone",
                        "random_seed",
                        "gate_policy",
                        "target_model",
                        "test_label_access_count",
                        "evaluator_vault_opened",
                    ]
                )
                and side["task_clock_reference"] == value["task_clock_reference"]
                and all(
                    value["phase_timings_s"].get(k) == v for k, v in side["phase_timings_s"].items()
                ),
                "sidecar_drift",
            )
        progress("cold_replay_after passed=true")
        return dict(
            passed=True, arm_count=30, test_label_access_count=0, evaluator_vault_opened=False
        )
    except (OSError, ValueError, KeyError, TypeError) as error:
        progress("cold_replay_after passed=false")
        return dict(passed=False, error=str(error))


def qualify(raw: Path, clock: Json) -> tuple[list[Json], Json]:
    """Run owned/importer tests and count every owned executable statement."""
    raw.mkdir(parents=True, exist_ok=True)
    progress("AST_importers_before")
    consumers = code_importers(ROOT, OWNED, TEST)
    tests = sorted({TEST, *(p for p in consumers if p.startswith("tests/"))})
    progress("AST_importers_after")
    checks = [
        dict(
            name="ast_importers",
            passed=True,
            importers=consumers,
            tested=tests,
            method="Python AST imports and literal dynamic imports",
        )
    ]
    py = str(ROOT / ".venv/bin/python")
    jobs = [
        (
            "owned_pytest",
            [
                "env",
                "COVERAGE_FILE=" + str(raw / "coverage"),
                py,
                "-m",
                "coverage",
                "run",
                "--rcfile=/dev/null",
                "--include=" + ",".join(OWNED),
                "-m",
                "pytest",
                "-n0",
                "-o",
                "addopts=",
                "--no-cov",
                "-q",
                *tests,
            ],
        ),
        ("ruff", [py, "-m", "ruff", "check", *OWNED, *tests]),
        ("format", [py, "-m", "ruff", "format", "--check", *OWNED, *tests]),
        (
            "mypy",
            [
                py,
                "-m",
                "mypy",
                "--config-file=/dev/null",
                "--strict",
                "--follow-imports=silent",
                "--ignore-missing-imports",
                *OWNED,
            ],
        ),
        ("spec", [py, "scripts/check_spec_coverage.py", *tests]),
    ]
    for name, argv in jobs:
        progress(name + "_before")
        checks.append(command(name, argv, raw / "logs", 330))
        progress(name + "_after passed=" + str(checks[-1]["passed"]))
    progress("owned_statement_coverage_before")
    cov = Coverage(data_file=str(raw / "coverage"), config_file=False)
    cov.set_option("report:exclude_lines", [])
    cov.load()
    files: list[Json] = []
    for path in OWNED:
        _, statements, excluded, missing, _ = cov.analysis2(str(ROOT / path))
        files.append(
            dict(path=path, statements=len(statements), excluded=excluded, missing=missing)
        )
    total = sum(f["statements"] for f in files)
    missing_total = sum(len(f["missing"]) for f in files)
    coverage = dict(
        percent_covered=100.0 * (total - missing_total) / total if total else 0.0,
        missing=missing_total,
        excluded=sum(len(f["excluded"]) for f in files),
        per_file=files,
    )
    checks.append(
        dict(
            name="owned_statement_coverage",
            passed=bool(total) and missing_total == coverage["excluded"] == 0,
            observed=coverage,
        )
    )
    progress("owned_statement_coverage_after percent=" + str(coverage["percent_covered"]))
    return checks, coverage


def run_checks(candidate: Path, raw: Path, clock: Json) -> list[Json]:
    """Require loaded clean/info verifier reports and strict row consistency."""
    py = str(ROOT / ".venv/bin/python")
    jobs = [
        ("verifier_check", [py, "scripts/adversarial_verify.py", "--json", str(candidate)]),
        ("row_lint", [py, "scripts/verdict_row_consistency_lint.py", "--strict", str(candidate)]),
    ]
    checks = []
    for name, argv in jobs:
        progress(name + "_before")
        result = command(name, argv, raw, 180)
        if name == "verifier_check":
            try:
                reports = json.loads(Path(result["stdout_reference"]["path"]).read_bytes())[
                    "reports"
                ]
                for report in reports:
                    for severity in ["warning", "critical"]:
                        report.setdefault(
                            severity + "_count",
                            sum(f.get("severity") == severity for f in report["flags"]),
                        )
                result["verifier_report"] = dict(reports=reports)
                result["passed"] = bool(reports) and all(
                    verifier_check(r, result["timed_out"], result["exit_code"]) for r in reports
                )
            except (OSError, ValueError, KeyError, TypeError):
                result["passed"] = False
        checks.append(result)
        progress(name + "_after passed=" + str(result["passed"]))
    return checks


def main(argv: list[str] | None = None, clock: Json | None = None) -> int:
    """Fit, seal, gate, run bounded health once, then atomically publish."""
    clock = clock if clock is not None else clock_state()
    progress("runner_start")
    parser = argparse.ArgumentParser()
    parser.add_argument("--date", default="20261212", choices=["20261212"])
    parser.add_argument("--output", type=Path, default=ROOT / "results" / (NAME + ".json"))
    parser.add_argument("--raw", type=Path)
    parser.add_argument("--verify", type=Path)
    args = parser.parse_args(argv)
    stop = threading.Event()
    thread = threading.Thread(target=heartbeat, args=(stop, clock), daemon=True)
    thread.start()
    try:
        mark(clock, "launch")
        if args.verify:
            result = replay(args.verify)
            print(json.dumps(result), flush=True)
            return int(not result["passed"])
        work = source(ROOT)
        mark(clock, "input_load")
        data = fit(work, clock)
        require(time.monotonic() - clock["began"] < 3300, "measurement_safety_timeout")
        raw = (args.raw or args.output.parent / "raw" / NAME / str(time.time_ns())).resolve()
        refs = seal(work, data, raw, clock)
        mark(clock, "compute")
        progress("owned_gates_before")
        checks, coverage = qualify(raw / "checks", clock)
        mark(clock, "owned_gates")
        health: Json = dict(ran=[], passed=[], failed=[], timeouts=[], affects_gate=False)
        candidate = raw / "candidate.json"
        publish(candidate, build(work, data, refs, checks, coverage, health, args.date, clock))
        progress("outside_checkout_cold_replay_before")
        checks.append(
            command(
                "cold_replay",
                [
                    "env",
                    "--unset=PYTHONPATH",
                    "--chdir=/tmp",
                    str(ROOT / ".venv/bin/python"),
                    "-u",
                    str(ROOT / CLI),
                    "--verify",
                    str(candidate),
                ],
                raw / "cold",
                330,
            )
        )
        mark(clock, "cold_replay")
        for stage in ["preflight", "qualified"]:
            publish(candidate, build(work, data, refs, checks, coverage, health, args.date, clock))
            checks[:] = [
                r for r in checks if r["name"] not in ["verifier_check", "row_lint"]
            ] + run_checks(candidate, raw / stage, clock)
        mark(clock, "artifact_gates")
        progress("post_gate_health_run_before bounded_seconds=300")
        health = health_run(raw / "health")
        mark(clock, "health_run")
        progress("publication_before")
        mark(clock, "publication")
        value = build(work, data, refs, checks, coverage, health, args.date, clock)
        publish(args.output, value)
        progress(
            f"FINAL {value['honest_verdict']} heads=30 TRAIN=360 CAL=240 TEST300_labels=0 evaluator_vault_opened=False coverage={coverage['percent_covered']}"
        )
        return int(not value["mmlu_static_predictions_ready_score"])
    finally:
        stop.set()
        thread.join()


def health_run(raw: Path) -> Json:
    """Run repository health once after gates; retain failures without a gate vote."""
    began = time.monotonic()
    receipts = []
    for name, argv, timeout in [
        (
            "historical_e2e",
            [
                str(ROOT / ".venv/bin/pytest"),
                "-n0",
                "-o",
                "addopts=",
                "--no-cov",
                "-q",
                "tests/python/test_experiment_7891_v685_authority_lifecycle.py",
                "tests/python/test_restricted_decision_audit_8210.py",
            ],
            120,
        ),
        ("repository_health", [str(ROOT / ".venv/bin/pytest"), "tests/python", "-q"], 180),
    ]:
        progress(name + "_before")
        receipts.append(
            command(name, argv, raw, min(timeout, max(1, 300 - (time.monotonic() - began))))
        )
        progress(name + "_after")
    failures = [
        line
        for receipt in receipts
        for key in ["stdout_reference", "stderr_reference"]
        for line in Path(receipt[key]["path"]).read_text(errors="replace").splitlines()
        if line.startswith(("FAILED ", "ERROR ", "E "))
    ]
    return dict(
        ran=[r["argv"] for r in receipts],
        receipts=receipts,
        passed=[r["name"] for r in receipts if r["passed"]],
        failed=[r["name"] for r in receipts if not r["passed"]],
        timeouts=[r["name"] for r in receipts if r["timed_out"]],
        failure_details=failures,
        wall_time_s=sum(r["wall_time_s"] for r in receipts),
        cap_s=300,
        affects_gate=False,
    )


def sidecar_publish(path: Path, value: Json) -> None:
    """Keep large evidence outside the primary artifact size limit."""
    from carnot.reporting.current_work_receipt import atomic_json

    payload = {k: v for k, v in value.items() if k != "reproducibility_checksum"}
    atomic_json(path, dict(payload, reproducibility_checksum=canonical_hash(payload)))
