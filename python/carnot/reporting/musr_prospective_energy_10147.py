"""Fit MuSR selectors and seal decisions before TEST90 evaluation."""

from __future__ import annotations

import argparse
from copy import deepcopy
import csv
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
from scipy.optimize import minimize
from scipy.special import expit

from carnot.reporting.acl_admission_9986 import derive, topk
from carnot.reporting.acl_prospective_energy_9987 import probability, raw_score
from carnot.reporting.ai2science_prospective_energy_10069 import bcea_actions, prefix
from carnot.reporting.codeagent_prospective_energy_10040 import ebh
from carnot.reporting.current_work_receipt import canonical_hash
from carnot.reporting.dialogue_prospective_energy_9812 import matrix, metrics, publish, ref
from carnot.reporting.halueval_admission_9788 import require
from carnot.reporting.mmlu_admission_10134 import clock_state, read
from carnot.reporting.mmlu_admission_10134 import verifier_check as verifier_check
from carnot.reporting.mmlu_prospective_energy_10135 import SOURCES, entropy_scores, split_quantile
from carnot.reporting.mmlupro_admission_9957 import trace_values
from carnot.reporting.mmlupro_prospective_energy_9958 import touckan_loss
from carnot.reporting.pad512_runtime_runner_9774 import command
from carnot.reporting.qa_prospective_energy_9825 import cp_upper
from carnot.reporting.static_energy_v822 import objective, temperature
from carnot.testing.code_importers import code_importers

Json = dict[str, Any]
ROOT = Path(__file__).resolve().parents[3]
EXPERIMENT, TASK, MILESTONE = 10147, "exp10147-musr-prospective-energy", "2026.12.854"
NAME = "experiment_10147_v854_musr_prospective_energy"
CLI = f"scripts/experiments/{NAME}.py"
TEST = "tests/python/test_musr_prospective_energy_10147.py"
SPEC = "openspec/capabilities/v854-musr-prospective-10147/spec.md"
OWNED = ["python/carnot/reporting/musr_prospective_energy_10147.py", CLI]
POLICY, SEED = "current_milestone_only_v1", 10147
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
    "hallufield_thermo_energy",
    "fes_proxy_energy",
]
TRANSFERS = {d + "_localized_transfer": d for d in {"mmlu": 10135, **SOURCES}}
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
PINS = {
    "admission": (
        "results/experiment_10146_v854_musr_admission.json",
        "sha256:2908cfb25c851d68f9ffc1563a214daf8a82b47432fb9962ea22057104488a34",
    ),
    "authority": (
        "results/experiment_10141_v853_musr_cohort_authority.json",
        "sha256:e83212d35dc17da3dcfad12e3d44f6a23e7b6b426806c303627d13e181f8a564",
    ),
    "mmlu": (
        "results/experiment_10135_v853_mmlu_prospective_energy.json",
        "sha256:4910146d0d50548e7c0da07fac104a6c0159d293094d565009dfb7128f382070",
    ),
}


def progress(phase: str) -> None:
    print(f"[exp10147] phase={phase} timestamp={datetime.now(UTC).isoformat()}", flush=True)


def mark(clock: Json, name: str) -> None:
    end = time.monotonic() - clock["began"]
    clock["phases"][name] = dict(
        start_s=clock["boundary"], end_s=end, duration_s=end - clock["boundary"]
    )
    clock["boundary"] = end
    progress(name + "_after")


def heartbeat(stop: Any) -> None:
    while not stop.wait(45):
        progress("heartbeat")


def source(root: Path) -> Json:
    """Read public features and retained heads. Leave the evaluator vault closed."""
    progress("authentication_before")
    refs = {k: dict(path=str(root / p), sha256=h) for k, (p, h) in PINS.items()}
    admitted, authority, prior = [read(refs[k]) for k in PINS]
    require(
        admitted["experiment_id"] == 10146
        and authority["experiment_id"] == 10141
        and prior["experiment_id"] == 10135
        and admitted["musr_admission_ready_score"] == 1
        and prior["mmlu_static_predictions_ready_score"] == 1
        and admitted["milestone"] == MILESTONE
        and admitted["evaluator_vault_unopened"] is authority["evaluator_vault_unopened"] is True,
        "source_identity_drift",
    )
    refs.update(
        features=admitted["admitted_features_reference"],
        roster=authority["public_roster_reference"],
        seal=authority["role_seal_reference"],
    )
    rows, public, seal = [
        read(refs[k])["rows"] if k != "seal" else read(refs[k])
        for k in ["features", "roster", "seal"]
    ]
    require(
        seal["public_roster_reference"] == refs["roster"]
        and authority["roles_sealed_timestamp_ns"]
        < authority["label_materialization_timestamp_ns"],
        "role_seal_drift",
    )
    collector_ref = next(
        r
        for r in admitted["source_references"]
        if Path(r["path"]).name == "experiment_10145_v854_musr_logits_a.json"
    )
    collector = read(collector_ref)
    refs.update(collector=collector_ref, base=collector["shard_output_reference"])
    base = read(refs["base"])["rows"]
    require(
        len(rows) == len(public) == len(base) == 300 and len({r["item_id"] for r in rows}) == 300,
        "population_drift",
    )
    for i, (row, pub, raw) in enumerate(zip(rows, public, base, strict=True)):
        require(
            row["item_id"] == pub["item_id"] == raw["item_id"]
            and row["selection_order"] == pub["selection_order"] == raw["selection_order"] == i
            and row["static_role"]
            == pub["static_role"]
            == ("TRAIN120" if i < 120 else "CAL90" if i < 210 else "TEST90"),
            "alignment_drift",
        )
        f = row["features"]
        f.update({k: raw["features"][k] for k in [PRIMARY, CONTROL, "raw_energy"]})
        derived, _ = derive(trace_values(raw["features"]), topk(raw["features"]), raw["token_ids"])
        f.update({k: derived[k] for k in ["cgm_energy", "cgm_probability_control"]})
        f["spilled_energy_control"] = [f[PRIMARY][j] for j in [0, 7, 8, 9, 10]]
        f["rank_gap_energy"] = [
            v
            for mode in ["conditional", "unconditional"]
            for rank in range(1, 5)
            for v in f[f"{mode}_rank_gap_{rank}"]
        ]
        f["fes_proxy_energy"] = [
            v for mode in ["conditional", "unconditional"] for v in f[mode + "_T1.0_free_energy_t"]
        ]
        f["hallufield_thermo_energy"] = [
            v
            for mode in ["conditional", "unconditional"]
            for field in ["energy", "entropy"]
            for v in f[mode + "_hallufield_" + field]
        ]
        row.update({k: pub[k] for k in ["answer", "question", "source_row_id", "narrative"]})
    frozen = {}
    refs["mmlu_heads"] = prior["fitted_heads_reference"]
    frozen["mmlu"] = read(refs["mmlu_heads"])["heads"][PRIMARY]
    for domain, number in SOURCES.items():
        refs[domain + "_authority"] = prior["source_references"][domain + "_authority"]
        retained = read(refs[domain + "_authority"])
        require(
            retained["experiment_id"] == number and retained["verdict_class"] == "positive",
            "transfer_authority_drift",
        )
        refs[domain + "_heads"] = retained["fitted_heads_reference"]
        frozen[domain] = read(refs[domain + "_heads"])["heads"][PRIMARY]
        progress("transfer_authenticated_" + domain)
    progress("authentication_after")
    return dict(
        root=str(root),
        rows=rows,
        sources=refs,
        frozen_heads=frozen,
        label_sources=authority["source_references"],
        target_model=admitted["target_model"],
        evaluator_vault_reference=authority["evaluator_vault_reference"],
    )


def authorized_annotations(rows: list[Json], work: Json) -> Any:
    """Authorize roles before decoding selected source keys. Never read the vault."""
    allowed = {r["item_id"]: r for r in work["rows"][:210]}
    require(
        bool(rows)
        and len({r["static_role"] for r in rows}) == 1
        and all(r == allowed.get(r["item_id"]) for r in rows),
        "annotation_role_forbidden",
    )
    selected = {}
    for subtask in sorted({r["subtask"] for r in rows}):
        receipt = work["label_sources"][subtask]
        require(ref(Path(receipt["path"])) == receipt, "annotation_hash_drift")
        wanted = {int(r["source_row_id"].split(":")[1]): r for r in rows if r["subtask"] == subtask}
        with Path(receipt["path"]).open(newline="") as stream:
            for index, raw in enumerate(csv.DictReader(stream)):
                if index in wanted:
                    row = wanted[index]
                    require(
                        raw["narrative"] == row["narrative"]
                        and row["question"] == raw["narrative"] + "\n\n" + raw["question"],
                        "annotation_identity_drift",
                    )
                    selected[row["item_id"]] = int(row["answer"] != raw["answer_choice"])
    return np.asarray([selected[r["item_id"]] for r in rows], dtype=int)


def train(arm: str, rows: list[Json], y: Any) -> Json:
    """Fit each transform within its TRAIN fold."""
    require(
        arm in TRAINED
        and bool(rows)
        and all(r["static_role"] == "TRAIN120" and r["selection_order"] < 120 for r in rows)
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
    head = dict(
        kind="linear",
        feature_groups=groups,
        drop_shared_length=arm == "combined_rich",
        mean=mean.tolist(),
        std=std.tolist(),
    )
    fun: Any = objective
    args: tuple[Any, ...] = (np.column_stack((np.ones(len(rows)), z)), y)
    initial = np.zeros(x.shape[1] + 1)
    if arm == "touckan_energy":
        head["kind"] = arm
        fun, args = touckan_loss, (z, y)
        initial = np.r_[np.random.default_rng(SEED).normal(0, 0.5, x.shape[1] * 3), np.zeros(10)]
    fitted = minimize(
        fun,
        initial,
        args=args,
        method="L-BFGS-B",
        jac=True,
        options=dict(maxiter=2000, gtol=1e-7, ftol=1e-12),
    )
    require(fitted.success and np.isfinite(fitted.x).all(), "optimizer_failed:" + arm)
    if arm == "touckan_energy":
        head.update(
            scales=fitted.x[:-10].reshape(x.shape[1], 3).tolist(),
            coefficients=fitted.x[-10:].tolist(),
        )
    else:
        head.update(weights=fitted.x[1:].tolist(), bias=float(fitted.x[0]))
    head.update(
        fit_role="TRAIN120",
        training_support=len(rows),
        fit_item_ids=[r["item_id"] for r in rows],
        optimizer_loss=float(fitted.fun),
    )
    return head


def scores(rows: list[Json], p: Any, choice: Json) -> Json:
    """Use TRAIN-fixed transforms for all proxy scores."""
    x = matrix(rows, ["fes_proxy_energy", "rank_gap_energy"])
    distance = np.sqrt(np.mean(((x - choice["mean"]) / choice["std"]) ** 2, axis=1))
    entropy = np.asarray([r["features"]["conditional_tecp_entropy"][0] for r in rows])
    consistency = np.asarray([r["features"]["shift_jev_top1_consistency"][0] for r in rows])
    margin = np.asarray([r["features"]["shift_jev_margin_abs_delta"][0] for r in rows])
    logit = np.log(np.clip(p, 1e-15, 1 - 1e-15) / np.clip(1 - p, 1e-15, 1))
    return dict(
        fst_cp=p,
        shift_jev=expit(
            logit
            + 0.25 * (1 - consistency)
            + 0.25 * (margin - choice["margin_mean"]) / choice["margin_std"]
        ),
        geoca=expit(logit + 0.25 * distance),
        tecp=entropy,
        scope=entropy_scores(p),
    )


def fit(work: Json) -> Json:
    """Freeze parameters before CAL keys. Score TEST features without TEST keys."""
    rows = work["rows"]
    progress("TRAIN120_annotation_before")
    y = authorized_annotations(rows[:120], work)
    progress("TRAIN120_annotation_after")
    folds = np.empty(120, dtype=int)
    for label in [0, 1]:
        indices = np.flatnonzero(y == label)
        folds[indices] = np.arange(len(indices)) % 5
    oof = {arm: np.empty(120) for arm in TRAINED}
    fold_rows = []
    for fold in range(5):
        progress(f"OOF_fold_{fold}_before")
        ti, vi = np.flatnonzero(folds != fold), np.flatnonzero(folds == fold)
        fold_rows.append(dict(train_indices=ti.tolist(), validation_indices=vi.tolist()))
        for arm in TRAINED:
            head = train(arm, [rows[i] for i in ti], y[ti])
            oof[arm][vi] = raw_score(head, [rows[i] for i in vi])
        progress(f"OOF_fold_{fold}_after")
    heads, choices = {}, {}
    x = matrix(rows[:120], ["fes_proxy_energy", "rank_gap_energy"])
    std = x.std(0)
    std[std == 0] = 1
    margins = [r["features"]["shift_jev_margin_abs_delta"][0] for r in rows[:120]]
    for arm in [*TRAINED, *TRANSFERS]:
        progress("fit_head_before_" + arm)
        choice = dict(
            mean=x.mean(0).tolist(),
            std=std.tolist(),
            margin_mean=float(np.mean(margins)),
            margin_std=float(np.std(margins)) or 1.0,
            selection_role="TRAIN120 only",
        )
        if arm in TRAINED:
            temp, losses = temperature(oof[arm], y)
            head = train(arm, rows[:120], y)
            head["calibration"] = dict(temperature=temp, calibration_role="TRAIN120_OOF5")
            p = expit(oof[arm] / temp)
            choice.update(temperature_grid=losses, oof_raw_logits=oof[arm].tolist())
        else:
            head = deepcopy(work["frozen_heads"][TRANSFERS[arm]])
            p = probability(head, rows[:120])
            choice["zero_refitting"] = True
        choice["cuts"] = {
            k: np.unique(np.quantile(v, np.arange(4, 19) / 20)).tolist()
            for k, v in scores(rows[:120], p, choice).items()
        }
        heads[arm], choices[arm] = head, choice
        progress("fit_head_after_" + arm)
    frozen = canonical_hash(dict(heads=heads, choices=choices))
    audit = [
        dict(phase="TRAIN120", label_item_ids=[r["item_id"] for r in rows[:120]]),
        dict(phase="parameters_frozen", parameter_sha256=frozen, cal90_accessed=False),
    ]
    progress("CAL90_annotation_before")
    cy = authorized_annotations(rows[120:210], work)
    audit.append(dict(phase="CAL90", label_item_ids=[r["item_id"] for r in rows[120:210]]))
    progress("CAL90_annotation_after")
    predictions = [dict(item_id=r["item_id"], static_role=r["static_role"], arms={}) for r in rows]
    policies, diagnostics = {}, {}
    for arm, head in heads.items():
        progress("calibration_before_" + arm)
        p = probability(head, rows)
        policy = calibrate(rows, p, cy, choices[arm])
        policies[arm] = policy
        diagnostics[arm] = metrics(cy, p[120:210])
        for i, row in enumerate(predictions):
            row["arms"][arm] = dict(
                probability=float(p[i]),
                bcea=policy["bcea"]["actions"][i],
                accepts={k: lane["accepts"][i] for k, lane in policy.items() if "accepts" in lane},
                slice_evalue=policy["slice"]["marginal_evalues"][i],
            )
        progress("calibration_after_" + arm)
    require(canonical_hash(dict(heads=heads, choices=choices)) == frozen, "heads_changed_on_CAL")
    return dict(
        heads=heads,
        choices=choices,
        policies=policies,
        diagnostics=diagnostics,
        predictions=predictions,
        folds=fold_rows,
        audit=audit,
        frozen_parameters_sha256=frozen,
        test_label_access_count=0,
        evaluator_vault_opened=False,
    )


def calibrate(rows: list[Json], p: Any, y: Any, choice: Json) -> Json:
    """Calibrate static policies on ninety authorized items."""
    require(
        np.asarray(y).shape == (90,)
        and np.asarray(p).shape == (300,)
        and np.isfinite(p).all()
        and np.isin(y, [0, 1]).all(),
        "invalid_calibration",
    )
    sc = scores(rows, p, choice)
    result: Json = {}
    n, alpha, delta = 90, 0.1, 0.05
    for name in ["fst_cp", "shift_jev", "geoca"]:
        values = sc[name][120:210]
        cuts = choice["cuts"][name]
        grid = []
        for cut in cuts:
            accepted = values <= cut
            count, errors = int(accepted.sum()), int(y[accepted].sum())
            bound = cp_upper(errors, count, delta / len(cuts) if name == "shift_jev" else delta)
            grid.append(dict(threshold=cut, accepted_count=count, errors=errors, cp_upper=bound))
        lane = prefix(grid, alpha, "cp_upper", 29)
        if name == "shift_jev":
            valid = [
                r["threshold"]
                for r in grid
                if r["accepted_count"] >= 29
                and r["cp_upper"] is not None
                and r["cp_upper"] <= alpha
            ]
            lane.update(
                threshold=max(valid) if valid else None,
                fixed_sequence=False,
                method="Learn-then-Test",
                multiplicity="Bonferroni over TRAIN-fixed candidates",
                citation="https://arxiv.org/abs/2610.34329",
                option_permutations_used=False,
                adaptation="Frozen cross-context consistency and margin proxy. No continual adaptation.",
            )
        cut = lane["threshold"]
        lane.update(
            accepts=(sc[name] <= cut).tolist() if cut is not None else [False] * 300,
            calibration_support=n,
            threshold_source="TRAIN120 frozen candidates",
            risk_scope="Error conditional on acceptance",
            alpha=alpha,
            delta=delta,
        )
        result[name] = lane
    result["geoca"].update(
        representation_states_used=False,
        citation="https://arxiv.org/abs/2604.27914",
        adaptation="Frozen logit geometry proxy. No representation geometry.",
    )
    q = split_quantile(sc["tecp"][120:210], alpha)
    result["tecp"] = dict(
        entropy_cutoff=q,
        quantile_rank=82,
        accepts=(sc["tecp"] <= q).tolist(),
        sampled_generations=0,
        citation="https://arxiv.org/abs/2509.00461",
        adaptation="Vocabulary entropy proxy. No sampled generation entropy or correctness guarantee.",
    )
    groups, accepts = {}, np.zeros(300, dtype=bool)
    for group in sorted({r["subtask"] for r in rows}):
        mask = np.asarray([r["subtask"] == group for r in rows[120:210]])
        cp = p[120:210][mask]
        q = split_quantile(np.where(y[mask] == 1, 1 - cp, cp), alpha)
        groups[group] = dict(
            support=int(mask.sum()),
            cutoff=q if math.isfinite(q) else None,
            quantile_rank=math.ceil((len(cp) + 1) * 0.9),
        )
        accepts |= np.asarray([r["subtask"] == group for r in rows]) & (p <= q) & (1 - p > q)
    result["cpr"] = dict(
        groups=groups,
        accepts=accepts.tolist(),
        knowledge_graph_paths_used=False,
        citation="https://arxiv.org/abs/2605.08077",
        adaptation="Subtask paths use query-level binary conformal sets. No RCVNet or graph search.",
    )
    result["compcrc"] = compcrc(p, sc["tecp"], y, choice)
    rng = np.random.default_rng(SEED)
    batches = rng.permutation(n).reshape(9, 10)
    bootstrap = rng.integers(0, 10, size=(9, 32, 10))
    stage_cut = float(np.quantile(p[120:210], 0.8, method="higher"))
    epsilon = math.sqrt(math.log(2 / delta) / (2 * n))
    lower = max(0.0, float(np.mean(p[120:210] <= stage_cut)) - epsilon)
    grids: Json = {k: [] for k in ["scrc_i", "bbcrc", "betting_ecrc", "scope"]}
    for cut in choice["cuts"]["fst_cp"]:
        selected = p[120:210] <= cut
        losses = y * selected
        base = dict(threshold=cut, accepted_count=int(selected.sum()), errors=int(losses.sum()))
        if cut <= stage_cut:
            grids["scrc_i"].append(
                dict(base, upper=min(1.0, (int(losses.sum()) + 1) / ((n + 1) * lower)))
            )
        batch = losses[batches]
        boot = np.take_along_axis(batch[:, None, :], bootstrap, axis=2).mean(axis=(1, 2))
        grids["bbcrc"].append(dict(base, upper=float((boot.sum() + 1) / 10)))
        ordered = y[selected]
        prior = (np.cumsum(ordered) - ordered) / np.maximum(np.arange(len(ordered)), 1)
        stakes = np.clip((alpha - prior) / (alpha * (1 - alpha)), 0, 0.5)
        stakes[:1] = 0
        logwealth = float(np.log1p(stakes * (alpha - ordered)).sum())
        grids["betting_ecrc"].append(
            dict(base, logwealth=logwealth, upper=0.0 if logwealth >= math.log(20) else 1.0)
        )
    for cut in choice["cuts"]["scope"]:
        selected = sc["scope"][120:210] <= cut
        errors = (p[120:210] >= 0.5) != y
        linear = float(np.sum(selected * (errors - alpha)))
        grids["scope"].append(
            dict(
                threshold=cut,
                accepted_count=int(selected.sum()),
                linear_sum=linear,
                upper=0.0 if linear <= -1 else 1.0,
            )
        )
    for name, grid in grids.items():
        lane = prefix(grid, alpha, "upper")
        cut = lane["threshold"]
        values = sc["scope"] if name == "scope" else p
        lane["accepts"] = (values <= cut).tolist() if cut is not None else [False] * 300
        result[name] = lane
    result["scrc_i"].update(
        coverage_lcb=lower,
        dkw_half_width=epsilon,
        selection_threshold=stage_cut,
        risk_scope="Augmented accepted error per stage-one selected population",
    )
    result["bbcrc"].update(
        batch_count=9,
        batch_size=10,
        bootstrap_replicates=32,
        batch_indices=batches.tolist(),
        random_seed=SEED,
        bootstrap_indices_checksum=canonical_hash(bootstrap.tolist()),
        risk_scope="Unconditional accepted error. Bootstrap diagnostic only.",
    )
    result["betting_ecrc"].update(
        initial_bet=0.0,
        maximum_bet=0.5,
        order="sealed CAL order",
        risk_scope="Accepted item error. Diagnostic only.",
    )
    result["scope"].update(
        risk_scope="Binary judge error conditional on acceptance",
        adaptation="Frozen binary entropy proxy. No bidirectional judging.",
    )
    weight = np.exp(-4 * p)
    evalues = (n + 1) * weight / (float(np.sum(y * weight[120:210])) + weight)
    selected = set(ebh(evalues[210:].tolist(), alpha)["rejected_indices"])
    result["score"] = dict(
        generalized_evalues=evalues.tolist(),
        accepts=[i - 210 in selected if i >= 210 else False for i in range(300)],
        formula="(n+1)*g_test/(sum(loss_cal*g_cal)+g_test)",
        risk_scope="Binary item error",
    )
    residual = np.abs(y - p[120:210])
    q = split_quantile(residual, alpha)
    actions = [
        a
        for lo, hi in [(0, 120), (120, 210), (210, 300)]
        for a in bcea_actions(p[lo:hi], result["fst_cp"]["threshold"], q)
    ]
    result["bcea"] = dict(
        residual_quantile=q,
        actions=actions,
        evidence_acquired=False,
        request_budget_fraction=0.2,
        conformal_rank=82,
    )
    positive = np.exp(4 * residual)
    pairs = positive[rng.permutation(n)].reshape(45, 2)
    factors = 2 * pairs[:, 0] / pairs.sum(axis=1)
    values = np.exp(4 * p)
    result["slice"] = dict(
        paired_factors=factors.tolist(),
        disjoint_reference_pairs=45,
        paired_final_logwealth=float(np.log(factors).sum()),
        marginal_evalues=((n + 1) * values / (positive.sum() + values)).tolist(),
        anytime_valid_claimed=False,
        adaptation="Reused CAL residual references. Diagnostic only.",
    )
    for lane in result.values():
        lane.update(
            calibration_role="Pure-CAL90",
            target_certificate_claimed=False,
            sampling_assumptions_established=False,
        )
    return result


def compcrc(p: Any, entropy: Any, y: Any, choice: Json) -> Json:
    """Select on thirty items. Certify each fixed stage on separate items."""
    candidates = []
    for q in [0.2, 0.4, 0.6, 0.8]:
        cut = float(np.quantile(choice["cuts"]["fst_cp"], q))
        ent = float(np.quantile(choice["cuts"]["tecp"], q))
        first = p[120:150] <= cut
        second = (~first) & (entropy[120:150] <= ent)
        gain = float(np.mean((first | second) * (1 - y[:30])))
        candidates.append(
            dict(
                item_cut=cut,
                entropy_cut=ent,
                cost_efficiency=(1 + 0.25 * float(np.mean(~first))) / max(gain, 1e-12),
            )
        )
    index = min(range(len(candidates)), key=lambda i: (candidates[i]["cost_efficiency"], i))
    chosen = candidates[index]
    first = p <= chosen["item_cut"]
    second = (~first) & (entropy <= chosen["entropy_cut"])
    stages = []
    for stage, (mask, lo, hi) in enumerate([(first, 30, 60), (second, 60, 90)]):
        errors = int(np.sum(y[lo:hi] * mask[120 + lo : 120 + hi]))
        bound = (errors + 1) / 31
        stages.append(
            dict(
                stage=stage + 1,
                support=30,
                errors=errors,
                corrected_risk=bound,
                local_budget=0.05,
                passed=bound <= 0.05,
            )
        )
    certified = all(s["passed"] for s in stages)
    return dict(
        selected_candidate=chosen,
        candidate_grid=candidates,
        selected_index=index,
        selected_candidate_sha256=canonical_hash(chosen),
        stages=stages,
        certified=certified,
        accepts=((first | second) & certified).tolist(),
        selection_indices=list(range(30)),
        stage_certification_indices=[list(range(30, 60)), list(range(60, 90))],
        certification_can_reselect=False,
        candidate_source="TRAIN120 frozen candidates",
        risk_scope="Sum of unconditional stage accepted-error risks",
        fallback="abstain",
        citation="https://arxiv.org/abs/2611.11114",
        adaptation="Static item and entropy cascade. No second answer or generation.",
    )


def envelope(work: Json, clock: Json) -> Json:
    return dict(
        experiment_id=EXPERIMENT,
        task_id=TASK,
        milestone=MILESTONE,
        random_seed=SEED,
        gate_policy=POLICY,
        duration_s=clock["boundary"],
        MODEL_SPECS=[],
        target_model=work["target_model"],
        generated_tokens=0,
        inference_substrate="cpu_fitted_selectors_on_authenticated_frozen_logits",
        inference_substrate_class="no_model_load",
        verifier_is_oracle=False,
        evaluator_vault_unopened=True,
        evaluator_vault_opened=False,
        test_label_access_count=0,
        runner_identity=dict(
            cli=CLI, executable=sys.executable, pid=os.getpid(), host=platform.node()
        ),
        phase_timings_s=deepcopy(clock["phases"]),
        task_timestamps=dict(
            started_at_utc=clock["started_at"],
            wall_time_s=clock["boundary"],
            ended_at_utc=datetime.now(UTC).isoformat(),
        ),
        task_clock_reference=dict(
            clock="time.monotonic", origin_s=clock["began"], utc_origin=clock["started_at"]
        ),
    )


def seal(work: Json, data: Json, raw: Path, clock: Json) -> Json:
    progress("seal_before")
    refs = {}
    for field, filename, payload in [
        (
            "fitted_heads_reference",
            "fitted_heads.json",
            {
                k: data[k]
                for k in [
                    "heads",
                    "choices",
                    "policies",
                    "folds",
                    "audit",
                    "frozen_parameters_sha256",
                ]
            },
        ),
        ("sealed_predictions_reference", "sealed_predictions.json", dict(rows=data["predictions"])),
    ]:
        publish(raw / filename, dict(envelope(work, clock), **payload))
        refs[field] = ref(raw / filename)
    progress("seal_after TEST90_labels=0")
    return refs


def ready(data: Json, checks: list[Json], coverage: Json) -> int:
    return int(
        len(data["heads"]) == 31
        and len(data["predictions"]) == 300
        and all(len(r["arms"]) == 31 for r in data["predictions"])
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
    score = ready(data, checks, coverage)
    verdict = "positive" if score else "disqualified"
    summaries = {
        name + "_calibration_summary": {
            arm: {k: v for k, v in policy[name].items() if k not in ["accepts", "grid"]}
            for arm, policy in data["policies"].items()
        }
        for name in ["shift_jev", "geoca", "tecp", "cpr"]
    }
    return dict(
        envelope(work, clock),
        **refs,
        **summaries,
        verdict_class=verdict,
        honest_verdict="complete_" + verdict + "_v854_musr_prospective_static",
        musr_static_predictions_ready_score=score,
        arm_count=31,
        in_domain_arm_count=11,
        zero_shot_transfer_arm_count=20,
        label_access_count=210,
        label_access_roles=["TRAIN120", "CAL90"],
        scientific_efficacy_measured=False,
        target_certificate_claimed=False,
        run_date=date,
        source_root=work["root"],
        source_references=work["sources"],
        code_references=[ref(ROOT / p) for p in [*OWNED, TEST, SPEC]],
        label_source_references=work["label_sources"],
        access_audit=data["audit"],
        health_run=health,
        owned_statement_coverage=coverage,
        gate_check_summary=checks,
        conformal_policy_summary=dict(
            calibration_role="Pure-CAL90",
            policy_names=sorted(data["policies"][PRIMARY]),
            test_efficacy_measured=False,
            details_reference=refs["fitted_heads_reference"],
            target_certificate_claimed=False,
        ),
        rows=[
            dict(arm=arm, calibration_role="Pure-CAL90", heldout_efficacy_evaluated=False, **v)
            for arm, v in data["diagnostics"].items()
        ],
        per_unit_rows=[
            dict(
                item_id=r["item_id"],
                static_role=r["static_role"],
                prediction_row=i,
                primary_probability=r["arms"][PRIMARY]["probability"],
                primary_action=r["arms"][PRIMARY]["bcea"]["action"],
            )
            for i, r in enumerate(data["predictions"])
        ],
        methodology="Eleven heads use TRAIN120 and five-fold temperatures. Twenty source heads stay unchanged. "
        "Pure-CAL90 calibrates policies. SHIFT-JEV uses TRAIN-fixed candidates and simultaneous binomial bounds. "
        "Its score uses frozen cross-context consistency. Option permutations and continual adaptation are absent. "
        "GeoCA uses logit geometry. TECP uses vocabulary entropy. CPR uses subtask paths without graph search. "
        "CompCRC uses disjoint selection and stage checks. BB-CRC, betting, and SLICE remain diagnostics. "
        "BCEA requests evidence without acquiring it. TEST90 efficacy and deployment guarantees remain unmeasured.",
    )


def replay(path: Path) -> Json:
    """Refit and compare semantic evidence, including rehashed aggregates."""
    progress("cold_replay_before")
    try:
        value = json.loads(path.read_bytes())
        checksum = value.pop("reproducibility_checksum")
        require(checksum == canonical_hash(value), "artifact_checksum_drift")
        require(
            value["code_references"] == [ref(ROOT / p) for p in [*OWNED, TEST, SPEC]], "code_drift"
        )
        work = source(Path(value["source_root"]))
        data = fit(work)
        fitted = read(value["fitted_heads_reference"])
        predictions = read(value["sealed_predictions_reference"])
        require(
            all(
                fitted[k] == data[k]
                for k in [
                    "heads",
                    "choices",
                    "policies",
                    "folds",
                    "audit",
                    "frozen_parameters_sha256",
                ]
            )
            and predictions["rows"] == data["predictions"],
            "sealed_payload_drift",
        )
        for side in [fitted, predictions]:
            h = side.pop("reproducibility_checksum")
            require(
                h == canonical_hash(side)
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
                        "evaluator_vault_unopened",
                        "task_clock_reference",
                    ]
                ),
                "sidecar_drift",
            )
        clock = dict(
            began=value["task_clock_reference"]["origin_s"],
            started_at=value["task_clock_reference"]["utc_origin"],
            boundary=value["task_timestamps"]["wall_time_s"],
            phases=value["phase_timings_s"],
        )
        expected = build(
            work,
            data,
            {k: value[k] for k in ["fitted_heads_reference", "sealed_predictions_reference"]},
            value["gate_check_summary"],
            value["owned_statement_coverage"],
            value["health_run"],
            value["run_date"],
            clock,
        )
        require(
            type(value["random_seed"]) is int
            and value["health_run"]["affects_gate"] is False
            and all(
                value.get(k) == v
                for k, v in expected.items()
                if k not in ["runner_identity", "task_timestamps"]
            ),
            "aggregate_drift",
        )
        progress("cold_replay_after passed=true")
        return dict(passed=True, arm_count=31, test_label_access_count=0)
    except (OSError, ValueError, KeyError, TypeError) as error:
        progress("cold_replay_after passed=false")
        return dict(passed=False, error=str(error))


def qualify(raw: Path) -> tuple[list[Json], Json]:
    progress("AST_importers_before")
    consumers = code_importers(ROOT, OWNED, TEST)
    tests = sorted({TEST, *(p for p in consumers if p.startswith("tests/"))})
    checks = [
        dict(
            name="ast_importers", passed=True, observed=consumers, tests=tests, method="python_AST"
        )
    ]
    progress("AST_importers_after")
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
        progress(name + "_after")
    cov = Coverage(data_file=str(raw / "coverage"), config_file=False)
    cov.set_option("report:exclude_lines", [])
    cov.load()
    files: list[Json] = []
    for path in OWNED:
        _, statements, excluded, missing, _ = cov.analysis2(str(ROOT / path))
        files.append(
            dict(path=path, statements=len(statements), excluded=excluded, missing=missing)
        )
    total = sum(r["statements"] for r in files)
    missing_total = sum(len(r["missing"]) for r in files)
    coverage = dict(
        percent_covered=100.0 * (total - missing_total) / total if total else 0.0,
        missing=missing_total,
        excluded=sum(len(r["excluded"]) for r in files),
        per_file=files,
    )
    checks.append(
        dict(
            name="owned_statement_coverage",
            passed=bool(total) and missing_total == coverage["excluded"] == 0,
            observed=coverage,
        )
    )
    return checks, coverage


def run_checks(candidate: Path, raw: Path) -> list[Json]:
    py = str(ROOT / ".venv/bin/python")
    checks = []
    for name, argv in [
        ("verifier_check", [py, "scripts/adversarial_verify.py", "--json", str(candidate)]),
        ("row_lint", [py, "scripts/verdict_row_consistency_lint.py", "--strict", str(candidate)]),
    ]:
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
        progress(name + "_after")
    return checks


def health_run(raw: Path) -> Json:
    """Run repository health once after gates, with a fixed safety cap."""
    progress("repository_health_before cap_s=120")
    receipt = command(
        "repository_health", [str(ROOT / ".venv/bin/pytest"), "tests/python", "-q"], raw, 120
    )
    failures = [
        line
        for key in ["stdout_reference", "stderr_reference"]
        for line in Path(receipt[key]["path"]).read_text(errors="replace").splitlines()
        if line.startswith(("FAILED ", "ERROR ", "E "))
    ]
    progress("repository_health_after")
    return dict(
        ran=[receipt["argv"]],
        receipts=[receipt],
        failed=[] if receipt["passed"] else [receipt["name"]],
        failure_details=failures,
        timeouts=[receipt["name"]] if receipt["timed_out"] else [],
        wall_time_s=receipt["wall_time_s"],
        cap_s=120,
        affects_gate=False,
    )


def main(argv: list[str] | None = None, clock: Json | None = None) -> int:
    """Fit, seal, qualify, and publish. Keep health separate from gates."""
    clock = clock if clock is not None else clock_state()
    progress("runner_start")
    parser = argparse.ArgumentParser()
    parser.add_argument("--date", default="20261212", choices=["20261212"])
    parser.add_argument("--output", type=Path, default=ROOT / "results" / (NAME + ".json"))
    parser.add_argument("--raw", type=Path)
    parser.add_argument("--verify", type=Path)
    args = parser.parse_args(argv)
    stop = threading.Event()
    thread = threading.Thread(target=heartbeat, args=(stop,), daemon=True)
    thread.start()
    try:
        mark(clock, "launch")
        if args.verify:
            result = replay(args.verify)
            print(json.dumps(result), flush=True)
            return int(not result["passed"])
        work = source(ROOT)
        mark(clock, "authentication")
        data = fit(work)
        require(time.monotonic() - clock["began"] < 3300, "measurement_safety_timeout")
        mark(clock, "fitting_and_calibration")
        raw = (args.raw or args.output.parent / "raw" / NAME / str(time.time_ns())).resolve()
        refs = seal(work, data, raw, clock)
        mark(clock, "sealing")
        progress("owned_gates_before")
        checks, coverage = qualify(raw / "checks")
        mark(clock, "owned_gates")
        health: Json = dict(ran=[], failed=[], timeouts=[], affects_gate=False)
        candidate = raw / "candidate.json"
        publish(candidate, build(work, data, refs, checks, coverage, health, args.date, clock))
        progress("cold_replay_before")
        checks.append(
            command(
                "cold_replay",
                [
                    "env",
                    "--unset=PYTHONPATH",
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
            checks[:] = [r for r in checks if r["name"] not in QA[1:]] + run_checks(
                candidate, raw / stage
            )
        mark(clock, "artifact_gates")
        health = health_run(raw / "health")
        mark(clock, "health_run")
        value = build(work, data, refs, checks, coverage, health, args.date, clock)
        publish(args.output, value)
        require(args.output.stat().st_size < 10_000_000, "primary_size_limit")
        progress(
            f"publication_after verdict={value['verdict_class']} heads=31 TEST90_labels=0 coverage={coverage['percent_covered']}"
        )
        return int(not value["musr_static_predictions_ready_score"])
    finally:
        stop.set()
        thread.join()
