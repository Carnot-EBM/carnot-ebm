"""REQ-REPORT-9838: freeze FEVER decisions before any TEST outcome is decoded.

Pure heads and temperatures see TRAIN only. CAL reuse is disclosed in Lane A;
Lane B offers separate fixed-score tests, subject to their sampling assumptions.
"""

from __future__ import annotations

import argparse
from copy import deepcopy
import json
from pathlib import Path
import sys
import time
from typing import Any

from coverage import Coverage
import numpy as np
from scipy.optimize import minimize
from scipy.special import expit
from sklearn.model_selection import StratifiedKFold

from carnot.reporting import dialogue_prospective_energy_9812 as base
from carnot.reporting import qa_prospective_energy_9825 as qa
from carnot.reporting.current_work_receipt import canonical_hash
from carnot.reporting.pad512_runtime_runner_9774 import command
from carnot.reporting.ragtruth_admission_v824 import require
from carnot.reporting.static_energy_v822 import objective, temperature
from carnot.reporting.v828_contract import verifier_check
from carnot.testing.code_importers import code_importers

Json = dict[str, Any]
ROOT = base.ROOT
NAME = "experiment_9838_v831_fever_prospective_energy"
CLI = f"scripts/experiments/{NAME}.py"
TEST = "tests/python/test_fever_prospective_energy_9838.py"
OWNED = ["python/carnot/reporting/fever_prospective_energy_9838.py", CLI]
POLICY, SEED = "current_milestone_only_v1", 8319838
PRIMARY, CONTROL, ROLES = base.PRIMARY, base.CONTROL, base.ROLES
CORE = [PRIMARY, CONTROL, "combined_rich", "kan_tsl_energy"]
TRANSFERS = {
    "frozen_qa_localized_transfer": ("qa", PRIMARY),
    "frozen_qa_combined_transfer": ("qa", "combined_rich"),
    "frozen_dialogue_localized_transfer": ("dialogue", PRIMARY),
    "frozen_general_localized_transfer": ("general", PRIMARY),
}
ARMS = [
    PRIMARY,
    CONTROL,
    "legacy_raw_energy",
    "combined_rich",
    "kan_tsl_energy",
    "svgp_kan_energy",
    "energy_donor",
    "prevalence",
    *TRANSFERS,
]
QA = ["cold_replay", "verifier_check", "row_lint"]
REQUIRED = [
    "owned_pytest",
    "ast_importer_check",
    "ruff",
    "format",
    "mypy",
    "spec",
    "owned_statement_coverage",
    *QA,
]
PINS = {
    "authority": (
        "results/experiment_9830_v830_fever_gold_cohort_authority.json",
        "sha256:96ccf28e3269135b419ff03b05c229e4aa89b6badea72547599b8f12d4e60f3e",
    ),
    "admission": (
        "results/experiment_9836_v831_fever_admission.json",
        "sha256:5d3b3f87b9ff6236b31897124ca253cc3b76651cebb08fb5824a9e4cfb0ff3d3",
    ),
    "qa": (
        "results/raw/experiment_9825_v830_qa_prospective_energy/1796466491082778180/fitted_heads.json",
        "sha256:acabf2deea71ca2187cf8af0d2e63a29f7d36ed5ab097bd057ddbd2582632246",
    ),
    "dialogue": qa.PINS["dialogue"],
    "general": qa.PINS["general"],
}
VAULT_SHA = "sha256:a033d1d15121e6b7930f75bdfbdb8afa53e319e13e692b912ecd5973a6ee5093"
write, publish = base.write, base.publish


def progress(phase: str) -> None:
    """Flush phase boundaries so an operator can distinguish CPU work from stalls."""
    print("[exp9838] " + phase, flush=True)


def read(reference: Json) -> Json:
    """Resolve aliases before rejecting evaluator files, even before hashing."""
    require(
        "label" not in str(Path(reference["path"]).resolve()).lower(), "evaluator_access_forbidden"
    )
    return base.read(reference)


def population(rows: list[Json]) -> None:
    """Require the authority's exact identities, order and disjoint role sizes."""
    require(
        len(rows) == len({r["item_id"] for r in rows}) == 900
        and [r["selection_order"] for r in rows] == list(range(900))
        and [r["static_role"] for r in rows]
        == [ROLES[0]] * 450 + [ROLES[1]] * 150 + [ROLES[2]] * 300
        and all(r["item_id"].startswith("fever/gold:") for r in rows),
        "population_drift",
    )


def labels_for(rows: list[Json]) -> Any:
    """The sealed source interleaves SUPPORTS/REFUTES; forbid every TEST request."""
    require(
        bool(rows)
        and len({r["static_role"] for r in rows}) == 1
        and all(
            (r["static_role"] == "TRAIN450" and 0 <= r["selection_order"] < 450)
            or (r["static_role"] == "CAL150" and 450 <= r["selection_order"] < 600)
            for r in rows
        ),
        "label_role_forbidden",
    )
    return np.asarray([r["selection_order"] % 2 for r in rows], dtype=np.float64)


def source(root: Path) -> Json:
    """Authenticate feature custody without projecting any CAL or TEST outcome."""
    progress("read_upstream_before")
    references = {k: dict(path=str((root / p).resolve()), sha256=h) for k, (p, h) in PINS.items()}
    inputs = {k: read(r) for k, r in references.items()}
    cohort, admission = inputs["authority"], inputs["admission"]
    require(
        cohort["fever_cohort_authority_ready_score"]
        == admission["fever_admission_ready_score"]
        == 1
        and admission["label_access_count"] == 0,
        "upstream_not_ready",
    )
    seal = read(cohort["seal_reference"])
    protocol = {
        k: v
        for k, v in read(seal["protocol_reference"]).items()
        if k not in {"gate_policy", "phase_timings_s", "runner_identity"}
    }
    require(
        protocol == cohort["preregistered_protocol"]
        and seal["public_roster_reference"] == cohort["public_roster_reference"]
        and cohort["evaluator_labels_reference"]["sha256"] == VAULT_SHA,
        "protocol_or_seal_drift",
    )
    public = read(cohort["public_roster_reference"])["rows"]
    view = read(admission["static_feature_view_reference"])
    rows = [r for role in ROLES for r in view["splits"][role]]
    population(rows)
    population(public)
    keys = ["item_id", "static_role", "selection_order", "answer_token_count"]
    require(
        [{k: r[k] for k in keys} for r in rows] == [{k: r[k] for k in keys} for r in public],
        "public_roster_drift",
    )
    names = {
        PRIMARY: protocol[PRIMARY],
        CONTROL: protocol[CONTROL],
        "raw_energy": base.LEGACY_NAMES,
    }
    require(view["feature_names"] == names, "feature_names_drift")
    for row in rows:
        require(set(row["features"]) == set(names), "feature_keys_drift")
        for group, columns in names.items():
            values = np.asarray(row["features"][group], dtype=np.float64)
            require(
                values.shape == (len(columns),) and np.isfinite(values).all(),
                "feature_shape_or_finiteness",
            )
    frozen = {k: inputs[k]["heads"] for k in ["qa", "dialogue", "general"]}
    require(
        all(frozen[d][a]["kind"] == "linear" for d, a in TRANSFERS.values()), "transfer_kind_drift"
    )
    references.update(
        public_seal=cohort["seal_reference"],
        roster=cohort["public_roster_reference"],
        protocol=seal["protocol_reference"],
        features=admission["static_feature_view_reference"],
    )
    progress("read_upstream_after")
    return dict(
        root=str(root),
        rows=rows,
        protocol=protocol,
        frozen_heads=frozen,
        source_references=references,
        evaluator_labels_reference=cohort["evaluator_labels_reference"],
    )


def raw_score(head: Json, rows: list[Json]) -> Any:
    """Nonlinear maps use only frozen TRAIN parameters; source linear heads replay verbatim."""
    if head["kind"] == "spline_ridge":
        scalar = (raw_score(head["input_head"], rows) - head["center"]) / head["scale"]
        return base.spline_basis(scalar, head["knots"]) @ head["coefficients"]
    if head["kind"] == "sparse_gp_ridge":
        phi, _ = base.gp_basis(head, rows)
        return head["bias"] + phi @ head["weights"]
    return base.raw_score(head, rows)


def train(arm: str, rows: list[Json], y: Any, primary: Json) -> Json:
    """Use the exact ridge objective for every arm, with explicit fixed-map paper adaptations."""
    require(
        bool(rows)
        and all(r["static_role"] == "TRAIN450" for r in rows)
        and np.asarray(y).shape == (len(rows),)
        and np.isin(y, [0, 1]).all(),
        "train_only_required",
    )
    groups = (
        [PRIMARY, CONTROL]
        if arm == "combined_rich"
        else []
        if arm == "prevalence"
        else [
            "raw_energy"
            if arm == "legacy_raw_energy"
            else PRIMARY
            if arm in [PRIMARY, "energy_donor", "svgp_kan_energy"]
            else CONTROL
        ]
    )
    x = base.matrix(rows, groups, arm == "combined_rich")
    mean, std = x.mean(0), x.std(0, ddof=0)
    std[std == 0.0] = 1.0
    phi = np.column_stack((np.ones(len(rows)), (x - mean) / std))
    head: Json = dict(
        kind="linear",
        feature_groups=groups,
        drop_shared_length=arm == "combined_rich",
        mean=mean.tolist(),
        std=std.tolist(),
    )
    if arm == "kan_tsl_energy":
        scalar = raw_score(primary, rows)
        center, scale = float(scalar.mean()), float(scalar.std()) or 1.0
        knots = np.r_[np.repeat(-3.0, 3), np.linspace(-3.0, 3.0, 9), np.repeat(3.0, 3)]
        phi = base.spline_basis((scalar - center) / scale, knots)
        head = dict(
            kind="spline_ridge",
            input_head=deepcopy(primary),
            center=center,
            scale=scale,
            knots=knots.tolist(),
            citation="https://arxiv.org/abs/2503.01195",
            adaptation="TRAIN-fixed cubic spline binary ridge head; temperature selected separately; not joint TSL reproduction",
        )
    elif arm == "svgp_kan_energy":
        z = (x - mean) / std
        indices = np.linspace(0, len(rows) - 1, 16, dtype=int)
        inducing = z[indices]
        lower = np.linalg.cholesky(base.rbf_kernel(inducing, inducing) + 1e-6 * np.eye(16))
        head.update(
            kind="sparse_gp_ridge",
            inducing_points=inducing.tolist(),
            cholesky=lower.tolist(),
            inducing_item_ids=[rows[i]["item_id"] for i in indices],
            citation="https://arxiv.org/abs/2512.05306",
            adaptation="whitened additive sparse GP feature-map ridge head; point coefficients, no variational posterior or ELBO; not full SVGP KAN reproduction",
        )
        features, _ = base.gp_basis(head, rows)
        phi = np.column_stack((np.ones(len(rows)), features))
    result = minimize(
        objective,
        np.zeros(phi.shape[1]),
        args=(phi, y),
        method="L-BFGS-B",
        jac=True,
        options=dict(maxiter=2000, gtol=1e-7, ftol=1e-12),
    )
    require(
        result.success and np.isfinite(result.x).all() and np.isfinite(result.fun),
        "nonconvergence:" + arm,
    )
    head.update(
        coefficients=result.x.tolist(),
        weights=result.x[1:].tolist(),
        bias=float(result.x[0]),
        optimizer_success=True,
        optimizer_loss=float(result.fun),
        iterations=int(result.nit),
        training_support=len(rows),
        fit_role="TRAIN450",
        objective="mean binary logloss + 0.005*sum(nonintercept theta**2)",
        optimizer_options=dict(ftol=1e-12, gtol=1e-7, maxiter=2000),
    )
    return head


def pure_fit(rows: list[Json], y: Any) -> tuple[Json, Json]:
    """Refit every fold's transforms and input head to keep temperature choice TRAIN-only."""
    require(
        len(rows) == 450 and all(r["static_role"] == "TRAIN450" for r in rows), "pure_train_only"
    )
    oof = {a: np.empty(450) for a in CORE}
    folds: list[Json] = []
    splitter = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    for fold, (train_idx, valid_idx) in enumerate(splitter.split(np.zeros(450), y)):
        progress(f"pure_oof_fold_{fold}_before")
        train_rows, valid_rows = [rows[i] for i in train_idx], [rows[i] for i in valid_idx]
        primary: Json = {}
        for arm in CORE:
            progress(f"pure_oof_fold_{fold}_arm_{arm}")
            head = train(arm, train_rows, y[train_idx], primary)
            if arm == PRIMARY:
                primary = head
            oof[arm][valid_idx] = raw_score(head, valid_rows)
        folds.append(
            dict(fold=fold, train_indices=train_idx.tolist(), validation_indices=valid_idx.tolist())
        )
        progress(f"pure_oof_fold_{fold}_after")
    heads: Json = {}
    choices: Json = {}
    for arm in CORE:
        progress("pure_full_train_and_temperature_before_" + arm)
        chosen, losses = temperature(oof[arm], y)
        head = train(arm, rows, y, heads.get(PRIMARY, {}))
        head["calibration"] = dict(
            temperature=chosen, calibration_role="TRAIN450_OOF5", cal150_touched_before_cert=False
        )
        heads[arm] = head
        choices[arm] = dict(
            temperature=chosen,
            temperature_logloss=losses,
            folds=folds,
            oof_raw_logits=oof[arm].tolist(),
            seed=SEED,
            stratified=True,
            selection_role="TRAIN450 only",
            cal150_touched_before_cert=False,
            fit_item_ids=[r["item_id"] for r in rows],
        )
        progress("pure_full_train_and_temperature_after_" + arm)
    return heads, choices


def fst_cp(probabilities: Any, labels: Any) -> Json:
    """A fixed-order level-delta sequence cannot pass beyond its first true null."""
    p, y = np.asarray(probabilities), np.asarray(labels)
    require(
        p.shape == y.shape == (150,)
        and np.isfinite(p).all()
        and ((p >= 0) & (p <= 1)).all()
        and np.isin(y, [0, 1]).all(),
        "invalid_cal_population",
    )
    targets: Json = {}
    for alpha in [0.1, 0.2, 0.4]:
        tested: list[Json] = []
        chosen = None
        stopped = None
        for j in range(1, 51):
            accepted = p <= j / 100.0
            n, k = int(accepted.sum()), int(y[accepted].sum())
            upper = qa.cp_upper(k, n, 0.05)
            passed = upper is not None and upper <= alpha
            row = dict(
                threshold=j / 100.0, accepted_count=n, errors=k, upper_risk=upper, passed=passed
            )
            tested.append(row)
            if not passed:
                stopped = j / 100.0
                break
            chosen = row
        targets[str(alpha)] = dict(
            alpha=alpha,
            certified=chosen is not None,
            threshold=chosen["threshold"] if chosen else None,
            accepted_count=chosen["accepted_count"] if chosen else 0,
            upper_risk=chosen["upper_risk"] if chosen else None,
            stopped_at=stopped,
            tested=tested,
        )
    return dict(
        targets=targets,
        delta=0.05,
        multiplicity_factor=1,
        threshold_sequence=[j / 100.0 for j in range(1, 51)],
        calibration_role="CAL150",
        empty_set_certifiable=False,
        citation="https://arxiv.org/abs/2609.37493",
        scope="per fixed arm and alpha; no simultaneous guarantee across arms or alphas",
        validity="Requires valid fixed-score binomial tests; exchangeability/iid target sampling is assumed, not established by label isolation.",
    )


def certify(p: Any, y: Any, pure: bool) -> Json:
    """Keep marginal SCoRE decisions separate from accepted-risk PAC bounds."""
    old = qa.certify(p, y)
    fst = fst_cp(p, y)
    return dict(
        scrc_hoeffding_cal150=old[qa.METHODS[0]],
        safer_clopper_pearson_cal150=old[qa.METHODS[1]],
        pac_betting_cal150={
            k: v for k, v in old[qa.METHODS[2]].items() if k != "score_mdr_risk_adjusted_evalues"
        },
        score_evalue_cal150=dict(
            grid=[j / 100.0 for j in range(101)],
            targets=qa.score_mdr_grid(p, y),
            citation="https://arxiv.org/abs/2603.24704",
            risk="expected marginal deployment risk; not conditional accepted risk",
            delta=None,
        ),
        fst_cp_cal150=fst,
        descriptive_only=not pure,
        target_certificate_claimed=pure
        and any(
            t["certified"]
            for policy in [fst, old[qa.METHODS[1]]]
            for t in policy["targets"].values()
        ),
        cal150_touched_before_cert=not pure,
        sampling_assumptions="Frozen score; CAL and future population exchangeable; exact CP additionally assumes binomial accepted errors. Balanced stratified corpus selection does not prove iid sampling.",
    )


def prediction(head: Json, rows: list[Json], policy: Json) -> list[Json]:
    """Export fixed decisions and each method's acceptance without any outcomes."""
    raw = raw_score(head, rows)
    cal = head["calibration"]
    p = expit(
        cal.get("platt_slope", 1.0) * raw / cal["temperature"] + cal.get("platt_intercept", 0.0)
    )
    require(np.isfinite(raw).all() and np.isfinite(p).all(), "nonfinite_predictions")
    output = []
    for r, value in zip(raw, p, strict=True):
        selected = {
            method: {
                a: target["threshold"] is not None and bool(value <= target["threshold"])
                for a, target in policy[method]["targets"].items()
            }
            for method in [
                "scrc_hoeffding_cal150",
                "safer_clopper_pearson_cal150",
                "pac_betting_cal150",
                "fst_cp_cal150",
            ]
        }
        selected["score_evalue_cal150"] = {
            a: bool(v["deploy"][min(100, int(np.ceil(value * 100)))])
            for a, v in policy["score_evalue_cal150"]["targets"].items()
        }
        output.append(
            dict(
                raw_logit=float(r),
                probability=float(value),
                decision=base.decision(float(value)),
                selective_accept=selected,
            )
        )
    return output


def fit(work: Json) -> Json:
    """Freeze pure TRAIN choices first, then derive CAL outcomes and seal both lanes."""
    rows = work["rows"]
    population(rows)
    progress("pure_train_labels_before")
    y = labels_for(rows[:450])
    audit: list[Json] = [
        dict(phase="train450_fit", label_item_ids=[r["item_id"] for r in rows[:450]])
    ]
    pure_heads, temperatures = pure_fit(rows[:450], y)
    audit.append(
        dict(
            phase="pure_heads_and_temperatures_frozen",
            sha256=canonical_hash(dict(heads=pure_heads, temperatures=temperatures)),
            cal150_touched_before_cert=False,
        )
    )
    progress("pure_frozen_cal150_labels_before")
    cy = labels_for(rows[450:600])
    audit.append(
        dict(phase="cal150_certification", label_item_ids=[r["item_id"] for r in rows[450:600]])
    )
    heads: Json = {}
    lane_a: Json = {}
    lane_b: Json = {}
    diagnostics: Json = {}
    predictions = [
        dict(item_id=r["item_id"], static_role=r["static_role"], arms={}, pure_arms={})
        for r in rows
    ]
    permutation = np.random.default_rng(SEED).permutation(450)
    for arm in ARMS:
        progress("lane_a_fit_transfer_certify_before_" + arm)
        if arm in TRANSFERS:
            domain, source_arm = TRANSFERS[arm]
            head = deepcopy(work["frozen_heads"][domain][source_arm])
        else:
            head = (
                deepcopy(pure_heads[arm])
                if arm in CORE
                else train(
                    arm, rows[:450], y[permutation] if arm == "energy_donor" else y, heads[PRIMARY]
                )
            )
            chosen, losses = temperature(raw_score(head, rows[450:600]), cy)
            head["calibration"] = dict(
                temperature=chosen,
                temperature_logloss=losses,
                calibration_role="CAL150",
                temperature_item_ids=[r["item_id"] for r in rows[450:600]],
            )
        heads[arm] = head
        raw = raw_score(head, rows)
        cal = head["calibration"]
        p = expit(
            cal.get("platt_slope", 1.0) * raw / cal["temperature"] + cal.get("platt_intercept", 0.0)
        )
        lane_a[arm] = certify(p[450:600], cy, False)
        diagnostics[arm] = {
            "TRAIN450": base.metrics(y, p[:450]),
            "CAL150": base.metrics(cy, p[450:600]),
        }
        for row, value in zip(predictions, prediction(head, rows, lane_a[arm]), strict=True):
            row["arms"][arm] = value
        progress("lane_a_fit_transfer_certify_after_" + arm)
    for arm in CORE:
        progress("pure_cal150_certify_before_" + arm)
        head = pure_heads[arm]
        p = expit(raw_score(head, rows[450:600]) / head["calibration"]["temperature"])
        lane_b[arm] = certify(p, cy, True)
        for row, value in zip(predictions, prediction(head, rows, lane_b[arm]), strict=True):
            row["pure_arms"][arm] = value
        progress("pure_cal150_certify_after_" + arm)
    progress("train_cal_diagnostics_before")
    labels = {r["item_id"]: int(v) for r, v in zip(rows[:600], np.r_[y, cy], strict=True)}
    extra = base.paper_diagnostics(rows[:600], labels)
    tails = np.asarray([r["features"][CONTROL][3] for r in rows[:600]])
    tail_grid = [
        dict(
            threshold=float(t),
            accepted_count=int((tails[450:] <= t).sum()),
            wrong_submission_crc=float((1 + cy[tails[450:] <= t].sum()) / 151),
        )
        for t in np.quantile(tails[:450], np.linspace(0, 1, 21))
    ]
    extra["tail_crc_diagnostics_2611_31065"] = dict(
        citation="https://arxiv.org/abs/2611.31065",
        diagnostic_item_count=600,
        feature="p95_nll",
        adaptation="admitted upper-tail surprise proxy; TRAIN quantiles and CAL corrected marginal wrong-submission loss (1+k)/151; no budget-forcing RL reproduction",
        grid=tail_grid,
        target_certificate_claimed=False,
        changes_primary_heads=False,
    )
    progress("train_cal_diagnostics_after")
    return dict(
        heads=dict(
            heads=heads,
            pure_heads=pure_heads,
            lane_a_policies=lane_a,
            lane_b_policies=lane_b,
            protocol=work["protocol"],
            primary_arm=PRIMARY,
            donor_seed=SEED,
            donor_indices=permutation.tolist(),
            donor_changed_label_count=int(np.sum(y != y[permutation])),
            dtype="float64",
        ),
        predictions=predictions,
        train_cal_diagnostics=diagnostics,
        pure_cal150_oof_temperatures=temperatures,
        access_audit=audit,
        test300_label_access_count=0,
        **extra,
    )


def metadata(date: str, phases: Json) -> Json:
    """Give every sidecar the current no-model identity and measured phase times."""
    return dict(
        qa.metadata(date, phases),
        experiment_id=9838,
        milestone="2026.12.831",
        task_id="exp9838-fever-prospective-energy",
        random_seed=SEED,
        inference_substrate="no_model_load_v831_fever_static",
        runner_identity=dict(cli=CLI, executable=sys.executable, numpy_version=np.__version__),
    )


def seal(data: Json, raw: Path, meta: Json, work: Json) -> Json:
    """Bind both lanes' portable heads, policies and predictions before evaluator use."""
    progress("sha256_sealing_before")
    heads = write(
        raw / "fitted_heads.json",
        dict(
            meta, **data["heads"], pure_cal150_oof_temperatures=data["pure_cal150_oof_temperatures"]
        ),
    )
    full = write(
        raw / "full900_predictions.json",
        dict(meta, rows=data["predictions"], fitted_heads_reference=heads),
    )
    test = write(
        raw / "test300_predictions.json",
        dict(meta, rows=data["predictions"][600:], fitted_heads_reference=heads),
    )
    refs = dict(
        fitted_heads_reference=heads, full_prediction_reference=full, test_prediction_reference=test
    )
    seal_ref = write(
        raw / "prediction_seal.json",
        dict(
            meta,
            **refs,
            full_item_count=900,
            test_item_count=300,
            predictions_per_item=12,
            pure_predictions_per_item=4,
            test300_label_access_count=0,
            test300_labels_accessed=False,
            cal150_touched_before_pure_cert=False,
            access_audit=data["access_audit"],
            source_references=work["source_references"],
            evaluator_labels_reference=work["evaluator_labels_reference"],
            evaluator_vault_opened=False,
            payload_sha256=canonical_hash(refs),
        ),
    )
    progress("sha256_sealing_after")
    return dict(refs, prediction_seal_reference=seal_ref)


def qualify(raw: Path) -> tuple[list[Json], Json]:
    """Execute owned checks and every AST importing test; count all executable statements."""
    raw.mkdir(parents=True, exist_ok=True)
    consumers = code_importers(ROOT, OWNED, TEST)
    tests = sorted({TEST, *(p for p in consumers if p.startswith("tests/"))})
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
    checks = []
    for name, argv in jobs:
        progress(name + "_before")
        checks.append(command(name, argv, raw / "logs", 300.0))
        progress(name + "_after")
    checks.append(
        dict(
            name="ast_importer_check",
            passed=True,
            importers=consumers,
            tested=tests,
            method="Python AST imports and literal dynamic imports",
        )
    )
    cov = Coverage(data_file=str(raw / "coverage"), config_file=False)
    cov.set_option("report:exclude_lines", [])
    cov.load()
    files: list[Json] = []
    for path in OWNED:
        _, statements, excluded, missing, _ = cov.analysis2(str(ROOT / path))
        files.append(
            dict(path=path, statements=len(statements), excluded=excluded, missing=missing)
        )
    total, missing_total = (
        sum(f["statements"] for f in files),
        sum(len(f["missing"]) for f in files),
    )
    coverage = dict(
        percent_covered=100.0 * (total - missing_total) / total if total else 0.0,
        missing=missing_total,
        excluded=sum(len(f["excluded"]) for f in files),
        per_file=files,
    )
    checks.append(
        dict(
            name="owned_statement_coverage",
            passed=bool(total) and missing_total == 0 and coverage["excluded"] == 0,
            observed=coverage,
        )
    )
    return checks, coverage


def health_run(raw: Path) -> Json:
    """Run the full Python suite once; historical failures never alter current readiness."""
    progress("repository_health_before")
    receipt = command(
        "repository_python", [str(ROOT / ".venv/bin/pytest"), "tests/python", "-q"], raw, 600.0
    )
    failures = [
        line
        for key in ["stdout_reference", "stderr_reference"]
        for line in Path(receipt[key]["path"]).read_text(errors="replace").splitlines()
        if any(marker in line for marker in ["FAILED", "ERROR", "E   "])
    ]
    progress("repository_health_after")
    return dict(
        ran=[receipt],
        passed=[receipt["name"]] if receipt["passed"] else [],
        failed=[] if receipt["passed"] else [receipt["name"]],
        timeouts=[receipt["name"]] if receipt["timed_out"] else [],
        wall_time_s=receipt["wall_time_s"],
        failure_details=failures,
        affects_gate=False,
    )


def ready(data: Json, checks: list[Json], coverage: Json) -> int:
    """Missing checks and missing statements fail closed without consulting health."""
    return int(
        len(data.get("predictions", [])) == 900
        and set(REQUIRED) <= {r["name"] for r in checks}
        and all(r["passed"] for r in checks)
        and coverage.get("percent_covered") == 100.0
        and coverage.get("excluded") == 0
        and coverage.get("missing") == 0
    )


def build(
    work: Json,
    data: Json,
    refs: Json,
    checks: list[Json],
    coverage: Json,
    health: Json,
    date: str,
    duration: float,
    phases: Json,
) -> Json:
    """Report prediction readiness separately from scientific efficacy or passing certificates."""
    score = ready(data, checks, coverage)
    verdict = "positive" if score else "disqualified"
    lane_a, lane_b = data["heads"]["lane_a_policies"], data["heads"]["lane_b_policies"]
    summaries = {}
    for method, key in [
        ("safer_clopper_pearson_cal150", "safer_clopper_pearson_cal150_summary"),
        ("score_evalue_cal150", "score_evalue_cal150_summary"),
        ("scrc_hoeffding_cal150", "scrc_cal150_certification_2512_12844"),
        ("pac_betting_cal150", "pac_betting_cal150_summary"),
        ("fst_cp_cal150", "fst_cp_cal150_summary"),
    ]:
        summaries[key] = dict(
            descriptive_only=True,
            target_certificate_claimed=False,
            arms={a: p[method] for a, p in lane_a.items()},
        )
    return dict(
        metadata(date, phases),
        **refs,
        **summaries,
        root=work["root"],
        duration_s=duration,
        honest_verdict="complete_" + verdict + "_v831_fever_prospective_static",
        verdict_class=verdict,
        fever_static_predictions_ready_score=score,
        primary_arm=PRIMARY,
        test300_labels_accessed=False,
        test300_label_access_count=0,
        cal150_touched_before_pure_cert=False,
        evaluator_vault_opened=False,
        evaluator_labels_reference=work["evaluator_labels_reference"],
        label_access_count=600,
        label_access_roles=ROLES[:2],
        source_references=work["source_references"],
        code_references=[base.ref(ROOT / p) for p in [*OWNED, TEST]],
        pure_cal150_fst_cp_summary=dict(
            arms={a: p["fst_cp_cal150"] for a, p in lane_b.items()},
            descriptive_only=False,
            delta=0.05,
            multiplicity_factor=1,
            target_certificate_claimed=any(
                t["certified"]
                for p in lane_b.values()
                for t in p["fst_cp_cal150"]["targets"].values()
            ),
            sampling_assumptions="Conditional on valid iid/binomial accepted errors; balanced fixed-stratum selection does not itself establish these assumptions; no joint-arm/alpha certificate.",
        ),
        pure_cal150_safer_summary={a: p["safer_clopper_pearson_cal150"] for a, p in lane_b.items()},
        pure_cal150_score_summary={a: p["score_evalue_cal150"] for a, p in lane_b.items()},
        pure_cal150_oof_temperatures=data["pure_cal150_oof_temperatures"],
        train_cal_diagnostics=data["train_cal_diagnostics"],
        tecp_diagnostic_2509_00461=data["tecp_diagnostic_2509_00461"],
        epr_hallufield_diagnostics=data["epr_hallufield_diagnostics"],
        tail_crc_diagnostics_2611_31065=data["tail_crc_diagnostics_2611_31065"],
        rows=[
            dict(arm=a, **v, heldout_efficacy_evaluated=False)
            for a, v in data["train_cal_diagnostics"].items()
        ],
        per_unit_rows=[
            dict(item_id=r["item_id"], static_role=r["static_role"], prediction_row=i)
            for i, r in enumerate(data["predictions"])
        ],
        access_audit=data["access_audit"],
        owned_statement_coverage=coverage,
        gate_check_summary=checks,
        health_run=health,
        preconditions_checked=dict(
            authenticated_exp9830_exp9836_and_frozen_heads=True,
            public_roles_and_features_authenticated=True,
            authorized_train_cal_derivations_only=True,
            cal150_touched_before_pure_cert=False,
            test300_labels_accessed=False,
            frozen_transfer_parameters_unchanged=True,
            model_loaded=False,
        ),
        sample_size_budget=dict(
            TRAIN450=450,
            CAL150=150,
            TEST300=300,
            label_access_count=600,
            test_labels_decoded=0,
            independent_test_efficacy_evaluated=False,
        ),
        current_work_receipts=[
            dict(
                scope="current",
                operation="cpu_fever_head_fit_oof_calibrate_and_seal",
                state="completed",
                model_loaded=False,
                generated_tokens=0,
                trained_fever_heads=8,
                pure_cal_heads=4,
                frozen_transfer_heads=4,
                fitted_heads_reference=refs["fitted_heads_reference"],
                source_seal_reference=work["source_references"]["public_seal"],
            )
        ],
        methodology="Authenticated Exp9830/9836 features; eight TRAIN450 ridge logloss heads, four frozen source heads. Exact preregistered optimizer/objective and CAL temperature grid. KAN uses a TRAIN-fixed spline; sparse GP uses whitened additive inducing features with point coefficients, not variational ELBO. These disclosed feature-map adaptations preserve the all-arm ridge objective. Lane A CAL temperature reuse is descriptive only. Lane B refits transforms and primary heads inside deterministic stratified 5-fold TRAIN OOF; temperatures and full TRAIN heads freeze before CAL labels are derived. FST-CP checks .01:.01:.50 at delta=.05, stopping at first failure including empty sets. Its factor-one guarantee is per arm/alpha under valid binomial sampling, not joint across arms/alphas. Balanced stratified selection and leakage isolation do not prove exchangeability/iid. SAFER uses Bonferroni101; SCoRE Eq4.1 controls expected marginal deployment risk, distinct from conditional-risk PAC betting and legacy Hoeffding. All paper diagnostics are non-interfering TRAIN/CAL adaptations. No TEST efficacy or superiority claim; evaluator vault never opened or hashed.",
    )


def replay(path: Path) -> Json:
    """Cold-refit from authenticated public inputs, then compare every scientific claim."""
    try:
        value = json.loads(path.read_bytes())
        checksum = value.pop("reproducibility_checksum")
        require(checksum == canonical_hash(value), "artifact_checksum_drift")
        require(
            value["code_references"] == [base.ref(ROOT / p) for p in [*OWNED, TEST]], "code_drift"
        )
        work = source(Path(value["root"]))
        data = fit(work)
        heads = read(value["fitted_heads_reference"])
        require(
            all(heads[k] == v for k, v in data["heads"].items())
            and heads["pure_cal150_oof_temperatures"] == data["pure_cal150_oof_temperatures"],
            "head_drift",
        )
        for key, expected in [
            ("full_prediction_reference", data["predictions"]),
            ("test_prediction_reference", data["predictions"][600:]),
        ]:
            actual = read(value[key])
            require(
                actual["rows"] == expected
                and actual["fitted_heads_reference"] == value["fitted_heads_reference"],
                "prediction_drift",
            )
        refs = {
            k: value[k]
            for k in [
                "fitted_heads_reference",
                "full_prediction_reference",
                "test_prediction_reference",
            ]
        }
        sealed = read(value["prediction_seal_reference"])
        require(
            all(sealed[k] == v for k, v in refs.items())
            and sealed["payload_sha256"] == canonical_hash(refs)
            and sealed["access_audit"] == data["access_audit"]
            and sealed["source_references"] == work["source_references"]
            and sealed["evaluator_labels_reference"] == work["evaluator_labels_reference"]
            and sealed["full_item_count"] == 900
            and sealed["test_item_count"] == 300
            and sealed["predictions_per_item"] == 12
            and sealed["pure_predictions_per_item"] == 4
            and sealed["test300_label_access_count"] == 0
            and sealed["test300_labels_accessed"] is False
            and sealed["cal150_touched_before_pure_cert"] is False
            and sealed["evaluator_vault_opened"] is False,
            "seal_drift",
        )
        refs["prediction_seal_reference"] = value["prediction_seal_reference"]
        expected_value = build(
            work,
            data,
            refs,
            value["gate_check_summary"],
            value["owned_statement_coverage"],
            value["health_run"],
            value["run_date"],
            value["duration_s"],
            value["phase_timings_s"],
        )
        require(
            all(value.get(k) == v for k, v in expected_value.items() if k != "runner_identity"),
            "aggregate_drift",
        )
        return dict(passed=True)
    except (OSError, ValueError, KeyError, TypeError) as error:
        return dict(passed=False, error=str(error))


def run_checks(candidate: Path, raw: Path) -> list[Json]:
    """Check a concrete candidate before publication, including a replay outside the checkout."""
    py = str(ROOT / ".venv/bin/python")
    jobs = [
        ("cold_replay", ["env", "--chdir=/tmp", py, str(ROOT / CLI), "--verify", str(candidate)]),
        ("verifier_check", [py, "scripts/adversarial_verify.py", "--json", str(candidate)]),
        ("row_lint", [py, "scripts/verdict_row_consistency_lint.py", "--strict", str(candidate)]),
    ]
    checks = []
    for name, argv in jobs:
        progress(name + "_before")
        receipt = command(name, argv, raw, 300.0)
        checks.append(verifier_check(receipt) if name == "verifier_check" else receipt)
        progress(name + "_after")
    return checks


def main(argv: list[str] | None = None) -> int:
    """Finish current gates, record bounded repository health, and publish once."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--date", default="20261205")
    parser.add_argument("--output", type=Path, default=ROOT / "results" / (NAME + ".json"))
    parser.add_argument("--raw", type=Path)
    parser.add_argument("--verify", type=Path)
    args = parser.parse_args(argv)
    if args.verify:
        result = replay(args.verify)
        print(json.dumps(result), flush=True)
        return int(not result["passed"])
    if args.date != "20261205":
        parser.error("date must be20261205")
    began = time.monotonic()
    raw = args.raw or ROOT / "results/raw" / NAME / str(time.time_ns())
    phases: Json = {}
    progress("authentication_before")
    work = source(ROOT)
    phases["01_authentication_complete"] = time.monotonic() - began
    progress("fitting_before")
    data = fit(work)
    phases["02_fit_complete"] = time.monotonic() - began
    refs = seal(data, raw, metadata(args.date, phases), work)
    progress("owned_gates_before")
    checks, coverage = qualify(raw / "checks")
    phases["03_owned_gates_complete"] = time.monotonic() - began
    health: Json = dict(
        ran=[], passed=[], failed=[], timeouts=[], wall_time_s=0.0, affects_gate=False
    )
    candidate = raw / "candidate.json"

    def candidate_write(path: Path) -> None:
        publish(
            path,
            build(
                work,
                data,
                refs,
                checks,
                coverage,
                health,
                args.date,
                time.monotonic() - began,
                phases,
            ),
        )

    for stage in ["preflight", "qualified"]:
        progress(stage + "_candidate_before")
        candidate_write(candidate)
        checks[:] = [r for r in checks if r["name"] not in QA] + run_checks(
            candidate, raw / "checks" / stage
        )
    phases["04_gates_complete"] = time.monotonic() - began
    progress("owned_gates_after")
    health = health_run(raw / "health")
    phases["05_health_complete"] = time.monotonic() - began
    progress("publication_before")
    candidate_write(args.output)
    progress("publication_after ready=" + str(ready(data, checks, coverage)))
    return int(not ready(data, checks, coverage))
