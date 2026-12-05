"""REQ-REPORT-9825: seal prospective QA decisions without opening evaluator labels.

The retained dialogue module supplies numerical fitting only. This module owns
QA authentication, restricted label derivation, comparative CAL risk policies
and publication. CAL diagnostics establish neither TEST efficacy nor superiority.
"""

from __future__ import annotations

import argparse
from copy import deepcopy
from functools import lru_cache, cache
import json
import math
import os
from pathlib import Path
import platform
import sys
import time
from typing import Any

from coverage import Coverage
import numpy as np
from scipy.optimize import brentq
from scipy.special import betainc, betaln
from scipy.stats import beta

from carnot.reporting import dialogue_prospective_energy_9812 as base
from carnot.reporting import halueval_qa_cohort_9817 as qa
from carnot.reporting.current_work_receipt import canonical_hash
from carnot.reporting.pad512_runtime_runner_9774 import command
from carnot.reporting.ragtruth_admission_v824 import require
from carnot.reporting.static_energy_v822 import temperature
from carnot.reporting.v828_contract import verifier_check
from carnot.testing.code_importers import code_importers

Json = dict[str, Any]
ROOT = base.ROOT
NAME = "experiment_9825_v830_qa_prospective_energy"
CLI = f"scripts/experiments/{NAME}.py"
TEST = "tests/python/test_qa_prospective_energy_9825.py"
OWNED = ["python/carnot/reporting/qa_prospective_energy_9825.py", CLI]
POLICY, SEED = "current_milestone_only_v1", 830825
PRIMARY, CONTROL, ROLES = base.PRIMARY, base.CONTROL, base.ROLES
TRANSFERS = {
    "frozen_dialogue_localized_transfer": ("dialogue", PRIMARY),
    "frozen_dialogue_combined_transfer": ("dialogue", "combined_rich"),
    "frozen_general_localized_transfer": ("general", PRIMARY),
}
ARMS = [
    PRIMARY,
    CONTROL,
    "combined_rich",
    "legacy_raw_energy",
    "kan_tsl_energy",
    "svgp_kan_energy",
    "energy_donor",
    "prevalence",
    *TRANSFERS,
]
METHODS = ["scrc_hoeffding_cal150", "safer_clopper_pearson_cal150", "score_evalue_cal150"]
QA = ["cold_replay", "verifier_check", "row_lint"]
REQUIRED = [
    "owned_pytest",
    "zero_preexisting_importers",
    "ruff",
    "format",
    "mypy",
    "spec",
    "owned_statement_coverage",
    *QA,
]
PINS = {
    "authority": (
        "results/experiment_9817_v829_halueval_qa_cohort_authority.json",
        "sha256:69fc6383fdb01d9e6485abc67287009e0cfa7f657cd4ee737695690566967c95",
    ),
    "admission": (
        "results/experiment_9823_v830_qa_admission.json",
        "sha256:52d1c7d2e4aa11d1183d86a3f4c9ff2c5e4c09e407b2f1229540e98b1a4e75a1",
    ),
    "dialogue": (
        "results/raw/experiment_9812_v829_dialogue_prospective_energy/1796433749096818268/fitted_heads.json",
        "sha256:baa3c7efc77271ecff1467c293e63587726e4dae4b7dd96f92db53ac59a24ae0",
    ),
    "general": (
        "results/raw/experiment_9799_v828_prospective_contrastive_energy/1796400618128689260/fitted_heads.json",
        "sha256:7b66b8816849ab90675a7888bc5893ae0c230e64d7ee9ad3f1ef18e0b2c63107",
    ),
}
VAULT_SHA = "sha256:8218a9eb6f4eb430f941cb7bbff412845507d1dc538a8cab74779cdd73b89c1e"
ref, write, publish = base.ref, base.write, base.publish


def progress(phase: str) -> None:
    """Flush phase boundaries so CPU work and subprocess waits remain observable."""
    print("[exp9825] " + phase, flush=True)


def read(reference: Json) -> Json:
    """Reject vault paths, including aliases, before even hashing their contents."""
    path = Path(reference["path"]).resolve()
    require("label" not in path.name.lower(), "evaluator_label_access_forbidden")
    return base.read(reference)


def population(rows: list[Json]) -> None:
    """Require the exact sealed QA role order before projecting any targets."""
    require(
        len(rows) == len({r["item_id"] for r in rows}) == 900
        and [r["selection_order"] for r in rows] == list(range(900))
        and [r["static_role"] for r in rows]
        == [ROLES[0]] * 450 + [ROLES[1]] * 150 + [ROLES[2]] * 300
        and all(r["item_id"].startswith("halueval/qa:") for r in rows),
        "population_drift",
    )


def source(root: Path) -> Json:
    """Authenticate public seals, then derive exactly 600 labels by the sealed ID rule."""
    references = {k: dict(path=str((root / p).resolve()), sha256=h) for k, (p, h) in PINS.items()}
    inputs = {k: read(r) for k, r in references.items()}
    cohort, admission = inputs["authority"], inputs["admission"]
    require(
        cohort["qa_cohort_authority_ready_score"] == admission["qa_admission_ready_score"] == 1
        and admission["label_access_count"] == 0
        and admission["admitted_question_count"] == 900,
        "upstream_not_ready",
    )
    seal_value = read(cohort["seal_reference"])
    protocol = read(seal_value["protocol_reference"])
    protocol = {
        k: v
        for k, v in protocol.items()
        if k not in {"gate_policy", "phase_timings_s", "runner_identity"}
    }
    require(
        seal_value["public_roster_reference"] == cohort["public_roster_reference"]
        and protocol == cohort["preregistered_protocol"] == qa.protocol(),
        "protocol_or_seal_drift",
    )
    # Verify only the authenticated reference: the evaluator vault itself stays unopened.
    require(
        cohort["evaluator_labels_reference"]["sha256"] == VAULT_SHA, "evaluator_reference_drift"
    )
    public = read(cohort["public_roster_reference"])["rows"]
    view = read(admission["static_feature_view_reference"])
    rows = [r for role in ROLES for r in view["splits"][role]]
    population(rows)
    population(public)
    keys = ["item_id", "static_role", "selection_order", "answer_token_count"]
    require(
        [{k: r[k] for k in keys} for r in rows] == [{k: r[k] for k in keys} for r in public]
        and all(r["item_id"] == "halueval/qa:" + str(r["source_row_id"]) for r in public),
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
        for group, count in [(PRIMARY, 16), (CONTROL, 14), ("raw_energy", 4)]:
            values = np.asarray(row["features"][group], dtype=np.float64)
            require(
                values.shape == (count,) and np.isfinite(values).all(),
                "feature_shape_or_finiteness",
            )
    frozen = {k: inputs[k]["heads"] for k in ["dialogue", "general"]}
    require(
        all(frozen[s][a]["kind"] == "linear" for s, a in TRANSFERS.values()),
        "nonlinear_transfer_drift",
    )
    progress("public_seals_authenticated permitted_train_cal_derivation_before")
    labels = {r["item_id"]: qa.polarity(r["source_row_id"]) for r in public[:600]}
    references.update(
        public_seal=cohort["seal_reference"],
        roster=cohort["public_roster_reference"],
        protocol=seal_value["protocol_reference"],
        features=admission["static_feature_view_reference"],
    )
    return dict(
        root=str(root),
        rows=rows,
        labels=labels,
        frozen_heads=frozen,
        source_references=references,
        protocol=protocol,
        evaluator_labels_reference=cohort["evaluator_labels_reference"],
        label_access_item_ids=list(labels),
        test300_label_access_count=0,
    )


@cache
def cp_upper(errors: int, count: int, delta: float) -> float | None:
    """Invert the exact binomial tail; empty sets have no observable risk."""
    return (
        None
        if count == 0
        else 1.0
        if errors == count
        else float(beta.isf(delta, errors + 1, count - errors))
    )


def log_bet(errors: int, count: int, risk: float) -> float:
    """Mix likelihood ratios over q uniformly in [0,risk] against null p>=risk."""
    return float(
        betaln(errors + 1, count - errors + 1)
        + np.log(betainc(errors + 1, count - errors + 1, risk))
        - (errors + 1) * np.log(risk)
        - (count - errors) * np.log1p(-risk)
    )


@cache
def betting_upper(errors: int, count: int, delta: float) -> float | None:
    """Invert a finite-sample e-test at1/delta, using a lower-risk mixture alternative."""
    if count == 0:
        return None
    if errors == count:
        return 1.0
    return float(
        brentq(
            lambda r: log_bet(errors, count, r) - math.log(1 / delta),
            max(errors / count, 1e-12),
            1 - 1e-12,
            xtol=1e-14,
        )
    )


def score_mdr_grid(probabilities: Any, labels: Any) -> Json:
    """Compute SCoRE Eq4.1 binary-loss e-values at hypothetical grid scores, without TEST input."""
    cuts = np.arange(101) / 100.0
    errors = np.asarray([np.sum(labels[probabilities <= t]) for t in cuts])
    output: Json = {}
    for alpha in [0.1, 0.2, 0.4]:
        budget = 151 * alpha
        breaks = budget - np.arange(151)
        losses = np.unique(np.r_[0.0, 1.0, breaks[(breaks >= 0) & (breaks <= 1)]])
        values = []
        for s in cuts:
            candidates = []
            for loss in losses:
                legal = np.flatnonzero(errors + loss * (s <= cuts) <= budget)
                j = int(legal[-1]) if len(legal) else -1
                candidates.append(
                    (151.0 / (float(errors[j]) + float(loss)) if errors[j] + loss > 0 else math.inf)
                    if j >= 0 and s <= cuts[j]
                    else 0.0
                )
            values.append(min(candidates))
        output[str(alpha)] = dict(evalues=values, deploy=[v >= 1 / alpha for v in values])
    return output


def certify(probabilities: Any, labels: Any) -> Json:
    """Compare identical CAL acceptance sets; single-cut CP is never a grid certificate."""
    probabilities, labels = np.asarray(probabilities), np.asarray(labels)
    require(
        probabilities.shape == labels.shape == (150,)
        and np.isfinite(probabilities).all()
        and np.all((probabilities >= 0) & (probabilities <= 1))
        and np.isin(labels, [0, 1]).all(),
        "invalid_calibration_population",
    )
    grids: dict[str, list[Json]] = {m: [] for m in METHODS}
    for j in range(101):
        accepted = probabilities <= j / 100.0
        n, k = int(accepted.sum()), int(labels[accepted].sum())
        risk = k / n if n else None
        bounds = [
            min(1.0, risk + math.sqrt(math.log(101 / 0.05) / (2 * n)))
            if risk is not None
            else None,
            cp_upper(k, n, 0.05 / 101),
            betting_upper(k, n, 0.05 / 101),
        ]
        for method, bound in zip(METHODS, bounds, strict=True):
            row: Json = dict(
                threshold=j / 100.0,
                accepted_count=n,
                errors=k,
                empirical_risk=risk,
                upper_risk=bound,
            )
            if method == METHODS[1]:
                row["unadjusted_single_cut_upper_risk"] = cp_upper(k, n, 0.05)
            if method == METHODS[2]:
                row["log_evalue_at_alpha"] = {
                    str(a): log_bet(k, n, a) if n else None for a in [0.1, 0.2, 0.4]
                }
            grids[method].append(row)
    output: Json = {}
    for method, grid in grids.items():
        targets: Json = {}
        for alpha in [0.1, 0.2, 0.4]:
            legal = [r for r in grid if r["accepted_count"] and r["upper_risk"] <= alpha]
            chosen = (
                min(legal, key=lambda r: (-r["accepted_count"], r["threshold"])) if legal else None
            )
            targets[str(alpha)] = dict(
                alpha=alpha,
                certified=chosen is not None,
                threshold=chosen["threshold"] if chosen else None,
                accepted_count=chosen["accepted_count"] if chosen else 0,
                upper_risk=chosen["upper_risk"] if chosen else None,
            )
        output[method] = dict(
            calibration_role="CAL150",
            delta=0.05,
            grid_delta=0.05 / 101,
            threshold_count=101,
            grid=grid,
            targets=targets,
            empty_set_certifiable=False,
            selection="maximum accepted count, then smallest threshold",
        )
    output[METHODS[2]]["score_mdr_risk_adjusted_evalues"] = score_mdr_grid(probabilities, labels)
    return output


def fit(work: Json) -> Json:
    """Fit eight QA heads and score three unchanged transfers before any TEST outcomes exist."""
    rows, labels = work["rows"], work["labels"]
    population(rows)
    require(
        set(labels) == {r["item_id"] for r in rows[:600]}
        and all(type(y) is int and y in (0, 1) for y in labels.values())
        and work["test300_label_access_count"] == 0,
        "training_calibration_labels",
    )
    y = np.asarray([labels[r["item_id"]] for r in rows[:450]], dtype=np.float64)
    cy = np.asarray([labels[r["item_id"]] for r in rows[450:600]], dtype=np.float64)
    require(len(np.unique(y)) == 2, "training_requires_both_classes")
    permutation = np.random.default_rng(SEED).permutation(450)
    heads: Json = {}
    core: Json = {}
    diagnostics: Json = {}
    policies: Json = {}
    predictions = [dict(item_id=r["item_id"], static_role=r["static_role"], arms={}) for r in rows]
    for arm in ARMS:
        progress("fit_or_transfer_before_" + arm)
        if arm in TRANSFERS:
            domain, source_arm = TRANSFERS[arm]
            original = work["frozen_heads"][domain][source_arm]
            head = deepcopy(original)
            head.update(
                qa_fit_label_count=0,
                qa_temperature_label_count=0,
                source_head_sha256=canonical_hash(original),
                source_domain=domain,
                source_arm=source_arm,
            )
        else:
            head = base.train_head(arm, rows, y[permutation] if arm == "energy_donor" else y, core)
            head.pop("dialogue_fit_label_count")
            head.update(qa_fit_label_count=450, qa_temperature_label_count=150)
            if arm == PRIMARY:
                core = deepcopy(head)
            chosen, losses = temperature(base.raw_score(head, rows)[450:600], cy)
            head["calibration"] = dict(
                temperature=chosen,
                temperature_logloss=losses,
                calibration_role="CAL150",
                temperature_item_ids=[r["item_id"] for r in rows[450:600]],
                method="minimum_logloss_ascending_ties",
                accept_lte=0.1,
                reject_gte=0.9,
                platt_slope=1.0,
                platt_intercept=0.0,
            )
            head["float64_hex"] = base.float_hex(head)
        p, raw = base.score(head, rows), base.raw_score(head, rows)
        require(np.isfinite(p).all() and np.isfinite(raw).all(), "nonfinite_predictions")
        policies[arm] = certify(p[450:600], cy)
        heads[arm] = head
        diagnostics[arm] = {
            ROLES[0]: base.metrics(y, p[:450]),
            ROLES[1]: base.metrics(cy, p[450:600]),
        }
        for i, row in enumerate(predictions):
            row["arms"][arm] = dict(
                raw_logit=float(raw[i]),
                probability=float(p[i]),
                decision=base.decision(float(p[i])),
                selective_accept={
                    m: {
                        a: target["threshold"] is not None and bool(p[i] <= target["threshold"])
                        for a, target in policy["targets"].items()
                    }
                    for m, policy in policies[arm].items()
                },
            )
        progress("fit_or_transfer_after_" + arm)
    scope = "Descriptive CAL150 comparisons: temperature selection reuses CAL; no independent TEST, joint-arm or source-to-target certificate. Single-cut CP is not grid-valid."
    summaries: Json = {}
    for method, key, citation in [
        (METHODS[0], "scrc_cal150_certification_2512_12844", "https://arxiv.org/abs/2512.12844"),
        (METHODS[1], "safer_clopper_pearson_cal150_summary", "https://arxiv.org/abs/2510.10193"),
        (METHODS[2], "score_evalue_cal150_summary", "https://arxiv.org/abs/2603.24704"),
    ]:
        summaries[key] = dict(
            citation=citation,
            scope=scope,
            target_certificate_claimed=False,
            arms={a: p[method] for a, p in policies.items()},
        )
    summaries["score_evalue_cal150_summary"].update(
        adaptation="Uniform lower-alternative Bernoulli likelihood-ratio mixture inverted at101/delta is an added PAC betting comparison, not SCoRE's theorem. Separate Eq4.1 e-values concern expected marginal deployment risk; they do not certify conditional accepted risk at confidence1-delta.",
        betting_citation="https://arxiv.org/abs/2010.09686",
        formula="E(r)=integral_0^r q^k*(1-q)^(n-k)dq/[r^(k+1)*(1-r)^(n-k)]; upper solves logE=log(101/.05)",
    )
    progress("non_interfering_diagnostics_before")
    extra = base.paper_diagnostics(rows, labels)
    progress("non_interfering_diagnostics_after")
    return dict(
        heads=dict(
            heads=heads,
            selective_policies=policies,
            primary_arm=PRIMARY,
            dtype="float64",
            protocol=work["protocol"],
            donor_seed=SEED,
            donor_item_ids=[rows[i]["item_id"] for i in permutation],
            donor_changed_label_count=int(np.sum(y != y[permutation])),
            energy_convention="E(0)=0; E(1)=-calibrated_logit; p(1)=sigmoid(calibrated_logit)",
            legacy_raw_energy_scope="Exp9823 admitted single-pass raw columns; conditional logits, no context differences",
            nonlinear_scope="Retained Exp9812 cubic KAN joint TSL and additive sparse variational Bernoulli GP adaptations; not full paper architectures",
        ),
        predictions=predictions,
        train_cal_diagnostics=diagnostics,
        **summaries,
        **extra,
    )


def metadata(date: str, phases: Json) -> Json:
    """Give every published sidecar current-run identity without upstream model activity."""
    return dict(
        experiment_id=9825,
        milestone="2026.12.830",
        task_id="exp9825-qa-prospective-energy",
        run_date=date,
        random_seed=SEED,
        task_classification="synthesis_only",
        MODEL_SPECS=[],
        target_model="not_applicable_no_model_load",
        inference_substrate="cpu_qa_prospective_energy_v830",
        inference_substrate_class="no_model_load",
        generated_tokens=0,
        verifier_is_oracle=False,
        gate_policy=POLICY,
        phase_timings_s=dict(phases),
        phase_timing_basis="cumulative monotonic elapsed seconds",
        runner_identity=dict(
            cli=CLI,
            executable=sys.executable,
            pid=os.getpid(),
            hostname=platform.node(),
            numpy_version=np.__version__,
        ),
    )


def seal(data: Json, raw: Path, meta: Json, work: Json) -> Json:
    """Bind portable parameters, both prediction populations and public label-isolation evidence."""
    heads = write(raw / "fitted_heads.json", dict(meta, **data["heads"]))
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
            predictions_per_item=11,
            test300_label_access_count=0,
            evaluator_vault_opened=False,
            label_access_roles=ROLES[:2],
            label_access_item_ids=work["label_access_item_ids"],
            public_seal_reference=work["source_references"]["public_seal"],
            evaluator_labels_reference=work["evaluator_labels_reference"],
            source_references=work["source_references"],
            downstream_experiments=[9829],
            payload_sha256=canonical_hash(refs),
        ),
    )
    progress("full900_and_unopened_test300_predictions_sealed")
    return dict(refs, prediction_seal_reference=seal_ref)


def qualify(raw: Path) -> tuple[list[Json], Json]:
    """Gate only owned statements and actual AST importers; measure zero-exclusion coverage."""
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
    checks = [command(name, argv, raw / "logs", 300.0) for name, argv in jobs]
    checks.append(
        dict(name="zero_preexisting_importers", passed=not consumers, importers=consumers)
    )
    cov = Coverage(data_file=str(raw / "coverage"), config_file=False)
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
            passed=bool(total) and missing_total == 0 and coverage["excluded"] == 0,
            observed=coverage,
        )
    )
    return checks, coverage


def health_run(raw: Path) -> Json:
    """Run repository tests once within600 seconds; failures remain visible and never gate."""
    receipt = command(
        "repository_python", [str(ROOT / ".venv/bin/pytest"), "tests/python", "-q"], raw, 600.0
    )
    failures = [
        line
        for key in ["stdout_reference", "stderr_reference"]
        for line in Path(receipt[key]["path"]).read_text(errors="replace").splitlines()
        if any(marker in line for marker in ["FAILED", "ERROR", "E   "])
    ]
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
    """Absent, failed or incomplete current-work checks fail closed regardless of health."""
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
    """Report sealed-prediction readiness while making no held-out efficacy claim."""
    score = ready(data, checks, coverage)
    verdict = "positive" if score else "null"
    keys = [
        "train_cal_diagnostics",
        "scrc_cal150_certification_2512_12844",
        "safer_clopper_pearson_cal150_summary",
        "score_evalue_cal150_summary",
        "tecp_diagnostic_2509_00461",
        "epr_hallufield_diagnostics",
    ]
    return dict(
        metadata(date, phases),
        **refs,
        **{k: data[k] for k in keys},
        root=work["root"],
        duration_s=duration,
        honest_verdict="complete_" + verdict + "_v830_qa_prospective_static",
        verdict_class=verdict,
        qa_static_predictions_ready_score=score,
        primary_arm=PRIMARY,
        label_access_count=600,
        label_access_item_ids=work["label_access_item_ids"],
        label_access_roles=ROLES[:2],
        test300_label_access_count=0,
        test300_labels_accessed=False,
        evaluator_vault_opened=False,
        evaluator_labels_reference=work["evaluator_labels_reference"],
        source_references=work["source_references"],
        code_references=[ref(ROOT / p) for p in [*OWNED, TEST]],
        owned_statement_coverage=coverage,
        gate_check_summary=checks,
        health_run=health,
        rows=[
            dict(arm=arm, **diagnostic, heldout_efficacy_evaluated=False)
            for arm, diagnostic in data["train_cal_diagnostics"].items()
        ],
        per_unit_rows=[
            dict(item_id=r["item_id"], static_role=r["static_role"], prediction_row=i)
            for i, r in enumerate(data["predictions"])
        ],
        preconditions_checked=dict(
            authenticated_exp9817_exp9823_and_frozen_head_sha256=True,
            public_roles_and_features_authenticated=True,
            authorized_600_label_derivations_only=True,
            evaluator_reference_pin_checked_without_opening_vault=True,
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
                operation="cpu_qa_head_fit_calibrate_and_seal",
                state="completed",
                model_loaded=False,
                generated_tokens=0,
                trained_qa_heads=8,
                frozen_transfer_heads=3,
                fitted_heads_reference=refs["fitted_heads_reference"],
                source_seal_reference=work["source_references"]["public_seal"],
            )
        ],
        methodology="CPU synthesis from authenticated Exp9823 features and Exp9817 public seals. Eight TRAIN450 heads reuse Exp9812 ridge binary L-BFGS-B, cubic spline joint TSL and additive sparse variational GP adaptations. CAL150 temperatures [.5,1,2,4], ascending ties. Three complete source heads and policies remain unchanged. Accept p<=.1, reject p>=.9, otherwise abstain. Seal three CAL-only risk comparisons on the exact101-grid; CP single-cut is descriptive only. SCoRE risk-adjusted e-values are distinct from the added PAC betting mixture. CAL reuse prevents independent target certificates. TECP/EPR/HalluField are non-interfering admitted-feature proxies. Exactly600 authorized labels are derived by the sealed Exp9817 polarity rule; the evaluator vault is never opened or hashed and TEST labels are never derived. SHA256 checks authenticate the label reference via the authority, not vault bytes. No TEST efficacy or superiority claim.",
    )


def replay(path: Path) -> Json:
    """Cold-refit target heads and verify all sealed bytes, source bindings and reported claims."""
    try:
        value = json.loads(path.read_bytes())
        checksum = value.pop("reproducibility_checksum")
        require(checksum == canonical_hash(value), "artifact_checksum_drift")
        require(value["code_references"] == [ref(ROOT / p) for p in [*OWNED, TEST]], "code_drift")
        work = source(Path(value["root"]))
        data = fit(work)
        require(value["source_references"] == work["source_references"], "source_reference_drift")
        heads = read(value["fitted_heads_reference"])
        require(all(heads[k] == v for k, v in data["heads"].items()), "head_drift")
        full, test = (
            read(value["full_prediction_reference"]),
            read(value["test_prediction_reference"]),
        )
        require(
            full["rows"] == data["predictions"]
            and test["rows"] == data["predictions"][600:]
            and full["fitted_heads_reference"]
            == test["fitted_heads_reference"]
            == value["fitted_heads_reference"],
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
        seal_value = read(value["prediction_seal_reference"])
        require(
            all(seal_value[k] == v for k, v in refs.items())
            and seal_value["payload_sha256"] == canonical_hash(refs)
            and seal_value["full_item_count"] == 900
            and seal_value["test_item_count"] == 300
            and seal_value["predictions_per_item"] == 11
            and seal_value["test300_label_access_count"] == 0
            and seal_value["evaluator_vault_opened"] is False
            and seal_value["label_access_item_ids"] == work["label_access_item_ids"]
            and seal_value["source_references"] == work["source_references"]
            and seal_value["evaluator_labels_reference"] == work["evaluator_labels_reference"],
            "seal_drift",
        )
        refs["prediction_seal_reference"] = value["prediction_seal_reference"]
        expected = build(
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
            all(value.get(k) == v for k, v in expected.items() if k != "runner_identity"),
            "aggregate_or_methodology_drift",
        )
        timings = list(value["phase_timings_s"].values())
        require(timings == sorted(timings), "phase_order_drift")
        return dict(passed=True)
    except (OSError, ValueError, KeyError, TypeError) as error:
        return dict(passed=False, error=str(error))


def main(argv: list[str] | None = None) -> int:
    """Publish only after owned gates; run older tests once as bounded non-blocking health."""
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
    progress("authentication_after fit_before")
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

    py = str(ROOT / ".venv/bin/python")
    for stage in ["preflight", "qualified"]:
        progress(stage + "_candidate_before")
        candidate_write(candidate)
        for name, arguments in [
            ("cold_replay", [py, str(ROOT / CLI), "--verify", str(candidate)]),
            ("verifier_check", [py, "scripts/adversarial_verify.py", "--json", str(candidate)]),
            (
                "row_lint",
                [py, "scripts/verdict_row_consistency_lint.py", "--strict", str(candidate)],
            ),
        ]:
            receipt = command(name, arguments, raw / "checks" / stage, 300.0)
            checks[:] = [r for r in checks if r["name"] != name]
            checks.append(verifier_check(receipt) if name == "verifier_check" else receipt)
    phases["04_gating_complete"] = time.monotonic() - began
    progress("gating_after historical_health_before")
    health = health_run(raw / "health")
    phases["05_health_complete"] = time.monotonic() - began
    progress("historical_health_after publication_before")
    candidate_write(args.output)
    for name, arguments in [
        ("verifier_check", [py, "scripts/adversarial_verify.py", "--json", str(args.output)]),
        ("row_lint", [py, "scripts/verdict_row_consistency_lint.py", "--strict", str(args.output)]),
    ]:
        receipt = command(name, arguments, raw / "checks" / "published", 300.0)
        checks[:] = [r for r in checks if r["name"] != name]
        checks.append(verifier_check(receipt) if name == "verifier_check" else receipt)
    phases["06_publication_validated"] = time.monotonic() - began
    candidate_write(args.output)
    progress("publication_after " + str(ready(data, checks, coverage)))
    return int(not ready(data, checks, coverage))
