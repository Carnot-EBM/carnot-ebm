"""REQ-REPORT-9757: open authenticated prospective predictions once, without models.

Whole-question bootstrap samples preserve sibling dependence. Final online
snapshots are fixed endpoints; descriptive shadows cannot change primary gates.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import time
from typing import Any

from coverage import Coverage
import numpy as np
from scipy.stats import rankdata

from carnot.reporting.current_work_receipt import (
    atomic_json,
    build_current_work_receipt,
    canonical_hash,
    sha256_file,
)
from carnot.reporting.ragtruth_cohort_runner_v824 import command

Json = dict[str, Any]
ROOT = Path(__file__).resolve().parents[3]
NAME = "experiment_9757_v824_prospective_decision_audit"
CLI = f"scripts/experiments/{NAME}.py"
TEST = "tests/python/test_prospective_audit_v824_9757.py"
SPEC = "openspec/capabilities/research-reporting-v824-9757/spec.md"
OWNED = ["python/carnot/reporting/prospective_audit_v824.py", CLI]
POLICY, SEED, DRAWS = "current_milestone_only_v1", 8249757, 10000
TASKS = ["QA", "Data2txt", "Summary"]
STATIC = [
    "raw_energy",
    "probability_length",
    "raw_energy_donor",
    "combined",
    "combined_donor",
    "prevalence",
    "kan_tsl_energy",
]
LOW = ["adaptive_raw_energy", "energy_scale_bias"]
BASE = [
    "frozen_spline",
    "adaptive_spline",
    "bias_only_spline",
    "adaptive_linear",
    "donor_label_spline",
    "temperature_only_spline",
]
LEARNING = LOW + ["frozen_raw_energy", "donor_raw_energy"] + BASE
PINS = {
    "results/experiment_9750_v824_ragtruth_cohort_authority.json": "sha256:5b9a8c5319d5c38c70c1cce6e12dfd7ae1245e052f835bb158502d76465f55c0",
    "results/experiment_9754_v824_ragtruth_admission.json": "sha256:464b75c7742333a94811452410a9a90c803a2a5476f57557982a8a649cf83593",
    "results/experiment_9755_v824_prospective_static_energy.json": "sha256:89c07cce2e399e42669f09492464fbe51336f28d6994147c40a55a7eda9755d8",
    "results/experiment_9756_v824_lowdim_delayed_learning.json": "sha256:2ec5d528444d2458793bcbcb7f1150b6d808aa8d5492a9e8ffc25a8aca520c41",
}
REQUIRED = {
    "owned_tests",
    "ruff",
    "format",
    "mypy",
    "spec_coverage",
    "zero_preexisting_importers",
    "owned_statement_coverage",
    "adversarial",
    "row_lint",
    "seal_authentication",
    "row_consistency",
}


def progress(phase: str) -> None:
    """Flush every audit phase so the operator sees ongoing work."""
    print("[exp9757] " + phase, flush=True)


def require(condition: bool, message: str) -> None:
    """Refuse invalid evidence rather than manufacturing a partial statistic."""
    if not condition:
        raise ValueError(message)


def reference(path: Path) -> Json:
    """Bind each evidence location to its exact persisted bytes."""
    return dict(path=str(path), sha256=sha256_file(path))


def read(ref: Json) -> Json:
    """Authenticate the same bytes that are decoded, avoiding a second read."""
    import hashlib

    data = Path(ref["path"]).read_bytes()
    require("sha256:" + hashlib.sha256(data).hexdigest() == ref["sha256"], "reference_hash")
    value: Json = json.loads(data)
    return value


def authenticate(root: Path) -> Json:
    """Verify producer, static, stream and retention seals before any evaluator IO."""
    progress("authentication_before")
    sources = [dict(path=str(root / p), sha256=h) for p, h in PINS.items()]
    cohort, admission, static, learning = [read(r) for r in sources]
    sealed = []
    for producer, key, seal in [
        (static, "static_prediction_reference", "prediction_seal"),
        (learning, "online_prediction_reference", "online_prediction_seal"),
        (learning, "retention_prediction_reference", "retention_prediction_seal"),
    ]:
        require(producer[key]["sha256"] == producer[seal], "prediction_seal_mismatch")
        sealed.append(read(producer[key]))
        sources.append(producer[key])
    heads = read(static["fitted_heads_reference"])
    require(
        sealed[0]["fitted_heads_sha256"] == static["fitted_heads_reference"]["sha256"], "head_seal"
    )
    require(static["primary_arm"] == heads["primary_arm"] == "raw_energy", "primary_seal")
    require(
        static["test_label_access_count"] == learning["test_label_access_count"] == 0,
        "prior_label_exposure",
    )
    roster = read(cohort["public_roster_reference"])
    test = sorted(
        [r for r in roster["rows"] if r["static_role"] == "TEST100"],
        key=lambda r: (r["qid"], r["sibling"]),
    )
    require(
        len(test) == 300
        and len({r["unit_id"] for r in test}) == 300
        and len({r["qid"] for r in test}) == 100,
        "TEST100_support",
    )
    sources.extend(
        [
            static["fitted_heads_reference"],
            cohort["public_roster_reference"],
            cohort["evaluator_label_reference"],
        ]
    )
    progress("authentication_after labels_still_closed")
    return dict(
        cohort=cohort,
        admission=admission,
        learning=learning,
        static_rows=sealed[0]["rows"],
        online_rows=sealed[1]["rows"],
        retention_rows=sealed[2]["rows"],
        test_rows=test,
        sources=sources,
        seals_authenticated=True,
        labels_opened=False,
        label_reference=cohort["evaluator_label_reference"],
        opening_marker=str(root / "results/raw" / NAME / "one_shot_opening.json"),
    )


def open_labels(work: Json) -> Json:
    """Open the evaluator once, only after every prediction seal passed."""
    require(work["seals_authenticated"] is True, "seal_authentication_required")
    require(not work["labels_opened"], "labels_already_opened")
    marker = Path(work["opening_marker"])
    require(not marker.exists(), "labels_already_opened_durable_receipt")
    marker.parent.mkdir(parents=True, exist_ok=True)
    with marker.open("x") as stream:
        json.dump(dict(sources=work["sources"], owner_pid=os.getpid()), stream)
        stream.flush()
        os.fsync(stream.fileno())
    work["labels_opened"] = True
    progress("one_shot_evaluator_open_before")
    labels = read(work["label_reference"])["labels"]
    result = {r["unit_id"]: labels[r["response_id"]] for r in work["test_rows"]}
    require(all(type(v) is int and v in (0, 1) for v in result.values()), "binary_label_support")
    atomic_json(
        marker.parent / "opened_test_labels.json",
        dict(labels=result, evaluator_reference=work["label_reference"]),
    )
    work["sources"].append(reference(marker.parent / "opened_test_labels.json"))
    progress("one_shot_evaluator_open_after")
    return result


def metrics(probabilities: Any, targets: Any) -> Json:
    """Report error ranking, exact forecast-level Murphy identity and frozen cuts."""
    p, y = [np.asarray(v, dtype=float).reshape(-1) for v in (probabilities, targets)]
    require(
        bool(len(p))
        and p.shape == y.shape
        and bool(np.isfinite([p, y]).all())
        and bool(((p >= 0) & (p <= 1)).all())
        and set(y) <= {0, 1},
        "invalid_metric_support",
    )
    _, inverse, count = np.unique(p, return_inverse=True, return_counts=True)
    means = np.bincount(inverse, weights=y) / count
    reliability = float(np.mean((p - means[inverse]) ** 2))
    resolution = float(np.mean((means[inverse] - y.mean()) ** 2))
    uncertainty = float(y.mean() * (1 - y.mean()))
    brier = float(np.mean((p - y) ** 2))
    n1, n0 = int(y.sum()), int(len(y) - y.sum())
    accepted = p <= 0.1
    half = np.argsort(p, kind="stable")[: len(p) // 2]
    return dict(
        brier=brier,
        reliability=reliability,
        resolution=resolution,
        uncertainty=uncertainty,
        murphy_residual=reliability - resolution + uncertainty - brier,
        murphy_grouping="exact_unique_forecast_values",
        forecast_groups=len(count),
        auroc=float((rankdata(p)[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))
        if n1 and n0
        else None,
        half_coverage_error=float(y[half].mean()) if len(half) else None,
        accepted_error=float(y[accepted].mean()) if accepted.any() else None,
        accepted_count=int(accepted.sum()),
        acceptance_rate=float(accepted.mean()),
        answer_count=len(y),
        error_count=n1,
    )


def bootstrap(treatment: Any, control: Any, targets: Any, *, draws: int = 10000) -> Json:
    """Resample whole qids together and rerank each sampled half panel."""
    t, c, y = [np.asarray(v, dtype=float) for v in (treatment, control, targets)]
    require(t.shape == c.shape == y.shape and y.ndim == 2 and y.shape[1] == 3, "bootstrap_support")
    ids = np.random.default_rng(SEED).integers(len(y), size=(draws, len(y)))
    values: Json = {k: [] for k in ("brier", "auroc", "half_coverage_error", "accepted_error")}
    for start in range(0, draws, 250):
        ix = ids[start : start + 250]
        yy = y[ix].reshape(len(ix), -1)
        pair = []
        for p in (c, t):
            pp = p[ix].reshape(len(ix), -1)
            n1, n0 = yy.sum(1), (1 - yy).sum(1)
            acc = pp <= 0.1
            pair.append(
                dict(
                    brier=((pp - yy) ** 2).mean(1),
                    auroc=np.divide(
                        (rankdata(pp, axis=1) * yy).sum(1) - n1 * (n1 + 1) / 2,
                        n1 * n0,
                        out=np.full(len(ix), np.nan),
                        where=n1 * n0 != 0,
                    ),
                    half_coverage_error=np.take_along_axis(
                        yy, np.argsort(pp, axis=1, kind="stable")[:, : pp.shape[1] // 2], axis=1
                    ).mean(1),
                    accepted_error=np.divide(
                        (yy * acc).sum(1),
                        acc.sum(1),
                        out=np.full(len(ix), np.nan),
                        where=acc.sum(1) != 0,
                    ),
                )
            )
        for key in values:
            values[key].extend(
                (
                    (pair[1][key] - pair[0][key])
                    if key == "auroc"
                    else (pair[0][key] - pair[1][key])
                ).tolist()
            )
        if start % 2500 == 0:
            progress(f"paired_bootstrap draws={min(start + 250, draws)}/{draws}")
    tm, cm = metrics(t, y), metrics(c, y)
    out: Json = dict(
        draws=draws,
        seed=SEED,
        tail=0.025,
        sampling_unit="qid_all3_siblings",
        direction="positive favors treatment",
    )
    for key, vv in values.items():
        v = np.asarray(vv)
        valid = bool(np.isfinite(v).all())
        point = (
            None
            if tm[key] is None or cm[key] is None
            else (tm[key] - cm[key] if key == "auroc" else cm[key] - tm[key])
        )
        out[key] = dict(
            mean=point,
            lower=float(np.quantile(v, 0.025)) if valid else None,
            upper=float(np.quantile(v, 0.975)) if valid else None,
            invalid_draws=int((~np.isfinite(v)).sum()),
        )
    return out


def panel(rows: list[Json], arms: list[str], roster: list[Json], key: str) -> Json:
    """Require identical complete answer support before forming paired arrays."""
    wanted = {r["unit_id"]: r for r in roster}
    require(
        len(wanted) == len(roster)
        and all(sum(r["qid"] == q for r in roster) == 3 for q in {r["qid"] for r in roster}),
        "qid_support",
    )
    result = {}
    for arm in arms:
        rr = [r for r in rows if r["arm"] == arm]
        by_id = {r["unit_id"]: r for r in rr}
        require(
            len(rr) == len(by_id) == len(wanted) and set(by_id) == set(wanted), "arm_support:" + arm
        )
        require(
            all(
                by_id[u]["qid"] == r["qid"] and by_id[u]["sibling"] == r["sibling"]
                for u, r in wanted.items()
            ),
            "identity_support",
        )
        result[arm] = np.asarray([by_id[r["unit_id"]][key] for r in roster]).reshape(-1, 3)
    return result


def cal_guard(learning: Json, arm: str) -> Json:
    """Retain exact guard fractions and their producer's original acceptance rule."""
    rates = learning["guard_acceptance_rates"][arm]
    trace = [r for r in learning["guard_trace"] if r["arm"] == arm]
    if not trace:
        trace = [g for r in learning["block_rows"] if r["arm"] == arm for g in r["guard_checks"]]
    attempted = sum(r["attempted"] for r in rates)
    accepted = sum(r["accepted"] for r in rates)
    accepted_guards = [g for g in trace if g["passed"]]
    logloss_guard = bool(trace and "candidate_loss" in trace[0])
    valid = all(
        g["candidate_loss"] <= g["before_loss"]
        if logloss_guard
        else g["brier_increase"] <= 0.005 and g["error_increase"] <= 0
        for g in accepted_guards
    )
    endpoint_valid = trace[-1]["after_loss"] <= trace[0]["before_loss"] if logloss_guard else valid
    return dict(
        accepted=accepted,
        attempted=attempted,
        rate=accepted / attempted if attempted else None,
        by_block=rates,
        accepted_cal_nonincrease=valid,
        guard_kind="current_cal_logloss" if logloss_guard else "original_initial_brier_error",
        initial_cal_logloss=trace[0]["before_loss"] if logloss_guard else None,
        final_cal_logloss=trace[-1]["after_loss"] if logloss_guard else None,
        passed=bool(
            attempted == 50
            and accepted > 0
            and len(accepted_guards) == accepted
            and valid
            and endpoint_valid
        ),
    )


def audit(work: Json, labels: Json) -> Json:
    """Reduce frozen static and final online panels; retain every descriptive slice."""
    roster = work["test_rows"]
    yy = np.asarray([labels[r["unit_id"]] for r in roster]).reshape(-1, 3)
    arrays = panel(work["static_rows"], STATIC, roster, "probability")
    absolute = {arm: metrics(p, yy) for arm, p in arrays.items()}
    bounds = [
        dict(
            treatment="raw_energy",
            control=arm,
            primary=arm != "kan_tsl_energy",
            **bootstrap(arrays["raw_energy"], arrays[arm], yy, draws=DRAWS),
        )
        for arm in ["probability_length", "raw_energy_donor", "kan_tsl_energy"]
    ]
    risk = absolute["raw_energy"]["accepted_error"]
    signal = all(
        b["brier"]["lower"] > 0
        and risk is not None
        and absolute[b["control"]]["accepted_error"] is not None
        and risk <= absolute[b["control"]]["accepted_error"]
        for b in bounds[:2]
    )
    slices = {}
    for task in TASKS:
        indices = [i for i, r in enumerate(roster) if r["task_type"] == task]
        slices[task] = dict(
            question_count=len(indices) // 3,
            answer_count=len(indices),
            descriptive_only=True,
            arms={
                arm: metrics(p.reshape(-1)[indices], yy.reshape(-1)[indices])
                for arm, p in arrays.items()
            },
        )
    snapshots: list[Json] = []
    final: Json = {}
    for block in range(10):
        pp = panel(
            [r for r in work["retention_rows"] if r["block"] == block], LEARNING, roster, "p_error"
        )
        snapshots.append(
            dict(
                block=block,
                arms={arm: metrics(p, yy) for arm, p in pp.items()},
                descriptive_only=block != 9,
            )
        )
        final = pp
        progress(f"retention_snapshot={block + 1}/10")
    guards = {arm: cal_guard(work["learning"], arm) for arm in LEARNING}
    learning_bounds = []
    for arm in LOW + BASE:
        controls = (
            ["frozen_raw_energy", "donor_raw_energy"]
            if arm in LOW
            else ["frozen_spline", "donor_label_spline"]
        )
        for control in controls:
            learning_bounds.append(
                dict(
                    treatment=arm,
                    control=control,
                    endpoint_block=9,
                    **bootstrap(final[arm], final[control], yy, draws=DRAWS),
                )
            )
    successes = {
        arm: guards[arm]["passed"]
        and all(b["brier"]["lower"] > 0 for b in learning_bounds if b["treatment"] == arm)
        for arm in LOW + BASE
    }
    answers = []
    for i, r in enumerate(roster):
        answers.append(
            dict(
                unit_id=r["unit_id"],
                qid=r["qid"],
                sibling=r["sibling"],
                task_type=r["task_type"],
                y=labels[r["unit_id"]],
                static_probabilities={arm: float(p.reshape(-1)[i]) for arm, p in arrays.items()},
                learning_probabilities={arm: float(p.reshape(-1)[i]) for arm, p in final.items()},
            )
        )
    qids = sorted({r["qid"] for r in roster})
    units = []
    for qid in qids:
        rr = [r for r in answers if r["qid"] == qid]
        units.append(
            dict(
                qid=qid,
                task_type=rr[0]["task_type"],
                answer_count=3,
                static_brier={
                    arm: float(
                        np.mean([(r["static_probabilities"][arm] - r["y"]) ** 2 for r in rr])
                    )
                    for arm in STATIC
                },
                learning_brier={
                    arm: float(
                        np.mean([(r["learning_probabilities"][arm] - r["y"]) ** 2 for r in rr])
                    )
                    for arm in LEARNING
                },
            )
        )
    consistent = all(
        np.isclose(
            np.mean([r["static_brier"][arm] for r in units]),
            absolute[arm]["brier"],
            atol=1e-14,
            rtol=0,
        )
        for arm in STATIC
    )
    consistent = consistent and all(
        np.isclose(
            np.mean([r["learning_brier"][arm] for r in units]),
            snapshots[-1]["arms"][arm]["brier"],
            atol=1e-14,
            rtol=0,
        )
        for arm in LEARNING
    )
    require(consistent, "row_aggregate_drift")
    ids = [
        "2609.30811",
        "2602.20151",
        "2512.09850",
        "2603.24704",
        "2604.17984",
        "2605.20515",
        "2605.20270",
        "2602.13110",
    ]
    inherited = {r["paper_arxiv"]: r for r in work["learning"]["shadow_summary"]["tracks"]}
    shadow = dict(
        non_interfering=True,
        descriptive_only=True,
        formal_coverage_claim=False,
        methodology="Producer heuristic shadows retained verbatim; post-opening TEST task risks are descriptive only and cannot change updates, predictions or primary decisions.",
        tracks=[
            dict(
                paper_arxiv=i,
                source_url="https://arxiv.org/abs/" + i,
                producer_proxy=inherited.get(i, {}),
                affects_gate=False,
            )
            for i in ids
        ],
        test_threshold_slices={
            str(cut): dict(
                accepted_count=int((arrays["raw_energy"] <= cut).sum()),
                error_count=int(yy[arrays["raw_energy"] <= cut].sum()),
            )
            for cut in [0.1, 0.3, 0.5, 0.7, 0.9]
        },
    )
    leads = [
        ("2602.18671", "Spilled Energy", "ICLR 2026"),
        ("2606.08158", "CCHD", None),
        ("2605.03971", "LaaB", "ACL 2026"),
        ("2604.15945", "RAGognizer", None),
        ("2507.07731", "Energy-Guided Decoding", None),
    ]
    return dict(
        static_bounds=bounds,
        static_metrics=absolute,
        learning_bounds=learning_bounds,
        task_type_slices=slices,
        brier_components=[dict(arm=arm, **m) for arm, m in absolute.items()],
        learning_snapshots=snapshots,
        cal50_update_acceptance=guards,
        learning_endpoint="fixed block 9 TEST100 retention; no snapshot selection",
        learning_scope="Six Exp9132 legacy baselines include the eight-parameter adaptive_linear exception; no claim that every baseline uses 57 columns.",
        lowdim_learning_signal_score=int(any(successes[a] for a in LOW)),
        legacy_learning_signal_score=int(any(successes[a] for a in BASE)),
        prospective_energy_increment_score=int(signal),
        per_unit_rows=units,
        rows=units,
        answer_rows=answers,
        row_consistency_verified=bool(consistent),
        v824_audit_slices=shadow,
        deferred_reference_leads=[
            dict(
                arxiv=i,
                name=n,
                venue_supplied=v,
                status="deferred_unimplemented",
                bibliographic_status="operator_supplied_not_verified",
                affects_gate=False,
            )
            for i, n, v in leads
        ],
    )


def importers() -> list[str]:
    """Inventory existing consumers without importing either sealed producer module."""
    return sorted(
        str(p.relative_to(ROOT))
        for base in ("python", "tests", "scripts")
        for p in (ROOT / base).rglob("*.py")
        if str(p.relative_to(ROOT)) not in [*OWNED, TEST]
        and any(Path(f).stem in p.read_text(errors="replace") for f in OWNED)
    )


def qualify(raw: Path) -> tuple[list[Json], Json]:
    """Run all current code checks with complete owned statement tracing."""
    raw.mkdir(parents=True, exist_ok=True)
    cfg = raw / "coverage.ini"
    cfg.write_text(
        "[run]\ninclude =\n"
        + "".join("    " + str(ROOT / p) + "\n" for p in OWNED)
        + "[report]\nexclude_lines =\n"
    )
    existing = importers()
    tests = sorted({TEST, *(p for p in existing if p.startswith("tests/"))})
    py = str(Path(sys_executable()))
    commands = [
        (
            "owned_tests",
            [
                "env",
                "COVERAGE_FILE=" + str(raw / ".coverage"),
                py,
                "-m",
                "coverage",
                "run",
                "--rcfile=" + str(cfg),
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
        ("spec_coverage", [py, "scripts/check_spec_coverage.py", *tests]),
    ]
    checks = [command(name, argv, raw / "logs", 180) for name, argv in commands]
    checks.append(dict(name="zero_preexisting_importers", passed=not existing, observed=existing))
    cov = Coverage(data_file=str(raw / ".coverage"), config_file=str(cfg))
    cov.load()
    files: list[Json] = []
    for path in OWNED:
        _, statements, excluded, missing, _ = cov.analysis2(str(ROOT / path))
        files.append(
            dict(path=path, statements=len(statements), missing=missing, excluded=excluded)
        )
    total, missing_count = (
        sum(f["statements"] for f in files),
        sum(len(f["missing"]) for f in files),
    )
    coverage = dict(
        percent_covered=100.0 * (total - missing_count) / total if total else 0.0,
        excluded=sum(len(f["excluded"]) for f in files),
        per_file=files,
        data_reference=reference(raw / ".coverage"),
    )
    checks.append(
        dict(
            name="owned_statement_coverage",
            passed=bool(total) and missing_count == 0 and coverage["excluded"] == 0,
            observed=coverage,
        )
    )
    return checks, coverage


def sys_executable() -> str:
    """Use the invocation's interpreter for fixture and production child checks."""
    import sys

    return sys.executable


def ready(checks: list[Json], coverage: Json) -> bool:
    """Only executed, passing current checks determine readiness, never health."""
    return bool(
        REQUIRED <= {c["name"] for c in checks}
        and all(c["passed"] for c in checks)
        and coverage.get("percent_covered") == 100.0
        and coverage.get("excluded") == 0
        and coverage.get("per_file")
        and all(
            f["statements"] and not f["missing"] and not f["excluded"] for f in coverage["per_file"]
        )
    )


def build(
    work: Json,
    audit_result: Json,
    checks: list[Json],
    coverage: Json,
    health: Json,
    raw: Path,
    started: int,
    timings: Json,
    date: str,
) -> Json:
    """Bind scores to current checks and preserve a scientific null as a null."""
    checked = ready(checks, coverage)
    complete = checked and work["seals_authenticated"] and audit_result["row_consistency_verified"]
    scientific = audit_result["prospective_energy_increment_score"]
    verdict = "positive" if complete and scientific else "null" if complete else "blocked"
    atomic_json(raw / "answer_rows.json", dict(rows=audit_result["answer_rows"]))
    receipt = build_current_work_receipt(
        run_id=raw.name,
        owner_pid=os.getpid(),
        events=[],
        inference_substrate="cpu_deterministic_audit_v824",
        inference_substrate_class="no_model_load",
        inference_substrate_details=dict(operation="authenticated_paired_qid_bootstrap_no_forward"),
        execution_venue="host",
        started_monotonic_ns=started,
        ended_monotonic_ns=time.monotonic_ns(),
    )
    result = {k: v for k, v in audit_result.items() if k != "answer_rows"}
    for key in (
        "prospective_energy_increment_score",
        "lowdim_learning_signal_score",
        "legacy_learning_signal_score",
    ):
        result[key] = int(complete) * result[key]
    result.update(
        experiment_id=9757,
        milestone="2026.12.824",
        task_id="exp9757-prospective-decision-audit",
        run_date=date,
        task_classification="synthesis_only",
        random_seed=SEED,
        gate_policy=POLICY,
        MODEL_SPECS=[],
        inference_substrate="cpu_deterministic_audit_v824",
        inference_substrate_class="no_model_load",
        generated_tokens=0,
        verifier_is_oracle=False,
        current_work_receipts=[receipt],
        duration_s=receipt["duration_s"],
        phase_timings_s=dict(timings),
        phase_timing_basis="monotonic elapsed seconds from invocation start",
        honest_verdict=f"complete_{verdict}_v824_decision_audit",
        verdict_class=verdict,
        audit_complete_score=int(complete),
        independent_generalization_score=int(
            complete
            and scientific
            and work["cohort"]["independent_cohort_verified"]
            and work["admission"]["independent_cohort_verified"]
        ),
        independent_cohort_verified=work["cohort"]["independent_cohort_verified"],
        seals_authenticated=work["seals_authenticated"],
        evaluator_open_count=int(work["labels_opened"]),
        health_run=health,
        gate_check_summary=checks,
        owned_statement_coverage=coverage,
        source_references=work["sources"],
        answer_rows_reference=reference(raw / "answer_rows.json"),
        code_references=[reference(ROOT / p) for p in [*OWNED, TEST, SPEC] if (ROOT / p).exists()],
        preconditions_checked=[
            dict(resource="static_stream_retention_seals", available=work["seals_authenticated"])
        ],
        methodology="One-shot frozen TEST100 evaluator opening after exact-byte producer and prediction authentication. Seven static arms; paired all3-sibling qid bootstrap with 10000 draws and .025/.975 percentile bounds. Final online block nine fixed before opening; no TEST tuning or retraining. Exact unique-forecast Murphy decomposition may have singleton groups and is descriptive rather than an out-of-sample calibration estimate. Shadow proxies and operator-supplied deferred leads cannot affect gates.",
        sample_size_budget=dict(
            intended=100, completed=100, effective_independent_groups=100, answer_count=300
        ),
        claim_scope="Independent human-labeled multi-task TEST100; no live-model or generated-token claim; positive primary requires both pre-registered controls and nonincreased defined accepted risk.",
    )
    return result


def publish(path: Path, value: Json) -> None:
    """Atomically expose finite, size-bounded bytes without replacing any prior file."""
    require(not path.exists(), "existing_output_refuses_second_open")
    value["reproducibility_checksum"] = canonical_hash(
        {k: v for k, v in value.items() if k != "reproducibility_checksum"}
    )
    require(len(json.dumps(value, allow_nan=False, indent=2).encode()) < 10_000_000, "primary_size")
    atomic_json(path, value)


def main(argv: list[str] | None = None) -> int:
    """Run current gates, bounded historical health and checked atomic publication."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--date", choices=["20261203"], default="20261203")
    args = parser.parse_args(argv)
    output = ROOT / "results" / (NAME + ".json")
    require(not output.exists(), "existing_output_refuses_second_open")
    started = time.monotonic_ns()
    raw = ROOT / "results/raw" / NAME / str(time.time_ns())
    raw.mkdir(parents=True)
    timings: Json = {}
    progress("current_gates_before evaluator_closed")
    checks, cov = qualify(raw / "checks")
    timings["01_owned_gates_complete"] = (time.monotonic_ns() - started) / 1e9
    owned_required = REQUIRED - {
        "adversarial",
        "row_lint",
        "seal_authentication",
        "row_consistency",
    }
    require(
        owned_required <= {c["name"] for c in checks} and all(c["passed"] for c in checks),
        "current_gates_failed_evaluator_closed",
    )
    work = authenticate(ROOT)
    checks.append(dict(name="seal_authentication", passed=work["seals_authenticated"]))
    timings["02_seals_authenticated"] = (time.monotonic_ns() - started) / 1e9
    result = audit(work, open_labels(work))
    checks.append(dict(name="row_consistency", passed=result["row_consistency_verified"]))
    timings["03_audit_complete"] = (time.monotonic_ns() - started) / 1e9
    health: Json = dict(
        ran=[], passed=[], failed=[], timeouts=[], wall_time_s=0.0, affects_gate=False
    )
    value = build(work, result, checks, cov, health, raw, started, timings, args.date)
    candidate = raw / (NAME + ".json")
    atomic_json(candidate, value)
    py = sys_executable()
    validations = [
        ("adversarial", [py, "scripts/adversarial_verify.py", str(candidate)]),
        ("row_lint", [py, "scripts/verdict_row_consistency_lint.py", "--strict", str(candidate)]),
    ]
    for name, cmd in validations:
        checks.append(command(name, cmd, raw / "checks/logs", 180))
    timings["04_artifact_checks_complete"] = (time.monotonic_ns() - started) / 1e9
    progress("health_before 180s_non_gating")
    run = command(
        "health_run", [str(ROOT / ".venv/bin/pytest"), "tests/python", "-q"], raw / "health", 180
    )
    health.update(
        ran=[run],
        passed=[run["name"]] if run["passed"] else [],
        failed=[] if run["passed"] else [run],
        timeouts=[run["name"]] if run["timed_out"] else [],
        wall_time_s=run["wall_time_s"],
    )
    timings["05_health_complete"] = (time.monotonic_ns() - started) / 1e9
    progress("health_after publication_before")
    value = build(work, result, checks, cov, health, raw, started, timings, args.date)
    atomic_json(candidate, value)
    final_checks = [command(name, cmd, raw / "final_validation", 180) for name, cmd in validations]
    require(all(c["passed"] for c in final_checks), "final_artifact_validation_failed")
    atomic_json(raw / "final_validation_receipts.json", dict(checks=final_checks))
    publish(output, value)
    progress("publication_after verdict=" + value["verdict_class"])
    return 0 if value["audit_complete_score"] else 1
