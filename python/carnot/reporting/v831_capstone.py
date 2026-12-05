"""Reconcile V831 from bytes on disk so administrative success cannot imply science."""

import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import platform
import signal
import subprocess
import sys
import time
from typing import Any

from coverage import Coverage

from carnot.testing.code_importers import code_importers

Json = dict[str, Any]
ROOT = Path(__file__).resolve().parents[3]
NAME = "experiment_9847_v831_capstone"
CLI = f"scripts/experiments/{NAME}.py"
TEST = "tests/python/test_v831_capstone_9847.py"
CONFIG = "openspec/change-proposals/v831-capstone-inputs.json"
OWNED = ["python/carnot/reporting/v831_capstone.py", CLI]
POLICY, MAX_BYTES = "current_milestone_only_v1", 10_485_760
REQUIRED = (
    "owned_tests",
    "zero_preexisting_importers",
    "ruff",
    "format",
    "mypy",
    "spec_coverage",
    "owned_coverage",
    "cold_replay",
    "adversarial",
    "strict_rows",
)
BRANCHES = {
    "fever_science_outcome": 9840,
    "shifted_learning": 9839,
    "fever_cost": 9841,
    "fever_rust_parity": 9842,
    "prmbench_cohort_and_shards": 9843,
    "victris_v32": 9837,
}
PRMBENCH_COHORT_ASSETS = (
    "public_roster_reference",
    "seal_reference",
    "shard_a_reference",
    "shard_b_reference",
    "shard_c_reference",
)
PRMBENCH_SHARD_ASSETS = ("shard_feature_table_reference", "raw_pair_manifest_reference")
SUMMARY_FIELDS = {
    "fever_science_summary": (
        9840,
        [
            "independent_generalization_score",
            "prospective_energy_increment_score",
            "static_arm_metrics",
            "scientific_limitations",
            "paired_bootstrap_contrasts",
            "shifted_learning_signal_score",
            "static_bounds",
            "claim_scope",
            "safer_clopper_pearson_test300_summary",
            "scrc_test300_summary_2512_12844",
            "score_evalue_test300_summary",
            "cross_dataset_transfer_summary",
            "sanity_controls",
            "fever_audit_complete_score",
            "pure_cal150_fst_cp_test300_summary",
            "fst_cp_test300_summary",
            "pure_cal_fst_certified_alpha01_score",
            "online_arm_metrics",
            "online_bootstrap_contrasts",
        ],
    ),
    "shifted_learning_summary": (
        9839,
        [
            "fever_online_predictions_ready_score",
            "distribution_shift",
            "block_acceptance_summary",
            "stream_brier_by_arm",
            "comparable_blocks_2_through_15_brier",
            "e2e_020_recovery_passed",
            "test300_labels_accessed",
            "learning_bounds",
            "online_prediction_seal_reference",
            "claim_scope",
        ],
    ),
    "fever_cost_summary": (
        9841,
        [
            "service_cost_ready_score",
            "gpu_telemetry",
            "exact_expected_match_rate",
            "adaptation_cost_ready_score",
            "external_hardware_operation_map",
            "service_timing_summary",
            "external_hardware_leads",
            "measurement_reference",
            "cold_model_load_timings_s",
            "native_head_parity_rate",
            "native_decision_parity_rate",
            "adaptation_guard_overhead",
            "amdahl_ceiling_summary",
            "claim_scope",
        ],
    ),
    "fever_rust_parity_summary": (
        9842,
        [
            "fever_rust_parity_ready_score",
            "max_abs_prob_diff_all_heads",
            "all_rules_decision_agreement_rate",
            "parity_breakdown",
            "rust_unsafe_blocks_count",
            "cargo_test_passed",
            "cargo_clippy_passed",
            "max_abs_prob_diff_linear",
            "max_abs_prob_diff_kan_tsl",
            "decision_agreement_rate",
            "observed_speedup_ratio",
            "timing_scope",
            "sealed_test300_max_abs_diff",
            "claim_scope",
        ],
    ),
    "prmbench_cohort_and_shards_summary": (
        9843,
        [
            "prmbench_cohort_authority_ready_score",
            "preregistered_protocol",
            "item_count",
            "sample_size_budget",
            "claim_scope",
            "honest_verdict",
            "role_counts",
            "category_counts",
            "evaluator_labels_unopened",
            "roles_sealed_before_label_access",
        ],
    ),
    "victris_summary": (
        9837,
        [
            "victris_v32_ready_score",
            "laci_summary_2611_36016",
            "cop_summary_2512_07770",
            "retrospective_ocp_summary_2511_04275",
            "arena_sim_installed",
            "arena_strength_established",
            "heldout_matches_played",
            "archive_versions",
            "conformal_elo_summary",
            "external_1000ms_budget_passed",
            "safer_clopper_pearson_summary",
            "continual_calibration_replay_summary",
            "conformity_shift_guard_summary",
            "claim_scope",
        ],
    ),
}


def progress(phase: str) -> None:
    """Flush progress so supervised work is visible even while child logs are redirected."""
    print(f"[exp9847] phase={phase}", flush=True)


def digest(path: Path) -> str:
    """Hash in bounded buffers so historical tables need not fit in memory."""
    with path.open("rb") as stream:
        return "sha256:" + hashlib.file_digest(stream, "sha256").hexdigest()


def ref(path: Path) -> Json:
    """Keep an exact byte receipt rather than relying on mutable filenames."""
    return dict(path=str(path.absolute()), sha256=digest(path))


def resolve(reference: Json) -> Path:
    """A future preserved path is acceptable only when its bytes match the original."""
    config_path = ROOT / CONFIG
    archives = (
        json.loads(config_path.read_bytes()).get("preserved_paths", {})
        if config_path.is_file()
        else {}
    )
    discovered = []
    if reference["path"] in (
        str(ROOT / "research-roadmap.yaml"),
        str(ROOT / "openspec/change-proposals/research-roadmap-vNEXT.md"),
    ):
        pattern = (
            "research-roadmap-v*-queue-preserved-*.yaml"
            if reference["path"].endswith(".yaml")
            else "research-roadmap-v*-preserved-*.md"
        )
        discovered = sorted((ROOT / "openspec/change-proposals").glob(pattern))
    for name in [
        reference["path"],
        *reference.get("relocations", []),
        *archives.get(reference["path"], []),
        *discovered,
    ]:
        path = Path(name)
        if path.is_file() and digest(path) == reference["sha256"]:
            return path
    raise ValueError("input_drift: " + str(reference["path"]))


def read(reference: Json) -> Any:
    """Authenticate before decoding so changed historical inputs cannot silently enter claims."""
    return json.loads(resolve(reference).read_bytes())


def atomic_json(path: Path, value: Any) -> None:
    """Replace only complete JSON; interrupted writes leave the previous artifact intact."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + f".{os.getpid()}.tmp")
    with temporary.open("w") as stream:
        for chunk in json.JSONEncoder(indent=2, sort_keys=True, allow_nan=False).iterencode(value):
            stream.write(chunk)
        stream.write("\n")
        stream.flush()
        os.fsync(stream.fileno())
    temporary.replace(path)


def checksum(value: Json) -> str:
    """Exclude the checksum itself to make claim comparison deterministic."""
    payload = {k: v for k, v in value.items() if k != "reproducibility_checksum"}
    return (
        "sha256:"
        + hashlib.sha256(
            json.dumps(payload, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
        ).hexdigest()
    )


def table(raw: Path, name: str, value: Any) -> Json:
    """Move bulky evidence out of the primary while preserving its exact digest."""
    path = raw / (name + ".json")
    atomic_json(path, value)
    return ref(path)


def compact(raw: Path, name: str, value: Json) -> Json:
    """Keep small summaries readable and move larger measurements to hashed sidecars."""
    return table(raw, name, value) if len(json.dumps(value)) > 8192 else value


def inspect(config_path: Path, raw: Path) -> Json:
    """Read twelve producer slots and retain historical data without importing producer code."""
    progress("authority_before")
    config_reference = ref(config_path)
    config = read(config_reference)
    tasks = config["tasks"]
    read(config["contract"])
    history = config["history"]
    if (
        config["gate_policy"] != POLICY
        or config["milestone"] != "2026.12.831"
        or config["seed"] != 831847
        or [t["experiment_id"] for t in tasks] != list(range(9835, 9848))
        or [h["generation"] for h in history] != list(range(789, 831))
    ):
        raise ValueError("contract_drift")
    prior = read(config["prior"])
    sources = [
        config_reference,
        config["prior"],
        config["contract"],
        *config.get("retained_manifests", []),
        config["historical_module"],
        *config["contracts"].values(),
        *prior["compact_table_references"].values(),
    ]
    sources.extend(r for h in history for r in h["sources"].values())
    for index, reference in enumerate(sources):
        resolve(reference)
        if index % 20 == 0:
            progress(f"lineage_{index}_of_{len(sources)}")
    rows, values = [], {}
    for task in tasks[:-1]:
        if task["experiment_id"] in (9835, 9838, 9841, 9843):
            progress(f"phase_{(9835, 9838, 9841, 9843).index(task['experiment_id']) + 1}_before")
        number, reference = task["experiment_id"], task["reference"]
        progress(f"outcome_{number}")
        value = {}
        disposition = "missing"
        if reference["sha256"] is None:
            if Path(reference["path"]).exists():
                raise ValueError("missing_input_appeared")
        else:
            value = read(reference)
            if value is None:
                value = dict(experiment_id=number, verdict_class="null")
            if (
                value.get("experiment_id", value.get("experiment")) != number
                or value.get("task_id", task["task_id"])
                != task.get("producer_task_id", task["task_id"])
                or value.get("milestone", "2026.12.831") != "2026.12.831"
            ):
                raise ValueError("outcome_identity")
            reported = value.get("verdict_class")
            gate_checks = value.get("gate_check_summary", [])
            blocked = (
                value.get("status") == "blocked"
                or str(value.get("honest_verdict", "")).startswith("blocked_")
                or value.get("flagged_adversarial") is True
                or (
                    isinstance(gate_checks, list)
                    and any(check.get("passed") is False for check in gate_checks)
                )
            )
            disposition = (
                "blocked"
                if blocked and reported != "disqualified"
                else "null"
                if str(value.get("honest_verdict", "")).startswith("complete_null_")
                else "disqualified"
                if str(value.get("honest_verdict", "")).startswith("complete_disqualified_")
                else {
                    "positive": "passed",
                    "null": "null",
                    "blocked": "blocked",
                    "partial": "disqualified",
                }.get(str(reported), "disqualified")
            )
            sources.append(reference)
            table(raw, f"upstream_{number}", value)
        values[number] = value
        rows.append(
            dict(
                experiment_id=number,
                task_id=task["task_id"],
                reference=reference,
                verdict_class=value.get("verdict_class"),
                honest_verdict=value.get("honest_verdict"),
                reported_task_id=value.get("task_id"),
                disposition=disposition,
                readiness={k: v for k, v in value.items() if k.endswith("_score")},
                gate_policy=POLICY,
                scientific_success_inferred=False,
            )
        )
    progress("phase_4_upstream_after")
    asset_references = []
    fever_ready = True
    for number in range(9843, 9847):
        source = values[number]
        keys = PRMBENCH_COHORT_ASSETS if number == 9843 else PRMBENCH_SHARD_ASSETS
        score = (
            "prmbench_cohort_authority_ready_score"
            if number == 9843
            else f"prmbench_logits_{'abc'[number - 9844]}_ready_score"
        )
        fever_ready = fever_ready and (
            rows[number - 9835]["disposition"] == "passed"
            and type(source.get(score)) is int
            and source[score] == 1
            and all(key in source for key in keys)
        )
        for key in keys:
            if key in source:
                resolve(source[key])
                asset_references.append(source[key])
    sources.extend(asset_references)
    summaries = {}
    for name, (number, fields) in SUMMARY_FIELDS.items():
        source = values[number]
        summaries[name] = dict(
            source_experiment=number,
            disposition=rows[number - 9835]["disposition"],
            measurements=compact(raw, name, {k: source[k] for k in fields if k in source}),
            gate_policy=POLICY,
            current_measurement=False,
        )
    dialogue = summaries["prmbench_cohort_and_shards_summary"]
    dialogue["direct_retention_ready"] = fever_ready
    dialogue["zero_gpu_audit_ready"] = fever_ready
    dialogue["authenticated_assets"] = asset_references
    dialogue["source_experiments"] = [9843, 9844, 9845, 9846]
    dialogue["shards"] = [
        dict(
            source_experiment=number,
            disposition=rows[number - 9835]["disposition"],
            readiness=rows[number - 9835]["readiness"],
            measurements={
                k: values[number][k]
                for k in (
                    "item_count",
                    "forward_count",
                    "label_access_count",
                    "raw_pair_archive_count",
                    "spot_check_max_abs_logit_error",
                )
                if k in values[number]
            },
            current_measurement=False,
            scientific_success_inferred=False,
        )
        for number in (9844, 9845, 9846)
    ]
    sources.extend(ref(ROOT / name) for name in [*OWNED, TEST])
    summaries["fever_science_summary"]["prospective_static_and_transfer"] = compact(
        raw,
        "prospective_static_and_transfer",
        {
            key: values[9838][key]
            for key in (
                "primary_arm",
                "train_cal_diagnostics",
                "pure_cal150_fst_cp_summary",
                "fst_cp_cal150_summary",
                "pure_cal150_safer_summary",
                "pure_cal150_score_summary",
                "pure_cal150_oof_temperatures",
                "safer_clopper_pearson_cal150_summary",
                "score_evalue_cal150_summary",
                "scrc_cal150_certification_2512_12844",
                "prediction_seal_reference",
                "test300_labels_accessed",
            )
            if key in values[9838]
        },
    )
    sidecars = dict(
        lineage=table(raw, "lineage", history),
        preserved_v830_outcomes=table(raw, "preserved_v830_outcomes", prior["outcome_rows"]),
        sources=table(raw, "sources", sources),
    )
    table_names = {
        *summaries,
        "prospective_static_and_transfer",
        *(f"upstream_{n}" for n in values),
    }
    sidecars.update({p.stem: ref(p) for p in raw.glob("*.json") if p.stem in table_names})
    work = dict(
        config_reference=config_reference,
        raw=str(raw.absolute()),
        seed=config["seed"],
        outcomes=rows,
        summaries=summaries,
        sidecars=sidecars,
        preserved_v830_reference=config["prior"],
        historical_lineage_count=sum(len(h["sources"]) for h in history),
        continuation_conditions=config["continuation_conditions"],
        science_operands=dict(
            independent_generalization_score=values[9840].get("independent_generalization_score")
            if rows[5]["disposition"] == "passed"
            else None,
            service_cost_ready_score=values[9841].get("service_cost_ready_score")
            if rows[6]["disposition"] == "passed"
            else None,
        ),
    )
    work["work_reference"] = table(raw, "work", work)
    progress("authority_after")
    return work


def run(name: str, argv: list[str], logs: Path, *, deadline: float = 600) -> Json:
    """Keep child logs and terminate the whole process group on a safety timeout."""
    progress(name + "_before")
    logs.mkdir(parents=True, exist_ok=True)
    start, timed_out = time.monotonic(), False
    out, err = logs / (name + ".stdout"), logs / (name + ".stderr")
    with out.open("w") as stdout, err.open("w") as stderr:
        child = subprocess.Popen(
            argv, cwd=ROOT, stdout=stdout, stderr=stderr, start_new_session=True
        )
        while child.poll() is None:
            remaining = deadline - (time.monotonic() - start)
            if remaining <= 0:
                timed_out = True
                os.killpg(child.pid, signal.SIGKILL)
                child.wait()
                break
            try:
                child.wait(timeout=min(60, remaining))
            except subprocess.TimeoutExpired:
                progress(name + "_heartbeat")
    result = dict(
        name=name,
        argv=argv,
        exit_code=child.returncode,
        passed=child.returncode == 0 and not timed_out,
        timed_out=timed_out,
        wall_time_s=time.monotonic() - start,
        stdout_reference=ref(out),
        stderr_reference=ref(err),
    )
    progress(name + "_after")
    return result


def consumers(root: Path) -> list[str]:
    """Use syntax-aware discovery so artifact path strings do not invent consumers."""
    return code_importers(root, OWNED, TEST)


def coverage_result(raw: Path) -> Json:
    """Count executed statements in only the new module and CLI, with no exclusions."""
    tracer = Coverage(data_file=str(raw / ".coverage"), config_file=False)
    tracer.set_option("report:exclude_lines", [])
    tracer.load()
    files: list[Json] = []
    for name in OWNED:
        _, statements, excluded, missing, _ = tracer.analysis2(str(ROOT / name))
        files.append(
            dict(path=name, statements=len(statements), missing=missing, excluded=excluded)
        )
    count = sum(row["statements"] for row in files)
    return dict(
        percent=100 * (count - sum(len(r["missing"]) for r in files)) / max(1, count),
        complete=bool(
            count and all(r["statements"] and not r["missing"] and not r["excluded"] for r in files)
        ),
        files=files,
        data_reference=ref(raw / ".coverage"),
    )


def qualify(raw: Path) -> tuple[list[Json], Json]:
    """Run every current consumer before treating the older suite as repository health."""
    raw.mkdir(parents=True, exist_ok=True)
    found = consumers(ROOT)
    tests = [TEST, *[p for p in found if p.startswith("tests/")]]
    python = str(ROOT / ".venv/bin/python")
    config = raw / "coverage.ini"
    config.write_text(
        "[run]\ninclude =\n    "
        + "\n    ".join(str(ROOT / p) for p in OWNED)
        + "\n[report]\nexclude_lines =\n"
    )
    commands = [
        (
            "owned_tests",
            [
                "env",
                "-u",
                "COVERAGE_PROCESS_START",
                "-u",
                "COVERAGE_CORE",
                "-u",
                "PYTEST_ADDOPTS",
                "COVERAGE_FILE=" + str(raw / ".coverage"),
                python,
                "-m",
                "coverage",
                "run",
                "--rcfile=" + str(config),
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
        ("ruff", [python, "-m", "ruff", "check", *OWNED, *tests]),
        ("format", [python, "-m", "ruff", "format", "--check", *OWNED, *tests]),
        (
            "mypy",
            [
                python,
                "-m",
                "mypy",
                "--config-file=/dev/null",
                "--strict",
                "--ignore-missing-imports",
                "--follow-imports=silent",
                *OWNED,
            ],
        ),
        ("spec_coverage", [python, "scripts/check_spec_coverage.py", *tests]),
    ]
    checks = [run(name, argv, raw) for name, argv in commands]
    checks.insert(
        1,
        dict(
            name="zero_preexisting_importers",
            passed=not found,
            exit_code=int(bool(found)),
            timed_out=False,
            importers=found,
            preexisting_importer_count=len(found),
        ),
    )
    coverage = coverage_result(raw)
    checks.append(
        dict(
            name="owned_coverage",
            passed=coverage["complete"] and coverage["percent"] == 100.0,
            exit_code=int(not coverage["complete"]),
            timed_out=False,
        )
    )
    return checks, coverage


def phase_timings(boundaries: list[float]) -> Json:
    """Record ordered cumulative elapsed measurements without a performance assertion."""
    if (
        len(boundaries) != 6
        or not all(math.isfinite(v) for v in boundaries)
        or any(b < a for a, b in zip(boundaries, boundaries[1:]))
    ):
        raise ValueError("phase_boundaries")
    return dict(
        zip(
            ("authority_s", "gating_s", "replay_s", "health_s", "publication_s"),
            (b - boundaries[0] for b in boundaries[1:]),
            strict=True,
        )
    )


def guard(value: Json) -> None:
    """Reject an oversized primary before replacing a published result."""
    if len((json.dumps(value, indent=2, sort_keys=True) + "\n").encode()) >= MAX_BYTES:
        raise ValueError("primary_size")


def build(
    work: Json,
    checks: list[Json],
    coverage: Json,
    health: Json,
    publication: Json,
    date: str,
    duration: float,
    timings: Json,
    identity: Json,
) -> Json:
    """Administrative readiness depends on current checks, never on upstream wins or health."""
    covered = (
        coverage.get("complete") is True
        and coverage.get("percent") == 100.0
        and [r["path"] for r in coverage.get("files", [])] == OWNED
        and all(
            r["statements"] > 0 and not r["missing"] and not r["excluded"]
            for r in coverage["files"]
        )
    )
    passed = bool(
        covered
        and [r["name"] for r in checks] == list(REQUIRED)
        and all(
            r.get("passed") is True
            and (
                r.get("exit_code") == 0
                or (r["name"] == "adversarial" and r.get("verifier_validated") is True)
            )
            and not r.get("timed_out")
            and not r.get("not_run")
            for r in checks
        )
    )
    verdict = (
        "complete_positive_v831_reconciliation"
        if passed
        else "complete_disqualified_v831_reconciliation"
    )
    rows = [
        *work["outcomes"],
        dict(
            experiment_id=9847,
            task_id="exp9847-capstone",
            reference=None,
            verdict_class="positive" if passed else "disqualified",
            honest_verdict=verdict,
            disposition="passed" if passed else "disqualified",
            gate_policy=POLICY,
            readiness=dict(reconciliation_ready_score=int(passed)),
            scientific_success_inferred=False,
        ),
    ]
    operands = work["science_operands"]
    science = (
        passed
        and all(
            publication.get("gates", {}).get(f"G{i}", {}).get("pass") is True for i in range(1, 5)
        )
        and all(type(v) is int and v == 1 for v in operands.values())
        and len(operands) == 2
    )
    value = dict(
        experiment_id=9847,
        milestone="2026.12.831",
        task_id="exp9847-capstone",
        run_date=date,
        duration_s=duration,
        phase_timings_s=timings,
        phase_timing_basis="Cumulative monotonic seconds from runner entry; timing is measured and never gates readiness.",
        methodology="Authenticate twelve on-disk V831 outcomes and reconcile thirteen administrative slots including this capstone. Preserve V789-V830 receipts without importing historical producers. Recompute live G1-G4, retain every scientific null and block, and freeze V832 boundaries. No inference weights, model loads, forwards or generations.",
        runner_identity=identity,
        task_classification="synthesis_only",
        random_seed=work["seed"],
        MODEL_SPECS=[],
        target_model="not_applicable_no_model_load",
        inference_substrate="no_model_load_v831_capstone",
        inference_substrate_class="no_model_load",
        generated_tokens=0,
        verifier_is_oracle=False,
        gate_policy=POLICY,
        honest_verdict=verdict,
        verdict_class="positive" if passed else "disqualified",
        reconciliation_ready_score=int(passed),
        health_run=dict(health, affects_gate=False),
        publication_gate_snapshot=publication,
        current_science_paper_ready=science,
        unmet_gates=publication.get("unmet_gates", []),
        science_operands=operands,
        outcome_rows=rows,
        rows=rows,
        per_unit_rows=rows,
        gate_check_summary=checks,
        owned_statement_coverage=coverage,
        preserved_v830_reference=work["preserved_v830_reference"],
        historical_lineage_count=work["historical_lineage_count"],
        compact_table_references=work["sidecars"],
        work_reference=work["work_reference"],
        flagged_adversarial=False,
        continuation_decisions={
            branch: dict(
                disposition=rows[number - 9835]["disposition"],
                source_experiment=number,
                reopen_conditions=work["continuation_conditions"][branch],
                target_milestone="2026.12.832",
                retry_honest_null_as_win=False,
                **(
                    {
                        key: work["summaries"]["prmbench_cohort_and_shards_summary"][key]
                        for key in ("direct_retention_ready", "zero_gpu_audit_ready")
                    }
                    if number == 9843
                    else {}
                ),
            )
            for branch, number in BRANCHES.items()
        },
        preconditions_checked=dict(
            authenticated_inputs=True,
            historical_python_imported=False,
            missing_upstream_slots=[
                r["experiment_id"] for r in rows if r["disposition"] == "missing"
            ],
            inference_required=False,
            gate_scope="current_owned_code_only",
        ),
        sample_size_budget=dict(
            intended=13,
            attempted=13,
            completed=13,
            failed=0,
            censored=0,
            effective_independent_groups=0,
            unit="administrative outcome slots",
        ),
        current_work_receipts=[
            dict(
                operation="authenticate_and_reconcile_twelve_upstream_slots",
                work_reference=work["work_reference"],
                model_loads=0,
                forward_calls=0,
                generated_tokens=0,
            )
        ],
        claim_scope="Administrative reconciliation only; upstream nulls, blocks and missing measurements remain unchanged.",
        **work["summaries"],
    )
    assert value["milestone"] == "2026.12.831", "milestone_drift"
    value["reproducibility_checksum"] = checksum(value)
    guard(value)
    return value


def verifier_check(result: Json) -> Json:
    """Information-only findings do not invalidate a contract; unreadable reports fail closed."""
    try:
        report = json.loads(Path(result["stdout_reference"]["path"]).read_bytes())
        reports = report["reports"]
        for row in reports:
            if not row["flags"] and row["max_severity"] == -1:
                # The verifier uses -1 for an empty finding list; retain that raw sentinel.
                row["raw_max_severity"] = -1
                row["max_severity"] = 0
        result["passed"] = (
            bool(reports)
            and not result["timed_out"]
            and all(
                row["loaded"]
                and row["max_severity"] == 0
                and all(flag["severity"] == "info" for flag in row["flags"])
                for row in reports
            )
        )
        result["verifier_report"] = report
    except (OSError, ValueError, KeyError, TypeError):
        result["passed"] = False
    result["verifier_validated"] = result["passed"]
    return result


def replay(path: Path) -> Json:
    """Rebuild claims and authenticate logs so a new checksum cannot bless edited outcomes."""
    value = json.loads(path.read_bytes())
    assert value["milestone"] == "2026.12.831", "milestone_drift"
    saved = read(value["work_reference"])
    resolve(saved["config_reference"])
    for reference in read(saved["sidecars"]["sources"]):
        resolve(reference)
    for reference in saved["sidecars"].values():
        resolve(reference)
    work = inspect(Path(saved["config_reference"]["path"]), Path(saved["raw"]))
    expected = build(
        work,
        value["gate_check_summary"],
        value["owned_statement_coverage"],
        value["health_run"],
        value["publication_gate_snapshot"],
        value["run_date"],
        value["duration_s"],
        value["phase_timings_s"],
        value["runner_identity"],
    )
    if saved != {k: v for k, v in work.items() if k != "work_reference"} or value != expected:
        raise ValueError("reduction_drift")
    receipts = [*value["gate_check_summary"], *value["health_run"].get("ran", [])]
    publication_receipt = value["publication_gate_snapshot"].get("measurement_receipt")
    if publication_receipt:
        receipts.append(publication_receipt)
        measured = read(publication_receipt["stdout_reference"])
        if measured != {
            k: v
            for k, v in value["publication_gate_snapshot"].items()
            if k != "measurement_receipt"
        }:
            raise ValueError("publication_drift")
    for receipt in receipts:
        for key in ("stdout_reference", "stderr_reference"):
            if key in receipt:
                resolve(receipt[key])
    coverage = value["owned_statement_coverage"]
    if "data_reference" in coverage:
        coverage_path = resolve(coverage["data_reference"])
        if coverage_result(coverage_path.parent) != coverage:
            raise ValueError("coverage_drift")
    progress("replay_passed")
    return dict(replay_passed=True, reproducibility_checksum=value["reproducibility_checksum"])


def main(argv: list[str] | None = None) -> int:
    """Publish after current gates and a single bounded repository health run on CPU."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--date", default="20261205")
    parser.add_argument("--output", type=Path, default=ROOT / "results" / (NAME + ".json"))
    parser.add_argument("--replay", type=Path)
    args = parser.parse_args(argv)
    if args.replay:
        replay(args.replay)
        return 0
    if args.date != "20261205":
        raise ValueError("run_date")
    args.output = args.output.absolute()
    boundaries = [time.monotonic()]
    raw = args.output.parent / "raw" / NAME / "invocations" / str(time.time_ns())
    work = inspect(ROOT / CONFIG, raw)
    boundaries.append(time.monotonic())
    checks, coverage = qualify(raw / "validation")
    boundaries.append(time.monotonic())
    python = str(ROOT / ".venv/bin/python")
    identity = dict(
        hostname=platform.node(),
        pid=os.getpid(),
        executable=sys.executable,
        python_version=platform.python_version(),
        platform=platform.platform(),
    )
    receipt = run(
        "historical_publication_gates", [python, "scripts/publication_gate.py", "--json"], raw
    )
    if not receipt["passed"]:
        raise ValueError("publication_gate_unrun")
    publication = read(receipt["stdout_reference"])
    publication["measurement_receipt"] = receipt
    candidate = raw / (NAME + ".candidate.json")
    atomic_json(
        candidate,
        build(
            work,
            checks,
            coverage,
            {},
            publication,
            args.date,
            time.monotonic() - boundaries[0],
            phase_timings([*boundaries, *[boundaries[-1]] * 3]),
            identity,
        ),
    )
    replay_argv = [
        "env",
        "-u",
        "PYTHONPATH",
        "-C",
        "/tmp",
        python,
        "-u",
        str(ROOT / CLI),
        "--replay",
        str(candidate),
    ]
    verification = [
        ("cold_replay", replay_argv),
        ("adversarial", [python, "scripts/adversarial_verify.py", str(candidate), "--json"]),
        (
            "strict_rows",
            [python, "scripts/verdict_row_consistency_lint.py", "--strict", str(candidate)],
        ),
    ]
    for name, argv in verification:
        result = run(name, argv, raw)
        checks.append(verifier_check(result) if name == "adversarial" else result)
    boundaries.append(time.monotonic())
    health_start = time.monotonic()
    e2e = run(
        "historical_e2e",
        [
            python,
            "-m",
            "pytest",
            "-n0",
            "-o",
            "addopts=",
            "--no-cov",
            "-q",
            "tests/python/test_v830_capstone_9834.py",
            "tests/python/test_hard_exit_learning_qualification_8206.py",
            "tests/python/test_experiment_7891_v685_authority_lifecycle.py",
            "tests/python/test_restricted_decision_audit_8210.py",
        ],
        raw / "health",
        deadline=120,
    )
    repository = run(
        "repository_health",
        [str(ROOT / ".venv/bin/pytest"), "tests/python", "-q"],
        raw / "health",
        deadline=max(0, 180 - e2e["wall_time_s"]),
    )
    ran = [e2e, repository]
    health = dict(
        ran=ran,
        passed=[r["name"] for r in ran if r["passed"]],
        failed=[r for r in ran if not r["passed"]],
        timeouts=[r for r in ran if r["timed_out"]],
        wall_time_s=time.monotonic() - health_start,
        affects_gate=False,
    )
    boundaries.append(time.monotonic())
    progress("publication_before")
    boundaries.append(time.monotonic())
    value = build(
        work,
        checks,
        coverage,
        health,
        publication,
        args.date,
        boundaries[-1] - boundaries[0],
        phase_timings(boundaries),
        identity,
    )
    atomic_json(candidate, value)
    final = []
    for name, argv in verification:
        result = run("publication_" + name, argv, raw)
        final.append(verifier_check(result) if name == "adversarial" else result)
    table(raw, "publication_receipts", dict(gate_policy=POLICY, receipts=final))
    if not all(r["passed"] for r in final):
        for original, verified in zip(checks[-3:], final, strict=True):
            if not verified["passed"]:
                original.update(verified, name=original["name"])
        value = build(
            work,
            checks,
            coverage,
            health,
            publication,
            args.date,
            time.monotonic() - boundaries[0],
            phase_timings(boundaries),
            identity,
        )
    atomic_json(args.output, value)
    progress("publication_after")
    return int(value["reconciliation_ready_score"] != 1)
