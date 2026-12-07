"""Reconcile authenticated V837 evidence without turning administrative readiness into science."""

import argparse
from datetime import UTC, datetime
import json
import os
from pathlib import Path
import platform
import sys
import time
from typing import Any

from coverage import Coverage

from carnot.reporting.v836_capstone import (
    ManifestCache,
    atomic_json,
    checksum,
    guard,
    phase_timings,
    progress,
    read,
    ref,
    resolve,
    run,
    table,
    verifier_check,
)
from carnot.testing.code_importers import code_importers

Json = dict[str, Any]
ROOT = Path(__file__).resolve().parents[3]
MILESTONE, POLICY = "2026.12.837", "current_milestone_only_v1"
NAME = "experiment_9925_v837_capstone"
CLI = f"scripts/experiments/{NAME}.py"
TEST = "tests/python/test_v837_capstone_9925.py"
CONFIG = "openspec/change-proposals/v837-capstone-inputs.json"
OWNED = ["python/carnot/reporting/v837_capstone.py", CLI]
REQUIRED = (
    "owned_tests",
    "ast_importer_check",
    "ruff",
    "format",
    "mypy",
    "spec_coverage",
    "owned_coverage",
    "cold_replay",
    "adversarial",
    "strict_rows",
)
TASK_IDS = [
    "exp9913-contract",
    "exp9914-tool-cohort-authority",
    "exp9915-victris-dscp-bcea-kancl",
    "exp9916-tool-logits-a",
    "exp9917-tool-logits-b",
    "exp9918-tool-logits-c",
    "exp9919-tool-admission",
    "exp9920-tool-prospective-energy",
    "exp9921-tool-shifted-self-learning",
    "exp9922-tool-decision-audit",
    "exp9923-tool-complete-cost",
    "exp9924-tool-rust-parity",
    "exp9925-capstone",
]
PINNED = {
    "prior": "sha256:35d359ba1fa2bfefd29d742457a3d659e60d9a419d4c0d19227d06e84f427d71",
    "contracts.design": "sha256:27f454d996ac835a0838162148d9e321f6a55b64dc35ad38510b7b8f792c645d",
    "contracts.queue": "sha256:4d05ab38e80c5e25817a91591eb223308548e65a4098e607fe1e2cabb8224a54",
    "historical_module": "sha256:80792d39d2a0d069f87c8dd14d86dfdcd8a793c5c344ce57cb2b49179bb03c6c",
}
SUMMARY_FIELDS = dict(
    tool_cohort_and_shards_summary=9914,
    tool_science_summary=9922,
    shifted_learning_summary=9921,
    tool_cost_summary=9923,
    tool_rust_parity_summary=9924,
    victris_summary=9915,
)
CONTINUATION = {
    "tool_science": (
        9922,
        "Keep item-level GAP-ORACLE-DISTINCT, localization and certification nulls closed; preregister fresh independent evidence before claiming a win.",
    ),
    "tool_cohort_and_shards": (
        9914,
        "Retain sealed roster, role seals, all three raw-pair/token shards and complete taxonomy slices for zero-GPU audits; no label-driven reselection.",
    ),
    "shifted_learning": (
        9921,
        "Preserve README-to-Tool-Output same-family shift, KAN-CL, blinded TEST300, STREAM360, delayed feedback and exit-73 recovery; resolve producer flags before reuse.",
    ),
    "tool_cost": (
        9923,
        "Retain complete native service and adaptation inventory plus setup-reuse A/B tensor parity; timing is descriptive, without randomized speed or hardware benefit claims.",
    ),
    "tool_rust_parity": (
        9924,
        "Retain pure Rust item/token parity and exact decision agreement; numerical parity does not establish efficacy or hardware acceleration.",
    ),
    "victris_v38": (
        9915,
        "Retain offline qualification and zero heldout matches; require external heldout matches within the external 1000 ms reply budget for arena strength.",
    ),
    "publication": (
        9922,
        "Require stable G1-G4 and independent scientific replication; historical publication boundaries cannot be replaced with a blocker count.",
    ),
}


def outcome(task: Json, cache: ManifestCache) -> tuple[Json, Json]:
    """Authenticate each present slot before allowing its identity or claims into the reduction."""
    number, reference = task["experiment_id"], task["reference"]
    value: Json = {}
    issues: list[str] = []
    disposition = "missing"
    try:
        if reference["sha256"] is None:
            if Path(reference["path"]).exists():
                raise ValueError("missing_input_appeared")
        else:
            loaded = cache.read(reference)
            if not isinstance(loaded, dict):
                raise ValueError("non_object_outcome")
            value = loaded
            gates = value.get("gate_check_summary", [])
            gate_failed = (
                gates.get("complete") is False
                if isinstance(gates, dict)
                else any(
                    isinstance(check, dict) and check.get("passed") is False for check in gates
                )
            )
            issues = [
                key
                for key, expected in dict(
                    experiment_id=number, task_id=task["task_id"], milestone=MILESTONE
                ).items()
                if type(value.get(key)) is not type(expected) or value.get(key) != expected
            ]
            reported = value.get("verdict_class")
            blocked = (
                value.get("status") == "blocked"
                or value.get("flagged_adversarial") is True
                or str(value.get("honest_verdict", "")).startswith("blocked_")
                or gate_failed
            )
            disposition = (
                "disqualified"
                if issues
                else "blocked"
                if blocked
                else {
                    "positive": "passed",
                    "null": "null",
                    "blocked": "blocked",
                    "partial": "blocked",
                    "disqualified": "disqualified",
                }.get(str(reported), "disqualified")
            )
    except (OSError, ValueError, KeyError, TypeError) as error:
        issues.append("authentication: " + str(error))
        disposition = "disqualified"
    row = dict(
        experiment_id=number,
        task_id=task["task_id"],
        milestone=MILESTONE,
        reference=reference,
        reported_experiment_id=value.get("experiment_id"),
        reported_task_id=value.get("task_id"),
        reported_milestone=value.get("milestone"),
        reported_verdict_class=value.get("verdict_class"),
        verdict_class="blocked"
        if value.get("verdict_class") == "partial"
        else value.get("verdict_class"),
        honest_verdict=value.get("honest_verdict"),
        identity_issues=issues,
        disposition=disposition,
        readiness={k: v for k, v in value.items() if k.endswith("_score")},
        gate_policy=POLICY,
        blocked_diagnostic={
            k: value[k]
            for k in (
                "blocked_reason",
                "failed_upstream",
                "failed_field",
                "flagged_adversarial",
                "flagged_adversarial_provenance",
                "corrigendum_pending",
            )
            if k in value
        },
        scientific_success_inferred=False,
    )
    return row, value


def inspect(config_path: Path, raw: Path, *, cache: ManifestCache | None = None) -> Json:
    """Retain all thirteen slots even when producers are absent, blocked or scientifically null."""
    progress("v837_authority_before")
    cache = cache or ManifestCache()
    config_ref = ref(config_path)
    config = cache.read(config_ref)
    cache.read(config_ref)
    tasks, history = config["tasks"], config["history"]
    if (
        config["milestone"] != MILESTONE
        or config["gate_policy"] != POLICY
        or config["seed"] != 9925
        or [t["experiment_id"] for t in tasks] != list(range(9913, 9926))
        or any(type(t["experiment_id"]) is not int for t in tasks)
        or [t["task_id"] for t in tasks] != TASK_IDS
        or [h["generation"] for h in history] != list(range(789, 837))
    ):
        raise ValueError("contract_drift")
    for key, expected in PINNED.items():
        reference = config
        for part in key.split("."):
            reference = reference[part]
        if reference["sha256"] != expected:
            raise ValueError("anchor_drift: " + key)
    sources = [
        config_ref,
        config["prior"],
        config["prior_manifest"],
        config["contract_manifest"],
        config["historical_module"],
        *config["contracts"].values(),
    ]
    sources.extend(r for h in history for r in h["sources"].values())
    issues = []
    for index, reference in enumerate(sources):
        try:
            resolve(reference)
        except (OSError, ValueError) as error:
            issues.append(dict(reference=reference, error=str(error)))
        if index % 20 == 0:
            progress(f"v837_lineage_{index}_of_{len(sources)}")
    rows, values = [], {}
    for task in tasks[:-1]:
        progress(f"v837_outcome_{task['experiment_id']}_before")
        row, value = outcome(task, cache)
        rows.append(row)
        values[task["experiment_id"]] = value
        progress(f"v837_outcome_{task['experiment_id']}_after")
    summaries = science_summaries(values, rows, raw, issues)
    sources.extend(
        t["reference"]
        for t in tasks[:-1]
        if t["reference"]["sha256"] and not rows[t["experiment_id"] - 9913]["identity_issues"]
    )
    sources.extend(ref(ROOT / name) for name in [*OWNED, TEST])
    sidecars = dict(lineage=table(raw, "lineage", history), sources=table(raw, "sources", sources))
    work = dict(
        config_reference=config_ref,
        raw=str(raw.absolute()),
        outcomes=rows,
        summaries=summaries,
        sidecars=sidecars,
        authentication_issues=issues,
        identity_issues=[
            dict(experiment_id=r["experiment_id"], issues=r["identity_issues"])
            for r in rows
            if r["identity_issues"]
        ],
        preserved_v836_reference=config["prior"],
        preserved_v836_design_reference=config["contracts"]["design"],
        preserved_v836_queue_reference=config["contracts"]["queue"],
        historical_lineage_count=len(history),
    )
    work["work_reference"] = table(raw, "work", work)
    progress("v837_authority_after")
    return work


def science_summaries(
    values: dict[int, Json], rows: list[Json], raw: Path, issues: list[Json]
) -> Json:
    """Keep complete producer evidence in hashed sidecars so large tables cannot swamp the primary."""
    summaries = {
        name: dict(
            source_experiment=n,
            disposition=rows[n - 9913]["disposition"],
            measurements=table(raw, name, values[n]),
            gate_policy=POLICY,
            current_measurement=False,
            scientific_success_inferred=False,
            reported_science_operands={k: v for k, v in values[n].items() if k.endswith("_score")},
        )
        for name, n in SUMMARY_FIELDS.items()
    }
    audit, static = values[9922], values[9920]
    science = summaries["tool_science_summary"]
    science.update(
        {
            k: audit.get(k)
            for k in (
                "independent_generalization_score",
                "prospective_energy_increment_score",
                "span_localization_signal_score",
                "pure_cal_primary_fst_certified_alpha01_score",
                "shifted_learning_signal_score",
                "gap_oracle_distinct",
                "scientific_limitations",
            )
        }
    )
    for key in (
        "category_slices",
        "tool_type_slices",
        "length_tertile_slices",
        "paired_bootstrap_contrasts",
        "token_span_localization_audit",
        "pure_cal240_primary_first_fst_cp_test300",
        "pure_cal240_dscp_test300",
        "pure_cal240_citeguard_window_ebh_test300",
        "pure_cal240_eclosure_test300",
    ):
        science[key] = table(raw, key, audit.get(key, {}))
    science.update(
        dataset="lettucedetect-tool-output",
        sampling_assumptions_established=False,
        subcategory_slices=table(
            raw, "subcategory_slices", audit.get("category_slices", {}).get("subcategory", {})
        ),
        subcategory_slices_source="category_slices.subcategory; descriptive taxonomy only",
        localization_scope="Symmetric temporal-windowed six-feature adaptation of arXiv:2608.18115; not the 33-feature BiGRU reproduction",
        calibration_alpha=0.10,
        calibration_claim_scope="Primary-First FST-CP, DS-CP, CiteGuard window-eBH and e-Closure retain distinct risk/FDR targets; no null is upgraded",
        frozen_cal240_methods=table(
            raw,
            "frozen_cal240_methods",
            {
                k: static.get(k)
                for k in (
                    "pure_cal240_primary_first_fst_cp_summary",
                    "dscp_cal240_summary",
                    "citeguard_window_ebh_cal240_summary",
                    "eclosure_cal240_summary",
                )
            },
        ),
    )
    assets = []
    for n in (9914, 9916, 9917, 9918):
        for key in (
            "public_roster_reference",
            "role_seal_reference",
            "shard_A_reference",
            "shard_B_reference",
            "shard_C_reference",
            "shard_features_reference",
            "raw_pairs_manifest_reference",
            "token_traces_reference",
        ):
            if isinstance(reference := values[n].get(key), dict):
                try:
                    resolve(reference)
                    assets.append(reference)
                except (OSError, ValueError) as error:
                    issues.append(dict(reference=reference, error=str(error)))
    summaries["tool_cohort_and_shards_summary"].update(
        authenticated_assets=assets, source_experiments=[9914, 9916, 9917, 9918], shards=rows[3:6]
    )
    summaries["shifted_learning_summary"].update(
        source="V836 README",
        target="Tool-Output",
        same_family=True,
        kan_cl_evidence=table(raw, "kan_cl", values[9921].get("kan_cl_summary", {})),
        producer_flags=rows[8]["blocked_diagnostic"],
        test300_remains_blinded=values[9921].get("test300_label_access_count") == 0,
    )
    summaries["tool_cost_summary"].update(
        prep_reuse_ab_summary=table(
            raw, "setup_reuse_ab", values[9923].get("prep_reuse_ab_summary", {})
        ),
        timings_affect_gate=False,
    )
    summaries["tool_rust_parity_summary"].update(
        {
            k: values[9924].get(k)
            for k in (
                "decision_agreement_rate",
                "max_abs_prob_diff_all_heads",
                "max_abs_token_score_diff",
            )
        }
    )
    summaries["victris_summary"].update(
        {
            k: values[9915].get(k)
            for k in (
                "heldout_matches_played",
                "arena_strength_established",
                "external_reply_budget_ms",
                "external_1000ms_budget_passed",
            )
        }
    )
    return summaries


def coverage_result(raw: Path) -> Json:
    """Count statements only in owned code, with no exclusions that could hide unexecuted work."""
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
    """Run current consumers before the separately bounded historical health suite."""
    raw.mkdir(parents=True, exist_ok=True)
    progress("v837_ast_importer_check_before")
    found = code_importers(ROOT, OWNED, TEST)
    progress("v837_ast_importer_check_after")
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
            name="ast_importer_check",
            passed=True,
            exit_code=0,
            timed_out=False,
            importers=found,
            preexisting_importer_count=len(found),
        ),
    )
    progress("v837_owned_coverage_before")
    coverage = coverage_result(raw)
    checks.append(
        dict(
            name="owned_coverage",
            passed=coverage["complete"] and coverage["percent"] == 100.0,
            exit_code=int(not coverage["complete"]),
            timed_out=False,
        )
    )
    progress("v837_owned_coverage_after")
    return checks, coverage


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
    """Administrative completion depends on current checks; external scientific nulls stay null."""
    covered = (
        coverage.get("complete") is True
        and coverage.get("percent") == 100.0
        and [r["path"] for r in coverage.get("files", [])] == OWNED
        and all(
            r["statements"] > 0 and not r["missing"] and not r["excluded"]
            for r in coverage["files"]
        )
    )
    valid_snapshot = all(
        type(publication.get("gates", {}).get(f"G{i}", {}).get("pass")) is bool for i in range(1, 5)
    )
    passed = bool(
        covered
        and valid_snapshot
        and [r["name"] for r in checks] == list(REQUIRED)
        and all(
            r.get("passed") is True
            and (r.get("exit_code") == 0 or r.get("verifier_validated") is True)
            and not r.get("timed_out")
            and not r.get("not_run")
            for r in checks
        )
    )
    defective = bool(work["identity_issues"] or work["authentication_issues"])
    ready = passed and not defective
    verdict_class = "disqualified" if defective else "positive" if ready else "blocked"
    verdict = f"complete_{verdict_class}_v837_reconciliation"
    rows = [
        *work["outcomes"],
        dict(
            experiment_id=9925,
            task_id="exp9925-capstone",
            milestone=MILESTONE,
            reported_experiment_id=9925,
            reported_task_id="exp9925-capstone",
            reported_milestone=MILESTONE,
            identity_issues=[],
            reference=None,
            verdict_class=verdict_class,
            honest_verdict=verdict,
            disposition="passed" if ready else verdict_class,
            gate_policy=POLICY,
            readiness=dict(reconciliation_ready_score=int(ready)),
            scientific_success_inferred=False,
        ),
    ]
    value = dict(
        experiment_id=9925,
        task_id="exp9925-capstone",
        milestone=MILESTONE,
        run_date=date,
        duration_s=duration,
        gate_policy=POLICY,
        inference_substrate="no_model_load_v837_capstone",
        inference_substrate_class="no_model_load",
        MODEL_SPECS=[],
        target_model="not_applicable_no_model_load",
        generated_tokens=0,
        verifier_is_oracle=False,
        random_seed=9925,
        task_classification="synthesis_only",
        methodology="Authenticate twelve V837 artifacts and reconcile all thirteen slots unconditionally. Retain V789-V836 bytes read-only using rollover-safe preserved paths. Recompute stable G1-G4; separate owned-code gates from external publication boundaries and historical health. No model loads, forwards or generation. Preserve scientific nulls, blocked producers and certification assumptions. Full tables live in authenticated sidecars.",
        runner_identity=identity,
        task_timestamps=identity.get("task_timestamps", {}),
        task_clock_reference=identity.get("task_clock_reference"),
        phase_timings_s=timings,
        phase_timing_basis="Adjacent disjoint time.monotonic spans: launch, input_load, validation (including post-gate bounded health), compute, publication through verified staging; final atomic replace is outside the sampled interval. Timing never gates.",
        cached_manifest_profile=identity.get("cached_manifest_profile", {}),
        health_run=dict(health, affects_gate=False),
        honest_verdict=verdict,
        verdict_class=verdict_class,
        reconciliation_ready_score=int(ready),
        publication_gate_snapshot=publication,
        unmet_gates=publication.get("unmet_gates", []),
        current_science_paper_ready=False,
        outcome_rows=rows,
        rows=rows,
        per_unit_rows=rows,
        identity_issues=work["identity_issues"],
        authentication_issues=work["authentication_issues"],
        gate_check_summary=checks,
        owned_statement_coverage=coverage,
        work_reference=work["work_reference"],
        compact_table_references=work["sidecars"],
        historical_lineage_count=work["historical_lineage_count"],
        **{
            k: work[k]
            for k in (
                "preserved_v836_reference",
                "preserved_v836_design_reference",
                "preserved_v836_queue_reference",
            )
        },
        continuation_decisions={
            key: dict(
                source_experiment=n,
                disposition=rows[n - 9913]["disposition"],
                target_milestone="2026.12.838",
                reopen_conditions=[condition],
                retry_honest_null_as_win=False,
                gate_policy=POLICY,
            )
            for key, (n, condition) in CONTINUATION.items()
        },
        preconditions_checked=dict(
            authenticated_inputs=not defective,
            historical_python_imported=False,
            inference_required=False,
            gate_scope="current_owned_code_only",
            missing_upstream_slots=[
                r["experiment_id"] for r in rows if r["disposition"] == "missing"
            ],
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
        flagged_adversarial=False,
        claim_scope="Administrative reconciliation only; no scientific success inferred.",
        **work["summaries"],
    )
    assert value["milestone"] == "2026.12.837"
    assert value["task_id"] == "exp9925-capstone"
    assert type(value["experiment_id"]) is int and value["experiment_id"] == 9925
    value["reproducibility_checksum"] = checksum(value)
    guard(value)
    return value


def authenticate_tree(value: Any) -> None:
    """Authenticate nested sidecar receipts without importing historical code or trusting filenames."""
    if isinstance(value, dict):
        if value.get("sha256") and "path" in value:
            resolve(value)
        else:
            for child in value.values():
                authenticate_tree(child)
    elif isinstance(value, list):
        for child in value:
            authenticate_tree(child)


def replay(path: Path) -> Json:
    """Rebuild the reduction so rehashing a modified outcome cannot authenticate invented claims."""
    value = json.loads(path.read_bytes())
    assert value["milestone"] == MILESTONE
    assert value["task_id"] == "exp9925-capstone"
    assert type(value["experiment_id"]) is int and value["experiment_id"] == 9925
    identity = value["runner_identity"]
    if (
        identity.get("task_clock_reference")
        and read(identity["task_clock_reference"]) != identity["task_timestamps"]
    ):
        raise ValueError("task_clock_drift")
    saved = read(value["work_reference"])
    authenticate_tree(saved)
    for reference in read(saved["sidecars"]["sources"]):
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
        identity,
    )
    if saved != {k: v for k, v in work.items() if k != "work_reference"} or value != expected:
        raise ValueError("reduction_drift")
    receipts = [*value["gate_check_summary"], *value["health_run"].get("ran", [])]
    publication = value["publication_gate_snapshot"]
    if receipt := publication.get("measurement_receipt"):
        receipts.append(receipt)
        if read(receipt["stdout_reference"]) != {
            k: v for k, v in publication.items() if k != "measurement_receipt"
        }:
            raise ValueError("publication_drift")
    authenticate_tree(receipts)
    coverage = value["owned_statement_coverage"]
    if (
        "data_reference" in coverage
        and coverage_result(resolve(coverage["data_reference"]).parent) != coverage
    ):
        raise ValueError("coverage_drift")
    progress("v837_replay_passed")
    return dict(replay_passed=True, reproducibility_checksum=value["reproducibility_checksum"])


def main(argv: list[str] | None = None) -> int:
    """Validate owned code, record bounded repository health, and publish a reproducible capstone."""
    start = time.monotonic()
    clock = dict(started_at=datetime.now(UTC).isoformat(), started_monotonic=start)
    progress("v837_launch_before")
    parser = argparse.ArgumentParser()
    parser.add_argument("--date", default="20261207")
    parser.add_argument("--output", type=Path, default=ROOT / "results" / (NAME + ".json"))
    parser.add_argument("--replay", type=Path)
    args = parser.parse_args(argv)
    if args.replay:
        replay(args.replay)
        return 0
    if args.date != "20261207":
        raise ValueError("run_date")
    args.output = args.output.absolute()
    boundaries = [start, time.monotonic()]
    progress("v837_launch_after")
    progress("v837_input_load_before")
    raw = args.output.parent / "raw" / NAME / str(time.time_ns())
    atomic_json(raw / "task_clock.json", clock)
    cache = ManifestCache()
    work = inspect(ROOT / CONFIG, raw, cache=cache)
    boundaries.append(time.monotonic())
    progress("v837_input_load_after")
    progress("v837_validation_before")
    checks, coverage = qualify(raw / "validation")
    python = str(ROOT / ".venv/bin/python")
    identity = dict(
        hostname=platform.node(),
        pid=os.getpid(),
        executable=sys.executable,
        python_version=platform.python_version(),
        platform=platform.platform(),
        cached_manifest_profile=cache.profile(),
    )
    receipt = run("publication_gates", [python, "scripts/publication_gate.py", "--json"], raw)
    publication = read(receipt["stdout_reference"]) if receipt["passed"] else {}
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
            time.monotonic() - start,
            phase_timings([*boundaries, *[boundaries[-1]] * 3]),
            identity,
        ),
    )
    verification = [
        (
            "cold_replay",
            [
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
            ],
        ),
        ("adversarial", [python, "scripts/adversarial_verify.py", str(candidate), "--json"]),
        (
            "strict_rows",
            [python, "scripts/verdict_row_consistency_lint.py", "--strict", str(candidate)],
        ),
    ]
    for name, command in verification:
        result = run(name, command, raw)
        checks.append(verifier_check(result) if name == "adversarial" else result)
    progress("v837_post_gate_health_before")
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
            "tests/python/test_v836_capstone_9912.py",
            "tests/python/test_hard_exit_learning_qualification_8206.py",
            "tests/python/test_experiment_7891_v685_authority_lifecycle.py",
            "tests/python/test_restricted_decision_audit_8210.py",
        ],
        raw / "health",
        deadline=60,
    )
    repository = run(
        "repository_health",
        [str(ROOT / ".venv/bin/pytest"), "tests/python", "-q"],
        raw / "health",
        deadline=120,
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
    progress("v837_post_gate_health_after")
    boundaries.append(time.monotonic())
    progress("v837_validation_after")
    progress("v837_compute_before")
    value = build(
        work,
        checks,
        coverage,
        health,
        publication,
        args.date,
        time.monotonic() - start,
        phase_timings([*boundaries, boundaries[-1], boundaries[-1]]),
        identity,
    )
    boundaries.append(time.monotonic())
    progress("v837_compute_after")
    progress("v837_publication_before")
    atomic_json(candidate, value)
    final = []
    for name, command in verification:
        result = run("publication_" + name, command, raw)
        final.append(verifier_check(result) if name == "adversarial" else result)
    table(
        raw,
        "publication_receipts",
        dict(receipts=final, candidate_reference=ref(candidate), gate_policy=POLICY),
    )
    for original, verified in zip(checks[-3:], final, strict=True):
        if not verified["passed"]:
            original.update(verified, name=original["name"])
    boundaries.append(time.monotonic())
    clock.update(ended_at=datetime.now(UTC).isoformat(), ended_monotonic=boundaries[-1])
    atomic_json(raw / "task_clock.json", clock)
    identity.update(task_timestamps=clock, task_clock_reference=ref(raw / "task_clock.json"))
    value = build(
        work,
        checks,
        coverage,
        health,
        publication,
        args.date,
        boundaries[-1] - start,
        phase_timings(boundaries),
        identity,
    )
    atomic_json(args.output, value)
    progress(
        f"v837_publication_after verdict={value['verdict_class']} ready={value['reconciliation_ready_score']} outcomes={len(value['outcome_rows'])} coverage={coverage['percent']}"
    )
    return int(value["reconciliation_ready_score"] != 1)
