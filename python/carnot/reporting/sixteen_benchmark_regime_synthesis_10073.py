"""REQ-V848-SYNTH16-1..6: pool sealed aggregates without new label access.

Related cohorts can share errors. These pools describe evidence, not independent replication.
"""

from __future__ import annotations

import argparse
from copy import deepcopy
from datetime import UTC, datetime, timedelta
import hashlib
import json
import os
from pathlib import Path
import sys
import time
from typing import Any, cast

from coverage import Coverage

from carnot.reporting.eleven_benchmark_regime_synthesis_9963 import (
    CONTROL,
    METRICS,
    PRIMARY,
    checksum,
    command as prior_command,
    extract,
    file_hash,
    pooled,
    random_effects,
    require,
    transfer_matrix,
    write_json,
)
from carnot.reporting.fourteen_benchmark_regime_synthesis_10031 import (
    PAD_SHIFT,
    REGIMES,
    ROSTER as FOURTEEN,
    causal_summary,
    length_regimes,
    verifier_check as unified_verifier_check,
)
from carnot.testing.code_importers import code_importers

Json = dict[str, Any]
ROOT = Path(__file__).resolve().parents[3]
NAME = "experiment_10073_v848_sixteen_benchmark_regime_synthesis"
CLI = f"scripts/experiments/{NAME}.py"
TEST = "tests/python/test_v848_sixteen_benchmark_regime_synthesis_10073.py"
SPEC = "openspec/capabilities/v848-sixteen-benchmark-regime-synthesis-10073/spec.md"
OWNED = ["python/carnot/reporting/sixteen_benchmark_regime_synthesis_10073.py", CLI]
ROSTER = deepcopy(FOURTEEN) + [
    dict(
        benchmark="codeagent",
        dataset="Code-Agent",
        experiment_id=10042,
        sample_size=180,
        regime=REGIMES[1],
        L_pad=1024,
        path="results/experiment_10042_v846_codeagent_decision_audit.json",
        sha256="sha256:3ce62b9f995b98f1de9136bc75f3d632d727dc7673868186b09aa2f96875aa7e",
    ),
    dict(
        benchmark="ai2science",
        dataset="ARC-Challenge official TEST300",
        experiment_id=10071,
        sample_size=300,
        regime=REGIMES[2],
        L_pad=512,
        path="results/experiment_10071_v848_ai2science_decision_audit.json",
        sha256="sha256:b7cad23677e633f83d871c4bed50f9cf1069dc9f36cbbbdbcee0a1029b998386",
    ),
]
EXTRAS = [
    dict(PAD_SHIFT, experiment_id=10029),
    dict(
        experiment_id=10064,
        path="results/experiment_10064_v848_causal_factorial_pad_vs_batch.json",
        sha256="sha256:619fa995f9dc2c953a38c9cc68e531f7f51be5193b78ff3c48bbb5a35ca7417f",
    ),
    dict(
        experiment_id=10065,
        path="results/experiment_10065_v848_codeagent_native_service_cost.json",
        sha256="sha256:3a5580c2a50def6b8d6564cb1f425351c597101eca60b937da2f4a32e6ef7184",
    ),
]
LANES = ("scrc_i", "ctrc", "bb_crc", "bcea", "ecrc", "fst_cp")
REQUIRED = {
    "owned_pytest",
    "ast_importer_check",
    "owned_statement_coverage",
    "ruff_check",
    "ruff_format",
    "mypy",
    "spec_coverage",
    "cold_replay",
    "verifier_check",
    "row_lint",
}
PHASES = (
    "launch",
    "input_load",
    "compute",
    "owned_gates",
    "artifact_gates",
    "health_run",
    "publication",
)


def progress(message: str) -> None:
    """Flush each boundary so a supervisor can detect progress."""
    print(f"[exp10073] {datetime.now(UTC).isoformat()} phase={message}", flush=True)


def pinned_json(root: Path, pin: Json) -> Json:
    """Check bytes before decoding any published aggregate."""
    raw = (root / pin["path"]).read_bytes()
    require("sha256:" + hashlib.sha256(raw).hexdigest() == pin["sha256"], "sha256 drift")
    return cast(Json, json.loads(raw))


def load_inputs(root: Path) -> tuple[list[Json], list[Json], list[Json]]:
    """Open only the nineteen fixed published files. Never follow vault references."""
    progress("authentication_before")
    audits, refs, extras = [], [], []
    for pin in [*ROSTER, *EXTRAS]:
        value = pinned_json(root, pin)
        require(
            type(value["experiment_id"]) is int and value["experiment_id"] == pin["experiment_id"],
            "source identity",
        )
        require(value["verdict_class"] in ("positive", "null"), "source qualification")
        if "sample_size" in pin:
            require(
                value.get("test_sample_size", value.get("test_item_count")) == pin["sample_size"],
                "source sample size",
            )
            audits.append(value)
            refs.append(dict(pin, authenticated=True))
        else:
            require(
                value["label_access_count"] == 0 and value["evaluator_vault_opened"] is False,
                "cost label boundary",
            )
            extras.append(value)
        progress(f"authenticated_{pin['experiment_id']}")
    progress("authentication_after")
    return audits, refs, extras


def contrast(audit: Json, treatment: str, control: str) -> Json | None:
    """Retain only paired effects with the exact requested control."""
    cells = [
        c
        for c in audit["paired_bootstrap_contrasts"]
        if c["treatment"] == treatment and c["control"] == control
    ]
    for key in ("cgm_secondary_contrast", "combined_rich_fusion_contrast"):
        cell = audit.get(key)
        if (
            cell
            and cell["treatment"] == treatment
            and cell["control"] == control
            and cell not in cells
        ):
            cells.append(cell)
    require(len(cells) <= 1, "ambiguous contrast")
    return deepcopy(cells[0]) if cells else None


def aggregate(value: Any) -> Any:
    """Remove item material from selected published summary panels."""
    excluded = {
        "rows",
        "per_item_rows",
        "per_unit_rows",
        "pairs",
        "observed_label_evalues",
        "test_candidate_evalues",
        "paired_cal_evalues",
        "cumulative_cal_log_eprocess",
    }
    if isinstance(value, dict):
        return {k: aggregate(v) for k, v in value.items() if k not in excluded}
    if isinstance(value, list):
        return [aggregate(v) for v in value]
    return value


def pool_contrasts(audits: list[Json], treatment: str, control: str) -> Json:
    """Missing paired effects stay missing, including losses and inconclusive effects."""
    cells = [
        dict(benchmark=e["benchmark"], contrast=contrast(a, treatment, control))
        for a, e in zip(audits, ROSTER, strict=True)
    ]
    available = [c["contrast"] for c in cells if c["contrast"] is not None]
    return dict(
        available_k=len(available),
        cells=cells,
        missing_benchmarks=[c["benchmark"] for c in cells if c["contrast"] is None],
        pooled={m: random_effects([c[m] for c in available]) for m in METRICS},
    )


def panel_keys(value: Any) -> list[str]:
    """Count measured method keys. Prose mentions cannot establish an available trial."""
    if isinstance(value, dict):
        return list(value) + [key for child in value.values() for key in panel_keys(child)]
    if isinstance(value, list):
        return [key for child in value for key in panel_keys(child)]
    return []


def frontier_panels(audits: list[Json]) -> tuple[Json, list[Json]]:
    """Keep the published risk scopes. A CAL certificate gives no shifted target guarantee."""
    cells = []
    aliases = dict(
        scrc_i=("scrc",),
        ctrc=("ctrc",),
        bb_crc=("bb_crc", "bbcrc"),
        bcea=("bcea",),
        ecrc=("ecrc",),
        fst_cp=("fst_cp",),
    )
    for entry, audit in zip(ROSTER, audits, strict=True):
        panels = {
            k: aggregate(v)
            for k, v in audit.items()
            if isinstance(v, dict)
            and any(
                s in k
                for s in (
                    "scrc",
                    "conformal",
                    "fst_cp",
                    "ecrc",
                    "bcea",
                    "tail_risk",
                    "certification",
                    "crc_feasibility",
                    "eclosure",
                )
            )
            and not k.endswith("reference")
        }
        names = panel_keys(panels)
        cells.append(
            dict(
                benchmark=entry["benchmark"],
                panels=panels,
                methods={
                    lane: any(alias in name for name in names for alias in aliases[lane])
                    for lane in LANES
                },
            )
        )
    kotte = {
        arm: deepcopy(audits[-1]["conformal_and_tail_risk_audit_summary"]["arms"][arm]["kotte"])
        for arm in (PRIMARY, CONTROL)
    }
    summary = dict(
        method_available_k={lane: sum(c["methods"][lane] for c in cells) for lane in LANES},
        cells=[dict(benchmark=c["benchmark"], methods=c["methods"]) for c in cells],
        kotte_feasibility=kotte,
        citation="https://arxiv.org/abs/2606.29054",
        target_certificate_claimed=False,
        evidence_section="certification",
        caveat="Conditional accepted risk, stage-one risk, wrong-submission loss, and tail risk have different scopes.",
    )
    return summary, cells


def synthesize(audits: list[Json], refs: list[Json], extras: list[Json]) -> Json:
    """Reduce every cohort once. Keep secondary results outside the primary verdict."""
    progress("DerSimonian_Laird_before")
    rows = []
    for audit, entry in zip(audits, ROSTER, strict=True):
        normalized = dict(audit)
        normalized["online_bootstrap_contrasts"] = audit.get(
            "online_bootstrap_contrasts",
            audit.get("shifted_self_learning_audit_summary", {}).get("contrasts", []),
        )
        panels = [v for k, v in audit.items() if k.startswith("ecrc_vs_fst_cp_phase_diagram")]
        if panels:
            normalized["pure_cal_normalized_fst_cp"] = dict(
                arms={arm: panels[0]["arms"][arm]["fst_cp"] for arm in (PRIMARY, CONTROL)}
            )
        if entry["benchmark"] == "ai2science":
            normalized["pure_cal_normalized_fst_cp"] = dict(
                arms={
                    arm: audit["conformal_and_tail_risk_audit_summary"]["arms"][arm]["lanes"][
                        "fst_cp"
                    ]
                    for arm in (PRIMARY, CONTROL)
                }
            )
        row = extract(normalized, entry)
        row["L_pad"] = entry["L_pad"]
        rows.append(row)
    require(len(rows) == 16 and sum(r["sample_size"] for r in rows) == 4580, "roster size")
    primary = pooled(rows)
    fusion = pool_contrasts(audits, "combined_rich", CONTROL)
    cgm = pool_contrasts(audits, "cgm_semantic_energy", "cgm_prob_control")
    require(fusion["available_k"] == 14 and cgm["available_k"] == 5, "secondary roster")
    strata = {
        regime: dict(
            benchmarks=[r["benchmark"] for r in rows if r["regime"] == regime],
            pooled=pooled([r for r in rows if r["regime"] == regime]),
        )
        for regime in REGIMES
    }
    require(all(len(g["benchmarks"]) >= 2 for g in strata.values()), "singleton Mycelium stratum")
    progress("DerSimonian_Laird_after")
    certification, cert_details = frontier_panels(audits)
    span_cells, span_details = [], []
    online: Json = {regime: [] for regime in REGIMES}
    for audit, row in zip(audits, rows, strict=True):
        name = row["benchmark"]
        online[row["regime"]].append(
            dict(
                benchmark=name,
                arm_metrics=row["online_arm_metrics"],
                contrasts=row["online_bootstrap_contrasts"],
                shifted_learning_summary=aggregate(
                    audit.get(
                        "shifted_learning_summary", audit.get("shifted_self_learning_audit_summary")
                    )
                ),
            )
        )
        if name in ("readme", "acl", "wiki", "codeagent"):
            span_panels = {
                k: aggregate(v)
                for k, v in audit.items()
                if isinstance(v, dict)
                and any(
                    x in k
                    for x in (
                        "token_localization",
                        "token_span_localization",
                        "citeguard",
                        "smoothed_ct",
                        "span_fdr",
                    )
                )
            }
            span_details.append(dict(benchmark=name, panels=span_panels))
            span_cells.append(
                dict(
                    benchmark=name,
                    citeguard_available=bool(span_panels),
                    smoothed_available=any("smoothed" in k for k in span_panels),
                    betting_ebh_available=any("ebh" in k for k in span_panels),
                )
            )
    length = length_regimes(rows)
    length.update(
        causal_same_cohort_exp10029=causal_summary(extras[0]),
        factorial=aggregate(
            {
                k: extras[1][k]
                for k in (
                    "qualified_runtime_configs",
                    "cell_summaries",
                    "causal_factorial_2x2_summary",
                    "zero_shift_chunked_1024_summary",
                    "pure_padding_effect_identified",
                    "pure_batch_kernel_effect_identified",
                    "factorial_interaction_identified",
                )
            }
        ),
        native_codeagent_cost=aggregate(
            {
                k: extras[2][k]
                for k in (
                    "qualified_runtime_config",
                    "complete_service_latency_summary",
                    "amdahl_ceiling_summary",
                    "persistent_model_amortization_summary",
                    "native_decision_parity_rate",
                    "cross_process_max_abs_drift",
                    "service_cost_ready_score",
                )
            }
        ),
        causal_evidence_adds_independent_test_items=False,
        interpretation="TBIK/BlockLock motivation only. Chunked-1024 C2 equals C0 in this frozen runtime. No replication claim.",
    )
    transfers = transfer_matrix(rows)
    omissions = [
        dict(omitted=r["benchmark"], pooled=pooled([x for x in rows if x is not r])) for r in rows
    ]
    for row in rows:
        for key in (
            "online_arm_metrics",
            "online_bootstrap_contrasts",
            "zero_shot_transfer_scores",
        ):
            row.pop(key)
    progress("strata_frontiers_sensitivity_transfer_after")
    return dict(
        benchmark_count=16,
        total_sealed_test_items=4580,
        singleton_mycelium_strata_count=0,
        label_access_count=0,
        evaluator_vault_opened=False,
        aggregation_only=True,
        authenticated_audit_references=refs,
        authenticated_causal_and_cost_references=[dict(p, authenticated=True) for p in EXTRAS],
        primary_pooled_summary=primary,
        combined_rich_fusion_meta_summary=fusion,
        secondary_cgm_pooled_summary=cgm,
        mycelium_regime_stratification=strata,
        length_regime_and_4cell_causal_factorial_summary=length,
        span_and_ebh_fdr_synthesis=dict(
            corpus_count=4,
            corpora=span_cells,
            evidence_section="span",
            target_certificate_claimed=False,
        ),
        conformal_scrc_ctrc_bbcrc_ecrc_bcea_certification_summary=certification,
        leave_one_benchmark_out_summary=omissions,
        online_learning_regime_summary={
            regime: [
                dict(
                    benchmark=c["benchmark"],
                    contrast_count=len(c["contrasts"]),
                    evidence_section="online",
                )
                for c in group
            ]
            for regime, group in online.items()
        },
        transfer_matrix_16x16_summary=transfers,
        scientific_limitations=[
            "Related HaluEval, FEVER, and lettucedetect cohorts share provenance. Their effects can be dependent.",
            "CI widths approximate standard errors. Aggregate evidence cannot recover covariance or establish independent replication.",
            "Missing cells stay unavailable. All measured losses, nulls, and empty acceptance results remain in the report.",
            "Span families and error budgets differ. The report does not pool incompatible FDR values.",
            "Calibration certificates do not establish target exchangeability. Accepted risk differs from wrong-submission loss and prediction-set coverage.",
            "Causal effects apply to this matched runtime and cohort. Cost and causal repeats add no independent TEST items.",
            "Secondary pools and sensitivity checks are descriptive. They have no new multiplicity correction.",
            "TBIK and BlockLock are motivations. This report makes no unverified replication claim or target risk guarantee.",
            "Upstream audits opened labels. This synthesis reads published aggregates and opens no evaluator vault.",
        ],
        rows=rows,
        per_unit_rows=deepcopy(rows),
        evidence=dict(certification=cert_details, span=span_details, online=online),
    )


def command(name: str, argv: list[str], raw: Path, timeout: float = 200) -> Json:
    """Use the existing process supervisor for heartbeat output and child cleanup."""
    progress(name + "_before")
    result = prior_command(name, argv, raw, timeout)
    progress(name + "_after")
    return result


def verifier_check(receipt: Json) -> Json:
    """Use one severity policy for clean, info, warning, and critical reports."""
    return unified_verifier_check(receipt)


def coverage_result(raw: Path) -> Json:
    """Count executed owned statements. Exclusions cannot qualify a report."""
    tracer = Coverage(data_file=str(raw / ".coverage"), config_file=False)
    tracer.set_option("report:exclude_lines", [])
    tracer.load()
    files: list[Json] = []
    for path in OWNED:
        _, statements, excluded, missing, _ = tracer.analysis2(str(ROOT / path))
        files.append(
            dict(path=path, statements=len(statements), excluded=excluded, missing=missing)
        )
    count = sum(f["statements"] for f in files)
    missing_count = sum(len(f["missing"]) for f in files)
    return dict(
        statements=count,
        missing=missing_count,
        excluded=sum(len(f["excluded"]) for f in files),
        percent_covered=100 * (count - missing_count) / max(1, count),
        per_file=files,
    )


def qualify(raw: Path) -> tuple[list[Json], Json]:
    """Inspect imports before gates. Require each owned check to run."""
    raw.mkdir(parents=True, exist_ok=True)
    progress("ast_importer_check_before")
    consumers = code_importers(ROOT, OWNED, TEST)
    progress("ast_importer_check_after")
    tests = sorted({TEST, *(p for p in consumers if p.startswith("tests/"))})
    checks = [
        dict(name="ast_importer_check", passed=True, observed=consumers, importer_tests=tests)
    ]
    config = raw / "coverage.ini"
    config.write_text(
        "[run]\ninclude =\n"
        + "".join("    " + str(ROOT / p) + "\n" for p in OWNED)
        + "[report]\nexclude_lines =\n"
    )
    py = str(ROOT / ".venv/bin/python")
    jobs = [
        (
            "owned_pytest",
            [
                "env",
                "--unset=COVERAGE_PROCESS_START",
                "--unset=PYTEST_ADDOPTS",
                "COVERAGE_FILE=" + str(raw / ".coverage"),
                py,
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
        ("ruff_check", [py, "-m", "ruff", "check", *OWNED, *tests]),
        ("ruff_format", [py, "-m", "ruff", "format", "--check", *OWNED, *tests]),
        (
            "mypy",
            [
                py,
                "-m",
                "mypy",
                "--config-file=/dev/null",
                "--strict",
                "--follow-imports=silent",
                *OWNED,
            ],
        ),
        ("spec_coverage", [py, "scripts/check_spec_coverage.py", *tests]),
    ]
    for name, argv in jobs:
        checks.append(command(name, argv, raw, 400))
    coverage = coverage_result(raw)
    checks.append(
        dict(
            name="owned_statement_coverage",
            passed=coverage["statements"] > 0
            and coverage["percent_covered"] == 100.0
            and coverage["excluded"] == coverage["missing"] == 0,
            observed=coverage,
        )
    )
    return checks, coverage


def artifact_checks(path: Path, raw: Path) -> list[Json]:
    """Replay from outside the checkout before running independent artifact guards."""
    py = str(ROOT / ".venv/bin/python")
    jobs = [
        (
            "cold_replay",
            [
                "env",
                "--unset=PYTHONPATH",
                "--chdir=/tmp",
                py,
                str(ROOT / CLI),
                "--cold-replay",
                str(path),
            ],
        ),
        ("verifier_check", [py, "scripts/adversarial_verify.py", "--json", str(path)]),
        ("row_lint", [py, "scripts/verdict_row_consistency_lint.py", "--strict", str(path)]),
    ]
    checks = []
    for name, argv in jobs:
        receipt = command(name, argv, raw)
        checks.append(verifier_check(receipt) if name == "verifier_check" else receipt)
    return checks


def health_run(raw: Path) -> Json:
    """Bound historical work after gates. Preserve every observed failure and timeout."""
    started = time.monotonic()
    py = str(ROOT / ".venv/bin/pytest")
    ran = []
    for name, argv, limit in [
        (
            "historical_e2e",
            [
                py,
                "-n0",
                "-o",
                "addopts=",
                "--no-cov",
                "-q",
                "tests/python/test_experiment_7891_v685_authority_lifecycle.py",
                "tests/python/test_restricted_decision_audit_8210.py",
                "tests/python/test_v845_fourteen_benchmark_regime_synthesis_10031.py",
            ],
            90,
        ),
        ("repository_health", [py, "tests/python", "-q"], 120),
    ]:
        ran.append(command(name, argv, raw, limit))
    return dict(
        ran=ran,
        passed=[r["name"] for r in ran if r["passed"]],
        failed=[r["name"] for r in ran if not r["passed"] and not r["timed_out"]],
        timeouts=[r["name"] for r in ran if r["timed_out"]],
        observed_test_failures=[
            line
            for r in ran
            for line in (r["stdout"] + r["stderr"]).splitlines()
            if line.startswith(("FAILED ", "ERROR "))
        ],
        wall_time_s=time.monotonic() - started,
        affects_gate=False,
    )


def new_clock(started: int, started_at: str) -> Json:
    """Keep the runner origin separate from input artifact timestamps."""
    return dict(
        started_ns=started,
        started_at=started_at,
        boundary_ns=started,
        phases={},
        pid=os.getpid(),
        python=sys.executable,
    )


def finish(clock: Json, name: str) -> None:
    """Close each phase once. Timings report work but never control readiness."""
    require(name not in clock["phases"], "duplicate phase")
    ended = time.monotonic_ns()
    start = (clock["boundary_ns"] - clock["started_ns"]) / 1e9
    end = (ended - clock["started_ns"]) / 1e9
    clock["phases"][name] = dict(start_s=start, end_s=end, duration_s=end - start)
    clock["boundary_ns"] = ended
    progress(name + "_after")


def evidence_bytes(science: Json) -> bytes:
    """Use one byte encoding for sidecar publication and replay authentication."""
    return (
        json.dumps(science["evidence"], sort_keys=True, indent=2, allow_nan=False) + "\n"
    ).encode()


def write_evidence(path: Path, science: Json) -> None:
    """Keep bulky aggregate panels outside the primary report."""
    path.parent.mkdir(parents=True, exist_ok=True)
    (path.parent / (NAME + ".evidence.json")).write_bytes(evidence_bytes(science))


def build(
    science: Json, checks: list[Json], coverage: Json, health: Json, date: str, clock: Json
) -> Json:
    """Only complete owned checks establish readiness. Primary AUROC determines benefit."""
    ready = (
        bool(checks)
        and REQUIRED <= {c["name"] for c in checks}
        and all(c["passed"] for c in checks)
        and coverage["statements"] > 0
        and coverage["percent_covered"] == 100.0
        and coverage["excluded"] == coverage["missing"] == 0
    )
    verdict = (
        ("positive" if science["primary_pooled_summary"]["auroc"]["ci95"][0] > 0 else "null")
        if ready
        else "disqualified"
    )
    elapsed = max((p["end_s"] for p in clock["phases"].values()), default=0.0)
    ended = datetime.fromisoformat(clock["started_at"]) + timedelta(seconds=elapsed)
    payload = evidence_bytes(science)
    return dict(
        {k: deepcopy(v) for k, v in science.items() if k != "evidence"},
        experiment_id=10073,
        task_id="exp10073-sixteen-benchmark-regime-synthesis",
        milestone="2026.12.848",
        run_date=date,
        gate_policy="current_milestone_only_v1",
        random_seed=10073,
        reproducibility_checksum=checksum(science),
        verdict_class=verdict,
        honest_verdict=f"complete_{verdict}_v848_sixteen_benchmark_regime_synthesis"
        if ready
        else "disqualified_v848_owned_checks",
        sixteen_benchmark_synthesis_ready_score=int(ready),
        inference_substrate="no_model_load_v848_sealed_aggregate_synthesis",
        inference_substrate_class="no_model_load",
        MODEL_SPECS=[],
        generated_tokens=0,
        verifier_is_oracle=False,
        target_model=dict(
            hf_id="unsloth/Qwen3.8-27B-GGUF",
            sha256="sha256:7e78da5d7e3ae28d178121f58646953305f3e5bd3cb46f4a75584e8b6c6fe169",
            inference_invoked=False,
            inference_weights_loaded=False,
            role="authenticated_upstream_provenance_only",
        ),
        methodology="Read-only aggregate synthesis. Positive AUROC and Brier deltas favor energy. DerSimonian-Laird uses squared CI width divided by 3.919927969080108 squared. Related cohorts can be dependent. Primary AUROC alone controls the benefit verdict. Secondary results cannot promote it.",
        sidecar_references=[
            dict(
                path=NAME + ".evidence.json",
                sha256="sha256:" + hashlib.sha256(payload).hexdigest(),
                byte_count=len(payload),
            )
        ],
        phase_timings_s=deepcopy(clock["phases"]),
        duration_s=elapsed,
        task_timestamps=dict(
            started_at_utc=clock["started_at"], ended_at_utc=ended.isoformat(), wall_time_s=elapsed
        ),
        task_clock_reference=dict(
            clock="time.monotonic_ns",
            origin_ns=clock["started_ns"],
            utc_origin=clock["started_at"],
            scope="runner_entry",
        ),
        runner_identity=dict(
            entrypoint=CLI,
            pid=clock["pid"],
            python=clock["python"],
            started_monotonic_ns=clock["started_ns"],
            source_references=[
                dict(path=p, sha256=file_hash(ROOT / p)) for p in [*OWNED, TEST, SPEC]
            ],
        ),
        owned_statement_coverage=deepcopy(coverage),
        gate_check_summary=deepcopy(checks),
        health_run=deepcopy(health),
    )


def replay(path: Path) -> Json:
    """Recompute all science and metadata. A new hash cannot hide changed evidence."""
    progress("cold_replay_before")
    try:
        value = json.loads(path.read_bytes())
        require(
            type(value["experiment_id"]) is int and type(value["random_seed"]) is int,
            "integer identity",
        )
        science = synthesize(*load_inputs(ROOT))
        require(value["health_run"]["affects_gate"] is False, "health gate authority")
        phases = value["phase_timings_s"]
        require(bool(phases) and set(phases) <= set(PHASES), "phase schema")
        boundary = 0.0
        for name in PHASES:
            if name in phases:
                phase = phases[name]
                require(
                    phase["start_s"] == boundary
                    and phase["end_s"] >= boundary
                    and phase["duration_s"] == phase["end_s"] - boundary,
                    "phase span drift",
                )
                boundary = phase["end_s"]
        timer = dict(
            started_ns=value["runner_identity"]["started_monotonic_ns"],
            started_at=value["task_clock_reference"]["utc_origin"],
            phases=phases,
            pid=value["runner_identity"]["pid"],
            python=value["runner_identity"]["python"],
        )
        expected = build(
            science,
            value["gate_check_summary"],
            value["owned_statement_coverage"],
            value["health_run"],
            value["run_date"],
            timer,
        )
        require(value == expected, "reduction or contract drift")
        require(
            (path.parent / expected["sidecar_references"][0]["path"]).read_bytes()
            == evidence_bytes(science),
            "sidecar drift",
        )
        require(path.stat().st_size < 10_000_000, "primary size")
        result = dict(passed=True, reproducibility_checksum=checksum(science))
    except (OSError, ValueError, KeyError, TypeError, AttributeError) as error:
        result = dict(passed=False, error=str(error))
    progress("cold_replay_after")
    return result


def main(
    argv: list[str] | None = None, *, started_ns: int | None = None, started_at: str | None = None
) -> int:
    """Qualify a private candidate before the single canonical publication."""
    clock = new_clock(
        time.monotonic_ns() if started_ns is None else started_ns,
        datetime.now(UTC).isoformat() if started_at is None else started_at,
    )
    progress("runner_entry")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--date", default="20261210")
    parser.add_argument("--output", type=Path, default=ROOT / "results" / (NAME + ".json"))
    parser.add_argument("--cold-replay", type=Path)
    args = parser.parse_args(argv)
    if args.cold_replay:
        result = replay(args.cold_replay)
        print(json.dumps(result), flush=True)
        return int(not result["passed"])
    require(len(args.date) == 8 and args.date.isdigit(), "date must be YYYYMMDD")
    raw = args.output.parent / "raw" / NAME / str(clock["started_ns"])
    raw.mkdir(parents=True, exist_ok=True)
    finish(clock, "launch")
    inputs = load_inputs(ROOT)
    finish(clock, "input_load")
    science = synthesize(*inputs)
    finish(clock, "compute")
    require((time.monotonic_ns() - clock["started_ns"]) / 1e9 < 3300, "measurement budget")
    checks, coverage = qualify(raw / "checks")
    finish(clock, "owned_gates")
    require(bool(checks) and all(c["passed"] for c in checks), "owned_gates failed")
    candidate = raw / "candidate.json"
    write_evidence(candidate, science)
    health: Json = dict(ran=[], failed=[], timeouts=[], affects_gate=False)
    write_json(candidate, build(science, checks, coverage, health, args.date, clock))
    checks += artifact_checks(candidate, raw / "artifact_checks")
    finish(clock, "artifact_gates")
    require(
        REQUIRED <= {c["name"] for c in checks} and all(c["passed"] for c in checks),
        "owned_gates failed",
    )
    progress("health_run_before")
    health = health_run(raw / "health")
    finish(clock, "health_run")
    write_json(candidate, build(science, checks, coverage, health, args.date, clock))
    final_checks = artifact_checks(candidate, raw / "final_checks")
    require(all(c["passed"] for c in final_checks), "final artifact checks failed")
    checks += final_checks
    finish(clock, "publication")
    value = build(science, checks, coverage, health, args.date, clock)
    require(value["sixteen_benchmark_synthesis_ready_score"] == 1, "publication not ready")
    write_evidence(args.output, science)
    require(len(json.dumps(value).encode()) < 10_000_000, "primary size")
    write_json(args.output, value)
    require(args.output.stat().st_size < 10_000_000, "primary size")
    progress("published_" + str(args.output))
    return 0
