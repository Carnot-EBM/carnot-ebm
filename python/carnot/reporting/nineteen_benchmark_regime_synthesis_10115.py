"""REQ-V851-SYNTH-1..6: synthesize sealed aggregates without new label access.

Related cohorts can share errors. These pools do not establish independent replication.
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
from typing import Any

from coverage import Coverage

from carnot.reporting import seventeen_benchmark_regime_synthesis_10087 as previous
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
    write_json,
)
from carnot.reporting.fourteen_benchmark_regime_synthesis_10031 import (
    REGIMES,
    verifier_check as unified_verifier_check,
)
from carnot.reporting.sixteen_benchmark_regime_synthesis_10073 import (
    aggregate,
    contrast,
    pinned_json,
)
from carnot.testing.code_importers import code_importers

Json = dict[str, Any]
ROOT = Path(__file__).resolve().parents[3]
NAME = "experiment_10115_v851_nineteen_benchmark_regime_synthesis"
CLI = f"scripts/experiments/{NAME}.py"
TEST = "tests/python/test_v851_nineteen_benchmark_regime_synthesis_10115.py"
SPEC = "openspec/capabilities/v851-nineteen-benchmark-synthesis-10115/spec.md"
OWNED = ["python/carnot/reporting/nineteen_benchmark_regime_synthesis_10115.py", CLI]
REFERENCE = deepcopy(previous.REFERENCE)
REQUIRED = previous.REQUIRED.copy()
PHASES = previous.PHASES
V849_REFERENCE = {
    "experiment_id": 10087,
    "path": "results/experiment_10087_v849_seventeen_benchmark_regime_synthesis.json",
    "sha256": "sha256:d8099a22d27330fda928546463b5200b33f58b04967860821e97f2a37b7d4cf7",
}
ROSTER = deepcopy(previous.ROSTER) + [
    {
        "experiment_id": 10100,
        "path": "results/experiment_10100_v850_ragtruth_summary_decision_audit.json",
        "sha256": "sha256:732346c4330ae51469fb122019d9bfeffe73c3758ab69d451f4e7c7c63dadad2",
        "benchmark": "ragtruth_summary",
        "dataset": "RAGTruth Summary",
        "sample_size": 180,
        "regime": "grounded long-form synthesis",
        "L_pad": 1024,
    },
    {
        "experiment_id": 10114,
        "path": "results/experiment_10114_v851_ragtruth_qa_decision_audit.json",
        "sha256": "sha256:dc7bcb037de2253b7031a06701a6d5ccc5fefb34fab11b7d1b2842526911a85c",
        "benchmark": "ragtruth_qa",
        "dataset": "RAGTruth QA",
        "sample_size": 180,
        "regime": "grounded QA/fact/contradiction",
        "L_pad": 1024,
    },
]
EXTRAS = deepcopy(previous.EXTRAS) + [
    {
        "experiment_id": 10093,
        "path": "results/experiment_10093_v850_ragtruth_data2txt_rust_parity.json",
        "sha256": "sha256:00c37d8bada0d50fe0fc5b0c0f76b4789546fc50c068abce2b41c40221d0be29",
    },
    {
        "experiment_id": 10106,
        "path": "results/experiment_10106_v851_ragtruth_data2txt_c2_complete_cost.json",
        "sha256": "sha256:26ee7459b3117fad35972eaf86e1e5c121717fe88368b80e0f7977317b5c6b0d",
    },
    {
        "experiment_id": 10107,
        "path": "results/experiment_10107_v851_ragtruth_summary_rust_parity.json",
        "sha256": "sha256:7a56b4602076fb304b36f500037bc49763a3f3c516a74c73f0e93b376b243979",
    },
]
SUMMARY_PINS = deepcopy(previous.SUMMARY_PINS) + [
    {
        "path": "results/raw/experiment_10100_v850_ragtruth_summary_decision_audit/sidecars/conformal_0380897c571ceb6f7af6263320faa7f30c861adeb27c0e49001bd62155c1e8e3.json",
        "sha256": "sha256:18d890bb03a0d1e65dd642cc77411ae4f97c5fdafe564b2ee3d2ded5e20af714",
    },
    {
        "path": "results/raw/experiment_10100_v850_ragtruth_summary_decision_audit/sidecars/span_c44b59cdccfe62debbe8dea67dc1e0bc4ee2d06292be4ad3326afb9cccd53d0f.json",
        "sha256": "sha256:52a1b189cf5b085dfec8dfe689041a42871365add9df98605b840ecf227538ae",
    },
    {
        "path": "results/raw/experiment_10114_v851_ragtruth_qa_decision_audit/sidecars/conformal_05dae5f88b94c8440c34e7f5723353ea8365a46522dfb70ffbe2037e73564c51.json",
        "sha256": "sha256:ade9abe6b422071906ed60c1429f778d2082178be38a33efbf958e19146d6828",
    },
    {
        "path": "results/raw/experiment_10114_v851_ragtruth_qa_decision_audit/sidecars/span_291cb5d5a2df1b95b05effc800866116c34f2c4e4648258d526a0a616db992bc.json",
        "sha256": "sha256:41f60b01fad0bf3418963fe3dba041db6bcff713c302fd9db469394271d7cc91",
    },
]


def progress(message: str) -> None:
    """Flush each phase boundary for the process supervisor."""
    print(f"[exp10115] {datetime.now(UTC).isoformat()} phase={message}", flush=True)


def load_inputs(root: Path) -> tuple[list[Json], list[Json], list[Json]]:
    """Read fixed audit files and aggregate tables. Never follow vault references."""
    progress("authentication_before")
    audits, refs, extras = [], [], []
    for pin in [*ROSTER, *EXTRAS, REFERENCE, V849_REFERENCE]:
        value = pinned_json(root, pin)
        require(
            type(value["experiment_id"]) is int and value["experiment_id"] == pin["experiment_id"],
            "source identity",
        )
        if "sample_size" in pin:
            require(value["verdict_class"] in ("positive", "null"), "source qualification")
            require(
                value.get("test_sample_size", value.get("test_item_count")) == pin["sample_size"],
                "source sample size",
            )
            audits.append(value)
            refs.append(dict(pin, authenticated=True))
        else:
            require(
                value.get("label_access_count", value.get("test_label_access_count")) == 0
                and value.get("evaluator_vault_opened", False) is False,
                "source label boundary",
            )
            extras.append(value)
        progress(f"authenticated_{pin['experiment_id']}")
    for index, pin in enumerate(SUMMARY_PINS):
        tables = pinned_json(root, pin)
        audit = audits[16 + index // 2]
        audit.update({k: aggregate(v) for k, v in tables.items() if k != "token_span_rows"})
        progress("authenticated_summary_" + str(index))
    for audit in audits[16:]:
        audit["cgm_secondary_contrast"] = audit["secondary_cgm_summary"]
        audit["combined_rich_fusion_contrast"] = audit["combined_rich_fusion_summary"]
    progress("authentication_after")
    return audits, refs, extras


def pool_contrasts(audits: list[Json], treatment: str, control: str) -> Json:
    """Retain paired effects and missing measurements for each named method."""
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


def span_pool(audits: list[Json]) -> Json:
    """Pool within-context ranking effects. Keep FDR evidence separate."""
    cells = []
    for entry, audit in zip(ROSTER, audits, strict=True):
        key = entry["benchmark"]
        if key not in (
            "readme",
            "acl",
            "wiki",
            "codeagent",
            "ragtruth",
            "ragtruth_summary",
            "ragtruth_qa",
        ):
            continue
        treatment = {
            "ragtruth_summary": "token_critical_attribution",
            "ragtruth_qa": "token_rank_gap_attribution",
        }.get(key, "token_contrastive_energy")
        if key == "readme":
            panel = audit["token_span_localization_audit"]
            effects = panel["paired_within_item_contrasts"]
        else:
            panel = (
                audit.get(
                    "token_localization_summary",
                    audit.get(
                        "token_span_localization_summary",
                        audit.get("token_span_and_fdr_summary", {}),
                    ),
                )
                or {}
            )
            panel = panel["localization"] if "localization" in panel else panel
            raw = panel["paired_context_contrasts"]
            if isinstance(raw, dict):
                effects = raw
            else:
                effects = {
                    c["metric"]: c["interval"]
                    for c in raw
                    if c["treatment"] == treatment and c["control"] == "token_prob_entropy"
                }
        normalized = {
            m: dict(effects[m], lower=effects[m]["ci95"][0], upper=effects[m]["ci95"][1])
            for m in ("token_auroc", "span_auroc")
        }
        cells.append(
            dict(
                benchmark=key,
                effects=normalized,
                treatment=treatment,
                control="token_prob_entropy",
            )
        )
        progress("span_" + key)
    require(len(cells) == 7, "span roster")
    return dict(
        available_k=7,
        cells=cells,
        pooled={
            m: random_effects([c["effects"][m] for c in cells])
            for m in ("token_auroc", "span_auroc")
        },
        target_certificate_claimed=False,
        fdr_pooling_performed=False,
        scope="Frozen localizers versus probability entropy. Localizers and span families differ across corpora.",
    )


def synthesize(audits: list[Json], refs: list[Json], extras: list[Json]) -> Json:
    """Extend the fixed V849 reduction. Preserve source failures and scope limits."""
    progress("meta_analysis_before")
    science = previous.synthesize(audits[:17], refs[:17], extras[:4] + [extras[-2]])
    require(
        checksum(science) == extras[-1]["reproducibility_checksum"],
        "V849 reference reduction drift",
    )
    rows = science["rows"]
    transfers = science.pop("transfer_matrix_17x17_summary")
    progress("synthesis_19x19_before")
    for audit, entry in zip(audits[17:], ROSTER[17:], strict=True):
        normalized = dict(
            audit,
            online_bootstrap_contrasts=audit["shifted_self_learning_audit_summary"]["contrasts"],
        )
        row = extract(normalized, entry)
        row["L_pad"] = 1024
        name = entry["benchmark"]
        rows.append(row)
        for targets in transfers["matrix"].values():
            targets[name] = []
        transfers["matrix"][name] = {r["benchmark"]: [] for r in rows}
        for arm, metrics in row["zero_shot_transfer_scores"].items():
            source = arm.removeprefix("frozen_").rsplit("_", 2)[0]
            source = {"ragtruth_data2txt": "ragtruth"}.get(source, source)
            require(source in transfers["matrix"] and source != name, "unknown transfer source")
            transfers["matrix"][source][name].append(dict(arm=arm, metrics=metrics))
            transfers["observed_arm_count"] += 1
        for field in (
            "online_arm_metrics",
            "online_bootstrap_contrasts",
            "zero_shot_transfer_scores",
        ):
            row.pop(field)
        progress("synthesis_19x19_" + name)
    transfers.update(
        source_axis=[r["benchmark"] for r in rows],
        target_axis=[r["benchmark"] for r in rows],
        measured_direction_count=sum(
            bool(c) for targets in transfers["matrix"].values() for c in targets.values()
        ),
    )
    progress("synthesis_19x19_after")
    require(len(rows) == 19 and sum(r["sample_size"] for r in rows) == 5120, "roster size")
    primary = pooled(rows)
    fusion = pool_contrasts(audits, "combined_rich", CONTROL)
    cgm = pool_contrasts(audits, "cgm_semantic_energy", "cgm_prob_control")
    require(fusion["available_k"] == 17 and cgm["available_k"] == 8, "secondary roster")
    strata = {
        regime: dict(
            benchmarks=[r["benchmark"] for r in rows if r["regime"] == regime],
            pooled=pooled([r for r in rows if r["regime"] == regime]),
        )
        for regime in REGIMES
    }
    runtime = science["cross_runtime_c0_c2_c3_summary"]
    for name in ("C0", "C3", "C2"):
        group = [
            r
            for r in rows
            if (
                "C2"
                if r["benchmark"].startswith("ragtruth")
                else "C0"
                if r["L_pad"] == 512
                else "C3"
            )
            == name
        ]
        runtime["regimes"][name].update(
            k=len(group),
            benchmarks=[r["benchmark"] for r in group],
            sample_size=sum(r["sample_size"] for r in group),
            pooled=pooled(group),
        )
    counts = {k: g["k"] for k, g in runtime["regimes"].items()}
    severity = dict(
        available_k=3,
        strata={
            label: {
                m: random_effects(
                    [
                        a["severity_evident_vs_subtle_summary"]["strata"][label]["contrast"][m]
                        for a in audits[16:]
                    ]
                )
                for m in METRICS
            }
            for label in ("Evident", "Subtle")
        },
        groups_share_faithful_controls=True,
    )
    cost = dict(
        comparisons=aggregate(extras[5]["c2_vs_c3_cost_comparison"]),
        affects_gate=False,
        native_parity={
            str(a["experiment_id"]): {
                k: aggregate(a[k])
                for k in (
                    "verdict_class",
                    "parity_summary",
                    "decision_agreement_rate",
                    "max_abs_parity_diff_overall",
                )
            }
            for a in (extras[4], extras[6])
        },
        local_speedup_claimed=False,
        scope="Costs use different corpora. Exp10107 retains its source disqualification.",
    )
    science["evidence"].update(
        transfer_matrix=transfers,
        leave_one_out=[
            dict(omitted=r["benchmark"], pooled=pooled([x for x in rows if x is not r]))
            for r in rows
        ],
    )
    for key in (
        "leave_one_benchmark_out_summary",
        "primary_pooled_summary",
        "combined_rich_fusion_meta_summary",
        "secondary_cgm_pooled_summary",
        "span_and_severity_synthesis",
        "independent_provenance_family_stratification",
        "authenticated_v848_reference",
    ):
        science.pop(key)
    science.update(
        benchmark_count=19,
        total_sealed_test_items=5120,
        aggregation_only=True,
        authenticated_audit_references=refs,
        authenticated_causal_and_cost_references=[
            dict(p, authenticated=True, source_verdict=a["verdict_class"])
            for p, a in zip(EXTRAS, extras[:7], strict=True)
        ],
        authenticated_synthesis_references=[
            dict(p, authenticated=True) for p in (REFERENCE, V849_REFERENCE)
        ],
        authenticated_summary_sidecar_references=[
            dict(p, authenticated=True) for p in SUMMARY_PINS
        ],
        standalone_meta_summary=primary,
        combined_rich_meta_summary=fusion,
        cgm_meta_summary=cgm,
        severity_meta_summary=severity,
        span_localization_meta_summary=span_pool(audits),
        c2_vs_c3_cost_integration_summary=cost,
        runtime_stratum_counts=counts,
        requested_runtime_stratum_counts=dict(C0=12, C3=4, C2=3),
        runtime_count_discrepancy="Sealed audits contain C0=13, C3=3, C2=3. Requested counts differ.",
        mycelium_regime_stratification=strata,
        singleton_mycelium_strata_count=sum(len(g["benchmarks"]) == 1 for g in strata.values()),
        singleton_runtime_strata_count=sum(k == 1 for k in counts.values()),
        rows=rows,
        per_unit_rows=deepcopy(rows),
    )
    science["scientific_limitations"] = [
        "Related cohorts can share errors. Pools do not establish independent replication.",
        "Runtime and domain differ together. Runtime pools do not establish causal accuracy effects.",
        "Severity groups reuse faithful controls. They are not independent samples.",
        "Span families differ. The span pool does not establish an FDR guarantee.",
        "Observed runtime counts differ from requested counts.",
        "Exp10107 failed its source row lint. Native parity evidence remains descriptive.",
    ]
    progress("meta_analysis_after")
    return science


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
                "tests/python/test_v849_seventeen_benchmark_regime_synthesis_10087.py",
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
        budget_s=300,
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
        ("positive" if science["standalone_meta_summary"]["auroc"]["ci95"][0] > 0 else "null")
        if ready
        else "disqualified"
    )
    elapsed = max((p["end_s"] for p in clock["phases"].values()), default=0.0)
    ended = datetime.fromisoformat(clock["started_at"]) + timedelta(seconds=elapsed)
    payload = evidence_bytes(science)
    return dict(
        {k: deepcopy(v) for k, v in science.items() if k != "evidence"},
        experiment_id=10115,
        task_id="exp10115-nineteen-benchmark-regime-synthesis",
        milestone="2026.12.851",
        run_date=date,
        gate_policy="current_milestone_only_v1",
        random_seed=10115,
        reproducibility_checksum=checksum(science),
        verdict_class=verdict,
        honest_verdict=f"complete_{verdict}_v851_nineteen_benchmark_regime_synthesis"
        if ready
        else "disqualified_v851_owned_checks",
        nineteen_benchmark_synthesis_ready_score=int(ready),
        inference_substrate="no_model_load_v851_sealed_aggregate_synthesis",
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
        leave_one_out_sensitivity_reference=dict(
            path=NAME + ".evidence.json",
            section="leave_one_out",
            sha256="sha256:" + hashlib.sha256(payload).hexdigest(),
        ),
        transfer_matrix_reference=dict(
            path=NAME + ".evidence.json",
            section="transfer_matrix",
            sha256="sha256:" + hashlib.sha256(payload).hexdigest(),
        ),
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
    parser.add_argument("--date", default="20261212")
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
    require(value["nineteen_benchmark_synthesis_ready_score"] == 1, "publication not ready")
    write_evidence(args.output, science)
    require(len(json.dumps(value).encode()) < 10_000_000, "primary size")
    write_json(args.output, value)
    require(args.output.stat().st_size < 10_000_000, "primary size")
    progress("published_" + str(args.output))
    return 0
