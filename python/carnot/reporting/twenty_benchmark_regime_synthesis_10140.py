"""REQ-V853-SYNTH20-1..6: pool sealed aggregate effects without new label access.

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

from carnot.reporting import nineteen_benchmark_regime_synthesis_10115 as previous
from carnot.reporting.eleven_benchmark_regime_synthesis_9963 import (
    CONTROL,
    METRICS,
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
    PHASES,
    REGIMES,
    verifier_check,
)
from carnot.reporting.sixteen_benchmark_regime_synthesis_10073 import (
    REQUIRED,
    aggregate,
    contrast,
    pinned_json,
)
from carnot.testing.code_importers import code_importers

Json = dict[str, Any]
ROOT = Path(__file__).resolve().parents[3]
NAME = "experiment_10140_v853_twenty_benchmark_regime_synthesis"
CLI = f"scripts/experiments/{NAME}.py"
TEST = "tests/python/test_v853_twenty_benchmark_regime_synthesis_10140.py"
SPEC = "openspec/capabilities/v853-twenty-benchmark-synthesis-10140/spec.md"
OWNED = ["python/carnot/reporting/twenty_benchmark_regime_synthesis_10140.py", CLI]
MMLU: Json = dict(
    experiment_id=10137,
    path="results/experiment_10137_v853_mmlu_decision_audit.json",
    sha256="sha256:b50d24794431aab24d02a02c098daa0364d5da1987c9ee099db9977dbfdf1044",
    benchmark="mmlu",
    dataset="cais/mmlu",
    sample_size=300,
    regime="step/expert reasoning",
    L_pad=1024,
)
NEW_EXTRAS: list[Json] = [
    dict(
        experiment_id=10138,
        path="results/experiment_10138_v853_mmlu_c2_complete_cost.json",
        sha256="sha256:b58b490a26a6fa7b7ce192efd210d06a84dfea6dcf4d12adedd29ccf6e93e21d",
    ),
    dict(
        experiment_id=10120,
        path="results/experiment_10120_v852_ragtruth_summary_rust_parity.json",
        sha256="sha256:0407a10c56ec829a9bcb907990d2d93767ee95fed9396a08abbc53bdfc52c568",
    ),
    dict(
        experiment_id=10121,
        path="results/experiment_10121_v852_ragtruth_qa_rust_parity.json",
        sha256="sha256:0bda2f11ae0b2adca58fc5ea78dd7f98eb530749f52f0c7d362c4d4625d07e0c",
    ),
    dict(
        experiment_id=10139,
        path="results/experiment_10139_v853_mmlu_rust_parity.json",
        sha256="sha256:1fa269387aef99533d9a1eba10f222a248267c1d043c2ff161dc283bf8a4d922",
    ),
    dict(
        experiment_id=10115,
        path="results/experiment_10115_v851_nineteen_benchmark_regime_synthesis.json",
        sha256="sha256:01ffb23723d41a43714429082b9d110fda751d75b1d686a12d97ed66dfbbc92d",
    ),
]
ROSTER = [*previous.ROSTER, MMLU]
INPUT_PINS = [
    *previous.ROSTER,
    *previous.EXTRAS,
    previous.REFERENCE,
    previous.V849_REFERENCE,
    *previous.SUMMARY_PINS,
    MMLU,
    *NEW_EXTRAS,
]


def progress(message: str) -> None:
    """Flush boundaries so the process supervisor can see active work."""
    print(f"[exp10140] {datetime.now(UTC).isoformat()} phase={message}", flush=True)


def load_inputs(root: Path) -> tuple[list[Json], list[Json], list[Json]]:
    """Read fixed published aggregates. Source references never authorize vault reads."""
    progress("sha256_audit_load_before")
    audits, refs, extras = previous.load_inputs(root)
    for pin in [MMLU, *NEW_EXTRAS]:
        value = pinned_json(root, pin)
        require(
            type(value["experiment_id"]) is int and value["experiment_id"] == pin["experiment_id"],
            "source identity",
        )
        require(value["verdict_class"] in ("positive", "null"), "source qualification")
        if pin == MMLU:
            require(value["test_item_count"] == 300, "source sample size")
            value["online_bootstrap_contrasts"] = value["shifted_self_learning_audit_summary"][
                "contrasts"
            ]
            value["cgm_secondary_contrast"] = value["secondary_cgm_summary"]
            value["combined_rich_fusion_contrast"] = value["combined_rich_fusion_summary"]
            audits.append(value)
            refs.append(dict(pin, authenticated=True))
        else:
            require(
                value.get("label_access_count", value.get("test_label_access_count")) == 0
                and value.get("evaluator_vault_opened", False) is False
                and value.get("evaluator_vault_unopened", True) is True,
                "source label boundary",
            )
            extras.append(value)
        progress(f"authenticated_{pin['experiment_id']}")
    progress("sha256_audit_load_after")
    return audits, refs, extras


def pool_contrasts(audits: list[Json], treatment: str, control: str) -> Json:
    """Missing paired effects stay missing. Preserve all source interval widths."""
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


def synthesize(audits: list[Json], refs: list[Json], extras: list[Json]) -> Json:
    """Extend the authenticated nineteen benchmark reduction. Keep descriptive limits visible."""
    progress("DerSimonian_Laird_before")
    science = previous.synthesize(audits[:19], refs[:19], extras[:9])
    require(checksum(science) == extras[-1]["reproducibility_checksum"], "V851 reduction drift")
    sources = {a["experiment_id"]: a for a in extras}
    row = extract(audits[-1], MMLU)
    row["L_pad"] = 1024
    transfers = science["evidence"]["transfer_matrix"]
    rows = science["rows"]
    rows.append(row)
    for targets in transfers["matrix"].values():
        targets["mmlu"] = []
    transfers["matrix"]["mmlu"] = {r["benchmark"]: [] for r in rows}
    for arm, metrics in row["zero_shot_transfer_scores"].items():
        source = arm.removesuffix("_localized_transfer")
        source = {"ragtruth_data2txt": "ragtruth"}.get(source, source)
        require(source in transfers["matrix"] and source != "mmlu", "unknown transfer source")
        transfers["matrix"][source]["mmlu"].append(dict(arm=arm, metrics=metrics))
        transfers["observed_arm_count"] += 1
        progress("transfer_" + source)
    for field in ("online_arm_metrics", "online_bootstrap_contrasts", "zero_shot_transfer_scores"):
        row.pop(field)
    transfers.update(
        source_axis=[r["benchmark"] for r in rows],
        target_axis=[r["benchmark"] for r in rows],
        measured_direction_count=sum(
            bool(c) for t in transfers["matrix"].values() for c in t.values()
        ),
    )
    require(len(rows) == 20 and sum(r["sample_size"] for r in rows) == 5420, "roster size")
    fusion = pool_contrasts(audits, "combined_rich", CONTROL)
    cgm = pool_contrasts(audits, "cgm_semantic_energy", "cgm_prob_control")
    require(fusion["available_k"] == 18 and cgm["available_k"] == 9, "secondary roster")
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
                if r["benchmark"].startswith("ragtruth") or r["benchmark"] == "mmlu"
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
    require(counts == dict(C0=13, C3=3, C2=4), "runtime counts")
    science["evidence"]["leave_one_out"] = [
        dict(omitted=r["benchmark"], pooled=pooled([x for x in rows if x is not r])) for r in rows
    ]
    cost = dict(
        benchmarks=[
            dict(
                experiment_id=i,
                dataset_family=family,
                source_verdict=sources[i]["verdict_class"],
                latency=aggregate(sources[i]["complete_service_latency_summary"]),
                complete_service_cost=aggregate(sources[i].get("complete_service_cost_summary")),
                amdahl=aggregate(sources[i]["amdahl_ceiling_summary"]),
                gpu_memory=aggregate(sources[i]["gpu_memory_summary"]),
                c2_vs_c3_comparisons=aggregate(sources[i]["c2_vs_c3_cost_comparison"]),
            )
            for i, family in ((10106, "RAGTruth"), (10138, "cais/mmlu"))
        ],
        dataset_family_count=2,
        affects_gate=False,
        local_speedup_claimed=False,
        scope="Different corpora and answer lengths. Costs do not identify a causal runtime benefit.",
    )
    binaries = []
    for i in (10093, 10120, 10121, 10139):
        a = sources[i]
        binaries.append(
            dict(
                experiment_id=i,
                source_verdict=a["verdict_class"],
                head_count=a["head_count"],
                token_head_count=a.get("token_head_count", 0),
                item_count=a["item_count"],
                parity_summary=aggregate(a["parity_summary"]),
                decision_agreement_exact=a.get(
                    "decision_agreement_exact", a.get("decision_agreement_rate") == 1.0
                ),
                max_abs_parity_diff_overall=a["max_abs_parity_diff_overall"],
                binary_reference=a.get("rust_binary_reference"),
                native_receipt=aggregate(a["native_receipt"]),
                unsafe_block_count=a["unsafe_block_count"],
            )
        )
        progress(f"rust_parity_{i}")
    parity = dict(
        binaries=binaries,
        binary_count=4,
        affects_gate=False,
        local_speedup_claimed=False,
        scope="Authenticated source parity. No native binary runs in this synthesis.",
        historical_disqualified_receipts=[
            dict(experiment_id=10107, verdict_class=sources[10107]["verdict_class"])
        ],
    )
    external = deepcopy(sources[10138]["external_hw_rust_map"])
    for mapping in external:
        mapping.update(
            checked_on="2026-12-12",
            synthesis_experiment_id=10140,
            local_evidence_experiments=[10106, 10138, 10093, 10120, 10121, 10139],
            verification_method="Primary web read on 2026-12-12. Local operation mapping is an inference.",
            local_speedup=None,
            local_speedup_claim=False,
        )
    science.update(
        benchmark_count=20,
        total_sealed_test_items=5420,
        authenticated_audit_references=refs,
        authenticated_v851_reference=dict(NEW_EXTRAS[-1], authenticated=True),
        authenticated_v853_runtime_references=[
            dict(p, authenticated=True) for p in NEW_EXTRAS[:-1]
        ],
        standalone_meta_summary=pooled(rows),
        combined_rich_meta_summary=fusion,
        cgm_meta_summary=cgm,
        native_c2_cost_comparison_summary=cost,
        rust_parity_integration_summary=parity,
        external_hw_rust_map=external,
        runtime_stratum_counts=counts,
        requested_runtime_stratum_counts=dict(C0=13, C3=3, C2=4),
        runtime_count_discrepancy=None,
        c2_dataset_families=["RAGTruth", "cais/mmlu"],
        c2_dataset_family_count=2,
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
        "Exp10107 failed its source row lint. Exp10120 supplies qualified summary parity.",
        "External operation maps establish no local hardware speedup.",
    ]
    progress("DerSimonian_Laird_after")
    return science


def command(name: str, argv: list[str], raw: Path, timeout: float = 200) -> Json:
    """Use the existing process supervisor for heartbeat output and child cleanup."""
    progress(name + "_before")
    result = prior_command(name, argv, raw, timeout)
    progress(name + "_after")
    return result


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
        experiment_id=10140,
        task_id="exp10140-twenty-benchmark-regime-synthesis",
        milestone="2026.12.853",
        run_date=date,
        gate_policy="current_milestone_only_v1",
        random_seed=10140,
        reproducibility_checksum=checksum(science),
        verdict_class=verdict,
        honest_verdict=f"complete_{verdict}_v853_twenty_benchmark_regime_synthesis"
        if ready
        else "disqualified_v853_owned_checks",
        twenty_benchmark_synthesis_ready_score=int(ready),
        inference_substrate="no_model_load_v853_sealed_aggregate_synthesis",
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
        twenty_by_twenty_transfer_reference=dict(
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
    argv: list[str] | None = None,
    *,
    started_ns: int | None = None,
    started_at: str | None = None,
    phase_timings: Json | None = None,
) -> int:
    """Qualify a private candidate before the single canonical publication."""
    clock = new_clock(
        time.monotonic_ns() if started_ns is None else started_ns,
        datetime.now(UTC).isoformat() if started_at is None else started_at,
    )
    clock["phases"] = {} if phase_timings is None else phase_timings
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
    require(value["twenty_benchmark_synthesis_ready_score"] == 1, "publication not ready")
    write_evidence(args.output, science)
    require(len(json.dumps(value).encode()) < 10_000_000, "primary size")
    write_json(args.output, value)
    require(args.output.stat().st_size < 10_000_000, "primary size")
    progress("published_" + str(args.output))
    return 0
