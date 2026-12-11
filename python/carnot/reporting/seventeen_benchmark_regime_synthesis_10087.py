"""REQ-V849-SYNTH17-1..6: synthesize published evidence without new labels.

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

from carnot.reporting import sixteen_benchmark_regime_synthesis_10073 as previous
from carnot.reporting.eleven_benchmark_regime_synthesis_9963 import (
    CONTROL,
    METRICS,
    PRIMARY,
    Z95,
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
    panel_keys,
    pinned_json,
)
from carnot.testing.code_importers import code_importers

Json = dict[str, Any]
ROOT = Path(__file__).resolve().parents[3]
NAME = "experiment_10087_v849_seventeen_benchmark_regime_synthesis"
CLI = f"scripts/experiments/{NAME}.py"
TEST = "tests/python/test_v849_seventeen_benchmark_regime_synthesis_10087.py"
SPEC = "openspec/capabilities/v849-seventeen-benchmark-regime-synthesis-10087/spec.md"
OWNED = ["python/carnot/reporting/seventeen_benchmark_regime_synthesis_10087.py", CLI]
ROSTER = deepcopy(previous.ROSTER) + [
    dict(
        benchmark="ragtruth",
        dataset="RAGTruth Data2txt",
        experiment_id=10086,
        sample_size=180,
        regime=REGIMES[0],
        L_pad=1024,
        path="results/experiment_10086_v849_ragtruth_data2txt_decision_audit.json",
        sha256="sha256:46842a5ccb504a4b198ac7ecdf407628865bc620e065e04c608f12ee22d9ae8a",
    )
]
EXTRAS = deepcopy(previous.EXTRAS) + [
    dict(
        experiment_id=10078,
        path="results/experiment_10078_v849_zero_shift_chunked1024_runtime.json",
        sha256="sha256:e65650af6f3311284f2046f54c47fc395d50eb50ee1bfcb1b3c682ac6026dba2",
    )
]
REFERENCE = dict(
    experiment_id=10073,
    path="results/experiment_10073_v848_sixteen_benchmark_regime_synthesis.json",
    sha256="sha256:bae276b244a01ef24d8f9ab3504f58f5a2c053b7114ffeb92d6b57d2b778c82b",
)
SUMMARY_PINS = [
    dict(
        path="results/raw/experiment_10086_v849_ragtruth_data2txt_decision_audit/sidecars/"
        "conformal_8f720228272adaece3b499e7d5e324c7c9545ca125ded5fd6a23e9a16295c345.json",
        sha256="sha256:f8af432bd0fb3fc138e5bedad768a168386aeeafdf7635383a6e723de4e14838",
    ),
    dict(
        path="results/raw/experiment_10086_v849_ragtruth_data2txt_decision_audit/sidecars/"
        "span_fdc0fe928a534ab7c766faf329b16f78dd61024a467bb8ee365ed11b66a0ed37.json",
        sha256="sha256:b0fcb6e8656b3b588bdad4e58dfa997c9a473548f54f360a4adadb10aecfb63c",
    ),
]
FAMILIES = {
    "HaluEval": ["general", "dialogue", "qa", "summ"],
    "lettucedetect": ["readme", "tool", "acl", "wiki", "codeagent"],
    "RAGTruth": ["ragtruth"],
    "FEVER": ["fever", "nlifever"],
    "Math": ["prmbench", "gsmplus"],
    "MCQA": ["mmlupro", "ai2science"],
    "TruthfulQA": ["truthfulqa"],
}
LANES = (*previous.LANES, "cfc_pac", "caelum")
REQUIRED = previous.REQUIRED.copy()
PHASES = previous.PHASES


def progress(message: str) -> None:
    """Flush each phase so a supervisor can detect progress."""
    print(f"[exp10087] {datetime.now(UTC).isoformat()} phase={message}", flush=True)


def load_inputs(root: Path) -> tuple[list[Json], list[Json], list[Json]]:
    """Read fixed published files. Never follow evaluator or item references."""
    progress("authentication_before")
    audits, refs, extras = [], [], []
    for pin in [*ROSTER, *EXTRAS, REFERENCE]:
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
                value["label_access_count"] == 0
                and value.get("evaluator_vault_opened", False) is False,
                "source label boundary",
            )
            extras.append(value)
        progress(f"authenticated_{pin['experiment_id']}")
    for pin in SUMMARY_PINS:
        tables = pinned_json(root, pin)
        audits[-1].update({k: aggregate(v) for k, v in tables.items() if k != "token_span_rows"})
        progress("authenticated_summary_" + Path(pin["path"]).name)
    audits[-1]["cgm_secondary_contrast"] = audits[-1]["secondary_cgm_summary"]
    audits[-1]["combined_rich_fusion_contrast"] = audits[-1]["combined_rich_fusion_summary"]
    progress("authentication_after")
    return audits, refs, extras


def pool_contrasts(audits: list[Json], treatment: str, control: str) -> Json:
    """Use the exact paired control. Keep missing effects and measured losses."""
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


def frontier_panels(audits: list[Json]) -> tuple[Json, list[Json]]:
    """Count measured method keys. A prose mention does not establish a trial."""
    cells = []
    aliases: dict[str, tuple[str, ...]] = {lane: (lane,) for lane in LANES}
    aliases.update(scrc_i=("scrc",), bb_crc=("bb_crc", "bbcrc"))
    for entry, audit in zip(ROSTER, audits, strict=True):
        panels = {
            k: aggregate(v)
            for k, v in audit.items()
            if isinstance(v, dict)
            and not k.endswith("reference")
            and any(
                s in k
                for s in (
                    *LANES,
                    "conformal",
                    "tail_risk",
                    "certification",
                    "crc_feasibility",
                    "eclosure",
                    "scrc",
                )
            )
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
    return dict(
        method_available_k={lane: sum(c["methods"][lane] for c in cells) for lane in LANES},
        cells=[dict(benchmark=c["benchmark"], methods=c["methods"]) for c in cells],
        evidence_section="certification",
        target_certificate_claimed=False,
        caveat="Conditional accepted error, wrong-submission loss, tail loss, and set coverage have different scopes.",
    ), cells


def synthesize(audits: list[Json], refs: list[Json], extras: list[Json]) -> Json:
    """Extend the authenticated V848 reduction once. Keep secondary results separate."""
    progress("meta_synthesis_before")
    science = previous.synthesize(audits[:16], refs[:16], extras[:3])
    require(
        checksum(science) == extras[4]["reproducibility_checksum"], "V848 reference reduction drift"
    )
    rag = audits[-1]
    normalized = dict(rag)
    normalized["online_bootstrap_contrasts"] = rag["shifted_self_learning_audit_summary"][
        "contrasts"
    ]
    normalized["pure_cal_normalized_fst_cp"] = dict(
        arms={
            arm: rag["conformal_certification_summary"]["arms"][arm]["lanes"]["fst_cp"]
            for arm in (PRIMARY, CONTROL)
        }
    )
    row = extract(normalized, ROSTER[-1])
    row["L_pad"] = 1024
    rows = science["rows"] + [row]
    require(len(rows) == 17 and sum(r["sample_size"] for r in rows) == 4760, "roster size")
    progress("DerSimonian_Laird_before")
    primary = pooled(rows)
    fusion = pool_contrasts(audits, "combined_rich", CONTROL)
    cgm = pool_contrasts(audits, "cgm_semantic_energy", "cgm_prob_control")
    require(fusion["available_k"] == 15 and cgm["available_k"] == 6, "secondary roster")
    strata = {
        regime: dict(
            benchmarks=[r["benchmark"] for r in rows if r["regime"] == regime],
            pooled=pooled([r for r in rows if r["regime"] == regime]),
        )
        for regime in REGIMES
    }
    require(all(len(g["benchmarks"]) >= 2 for g in strata.values()), "singleton Mycelium stratum")
    families = {
        family: dict(
            k=len(names),
            benchmarks=names,
            pooled=pooled([r for r in rows if r["benchmark"] in names]),
            independent_replication_claimed=False,
        )
        for family, names in FAMILIES.items()
    }
    progress("DerSimonian_Laird_after")
    transfers = science.pop("transfer_matrix_16x16_summary")
    keys = [r["benchmark"] for r in rows]
    for cells in transfers["matrix"].values():
        cells["ragtruth"] = []
    transfers["matrix"]["ragtruth"] = {name: [] for name in keys}
    for arm, metrics in row["zero_shot_transfer_scores"].items():
        source = arm.removeprefix("frozen_").split("_")[0]
        require(source in keys and source != "ragtruth", "unknown transfer source")
        transfers["matrix"][source]["ragtruth"].append(dict(arm=arm, metrics=metrics))
        transfers["observed_arm_count"] += 1
    transfers.update(
        source_axis=keys,
        target_axis=keys,
        measured_direction_count=sum(
            bool(cell) for cells in transfers["matrix"].values() for cell in cells.values()
        ),
    )
    science["evidence"]["online"][row["regime"]].append(
        dict(
            benchmark="ragtruth",
            arm_metrics=row["online_arm_metrics"],
            contrasts=row["online_bootstrap_contrasts"],
            shifted_learning_summary=aggregate(rag["shifted_self_learning_audit_summary"]),
        )
    )
    science["online_learning_regime_summary"][row["regime"]].append(
        dict(
            benchmark="ragtruth",
            contrast_count=len(row["online_bootstrap_contrasts"]),
            evidence_section="online",
        )
    )
    for key in ("online_arm_metrics", "online_bootstrap_contrasts", "zero_shot_transfer_scores"):
        row.pop(key)
    cert, cert_details = frontier_panels(audits)
    science["evidence"]["certification"] = cert_details
    span = science.pop("span_and_ebh_fdr_synthesis")
    span["corpora"].append(
        dict(
            benchmark="ragtruth",
            citeguard_available=True,
            smoothed_available=True,
            betting_ebh_available=True,
        )
    )
    span.update(
        corpus_count=5,
        frontier_summary=cert,
        severity_evident_vs_subtle_summary=aggregate(rag["severity_evident_vs_subtle_summary"]),
        severity_groups_share_faithful_controls=True,
        severity_scope="Source tags. Evident takes precedence for mixed tags. Both groups reuse faithful controls.",
        fdr_pooling_performed=False,
        caveat="The five corpora use different span families and error budgets. Keep their FDR evidence separate.",
    )
    science["evidence"]["span"].append(
        dict(
            benchmark="ragtruth",
            panels={"token_span_and_fdr_summary": aggregate(rag["token_span_and_fdr_summary"])},
        )
    )
    runtime = science.pop("length_regime_and_4cell_causal_factorial_summary")
    prior_length = {
        k: runtime.pop(k) for k in ("regimes", "accepted_coverage_delta_1024_minus_512")
    }
    runtime.update(
        prior_v848_padding_groups=prior_length,
        regimes={},
        qualified_c2_runtime_config=aggregate(extras[3]["qualified_runtime_config"]),
        c2_parity_summary=aggregate(extras[3]["parity_summary"]),
        cpu_fp32_reference_c2_vs_c3_summary=aggregate(
            extras[3]["cpu_fp32_reference_c2_vs_c3_summary"]
        ),
        ragtruth_prior_runtime_transfer=aggregate(rag["sixteen_source_transfer_summary"]),
        c2_more_accurate_than_c3_claimed=False,
        domain_runtime_confounded=True,
        interpretation="C2 equals C0 on matched short inputs. C2 and C3 both differ from CPU fp32. No accuracy ordering is established.",
    )
    for name in ("C0", "C3", "C2"):
        group = [
            r
            for r in rows
            if ("C2" if r["benchmark"] == "ragtruth" else "C0" if r["L_pad"] == 512 else "C3")
            == name
        ]
        runtime["regimes"][name] = dict(
            k=len(group),
            L_pad=512 if name == "C0" else 1024,
            n_batch=1024 if name == "C3" else 512,
            n_ubatch=1024 if name == "C3" else 512,
            sample_size=sum(r["sample_size"] for r in group),
            benchmarks=[r["benchmark"] for r in group],
            pooled=pooled(group),
            independent_runtime_replication_claimed=False,
        )
    science["scientific_limitations"] += [
        "RAGTruth is a third grounded provenance family. It has one benchmark. Zero singleton counts refer only to Mycelium typology groups.",
        "FEVER, Math, and MCQA groups are task families. Their members can have different source collections. Family strata do not establish statistical independence.",
        "The sole C2 benchmark confounds runtime with domain. Runtime and source-family pools are descriptive.",
        "Evident and Subtle use source severity tags. They share faithful controls and are not disjoint TEST replications.",
        "C2 has no exact CPU fp32 logit agreement. The CPU audit does not establish that C2 is more accurate than C3.",
        "Severity-aware CTRC, CFC-PAC, and CAELUM retain published assumptions. Empty acceptance does not certify conditional risk.",
    ]
    science.pop("conformal_scrc_ctrc_bbcrc_ecrc_bcea_certification_summary")
    science.update(
        benchmark_count=17,
        total_sealed_test_items=4760,
        authenticated_audit_references=refs,
        authenticated_causal_and_cost_references=[dict(p, authenticated=True) for p in EXTRAS],
        authenticated_v848_reference=dict(REFERENCE, authenticated=True),
        authenticated_summary_sidecar_references=[
            dict(p, authenticated=True) for p in SUMMARY_PINS
        ],
        primary_pooled_summary=primary,
        combined_rich_fusion_meta_summary=fusion,
        secondary_cgm_pooled_summary=cgm,
        mycelium_regime_stratification=strata,
        independent_provenance_family_stratification=families,
        cross_runtime_c0_c2_c3_summary=runtime,
        span_and_severity_synthesis=span,
        leave_one_benchmark_out_summary=[
            dict(omitted=r["benchmark"], pooled=pooled([x for x in rows if x is not r]))
            for r in rows
        ],
        transfer_matrix_17x17_summary=transfers,
        rows=rows,
        per_unit_rows=deepcopy(rows),
    )
    progress("meta_synthesis_after")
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
                "tests/python/test_v848_sixteen_benchmark_regime_synthesis_10073.py",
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
        experiment_id=10087,
        task_id="exp10087-seventeen-benchmark-regime-synthesis",
        milestone="2026.12.849",
        run_date=date,
        gate_policy="current_milestone_only_v1",
        random_seed=10087,
        reproducibility_checksum=checksum(science),
        verdict_class=verdict,
        honest_verdict=f"complete_{verdict}_v849_seventeen_benchmark_regime_synthesis"
        if ready
        else "disqualified_v849_owned_checks",
        seventeen_benchmark_synthesis_ready_score=int(ready),
        inference_substrate="no_model_load_v849_sealed_aggregate_synthesis",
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
    parser.add_argument("--date", default="20261211")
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
    require(value["seventeen_benchmark_synthesis_ready_score"] == 1, "publication not ready")
    write_evidence(args.output, science)
    require(len(json.dumps(value).encode()) < 10_000_000, "primary size")
    write_json(args.output, value)
    require(args.output.stat().st_size < 10_000_000, "primary size")
    progress("published_" + str(args.output))
    return 0
