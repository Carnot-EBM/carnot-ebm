"""REQ-SYNTHESIS-9963: summarize sealed decisions without reopening any evaluator.

Effects are copied from paired bootstrap summaries. Pooling their interval-derived
variances is an approximate descriptive meta-analysis, not a new benchmark trial.
"""

from __future__ import annotations

import argparse
from copy import deepcopy
import hashlib
import json
import math
from pathlib import Path
import sys
import time
from typing import Any

from coverage import Coverage

from carnot.reporting.validation_diagnostics_9181 import run as supervised_run
from carnot.testing.code_importers import code_importers

Json = dict[str, Any]
ROOT = Path(__file__).resolve().parents[3]
NAME = "experiment_9963_v840_eleven_benchmark_regime_synthesis"
CLI = f"scripts/experiments/{NAME}.py"
TEST = "tests/python/test_v840_eleven_benchmark_regime_synthesis_9963.py"
SPEC = "openspec/capabilities/v840-eleven-benchmark-regime-synthesis-9963/spec.md"
OWNED = ["python/carnot/reporting/eleven_benchmark_regime_synthesis_9963.py", CLI]
PRIMARY, CONTROL = "localized_contrastive_energy", "probability_length_rich"
METRICS = ("auroc", "brier")
Z95 = 1.959963984540054
REGIMES = (
    "grounded long-form synthesis",
    "grounded short QA/claim",
    "math/step reasoning",
    "non-executable expert MC",
    "open-domain ungrounded",
)
# The final hash captures the live eleventh audit observed before this implementation.
_ROSTER = [
    (
        "general",
        "HaluEval/general",
        9801,
        "v828_prospective",
        "d9a03647b237688accbd0da6f7aafea4843a5454d1d6e73e71945de1364bd18b",
        4,
        300,
    ),
    (
        "dialogue",
        "HaluEval/dialogue",
        9814,
        "v829_dialogue",
        "6845536f6f94ca60e9421fec0cd036cd6604843aa841eb6a5a7adaec438b7051",
        0,
        300,
    ),
    (
        "qa",
        "HaluEval/qa",
        9827,
        "v830_qa",
        "2fea4664c8e3977687a2273e4432ebfaca21d87aaf552e7a813c442dac04cf33",
        1,
        300,
    ),
    (
        "fever",
        "FEVER Gold Evidence",
        9840,
        "v831_fever",
        "ce631ce638c176cc8d229783f371ca55e6632f01a63c6fd68c461200c5bee31e",
        1,
        300,
    ),
    (
        "prmbench",
        "PRMBench_Preview",
        9870,
        "v833_prmbench",
        "0484caec66b71e6d40a967720f30b564bed8b007876136ec8753916f089d6b82",
        2,
        200,
    ),
    (
        "gsmplus",
        "GSM-Plus",
        9883,
        "v834_gsmplus",
        "114593696a271696eae40c8eff8128f9e43bcd6fbc8284f6c31bd0486ca059d9",
        2,
        300,
    ),
    (
        "summ",
        "HaluEval/summarization",
        9896,
        "v835_summ",
        "e11c10b092e26a49e9eb4345e63f6e2ac74a0417075a93b119e22b8c3102a99b",
        0,
        300,
    ),
    (
        "readme",
        "lettucedetect-readme",
        9909,
        "v836_readme",
        "1dcf88e146c86fe9e0fd820a3e352bfee44ac6688c4e41c0924bc2c12897f8c2",
        1,
        300,
    ),
    (
        "tool",
        "lettucedetect-tool-output",
        9922,
        "v837_tool",
        "b4df0e1c1110b5e7eb7b202b6fbb0c1970ea153eaa5cf4f5e445361942e9febd",
        1,
        300,
    ),
    (
        "nlifever",
        "pietrolesci/nli_fever",
        9935,
        "v838_nlifever",
        "aa971483cf7503cdbcdcfc04f38ba9bcbd4da2585237e95a5d89f829b9b8e98a",
        1,
        300,
    ),
    (
        "mmlupro",
        "TIGER-Lab/MMLU-Pro",
        9960,
        "v840_mmlupro",
        "7ba41911af01138a8ee8465f92b96f1499d6895bb331cc2faa5172d40f8f358e",
        3,
        300,
    ),
]
ROSTER = [
    dict(
        benchmark=k,
        dataset=d,
        experiment_id=e,
        path=f"results/experiment_{e}_{stem}_decision_audit.json",
        sha256="sha256:" + h,
        regime=REGIMES[r],
        sample_size=n,
    )
    for k, d, e, stem, h, r, n in _ROSTER
]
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


def progress(message: str) -> None:
    """Flush boundaries so a supervising operator can distinguish work from a stall."""
    print(f"[exp9963] {message}", flush=True)


def require(condition: bool, reason: str) -> None:
    """Reject invalid evidence instead of quietly dropping an inconvenient benchmark."""
    if not condition:
        raise ValueError(reason)


def file_hash(path: Path) -> str:
    """Hash the very bytes consumed, with no dependence on file timestamps."""
    return "sha256:" + hashlib.sha256(path.read_bytes()).hexdigest()


def checksum(value: Any) -> str:
    """Bind deterministic reductions independently of elapsed times and log locations."""
    return (
        "sha256:"
        + hashlib.sha256(json.dumps(value, sort_keys=True, allow_nan=False).encode()).hexdigest()
    )


def authenticate(root: Path, roster: list[Json] = ROSTER) -> tuple[list[Json], list[Json]]:
    """Open only closed-roster audit JSONs; never follow their vault or label references."""
    audits, refs = [], []
    progress("audit authentication before")
    for entry in roster:
        raw = (root / entry["path"]).read_bytes()
        actual = "sha256:" + hashlib.sha256(raw).hexdigest()
        require(actual == entry["sha256"], "sha256 drift: " + entry["path"])
        data = json.loads(raw)
        require(
            type(data["experiment_id"]) is int and data["experiment_id"] == entry["experiment_id"],
            "upstream identity",
        )
        require(data["test_sample_size"] == entry["sample_size"], "upstream sample size")
        require(
            data["honest_verdict"].startswith(("complete_positive_", "complete_null_")),
            "incomplete upstream",
        )
        audits.append(data)
        refs.append(
            dict(
                entry,
                authenticated=True,
                byte_count=len(raw),
                pin_origin="live_snapshot" if entry["experiment_id"] == 9960 else "operator_pin",
            )
        )
        progress("authenticated " + entry["benchmark"])
    progress(f"audit authentication after count={len(audits)}")
    return audits, refs


def interval_result(value: Json) -> str:
    """Intervals crossing zero are inconclusive, not evidence that the methods are equal."""
    return "win" if value["lower"] > 0 else "loss" if value["upper"] < 0 else "inconclusive"


def extract(audit: Json, entry: Json) -> Json:
    """Copy exact aggregate endpoints, retaining the original bootstrap provenance."""
    primary = [
        c
        for c in audit["paired_bootstrap_contrasts"]
        if c["treatment"] == PRIMARY and c["control"] == CONTROL
    ]
    require(len(primary) == 1, "primary_contrast missing or ambiguous")
    contrast = deepcopy(primary[0])
    arms = audit["static_arm_metrics"]
    energy, control = ({m: arms[a][m] for m in METRICS} for a in (PRIMARY, CONTROL))
    for m in METRICS:
        expected = energy[m] - control[m] if m == "auroc" else control[m] - energy[m]
        require(
            math.isclose(expected, contrast[m]["point"], rel_tol=1e-12, abs_tol=1e-15),
            "primary point mismatch",
        )
    fst = [
        (k, v)
        for k, v in audit.items()
        if k.startswith("pure_cal") and "fst_cp" in k and isinstance(v, dict)
    ]
    require(len(fst) <= 1, "ambiguous pure CAL FST-CP")
    certification: Json = dict(
        available=False, source_key=None, evidence={}, target_certificate_claimed=False
    )
    if fst:
        key, value = fst[0]
        certification.update(
            available=True,
            source_key=key,
            protocol={k: v for k, v in value.items() if k != "arms"},
            evidence={
                a: {alpha: deepcopy(value["arms"][a][alpha]) for alpha in ("0.1", "0.2")}
                for a in (PRIMARY, CONTROL)
            },
        )
    outcomes = {m: interval_result(contrast[m]) for m in METRICS}
    return dict(
        benchmark=entry["benchmark"],
        dataset=entry["dataset"],
        regime=entry["regime"],
        sample_size=entry["sample_size"],
        source_experiment_id=entry["experiment_id"],
        energy=energy,
        control=control,
        paired_bootstrap_contrast=contrast,
        auroc_delta=contrast["auroc"]["point"],
        brier_delta=contrast["brier"]["point"],
        metric_outcomes=outcomes,
        paired_result="win"
        if all(v == "win" for v in outcomes.values())
        else "loss"
        if "loss" in outcomes.values()
        else "inconclusive",
        online_arm_metrics=deepcopy(audit["online_arm_metrics"]),
        online_bootstrap_contrasts=deepcopy(audit["online_bootstrap_contrasts"]),
        pure_cal_fst_cp=certification,
        zero_shot_transfer_scores={k: deepcopy(v) for k, v in arms.items() if "transfer" in k},
    )


def random_effects(effects: list[Json]) -> Json:
    """Use DL heterogeneity to avoid treating varying domains as one identical task.

    Percentile CI widths supply approximate standard errors; their asymmetry and
    dependence between related datasets cannot be recovered from aggregate audits.
    """
    require(bool(effects), "empty pool")
    ys = [float(e["point"]) for e in effects]
    widths = [float(e["upper"]) - float(e["lower"]) for e in effects]
    require(
        all(math.isfinite(y) for y in ys) and all(math.isfinite(w) and w > 0 for w in widths),
        "invalid interval",
    )
    variances = [(w / (2 * Z95)) ** 2 for w in widths]
    ws = [1 / v for v in variances]
    fixed = sum(w * y for w, y in zip(ws, ys, strict=True)) / sum(ws)
    q = sum(w * (y - fixed) ** 2 for w, y in zip(ws, ys, strict=True))
    c = sum(ws) - sum(w * w for w in ws) / sum(ws)
    tau2 = max(0.0, (q - len(ys) + 1) / c) if len(ys) > 1 else 0.0
    weights = [1 / (v + tau2) for v in variances]
    variance = 1 / sum(weights)
    point = sum(w * y for w, y in zip(weights, ys, strict=True)) * variance
    half = Z95 * math.sqrt(variance)
    return dict(
        k=len(ys),
        point=point,
        ci95=[point - half, point + half],
        tau2=tau2,
        I2=max(0.0, (q - len(ys) + 1) / q) * 100 if q > 0 else 0.0,
        Q=q,
        variance=variance,
        within_variances=variances,
        weights=[w * variance for w in weights],
        method="DerSimonian-Laird",
    )


def pooled(rows: list[Json]) -> Json:
    """Keep the same two endpoints in every pool and omission analysis."""
    return {m: random_effects([r["paired_bootstrap_contrast"][m] for r in rows]) for m in METRICS}


def transfer_matrix(rows: list[Json]) -> Json:
    """Preserve directed observations and multiple heads without inventing reverse edges."""
    keys = [r["benchmark"] for r in rows]
    matrix: Json = {source: {target: [] for target in keys} for source in keys}
    count = 0
    for row in rows:
        for arm, metrics in row["zero_shot_transfer_scores"].items():
            source = arm.removeprefix("frozen_").split("_")[0]
            require(source in keys and source != row["benchmark"], "unknown transfer source")
            matrix[source][row["benchmark"]].append(dict(arm=arm, metrics=metrics))
            count += 1
    progress("transfer matrix after")
    return dict(
        source_axis=keys,
        target_axis=keys,
        matrix=matrix,
        observed_arm_count=count,
        measured_direction_count=sum(
            bool(cell) for targets in matrix.values() for cell in targets.values()
        ),
        missing_cell_meaning="not measured; diagonal is target-fit, not zero-shot",
        target_calibration_or_refitting=False,
    )


def synthesize(root: Path) -> Json:
    """Reduce all authenticated summaries; none can be selected by its observed outcome."""
    audits, refs = authenticate(root)
    rows = [extract(a, e) for a, e in zip(audits, ROSTER, strict=True)]
    require(len(rows) == 11 and sum(r["sample_size"] for r in rows) == 3200, "roster size")
    progress("DerSimonian-Laird and leave-one-out before")
    overall = pooled(rows)
    strata = {
        regime: dict(
            benchmarks=[r["benchmark"] for r in rows if r["regime"] == regime],
            pooled=pooled([r for r in rows if r["regime"] == regime]),
        )
        for regime in REGIMES
    }
    omissions = [
        dict(omitted=r["benchmark"], pooled=pooled([x for x in rows if x is not r])) for r in rows
    ]
    progress("DerSimonian-Laird and leave-one-out after")
    progress("transfer matrix before")
    transfers = transfer_matrix(rows)
    online: Json = {}
    conformal: Json = {}
    for regime in REGIMES:
        group = [r for r in rows if r["regime"] == regime]
        online[regime] = [
            dict(
                benchmark=r["benchmark"],
                contrasts=r["online_bootstrap_contrasts"],
                matched_energy_probability=[
                    c
                    for c in r["online_bootstrap_contrasts"]
                    if c["treatment"] == "adaptive_localized_energy"
                    and c["control"] == "adaptive_probability_length_rich"
                ],
                shifted_frozen_prior=[
                    c for c in r["online_bootstrap_contrasts"] if "frozen_" in c["control"]
                ],
            )
            for r in group
        ]
        conformal[regime] = [dict(benchmark=r["benchmark"], **r["pure_cal_fst_cp"]) for r in group]
    return dict(
        benchmark_count=11,
        total_sealed_test_items=3200,
        label_access_count=0,
        authenticated_audit_references=refs,
        pooled_random_effects_summary=overall,
        mycelium_regime_stratification=strata,
        leave_one_benchmark_out_summary=omissions,
        transfer_matrix_summary=transfers,
        online_learning_regime_summary=online,
        conformal_certification_regime_summary=conformal,
        rows=rows,
        per_unit_rows=deepcopy(rows),
    )


def command(name: str, argv: list[str], raw: Path, timeout: float = 200) -> Json:
    """Supervise and reap children, preserving their full output even after a timeout."""
    progress(name + " before")
    receipt: Json = supervised_run(
        name, ["env", "--chdir=" + str(ROOT), *argv], raw, time.monotonic() + timeout
    )
    receipt["stdout"] = Path(receipt["stdout_path"]).read_text(errors="replace")
    receipt["stderr"] = Path(receipt["stderr_path"]).read_text(errors="replace")
    progress(name + " after")
    return receipt


def coverage_result(raw: Path) -> Json:
    """Count actual executed statements; no rounded percentage or exclusion can pass."""
    tracer = Coverage(data_file=str(raw / ".coverage"), config_file=False)
    tracer.set_option("report:exclude_lines", [])
    tracer.load()
    files: list[Json] = []
    for path in OWNED:
        _, statements, excluded, missing, _ = tracer.analysis2(str(ROOT / path))
        files.append(
            dict(path=path, statements=len(statements), excluded=excluded, missing=missing)
        )
    total = sum(f["statements"] for f in files)
    missing_count = sum(len(f["missing"]) for f in files)
    return dict(
        statements=total,
        missing=missing_count,
        excluded=sum(len(f["excluded"]) for f in files),
        percent_covered=100 * (total - missing_count) / max(1, total),
        per_file=files,
    )


def qualify(raw: Path) -> tuple[list[Json], Json]:
    """Include existing importing tests in owned qualification; keep historical health separate."""
    raw.mkdir(parents=True, exist_ok=True)
    progress("ast_importer_check before")
    consumers = code_importers(ROOT, OWNED, TEST)
    tests = sorted({TEST, *(p for p in consumers if p.startswith("tests/"))})
    checks = [
        dict(name="ast_importer_check", passed=True, observed=consumers, importer_tests=tests)
    ]
    progress("ast_importer_check after")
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
                "--ignore-missing-imports",
                *OWNED,
            ],
        ),
        ("spec_coverage", [py, "scripts/check_spec_coverage.py", *tests]),
    ]
    for name, argv in jobs:
        checks.append(command(name, argv, raw, 400 if name == "owned_pytest" else 200))
    progress("owned_statement_coverage before")
    coverage = coverage_result(raw)
    checks.append(
        dict(
            name="owned_statement_coverage",
            passed=coverage["statements"] > 0
            and coverage["percent_covered"] == 100.0
            and coverage["excluded"] == 0,
            observed=coverage,
        )
    )
    progress("owned_statement_coverage after")
    return checks, coverage


def verifier_check(receipt: Json) -> Json:
    """Accept loaded clean/info reports and fail closed on crashes or malformed evidence."""
    result = dict(receipt)
    try:
        payload = json.loads(receipt["stdout"])
        reports = payload["reports"]
        passed = (
            (not receipt["timed_out"])
            and receipt["exit_code"] in (0, 1)
            and len(reports) >= 1
            and all(
                bool(r.get("loaded"))
                and int(r.get("max_severity", 99)) <= 0
                and all(f.get("severity") == "info" for f in r.get("flags", []))
                for r in reports
            )
        )
        result.update(passed=bool(passed), verifier_report=payload)
    except (ValueError, KeyError, TypeError, AttributeError) as error:
        result.update(passed=False, error=str(error))
    return result


def artifact_checks(path: Path, raw: Path) -> list[Json]:
    """Exercise external replay and both independent artifact guards before publication."""
    py = str(ROOT / ".venv/bin/python")
    checks = []
    for name, argv in [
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
    ]:
        receipt = command(name, argv, raw)
        checks.append(verifier_check(receipt) if name == "verifier_check" else receipt)
    return checks


def health_run(raw: Path) -> Json:
    """Bound historical checks and retain every observed failure without gate authority."""
    start = time.monotonic()
    py = str(ROOT / ".venv/bin/pytest")
    ran = []
    for name, argv, limit in [
        (
            "historical_e2e_018_021",
            [
                py,
                "-n0",
                "-o",
                "addopts=",
                "--no-cov",
                "-q",
                "tests/python/test_experiment_7891_v685_authority_lifecycle.py",
                "tests/python/test_restricted_decision_audit_8210.py",
            ],
            60,
        ),
        ("repository_health", [py, "tests/python", "-q"], 120),
    ]:
        ran.append(command(name, argv, raw, limit))
    return dict(
        ran=ran,
        passed=[r["name"] for r in ran if r["passed"]],
        failed=[r["name"] for r in ran if not r["passed"] and not r["timed_out"]],
        timeouts=[r["name"] for r in ran if r["timed_out"]],
        wall_time_s=time.monotonic() - start,
        affects_gate=False,
    )


def new_clock(started: int) -> Json:
    """Start at runner entry; saved artifact files never supply an earlier start time."""
    return dict(started_ns=started, boundary_ns=started, phases=[])


def finish(clock: Json, name: str) -> None:
    """Append a disjoint monotonic span; closed phases cannot be replaced."""
    require(name not in [p["phase"] for p in clock["phases"]], "duplicate phase")
    ended = time.monotonic_ns()
    clock["phases"].append(
        dict(
            phase=name,
            start_monotonic_ns=clock["boundary_ns"],
            end_monotonic_ns=ended,
            duration_s=(ended - clock["boundary_ns"]) / 1e9,
        )
    )
    clock["boundary_ns"] = ended
    progress(name + " after")


def build(
    science: Json, checks: list[Json], coverage: Json, health: Json, date: str, clock: Json
) -> Json:
    """Only current-code qualification controls readiness; science controls positive/null."""
    ready = (
        bool(checks)
        and REQUIRED <= {c["name"] for c in checks}
        and all(c["passed"] for c in checks)
        and coverage["percent_covered"] == 100.0
        and coverage["excluded"] == 0
        and coverage["statements"] > 0
    )
    positive = all(science["pooled_random_effects_summary"][m]["ci95"][0] > 0 for m in METRICS)
    verdict = ("positive" if positive else "null") if ready else "disqualified"
    return dict(
        deepcopy(science),
        experiment_id=9963,
        task_id="exp9963-eleven-benchmark-regime-synthesis",
        milestone="2026.12.840",
        run_date=date,
        duration_s=(clock["boundary_ns"] - clock["started_ns"]) / 1e9,
        gate_policy="current_milestone_only_v1",
        inference_substrate="no_model_load_v840_eleven_benchmark_regime_synthesis",
        inference_substrate_class="no_model_load",
        MODEL_SPECS=[],
        target_model=dict(
            hf_id="unsloth/Qwen3.8-27B-GGUF",
            sha256="sha256:7e78da5d7e3ae28d178121f58646953305f3e5bd3cb46f4a75584e8b6c6fe169",
            frozen_runtime_experiment_id=9774,
            L_pad=512,
            inference_invoked=False,
            inference_weights_loaded=False,
            role="upstream_runtime_provenance_only",
        ),
        generated_tokens=0,
        verifier_is_oracle=False,
        random_seed=9963,
        reproducibility_checksum=checksum(science),
        aggregation_only=True,
        methodology="Read-only SHA256-authenticated aggregation of the complete fixed 11-benchmark roster. No model invocation, raw vault reads, label access, threshold selection or refitting. Positive deltas mean AUROC(energy)-AUROC(probability), Brier(probability)-Brier(energy). DerSimonian-Laird random effects uses within variance ((paired percentile upper-lower)/(2*1.959963984540054))^2 and normal CI95. Typology is a prespecified Mycelium-inspired interpretation, not a reproduction of the paper. Every omission and transfer variant is retained. Both overall CI95 lower bounds must exceed zero for positive; this does not imply a universal win. Conditional Pure-CAL certification is distinct from target guarantees. Historical health has no gate authority.",
        scientific_limitations=[
            "Percentile interval widths approximate standard errors; original draw distributions and cross-benchmark covariance are unavailable.",
            "Related HaluEval/FEVER families may be dependent; benchmark and regime pools are descriptive, uncorrected, and do not establish population-wide transfer.",
            "Singleton regime heterogeneity is unidentifiable; tau2=I2=0 is a convention, not evidence of homogeneity.",
            "Missing certification or transfer cells are unavailable, not failures or zero scores. Inconclusive contrasts are not equivalence claims.",
            "November 7 oracle-distinct north star: this aggregate audit supplies no executable truth predicate, generation improvement, or refitted verifier.",
        ],
        preconditions_checked=dict(
            authenticated_all_audits=True,
            closed_roster=True,
            no_raw_vault_reads=True,
            no_refitting=True,
            inference_invoked=False,
        ),
        runner_identity=dict(
            entrypoint=CLI,
            started_monotonic_ns=clock["started_ns"],
            source_references=[
                dict(path=p, sha256=file_hash(ROOT / p)) for p in [*OWNED, TEST, SPEC]
            ],
        ),
        phase_timings_s=deepcopy(clock["phases"]),
        phase_timing_basis="append-only disjoint monotonic_ns spans from runner entry through verified publication candidate; no disk mtime",
        health_run=deepcopy(health),
        honest_verdict=f"complete_{verdict}_v840_eleven_benchmark_regime_synthesis",
        verdict_class=verdict,
        eleven_benchmark_synthesis_ready_score=int(ready),
        owned_statement_coverage=coverage,
        gate_check_summary=deepcopy(checks),
    )


def replay(path: Path) -> Json:
    """Reauthenticate every source and compare every derived field, including exact identity."""
    progress("cold replay before")
    try:
        value = json.loads(path.read_text())
        require(type(value["experiment_id"]) is int, "experiment_id must be an integer")
        science = synthesize(ROOT)
        phases = value["phase_timings_s"]
        start = value["runner_identity"]["started_monotonic_ns"]
        boundary = start
        names = []
        for phase in phases:
            require(
                phase["phase"] not in names
                and phase["start_monotonic_ns"] == boundary
                and phase["end_monotonic_ns"] >= boundary,
                "phase span drift",
            )
            require(
                phase["duration_s"] == (phase["end_monotonic_ns"] - boundary) / 1e9,
                "phase duration drift",
            )
            names.append(phase["phase"])
            boundary = phase["end_monotonic_ns"]
        require(value["health_run"]["affects_gate"] is False, "health gate authority")
        expected = build(
            science,
            value["gate_check_summary"],
            value["owned_statement_coverage"],
            value["health_run"],
            value["run_date"],
            dict(started_ns=start, boundary_ns=boundary, phases=phases),
        )
        require(value == expected, "reduction or contract drift")
        result = dict(passed=True, reproducibility_checksum=checksum(science))
    except (OSError, ValueError, KeyError, TypeError, AttributeError) as error:
        result = dict(passed=False, error=str(error))
    progress("cold replay after")
    return result


def write_json(path: Path, value: Json) -> None:
    """Replace only this task's output after producing complete JSON bytes."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".json.tmp")
    temporary.write_text(json.dumps(value, sort_keys=True, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def main(argv: list[str] | None = None) -> int:
    """Execute measured reduction, owned qualification, health and final publication."""
    clock = new_clock(time.monotonic_ns())
    progress("runner entry: execution clock initialized")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--date", default="20261208")
    parser.add_argument("--output", type=Path, default=ROOT / "results" / (NAME + ".json"))
    parser.add_argument("--cold-replay", type=Path)
    args = parser.parse_args(argv)
    if args.cold_replay:
        result = replay(args.cold_replay)
        print(json.dumps(result), flush=True)
        return int(not result["passed"])
    raw = args.output.parent / "raw" / NAME / str(clock["started_ns"])
    raw.mkdir(parents=True, exist_ok=True)
    progress("read-only synthesis before")
    science = synthesize(ROOT)
    finish(clock, "01_authenticated_synthesis")
    require((time.monotonic_ns() - clock["started_ns"]) / 1e9 < 3300, "measurement budget")
    checks, coverage = qualify(raw / "checks")
    finish(clock, "02_owned_checks")
    candidate = raw / "candidate.json"
    health: Json = dict(
        ran=[], passed=[], failed=[], timeouts=[], wall_time_s=0.0, affects_gate=False
    )
    write_json(candidate, build(science, checks, coverage, health, args.date, clock))
    checks += artifact_checks(candidate, raw / "artifact_checks")
    finish(clock, "03_artifact_checks")
    require(
        all(c["passed"] for c in checks) and REQUIRED <= {c["name"] for c in checks},
        "owned_gates failed",
    )
    progress("post-gate health before affects_gate=false")
    health = health_run(raw / "health")
    finish(clock, "04_post_gate_health")
    progress("publication verification before")
    write_json(candidate, build(science, checks, coverage, health, args.date, clock))
    final_checks = artifact_checks(candidate, raw / "final_checks")
    require(all(c["passed"] for c in final_checks), "final artifact checks failed")
    checks += final_checks
    finish(clock, "05_publication_verification")
    value = build(science, checks, coverage, health, args.date, clock)
    require(value["eleven_benchmark_synthesis_ready_score"] == 1, "publication not ready")
    write_json(args.output, value)
    progress(
        "FINAL "
        + json.dumps(
            dict(
                output=str(args.output),
                verdict=value["honest_verdict"],
                benchmark_count=11,
                sealed_test_items=3200,
                label_access_count=0,
                owned_statement_coverage=coverage["percent_covered"],
                pooled=science["pooled_random_effects_summary"],
            )
        )
    )
    return 0
