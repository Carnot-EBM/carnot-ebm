"""REQ-REPORT-10031: reduce sealed aggregate evidence without reopening evaluators.

Interval-derived variances give a descriptive meta-analysis. Related cohorts and
changed domains prevent independent-trial or causal padding interpretations.
"""

from __future__ import annotations

import argparse
from copy import deepcopy
from datetime import UTC, datetime, timedelta
import json
import math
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
    REQUIRED,
    ROSTER as ELEVEN,
    authenticate,
    checksum,
    command,
    extract,
    file_hash,
    pooled,
    random_effects,
    require,
    transfer_matrix,
    write_json,
)
from carnot.testing.code_importers import code_importers

Json = dict[str, Any]
ROOT = Path(__file__).resolve().parents[3]
NAME = "experiment_10031_v845_fourteen_benchmark_regime_synthesis"
CLI = f"scripts/experiments/{NAME}.py"
TEST = "tests/python/test_v845_fourteen_benchmark_regime_synthesis_10031.py"
SPEC = "openspec/capabilities/v845-fourteen-benchmark-regime-synthesis-10031/spec.md"
OWNED = ["python/carnot/reporting/fourteen_benchmark_regime_synthesis_10031.py", CLI]
REFERENCE = dict(
    path="results/experiment_10017_v844_thirteen_benchmark_regime_synthesis.json",
    sha256="sha256:bf829ede06379c3f89384aa937ef7ef0251904bfbdb53c38b0ce4d8f84a067ea",
)
PAD_SHIFT = dict(
    path="results/experiment_10029_v845_truthfulqa_complete_cost_and_pad_shift.json",
    sha256="sha256:f74cbcf573128f2170f5eb85c9736170f54d48e6945ef332de41c9885ccc8970",
)
REGIMES = (
    "grounded long-form synthesis",
    "grounded QA/fact/contradiction",
    "step/expert reasoning",
    "open-domain ungrounded",
)
REGIME_MAP = dict(
    general=3,
    dialogue=0,
    qa=1,
    fever=1,
    prmbench=2,
    gsmplus=2,
    summ=0,
    readme=1,
    tool=1,
    nlifever=1,
    mmlupro=2,
    acl=0,
    wiki=0,
)
ROSTER: list[Json] = [
    dict(e, regime=REGIMES[REGIME_MAP[str(e["benchmark"])]], L_pad=512) for e in ELEVEN
]
ROSTER += [
    dict(
        benchmark="acl",
        dataset="lettucedetect-acl",
        experiment_id=9989,
        path="results/experiment_9989_v842_acl_decision_audit.json",
        sha256="sha256:e15552c5f529415d772467dfb5990a96b8971655d4733281ad10013d4d95eb37",
        regime=REGIMES[0],
        sample_size=300,
        L_pad=1024,
    ),
    dict(
        benchmark="wiki",
        dataset="lettucedetect-wikipedia",
        experiment_id=10014,
        path="results/experiment_10014_v844_wiki_decision_audit.json",
        sha256="sha256:a092f64152ac30ea0855d27ccc246912f5b8a3e7e7de6d175e10d160f98509f4",
        regime=REGIMES[0],
        sample_size=300,
        L_pad=1024,
    ),
]
ROSTER.append(
    dict(
        benchmark="truthfulqa",
        dataset="TruthfulQA",
        experiment_id=10028,
        path="results/experiment_10028_v845_truthfulqa_decision_audit.json",
        sha256="sha256:c2ebd725116c5e4d864e7599a50e2b3c973ebd6a10de678349a1add8b2917073",
        regime=REGIMES[3],
        sample_size=300,
        L_pad=512,
    )
)
PHASES = (
    "launch",
    "input_load",
    "compute",
    "owned_gates",
    "cold_replay",
    "artifact_gates",
    "health_run",
    "publication",
)


def progress(message: str) -> None:
    """Keep supervision live even when a child process takes a minute to finish."""
    print("[exp10031] " + message, flush=True)


def pinned_json(root: Path, pin: Json) -> Json:
    """Check the captured byte digest before allowing aggregate JSON decoding."""
    raw = (root / pin["path"]).read_bytes()
    import hashlib

    require("sha256:" + hashlib.sha256(raw).hexdigest() == pin["sha256"], "sha256 drift")
    return cast(Json, json.loads(raw))


def load_inputs(root: Path) -> tuple[list[Json], list[Json], Json]:
    """Read only authenticated aggregate sources, never follow evaluator references."""
    progress("input authentication before: all 14 audits, Exp10029 and Exp10017")
    pinned_json(root, REFERENCE)
    audits, refs = authenticate(root, ROSTER)
    shift = pinned_json(root, PAD_SHIFT)
    require(
        type(shift["experiment_id"]) is int and shift["experiment_id"] == 10029, "shift identity"
    )
    require(
        shift["label_access_count"] == 0 and not shift["evaluator_vault_opened"],
        "shift label boundary",
    )
    truth = audits[-1]
    # Normalize the differently named sealed CAL216 panel for the common extractor.
    panel = truth["ecrc_vs_fst_cp_phase_diagram_test300"]
    truth["pure_cal216_primary_first_fst_cp_test300"] = dict(
        calibration_size=216,
        target_certificate_claimed=False,
        arms={arm: deepcopy(policies["fst_cp"]) for arm, policies in panel["arms"].items()},
    )
    progress(
        "input authentication after: 14 sealed audits + Exp10029; aggregation_only=True; label_access_count=0"
    )
    return audits, refs, shift


def fusion_summary(audits: list[Json]) -> Json:
    """Pool paired fusion effects only; arm points alone cannot supply uncertainty."""
    cells = []
    for entry, audit in zip(ROSTER, audits, strict=True):
        matches = [
            c
            for c in audit["paired_bootstrap_contrasts"]
            if c["treatment"] == "combined_rich" and c["control"] == CONTROL
        ]
        require(len(matches) <= 1, "ambiguous fusion contrast")
        cells.append(
            dict(
                benchmark=entry["benchmark"],
                sample_size=entry["sample_size"],
                available=bool(matches),
                contrast=deepcopy(matches[0]) if matches else None,
                missing_reason=None
                if matches
                else "No sealed paired combined_rich versus probability_length_rich contrast; not zero.",
            )
        )
    available = [c for c in cells if c["available"]]
    result = dict(
        cells=cells,
        available_k=len(available),
        available_n=sum(c["sample_size"] for c in available),
        missing_benchmarks=[c["benchmark"] for c in cells if not c["available"]],
        pooled={m: random_effects([c["contrast"][m] for c in available]) for m in METRICS}
        if available
        else None,
        role="secondary/exploratory incremental energy fusion; cannot change primary verdict",
    )
    progress("DerSimonian-Laird incremental-fusion meta-analysis after")
    return result


def causal_summary(shift: Json) -> Json:
    """Copy matched configuration aggregates while excluding upstream item material."""
    evidence = shift["causal_same_cohort_pad_shift_summary"]
    require(
        evidence["matched_item_count"] == 100
        and evidence["label_access_count"] == 0
        and evidence["causal_padding_effect_identified"] is True,
        "matched shift contract",
    )
    result = deepcopy({k: v for k, v in evidence.items() if k != "per_item_rows"})
    result.update(
        source_reference=dict(PAD_SHIFT, authenticated=True),
        padding_only_effect_identified=False,
        inference="Causal effect of joint L_pad and coupled n_batch/n_ubatch intervention on these same 100 items. Not padding alone; no labels, AUROC shift or target risk guarantee.",
        citations=["https://arxiv.org/abs/2610.28937", "https://arxiv.org/abs/2608.01460"],
    )
    progress("causal same-cohort pad-shift integration after")
    return result


def certification_summary(audits: list[Json], rows: list[Json]) -> Json:
    """Distinguish CAL certificates from shifted target guarantees and missing trials."""
    cells = []
    for audit, row in zip(audits, rows, strict=True):
        panel = audit.get("ecrc_vs_fst_cp_phase_diagram_test300")
        arms = {}
        for arm in (PRIMARY, CONTROL):
            fst = row["pure_cal_fst_cp"]["evidence"].get(arm, {}).get("0.1")
            arms[arm] = dict(
                fst_cp=deepcopy(fst),
                ecrc=deepcopy(panel["arms"][arm]["ecrc"]["0.1"]) if panel else None,
            )
        cells.append(
            dict(
                benchmark=row["benchmark"],
                arms=arms,
                ecrc_available=panel is not None,
                fst_cp_available=row["pure_cal_fst_cp"]["available"],
                missing_reason=None
                if panel
                else "Betting e-CRC not measured in this sealed audit; never zero.",
            )
        )
    result = dict(
        alpha=0.10,
        cells=cells,
        ecrc_available_k=sum(c["ecrc_available"] for c in cells),
        pure_cal_fst_available_k=sum(c["fst_cp_available"] for c in cells),
        primary_certified_k={
            lane: sum(
                bool(c["arms"][PRIMARY][lane] and c["arms"][PRIMARY][lane]["calibration_certified"])
                for c in cells
            )
            for lane in ("fst_cp", "ecrc")
        },
        target_certificate_claimed=False,
        universal_bound_dominance_claimed=False,
        citation="https://arxiv.org/abs/2606.29054v2",
        version_note="Frozen v2 audit; v3 supersedes v1/v2 as of 2026-12-08. No policy retuning.",
        caveat="Calibration certificates do not establish exchangeability or conditional accepted-risk validity on shifted targets. Accepted coverage is not prediction-set coverage. Expected wrong-submission loss is a different estimand.",
    )
    progress("Betting e-CRC versus Pure-CAL FST-CP synthesis after alpha=0.10")
    return result


def token_evidence(audit: Json) -> Json:
    """Retain all published localization metrics while excluding item-level material."""
    value = cast(
        Json,
        audit.get("token_localization_summary", audit.get("token_span_localization_audit", {})),
    )
    return deepcopy(
        {k: v for k, v in value.items() if k not in ("per_item_rows", "per_unit_rows", "rows")}
    )


def secondary(audit: Json, row: Json) -> Json:
    """Missing secondary arms stay unavailable; losses receive the same treatment as wins."""
    fst = audit.get("pure_cal240_primary_first_fst_cp_test300", {}).get("arms", {})
    cgm = [
        deepcopy(c)
        for c in audit["paired_bootstrap_contrasts"]
        if c["treatment"] == "cgm_semantic_energy" and c["control"] == "cgm_prob_control"
    ]
    if audit.get("cgm_secondary_contrast") and audit["cgm_secondary_contrast"] not in cgm:
        cgm.append(deepcopy(audit["cgm_secondary_contrast"]))
    return dict(
        benchmark=row["benchmark"],
        touckan_available="touckan_energy" in audit["static_arm_metrics"],
        touckan_metrics=deepcopy(audit["static_arm_metrics"].get("touckan_energy")),
        touckan_contrasts=[
            deepcopy(c)
            for c in audit["paired_bootstrap_contrasts"]
            if c["treatment"] == "touckan_energy"
        ],
        touckan_pure_cal240_alpha01=deepcopy(fst.get("touckan_energy", {}).get("0.1")),
        cgm_contrasts=cgm,
        token_energy_probability=token_evidence(audit),
        missing_meaning="not measured in this sealed audit; never a zero or a negative result",
    )


def pearson(xs: list[float], ys: list[float]) -> float | None:
    """An ecological correlation detects association, not within-item length invariance."""
    require(len(xs) == len(ys) and len(xs) >= 2, "correlation roster")
    xc = [x - sum(xs) / len(xs) for x in xs]
    yc = [y - sum(ys) / len(ys) for y in ys]
    denominator = math.sqrt(sum(x * x for x in xc) * sum(y * y for y in yc))
    return sum(x * y for x, y in zip(xc, yc, strict=True)) / denominator if denominator else None


def secondary_pools(signals: list[Json]) -> Json:
    """Pool all comparable secondary endpoints, without selecting by effect direction."""
    cgm = [c for cell in signals for c in cell["cgm_contrasts"]]
    tokens: dict[str, list[Json]] = {metric: [] for metric in ("token_auroc", "span_auroc")}
    origins = []
    for cell in signals:
        evidence = cell["token_energy_probability"]
        if "token_contrastive_energy" not in evidence.get("arms", {}):
            continue
        origins.append(cell["benchmark"])
        contrasts = evidence.get(
            "paired_context_contrasts", evidence.get("paired_within_item_contrasts", {})
        )
        for metric in tokens:
            interval = (
                contrasts[metric]
                if isinstance(contrasts, dict)
                else next(
                    c["interval"]
                    for c in contrasts
                    if c["metric"] == metric
                    and c["treatment"] == "token_contrastive_energy"
                    and c["control"] == "token_prob_entropy"
                )
            )
            tokens[metric].append(
                dict(point=interval["point"], lower=interval["ci95"][0], upper=interval["ci95"][1])
            )
    touckan = [
        cell["touckan_pure_cal240_alpha01"]
        for cell in signals
        if cell["touckan_pure_cal240_alpha01"] is not None
    ]
    certified = sum(bool(cell["calibration_certified"]) for cell in touckan)
    return dict(
        cgm_semantic_vs_probability={m: random_effects([c[m] for c in cgm]) for m in METRICS},
        token_energy_vs_entropy={m: random_effects(effects) for m, effects in tokens.items()},
        token_benchmarks=origins,
        touckan_pure_cal240_alpha01=dict(
            measured_k=len(touckan), certified_k=certified, uncertified_k=len(touckan) - certified
        ),
        caveat="Secondary descriptive pools are not multiplicity corrected. Context-level token/span contrasts differ from pooled-token AUROC. Tool-output temporal variants remain in the complete evidence inventory and are not relabeled as exact non-temporal comparisons.",
    )


def length_regimes(rows: list[Json]) -> Json:
    """Acceptance rates can reveal a regime difference but are not prediction-set coverage."""
    groups: Json = {}
    for pad in (512, 1024):
        group = [r for r in rows if r["L_pad"] == pad]
        cells = [
            dict(
                benchmark=r["benchmark"],
                sample_size=r["sample_size"],
                evidence=r["pure_cal_fst_cp"],
            )
            for r in group
        ]
        rates: Json = {}
        for arm in (PRIMARY, CONTROL):
            available = [r for r in group if r["pure_cal_fst_cp"]["available"]]
            n = sum(r["sample_size"] for r in available)
            count = sum(
                r["pure_cal_fst_cp"]["evidence"][arm]["0.1"]["accepted_count"] for r in available
            )
            rates[arm] = dict(
                available_k=len(available),
                applicable_n=n,
                accepted_count=count,
                accepted_coverage=count / n if n else None,
            )
        groups[str(pad)] = dict(
            k=len(group),
            sample_size=sum(r["sample_size"] for r in group),
            benchmarks=[r["benchmark"] for r in group],
            pooled=pooled(group),
            alpha01_certification=cells,
            acceptance=rates,
        )
    differences = {
        arm: groups["1024"]["acceptance"][arm]["accepted_coverage"]
        - groups["512"]["acceptance"][arm]["accepted_coverage"]
        for arm in (PRIMARY, CONTROL)
    }
    progress("L_pad=512 versus L_pad=1024 configuration-shift stratification after")
    return dict(
        regimes=groups,
        accepted_coverage_delta_1024_minus_512=differences,
        citation="https://arxiv.org/abs/2608.01460",
        causal_padding_effect_identified=False,
        prediction_set_coverage_drop_identified=False,
        caveat="Descriptive accepted coverage only; domain, cohort and CAL size vary with padding. Accepted risk is not prediction-set miscoverage; Cross-benchmark groups cannot identify causality; matched configuration evidence is separate.",
    )


def span_synthesis(rows: list[Json], audits: list[Json]) -> Json:
    """Show all three requested corpora even when a sealed audit lacks smoothing."""
    corpora = []
    for row, audit in zip(rows, audits, strict=True):
        if row["benchmark"] not in ("readme", "acl", "wiki"):
            continue
        token = token_evidence(audit)
        smoothed = audit.get("smoothed_ct_vs_citeguard_span_fdr_summary")
        corpora.append(
            dict(
                benchmark=row["benchmark"],
                source_experiment_id=row["source_experiment_id"],
                discrete_available=bool(token),
                discrete_evidence=token,
                discrete_protocol="README window BH/BY q=0.05; ACL/Wikipedia CiteGuard Span-FDR alpha=0.10/0.20; thresholds and family definitions differ",
                smoothed_available=smoothed is not None,
                smoothed_evidence=deepcopy(smoothed),
                missing_reason=None
                if smoothed
                else "No Smoothed-CT aggregate in the sealed audit; cannot reconstruct without opening labels/spans.",
            )
        )
    progress("3-corpus span/Smoothed-CT synthesis after")
    return dict(
        corpora=corpora,
        corpus_count=3,
        smoothed_measured_corpus_count=sum(r["smoothed_available"] for r in corpora),
        target_certificate_claimed=False,
        citation="https://arxiv.org/abs/2611.27315",
        caveat="No pooled FDR or recall across incompatible families, q levels and randomization protocols. Missing smoothed cells do not establish null efficacy; conditional exchangeability and dependence guarantees are not established.",
    )


def synthesize(audits: list[Json], refs: list[Json], shift: Json) -> Json:
    """Reduce the fixed roster once, retaining all directions and observed outcomes."""
    rows = []
    for audit, entry in zip(audits, ROSTER, strict=True):
        row = extract(audit, entry)
        row.update(
            L_pad=entry["L_pad"],
            shifted_learning_summary=deepcopy(audit.get("shifted_learning_summary")),
            answer_length_rank_proxy_auroc=audit["static_arm_metrics"]
            .get("length_only", {})
            .get("auroc"),
            raw_answer_len_auroc=audit.get("length_tertile_invariance_summary", {}).get(
                "authority_answer_len_auroc"
            ),
        )
        rows.append(row)
    require(len(rows) == 14 and sum(r["sample_size"] for r in rows) == 4100, "roster size")
    overall = pooled(rows)
    fusion = fusion_summary(audits)
    progress("DerSimonian-Laird meta-analysis after: k=14 N=4100")
    strata = {
        regime: dict(
            benchmarks=[r["benchmark"] for r in rows if r["regime"] == regime],
            pooled=pooled([r for r in rows if r["regime"] == regime]),
        )
        for regime in REGIMES
    }
    progress("Mycelium stratification after: open-domain ungrounded k=2")
    length = length_regimes(rows)
    length.update(
        causal_same_cohort=causal_summary(shift), causal_evidence_adds_independent_test_items=False
    )
    certification = certification_summary(audits, rows)
    signals = [secondary(a, r) for a, r in zip(audits, rows, strict=True)]
    span = span_synthesis(rows, audits)
    omissions = [
        dict(omitted=r["benchmark"], pooled=pooled([x for x in rows if x is not r])) for r in rows
    ]
    progress("leave-one-benchmark-out sensitivity after: all 14 omissions")
    transfers = transfer_matrix(rows)
    transfers["dependent_cohort_caveat"] = (
        "Related HaluEval, FEVER and lettucedetect cohorts share provenance; transfer cells and fitted heads are dependent and do not create extra independent benchmark trials."
    )
    progress("14-by-14 transfer-matrix assembly after: missing cells preserved")
    online: Json = {}
    conformal: Json = {}
    for regime in REGIMES:
        group = [r for r in rows if r["regime"] == regime]
        online[regime] = [
            dict(
                benchmark=r["benchmark"],
                contrasts=r["online_bootstrap_contrasts"],
                arm_metrics=r["online_arm_metrics"],
                matched_energy_probability=[
                    c
                    for c in r["online_bootstrap_contrasts"]
                    if c["treatment"].startswith("adaptive_localized_energy")
                    and c["control"].startswith("adaptive_probability_length_rich")
                ],
                shifted_frozen_prior=[
                    c for c in r["online_bootstrap_contrasts"] if "frozen_" in c["control"]
                ],
                shifted_learning_summary=r["shifted_learning_summary"],
                caveat="Reuses sealed delayed-feedback trajectories; no self-learning or fitting occurs in this synthesis.",
            )
            for r in group
        ]
        conformal[regime] = [dict(benchmark=r["benchmark"], **r["pure_cal_fst_cp"]) for r in group]
    available = [r for r in rows if r["answer_length_rank_proxy_auroc"] is not None]
    length_check = dict(
        truthfulqa_length_matched=deepcopy(
            {
                k: v
                for k, v in audits[-1]["length_tertile_invariance_summary"][
                    "length_matched_pairs"
                ].items()
                if k != "pairs"
            }
        ),
        cohort_count=14,
        pearson_r=None,
        available_proxy_cohort_count=len(available),
        available_proxy_pearson_r=pearson(
            [r["answer_length_rank_proxy_auroc"] for r in available],
            [r["auroc_delta"] for r in available],
        ),
        full_roster_missing_benchmarks=[
            r["benchmark"] for r in rows if r["answer_length_rank_proxy_auroc"] is None
        ],
        x_definition="Audited calibrated length_only TEST AUROC; answer-length rank proxy with TRAIN-fitted direction, not raw answer_len_auroc.",
        y_definition="localized_contrastive_energy AUROC minus probability_length_rich AUROC",
        rows=[
            dict(
                benchmark=r["benchmark"],
                answer_length_rank_proxy_auroc=r["answer_length_rank_proxy_auroc"],
                raw_answer_len_auroc=r["raw_answer_len_auroc"],
                energy_auroc_increment=r["auroc_delta"],
            )
            for r in rows
        ],
        raw_answer_len_available_count=sum(r["raw_answer_len_auroc"] is not None for r in rows),
        independence_or_length_invariance_proven=False,
        caveat="TRACT-style ecological diagnostic only; raw answer_len_auroc is missing in most audits, and four audits also lack length-only proxies; the full-14 correlation is unavailable. Calibration can reverse length ranks; cohorts share provenance, and a small correlation does not establish length invariance.",
    )
    return dict(
        benchmark_count=14,
        total_sealed_test_items=4100,
        label_access_count=0,
        aggregation_only=True,
        synthesis_reference=deepcopy(REFERENCE),
        authenticated_pad_shift_reference=dict(PAD_SHIFT, authenticated=True),
        combined_rich_fusion_meta_summary=fusion,
        conformal_and_ecrc_certification_summary=certification,
        authenticated_audit_references=refs,
        pooled_random_effects_summary=overall,
        mycelium_regime_stratification=strata,
        length_regime_and_causal_pad_shift_summary=length,
        secondary_energy_signal_summary=signals,
        secondary_pooled_summary=secondary_pools(signals),
        span_and_smoothed_ct_synthesis=span,
        leave_one_benchmark_out_summary=omissions,
        length_invariance_meta_check=length_check,
        transfer_matrix_summary=transfers,
        online_learning_regime_summary=online,
        conformal_certification_regime_summary=conformal,
        rows=rows,
        per_unit_rows=deepcopy(rows),
    )


def coverage_result(raw: Path) -> Json:
    """Only actually executed owned statements count; rounding and exclusions cannot pass."""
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
    """Run owned tests and every existing importing test before historical health checks."""
    raw.mkdir(parents=True, exist_ok=True)
    progress("AST importer check before")
    consumers = code_importers(ROOT, OWNED, TEST)
    tests = sorted({TEST, *(p for p in consumers if p.startswith("tests/"))})
    checks = [
        dict(name="ast_importer_check", passed=True, observed=consumers, importer_tests=tests)
    ]
    progress("AST importer check after")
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
        progress(name + " before")
        checks.append(command(name, argv, raw, 400 if name == "owned_pytest" else 200))
        progress(name + " after")
    progress("owned statement coverage before")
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
    progress("owned statement coverage after")
    return checks, coverage


def verifier_check(receipt: Json) -> Json:
    """Accept clean and info-only reports while rejecting contradictory count evidence."""
    result = dict(receipt)
    try:
        payload = json.loads(receipt["stdout"])
        reports = payload["reports"]
        passed = (
            not receipt["timed_out"]
            and receipt["exit_code"] in (0, 1)
            and len(reports) >= 1
            and all(
                bool(r.get("loaded"))
                and int(r.get("max_severity", 99)) <= 0
                and r.get("warning_count", 0) == r.get("critical_count", 0) == 0
                and all(f.get("severity") == "info" for f in r.get("flags", []))
                for r in reports
            )
        )
        result.update(passed=bool(passed), verifier_report=payload)
    except (ValueError, KeyError, TypeError, AttributeError) as error:
        result.update(passed=False, error=str(error))
    return result


def artifact_checks(path: Path, raw: Path, *, cold_only: bool = False) -> list[Json]:
    """Use the standalone CLI from outside the checkout and both independent guards."""
    py = str(ROOT / ".venv/bin/python")
    jobs = (
        [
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
            )
        ]
        if cold_only
        else [
            ("verifier_check", [py, "scripts/adversarial_verify.py", "--json", str(path)]),
            ("row_lint", [py, "scripts/verdict_row_consistency_lint.py", "--strict", str(path)]),
        ]
    )
    checks = []
    for name, argv in jobs:
        progress(name + " before")
        receipt = command(name, argv, raw)
        checks.append(verifier_check(receipt) if name == "verifier_check" else receipt)
        progress(name + " after")
    return checks


def health_run(raw: Path) -> Json:
    """Bound repository health work and preserve failures without changing readiness."""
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
                "tests/python/test_v840_eleven_benchmark_regime_synthesis_9963.py",
            ],
            90,
        ),
        ("repository_health", [py, "tests/python", "-q"], 120),
    ]:
        progress(name + " before affects_gate=false")
        ran.append(command(name, argv, raw, limit))
        progress(name + " after affects_gate=false")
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
    """A runner-owned origin prevents old files from supplying a fabricated start time."""
    return dict(
        started_ns=started,
        started_at=started_at,
        boundary_ns=started,
        phases={},
        pid=os.getpid(),
        python=sys.executable,
    )


def finish(clock: Json, name: str) -> None:
    """Close each monotonic phase once so later work cannot overwrite its measured span."""
    require(name not in clock["phases"], "duplicate phase")
    ended = time.monotonic_ns()
    start = (clock["boundary_ns"] - clock["started_ns"]) / 1e9
    end = (ended - clock["started_ns"]) / 1e9
    clock["phases"][name] = dict(start_s=start, end_s=end, duration_s=end - start)
    clock["boundary_ns"] = ended
    progress(name + " after")


def build(
    science: Json, checks: list[Json], coverage: Json, health: Json, date: str, clock: Json
) -> Json:
    """Owned checks determine completion; primary pooled AUROC determines benefit."""
    ready = (
        bool(checks)
        and REQUIRED <= {c["name"] for c in checks}
        and all(c["passed"] for c in checks)
        and coverage["percent_covered"] == 100.0
        and coverage["excluded"] == coverage["missing"] == 0
        and coverage["statements"] > 0
    )
    positive = science["pooled_random_effects_summary"]["auroc"]["ci95"][0] > 0
    verdict = ("positive" if positive else "null") if ready else "disqualified"
    elapsed = max((p["end_s"] for p in clock["phases"].values()), default=0.0)
    ended = datetime.fromisoformat(clock["started_at"]) + timedelta(seconds=elapsed)
    return dict(
        deepcopy(science),
        experiment_id=10031,
        task_id="exp10031-fourteen-benchmark-regime-synthesis",
        milestone="2026.12.845",
        run_date=date,
        random_seed=10031,
        reproducibility_checksum=checksum(science),
        gate_policy="current_milestone_only_v1",
        verdict_class=verdict,
        honest_verdict=f"complete_{verdict}_v845_fourteen_benchmark_regime_synthesis",
        fourteen_benchmark_synthesis_ready_score=int(ready),
        inference_substrate="no_model_load_v845_fourteen_benchmark_regime_synthesis",
        inference_substrate_class="no_model_load",
        MODEL_SPECS=[],
        generated_tokens=0,
        verifier_is_oracle=False,
        aggregation_only=True,
        target_model=dict(
            hf_id="unsloth/Qwen3.8-27B-GGUF",
            sha256="sha256:7e78da5d7e3ae28d178121f58646953305f3e5bd3cb46f4a75584e8b6c6fe169",
            L_pad_regimes=[512, 1024],
            inference_invoked=False,
            inference_weights_loaded=False,
            role="authenticated_upstream_provenance_only",
        ),
        methodology="Read-only SHA256-authenticated aggregation of all 14 sealed TEST audits. Zero label access, refitting or inference. Positive deltas favor energy: AUROC(t)-AUROC(c), Brier(c)-Brier(t). DerSimonian-Laird uses variance ((upper-lower)/(2*1.959963984540054))^2 from paired percentile CIs and normal CI95. The primary standalone AUROC lower bound must exceed zero for positive; secondary fusion and CGM never promote verdicts; otherwise qualified null. Mycelium-inspired semantic strata are interpretive. Every omission, secondary arm and directed transfer is retained. No model generation or executable-oracle claim. Health never controls readiness.",
        scientific_limitations=[
            "Percentile CI widths approximate standard errors; related HaluEval/FEVER/lettucedetect cohorts can be dependent. No covariance or independent-trial guarantee is available.",
            "Domain, CAL size, answer length and padding change together. Accepted coverage is not prediction-set coverage; observational groups do not identify causality. Exp10029 identifies a joint padding/batch intervention on 100 existing TruthfulQA items, not padding alone or a target risk guarantee.",
            "Missing Smoothed-CT measurements on README/ACL stay unavailable; Wikipedia alone cannot support a three-corpus improvement claim.",
            "TRACT-style correlation retains all 14 rows but uses only ten available calibrated length-only TEST AUROC proxies; raw answer_len_auroc is incomplete, rank direction can differ and ecological association does not prove invariance.",
            "Secondary outcomes, subgroups and omissions are descriptive, without multiplicity correction; singleton heterogeneity is unidentified and reported as zero by convention.",
        ],
        preconditions_checked=dict(
            authenticated_all_audits=True,
            no_raw_vault_reads=True,
            item_rows_accessed=False,
            no_refitting=True,
            inference_invoked=False,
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
        phase_timing_basis="runner-entry append-only disjoint monotonic spans; publication ends before canonical serialization; timings never gate",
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
        owned_statement_coverage=deepcopy(coverage),
        gate_check_summary=deepcopy(checks),
        health_run=deepcopy(health),
    )


def replay(path: Path) -> Json:
    """Recompute science and contract fields so a rehashed edited artifact still fails."""
    progress("cold replay before")
    try:
        value = json.loads(path.read_text())
        require(
            type(value["experiment_id"]) is int and type(value["random_seed"]) is int,
            "integer identity",
        )
        science = synthesize(*load_inputs(ROOT))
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
        require(value["health_run"]["affects_gate"] is False, "health gate authority")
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
        result = dict(passed=True, reproducibility_checksum=checksum(science))
    except (OSError, ValueError, KeyError, TypeError, AttributeError) as error:
        result = dict(passed=False, error=str(error))
    progress("cold replay after")
    return result


def main(
    argv: list[str] | None = None, *, started_ns: int | None = None, started_at: str | None = None
) -> int:
    """Qualify a read-only candidate before the single canonical publication step."""
    timer = new_clock(
        time.monotonic_ns() if started_ns is None else started_ns,
        datetime.now(UTC).isoformat() if started_at is None else started_at,
    )
    progress("runner entry: execution clock initialized")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--date", default="20261209")
    parser.add_argument("--output", type=Path, default=ROOT / "results" / (NAME + ".json"))
    parser.add_argument("--cold-replay", type=Path)
    args = parser.parse_args(argv)
    if args.cold_replay:
        result = replay(args.cold_replay)
        print(json.dumps(result), flush=True)
        return int(not result["passed"])
    require(len(args.date) == 8 and args.date.isdigit(), "date must be YYYYMMDD")
    raw = args.output.parent / "raw" / NAME / str(timer["started_ns"])
    raw.mkdir(parents=True, exist_ok=True)
    finish(timer, "launch")
    audits, refs, shift = load_inputs(ROOT)
    finish(timer, "input_load")
    science = synthesize(audits, refs, shift)
    finish(timer, "compute")
    require((time.monotonic_ns() - timer["started_ns"]) / 1e9 < 3300, "measurement budget")
    checks, coverage = qualify(raw / "checks")
    finish(timer, "owned_gates")
    candidate = raw / "candidate.json"
    health: Json = dict(
        ran=[], passed=[], failed=[], timeouts=[], wall_time_s=0.0, affects_gate=False
    )
    write_json(candidate, build(science, checks, coverage, health, args.date, timer))
    checks += artifact_checks(candidate, raw / "cold_replay", cold_only=True)
    finish(timer, "cold_replay")
    checks += artifact_checks(candidate, raw / "artifact_gates")
    finish(timer, "artifact_gates")
    require(
        all(c["passed"] for c in checks) and REQUIRED <= {c["name"] for c in checks},
        "owned_gates failed",
    )
    progress("post-gate health_run before affects_gate=false")
    health = health_run(raw / "health")
    finish(timer, "health_run")
    progress("publication candidate checks before")
    write_json(candidate, build(science, checks, coverage, health, args.date, timer))
    final_checks = artifact_checks(candidate, raw / "final_cold", cold_only=True)
    final_checks += artifact_checks(candidate, raw / "final_artifact")
    require(all(c["passed"] for c in final_checks), "final artifact checks failed")
    checks += final_checks
    finish(timer, "publication")
    value = build(science, checks, coverage, health, args.date, timer)
    require(value["fourteen_benchmark_synthesis_ready_score"] == 1, "publication not ready")
    write_json(args.output, value)
    progress(
        "FINAL "
        + json.dumps(
            dict(
                output=str(args.output),
                verdict=value["honest_verdict"],
                benchmark_count=14,
                sealed_test_items=4100,
                label_access_count=0,
                owned_statement_coverage=coverage["percent_covered"],
                pooled=science["pooled_random_effects_summary"],
            )
        )
    )
    return 0
