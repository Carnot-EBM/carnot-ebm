"""Admit public long summary diagnostics without labels, model loads, or detector accuracy claims."""

from __future__ import annotations

import argparse
from copy import deepcopy
from datetime import UTC, datetime
import json
import math
import os
from pathlib import Path
import platform
import sys
import threading
import time
from typing import Any

from coverage import Coverage
import numpy as np

from carnot.reporting.acl_admission_9986 import pool
from carnot.reporting.current_work_receipt import atomic_json, canonical_hash, sha256_file
from carnot.reporting.gsmplus_admission_9880 import difference
from carnot.reporting.halueval_admission_9788 import blind, publish, ref, require
from carnot.reporting.mmlu_admission_10134 import read, temperatures
from carnot.reporting.mmlu_admission_10134 import raw_check as independent_raw_check
from carnot.reporting.mmlupro_admission_9957 import trace_values
from carnot.reporting.summ_long_cohort_authority_10153 import PUBLIC_FIELDS
from carnot.reporting.musr_admission_10146 import features as fixed_path_features
from carnot.reporting.pad512_runtime_runner_9774 import command
from carnot.reporting.summ_cohort_authority_9888 import document_hash
from carnot.testing.code_importers import code_importers

Json = dict[str, Any]
ROOT = Path(__file__).resolve().parents[3]
EXPERIMENT, TASK, MILESTONE = 10163, "exp10163-summ-long-admission", "2026.12.855"
NAME = "experiment_10163_v855_summ_long_admission"
CLI = f"scripts/experiments/{NAME}.py"
TEST = "tests/python/test_summ_long_admission_10163.py"
SPEC = "openspec/capabilities/v855-summ-long-admission-10163/spec.md"
OWNED = ["python/carnot/reporting/summ_long_admission_10163.py", CLI]
POLICY = "current_milestone_only_v1"
ROLES = ("TRAIN240", "CAL180", "TEST180")
MODEL = dict(
    hf_id="unsloth/Qwen3.8-27B-GGUF",
    sha256="sha256:7e78da5d7e3ae28d178121f58646953305f3e5bd3cb46f4a75584e8b6c6fe169",
)
PINS = {
    10153: (
        "results/experiment_10153_v854_summ_long_cohort_authority.json",
        "sha256:c122ccde527a26a0db984fa4ea88de2f7eba5b159132ebc5a4aa294261c55e8d",
    ),
    10161: (
        "results/experiment_10161_v855_summ_long_logits_a.json",
        "sha256:a777620fd4d55058cac43377ccff5cf1c280ff2f1e1e61e162ffc67650fb4832",
    ),
    10162: (
        "results/experiment_10162_v855_summ_long_logits_b.json",
        "sha256:12c89cedf04a87af01f9245e15df581440c70bf389e09354e110db194b097302",
    ),
}
QA_NAMES = ["cold_replay", "verifier_check", "row_lint"]
REQUIRED = {
    "ast_importers",
    "owned_pytest",
    "ruff",
    "format",
    "mypy",
    "spec",
    "owned_statement_coverage",
    *QA_NAMES,
}
METHOD = (
    "Admission certifies public numerical custody on fixed teacher-forced paths. "
    "HalluField uses temperature energy and entropy ranges (2509.10753). "
    "Fes uses frozen logits without attention spectra (2606.19404). "
    "TECP uses vocabulary entropy without conformal calibration (2509.00461). "
    "Rank gaps use four adjacent differences among five log probabilities (2612.12950). "
    "SHIFT-JEV uses cross-context token consistency and margin differences (2610.34329). "
    "Thermodynamic decoupling uses entropy and internal energy context gaps at temperature one (2605.18909). "
    "These proxies measure no physical energy, regulatory coupling, detector accuracy, certification, or adaptation. "
    "This task loads no model, generates no tokens, and reads no labels."
)


def progress(phase: str) -> None:
    """Flush boundaries so the supervisor can observe long work."""
    print(f"[exp10163] phase={phase} utc={datetime.now(UTC).isoformat()}", flush=True)


def clock_state(began: float | None = None, started_at: str | None = None) -> Json:
    return dict(
        began=time.monotonic() if began is None else began,
        started_at=started_at or datetime.now(UTC).isoformat(),
        boundary=0.0,
        phases={},
    )


def mark(clock: Json, name: str) -> None:
    end = time.monotonic() - clock["began"]
    clock["phases"][name] = dict(
        start_s=clock["boundary"], end_s=end, duration_s=end - clock["boundary"]
    )
    clock["boundary"] = end
    progress(name + "_after")


def heartbeat(stop: Any) -> None:
    while not stop.wait(45):
        progress("heartbeat")


def source(root: Path) -> Json:
    """Bind both public shards to fixed receipts before reducing any evidence."""
    progress("authentication_before")
    pins = {n: dict(path=str(root / p), sha256=h) for n, (p, h) in PINS.items()}
    artifacts = {n: read(r) for n, r in pins.items()}
    for n, value in artifacts.items():
        require(
            type(value["experiment_id"]) is int
            and value["experiment_id"] == n
            and value["milestone"] == ("2026.12.854" if n == 10153 else MILESTONE)
            and value["evaluator_vault_unopened"] is True
            and all(value["target_model"][k] == v for k, v in MODEL.items()),
            "source_identity_drift",
        )
    authority = artifacts[10153]
    pr, seal_ref = authority["public_roster_reference"], authority["role_seal_reference"]
    public, seal = read(pr)["rows"], read(seal_ref)
    require(
        authority["task_id"] == "exp10153-summ-long-cohort-authority"
        and seal["public_roster_reference"] == pr
        and seal["shard_roster_reference"] == authority["shard_roster_reference"]
        and seal["roles_sealed_timestamp_ns"]
        == authority["roles_sealed_timestamp_ns"]
        < authority["label_materialization_timestamp_ns"]
        and authority["prior_exposure_overlap_count"] == 0,
        "authority_seal_drift",
    )
    references = [*pins.values(), pr, seal_ref]
    merged: Json = dict(features=[], traces=[], raw=[])
    configs = []
    for i, number in enumerate((10161, 10162)):
        progress(f"authenticate_shard_{i}_before")
        collector = artifacts[number]
        sr = authority["shard_roster_reference"]["ab"[i]]
        roster = read(sr)["rows"]
        fields = dict(
            work="work_reference",
            features="shard_output_reference",
            traces="token_trace_reference",
            raw="raw_npy_manifest_reference",
            runtime="runtime_reference",
        )
        loaded = {k: read(collector[field]) for k, field in fields.items()}
        work, runtime, spec = loaded["work"], loaded["runtime"], collector["shard_spec"]
        require(
            collector["task_id"] == f"exp{number}-summ-long-logits-{'ab'[i]}"
            and work["roster"] == roster == public[300 * i : 300 * (i + 1)]
            and all(r in work["source_references"] for r in (pins[10153], pr, sr))
            and [spec[k] for k in ("start", "end", "item_count", "raw_pair_count")]
            == [300 * i, 300 * (i + 1), 300, 30]
            and work["config"]["pad_length"] == 1024
            and work["config"]["reset_method"] == "memory_clear"
            and work["config"]["execution_mode"] == "dual_pass"
            and work["config"]["cuda_device_index"] == 1
            and loaded["features"]["rows"] == runtime["rows"]
            and loaded["traces"]["rows"] == runtime["token_traces"]
            and loaded["raw"]["rows"] == runtime["raw_pairs"]
            and runtime["error"] is collector["blocker"] is None
            and runtime["label_access_count"]
            == collector["label_access_count"]
            == collector["generated_tokens"]
            == 0
            and runtime["evaluator_vault_unopened"] is True
            and runtime["total_live_forwards"] == collector["total_live_forwards"] == 602,
            "collector_binding_drift",
        )
        for key in merged:
            merged[key].extend(loaded[key]["rows"])
        configs.append(work["config"])
        references.extend([sr, *(collector[f] for f in fields.values())])
        progress(f"authenticate_shard_{i}_after")
    require(configs[0] == configs[1], "runtime_config_drift")
    progress("authentication_after")
    return dict(
        root=str(root), public=public, **merged, target_model=MODEL, source_references=references
    )


def features(value: Json, trace: Json, tokens: list[int]) -> Json:
    """Validate fixed-path proxies and rebuild entropy and energy context gaps."""
    result = fixed_path_features(value, trace, tokens)
    observed = value["thermodynamic_decoupling"]
    rebuilt = deepcopy(observed)
    temp = temperatures(value)
    for mode in ("conditional", "unconditional"):
        partition = temp[mode][1]
        require(partition["temperature"] == 1.0, "decoupling_temperature_drift")
        rebuilt[mode] = dict(
            entropy_t=partition["entropy_t"],
            internal_energy_t=partition["internal_energy_t"],
            free_energy_t=partition["free_energy_t"],
            mean_entropy=float(np.mean(partition["entropy_t"])),
            mean_internal_energy=float(np.mean(partition["internal_energy_t"])),
        )
        for field in ("entropy", "internal_energy", "free_energy"):
            result[f"{mode}_thermodynamic_{field}"] = pool(
                np.asarray(partition[field + "_t"], dtype=np.float64)
            )
    for output, field in (("entropy", "entropy_t"), ("energy", "internal_energy_t")):
        delta = np.asarray(rebuilt["conditional"][field], dtype=np.float64) - np.asarray(
            rebuilt["unconditional"][field], dtype=np.float64
        )
        rebuilt[output + "_delta_t"] = delta.tolist()
        result[f"thermodynamic_{output}_gap"] = pool(delta)
    require(
        difference(rebuilt, observed) <= 1e-12
        and trace["thermodynamic_decoupling"] == observed
        and observed["physical_energy_measured"] is False
        and observed["regulatory_coupling_measured"] is False,
        "decoupling_drift",
    )
    return result


def admit(work: Json, clock: Json) -> Json:
    """Validate all public items and independently reduce every retained raw pair."""
    public, table, traces, pairs = [work[k] for k in ("public", "features", "traces", "raw")]
    blind(public)
    require(
        len(public)
        == len(table)
        == len(traces)
        == len({r["item_id"] for r in public})
        == len({r["document_sha256"] for r in public})
        == 600,
        "population_drift",
    )
    require(
        len(pairs) == 60 and [r["selection_order"] for r in pairs] == list(range(0, 600, 10)),
        "raw_coverage_drift",
    )
    rows, raw_rows, token_rows = [], [], []
    progress("float64_60_pair_cold_recompute_before")
    for i, (identity, row, trace) in enumerate(zip(public, table, traces, strict=True)):
        require(time.monotonic() - clock["began"] < 3300, "measurement_safety_timeout")
        require(
            set(identity) == PUBLIC_FIELDS
            and identity["document_sha256"] == document_hash(identity["document"])
            and identity["item_id"]
            == row["item_id"]
            == trace["item_id"]
            == "halueval/summarization-long:" + identity["document_sha256"]
            and identity["selection_order"]
            == row["selection_order"]
            == trace["selection_order"]
            == i
            and identity["static_role"]
            == ("TRAIN240" if i < 240 else "CAL180" if i < 420 else "TEST180")
            and identity["shard"] == ("a" if i < 300 else "b")
            and row["status"] == "completed",
            "identity_drift",
        )
        a, u, n = [
            identity[k] for k in ("answer_start", "answer_start_uncond", "answer_token_count")
        ]
        tokens, offsets = row["token_ids"], trace["answer_byte_offsets"]
        require(
            0
            < a
            < a + n
            == len(identity["tokens_cond"])
            == identity["total_tokens_cond"]
            == identity["answer_end"]
            <= 1024
            and identity["total_tokens_cond"] > 512
            and 0
            < u
            < u + n
            == len(identity["tokens_uncond"])
            == identity["total_tokens_uncond"]
            == identity["answer_end_uncond"]
            <= 1024
            and identity["tokens_cond"][a:]
            == identity["tokens_uncond"][u:]
            == tokens
            == trace["answer_token_ids"]
            and len(tokens) == len(offsets) == n
            and offsets[-1][1] == len(identity["candidate"].encode())
            and all(
                len(s) == 2 and s[0] == (offsets[t - 1][1] if t else 0) and s[0] < s[1]
                for t, s in enumerate(offsets)
            ),
            "token_span_drift",
        )
        matrices = features(row["features"], trace, tokens)
        shared = {
            k: identity[k]
            for k in (
                "item_id",
                "selection_order",
                "static_role",
                "document_sha256",
                "answer_token_count",
            )
        }
        rows.append(dict(shared, features=matrices, status="admitted"))
        token_rows.append(dict(shared, trace=trace))
        if i % 10 == 0:
            progress(f"raw_pair_{i}_before")
            pair = pairs[i // 10]
            require(pair["item_id"] == row["item_id"], "raw_identity_drift")
            error = independent_raw_check(pair, row["features"], tokens)
            raw_rows.append(dict(pair, max_abs_error=error, status="completed"))
            progress(f"raw_pair_{i}_after max_abs_error={error}")
    progress("float64_60_pair_cold_recompute_after")
    views = dict(full=dict(rows=rows), token_traces=dict(rows=token_rows))
    views.update({role: dict(rows=[r for r in rows if r["static_role"] == role]) for role in ROLES})
    summaries = dict(
        thermodynamic_decoupling_feature_summary=dict(
            item_count=600,
            paper="https://arxiv.org/abs/2605.18909",
            physical_energy_measured=False,
            regulatory_coupling_measured=False,
            temperature=1.0,
        ),
        hallufield_feature_summary=dict(
            item_count=600,
            paper="https://arxiv.org/abs/2509.10753",
            temperatures=[0.5, 1.0, 2.0],
            fixed_path_only=True,
        ),
        fes_proxy_feature_summary=dict(
            item_count=600,
            paper="https://arxiv.org/abs/2606.19404",
            attention_spectra_used=False,
            attention_matrix_probe_count=0,
            spectral_form_factor_computed=False,
            space="frozen_logits",
        ),
        tecp_feature_summary=dict(
            item_count=600,
            paper="https://arxiv.org/abs/2509.00461",
            calibration_performed=False,
            sampled_generation_entropy_used=False,
            scope="Vocabulary token entropy on one frozen path.",
        ),
        rank_gap_feature_summary=dict(
            item_count=600,
            paper="https://arxiv.org/abs/2612.12950",
            top_k=5,
            adjacent_gap_count=4,
            attribution_computed=False,
        ),
        shift_jev_feature_summary=dict(
            item_count=600,
            paper="https://arxiv.org/abs/2610.34329",
            certification_performed=False,
            option_permutations_used=False,
            adaptation_performed=False,
            scope="Cross-context token consistency and logit margins.",
        ),
    )
    return dict(
        views=views,
        raw_rows=raw_rows,
        max_error=max(r["max_abs_error"] for r in raw_rows),
        summaries=summaries,
    )


def envelope(clock: Json) -> Json:
    return dict(
        experiment_id=EXPERIMENT,
        task_id=TASK,
        milestone=MILESTONE,
        gate_policy=POLICY,
        random_seed=EXPERIMENT,
        inference_substrate="no_model_load_summ_long_admission_v855",
        inference_substrate_class="no_model_load",
        MODEL_SPECS=[],
        target_model=dict(MODEL, inference_invoked=False, weights_loaded_for_inference=False),
        generated_tokens=0,
        label_access_count=0,
        evaluator_vault_unopened=True,
        evaluator_vault_opened=False,
        verifier_is_oracle=False,
        duration_s=float(time.monotonic() - clock["began"]),
        phase_timings_s=deepcopy(clock["phases"]),
        task_timestamps=dict(
            started_at_utc=clock["started_at"], ended_at_utc=datetime.now(UTC).isoformat()
        ),
        task_clock_reference=dict(
            clock="time.monotonic", origin_s=clock["began"], utc_origin=clock["started_at"]
        ),
        runner_identity=dict(
            cli=CLI, executable=sys.executable, pid=os.getpid(), host=platform.node()
        ),
    )


def serialize_views(work: Json, data: Json, raw: Path, clock: Json) -> None:
    refs = {}
    for key, content in data["views"].items():
        progress("serialize_" + key + "_before")
        path = raw / (key + ".json")
        value = dict(content, **envelope(clock), methodology=METHOD)
        atomic_json(path, dict(value, reproducibility_checksum=canonical_hash(value)))
        refs[key] = ref(path)
        progress("serialize_" + key + "_after")
    path = raw / "raw-audit.json"
    publish(
        path,
        dict(envelope(clock), rows=data["raw_rows"], source_references=work["source_references"]),
    )
    data.update(view_references=refs, raw_audit_reference=ref(path))


def run(name: str, argv: list[str], raw: Path, timeout: float) -> Json:
    progress(name + "_subprocess_before")
    receipt = command(name, argv, raw, timeout)
    progress(name + "_subprocess_after passed=" + str(receipt["passed"]))
    return receipt


def qualify(raw: Path) -> tuple[list[Json], Json]:
    """Gate owned files and direct import consumers; exclude historical votes."""
    consumers = code_importers(ROOT, OWNED, TEST)
    tests = sorted({TEST, *(p for p in consumers if p.startswith("tests/"))})
    checks = [
        dict(
            name="ast_importers", passed=True, observed=consumers, tests=tests, method="python_AST"
        )
    ]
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
    for name, argv in jobs:
        checks.append(run(name, argv, raw / "logs", 600))
    cov = Coverage(data_file=str(raw / "coverage"), config_file=False)
    cov.set_option("report:exclude_lines", [])
    cov.load()
    files: list[Json] = []
    for path in OWNED:
        _, statements, excluded, missing, _ = cov.analysis2(str(ROOT / path))
        files.append(
            dict(path=path, statements=len(statements), excluded=excluded, missing=missing)
        )
    total = sum(r["statements"] for r in files)
    absent = sum(len(r["missing"]) for r in files)
    coverage = dict(
        percent_covered=100 * (total - absent) / total if total else 0.0,
        excluded=sum(len(r["excluded"]) for r in files),
        per_file=files,
    )
    checks.append(
        dict(
            name="owned_statement_coverage",
            passed=bool(total) and absent == coverage["excluded"] == 0,
            observed=coverage,
        )
    )
    return checks, coverage


def verifier_check(report: Json, timed_out: bool, exit_code: int) -> bool:
    """Accept clean and info reports when both severe counts are explicit zeros."""
    return bool(
        not timed_out
        and report.get("loaded") is True
        and report.get("max_severity", 99) <= 0
        and report.get("warning_count", 1) == report.get("critical_count", 1) == 0
        and all(f.get("severity") == "info" for f in report.get("flags", []))
        and "TAUTOLOGY" not in json.dumps(report.get("flags", [])).upper()
        and exit_code in (0, 1)
    )


def qa(candidate: Path, raw: Path) -> list[Json]:
    py = str(ROOT / ".venv/bin/python")
    cold = (
        'import os,runpy;os.chdir("/tmp");runpy.run_path('
        + repr(str(ROOT / CLI))
        + ',run_name="__main__")'
    )
    jobs = [
        ("cold_replay", ["-I", "-c", cold, "--verify", str(candidate)]),
        ("verifier_check", ["scripts/adversarial_verify.py", str(candidate), "--json"]),
        ("row_lint", ["scripts/verdict_row_consistency_lint.py", "--strict", str(candidate)]),
    ]
    checks = []
    for name, argv in jobs:
        result = run(name, ["env", "--unset=PYTHONPATH", py, "-u", *argv], raw, 300)
        if name == "verifier_check":
            try:
                reports = json.loads(Path(result["stdout_reference"]["path"]).read_bytes())[
                    "reports"
                ]
                for report in reports:
                    for severity in ("warning", "critical"):
                        report.setdefault(
                            severity + "_count",
                            sum(f.get("severity") == severity for f in report["flags"]),
                        )
                result["verifier_report"] = dict(reports=reports)
                result["passed"] = bool(reports) and all(
                    verifier_check(r, result["timed_out"], result["exit_code"]) for r in reports
                )
            except (OSError, ValueError, KeyError, TypeError):
                result["passed"] = False
        checks.append(result)
    return checks


def health_run(raw: Path) -> Json:
    """Keep the bounded whole-repository attempt outside all readiness decisions."""
    receipt = run(
        "repository_health", [str(ROOT / ".venv/bin/pytest"), "tests/python", "-q"], raw, 120
    )
    failures = [
        line
        for key in ("stdout_reference", "stderr_reference")
        for line in Path(receipt[key]["path"]).read_text(errors="replace").splitlines()
        if line.startswith(("FAILED ", "ERROR ", "E "))
    ]
    return dict(
        ran=[receipt["argv"]],
        receipts=[receipt],
        failed=[] if receipt["passed"] else [receipt["name"]],
        timeouts=[receipt["name"]] if receipt["timed_out"] else [],
        failure_details=failures,
        affects_gate=False,
        cap_s=120,
        wall_time_s=receipt["wall_time_s"],
    )


def ready(data: Json, checks: list[Json], coverage: Json) -> int:
    return int(
        len(data["views"]["full"]["rows"]) == 600
        and len(data["raw_rows"]) == 60
        and data["max_error"] <= 1e-12
        and len(checks) == len(REQUIRED)
        and {r["name"] for r in checks} == REQUIRED
        and all(r["passed"] for r in checks)
        and coverage.get("percent_covered") == 100.0
        and coverage.get("excluded") == 0
    )


def claims(data: Json, checks: list[Json], coverage: Json) -> Json:
    score = ready(data, checks, coverage)
    rows = [
        dict(
            item_id=r["item_id"],
            selection_order=r["selection_order"],
            static_role=r["static_role"],
            token_count=r["answer_token_count"],
            status="admitted",
            conditional_rank_gap_mean=float(
                np.mean([r["features"][f"conditional_rank_gap_{rank}"][0] for rank in range(1, 5)])
            ),
        )
        for r in data["views"]["full"]["rows"]
    ]
    return dict(
        summ_long_admission_ready_score=score,
        verdict_class="positive" if score else "disqualified",
        honest_verdict="complete_positive_v855_summ_long_admission"
        if score
        else "disqualified_v855_summ_long_admission",
        admitted_item_count=len(rows),
        raw_pair_recompute_count=len(data["raw_rows"]),
        raw_pair_max_abs_diff=data["max_error"],
        rows=rows,
        per_unit_rows=rows,
        scientific_efficacy_measured=False,
        split_counts={role: len(data["views"][role]["rows"]) for role in ROLES},
        **data["summaries"],
    )


def build(
    work: Json, data: Json, checks: list[Json], coverage: Json, health: Json, date: str, clock: Json
) -> Json:
    helpers = (
        pool,
        fixed_path_features,
        canonical_hash,
        sha256_file,
        blind,
        publish,
        ref,
        require,
        read,
        temperatures,
        independent_raw_check,
        trace_values,
        document_hash,
        difference,
        command,
        code_importers,
    )
    code = sorted(
        {
            *OWNED,
            TEST,
            SPEC,
            *(str(Path(fn.__code__.co_filename).resolve().relative_to(ROOT)) for fn in helpers),
        }
    )
    return dict(
        envelope(clock),
        **claims(data, checks, coverage),
        run_date=date,
        source_root=work["root"],
        source_references=work["source_references"],
        code_references=[ref(ROOT / p) for p in code],
        admitted_features_reference=data["view_references"]["full"],
        view_references=data["view_references"],
        raw_audit_reference=data["raw_audit_reference"],
        methodology=METHOD,
        health_run=health,
        owned_statement_coverage=coverage,
        gate_check_summary=checks,
    )


def replay(path: Path) -> Json:
    """Rebuild semantic contents so fresh outer hashes cannot hide false measurements."""
    try:
        value = json.loads(path.read_bytes())
        checksum = value.pop("reproducibility_checksum")
        require(
            checksum == canonical_hash(value)
            and path.stat().st_size < 10_000_000
            and type(value.get("duration_s")) is float
            and math.isfinite(value["duration_s"])
            and value["duration_s"] > 0,
            "artifact_hash_or_size_drift",
        )
        for receipt in value["code_references"]:
            require(sha256_file(Path(receipt["path"])) == receipt["sha256"], "code_hash_drift")
        work = source(Path(value["source_root"]))
        require(work["source_references"] == value["source_references"], "source_reference_drift")
        data = admit(work, clock_state())
        require(
            set(value["view_references"]) == set(data["views"])
            and value["admitted_features_reference"] == value["view_references"]["full"],
            "view_inventory_drift",
        )
        for key, receipt in value["view_references"].items():
            side = read(receipt)
            require(
                side["reproducibility_checksum"]
                == canonical_hash(
                    {k: v for k, v in side.items() if k != "reproducibility_checksum"}
                )
                and side["rows"] == data["views"][key]["rows"]
                and side["task_id"] == TASK
                and side["label_access_count"] == 0
                and side["evaluator_vault_unopened"] is True,
                "view_drift",
            )
        require(read(value["raw_audit_reference"])["rows"] == data["raw_rows"], "raw_audit_drift")
        expected = claims(data, value["gate_check_summary"], value["owned_statement_coverage"])
        identity = envelope(clock_state())
        fixed = (
            "experiment_id",
            "task_id",
            "milestone",
            "gate_policy",
            "random_seed",
            "inference_substrate",
            "inference_substrate_class",
            "MODEL_SPECS",
            "target_model",
            "generated_tokens",
            "label_access_count",
            "evaluator_vault_unopened",
            "evaluator_vault_opened",
            "verifier_is_oracle",
        )
        require(
            all(value.get(k) == v for k, v in expected.items())
            and all(value.get(k) == identity[k] for k in fixed)
            and type(value["random_seed"]) is int
            and value["health_run"]["affects_gate"] is False,
            "aggregate_drift",
        )
        return dict(passed=True, admitted_item_count=600, raw_pair_recompute_count=60)
    except (OSError, ValueError, KeyError, TypeError) as error:
        return dict(passed=False, error=str(error))


def main(argv: list[str] | None = None, clock: Json | None = None) -> int:
    clock = clock if clock is not None else clock_state()
    progress("runner_start")
    parser = argparse.ArgumentParser()
    parser.add_argument("--date", default="20261213", choices=["20261213"])
    parser.add_argument("--output", type=Path, default=ROOT / "results" / (NAME + ".json"))
    parser.add_argument("--raw", type=Path)
    parser.add_argument("--verify", "--cold-replay", type=Path)
    args = parser.parse_args(argv)
    stop = threading.Event()
    thread = threading.Thread(target=heartbeat, args=(stop,), daemon=True)
    thread.start()
    try:
        if args.verify:
            result = replay(args.verify)
            print(json.dumps(result), flush=True)
            return int(not result["passed"])
        raw = (args.raw or args.output.parent / "raw" / NAME / str(time.time_ns())).resolve()
        mark(clock, "launch")
        work = source(ROOT)
        mark(clock, "authentication")
        data = admit(work, clock)
        serialize_views(work, data, raw, clock)
        mark(clock, "measurement")
        checks, coverage = qualify(raw / "checks")
        mark(clock, "owned_gates")
        health: Json = dict(ran=[], failed=[], timeouts=[], affects_gate=False)
        candidate = raw / "candidate.json"
        for stage in ("preflight", "qualified"):
            publish(candidate, build(work, data, checks, coverage, health, args.date, clock))
            checks[:] = [r for r in checks if r["name"] not in QA_NAMES] + qa(
                candidate, raw / stage
            )
        require(ready(data, checks, coverage) == 1, "owned_gate_failed")
        mark(clock, "artifact_gates")
        health = health_run(raw / "health")
        mark(clock, "health_run")
        value = build(work, data, checks, coverage, health, args.date, clock)
        require(time.monotonic() - clock["began"] < 4800, "publication_safety_timeout")
        require(len(json.dumps(value).encode()) < 10_000_000, "primary_size_limit")
        publish(args.output, value)
        progress("publication_after " + value["honest_verdict"])
        return 0
    finally:
        stop.set()
        thread.join()
