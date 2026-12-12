"""Admit public MuSR diagnostics without labels, model loads, or detector accuracy claims."""

from __future__ import annotations

import argparse
from copy import deepcopy
from datetime import UTC, datetime
import json
import os
from pathlib import Path
import platform
import sys
import threading
import time
from typing import Any

from coverage import Coverage
import numpy as np

from carnot.reporting.acl_admission_9986 import pool, topk
from carnot.reporting.current_work_receipt import atomic_json, canonical_hash, sha256_file
from carnot.reporting.gsmplus_admission_9880 import difference
from carnot.reporting.halueval_admission_9788 import blind, publish, ref, require
from carnot.reporting.mmlu_admission_10134 import read, temperatures
from carnot.reporting.mmlu_admission_10134 import raw_check as independent_raw_check
from carnot.reporting.mmlupro_admission_9957 import trace_values
from carnot.reporting.musr_cohort_authority_10141 import PUBLIC_FIELDS
from carnot.reporting.pad512_runtime_runner_9774 import command
from carnot.reporting.summ_cohort_authority_9888 import document_hash
from carnot.testing.code_importers import code_importers

Json = dict[str, Any]
ROOT = Path(__file__).resolve().parents[3]
EXPERIMENT, TASK, MILESTONE = 10146, "exp10146-musr-admission", "2026.12.854"
NAME = "experiment_10146_v854_musr_admission"
CLI = f"scripts/experiments/{NAME}.py"
TEST = "tests/python/test_musr_admission_10146.py"
SPEC = "openspec/capabilities/v854-musr-admission-10146/spec.md"
OWNED = ["python/carnot/reporting/musr_admission_10146.py", CLI]
POLICY = "current_milestone_only_v1"
ROLES = ("TRAIN120", "CAL90", "TEST90")
MODEL = dict(
    hf_id="unsloth/Qwen3.8-27B-GGUF",
    sha256="sha256:7e78da5d7e3ae28d178121f58646953305f3e5bd3cb46f4a75584e8b6c6fe169",
)
PINS = {
    10141: (
        "results/experiment_10141_v853_musr_cohort_authority.json",
        "sha256:e83212d35dc17da3dcfad12e3d44f6a23e7b6b426806c303627d13e181f8a564",
    ),
    10145: (
        "results/experiment_10145_v854_musr_logits_a.json",
        "sha256:0b7a92abf840cf1b8f5ca49a9fe26d2bb8cdde06babe7715d16e3a24154c5771",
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
    "Admission certifies public numerical custody only. All features use a fixed teacher-forced path. "
    "HalluField uses temperature energy and entropy ranges. Fes uses frozen logit space, without attention spectra. "
    "TECP uses vocabulary token entropy, without sampled generations or conformal calibration. "
    "Rank gaps use four adjacent differences among five log probabilities, without trained attribution. "
    "SHIFT-JEV uses cross-context top-token consistency and margin differences, without option permutations, certification, or adaptation. "
    "No detector is fitted. No detection accuracy or paper performance is measured."
)


def progress(phase: str) -> None:
    """Flush boundaries so the supervisor can observe long work."""
    print(f"[exp10146] phase={phase} utc={datetime.now(UTC).isoformat()}", flush=True)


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
    """Follow pinned public receipts only; private references remain unopened."""
    progress("authentication_before")
    pins = [dict(path=str(root / p), sha256=h) for p, h in PINS.values()]
    authority, collector = [read(r) for r in pins]
    for value, number, task, milestone in (
        (authority, 10141, "exp10141-musr-cohort-authority", "2026.12.853"),
        (collector, 10145, "exp10145-musr-logits-a", MILESTONE),
    ):
        require(
            type(value["experiment_id"]) is int
            and value["experiment_id"] == number
            and value["task_id"] == task
            and value["milestone"] == milestone
            and value["evaluator_vault_unopened"] is True
            and all(value["target_model"][k] == v for k, v in MODEL.items()),
            "source_identity_drift",
        )
    pr, sr, seal_ref = [
        authority[k]
        for k in ("public_roster_reference", "shard_roster_reference", "role_seal_reference")
    ]
    public, shard, seal = read(pr)["rows"], read(sr)["rows"], read(seal_ref)
    require(
        public == shard
        and seal["public_roster_reference"] == pr
        and seal["shard_roster_reference"] == sr
        and seal["roles_sealed_timestamp_ns"]
        == authority["roles_sealed_timestamp_ns"]
        < authority["label_materialization_timestamp_ns"]
        and authority["prior_exposure_overlap_count"] == 0,
        "authority_seal_drift",
    )
    fields = dict(
        work="work_reference",
        features="shard_output_reference",
        traces="token_trace_reference",
        raw="raw_npy_manifest_reference",
        runtime="runtime_reference",
    )
    loaded = {k: read(collector[field]) for k, field in fields.items()}
    work, runtime = loaded["work"], loaded["runtime"]
    require(
        work["roster"] == public
        and all(r in work["source_references"] for r in (pins[0], pr, sr))
        and work["config"]["pad_length"] == 1024
        and work["config"]["reset_method"] == "memory_clear"
        and work["config"]["execution_mode"] == "dual_pass"
        and loaded["features"]["rows"] == runtime["rows"]
        and loaded["traces"]["rows"] == runtime["token_traces"]
        and loaded["raw"]["rows"] == runtime["raw_pairs"]
        and runtime["error"] is collector["blocker"] is None
        and runtime["label_access_count"]
        == collector["label_access_count"]
        == collector["generated_tokens"]
        == 0
        and runtime["evaluator_vault_unopened"] is True,
        "collector_binding_drift",
    )
    progress("authentication_after")
    return dict(
        root=str(root),
        public=public,
        features=loaded["features"]["rows"],
        traces=loaded["traces"]["rows"],
        raw=loaded["raw"]["rows"],
        target_model=MODEL,
        source_references=[*pins, pr, sr, seal_ref, *(collector[f] for f in fields.values())],
    )


def features(value: Json, trace: Json, tokens: list[int]) -> Json:
    """Check each retained ingredient before pooling its fixed-path proxy."""
    signals = trace_values(value)
    require(all(difference(v, trace[k]) <= 1e-12 for k, v in signals.items()), "trace_signal_drift")
    temp, hallu = temperatures(value), value["hallufield"]
    require(
        temperatures(trace) == temp
        and trace["hallufield"] == hallu
        and value["fes_logit_partition"]["attention_spectra_used"] is False,
        "temperature_trace_drift",
    )
    result: Json = {}
    candidates = topk(value)
    tecp, shift = deepcopy(value["tecp"]), deepcopy(value["shift_jev"])
    for mode in ("conditional", "unconditional"):
        scores = np.asarray(value[mode + "_top5_log_probs_t"], dtype=np.float64)
        gaps = np.asarray(value[mode + "_rank_gaps_t"], dtype=np.float64)
        require(
            scores.shape == (len(tokens), 5)
            and gaps.shape == (len(tokens), 4)
            and np.isfinite(scores).all()
            and np.all(gaps >= 0)
            and difference((scores[:, :-1] - scores[:, 1:]).tolist(), gaps.tolist()) <= 1e-12
            and trace[mode + "_rank_gaps_t"] == gaps.tolist()
            and trace[mode + "_top5_log_probs_t"] == scores.tolist(),
            "rank_gap_drift",
        )
        for rank in range(4):
            result[f"{mode}_rank_gap_{rank + 1}"] = pool(gaps[:, rank])
        require([r["temperature"] for r in temp[mode]] == [0.5, 1.0, 2.0], "temperature_grid_drift")
        for field, source_field in (("energy", "internal_energy_t"), ("entropy", "entropy_t")):
            span = np.ptp([r[source_field] for r in temp[mode]], axis=0)
            require(
                difference(span.tolist(), hallu[mode][field + "_range_t"]) <= 1e-12,
                "hallufield_drift",
            )
            require(
                difference(
                    [float(np.mean(r[source_field])) for r in temp[mode]],
                    hallu[mode][field + "_mean_by_temperature"],
                )
                <= 1e-12,
                "hallufield_mean_drift",
            )
            result[mode + "_hallufield_" + field] = pool(span)
        for row in temp[mode]:
            for field in (
                "log_partition_t",
                "free_energy_t",
                "internal_energy_t",
                "entropy_t",
                "heat_capacity_t",
            ):
                result[f"{mode}_T{row['temperature']}_{field}"] = pool(
                    np.asarray(row[field], dtype=np.float64)
                )
        entropy = np.asarray(value["token_potentials"][mode]["entropy_t"], dtype=np.float64)
        tecp[mode] = dict(
            entropy_t=entropy.tolist(),
            mean_entropy=float(entropy.mean()),
            std_entropy=float(entropy.std()),
            min_entropy=float(entropy.min()),
            max_entropy=float(entropy.max()),
        )
        shift[mode] = dict(
            logit_margin_t=gaps[:, 0].tolist(), mean_logit_margin=float(gaps[:, 0].mean())
        )
        result[mode + "_tecp_entropy"] = pool(entropy)
    consistent = (
        np.asarray(candidates["conditional"]["token_ids"])[:, 0]
        == np.asarray(candidates["unconditional"]["token_ids"])[:, 0]
    )
    delta = np.abs(
        np.asarray(shift["conditional"]["logit_margin_t"])
        - np.asarray(shift["unconditional"]["logit_margin_t"])
    )
    shift.update(
        top1_consistency_t=consistent.tolist(),
        mean_top1_consistency=float(consistent.mean()),
        margin_abs_delta_t=delta.tolist(),
    )
    require(
        difference(tecp, value["tecp"]) <= 1e-12 and trace["tecp"] == value["tecp"], "tecp_drift"
    )
    require(
        difference(shift, value["shift_jev"]) <= 1e-12 and trace["shift_jev"] == value["shift_jev"],
        "shift_jev_drift",
    )
    result["shift_jev_top1_consistency"] = pool(consistent.astype(np.float64))
    result["shift_jev_margin_abs_delta"] = pool(delta)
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
        == len({r["narrative_sha256"] for r in public})
        == 300,
        "population_drift",
    )
    require(
        len(pairs) == 30 and [r["selection_order"] for r in pairs] == list(range(0, 300, 10)),
        "raw_coverage_drift",
    )
    rows, raw_rows, token_rows = [], [], []
    progress("float64_30_pair_cold_recompute_before")
    for i, (identity, row, trace) in enumerate(zip(public, table, traces, strict=True)):
        require(time.monotonic() - clock["began"] < 3300, "measurement_safety_timeout")
        require(
            set(identity) == PUBLIC_FIELDS
            and identity["narrative_sha256"] == document_hash(identity["narrative"])
            and identity["question_sha256"] == document_hash(identity["question"])
            and identity["item_id"]
            == row["item_id"]
            == trace["item_id"]
            == "TAUR-Lab/MuSR:" + identity["narrative_sha256"]
            and identity["selection_order"]
            == row["selection_order"]
            == trace["selection_order"]
            == i
            and identity["static_role"]
            == ("TRAIN120" if i < 120 else "CAL90" if i < 210 else "TEST90")
            and identity["shard"] == "a"
            and row["status"] == "completed",
            "identity_drift",
        )
        a, u, n = [
            identity[k] for k in ("answer_start", "answer_start_uncond", "answer_token_count")
        ]
        tokens, offsets = row["token_ids"], trace["answer_byte_offsets"]
        require(
            0 < a < a + n == len(identity["tokens_cond"]) == identity["total_tokens_cond"] <= 1024
            and 0
            < u
            < u + n
            == len(identity["tokens_uncond"])
            == identity["total_tokens_uncond"]
            <= 1024
            and identity["tokens_cond"][a:]
            == identity["tokens_uncond"][u:]
            == tokens
            == trace["answer_token_ids"]
            and len(tokens) == len(offsets) == n
            and offsets[-1][1] == len(identity["answer"].encode())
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
                "narrative_sha256",
                "subtask",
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
    progress("float64_30_pair_cold_recompute_after")
    views = dict(full=dict(rows=rows), token_traces=dict(rows=token_rows))
    views.update({role: dict(rows=[r for r in rows if r["static_role"] == role]) for role in ROLES})
    summaries = dict(
        hallufield_feature_summary=dict(
            item_count=300,
            paper="https://arxiv.org/abs/2509.10753",
            temperatures=[0.5, 1.0, 2.0],
            fixed_path_only=True,
        ),
        fes_proxy_feature_summary=dict(
            item_count=300,
            paper="https://arxiv.org/abs/2606.19404",
            attention_spectra_used=False,
            attention_matrix_probe_count=0,
            spectral_form_factor_computed=False,
            space="frozen_logits",
        ),
        tecp_feature_summary=dict(
            item_count=300,
            paper="https://arxiv.org/abs/2509.00461",
            calibration_performed=False,
            sampled_generation_entropy_used=False,
            scope="Vocabulary token entropy on one frozen path.",
        ),
        rank_gap_feature_summary=dict(
            item_count=300,
            paper="https://arxiv.org/abs/2612.12950",
            top_k=5,
            adjacent_gap_count=4,
            attribution_computed=False,
        ),
        shift_jev_feature_summary=dict(
            item_count=300,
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
        inference_substrate="cpu_authenticated_frozen_logits_float64_reduction",
        inference_substrate_class="no_model_load",
        MODEL_SPECS=[],
        target_model=dict(MODEL, inference_invoked=False, weights_loaded_for_inference=False),
        generated_tokens=0,
        label_access_count=0,
        evaluator_vault_unopened=True,
        evaluator_vault_opened=False,
        verifier_is_oracle=False,
        duration_s=clock["boundary"],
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
        checks.append(run(name, argv, raw / "logs", 300))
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
        len(data["views"]["full"]["rows"]) == 300
        and len(data["raw_rows"]) == 30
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
        musr_admission_ready_score=score,
        verdict_class="positive" if score else "disqualified",
        honest_verdict="complete_positive_v854_musr_admission"
        if score
        else "disqualified_v854_musr_admission",
        admitted_item_count=len(rows),
        raw_pair_recompute_count=len(data["raw_rows"]),
        raw_pair_max_abs_error=data["max_error"],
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
        topk,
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
            checksum == canonical_hash(value) and path.stat().st_size < 10_000_000,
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
        return dict(passed=True, admitted_item_count=300, raw_pair_recompute_count=30)
    except (OSError, ValueError, KeyError, TypeError) as error:
        return dict(passed=False, error=str(error))


def main(argv: list[str] | None = None, clock: Json | None = None) -> int:
    clock = clock if clock is not None else clock_state()
    progress("runner_start")
    parser = argparse.ArgumentParser()
    parser.add_argument("--date", default="20261212", choices=["20261212"])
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
