"""Admit sealed public MMLU diagnostics without opening evaluator evidence.

These features certify numerical custody. They do not measure detector accuracy.
"""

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

from carnot.reporting.acl_admission_9986 import derive, pool, topk
from carnot.reporting.ai2science_admission_10068 import stream
from carnot.reporting.current_work_receipt import atomic_json, canonical_hash, sha256_file
from carnot.reporting.gsmplus_admission_9880 import difference
from carnot.reporting.halueval_admission_9788 import blind, publish, ref, require
from carnot.reporting.mmlu_cohort_authority_10118 import PUBLIC_FIELDS
from carnot.reporting.mmlupro_admission_9957 import semantic, trace_values
from carnot.reporting.pad512_runtime_runner_9774 import command
from carnot.reporting.ragtruth_qa_admission_10111 import raw_check as base_raw_check
from carnot.reporting.summ_cohort_authority_9888 import document_hash
from carnot.testing.code_importers import code_importers

Json = dict[str, Any]
ROOT = Path(__file__).resolve().parents[3]
EXPERIMENT, TASK, MILESTONE = 10134, "exp10134-mmlu-admission", "2026.12.853"
NAME = "experiment_10134_v853_mmlu_admission"
CLI = f"scripts/experiments/{NAME}.py"
TEST = "tests/python/test_v853_mmlu_admission_10134.py"
SPEC = "openspec/capabilities/v853-mmlu-admission-10134/spec.md"
OWNED = ["python/carnot/reporting/mmlu_admission_10134.py", CLI]
POLICY = "current_milestone_only_v1"
MODEL = dict(
    hf_id="unsloth/Qwen3.8-27B-GGUF",
    sha256="sha256:7e78da5d7e3ae28d178121f58646953305f3e5bd3cb46f4a75584e8b6c6fe169",
)
PINS = {
    10118: (
        "results/experiment_10118_v852_mmlu_cohort_authority.json",
        "sha256:25134d4b92c026dc6009086be664c5dad98c0c5b50ae0274ebd9af685d06d418",
    ),
    10122: (
        "results/experiment_10122_v852_mmlu_logits_a.json",
        "sha256:c65b4550041d13fcc54060227c244d9f90de48c33d80fe777c75a9fe3debc0c4",
    ),
    10133: (
        "results/experiment_10133_v853_mmlu_logits_b.json",
        "sha256:2441f5109c68ec9ded4e01724d2044597a4e5f3674f89824e80e8daf7c190f3d",
    ),
    10124: (
        "results/experiment_10124_v852_mmlu_logits_c.json",
        "sha256:d3c4985e32d33ebe20afae2b45d85f7ca523caa8980381309fd5829644c86a76",
    ),
}
QA_NAMES = ["cold_replay", "verifier_check", "row_lint"]
REQUIRED = [
    "ast_importers",
    "owned_pytest",
    "ruff",
    "format",
    "mypy",
    "spec",
    "owned_statement_coverage",
    *QA_NAMES,
]
METHOD = (
    "Frozen teacher-forced logits provide diagnostic proxies only. "
    "HalluField uses temperature energy and entropy stability on one fixed path. "
    "Fes uses the logit partition, with zero attention-matrix probes. "
    "No attention Laplacian or spectral form factor is available. "
    "TECP uses reference-free vocabulary token entropy without conformal calibration or sampled generations. "
    "Top-5 Rank-Gap uses four adjacent log probability differences without trained attribution. "
    "No labels, detector fitting, detector accuracy, or paper performance claims occur."
)


def progress(message: str) -> None:
    """Keep phase changes visible while native calls run."""
    print(f"[exp10134] phase={message} timestamp={datetime.now(UTC).isoformat()}", flush=True)


def clock_state(began: float | None = None, started_at: str | None = None) -> Json:
    return dict(
        began=time.monotonic() if began is None else began,
        started_at=started_at or datetime.now(UTC).isoformat(),
        boundary=0.0,
        phases={},
    )


def mark(clock: Json, name: str) -> None:
    """Close one span so later phases cannot change its duration."""
    require(name not in clock["phases"], "duplicate_phase")
    end = time.monotonic() - clock["began"]
    clock["phases"][name] = dict(
        start_s=clock["boundary"], end_s=end, duration_s=end - clock["boundary"]
    )
    clock["boundary"] = end
    progress(name + "_after")


def heartbeat(stop: Any) -> None:
    while not stop.wait(45):
        progress("heartbeat")


def read(receipt: Json) -> Any:
    """Reject private paths before hashing, including resolved link targets."""
    path = Path(receipt["path"])
    require(
        not any(
            word in str(p).lower()
            for p in (path, path.resolve())
            for word in ("label", "vault", "evaluator")
        ),
        "private_access_forbidden",
    )
    require(sha256_file(path) == receipt["sha256"], "evidence_hash_drift")
    return (
        np.load(path, allow_pickle=False)
        if path.suffix == ".npy"
        else json.loads(path.read_bytes())
    )


def source(root: Path) -> Json:
    """Follow only the pinned public evidence graph."""
    progress("input_authentication_before")
    refs = {n: dict(path=str(root / p), sha256=h) for n, (p, h) in PINS.items()}
    artifacts = {n: read(r) for n, r in refs.items()}
    for n, a in artifacts.items():
        require(
            type(a["experiment_id"]) is int
            and a["experiment_id"] == n
            and a["milestone"] == ("2026.12.853" if n == 10133 else "2026.12.852")
            and a["evaluator_vault_unopened"] is True
            and all(a["target_model"][k] == v for k, v in MODEL.items()),
            "source_identity_drift",
        )
    authority = artifacts[10118]
    require(
        authority["task_id"] == "exp10118-mmlu-cohort-authority"
        and authority["prior_exposure_overlap_count"]
        == authority["cross_split_overlap_count"]
        == 0,
        "authority_drift",
    )
    public_ref, seal_ref = authority["public_roster_reference"], authority["role_seal_reference"]
    public, seal = read(public_ref)["rows"], read(seal_ref)
    require(
        seal["public_roster_reference"] == public_ref
        and seal["shard_roster_references"] == authority["shard_roster_references"]
        and seal["roles_sealed_timestamp_ns"]
        == authority["roles_sealed_timestamp_ns"]
        < authority["label_materialization_timestamp_ns"],
        "seal_drift",
    )
    references = [*refs.values(), public_ref, seal_ref]
    shards = []
    for i, n in enumerate((10122, 10133, 10124)):
        progress(f"authenticate_shard_{i}_before")
        a = artifacts[n]
        mapping = dict(
            work="work_reference",
            features="shard_output_reference",
            traces="token_trace_reference",
            raw="raw_npy_manifest_reference",
            runtime="runtime_reference",
        )
        shard = {k: read(a[v]) for k, v in mapping.items()}
        roster_ref = authority["shard_roster_references"]["abc"[i]]
        roster = read(roster_ref)["rows"]
        spec, runtime = a["shard_spec"], shard["runtime"]
        require(
            a["task_id"] == f"exp{n}-mmlu-logits-{'abc'[i]}"
            and shard["work"]["roster"] == roster == public[300 * i : 300 * (i + 1)]
            and public_ref in shard["work"]["source_references"]
            and roster_ref in shard["work"]["source_references"]
            and [spec[k] for k in ("slice_start", "slice_end", "item_count", "raw_pair_count")]
            == [300 * i, 300 * (i + 1), 300, 30]
            and shard["features"]["rows"] == runtime["rows"]
            and shard["traces"]["rows"] == runtime["token_traces"]
            and shard["raw"]["rows"] == runtime["raw_pairs"]
            and runtime["error"] is None
            and a["blocker"] is None
            and a["label_access_count"]
            == runtime["label_access_count"]
            == a["generated_tokens"]
            == 0
            and runtime["evaluator_vault_unopened"] is True,
            "shard_binding_drift",
        )
        references.extend([*(a[v] for v in mapping.values()), roster_ref])
        shards.append(shard)
        progress(f"authenticate_shard_{i}_after")
    require(
        all(s["work"]["config"] == shards[0]["work"]["config"] for s in shards), "runtime_drift"
    )
    progress("input_authentication_after")
    return dict(
        root=str(root),
        public=public,
        shards=shards,
        source_references=references,
        target_model=MODEL,
    )


def temperatures(value: Json) -> Json:
    """Normalize the first shard's older temperature key names."""
    result: Json = {}
    for mode in ("conditional", "unconditional"):
        result[mode] = [
            {
                k: r["energy_t" if k == "internal_energy_t" and "energy_t" in r else k]
                for k in (
                    "temperature",
                    "log_partition_t",
                    "free_energy_t",
                    "internal_energy_t",
                    "entropy_t",
                    "heat_capacity_t",
                )
            }
            for r in value["fes_logit_partition"][mode]
        ]
    return result


def raw_check(pair: Json, value: Json, tokens: list[int]) -> float:
    """Use independent float64 reducers for base and temperature features."""
    maximum = base_raw_check(pair, value, tokens)
    expected = temperatures(value)
    for mode in ("conditional", "unconditional"):
        raw = read(pair[mode])
        require(
            raw.dtype == np.dtype("float32")
            and raw.shape[0] == len(tokens) + 1
            and np.isfinite(raw).all(),
            "raw_dtype_or_shape",
        )
        z = np.asarray(raw[:-1], dtype=np.float64)
        for observed, temperature in zip(expected[mode], (0.5, 1.0, 2.0), strict=True):
            scaled = z / temperature
            peak = scaled.max(axis=1, keepdims=True)
            shifted = scaled - peak
            weights = np.exp(shifted)
            logsum = np.log(weights.sum(axis=1, keepdims=True))
            logp = shifted - logsum
            p = np.exp(logp)
            logz = (peak + logsum)[:, 0]
            energy = -(p * z).sum(axis=1)
            rebuilt = dict(
                temperature=temperature,
                log_partition_t=logz.tolist(),
                free_energy_t=(-temperature * logz).tolist(),
                internal_energy_t=energy.tolist(),
                entropy_t=(-(p * logp).sum(axis=1)).tolist(),
                heat_capacity_t=(
                    (p * (-z - energy[:, None]) ** 2).sum(axis=1) / temperature**2
                ).tolist(),
            )
            maximum = max(maximum, difference(rebuilt, observed))
    require(maximum <= 1e-12, "temperature_recompute_drift")
    return maximum


def admit(work: Json, clock: Json) -> Json:
    """Check exact population, token alignment, and every retained numerical pair."""
    public = work["public"]
    blind(public)
    require(
        len(public)
        == len({r["item_id"] for r in public})
        == len({r["question_sha256"] for r in public})
        == 900,
        "population_drift",
    )
    require(len(work["shards"]) == 3, "shard_count")
    rows, traces, units = [], [], []
    progress("float64_90_pair_cold_recompute_before")
    for shard_index, shard in enumerate(work["shards"]):
        table, frozen, raw = [shard[k]["rows"] for k in ("features", "traces", "raw")]
        require(
            len(table) == len(frozen) == 300
            and len(raw) == 30
            and [p["selection_order"] for p in raw]
            == list(range(300 * shard_index, 300 * (shard_index + 1), 10)),
            "shard_coverage_drift",
        )
        for j, (row, trace) in enumerate(zip(table, frozen, strict=True)):
            require(time.monotonic() - clock["began"] < 3300, "measurement_safety_timeout")
            order = 300 * shard_index + j
            identity, value, tokens = public[order], row["features"], row["token_ids"]
            require(
                set(identity) == PUBLIC_FIELDS
                and identity["question_sha256"] == document_hash(identity["question"])
                and row["item_id"]
                == trace["item_id"]
                == identity["item_id"]
                == "cais/mmlu:" + identity["question_sha256"]
                and row["selection_order"]
                == trace["selection_order"]
                == identity["selection_order"]
                == order
                and identity["shard"] == "abc"[shard_index]
                and identity["static_role"]
                == ("TRAIN360" if order < 360 else "CAL240" if order < 600 else "TEST300")
                and row["status"] == "completed",
                "identity_drift",
            )
            a, u, n = [
                identity[k] for k in ("answer_start", "answer_start_uncond", "answer_token_count")
            ]
            require(
                0
                < a
                < a + n
                == len(identity["tokens_cond"])
                == identity["total_tokens_cond"]
                <= 1024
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
                and len(tokens) == n,
                "token_identity_drift",
            )
            offsets = trace["answer_byte_offsets"]
            require(
                len(offsets) == n
                and all(
                    len(s) == 2 and s[0] == (offsets[t - 1][1] if t else 0) and s[0] < s[1]
                    for t, s in enumerate(offsets)
                )
                and offsets[-1][1] == len(identity["answer"].encode()),
                "byte_offset_drift",
            )
            signals = trace_values(value)
            require(
                all(difference(v, trace[k]) <= 1e-12 for k, v in signals.items()),
                "trace_signal_drift",
            )
            temp = temperatures(value)
            hallu = value["hallu_field" if shard_index == 0 else "hallufield"]
            require(
                trace["hallu_field" if shard_index == 0 else "hallufield"] == hallu
                and temperatures(trace) == temp,
                "temperature_trace_drift",
            )
            for mode in ("conditional", "unconditional"):
                scores = np.asarray(value[mode + "_top5_log_probs_t"], dtype=np.float64)
                gaps = np.asarray(value[mode + "_rank_gaps_t"], dtype=np.float64)
                require(
                    scores.shape == (n, 5)
                    and gaps.shape == (n, 4)
                    and np.isfinite(scores).all()
                    and np.all(gaps >= 0)
                    and difference((scores[:, :-1] - scores[:, 1:]).tolist(), gaps.tolist())
                    <= 1e-12
                    and trace[mode + "_rank_gaps_t"] == gaps.tolist()
                    and trace[mode + "_top5_log_probs_t"] == scores.tolist(),
                    "rank_gap_drift",
                )
                for field, source_field in (
                    ("energy", "internal_energy_t"),
                    ("entropy", "entropy_t"),
                ):
                    expected = np.ptp([r[source_field] for r in temp[mode]], axis=0).tolist()
                    require(
                        difference(expected, hallu[mode][field + "_range_t"]) <= 1e-12,
                        "hallufield_drift",
                    )
            if j % 10 == 0:
                pair = raw[j // 10]
                require(pair["item_id"] == row["item_id"], "raw_identity_drift")
                progress(f"raw_pair_{order}_before")
                diff = raw_check(pair, value, tokens)
                units.append(
                    dict(
                        pair,
                        shard="ABC"[shard_index],
                        max_abs_recompute_diff=diff,
                        status="completed",
                        label_access_count=0,
                    )
                )
                progress(f"raw_pair_{order}_after max_abs_recompute_diff={diff}")
            matrices, diagnostic = derive(signals, topk(value), tokens)
            matrices.update(semantic(signals))
            matrices.update(
                {
                    k: value[k]
                    for k in (
                        "localized_contrastive_energy",
                        "probability_length_rich",
                        "raw_energy",
                        "energy_donor",
                        "legacy_raw_energy",
                        "localized_energy_summary_11",
                    )
                }
            )
            for mode in ("conditional", "unconditional"):
                for r in temp[mode]:
                    for name in (
                        "free_energy_t",
                        "internal_energy_t",
                        "entropy_t",
                        "heat_capacity_t",
                    ):
                        matrices[f"{mode}_T{r['temperature']}_{name}"] = pool(
                            np.asarray(r[name], dtype=np.float64)
                        )
                matrices[mode + "_tecp_entropy"] = pool(
                    np.asarray(value["token_potentials"][mode]["entropy_t"], dtype=np.float64)
                )
                for rank in range(4):
                    matrices[f"{mode}_rank_gap_{rank + 1}"] = pool(
                        np.asarray(value[mode + "_rank_gaps_t"], dtype=np.float64)[:, rank]
                    )
                for field in ("energy_range_t", "entropy_range_t"):
                    matrices[mode + "_hallufield_" + field] = pool(
                        np.asarray(hallu[mode][field], dtype=np.float64)
                    )
            shared = {
                k: identity[k]
                for k in (
                    "item_id",
                    "selection_order",
                    "static_role",
                    "question_sha256",
                    "answer_token_count",
                    "subject",
                    "macro_discipline",
                )
            }
            rows.append(dict(shared, features=matrices))
            traces.append(
                dict(
                    shared,
                    answer_token_ids=tokens,
                    answer_byte_offsets=offsets,
                    **signals,
                    temperature_features=temp,
                    diagnostics=diagnostic,
                    **{
                        k: value[k]
                        for k in (
                            "conditional_rank_gaps_t",
                            "unconditional_rank_gaps_t",
                            "conditional_top5_log_probs_t",
                            "unconditional_top5_log_probs_t",
                        )
                    },
                )
            )
    progress("float64_90_pair_cold_recompute_after")
    static = dict(
        splits={
            role: dict(rows=[r for r in rows if r["static_role"] == role])
            for role in ("TRAIN360", "CAL240", "TEST300")
        }
    )
    return dict(
        full=dict(rows=rows, methodology=METHOD),
        static=static,
        online=stream(static["splits"]["TRAIN360"]["rows"]),
        traces=dict(rows=traces),
        rows=units,
        max_abs_recompute_diff=max(r["max_abs_recompute_diff"] for r in units),
        hallufield_feature_summary=dict(
            item_count=900,
            temperatures=[0.5, 1.0, 2.0],
            paper="https://arxiv.org/abs/2509.10753",
            fixed_path_only=True,
        ),
        fes_proxy_summary=dict(
            item_count=900,
            attention_matrix_probe_count=0,
            attention_spectra_used=False,
            paper="https://arxiv.org/abs/2606.19404",
            scope="Frozen logit-partition free-energy and heat-capacity proxy.",
        ),
        tecp_entropy_summary=dict(
            item_count=900,
            reference_free=True,
            conformal_calibration_run=False,
            paper="https://arxiv.org/abs/2509.00461",
            scope="Vocabulary token entropy only. No coverage guarantee.",
        ),
        rank_gap_summary=dict(
            item_count=900,
            top_k=5,
            adjacent_gap_count=4,
            paper="https://arxiv.org/abs/2612.12950",
            attribution_computed=False,
        ),
    )


def envelope(work: Json, clock: Json) -> Json:
    return dict(
        experiment_id=EXPERIMENT,
        task_id=TASK,
        milestone=MILESTONE,
        gate_policy=POLICY,
        random_seed=EXPERIMENT,
        inference_substrate="cpu_authenticated_frozen_logits_float64_reduction",
        inference_substrate_class="no_model_load",
        MODEL_SPECS=[],
        target_model=dict(
            work["target_model"], inference_invoked=False, weights_loaded_for_inference=False
        ),
        generated_tokens=0,
        label_access_count=0,
        evaluator_vault_unopened=True,
        evaluator_vault_opened=False,
        verifier_is_oracle=False,
        phase_timings_s=deepcopy(clock["phases"]),
        task_timestamps=dict(
            started_at_utc=clock["started_at"],
            ended_at_utc=datetime.now(UTC).isoformat(),
            wall_time_s=clock["boundary"],
        ),
        task_clock_reference=dict(
            clock="time.monotonic", origin_s=clock["began"], utc_origin=clock["started_at"]
        ),
        runner_identity=dict(
            cli=CLI, pid=os.getpid(), host=platform.node(), executable=sys.executable
        ),
    )


def serialize_views(work: Json, data: Json, raw: Path, clock: Json) -> None:
    refs = {}
    for key in ("full", "static", "online", "traces"):
        progress("serialize_" + key + "_before")
        path = raw / (key + ".json")
        value = dict(data[key], **envelope(work, clock))
        atomic_json(path, dict(value, reproducibility_checksum=canonical_hash(value)))
        refs[key] = ref(path)
        progress("serialize_" + key + "_after")
    data["view_references"] = refs


def qualify(raw: Path) -> tuple[list[Json], Json]:
    """Run owned tests and all direct consumers without historical gate votes."""
    raw.mkdir(parents=True, exist_ok=True)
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
        progress(name + "_before")
        checks.append(command(name, argv, raw / "logs", 300))
        progress(name + "_after passed=" + str(checks[-1]["passed"]))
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
    """Accept clean and info reports only when severe counts are explicit zeros."""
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
    """Run a fresh interpreter replay and the two artifact checks."""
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
        progress(name + "_before")
        result = command(name, ["env", "--unset=PYTHONPATH", py, "-u", *argv], raw, 300)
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
        progress(name + "_after passed=" + str(result["passed"]))
    return checks


def health_run(raw: Path) -> Json:
    """Keep the complete repository attempt outside the current gate."""
    progress("repository_health_before")
    receipt = command(
        "repository_health", [str(ROOT / ".venv/bin/pytest"), "tests/python", "-q"], raw, 290
    )
    failures = [
        line
        for key in ("stdout_reference", "stderr_reference")
        for line in Path(receipt[key]["path"]).read_text(errors="replace").splitlines()
        if line.startswith(("FAILED ", "ERROR ", "E "))
    ]
    progress("repository_health_after")
    return dict(
        ran=[receipt["argv"]],
        receipts=[receipt],
        failed=[] if receipt["passed"] else [receipt["name"]],
        timeouts=[receipt["name"]] if receipt["timed_out"] else [],
        failure_details=failures,
        affects_gate=False,
        cap_s=300,
        wall_time_s=receipt["wall_time_s"],
    )


def ready(data: Json, checks: list[Json], coverage: Json) -> int:
    return int(
        len(data["full"]["rows"]) == 900
        and len(data["rows"]) == 90
        and data["max_abs_recompute_diff"] <= 1e-12
        and len(checks) == len(REQUIRED)
        and {r["name"] for r in checks} == set(REQUIRED)
        and all(r["passed"] for r in checks)
        and coverage.get("percent_covered") == 100.0
        and coverage.get("excluded") == 0
    )


def claims(data: Json, checks: list[Json], coverage: Json) -> Json:
    score = ready(data, checks, coverage)
    return dict(
        mmlu_admission_ready_score=score,
        verdict_class="positive" if score else "disqualified",
        honest_verdict="complete_positive_v853_mmlu_admission"
        if score
        else "disqualified_v853_mmlu_admission",
        admitted_item_count=len(data["full"]["rows"]),
        raw_pair_recompute_count=len(data["rows"]),
        max_abs_recompute_diff=data["max_abs_recompute_diff"],
        duplicate_item_id_count=0,
        missing_item_count=0,
        rows=data["rows"],
        per_unit_rows=data["rows"],
        scientific_efficacy_measured=False,
        **{
            k: data[k]
            for k in (
                "hallufield_feature_summary",
                "fes_proxy_summary",
                "tecp_entropy_summary",
                "rank_gap_summary",
            )
        },
    )


def build(
    work: Json, data: Json, checks: list[Json], coverage: Json, health: Json, date: str, clock: Json
) -> Json:
    code = [*OWNED, TEST, SPEC]
    code.extend(
        sorted(
            {
                str(Path(v.__code__.co_filename).resolve().relative_to(ROOT))
                for v in (
                    derive,
                    pool,
                    topk,
                    stream,
                    trace_values,
                    semantic,
                    base_raw_check,
                    difference,
                    document_hash,
                    blind,
                    publish,
                    ref,
                    require,
                    command,
                    code_importers,
                    atomic_json,
                    canonical_hash,
                    sha256_file,
                )
            }
        )
    )
    return dict(
        envelope(work, clock),
        **claims(data, checks, coverage),
        run_date=date,
        duration_s=clock["boundary"],
        source_root=work["root"],
        source_references=work["source_references"],
        code_references=[ref(ROOT / p) for p in code],
        health_run=health,
        owned_statement_coverage=coverage,
        gate_check_summary=checks,
        admitted_views_reference=data["view_references"],
        methodology=METHOD,
        task_classification="synthesis_only",
    )


def replay(path: Path) -> Json:
    """Rebuild views and claims so a new outer hash cannot hide false evidence."""
    try:
        value = json.loads(path.read_bytes())
        checksum = value.pop("reproducibility_checksum")
        require(checksum == canonical_hash(value), "artifact_checksum_drift")
        require(path.stat().st_size < 10_000_000, "primary_size_limit")
        for receipt in value["code_references"]:
            require(sha256_file(Path(receipt["path"])) == receipt["sha256"], "code_hash_drift")
        work = source(Path(value["source_root"]))
        require(value["source_references"] == work["source_references"], "source_reference_drift")
        data = admit(work, clock_state())
        for key, receipt in value["admitted_views_reference"].items():
            sidecar = read(receipt)
            require({k: sidecar[k] for k in data[key]} == data[key], "view_drift")
            require(
                sidecar["experiment_id"] == EXPERIMENT
                and sidecar["task_id"] == TASK
                and sidecar["milestone"] == MILESTONE
                and sidecar["label_access_count"] == 0
                and sidecar["evaluator_vault_unopened"] is True,
                "view_identity_drift",
            )
        expected = claims(data, value["gate_check_summary"], value["owned_statement_coverage"])
        require(
            all(value.get(k) == v for k, v in expected.items())
            and value["experiment_id"] == EXPERIMENT
            and value["task_id"] == TASK
            and value["milestone"] == MILESTONE
            and value["gate_policy"] == POLICY
            and type(value["random_seed"]) is int
            and value["random_seed"] == EXPERIMENT
            and value["label_access_count"] == value["generated_tokens"] == 0
            and value["evaluator_vault_unopened"] is True
            and value["verifier_is_oracle"] is False
            and value["MODEL_SPECS"] == []
            and value["inference_substrate_class"] == "no_model_load"
            and value["health_run"]["affects_gate"] is False,
            "aggregate_drift",
        )
        return dict(passed=True, admitted_item_count=900, raw_pair_recompute_count=90)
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
        mark(clock, "input_load")
        data = admit(work, clock)
        serialize_views(work, data, raw, clock)
        mark(clock, "compute")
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
        progress("health_run_before")
        health = health_run(raw / "health")
        mark(clock, "health_run")
        mark(clock, "publication")
        value = build(work, data, checks, coverage, health, args.date, clock)
        require(time.monotonic() - clock["began"] < 4800, "publication_safety_timeout")
        require(len(json.dumps(value).encode()) < 10_000_000, "primary_size_limit")
        publish(args.output, value)
        progress("FINAL " + value["honest_verdict"])
        return 0
    finally:
        stop.set()
        thread.join()
