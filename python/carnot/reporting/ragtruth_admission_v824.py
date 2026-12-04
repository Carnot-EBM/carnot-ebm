"""REQ-REPORT-9754-AUTH/RAW/VIEWS/GATES: admit sealed public evidence without labels.

The two preprocessing fits use only their declared training groups. Archived
matrices qualify feature custody; they make no claim about verifier accuracy.
"""

from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
import os
from pathlib import Path
import re
import threading
import time
from typing import Any

from coverage import Coverage
import numpy as np

from carnot.reporting.current_work_receipt import (
    atomic_json,
    build_current_work_receipt,
    canonical_hash,
    sha256_file,
)
from carnot.reporting.logit_methods_9126 import Stream, protocol
from carnot.reporting.online_methods_9132 import transform
from carnot.reporting.ragtruth_cohort_runner_v824 import command

Json = dict[str, Any]
ROOT = Path(__file__).resolve().parents[3]
NAME = "experiment_9754_v824_ragtruth_admission"
CLI = f"scripts/experiments/{NAME}.py"
TEST = "tests/python/test_ragtruth_admission_v824_9754.py"
SPEC = "openspec/capabilities/research-reporting-v824-9754/spec.md"
OWNED = ["python/carnot/reporting/ragtruth_admission_v824.py", CLI]
POLICY = "current_milestone_only_v1"
PINS = {
    "results/experiment_9750_v824_ragtruth_cohort_authority.json": "sha256:5b9a8c5319d5c38c70c1cce6e12dfd7ae1245e052f835bb158502d76465f55c0",
    "results/experiment_9751_v824_ragtruth_logits_a.json": "sha256:564d50f8eb8fd41516c02535cb64841bac549b0588d8ea9955915ee6c057d592",
    "results/experiment_9752_v824_ragtruth_logits_b.json": "sha256:79ea190cad16a6ecb6977f69ed22b668d6198708f7b64620b053b8ed4d5f19b2",
    "results/experiment_9753_v824_ragtruth_logits_c.json": "sha256:301e48b7926bcd5f447612b91563e75bab476877a27e3230e117772c6fde6dd0",
}
REQUIRED = [
    "owned_tests",
    "zero_preexisting_importers",
    "ruff",
    "format",
    "mypy",
    "spec_coverage",
    "owned_statement_coverage",
    "cold_replay",
    "adversarial",
    "row_lint",
]
COUNTS = dict(QA=140, Data2txt=80, Summary=80)
META = [
    "unit_id",
    "qid",
    "response_id",
    "sibling",
    "order",
    "task_type",
    "static_role",
    "online_role",
    "answer_tokens",
    "total_tokens",
]


def progress(phase: str) -> None:
    """Flush boundaries so a long CPU reduction cannot appear stalled."""
    print("[exp9754] " + phase, flush=True)


def require(condition: Any, reason: str) -> None:
    if not condition:
        raise ValueError(reason)


def ref(path: Path) -> Json:
    return dict(path=str(path.resolve()), sha256=sha256_file(path))


def read(reference: Json) -> Any:
    """Authenticate bytes before decoding; matrices remain mapped instead of copied."""
    path = Path(reference["path"])
    require(sha256_file(path) == reference["sha256"], "evidence_hash_drift:" + str(path))
    return (
        np.load(path, mmap_mode="r", allow_pickle=False)
        if path.suffix == ".npy"
        else json.loads(path.read_bytes())
    )


def blind(node: Any) -> None:
    """Reject annotation keys at every depth, including empty label containers."""
    if isinstance(node, dict):
        require(
            not any(re.search("label|annotat|hallucinat", str(k), re.I) for k in node),
            "label_field",
        )
        for child in node.values():
            blind(child)
    elif isinstance(node, list):
        for child in node:
            blind(child)


def source(root: Path) -> Json:
    """Follow an explicit public-only reference list; evaluator references stay unopened."""
    references = [dict(path=str(root / p), sha256=h) for p, h in PINS.items()]
    cohort, *artifacts = [read(r) for r in references]
    require(
        cohort["cohort_authority_ready_score"] == 1
        and cohort["independent_cohort_verified"] is True,
        "cohort_not_ready",
    )
    public = read(cohort["public_roster_reference"])
    references.append(cohort["public_roster_reference"])
    require(cohort["task_type_counts"] == COUNTS, "authority_task_counts")
    config = artifacts[0]["qualified_runtime_config_pad1024"]
    require(
        config["pad_length"] == 1024
        and config["execution_mode"] in ["single_pass", "consensus_3of7"],
        "qualified_runtime",
    )
    shards = []
    for letter, artifact in zip("abc", artifacts, strict=True):
        require(
            artifact[f"logits_{letter}_ready_score"] == 1
            and artifact["spot_check_max_abs_diff"] == 0.0,
            "shard_not_ready",
        )
        require(
            artifact["qualified_runtime_config_pad1024"] == config
            and artifact["execution_mode"] == config["execution_mode"],
            "runtime_config_drift",
        )
        shard = dict(artifact=artifact)
        for key in ["work", "features", "raw_vectors", "runtime"]:
            reference = artifact[key + "_reference"]
            shard[key] = read(reference)
            references.append(reference)
        work = shard["work"]
        require(
            canonical_hash({k: v for k, v in work.items() if k != "binding"})
            == work["binding"]
            == shard["features"]["binding"],
            "work_binding_drift",
        )
        require(
            work["config"] == config
            and shard["features"]["rows"] == shard["runtime"]["rows"]
            and shard["raw_vectors"]["rows"] == shard["runtime"]["raw_vectors"],
            "sidecar_drift",
        )
        shards.append(shard)
    return dict(
        public=public,
        shards=shards,
        source_references=references,
        config=config,
        independent_cohort_verified=True,
    )


def reduce(z: Any, tokens: list[int], prefix: int) -> Json:
    """Use the frozen chunked reducer, preserving adjacent spill across chunk boundaries."""
    require(z.ndim == 2 and z.shape[0] == len(tokens), "raw_shape")
    stream = Stream(z.shape[1], prefix)
    digest = hashlib.sha256()
    for start in range(0, len(tokens), 128):
        stop = min(start + 128, len(tokens))
        digest.update(np.ascontiguousarray(z[start:stop]).tobytes())
        stream.add(
            z[start:stop], tokens[start:stop], list(range(prefix + start - 1, prefix + stop - 1))
        )
    value = stream.finish()
    value["logits_sha256"] = "sha256:" + digest.hexdigest()
    return value


def fit_view(rows: list[Json], view: str) -> Json:
    """Fit population statistics on declared training answers, never calibration or future groups."""
    role = "TRAIN150" if view == "static" else "TRAIN100"
    field = view + "_role"
    mask = np.array([r[field] == role for r in rows])
    x = np.asarray([r["features"] for r in rows], dtype=float)
    require(mask.any() and np.isfinite(x).all(), "finite_training_required")
    median = np.median(x[mask], axis=0)
    mean, scale = x[mask].mean(axis=0), x[mask].std(axis=0)
    scale[scale == 0] = 1
    z = (x - mean) / scale
    fitted = dict(
        median=median.tolist(),
        mean=mean.tolist(),
        scale=scale.tolist(),
        minimum=z[mask].min(axis=0).tolist(),
        maximum=z[mask].max(axis=0).tolist(),
    )
    transformed = z if view == "static" else transform(x, fitted)
    return dict(
        fit_role=role,
        fit_qids=sorted({r["qid"] for r in rows if r[field] == role}),
        feature_names=protocol()["features"],
        fitted=fitted,
        rows=[
            dict(r, transformed_features=t.tolist()) for r, t in zip(rows, transformed, strict=True)
        ],
    )


def admit(work: Json) -> Json:
    """Require all sealed slots and recompute every designated complete answer matrix."""
    public = work["public"]
    blind(public)
    questions, expected = public["questions"], public["rows"]
    require(
        len(questions) == 300
        and len(expected) == 900
        and len({q["source_id"] for q in questions}) == 300
        and len({r["unit_id"] for r in expected}) == 900,
        "exact_population_required",
    )
    require(Counter(q["task_type"] for q in questions) == COUNTS, "task_counts_drift")
    require(
        Counter(q["static_role"] for q in questions) == dict(TRAIN150=150, CAL50=50, TEST100=100),
        "static_partition_drift",
    )
    online_counts = dict(
        TRAIN100=100, CAL50=50, TEST100=100, **{f"STREAM{i:02}": 5 for i in range(1, 11)}
    )
    require(Counter(q["online_role"] for q in questions) == online_counts, "online_partition_drift")
    for i, question in enumerate(questions):
        siblings = expected[3 * i : 3 * i + 3]
        require(
            question["order"] == i
            and question["shard"] == i // 100
            and len({r["sibling"] for r in siblings}) == 3
            and all(
                r["qid"] == question["source_id"]
                and r["order"] == i
                and r["question"] == question["prompt"]
                and all(r[k] == question[k] for k in ["static_role", "online_role", "task_type"])
                for r in siblings
            ),
            "question_identity_drift",
        )
        require(
            (question["static_role"] == question["online_role"])
            if question["static_role"] != "TRAIN150"
            else question["online_role"] == "TRAIN100"
            or question["online_role"].startswith("STREAM"),
            "shared_partitions_drift",
        )
    rows: list[Json] = []
    recomputed: list[Json] = []
    for index, shard in enumerate(work["shards"]):
        progress(f"shard_{index}_before")
        original = expected[index * 300 : (index + 1) * 300]
        features = shard["features"]["rows"]
        require(shard["work"]["roster"] == original and len(features) == 300, "shard_roster_drift")
        require(
            shard["work"]["raw_qids"]
            == [q["source_id"] for q in questions[index * 100 : index * 100 + 10]],
            "designated_qids_drift",
        )
        manifest = shard["raw_vectors"]["rows"]
        require(
            len(manifest) == 30
            and [r["unit_id"] for r in manifest] == [r["unit_id"] for r in original[:30]],
            "designated_vectors_drift",
        )
        for number, (row, identity) in enumerate(zip(features, original, strict=True)):
            blind(row)
            require(
                all(row[k] == identity[k] for k in META) and row["status"] == "completed",
                "answer_identity_drift",
            )
            tokens = row["prepared"]["answer_tokens"]
            prefix = row["prepared"]["prefix_length"]
            inputs = row["prepared"]["input_tokens"]
            require(
                len(tokens) == row["token_count"] == identity["answer_tokens"] > 0
                and prefix >= 1
                and len(inputs) + 1 == identity["total_tokens"] <= 1024
                and prefix + len(tokens) == identity["total_tokens"]
                and inputs[prefix:] == tokens[:-1],
                "token_alignment_drift",
            )
            require(
                len(row["features"]) == 7 and np.isfinite(row["features"]).all(),
                "nonfinite_features",
            )
            view = {k: row[k] for k in META}
            view.update(
                features=row["features"],
                token_count=row["token_count"],
                logits_sha256=row["logits_sha256"],
            )
            view.update(
                {
                    k + "_sha256": "sha256:" + hashlib.sha256(identity[k].encode()).hexdigest()
                    for k in ["question", "answer_text"]
                }
            )
            rows.append(view)
            if number < 30:
                progress(f"shard_{index}_raw_answer_{number}_before")
                item = manifest[number]
                require(
                    item["qid"] == row["qid"] and item["vector"] == row["raw_vector_reference"],
                    "raw_manifest_drift",
                )
                value = reduce(read(item["vector"]), tokens, prefix)
                difference = float(np.max(np.abs(np.asarray(value["features"]) - row["features"])))
                require(
                    difference <= 1e-6 and value["logits_sha256"] == row["logits_sha256"],
                    "raw_recompute_drift",
                )
                recomputed.append(
                    dict(
                        unit_id=row["unit_id"],
                        qid=row["qid"],
                        shard=index,
                        vector=item["vector"],
                        max_abs_diff=difference,
                        recomputed_features=value["features"],
                    )
                )
                progress(f"shard_{index}_raw_answer_{number}_after")
        progress(f"shard_{index}_after")
    require(len(rows) == 900 and len(recomputed) == 90, "incomplete_admission")
    online = fit_view(rows, "online")
    online["stream_roster"] = [
        [q["source_id"] for q in questions if q["online_role"] == f"STREAM{i:02}"]
        for i in range(1, 11)
    ]
    return dict(
        rows=rows,
        recompute_rows=recomputed,
        static=fit_view(rows, "static"),
        online=online,
        max_abs_recompute_diff=max(r["max_abs_diff"] for r in recomputed),
    )


def importers() -> list[str]:
    """Include every existing consumer test and require the new module to have none."""
    return sorted(
        str(p.relative_to(ROOT))
        for base in ["python", "scripts", "tests"]
        for p in (ROOT / base).rglob("*.py")
        if str(p.relative_to(ROOT)) not in [*OWNED, TEST]
        and any(Path(f).stem in p.read_text(errors="replace") for f in OWNED)
    )


def qualify(raw: Path) -> tuple[list[Json], Json]:
    """Measure only owned production statements; absent work cannot earn readiness."""
    raw.mkdir(parents=True, exist_ok=True)
    existing = importers()
    tests = sorted({TEST, *(p for p in existing if p.startswith("tests/"))})
    py = str(ROOT / ".venv/bin/python")
    commands = [
        (
            "owned_tests",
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
        ("spec_coverage", [py, "scripts/check_spec_coverage.py", *tests]),
    ]
    checks = [command(name, argv, raw / "logs", 300) for name, argv in commands]
    checks.append(dict(name="zero_preexisting_importers", passed=not existing, observed=existing))
    cov = Coverage(data_file=str(raw / "coverage"), config_file=False)
    cov.load()
    files: list[Json] = []
    for path in OWNED:
        _, statements, excluded, missing, _ = cov.analysis2(str(ROOT / path))
        files.append(
            dict(path=path, statements=len(statements), missing=missing, excluded=excluded)
        )
    total = sum(f["statements"] for f in files)
    missing_total = sum(len(f["missing"]) for f in files)
    coverage = dict(
        percent_covered=100.0 * (total - missing_total) / total if total else 0.0,
        excluded=sum(len(f["excluded"]) for f in files),
        per_file=files,
    )
    checks.append(
        dict(
            name="owned_statement_coverage",
            passed=bool(total) and missing_total == 0 and coverage["excluded"] == 0,
            observed=coverage,
        )
    )
    return checks, coverage


def health_run(raw: Path) -> Json:
    """Run historical health once with a safety deadline, retaining all observed failures."""
    receipt = command(
        "health_run", [str(ROOT / ".venv/bin/pytest"), "tests/python", "-q"], raw, 180
    )
    failures = [
        line
        for key in ["stdout", "stderr"]
        for line in Path(receipt[key]["path"]).read_text(errors="replace").splitlines()
        if re.search(r"FAILED|ERROR|^E ", line)
    ]
    return dict(
        ran=[receipt],
        passed=["health_run"] if receipt["passed"] else [],
        failed=[] if receipt["passed"] else ["health_run"],
        timeouts=["health_run"] if receipt["timed_out"] else [],
        wall_time_s=receipt["wall_time_s"],
        failure_details=failures,
        affects_gate=False,
    )


def ready(data: Json, checks: list[Json], coverage: Json) -> int:
    """No historical health or wall-clock value participates in this reduction."""
    return int(
        len(data.get("rows", [])) == 900
        and len(data.get("recompute_rows", [])) == 90
        and data.get("max_abs_recompute_diff", float("inf")) <= 1e-6
        and set(REQUIRED) <= {c["name"] for c in checks}
        and all(c["passed"] for c in checks)
        and coverage.get("percent_covered") == 100.0
        and coverage.get("excluded") == 0
    )


def build(
    work: Json,
    data: Json,
    checks: list[Json],
    coverage: Json,
    health: Json,
    raw: Path,
    date: str,
    duration: float,
    phases: Json,
    started: int,
) -> Json:
    """Keep bulky public evidence in hashed sidecars and report only current-process work."""
    references = {}
    for key in ["static", "online", "recompute_rows"]:
        path = raw / (key + ".json")
        atomic_json(path, dict(data=data.get(key, {})))
        references[key] = ref(path)
    atomic_json(raw / "work.json", work)
    score = ready(data, checks, coverage)
    verdict = "positive" if score else "null"
    rows = data.get("rows", [])
    qids = list(dict.fromkeys(r["qid"] for r in rows))
    receipt = build_current_work_receipt(
        run_id=raw.name,
        owner_pid=os.getpid(),
        events=[],
        inference_substrate="cpu_deterministic_admission_v824",
        inference_substrate_details=dict(
            operation="archived_raw_logit_reduction_and_public_role_admission", generated_tokens=0
        ),
        inference_substrate_class="no_model_load",
        execution_venue="host",
        started_monotonic_ns=started,
        ended_monotonic_ns=time.monotonic_ns(),
    )
    telemetry = [s["artifact"]["consensus_telemetry"] for s in work.get("shards", [])]
    return dict(
        experiment_id=9754,
        milestone="2026.12.824",
        task_id="exp9754-ragtruth-admission",
        run_date=date,
        duration_s=duration,
        phase_timings_s=phases,
        phase_timing_basis="monotonic elapsed seconds from invocation start",
        task_classification="synthesis_only",
        random_seed=8249754,
        MODEL_SPECS=[],
        inference_substrate="cpu_deterministic_admission_v824",
        inference_substrate_class="no_model_load",
        generated_tokens=0,
        verifier_is_oracle=False,
        gate_policy=POLICY,
        health_run=health,
        honest_verdict="complete_" + verdict + "_v824_ragtruth_admission",
        verdict_class=verdict,
        admission_ready_score=score,
        admitted_question_count=len(qids),
        admitted_response_count=len(rows),
        task_type_counts=dict(
            Counter(q["task_type"] for q in work.get("public", {}).get("questions", []))
        ),
        independent_cohort_verified=work.get("independent_cohort_verified", False),
        max_abs_recompute_diff=data.get("max_abs_recompute_diff"),
        designated_raw_answer_count=len(data.get("recompute_rows", [])),
        static_features_reference=references["static"],
        online_features_reference=references["online"],
        recompute_reference=references["recompute_rows"],
        work_reference=ref(raw / "work.json"),
        source_references=work.get("source_references", []),
        code_references=[ref(ROOT / p) for p in [*OWNED, TEST, SPEC]],
        qualified_runtime_config_pad1024=work.get("config"),
        consensus_summary=dict(
            scope="cited_upstream_only",
            shards=telemetry,
            total_raw_forwards=sum(t["total_raw_forwards"] for t in telemetry),
            single_pass_glitches_caught=sum(t["single_pass_glitches_caught"] for t in telemetry),
        ),
        rows=[
            dict(
                qid=q,
                group_id=q,
                admitted_answers=3,
                numerator=3,
                denominator=3,
                absolute_metric=1.0,
            )
            for q in qids
        ],
        per_unit_rows=rows,
        gate_check_summary=checks,
        owned_statement_coverage=coverage,
        current_work_receipts=[receipt],
        label_access_count=0,
        methodology="Deterministic admission of authenticated public evidence and 90 complete raw answer matrices. Exact Exp9126 seven-feature reductions; separate training-only static and online fits. No evaluator labels, model loading, generation or efficacy claim.",
    )


def publish(path: Path, value: Json) -> None:
    """Seal all fields and replace the destination only after complete bytes reach disk."""
    value["reproducibility_checksum"] = canonical_hash(
        {k: v for k, v in value.items() if k != "reproducibility_checksum"}
    )
    require(len(json.dumps(value, allow_nan=False).encode()) < 10_000_000, "primary exceeds 10 MB")
    atomic_json(path, value)


def replay(path: Path) -> Json:
    """Cold-reduce sealed inputs again and reject rehashed view or readiness tampering."""
    try:
        value = json.loads(path.read_bytes())
        checksum = value.pop("reproducibility_checksum")
        require(checksum == canonical_hash(value), "artifact_checksum_drift")
        for reference in [*value["source_references"], *value["code_references"]]:
            require(
                sha256_file(Path(reference["path"])) == reference["sha256"], "source_or_code_drift"
            )
        data = admit(read(value["work_reference"]))
        for key, field in [
            ("static", "static_features_reference"),
            ("online", "online_features_reference"),
            ("recompute_rows", "recompute_reference"),
        ]:
            require(read(value[field])["data"] == data[key], "view_or_recompute_drift")
        score = ready(data, value["gate_check_summary"], value["owned_statement_coverage"])
        require(
            value["admission_ready_score"] == score
            and value["verdict_class"] == ("positive" if score else "null")
            and value["per_unit_rows"] == data["rows"]
            and value["admitted_question_count"] == 300
            and value["admitted_response_count"] == 900,
            "readiness_reduction_drift",
        )
        return dict(passed=True)
    except (OSError, ValueError, KeyError, TypeError) as error:
        return dict(passed=False, error=str(error))


def heartbeat(stop: threading.Event, began: float) -> None:
    """Report progress even while hashing or a child process owns the main thread."""
    while not stop.wait(60):
        progress("heartbeat elapsed_s=" + str(round(time.monotonic() - began)))


def main(argv: list[str] | None = None) -> int:
    """Qualify current code, measure bounded historical health, then publish atomically."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--date", default="20261203")
    parser.add_argument("--raw", type=Path)
    parser.add_argument("--output", type=Path, default=ROOT / "results" / (NAME + ".json"))
    parser.add_argument("--verify", type=Path)
    args = parser.parse_args(argv)
    if args.verify:
        outcome = replay(args.verify)
        print(json.dumps(outcome), flush=True)
        return int(not outcome["passed"])
    if args.date != "20261203":
        parser.error("date must be 20261203")
    began, started = time.monotonic(), time.monotonic_ns()
    stop = threading.Event()
    thread = threading.Thread(target=heartbeat, args=(stop, began), daemon=True)
    thread.start()
    raw = args.raw or args.output.parent / "raw" / NAME / str(time.time_ns())
    work: Json = {}
    data: Json = {}
    error = None
    try:
        progress("authentication_before")
        try:
            work = source(ROOT)
            phases = {"01_authentication_complete": time.monotonic() - began}
            progress("authentication_after admission_before")
            data = admit(work)
        except (OSError, ValueError, KeyError, TypeError) as failure:
            error = str(failure)
            phases = {"01_authentication_or_admission_failed": time.monotonic() - began}
            progress("admission_failed " + error)
        phases["02_admission_complete"] = time.monotonic() - began
        progress("admission_after owned_gates_before")
        checks, coverage = qualify(raw / "checks")
        phases["03_owned_gates_complete"] = time.monotonic() - began
        candidate = raw / "candidate.json"
        value = build(
            work,
            data,
            checks,
            coverage,
            dict(affects_gate=False),
            raw,
            args.date,
            time.monotonic() - began,
            phases,
            started,
        )
        publish(candidate, value)
        py = str(ROOT / ".venv/bin/python")
        for name, command_args in [
            ("cold_replay", [CLI, "--verify", str(candidate)]),
            ("adversarial", ["scripts/adversarial_verify.py", str(candidate), "--json"]),
            ("row_lint", ["scripts/verdict_row_consistency_lint.py", "--strict", str(candidate)]),
        ]:
            checks.append(command(name, [py, *command_args], raw / "qa", 600))
        phases["04_artifact_gates_complete"] = time.monotonic() - began
        progress("owned_gates_after health_run_before")
        health = health_run(raw / "health")
        phases["05_health_run_complete"] = time.monotonic() - began
        progress("health_run_after publication_before")
        phases["06_publication_started"] = time.monotonic() - began
        value = build(
            work,
            data,
            checks,
            coverage,
            health,
            raw,
            args.date,
            time.monotonic() - began,
            phases,
            started,
        )
        value["admission_error"] = error
        publish(args.output, value)
        progress("publication_after " + value["honest_verdict"])
        return int(not value["admission_ready_score"])
    finally:
        stop.set()
        thread.join()
