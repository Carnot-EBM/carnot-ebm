"""REQ-REPORT-9788: admit public feature evidence before any training or label access.

Raw response tensors establish feature custody, not predictive performance. Only
explicit public references are followed, so evaluator annotations stay unopened.
"""

from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
import os
from pathlib import Path
import platform
import re
import sys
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
from carnot.reporting.pad512_runtime_runner_9774 import command
from carnot.testing.code_importers import code_importers

Json = dict[str, Any]
ROOT = Path(__file__).resolve().parents[3]
NAME = "experiment_9788_v827_halueval_admission"
CLI = f"scripts/experiments/{NAME}.py"
TEST = "tests/python/test_halueval_admission_9788.py"
OWNED = ["python/carnot/reporting/halueval_admission_9788.py", CLI]
POLICY = "current_milestone_only_v1"
RUNG = "gpu1_fa_fp32_nographs_nb512"
PUBLIC_PIN = "sha256:ec46a1e32787d9c4c35fd0218159ec831aeb929a4c385e5889a3eb596e78d7f1"
PINS = {
    "results/experiment_9774_v826_pad512_runtime_determinism.json": "sha256:d25229b4ebebdb83998ef2aedbed2b5f46595c02ef49b69e629310792e8912d7",
    "results/experiment_9763_v825_halueval_general_cohort_authority.json": "sha256:73010f146c68a226ad63a199a4f3bf627fde7ad975b9b58f827439e7f3bd93da",
    "results/experiment_9786_v827_halueval_logits_a.json": "sha256:afe1f667f6460874b7b95d6f502a937aedc35c22f1f4285753ed2e7bfe7d3997",
    "results/experiment_9777_v826_halueval_logits_b.json": "sha256:df74f867ba2b779cd129f493bbb40457566ad7c0b0d218ff7603c0a8f627fc33",
    "results/experiment_9778_v826_halueval_logits_c.json": "sha256:93536446ae3f678a0d58eff48bb9241607c08e3abe7183161b1fd940c8e76fc4",
}
NAMES = dict(
    localized_contrastive_energy=[
        "log1p_answer_length",
        "mean_M",
        "p90_M",
        "p95_M",
        "max_M",
        "std_M",
        "contrast_p95_minus_median_M",
        "mean_abs_D",
        "p95_abs_D",
        "max_pos_D",
        "signed_mean_D",
        "mean_E_tok",
        "p95_E_tok",
        "mean_delta_M_ctx",
        "p95_delta_M_ctx",
        "mean_delta_E_tok_ctx",
    ],
    probability_length_rich=[
        "log1p_answer_length",
        "mean_nll",
        "p90_nll",
        "p95_nll",
        "max_nll",
        "std_nll",
        "mean_entropy",
        "p90_entropy",
        "p95_entropy",
        "max_entropy",
        "std_entropy",
        "mean_delta_nll_ctx",
        "p95_delta_nll_ctx",
        "mean_delta_ent_ctx",
    ],
    raw_energy=[
        "log1p_answer_length",
        "mean_marginal_energy",
        "mean_absolute_spill",
        "no_adjacent_pair",
    ],
)
REQUIRED = [
    "owned_pytest",
    "zero_importers",
    "ruff",
    "format",
    "mypy",
    "spec",
    "owned_statement_coverage",
    "cold_replay",
    "adversarial",
    "row_lint",
]


def progress(phase: str) -> None:
    """Flush boundaries and heartbeats so expensive hashing cannot appear stalled."""
    print("[exp9788] " + phase, flush=True)


def require(condition: Any, reason: str) -> None:
    if not condition:
        raise ValueError(reason)


def ref(path: Path) -> Json:
    return dict(path=str(path.resolve()), sha256=sha256_file(path))


def read(reference: Json) -> Any:
    """Reject annotation paths before hashing; hashing also counts as file access."""
    path = Path(reference["path"])
    require("label" not in str(path.resolve()).lower(), "label_file_access_forbidden")
    require(sha256_file(path) == reference["sha256"], "evidence_hash_drift:" + str(path))
    return (
        np.load(path, mmap_mode="r", allow_pickle=False)
        if path.suffix == ".npy"
        else json.loads(path.read_bytes())
    )


def blind(node: Any) -> None:
    """Do not allow annotations to hide inside nested public feature metadata."""
    if isinstance(node, dict):
        require(
            not any(re.search(r"label|annotat|hallucinat", str(k), re.I) for k in node),
            "annotation_in_public_evidence",
        )
        for value in node.values():
            blind(value)
    elif isinstance(node, list):
        for value in node:
            blind(value)


def tensor_hash(z: Any) -> str:
    return "sha256:" + hashlib.sha256(np.ascontiguousarray(z).tobytes()).hexdigest()


def source(root: Path) -> Json:
    """Authenticate the fixed authority chain without traversing evaluator references."""
    references = [dict(path=str(root / p), sha256=h) for p, h in PINS.items()]
    runtime, authority, *artifacts = [read(r) for r in references]
    config = runtime["qualified_runtime_config_pad512"]
    require(
        config.get("rung_id") == RUNG
        and config.get("pad_length") == 512
        and config.get("cuda_device_index") == 1
        and config.get("execution_mode") == "single_pass"
        and config.get("reset_method") == "memory_clear"
        and config.get("generated_tokens") == 0
        and config.get("llama_kwargs", {}).get("flash_attn") is True
        and config["llama_kwargs"].get("n_batch") == config["llama_kwargs"].get("n_ubatch") == 512
        and config.get("env_vars")
        == dict(
            CUDA_VISIBLE_DEVICES="1",
            GGML_CUDA_DISABLE_GRAPHS="1",
            GGML_CUDA_FORCE_CUBLAS_COMPUTE_32F="1",
            CUBLAS_WORKSPACE_CONFIG=":4096:8",
        ),
        "unqualified_runtime",
    )
    seal = read(authority["seal_reference"])
    public_ref = authority["public_roster_reference"]
    require(
        public_ref["sha256"] == PUBLIC_PIN and seal["public_roster_reference"] == public_ref,
        "public_seal_drift",
    )
    public = read(public_ref)
    references.extend([authority["seal_reference"], public_ref])
    protocol = authority["preregistered_protocol"]
    require(all(protocol[k] == NAMES[k] for k in NAMES if k != "raw_energy"), "feature_names_drift")
    shards = []
    for artifact in artifacts:
        require(
            artifact["qualified_runtime_config_pad512"] == config
            and artifact["selected_rung_id"] == RUNG
            and artifact["label_access_count"] == 0
            and artifact["generated_tokens"] == 0
            and artifact["execution_mode"] == "single_pass",
            "shard_runtime_or_isolation_drift",
        )
        shard = {}
        for key, field in [
            ("work", "work_reference"),
            ("features", "shard_feature_table_reference"),
            ("raw", "raw_pair_manifest_reference"),
            ("runtime", "runtime_reference"),
        ]:
            shard[key] = read(artifact[field])
            references.append(artifact[field])
        work = shard["work"]
        require(
            work["binding"]
            == canonical_hash({k: v for k, v in work.items() if k != "binding"})
            == shard["features"]["binding"],
            "work_binding_drift",
        )
        require(
            work["config"] == config
            and work["protocol"] == protocol
            and shard["features"]["feature_names"] == NAMES
            and shard["features"]["rows"] == shard["runtime"]["rows"]
            and shard["raw"]["rows"] == shard["runtime"]["raw_pairs"]
            and shard["runtime"]["error"] is None,
            "sidecar_binding_drift",
        )
        shards.append(shard)
    return dict(
        root=str(root), public=public, shards=shards, config=config, source_references=references
    )


def statistics(z: Any, tokens: list[int]) -> tuple[Any, Any, Any, Any]:
    """Match the frozen stable log-sum-exp arithmetic before any reduction."""
    z = np.asarray(z, dtype=np.float64)
    centered = z - z.max(axis=1, keepdims=True)
    logp = centered - np.log(np.exp(centered).sum(axis=1, keepdims=True))
    lse = z.max(axis=1) + np.log(np.exp(centered).sum(axis=1))
    energy = -z[np.arange(len(tokens)), tokens]
    return -lse, lse + energy, -np.sum(np.exp(logp) * logp, axis=1), energy


def features(c: Any, u: Any, tokens: list[int]) -> Json:
    """Compute conditional minus unconditional context and next-position spill in float64."""
    require(
        c.ndim == 2
        and c.shape == u.shape
        and c.shape[0] == len(tokens)
        and tokens
        and min(tokens) >= 0
        and max(tokens) < c.shape[1]
        and np.isfinite(c).all()
        and np.isfinite(u).all(),
        "raw_shape_or_nonfinite",
    )
    m, n, h, e = statistics(c, tokens)
    um, un, uh, ue = statistics(u, tokens)
    spill = e[:-1] - m[1:] if len(tokens) > 1 else np.array([0.0])

    def q(a: Any, p: float) -> float:
        return float(np.quantile(a, p, method="linear"))

    length = float(np.log1p(len(tokens)))
    vectors = dict(
        localized_contrastive_energy=[
            length,
            m.mean(),
            q(m, 0.9),
            q(m, 0.95),
            m.max(),
            m.std(),
            q(m, 0.95) - q(m, 0.5),
            abs(spill).mean(),
            q(abs(spill), 0.95),
            max(0.0, spill.max()),
            spill.mean(),
            e.mean(),
            q(e, 0.95),
            (m - um).mean(),
            q(m - um, 0.95),
            (e - ue).mean(),
        ],
        probability_length_rich=[
            length,
            n.mean(),
            q(n, 0.9),
            q(n, 0.95),
            n.max(),
            n.std(),
            h.mean(),
            q(h, 0.9),
            q(h, 0.95),
            h.max(),
            h.std(),
            (n - un).mean(),
            q(n - un, 0.95),
            (h - uh).mean(),
        ],
        raw_energy=[length, m.mean(), abs(spill).mean(), float(len(tokens) == 1)],
    )
    return {k: [float(v) for v in a] for k, a in vectors.items()}


def admit(work: Json) -> Json:
    """Reconcile all sealed identities before cold-reducing the ninety archived pairs."""
    public = work["public"]["rows"]
    blind(public)
    require(
        len(public) == 900
        and len({r["item_id"] for r in public}) == 900
        and [r["selection_order"] for r in public] == list(range(900)),
        "population_drift",
    )
    require(
        Counter(r["static_role"] for r in public) == dict(TRAIN450=450, CAL150=150, TEST300=300)
        and all(
            r["online_role"]
            == ("STREAM450" if r["static_role"] == "TRAIN450" else r["static_role"])
            for r in public
        ),
        "role_drift",
    )
    stream = sorted(
        (r for r in public if r["online_role"] == "STREAM450"),
        key=lambda r: (r["answer_tokens"], r["selection_order"]),
    )
    require(
        [r["stream_order"] for r in stream] == list(range(450))
        and all(r["stream_block"] == i // 30 for i, r in enumerate(stream)),
        "stream_order_drift",
    )
    rows: list[Json] = []
    recomputed: list[Json] = []
    for index, shard in enumerate(work["shards"]):
        progress(f"shard_{index}_before")
        expected = public[index * 300 : (index + 1) * 300]
        table, raw = shard["features"]["rows"], shard["raw"]["rows"]
        require(
            shard["work"]["roster"] == expected
            and len(table) == 300
            and len(raw) == 30
            and [r["selection_order"] for r in raw] == list(range(0, 300, 10)),
            "shard_or_designated_pair_drift",
        )
        for j, (row, identity) in enumerate(zip(table, expected, strict=True)):
            blind(row)
            tokens = row["token_ids"]
            a, b = identity["answer_start_token_idx"], identity["answer_start_token_idx_uncond"]
            require(
                row["item_id"] == identity["item_id"]
                and row["selection_order"] == j
                and row["source_selection_order"] == identity["selection_order"]
                and row["status"] == "completed"
                and identity["shard"] == "abc"[index]
                and 0 < a < len(identity["tokens_cond"]) <= 512
                and 0 < b < len(identity["tokens_uncond"]) <= 512
                and len(identity["tokens_cond"]) == identity["total_tokens_cond"]
                and len(identity["tokens_uncond"]) == identity["total_tokens_uncond"]
                and identity["tokens_cond"][a:] == identity["tokens_uncond"][b:] == tokens
                and len(tokens) == identity["answer_tokens"],
                "identity_or_token_drift",
            )
            require(
                set(row["features"]) == set(NAMES)
                and all(
                    np.asarray(row["features"][k]).shape == (len(names),)
                    and np.isfinite(row["features"][k]).all()
                    for k, names in NAMES.items()
                ),
                "nonfinite_or_malformed_features",
            )
            view = {
                k: identity[k]
                for k in [
                    "item_id",
                    "selection_order",
                    "static_role",
                    "online_role",
                    "stream_order",
                    "stream_block",
                    "answer_tokens",
                ]
            }
            rows.append(dict(view, features=row["features"]))
            if j % 10 == 0:
                pair = raw[j // 10]
                require(pair["item_id"] == row["item_id"], "raw_identity_drift")
                c, u = [read(pair[k]) for k in ["conditional", "unconditional"]]
                require(c.dtype == u.dtype == np.dtype("float32"), "raw_dtype_drift")
                require(
                    tensor_hash(c) == row["conditional_sha256"]
                    and tensor_hash(u) == row["unconditional_sha256"],
                    "raw_tensor_hash_drift",
                )
                actual = features(c, u, tokens)
                diff = {
                    k: float(np.max(np.abs(np.asarray(actual[k]) - row["features"][k])))
                    for k in NAMES
                }
                maximum = max(diff.values())
                require(maximum <= 1e-12, "raw_recompute_drift")
                recomputed.append(
                    dict(
                        item_id=row["item_id"],
                        selection_order=identity["selection_order"],
                        shard="abc"[index],
                        max_abs_recompute_diff=maximum,
                        feature_diffs=diff,
                        conditional=pair["conditional"],
                        unconditional=pair["unconditional"],
                        status="completed",
                    )
                )
                if len(recomputed) % 10 == 0:
                    progress(f"raw_pairs_complete={len(recomputed)}/90")
        progress(f"shard_{index}_after")
    require(len(rows) == 900 and len(recomputed) == 90, "incomplete_admission")
    ordered = sorted(
        (r for r in rows if r["online_role"] == "STREAM450"), key=lambda r: r["stream_order"]
    )
    return dict(
        rows=rows,
        recompute_rows=recomputed,
        max_abs_recompute_diff=max(r["max_abs_recompute_diff"] for r in recomputed),
        static=dict(
            feature_names=NAMES,
            splits={
                role: [r for r in rows if r["static_role"] == role]
                for role in ["TRAIN450", "CAL150", "TEST300"]
            },
        ),
        online=dict(
            feature_names=NAMES,
            blocks=[ordered[i : i + 30] for i in range(0, 450, 30)],
            test=[r for r in rows if r["static_role"] == "TEST300"],
        ),
    )


def qualify(raw: Path) -> tuple[list[Json], Json]:
    """Use AST consumers and zero-exclusion coverage to bound the milestone gate."""
    raw.mkdir(parents=True, exist_ok=True)
    consumers = code_importers(ROOT, OWNED, TEST)
    tests = sorted({TEST, *(p for p in consumers if p.startswith("tests/"))})
    py = str(ROOT / ".venv/bin/python")
    commands = [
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
    checks = [command(name, argv, raw / "logs", 300) for name, argv in commands]
    checks.append(dict(name="zero_importers", passed=not consumers, observed=consumers))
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
        percent_covered=100 * (total - missing_total) / total if total else 0.0,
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
    """Bound the repository run to120 seconds; retain failures without changing readiness."""
    receipt = command(
        "repository_health", [str(ROOT / ".venv/bin/pytest"), "tests/python", "-q"], raw, 120
    )
    failures = [
        line
        for key in ["stdout_reference", "stderr_reference"]
        for line in Path(receipt[key]["path"]).read_text(errors="replace").splitlines()
        if re.search(r"FAILED|ERROR|^E ", line)
    ]
    return dict(
        ran=[receipt],
        passed=["repository_health"] if receipt["passed"] else [],
        failed=[] if receipt["passed"] else ["repository_health"],
        timeouts=["repository_health"] if receipt["timed_out"] else [],
        failure_details=failures,
        wall_time_s=receipt["wall_time_s"],
        affects_gate=False,
    )


def ready(data: Json, checks: list[Json], coverage: Json) -> int:
    """Readiness depends on actual owned checks and evidence, never health or duration."""
    return int(
        len(data.get("rows", [])) == 900
        and len(data.get("recompute_rows", [])) == 90
        and data.get("max_abs_recompute_diff", float("inf")) <= 1e-12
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
    """Publish feature-only sidecars and attribute only this process's CPU work."""
    references = {}
    for key in ["static", "online"]:
        path = raw / (key + ".json")
        atomic_json(path, data[key])
        references[key] = ref(path)
    atomic_json(raw / "work.json", work)
    score = ready(data, checks, coverage)
    verdict = "positive" if score else "null"
    receipt = build_current_work_receipt(
        run_id=raw.name,
        owner_pid=os.getpid(),
        events=[],
        inference_substrate="cpu_halueval_admission_v827",
        inference_substrate_details=dict(
            operation="authenticated_archived_tensor_reduction", generated_tokens=0
        ),
        inference_substrate_class="no_model_load",
        execution_venue="host",
        started_monotonic_ns=started,
        ended_monotonic_ns=time.monotonic_ns(),
    )
    return dict(
        experiment_id=9788,
        milestone="2026.12.827",
        task_id="exp9788-halueval-admission",
        run_date=date,
        duration_s=duration,
        phase_timings_s=phases,
        phase_timing_basis="cumulative monotonic elapsed seconds from invocation start",
        runner_identity=dict(
            cli=CLI, executable=sys.executable, pid=os.getpid(), host=platform.node()
        ),
        task_classification="synthesis_only",
        random_seed=9763,
        MODEL_SPECS=[],
        target_model="not_applicable_no_model_load",
        inference_substrate="cpu_halueval_admission_v827",
        inference_substrate_class="no_model_load",
        requested_inference_substrate_class="no_model_load",
        generated_tokens=0,
        verifier_is_oracle=False,
        gate_policy=POLICY,
        health_run=health,
        honest_verdict="complete_" + verdict + "_v827_halueval_admission",
        verdict_class=verdict,
        admission_ready_score=score,
        admitted_question_count=len(data["rows"]),
        admitted_response_count=len(data["rows"]),
        designated_raw_pair_count=len(data["recompute_rows"]),
        max_abs_recompute_diff=data["max_abs_recompute_diff"],
        label_access_count=0,
        static_feature_view_reference=references["static"],
        online_stream_view_reference=references["online"],
        rows=data["recompute_rows"],
        per_unit_rows=data["recompute_rows"],
        owned_statement_coverage=coverage,
        gate_check_summary=checks,
        preconditions_checked=dict(
            public_seal_authenticated=True,
            uniform_exp9774_runtime=True,
            exact_900_item_coverage=True,
            evaluator_labels_unopened=True,
            training_started=False,
            source_references=work["source_references"],
        ),
        source_references=work["source_references"],
        work_reference=ref(raw / "work.json"),
        code_references=[ref(ROOT / p) for p in [*OWNED, TEST]],
        qualified_runtime_config_pad512=work["config"],
        sample_size_budget=dict(
            planned_items=900,
            planned_raw_pairs=90,
            training_steps=0,
            model_loads=0,
            health_safety_timeout_s=120,
        ),
        current_work_receipts=[receipt],
        methodology="Deterministic synthesis of authenticated public HaluEval/general evidence. "
        "All90 archived conditional/unconditional float32 NPY pairs reduced in float64 with "
        "Exp9763 formulas before training or label inspection. Sealed static and length-ordered "
        "online feature views only; no predictive efficacy claim.",
    )


def publish(path: Path, value: Json) -> None:
    """Seal the complete artifact before replacing its destination atomically."""
    value["reproducibility_checksum"] = canonical_hash(
        {k: v for k, v in value.items() if k != "reproducibility_checksum"}
    )
    require(len(json.dumps(value, allow_nan=False).encode()) < 10_000_000, "primary_exceeds_10MB")
    atomic_json(path, value)
    require(path.stat().st_size < 10_000_000, "primary_exceeds_10MB")


def replay(path: Path) -> Json:
    """Cold-reduce authenticated sources and compare claims, even after attacker rehashing."""
    try:
        value = json.loads(path.read_bytes())
        checksum = value.pop("reproducibility_checksum")
        require(checksum == canonical_hash(value), "artifact_checksum_drift")
        for reference in [*value["source_references"], *value["code_references"]]:
            require(
                sha256_file(Path(reference["path"])) == reference["sha256"], "source_or_code_drift"
            )
        work = read(value["work_reference"])
        require(work == source(Path(work["root"])), "work_source_drift")
        data = admit(work)
        for key, field in [
            ("static", "static_feature_view_reference"),
            ("online", "online_stream_view_reference"),
        ]:
            require(read(value[field]) == data[key], "view_drift")
        score = ready(data, value["gate_check_summary"], value["owned_statement_coverage"])
        require(
            value["admission_ready_score"] == score
            and value["verdict_class"] == ("positive" if score else "null")
            and value["honest_verdict"]
            == "complete_" + value["verdict_class"] + "_v827_halueval_admission"
            and value["gate_policy"] == POLICY
            and value["label_access_count"] == 0
            and value["admitted_question_count"] == value["admitted_response_count"] == 900
            and value["designated_raw_pair_count"] == 90
            and value["max_abs_recompute_diff"] == data["max_abs_recompute_diff"]
            and value["rows"] == value["per_unit_rows"] == data["recompute_rows"],
            "aggregate_drift",
        )
        return dict(passed=True)
    except (OSError, ValueError, KeyError, TypeError) as error:
        return dict(passed=False, error=str(error))


def heartbeat(stop: threading.Event, began: float) -> None:
    while not stop.wait(60):
        progress("heartbeat elapsed_s=" + str(round(time.monotonic() - began)))


def main(argv: list[str] | None = None) -> int:
    """Run owned gates before the bounded historical health run and atomic publication."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--date", default="20261204")
    parser.add_argument("--output", type=Path, default=ROOT / "results" / (NAME + ".json"))
    parser.add_argument("--raw", type=Path)
    parser.add_argument("--verify", type=Path)
    args = parser.parse_args(argv)
    began, started = time.monotonic(), time.monotonic_ns()
    stop = threading.Event()
    thread = threading.Thread(target=heartbeat, args=(stop, began), daemon=True)
    thread.start()
    try:
        if args.verify:
            outcome = replay(args.verify)
            print(json.dumps(outcome), flush=True)
            return int(not outcome["passed"])
        if args.date != "20261204":
            parser.error("date must be 20261204")
        raw = args.raw or args.output.parent / "raw" / NAME / str(time.time_ns())
        progress("authentication_before")
        work = source(ROOT)
        phases = dict(authentication_complete=time.monotonic() - began)
        progress("authentication_after admission_before")
        data = admit(work)
        phases["admission_complete"] = time.monotonic() - began
        progress("admission_after owned_gates_before")
        checks, coverage = qualify(raw / "checks")
        phases["owned_gates_complete"] = time.monotonic() - began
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
        for name, argv_ in [
            ("cold_replay", [str(ROOT / CLI), "--verify", str(candidate)]),
            ("adversarial", ["scripts/adversarial_verify.py", str(candidate), "--json"]),
            ("row_lint", ["scripts/verdict_row_consistency_lint.py", "--strict", str(candidate)]),
        ]:
            receipt = command(name, [py, *argv_], raw / "qa", 600)
            if name == "adversarial":
                report = json.loads(Path(receipt["stdout_reference"]["path"]).read_bytes())
                receipt["passed"] = (
                    bool(report["reports"])
                    and all(
                        row["loaded"]
                        and max(0, row["max_severity"]) == 0
                        and all(flag["severity"] == "info" for flag in row["flags"])
                        for row in report["reports"]
                    )
                    and not receipt["timed_out"]
                )
                receipt["verifier_report"] = report
                # The verifier uses -1 for no findings; zero is the clean severity ceiling.
                receipt["max_severity"] = max([0, *[r["max_severity"] for r in report["reports"]]])
            checks.append(receipt)
        phases["artifact_gates_complete"] = time.monotonic() - began
        progress("owned_gates_after health_run_before")
        health = health_run(raw / "health")
        phases["health_complete"] = time.monotonic() - began
        progress("health_run_after publication_before")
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
        publish(args.output, value)
        progress("publication_after " + value["honest_verdict"])
        return int(not value["admission_ready_score"])
    finally:
        stop.set()
        thread.join()
