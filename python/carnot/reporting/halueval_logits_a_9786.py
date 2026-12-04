"""REQ-REPORT-9786: collect retained public text without opening evaluator labels.

The authorities freeze the tokenizer, runtime and statistical definitions. Raw
answer slices make later recomputation possible without another model invocation.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import platform
import threading
import time
from typing import Any

from coverage import Coverage
import numpy as np

from carnot.gpu_lease_phase_journal import GpuLease
from carnot.reporting import pad512_runtime_9774 as d
from carnot.reporting.current_work_receipt import (
    atomic_json,
    build_current_work_receipt,
    canonical_hash,
    sha256_file,
    validate_current_work_receipt,
)
from carnot.reporting.pad512_runtime_runner_9774 import command
from carnot.reporting.pad512_runtime_worker_9774 import forward, telemetry
from carnot.testing.code_importers import code_importers

Json = dict[str, Any]
ROOT = Path(__file__).resolve().parents[3]
NAME = "experiment_9786_v827_halueval_logits_a"
TASK = "exp9786-halueval-logits-a"
CLI = f"scripts/experiments/{NAME}.py"
TEST = "tests/python/test_halueval_logits_a_9786.py"
OWNED = ["python/carnot/reporting/halueval_logits_a_9786.py", CLI]
ENV = d.ENV
POLICY = "current_milestone_only_v1"
PINS = {
    "results/experiment_9774_v826_pad512_runtime_determinism.json": "sha256:d25229b4ebebdb83998ef2aedbed2b5f46595c02ef49b69e629310792e8912d7",
    "results/experiment_9763_v825_halueval_general_cohort_authority.json": "sha256:73010f146c68a226ad63a199a4f3bf627fde7ad975b9b58f827439e7f3bd93da",
    "results/experiment_9785_v827_contract.json": "sha256:096a84ceb2ef29527ce6be57fdd2c0cf5b6d9b11c5b1ae1bddc9014068c1abd2",
    "results/experiment_9776_v826_halueval_logits_a.json": "sha256:4d23b4d6774147c748a066908faede90b361420fe776047be5f3d3de55c94ccf",
}
FEATURE_PIN = "sha256:c389ef8e61e90fa3ee05decde6f7c19334406cf48fbca5c091177283b006e177"
SHARD_PIN = "sha256:f2acbd5f92e89fd07ab54d711cca38d3d0680f586fb18f1eceb269780751aaef"
ENERGY = [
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
]
PROBABILITY = [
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
]
RAW = ["log1p_answer_length", "mean_marginal_energy", "mean_absolute_spill", "no_adjacent_pair"]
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
SPOTS = [0, 60, 120, 180, 240]


def progress(phase: str) -> None:
    """Flush native work boundaries so the operator can distinguish work from a stall."""
    print("[exp9786] " + phase, flush=True)


def ref(path: Path) -> Json:
    return dict(path=str(path.resolve()), sha256=sha256_file(path))


def read(reference: Json) -> Any:
    """Reject label paths before even hashing them; hashes would also count as access."""
    if "label" in Path(reference["path"]).name.lower():
        raise ValueError("label_file_access_forbidden")
    return d.authenticated(reference)


def validate_roster(rows: list[Json]) -> None:
    """Keep only the sealed300 public items, with identical response token suffixes."""

    def blind(node: Any) -> None:
        if isinstance(node, dict):
            if set(node) & {"label", "labels", "hallucination", "annotations", "is_hallucinated"}:
                raise ValueError("annotation_in_public_roster")
            for value in node.values():
                blind(value)
        elif isinstance(node, list):
            for value in node:
                blind(value)

    blind(rows)
    if (
        len(rows) != 300
        or len({r["item_id"] for r in rows}) != 300
        or [r["selection_order"] for r in rows] != list(range(300))
    ):
        raise ValueError("shard_identity_drift")
    for r in rows:
        a, b = r["answer_start_token_idx"], r["answer_start_token_idx_uncond"]
        if (
            r["shard"] != "a"
            or not 0 < a < len(r["tokens_cond"]) <= 512
            or not 0 < b < len(r["tokens_uncond"]) <= 512
            or len(r["tokens_cond"]) != r["total_tokens_cond"]
            or len(r["tokens_uncond"]) != r["total_tokens_uncond"]
            or r["tokens_cond"][a:] != r["tokens_uncond"][b:]
            or len(r["tokens_cond"][a:]) != r["answer_tokens"]
        ):
            raise ValueError("shard_token_alignment_drift")


def source(root: Path) -> Json:
    """Follow only the public Shard A reference, never any evaluator reference."""
    refs = [dict(path=str(root / name), sha256=digest) for name, digest in PINS.items()]
    runtime, authority, contract, previous = [read(r) for r in refs]
    cfg = runtime["qualified_runtime_config_pad512"]
    if (
        runtime["pad512_runtime_ready_score"] != 1
        or runtime["dual_pass_isolation_ready_score"] != 1
        or authority["cohort_authority_ready_score"] != 1
        or cfg["pad_length"] != 512
        or cfg["execution_mode"] != "single_pass"
        or cfg["reset_method"] != "memory_clear"
        or cfg["generated_tokens"] != 0
        or cfg["cuda_device_index"] != 1
        or cfg["env_vars"] != ENV
        or cfg["llama_kwargs"]["flash_attn"] is not True
        or cfg["rung_id"] != runtime["selected_rung_id"]
    ):
        raise ValueError("unqualified_authority_or_config")
    shard = authority["shard_a_roster_reference"]
    if shard["sha256"] != SHARD_PIN:
        raise ValueError("retained_shard_pin_drift")
    roster = read(shard)["rows"]
    validate_roster(roster)
    native = [
        dict(path=cfg["llama_kwargs"]["model_path"], sha256=runtime["work"]["model"]["sha256"]),
        *runtime["work"]["native_libraries"],
    ]
    for item in [*native, authority["model_reference"]]:
        if sha256_file(Path(item["path"])) != item["sha256"]:
            raise ValueError("model_native_hash_drift")
    work = dict(
        config=cfg,
        roster=roster,
        protocol=authority["preregistered_protocol"],
        pad_token_id=runtime["work"]["pad_token_id"],
        device_uuid=next(g["uuid"] for g in runtime["gpu_telemetry"]["samples"] if g["index"] == 1),
        source_references=[*refs, shard, *native],
        code_references=[ref(ROOT / p) for p in [*OWNED, TEST]],
    )
    if (
        work["protocol"]["localized_contrastive_energy"] != ENERGY
        or work["protocol"]["probability_length_rich"] != PROBABILITY
    ):
        raise ValueError("preregistered_feature_order_drift")
    if (
        contract["contract_ready_score"] != 1
        or contract["gate_policy"] != POLICY
        or contract["retained_exp9774_reference"] != refs[0]
        or contract["retained_exp9763_reference"] != refs[1]
        or dict(id=TASK, deliverable="results/" + NAME + ".json")
        not in contract["full_task_objects"]
    ):
        raise ValueError("unqualified_v827_contract")
    previous_ref = previous["shard_feature_table_reference"]
    if previous_ref["sha256"] != FEATURE_PIN:
        raise ValueError("previous_feature_pin_drift")
    previous_table = read(previous_ref)
    cross_run(previous_table["rows"], previous_ref)
    work["previous_feature_reference"] = previous_ref
    work["source_references"].append(previous_ref)
    work["binding"] = canonical_hash(work)
    return work


def prepare(model: Any, row: Json, protocol: Json) -> list[int]:
    """Retokenize literal strings to reject a changed tokenizer or merged boundary."""
    for mode, suffix in [("conditional", "cond"), ("unconditional", "uncond")]:
        prefix = protocol["templates"][mode].format(user_query=row["user_query"])
        ids = list(
            model.tokenize(
                (prefix + row["chatgpt_response"]).encode(), add_bos=False, special=False
            )
        )
        start = len(model.tokenize(prefix.encode(), add_bos=False, special=False))
        key = "answer_start_token_idx" + ("_uncond" if suffix == "uncond" else "")
        if ids != row["tokens_" + suffix] or start != row[key]:
            raise ValueError("literal_token_alignment_drift")
    return list(row["tokens_cond"][row["answer_start_token_idx"] :])


def features(conditional: Any, unconditional: Any, tokens: list[int]) -> Json:
    """Use float64 before every reduction; spill's normalizer comes from the next row."""
    c, u = [np.asarray(z, dtype=np.float64) for z in [conditional, unconditional]]
    if (
        c.ndim != 2
        or c.shape != u.shape
        or c.shape[0] != len(tokens)
        or not tokens
        or not np.isfinite(c).all()
        or not np.isfinite(u).all()
        or min(tokens) < 0
        or max(tokens) >= c.shape[1]
    ):
        raise ValueError("feature_shape_nonfinite_or_token_drift")
    cs, us = [d.statistics(z, tokens) for z in [c, u]]
    m, um = [np.asarray(s["marginal_energy"]) for s in [cs, us]]
    n, un = [np.asarray(s["nll"]) for s in [cs, us]]
    h, uh = [np.asarray(s["entropy"]) for s in [cs, us]]
    e, ue = [-z[np.arange(len(tokens)), tokens] for z in [c, u]]
    spill = np.asarray(cs["spill"] or [0.0])

    def q(a: Any, p: float) -> float:
        return float(np.quantile(a, p, method="linear"))

    length = float(np.log1p(len(tokens)))
    result = dict(
        localized_contrastive_energy=[
            length,
            m.mean(),
            q(m, 0.9),
            q(m, 0.95),
            m.max(),
            m.std(),
            q(m, 0.95) - q(m, 0.5),
            np.abs(spill).mean(),
            q(np.abs(spill), 0.95),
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
        raw_energy=[length, m.mean(), np.abs(spill).mean(), float(len(tokens) == 1)],
    )
    return {key: [float(v) for v in vector] for key, vector in result.items()}


def cross_run(rows: list[Json], reference: Json) -> float:
    """Compare every sealed feature, without treating the older verdict as a gate.

    Identity and token checks prevent an apparently close vector from being
    compared with a different answer. Float64 keeps the retained precision.
    """
    table = read(reference)
    names = dict(
        localized_contrastive_energy=ENERGY, probability_length_rich=PROBABILITY, raw_energy=RAW
    )
    if len(rows) != 300 or len(table["rows"]) != 300 or table["feature_names"] != names:
        raise ValueError("cross_run_feature_table_drift")
    maximum = 0.0
    for index, (current, previous) in enumerate(zip(rows, table["rows"], strict=True)):
        if (
            current["item_id"] != previous["item_id"]
            or current["selection_order"] != index
            or previous["selection_order"] != index
            or current["token_ids"] != previous["token_ids"]
            or set(current["features"]) != set(names)
            or set(previous["features"]) != set(names)
        ):
            raise ValueError("cross_run_identity_drift")
        for key, fields in names.items():
            a, b = [
                np.asarray(row["features"][key], dtype=np.float64) for row in [current, previous]
            ]
            if (
                a.shape != (len(fields),)
                or b.shape != a.shape
                or not np.isfinite(a).all()
                or not np.isfinite(b).all()
            ):
                raise ValueError("cross_run_feature_shape_or_nonfinite")
            maximum = max(maximum, float(np.max(np.abs(a - b))))
    return maximum


def collect(work: Json, raw: Path, budget_s: float = 3300) -> Json:
    """Keep completed evidence on failure and release the one exclusive resident model."""
    import llama_cpp

    raw.mkdir(parents=True, exist_ok=True)
    began = time.monotonic_ns()
    result: Json = dict(
        rows=[],
        raw_pairs=[],
        spot_checks=[],
        error=None,
        gpu_telemetry=[],
        spot_check_max_abs_logit_error=None,
        cross_run_vs_exp9776_max_abs_diff=None,
        phase_timings_s=dict(model_load_s=0.0, inference_s=0.0, spot_check_s=0.0, cross_run_s=0.0),
    )
    events: list[Json] = []
    model: Any = None
    lease: Any = None
    phase_name = "inference_s"

    def operation(kind: str, fn: Any) -> Any:
        event = dict(
            call_id=str(len(events)),
            operation=kind,
            scope="current",
            transport="owned_runtime",
            run_id=raw.name,
            owner_pid=os.getpid(),
        )
        events.append(dict(event, state="attempted", monotonic_ns=time.monotonic_ns()))
        atomic_json(raw / "events.json", dict(events=events))
        progress(kind + "_before")
        started, state = time.monotonic(), "failed"
        try:
            value = fn()
            state = "completed"
            return value
        finally:
            key = "model_load_s" if kind == "model_load" else phase_name
            result["phase_timings_s"][key] += time.monotonic() - started
            events.append(dict(event, state=state, monotonic_ns=time.monotonic_ns()))
            atomic_json(raw / "events.json", dict(events=events))
            progress(kind + "_after_" + state)

    def pair(row: Json) -> tuple[Any, Any, list[int]]:
        answer = prepare(model, row, work["protocol"])
        values = []
        for mode, start in [
            ("cond", row["answer_start_token_idx"]),
            ("uncond", row["answer_start_token_idx_uncond"]),
        ]:
            if (time.monotonic_ns() - began) / 1e9 >= budget_s:
                raise RuntimeError("live_deadline")
            z = operation(
                "forward",
                lambda: forward(model, row["tokens_" + mode], work["pad_token_id"], llama_cpp),
            )
            values.append(z[start - 1 : start - 1 + len(answer)].copy())
            lease.heartbeat()
        return values[0], values[1], answer

    def save(z: Any, index: int, mode: str) -> Json:
        path = raw / f"answer-{index:03}-{mode}.npy"
        temporary = path.with_suffix(".tmp")
        with temporary.open("wb") as stream:
            np.save(stream, np.asarray(z, dtype=np.float32), allow_pickle=False)
            stream.flush()
            os.fsync(stream.fileno())
        temporary.replace(path)
        return ref(path)

    try:
        config = work["config"]
        actual = {
            k: v
            for k, v in os.environ.items()
            if k.startswith(("CUDA_", "GGML_CUDA_")) or k == "CUBLAS_WORKSPACE_CONFIG"
        }
        if actual != config["env_vars"] or not llama_cpp.llama_supports_gpu_offload():
            raise ValueError("qualified_environment_or_cuda_unavailable")
        gpu = telemetry(1)
        result["gpu_telemetry"].append(gpu)
        if gpu.get("uuid") != work["device_uuid"]:
            raise ValueError("verified_device_drift")
        lease = GpuLease.acquire(
            runtime_dir=os.environ.get("CARNOT_GPU_LEASE_RUNTIME_DIR", "/tmp/carnot-gpu-leases"),
            task_id=TASK,
            device_uuid=gpu["uuid"],
            expected_model=config["llama_kwargs"]["model_path"],
            vram_before_mb=gpu["used_mb"],
            ttl_s=3400,
        )
        lease.transition("admitted")
        lease.transition("loading")
        model = operation("model_load", lambda: llama_cpp.Llama(**config["llama_kwargs"]))
        if (
            model.metadata.get("general.architecture") != "qwen35"
            or int(model.token_eos()) != work["pad_token_id"]
        ):
            raise ValueError("architecture_or_tokenizer_drift")
        gpu = telemetry(1)
        result["gpu_telemetry"].append(gpu)
        lease.transition("resident", vram_mb=gpu["used_mb"])
        lease.transition("inferencing")
        progress("inference_before")
        for index, row in enumerate(work["roster"]):
            c, u, answer = pair(row)
            entry = dict(
                item_id=row["item_id"],
                selection_order=index,
                source_selection_order=row["selection_order"],
                status="completed",
                token_ids=answer,
                features=features(c, u, answer),
                conditional_sha256=d.vector_hash(c),
                unconditional_sha256=d.vector_hash(u),
            )
            result["rows"].append(entry)
            if index % 10 == 0:
                result["raw_pairs"].append(
                    dict(
                        item_id=row["item_id"],
                        selection_order=index,
                        conditional=save(c, index, "conditional"),
                        unconditional=save(u, index, "unconditional"),
                    )
                )
            atomic_json(raw / "checkpoint.json", dict(binding=work["binding"], **result))
            if (index + 1) % 25 == 0:
                progress(f"items={index + 1}/300 collection_forwards={2 * (index + 1)}/600")
                result["gpu_telemetry"].append(telemetry(1))
        progress("inference_after spot_check_before")
        phase_name = "spot_check_s"
        for index in SPOTS:
            c, u, _ = pair(work["roster"][index])
            archived = next(r for r in result["raw_pairs"] if r["selection_order"] == index)
            comparisons = [
                d.exact(read(archived[mode]), z)
                for mode, z in [("conditional", c), ("unconditional", u)]
            ]
            result["spot_checks"].append(
                dict(
                    selection_order=index,
                    passed=all(r["passed"] for r in comparisons),
                    max_abs_logit_error=max(r["max_abs_logit_error"] for r in comparisons),
                )
            )
        result["spot_check_max_abs_logit_error"] = max(
            r["max_abs_logit_error"] for r in result["spot_checks"]
        )
        progress("spot_check_after cross_run_before")
        parity_started = time.monotonic()
        result["cross_run_vs_exp9776_max_abs_diff"] = cross_run(
            result["rows"], work["previous_feature_reference"]
        )
        result["phase_timings_s"]["cross_run_s"] = time.monotonic() - parity_started
        if result["cross_run_vs_exp9776_max_abs_diff"] > 1e-12:
            raise ValueError("cross_run_feature_drift")
        progress("cross_run_after")
    except Exception as error:
        result["error"] = type(error).__name__ + ":" + str(error)
        progress("collection_failure_" + result["error"])
    finally:
        progress("model_unload_before")
        if model is not None:
            model.close()
        if lease is not None:
            if lease.document["phase"] in ["resident", "inferencing"]:
                lease.transition("unloading")
                lease.transition(
                    "validating",
                    vram_mb=telemetry(1)["used_mb"],
                    unload_observed=True,
                    exit_code=int(result["error"] is not None),
                )
            lease.transition("terminal_complete" if not result["error"] else "terminal_blocked")
            result["lease_release"] = lease.release()
            lease.close()
        result["current_work_receipt"] = build_current_work_receipt(
            run_id=raw.name,
            owner_pid=os.getpid(),
            events=events,
            inference_substrate="live_gpu_qwen38_27b_halueval_shard_a",
            inference_substrate_details=dict(generated_tokens=0),
            inference_substrate_class="model_load_no_generation",
            execution_venue="host",
            started_monotonic_ns=began,
            ended_monotonic_ns=time.monotonic_ns(),
        )
        atomic_json(raw / "runtime.json", result)
        atomic_json(raw / "checkpoint.json", dict(binding=work["binding"], **result))
        progress("model_unload_after")
    return result


def ready(work: Json, runtime: Json, checks: list[Json], coverage: Json) -> int:
    """A missing check or incomplete slot cannot be hidden by a favorable headline."""
    receipt = runtime["current_work_receipt"]
    return int(
        not runtime["error"]
        and len(runtime["rows"]) == 300
        and [r["item_id"] for r in runtime["rows"]] == [r["item_id"] for r in work["roster"]]
        and all(r["status"] == "completed" for r in runtime["rows"])
        and [r["selection_order"] for r in runtime["raw_pairs"]] == list(range(0, 300, 10))
        and [r["selection_order"] for r in runtime["spot_checks"]] == SPOTS
        and all(r["passed"] for r in runtime["spot_checks"])
        and runtime["spot_check_max_abs_logit_error"] == 0.0
        and runtime["cross_run_vs_exp9776_max_abs_diff"] is not None
        and runtime["cross_run_vs_exp9776_max_abs_diff"] <= 1e-12
        and not validate_current_work_receipt(receipt)
        and receipt["invocation_counts"]["model_loads_completed"] == 1
        and receipt["invocation_counts"].get("forward_calls_completed", 0) == 610
        and set(REQUIRED) <= {r["name"] for r in checks}
        and all(r["passed"] for r in checks)
        and coverage["percent_covered"] == 100.0
        and coverage["excluded"] == 0
    )


def qualify(raw: Path) -> tuple[list[Json], Json]:
    """Check only owned code and AST-discovered importers, with unexcluded coverage."""
    raw.mkdir(parents=True, exist_ok=True)
    py = str(ROOT / ".venv/bin/python")
    importers = code_importers(ROOT, OWNED, TEST)
    tests = [TEST, *(p for p in importers if p.startswith("tests/"))]
    files = [*OWNED, *tests]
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
        ("ruff", [py, "-m", "ruff", "check", *files]),
        ("format", [py, "-m", "ruff", "format", "--check", *files]),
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
        ("spec", [py, "scripts/check_spec_coverage.py", TEST]),
    ]
    checks = [
        command(name, argv, raw / "validation", 600 if name == "owned_pytest" else 180)
        for name, argv in commands
    ]
    checks.append(
        dict(name="zero_importers", passed=not importers, importers=importers, method="python_AST")
    )
    cov = Coverage(data_file=str(raw / "coverage"), config_file=False)
    cov.load()
    rows: list[Json] = []
    for path in OWNED:
        _, statements, excluded, missing, _ = cov.analysis2(str(ROOT / path))
        rows.append(dict(path=path, statements=len(statements), missing=missing, excluded=excluded))
    total = sum(r["statements"] for r in rows)
    missing_total = sum(len(r["missing"]) for r in rows)
    coverage = dict(
        percent_covered=100 * (total - missing_total) / total if total else 0.0,
        excluded=sum(len(r["excluded"]) for r in rows),
        per_file=rows,
    )
    checks.append(
        dict(
            name="owned_statement_coverage",
            passed=bool(total) and not missing_total and not coverage["excluded"],
            observed=coverage,
        )
    )
    return checks, coverage


def health_run(raw: Path) -> Json:
    """Bound repository health once and report failures without changing any gate."""
    started = time.monotonic()
    receipts = []
    for name, argv, limit in [
        (
            "e2e_018_021",
            [
                str(ROOT / ".venv/bin/pytest"),
                "-n0",
                "-o",
                "addopts=",
                "--no-cov",
                "-q",
                "tests/python/test_experiment_7891_v685_authority_lifecycle.py",
                "tests/python/test_restricted_decision_audit_8210.py",
            ],
            30,
        ),
        ("repository_health", [str(ROOT / ".venv/bin/pytest"), "tests/python", "-q"], 120),
    ]:
        receipts.append(
            command(name, argv, raw, min(limit, max(1.0, 120 - (time.monotonic() - started))))
        )
    failures = [
        line
        for r in receipts
        for key in ["stdout_reference", "stderr_reference"]
        for line in Path(r[key]["path"]).read_text(errors="replace").splitlines()
        if line.startswith(("FAILED ", "ERROR ", "E "))
    ]
    return dict(
        ran=[r["argv"] for r in receipts],
        passed=[r["name"] for r in receipts if r["passed"]],
        failed=[r["name"] for r in receipts if not r["passed"]],
        timeouts=[r["name"] for r in receipts if r["timed_out"]],
        wall_time_s=time.monotonic() - started,
        affects_gate=False,
        failure_details=failures,
        receipts=receipts,
    )


def publish(path: Path, artifact: Json) -> None:
    """Bind the complete primary JSON to a canonical hash before atomic replacement."""
    artifact["reproducibility_checksum"] = canonical_hash(
        {k: v for k, v in artifact.items() if k != "reproducibility_checksum"}
    )
    if len(json.dumps(artifact).encode()) >= 10_000_000:
        raise ValueError("primary_exceeds_10MB")
    atomic_json(path, artifact)


def build(
    work: Json,
    runtime: Json,
    checks: list[Json],
    coverage: Json,
    health: Json,
    raw: Path,
    date: str,
    duration: float,
    phases: Json,
) -> Json:
    """Publish compact unit receipts while placing exact feature vectors in a hashed table."""
    for name, value in [
        ("work", work),
        ("runtime", runtime),
        (
            "features",
            dict(
                binding=work["binding"],
                rows=runtime["rows"],
                feature_names=dict(
                    localized_contrastive_energy=ENERGY,
                    probability_length_rich=PROBABILITY,
                    raw_energy=RAW,
                ),
            ),
        ),
        ("raw-pairs", dict(rows=runtime["raw_pairs"])),
    ]:
        atomic_json(raw / (name + ".json"), value)
    score = ready(work, runtime, checks, coverage)
    verdict = "positive" if score else "null"
    rows = [
        dict(
            item_id=r["item_id"],
            selection_order=r["selection_order"],
            token_count=len(r["token_ids"]),
            status=r["status"],
            absolute_metric=float(r["status"] == "completed"),
        )
        for r in runtime["rows"]
    ]
    return dict(
        experiment_id=9786,
        milestone="2026.12.827",
        task_id=TASK,
        run_date=date,
        duration_s=duration,
        phase_timings_s=phases,
        phase_timing_basis="monotonic elapsed seconds",
        runner_identity=dict(
            pid=os.getpid(), host=platform.node(), cli=CLI, executable=sys_executable()
        ),
        concurrent_model_count=1,
        gpu_telemetry=runtime["gpu_telemetry"],
        task_classification="compute_bound",
        random_seed=work["config"]["llama_kwargs"].get("seed", 8199687),
        MODEL_SPECS=d.MODEL_SPECS,
        inference_substrate="live_gpu_qwen38_27b_halueval_shard_a",
        inference_substrate_class="model_load_no_generation",
        requested_inference_substrate_class="model_load_no_generation",
        generated_tokens=0,
        verifier_is_oracle=False,
        gate_policy=POLICY,
        health_run=health,
        honest_verdict="complete_" + verdict + "_v827_halueval_logits_a",
        verdict_class=verdict,
        logits_a_ready_score=score,
        execution_mode="single_pass",
        selected_rung_id=work["config"]["rung_id"],
        item_count=len(runtime["rows"]),
        forward_count=2 * len(runtime["rows"]),
        spot_check_forward_count=2 * len(runtime["spot_checks"]),
        label_access_count=0,
        raw_pair_archive_count=len(runtime["raw_pairs"]),
        spot_check_max_abs_logit_error=runtime["spot_check_max_abs_logit_error"],
        spot_check_rows=runtime["spot_checks"],
        cross_run_vs_exp9776_max_abs_diff=runtime["cross_run_vs_exp9776_max_abs_diff"],
        shard_feature_table_reference=ref(raw / "features.json"),
        raw_pair_manifest_reference=ref(raw / "raw-pairs.json"),
        work_reference=ref(raw / "work.json"),
        runtime_reference=ref(raw / "runtime.json"),
        rows=rows,
        per_unit_rows=rows,
        owned_statement_coverage=coverage,
        gate_check_summary=checks,
        qualified_runtime_config_pad512=work["config"],
        preconditions_checked=dict(
            source_references=work["source_references"],
            device_uuid=work["device_uuid"],
            label_files_unopened=True,
            exclusive_gpu_lease=True,
        ),
        sample_size_budget=dict(
            planned_items=300,
            collection_forwards=600,
            spot_check_forwards=10,
            planned_raw_pairs=30,
            process_safety_timeout_s=3300,
        ),
        current_work_receipts=[runtime["current_work_receipt"]],
        measurement_error=runtime["error"],
        methodology="Live frozen GPU1 Qwen3.8-27B full-vocabulary dual-pass logits; literal sealed "
        "conditional query/response and unconditional Assistant response newline templates; "
        "right pad512, memory_clear before every forward, zero generation and label access; "
        "exact Exp9763 float64 vectors; every tenth item archived; five end-of-shard repeats. "
        "Readiness describes collection integrity; no efficacy claim.",
    )


def sys_executable() -> str:
    import sys

    return sys.executable


def verifier_check(result: Json) -> Json:
    """Retain informational findings; an unreadable report cannot establish validity."""
    try:
        report = json.loads(Path(result["stdout_reference"]["path"]).read_bytes())
        reports = report["reports"]
        result["passed"] = (
            bool(reports)
            and not result["timed_out"]
            and all(
                row["loaded"]
                and row["max_severity"] == 0
                and all(flag["severity"] == "info" for flag in row["flags"])
                for row in reports
            )
        )
        result["verifier_report"] = report
    except (OSError, ValueError, KeyError, TypeError):
        result["passed"] = False
    return result


def replay(path: Path) -> Json:
    """Recompute archived vectors and readiness from authenticated evidence, outside the checkout."""
    try:
        value = json.loads(path.read_bytes())
        checksum = value.pop("reproducibility_checksum")
        if canonical_hash(value) != checksum:
            raise ValueError("artifact_checksum_drift")
        work, runtime, table, manifest = [
            read(value[k])
            for k in [
                "work_reference",
                "runtime_reference",
                "shard_feature_table_reference",
                "raw_pair_manifest_reference",
            ]
        ]
        if canonical_hash({k: v for k, v in work.items() if k != "binding"}) != work["binding"]:
            raise ValueError("work_binding_drift")
        for reference in [*work["source_references"], *work["code_references"]]:
            if sha256_file(Path(reference["path"])) != reference["sha256"]:
                raise ValueError("source_or_code_hash_drift")
        if table["rows"] != runtime["rows"] or manifest["rows"] != runtime["raw_pairs"]:
            raise ValueError("sidecar_row_drift")
        for pair in manifest["rows"]:
            c, u = [read(pair[mode]) for mode in ["conditional", "unconditional"]]
            row = runtime["rows"][pair["selection_order"]]
            if (
                c.dtype != np.float32
                or u.dtype != np.float32
                or features(c, u, row["token_ids"]) != row["features"]
                or d.vector_hash(c) != row["conditional_sha256"]
                or d.vector_hash(u) != row["unconditional_sha256"]
            ):
                raise ValueError("raw_feature_drift")
        parity = (
            cross_run(runtime["rows"], work["previous_feature_reference"])
            if len(runtime["rows"]) == 300
            and runtime["cross_run_vs_exp9776_max_abs_diff"] is not None
            else None
        )
        if (
            parity != runtime["cross_run_vs_exp9776_max_abs_diff"]
            or parity != value["cross_run_vs_exp9776_max_abs_diff"]
        ):
            raise ValueError("cross_run_claim_drift")
        expected = ready(
            work, runtime, value["gate_check_summary"], value["owned_statement_coverage"]
        )
        verdict = "positive" if expected else "null"
        if (
            value["logits_a_ready_score"] != expected
            or value["verdict_class"] != verdict
            or value["honest_verdict"] != "complete_" + verdict + "_v827_halueval_logits_a"
            or value["item_count"] != len(runtime["rows"])
            or value["forward_count"] != 2 * len(runtime["rows"])
            or value["label_access_count"] != 0
        ):
            raise ValueError("readiness_reduction_drift")
        return dict(passed=True)
    except (OSError, ValueError, KeyError, TypeError) as error:
        return dict(passed=False, error=str(error))


def main(argv: list[str] | None = None) -> int:
    """Qualify first, collect once, then publish verified evidence and bounded health logs."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--date", default="20261204")
    parser.add_argument("--raw", type=Path)
    parser.add_argument("--output", type=Path, default=ROOT / "results" / (NAME + ".json"))
    parser.add_argument("--verify", type=Path)
    args = parser.parse_args(argv)
    if args.verify:
        outcome = replay(args.verify)
        print(json.dumps(outcome), flush=True)
        return int(not outcome["passed"])
    if args.date != "20261204":
        parser.error("date must be 20261204")
    began = time.monotonic()
    stop = threading.Event()

    def heartbeat() -> None:
        while not stop.wait(60):
            progress("heartbeat elapsed_s=" + str(round(time.monotonic() - began)))

    thread = threading.Thread(target=heartbeat, daemon=True)
    thread.start()
    try:
        raw = args.raw or ROOT / "results/raw" / NAME / str(time.time_ns())
        progress("owned_gates_before")
        validation_started = time.monotonic()
        checks, coverage = qualify(raw / "checks")
        assert checks and all(r["passed"] for r in checks), "owned gates failed"
        phases = dict(validation_s=time.monotonic() - validation_started)
        progress("owned_gates_after authentication_before")
        setup_started = time.monotonic()
        work = source(ROOT)
        phases["setup_s"] = time.monotonic() - setup_started
        progress("authentication_after")
        saved_env = dict(os.environ)
        for key in list(os.environ):
            if key.startswith(("CUDA_", "GGML_CUDA_")) or key == "CUBLAS_WORKSPACE_CONFIG":
                del os.environ[key]
        os.environ.update(work["config"]["env_vars"])
        try:
            runtime = collect(work, raw / "worker")
        finally:
            os.environ.clear()
            os.environ.update(saved_env)
        phases.update(runtime["phase_timings_s"])
        validation_started = time.monotonic()
        candidate = raw / "candidate.json"
        health: Json = dict(
            ran=[], passed=[], failed=[], timeouts=[], wall_time_s=0.0, affects_gate=False
        )
        phases["artifact_write_s"] = 0.0
        publish(
            candidate,
            build(
                work,
                runtime,
                checks,
                coverage,
                health,
                raw,
                args.date,
                time.monotonic() - began,
                phases,
            ),
        )
        py = str(ROOT / ".venv/bin/python")
        for name, arguments in [
            ("cold_replay", [str(ROOT / CLI), "--verify", str(candidate)]),
            ("adversarial", ["scripts/adversarial_verify.py", str(candidate), "--json"]),
            ("row_lint", ["scripts/verdict_row_consistency_lint.py", "--strict", str(candidate)]),
        ]:
            result = command(name, [py, *arguments], raw / "qa", 180)
            checks.append(verifier_check(result) if name == "adversarial" else result)
        phases["validation_s"] += time.monotonic() - validation_started
        progress("validation_after health_run_before")
        health = health_run(raw / "health")
        progress("health_run_after artifact_write_before")
        write_started = time.monotonic()
        value = build(
            work,
            runtime,
            checks,
            coverage,
            health,
            raw,
            args.date,
            time.monotonic() - began,
            phases,
        )
        publish(candidate, value)
        phases["artifact_write_s"] = time.monotonic() - write_started
        value["duration_s"] = time.monotonic() - began
        publish(args.output, value)
        progress("artifact_write_after " + value["honest_verdict"])
        return 0
    finally:
        stop.set()
        thread.join()
