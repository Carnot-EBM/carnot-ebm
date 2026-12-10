"""REQ-V848-FACTORIAL-1..6: Separate padding and batch effects with four live cells."""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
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
from unittest.mock import patch

from carnot.reporting import codeagent_cost_and_factorial_shift_10043 as diagnostic
from carnot.reporting import truthfulqa_complete_cost_and_pad_shift_10029 as baseline
from carnot.reporting.codeagent_cost_and_factorial_shift_10043 import qualify as prior_qualify
from carnot.reporting.current_work_receipt import atomic_json as write_json
from carnot.reporting.current_work_receipt import canonical_hash, sha256_file
from carnot.reporting.halueval_admission_9788 import read, ref, require
from carnot.reporting.pad512_runtime_runner_9774 import command as run_command
from carnot.reporting.truthfulqa_complete_cost_and_pad_shift_10029 import features, predict
from carnot.reporting.truthfulqa_complete_cost_and_pad_shift_10029 import worker as live_worker
from carnot.reporting.wiki_complete_cost_10015 import health_run, verifier_check
import numpy as np

Json = dict[str, Any]
ROOT = Path(__file__).resolve().parents[3]
EXPERIMENT, TASK, MILESTONE = 10064, "exp10064-causal-factorial-pad-vs-batch", "2026.12.848"
NAME = "experiment_10064_v848_causal_factorial_pad_vs_batch"
CLI = f"scripts/experiments/{NAME}.py"
TEST = "tests/python/test_v848_causal_factorial_pad_vs_batch_10064.py"
SPEC = "openspec/capabilities/v848-causal-factorial-pad-vs-batch-10064/spec.md"
OWNED = ["python/carnot/reporting/causal_factorial_pad_vs_batch_10064.py", CLI]
POLICY, RUNNER = "current_milestone_only_v1", "single_gpu_leased_gpu1"
CELLS = ("C0", "C1", "C2", "C3")
EXPECTED_ITEMS, EXPECTED_FORWARDS = 100, 800
MODEL_HASH = "sha256:7e78da5d7e3ae28d178121f58646953305f3e5bd3cb46f4a75584e8b6c6fe169"
PRIOR_HASH = "sha256:f74cbcf573128f2170f5eb85c9736170f54d48e6945ef332de41c9885ccc8970"
REQUIRED = {
    "owned_pytest",
    "owned_statement_coverage",
    "ast_importers",
    "ruff",
    "format",
    "mypy",
    "spec",
    "cold_replay",
    "verifier_check",
    "row_lint",
}


def progress(phase: str) -> None:
    """Keep long calls visible so the supervisor can detect real stalls."""
    print(f"[exp10064] phase={phase} utc={datetime.now(UTC).isoformat()}", flush=True)


def envelope() -> Json:
    """Bind every receipt to this task and the frozen model bytes."""
    return dict(
        experiment_id=EXPERIMENT,
        task_id=TASK,
        milestone=MILESTONE,
        random_seed=EXPERIMENT,
        gate_policy=POLICY,
        MODEL_SPECS=["unsloth/Qwen3.8-27B-GGUF"],
        generated_tokens=0,
        inference_substrate_class="model_load_no_generation",
        verifier_is_oracle=False,
        evaluator_vault_opened=False,
        label_access_count=0,
        target_model=dict(
            hf_id="unsloth/Qwen3.8-27B-GGUF", sha256=MODEL_HASH, quantization="Q4_K_M"
        ),
    )


def source(root: Path) -> Json:
    """Load only public prompts, frozen heads, and prior measurement receipts."""
    progress("source_authentication_before")
    refs = [
        dict(
            path=str(
                root / "results/experiment_10029_v845_truthfulqa_complete_cost_and_pad_shift.json"
            ),
            sha256=PRIOR_HASH,
        )
    ]
    prior = read(refs[0])

    def load(r: Json) -> Any:
        refs.append(r)
        return read(r)

    frozen = load(
        next(
            r
            for r in prior["source_references"]
            if Path(r["path"]).name == "experiment_10026_v845_truthfulqa_prospective_energy.json"
        )
    )
    seal = load(frozen["prediction_seal_reference"])
    require(
        seal["test300_label_access_count"] == 0 and not seal["evaluator_vault_opened"],
        "evaluator_exposure",
    )
    roster = load(frozen["source_references"]["roster"])["rows"]
    panel = [r for r in roster if r["static_role"] == "TEST300"][:100]
    measured = load(prior["measurement_reference"])
    previous = [measured["runs"][i] for i in (0, 3)]
    require(
        len(panel) == 100
        and all(
            [r["item_id"] for r in run["rows"]] == [r["item_id"] for r in panel] for run in previous
        ),
        "cohort_drift",
    )
    configs = {}
    for cell, pad, batch in (
        ("C0", 512, 512),
        ("C1", 512, 1024),
        ("C2", 1024, 512),
        ("C3", 1024, 1024),
    ):
        config = deepcopy(prior["qualified_runtime_configs"][str(pad)])
        config["llama_kwargs"].update(n_batch=batch, n_ubatch=batch)
        require(
            config["llama_kwargs"]["n_ctx"] == 2048
            and config["llama_kwargs"]["flash_attn"] is True,
            "runtime_control_drift",
        )
        configs[cell] = config
    runtime = load(
        next(
            r
            for r in prior["source_references"]
            if Path(r["path"]).name == "experiment_9774_v826_pad512_runtime_determinism.json"
        )
    )
    result = dict(
        root=str(root),
        panel=panel,
        fitted=load(frozen["fitted_heads_reference"]),
        configs=configs,
        prior_runs=previous,
        source_references=refs,
        native_references=prior["native_references"],
        pad_token_id=runtime["work"]["pad_token_id"],
    )
    progress("source_authentication_after")
    return result


def worker(work: Json, raw: Path) -> Json:
    """Use the qualified worker without changing any retained source files."""
    cell, config = work["cell"], work["config"]
    pad = config["pad_length"]
    current = dict(work, configs={str(pad): config})
    with patch.multiple(
        baseline, TASK=TASK, EXPERIMENT=EXPERIMENT, envelope=envelope, progress=progress
    ):
        result = live_worker(current, raw, 0 if pad == 512 else 3)
    result.update(
        cell=cell, config=config, inference_substrate="live_gpu1_frozen_gguf_dual_teacher_forcing"
    )
    result["native_eval_chunks_per_forward"] = (
        pad + config["llama_kwargs"]["n_batch"] - 1
    ) // config["llama_kwargs"]["n_batch"]
    for sample in result["gpu_telemetry"]:
        sample.update(milestone=MILESTONE, gpu_monitor_available=True)
    write_json(raw / "runtime.json", result)
    return result


def command(name: str, argv: list[str], raw: Path, timeout: float) -> Json:
    """Keep each bounded subprocess visible before and after its work."""
    progress(name + "_before")
    receipt = run_command(name, mypy_args() if name == "mypy" else argv, raw, timeout)
    progress(name + "_after")
    return receipt


def measure(work: Json, raw: Path, deadline: float) -> Json:
    """Run four fresh cells and seal each complete checkpoint before continuing."""
    result: Json = dict(runs=[], completed_cells=[], cell_references=[], blocker=None)
    for r in work["native_references"]:
        progress("native_hash_before_" + Path(r["path"]).name)
        require(sha256_file(Path(r["path"])) == r["sha256"], "native_hash_drift")
        progress("native_hash_after_" + Path(r["path"]).name)
    for cell in CELLS:
        if time.monotonic() >= deadline:
            result["blocker"] = "blocked_measurement_safety_deadline"
            break
        child = raw / cell
        config = work["configs"][cell]
        write_json(child / "work.json", dict(work, cell=cell, config=config, deadline=deadline))
        receipt = command(
            "gpu1_" + cell,
            [
                "env",
                *[k + "=" + v for k, v in config["env_vars"].items()],
                sys.executable,
                "-u",
                str(ROOT / CLI),
                "--worker",
                str(child),
            ],
            child,
            max(0.01, deadline - time.monotonic()),
        )
        path = child / "runtime.json"
        run = (
            json.loads(path.read_bytes())
            if path.exists()
            else dict(rows=[], error="missing_runtime", forward_count=0)
        )
        run["subprocess_receipt"] = receipt
        result["runs"].append(run)
        if not receipt["passed"] or run["error"] is not None or run["forward_count"] != 200:
            result["blocker"] = "blocked_gpu1_" + cell
            break
        write_json(child / "checkpoint.json", run)
        result["cell_references"].append(ref(child / "checkpoint.json"))
        result["completed_cells"].append(cell)
        write_json(raw / "checkpoints.json", result)
    return result


def matrices(row: Json) -> Json:
    """Authenticate full logit operands before any arithmetic."""
    r = row["logits_reference"]
    require(sha256_file(Path(r["path"])) == r["sha256"], "logits_hash_drift")
    with np.load(r["path"], allow_pickle=False) as z:
        result = {m: np.asarray(z[m], dtype=np.float64) for m in ("cond", "uncond")}
    require(all(np.isfinite(v).all() for v in result.values()), "nonfinite_logits")
    return result


def reduce(work: Json, runs: list[Json]) -> Json:
    """Use signed cell arithmetic so interaction cannot become a path identity."""
    require([r["cell"] for r in runs] == list(CELLS), "four_cells_required")
    effects: dict[str, tuple[float, ...]] = {
        "batch512": (-1, 1, 0, 0),
        "batch1024": (0, 0, -1, 1),
        "padding512": (-1, 0, 1, 0),
        "padding1024": (0, -1, 0, 1),
        "interaction": (1, -1, -1, 1),
        "batch_main": (-0.5, 0.5, -0.5, 0.5),
        "padding_main": (-0.5, -0.5, 0.5, 0.5),
    }
    groups: Json = {name: [] for name in (*effects, "driftC0", "driftC3")}
    items = []
    for index, item in enumerate(work["panel"]):
        rows = [r["rows"][index] for r in runs]
        old = [r["rows"][index] for r in work["prior_runs"]]
        require(all(r["item_id"] == item["item_id"] for r in rows + old), "pair_identity_drift")
        logits = [matrices(r) for r in rows]
        old_logits = [matrices(r) for r in old]
        jobs: list[tuple[str, tuple[float, ...], list[Json], list[Json]]] = [
            (name, weights, rows, logits) for name, weights in effects.items()
        ]
        jobs += [
            ("driftC0", (-1, 1), [old[0], rows[0]], [old_logits[0], logits[0]]),
            ("driftC3", (-1, 1), [old[1], rows[3]], [old_logits[1], logits[3]]),
        ]
        output: Json = dict(
            item_id=item["item_id"],
            gate_policy=POLICY,
            cells={
                c: dict(
                    probabilities=r["probabilities"],
                    conformal_scores=r["probabilities"],
                    energy=r["features"]["localized_contrastive_energy"],
                    logits_reference=r["logits_reference"],
                )
                for c, r in zip(CELLS, rows, strict=True)
            },
        )
        for name, weights, current, operands in jobs:
            delta = np.concatenate(
                [
                    sum(w * z[m] for w, z in zip(weights, operands, strict=True)).ravel()
                    for m in ("cond", "uncond")
                ]
            )
            energy = sum(
                w * np.asarray(r["features"]["localized_contrastive_energy"], dtype=np.float64)
                for w, r in zip(weights, current, strict=True)
            )
            probabilities = {
                h: sum(w * r["probabilities"][h] for w, r in zip(weights, current, strict=True))
                for h in work["fitted"]["heads"]
            }
            result = dict(
                max_abs_logit_diff=float(np.max(np.abs(delta))),
                median_abs_logit_diff=float(np.median(np.abs(delta))),
                signed_mean_logit_diff=float(np.mean(delta)),
                energy_diff=np.asarray(energy).tolist(),
                probability_diff=probabilities,
                conformal_score_diff=probabilities,
                max_abs_energy_diff=float(np.max(np.abs(energy))),
                max_abs_probability_diff=max(abs(v) for v in probabilities.values()),
                max_abs_conformal_score_diff=max(abs(v) for v in probabilities.values()),
            )
            groups[name].append(result)
            output["factorial_interaction" if name == "interaction" else name] = result
        items.append(output)
        if index % 10 == 0:
            progress(f"factorial_items_{index + 1}/{len(work['panel'])}")
    summaries = {
        name: dict(
            matched_item_count=len(items),
            **{
                key: max(r[key] for r in group)
                for key in (
                    "max_abs_logit_diff",
                    "max_abs_energy_diff",
                    "max_abs_probability_diff",
                    "max_abs_conformal_score_diff",
                )
            },
        )
        for name, group in groups.items()
    }
    return dict(
        pure_batch_kernel_effect=dict(
            L_pad512=summaries["batch512"], L_pad1024=summaries["batch1024"]
        ),
        pure_padding_effect=dict(
            n_batch512=summaries["padding512"], n_batch1024=summaries["padding1024"]
        ),
        factorial_interaction=summaries["interaction"],
        main_effects=dict(batch=summaries["batch_main"], padding=summaries["padding_main"]),
        interaction_formula="(C3-C2)-(C1-C0)",
        conformal_score_definition="Frozen error probability; lower scores pass the frozen CAL216 threshold.",
        cross_milestone_drift_vs_exp10029=dict(C0=summaries["driftC0"], C3=summaries["driftC3"]),
        per_item_rows=items,
    )


def mypy_args() -> list[str]:
    """Reject implicit exports so every helper has an explicit defining import."""
    return [
        sys.executable,
        "-m",
        "mypy",
        "--config-file=/dev/null",
        "--strict",
        "--no-implicit-reexport",
        "--follow-imports=silent",
        "--ignore-missing-imports",
        *OWNED,
    ]


def qualify(raw: Path, deadline: float) -> tuple[list[Json], Json]:
    """Reuse the owned gate runner with only this milestone's paths."""
    with patch.multiple(
        diagnostic, ROOT=ROOT, OWNED=OWNED, TEST=TEST, SPEC=SPEC, command=command, progress=progress
    ):
        return prior_qualify(raw, deadline)


def publish(path: Path, value: Json) -> None:
    """Seal the exact published dictionary so later changes become visible."""
    value["reproducibility_checksum"] = canonical_hash(
        {k: v for k, v in value.items() if k != "reproducibility_checksum"}
    )
    require(
        len((json.dumps(value, indent=2, sort_keys=True) + "\n").encode()) < 2_000_000,
        "primary_json_size_limit",
    )
    write_json(path, value)


def build(
    work: Json,
    measured: Json,
    checks: list[Json],
    coverage: Json,
    health: Json,
    clock: Json,
    raw: Path,
) -> Json:
    """Keep health observations and elapsed time outside readiness decisions."""
    blocked = measured["blocker"]
    summary = deepcopy(
        measured.get("reduction") or (reduce(work, measured["runs"]) if not blocked else {})
    )
    details = summary.pop("per_item_rows", [])
    write_json(raw / "factorial-details.json", dict(rows=details))
    rows = [
        dict(
            item_id=r["item_id"],
            gate_policy=POLICY,
            **{
                name: {k: v for k, v in metrics.items() if k.startswith("max_abs_")}
                for name, metrics in r.items()
                if name not in ("item_id", "gate_policy", "cells")
            },
        )
        for r in details
    ] or (
        [
            dict(
                item_id=r["item_id"], measured_cells=measured["completed_cells"], gate_policy=POLICY
            )
            for r in work.get("panel", [])
        ]
    )
    forwards = sum(r["forward_count"] for r in measured["runs"])
    identified = (
        not blocked
        and measured["completed_cells"] == list(CELLS)
        and len(rows) == EXPECTED_ITEMS
        and forwards == EXPECTED_FORWARDS
    )
    ready = bool(
        identified
        and REQUIRED <= {c["name"] for c in checks if c["passed"]}
        and coverage["percent_covered"] == 100.0
        and coverage.get("excluded", 0) == 0
        and all(
            v["max_abs_logit_diff"] == 0
            for v in summary["cross_milestone_drift_vs_exp10029"].values()
        )
    )
    base = envelope()
    base["target_model"].update(
        inference_weights_loaded=bool(measured["runs"]),
        inference_invoked=bool(forwards),
        physical_gpu=1,
    )
    telemetry = [t for r in measured["runs"] for t in r.get("gpu_telemetry", [])]
    write_json(
        raw / "runtime-details.json",
        dict(
            gpu_telemetry=telemetry,
            current_work_receipts=[r.get("current_work_receipt", {}) for r in measured["runs"]],
        ),
    )
    return dict(
        base,
        inference_substrate="live_gpu1_frozen_gguf_dual_teacher_forcing",
        inference_substrate_class="blocked_no_run" if blocked else "model_load_no_generation",
        honest_verdict=blocked
        or (
            "complete_positive_v848_causal_factorial"
            if ready
            else "complete_null_v848_causal_factorial"
        ),
        verdict_class="blocked" if blocked else ("positive" if ready else "null"),
        causal_factorial_shift_ready_score=float(ready),
        root=work.get("root", str(ROOT)),
        run_date="20261210",
        benchmark_item_count=len(rows),
        total_live_forwards=forwards,
        run_spec=dict(
            planned_forwards=EXPECTED_FORWARDS,
            planned_items=EXPECTED_ITEMS,
            cell_order=list(CELLS),
            forwards_per_cell=200,
            generated_tokens=0,
        ),
        completed_cells=measured["completed_cells"],
        sidecar_references=[
            ref(raw / "factorial-details.json"),
            ref(raw / "runtime-details.json"),
            ref(raw / "measurements.json"),
            *measured["cell_references"],
        ],
        zero_shift_chunked_1024_summary=summary.get("pure_padding_effect", {}).get(
            "n_batch512", {}
        ),
        pure_batch_kernel_effect_identified=bool(identified),
        pure_padding_effect_identified=bool(identified),
        factorial_interaction_identified=bool(identified),
        causal_factorial_2x2_summary=summary,
        cross_milestone_drift_vs_exp10029=summary.get("cross_milestone_drift_vs_exp10029", {}),
        cell_summaries={
            r.get("cell", "unknown"): dict(
                forward_count=r["forward_count"],
                item_count=len(r["rows"]),
                config=r.get("config"),
                pid=r.get("pid"),
                native_eval_chunks_per_forward=r.get("native_eval_chunks_per_forward"),
            )
            for r in measured["runs"]
        },
        qualified_runtime_configs=work.get("configs", {}),
        gpu_telemetry=[t for t in telemetry if t.get("stage") != "forward_completed"],
        gpu_monitor_available=bool(telemetry)
        and all(r.get("gpu_monitor_available", False) for r in measured["runs"]),
        concurrent_model_count=1,
        runner_selection=RUNNER,
        current_work_receipts_reference=ref(raw / "runtime-details.json"),
        runner_identity=dict(
            pid=os.getpid(), host=platform.node(), task_id=TASK, cli=CLI, runner_selection=RUNNER
        ),
        phase_timings_s=deepcopy(clock["phases"]),
        task_clock_reference=ref(raw / "clock.json"),
        task_timestamps=dict(
            started_at_utc=clock["utc"],
            ended_at_utc=datetime.now(UTC).isoformat(),
            wall_time_s=clock["boundary"] - clock["began"],
        ),
        duration_s=clock["boundary"] - clock["began"],
        health_run=health,
        gate_check_summary=checks,
        owned_statement_coverage=coverage,
        measurement_reference=ref(raw / "measurements.json"),
        source_references=work.get("source_references", []),
        native_references=work.get("native_references", []),
        code_references=[ref(ROOT / p) for p in [*OWNED, TEST, SPEC]],
        rows=rows,
        per_unit_rows=rows,
        formal_risk_guarantee_claimed=False,
        preconditions=dict(four_cells_required=True, frozen_public_cohort=True, fixed_context=2048),
        methodology="Four fresh leased GPU1 processes score matched public prompts. Compare signed logits, energy, and frozen head scores. Generate no tokens. Open no evaluator labels.",
    )


def replay_features(work: Json, runs: list[Json]) -> None:
    """Recompute features and frozen heads from authenticated full logits."""

    def verify(job: tuple[Json, Json]) -> None:
        row, item = job
        z = matrices(row)
        values = features(
            z["cond"].astype(np.float32),
            z["uncond"].astype(np.float32),
            item["tokens_cond"][item["answer_start"] :],
        )
        require(values == row["features"], "feature_replay_drift")
        p, decisions = predict(work, values)
        require(p == row["probabilities"] and decisions == row["decisions"], "head_replay_drift")

    jobs = [
        (row, item) for run in runs for row, item in zip(run["rows"], work["panel"], strict=True)
    ]
    with ThreadPoolExecutor(max_workers=4) as pool:
        for index, _ in enumerate(pool.map(verify, jobs)):
            if index % 10 == 0:
                progress(f"cold_replay_rows_{index + 1}/{len(jobs)}")


def replay(path: Path) -> Json:
    """Reject changed identity, evidence, operands, or signed aggregates."""
    progress("cold_replay_before")
    try:
        value = json.loads(path.read_bytes())
        require(
            value["reproducibility_checksum"]
            == canonical_hash({k: v for k, v in value.items() if k != "reproducibility_checksum"}),
            "checksum_drift",
        )
        require(
            all(
                value[k] == v
                for k, v in envelope().items()
                if k not in ("target_model", "inference_substrate_class")
            ),
            "identity_drift",
        )
        for r in [
            *value["source_references"],
            *value["code_references"],
            *value["sidecar_references"],
            value["measurement_reference"],
            value["task_clock_reference"],
        ]:
            require(sha256_file(Path(r["path"])) == r["sha256"], "evidence_hash_drift")
        work, measured, clock = (
            source(Path(value["root"])),
            read(value["measurement_reference"]),
            read(value["task_clock_reference"]),
        )
        if not measured["blocker"]:
            replay_features(work, measured["runs"])
            measured["reduction"] = reduce(work, measured["runs"])
        expected = build(
            work,
            measured,
            value["gate_check_summary"],
            value["owned_statement_coverage"],
            value["health_run"],
            clock,
            Path(value["task_clock_reference"]["path"]).parent,
        )
        require(
            all(
                value.get(k) == v
                for k, v in expected.items()
                if k not in ("runner_identity", "task_timestamps")
            ),
            "aggregate_drift",
        )
        return dict(passed=True, gate_policy=POLICY)
    except (OSError, ValueError, KeyError, TypeError) as error:
        return dict(passed=False, reason=str(error), gate_policy=POLICY)
    finally:
        progress("cold_replay_after")


def heartbeat(stop: Any) -> None:
    """Keep native loads and long reductions visible between item receipts."""
    while not stop.wait(45):
        progress("heartbeat")


def main(
    argv: list[str] | None = None, started: float | None = None, utc_origin: str | None = None
) -> int:
    """Measure first, run owned gates, replay outside checkout, then publish once."""
    began = time.monotonic() if started is None else started
    utc = datetime.now(UTC).isoformat() if utc_origin is None else utc_origin
    clock = baseline.new_clock(began, utc)
    progress("runner_entry")
    parser = argparse.ArgumentParser()
    parser.add_argument("--date", default="20261210")
    parser.add_argument("--output", type=Path, default=ROOT / "results" / (NAME + ".json"))
    parser.add_argument("--worker", type=Path)
    parser.add_argument("--replay", type=Path)
    args = parser.parse_args(argv)
    stop = threading.Event()
    thread = threading.Thread(target=heartbeat, args=(stop,), daemon=True)
    thread.start()
    try:
        if args.replay:
            result = replay(args.replay)
            print(json.dumps(result), flush=True)
            return int(not result["passed"])
        if args.worker:
            return int(
                worker(json.loads((args.worker / "work.json").read_bytes()), args.worker)["error"]
                is not None
            )
        if args.date != "20261210":
            parser.error("date must be 20261210")
        raw = args.output.parent / "raw" / NAME / str(time.time_ns())
        baseline.mark(clock, raw, "launch")
        work: Json = {}
        try:
            work = source(ROOT)
            baseline.mark(clock, raw, "input_load")
            progress("measurement_before")
            measured = measure(work, raw / "live", began + 3300)
            if not measured["blocker"]:
                require(time.monotonic() < began + 3300, "measurement_safety_deadline")
                measured["reduction"] = reduce(work, measured["runs"])
        except (OSError, ValueError, KeyError) as error:
            measured = dict(
                runs=[],
                completed_cells=[],
                cell_references=[],
                blocker="blocked_precondition_" + str(error),
            )
            progress(measured["blocker"])
        write_json(raw / "measurements.json", measured)
        baseline.mark(clock, raw, "measurement")
        progress("owned_gates_before")
        checks, coverage = qualify(raw / "checks", began + 4500)
        baseline.mark(clock, raw, "owned_gates")
        progress("owned_gates_after")
        health: Json = dict(ran=[], passed=[], failed=[], timeouts=[], affects_gate=False)
        candidate = raw / "candidate.json"
        publish(candidate, build(work, measured, checks, coverage, health, clock, raw))
        checks.append(
            command(
                "cold_replay",
                [sys.executable, "-I", str(ROOT / CLI), "--replay", str(candidate)],
                raw / "qa",
                min(900.0, max(0.01, began + 4500 - time.monotonic())),
            )
        )
        baseline.mark(clock, raw, "cold_replay")
        for name, arguments in (
            ("verifier_check", ["scripts/adversarial_verify.py", "--json", str(candidate)]),
            ("row_lint", ["scripts/verdict_row_consistency_lint.py", "--strict", str(candidate)]),
        ):
            receipt = command(name, [sys.executable, *arguments], raw / "qa", 180)
            if name == "verifier_check":
                report = receipt.get("verifier_report") or json.loads(
                    Path(receipt["stdout_reference"]["path"]).read_bytes()
                )
                receipt["passed"] = bool(report["reports"]) and all(
                    verifier_check(r, receipt["timed_out"], receipt["exit_code"])
                    for r in report["reports"]
                )
                receipt["verifier_report"] = report
            checks.append(receipt)
        baseline.mark(clock, raw, "artifact_gates")
        progress("post_gate_health_before")
        health = health_run(raw / "health", min(180.0, max(0.01, began + 4500 - time.monotonic())))
        baseline.mark(clock, raw, "health_run")
        progress("post_gate_health_after")
        progress("publication_before")
        baseline.mark(clock, raw, "publication")
        final = build(work, measured, checks, coverage, health, clock, raw)
        require(time.monotonic() < began + 4800, "publication_safety_deadline")
        publish(args.output, final)
        progress(
            final["honest_verdict"]
            + "_forwards="
            + str(final["total_live_forwards"])
            + "_coverage="
            + str(coverage["percent_covered"])
        )
        return int(not final["causal_factorial_shift_ready_score"])
    finally:
        stop.set()
        thread.join(timeout=1)
