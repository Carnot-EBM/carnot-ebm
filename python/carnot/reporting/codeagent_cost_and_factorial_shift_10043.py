"""REQ-REPORT-10043: measure service costs and matched configuration changes.

Supplied answers are scored without generation or evaluator annotations. A shared
context capacity removes a second runtime difference from the padding comparison.
"""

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

from coverage import Coverage
import numpy as np

from carnot.gpu_lease_phase_journal import GpuLease
from carnot.reporting.acl_admission_9986 import derive, pool, topk
from carnot.reporting.acl_logits_a_9983 import features as native_features
from carnot.reporting.acl_prospective_energy_9987 import portable_features, probability
from carnot.reporting.complete_cost_worker_v822 import Meter
from carnot.reporting.current_work_receipt import (
    atomic_json as write_json,
    build_current_work_receipt,
    canonical_hash,
    sha256_file,
)
from carnot.reporting.halueval_admission_9788 import read, ref, require
from carnot.reporting.mmlupro_admission_9957 import trace_values
from carnot.reporting.pad1024_runtime_worker_9981 import telemetry as gpu_sample
from carnot.reporting.pad512_runtime_runner_9774 import command as run_command
from carnot.reporting.truthfulqa_admission_10025 import symmetric_cgm
from carnot.reporting.acl_logits_a_9983 import prepare as codeagent_tokenize
from carnot.reporting.truthfulqa_logits_a_10022 import prepare as tokenize
from carnot.reporting.codeagent_shifted_self_learning_10041 import (
    drive,
    martingale_shadows,
    prepare as online_prepare,
    shadows,
    ocp_shadows,
    source as online_source,
)
from carnot.reporting.wiki_complete_cost_10015 import (
    cost_summaries,
    external_map as prior_external_map,
    health_run,
    verifier_check,
)
from carnot.testing.code_importers import code_importers

Json = dict[str, Any]
ROOT = Path(__file__).resolve().parents[3]
EXPERIMENT, TASK, MILESTONE = (
    10043,
    "exp10043-codeagent-cost-and-factorial-shift",
    "2026.12.846",
)
NAME = "experiment_10043_v846_codeagent_cost_and_factorial_shift"
CLI = f"scripts/experiments/{NAME}.py"
TEST = "tests/python/test_v846_codeagent_cost_and_factorial_shift_10043.py"
SPEC = "openspec/capabilities/v846-codeagent-cost-and-factorial-shift-10043/spec.md"
OWNED = ["python/carnot/reporting/codeagent_cost_and_factorial_shift_10043.py", CLI]
POLICY, RUNNER = "current_milestone_only_v1", "single_gpu_leased_gpu1"
MODEL_HASH = "sha256:7e78da5d7e3ae28d178121f58646953305f3e5bd3cb46f4a75584e8b6c6fe169"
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
PINS = {
    "results/experiment_9774_v826_pad512_runtime_determinism.json": "sha256:d25229b4ebebdb83998ef2aedbed2b5f46595c02ef49b69e629310792e8912d7",
    "results/experiment_9981_v842_pad1024_runtime_determinism.json": "sha256:dce10001e92f01918b52566cf24611fdc34be3d2856e06ed985c5b1f7cd1a4ff",
    "results/experiment_10020_v845_truthfulqa_cohort_authority.json": "sha256:4cc8bf31d6c0e5c548dbcbaa54c05b33b8d1d7b41b164147b87df293e37d210c",
    "results/experiment_10026_v845_truthfulqa_prospective_energy.json": "sha256:98afe89d201d6e46fab8fd6e480aae4a460c97b79ed18cca073e140aac8497c6",
    "results/experiment_10029_v845_truthfulqa_complete_cost_and_pad_shift.json": "sha256:f74cbcf573128f2170f5eb85c9736170f54d48e6945ef332de41c9885ccc8970",
    "results/experiment_10034_v846_codeagent_cohort_authority.json": "sha256:6bf942cf4b03f02503bc93e31e71aac36c7b858cc0751554b420231bf4b11abb",
    "results/experiment_10040_v846_codeagent_prospective_energy.json": "sha256:45340dab735b6c518d020074878da4255ab923d3fd5fe405329d7d8a16bd43ec",
    "results/experiment_10041_v846_codeagent_shifted_self_learning.json": "sha256:909283a41ed4602f219085b7f936ad54972631502bcaf97fb7141e58b84f92ad",
}


_LOGITS_HASHES: dict[str, str] = {}


def write_logits(path: Path, matrices: dict[str, Any]) -> None:
    """Save logits, or only hash them when CARNOT_LOGITS_RETENTION=hash_only.

    The hash is of the same npz bytes, so receipts stay comparable.
    Default stays "full": drift analyses re-read the files.
    """
    if os.environ.get("CARNOT_LOGITS_RETENTION", "full") != "hash_only":
        np.savez(path, **matrices)
        return
    import hashlib
    import io

    buffer = io.BytesIO()
    np.savez(buffer, **matrices)
    _LOGITS_HASHES[str(path.resolve())] = hashlib.sha256(buffer.getbuffer()).hexdigest()


def logits_ref(path: Path) -> dict[str, Any]:
    digest = _LOGITS_HASHES.get(str(path.resolve()))
    if digest is None:
        return ref(path)
    return dict(path=str(path.resolve()), sha256=digest, retained=False)


def progress(phase: str) -> None:
    """Keep long native operations visible to the supervising process."""
    print("[exp10043] " + phase, flush=True)


def envelope() -> Json:
    """Bind each receipt to the current task and frozen model bytes."""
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


def new_clock(began: float, utc: str) -> Json:
    """Use only the entrypoint's actual monotonic and UTC origins."""
    return dict(began=began, utc=utc, boundary=began, phases={})


def mark(clock: Json, raw: Path, name: str) -> None:
    """Append a closed interval without rewriting earlier measurements."""
    require(name not in clock["phases"], "duplicate_phase")
    end = time.monotonic()
    clock["phases"][name] = dict(
        start_monotonic_s=clock["boundary"], end_monotonic_s=end, duration_s=end - clock["boundary"]
    )
    clock["boundary"] = end
    write_json(raw / "clock.json", clock)
    progress(name + "_after")


def source(root: Path) -> Json:
    """Authenticate public cohorts, frozen heads and released training state only."""
    progress("Exp9774_9981_10020_10026_10029_10034_10040_10041_authentication_before")
    refs = [dict(path=str(root / p), sha256=h) for p, h in PINS.items()]
    values = [read(r) for r in refs]
    require(
        [v["experiment_id"] for v in values]
        == [9774, 9981, 10020, 10026, 10029, 10034, 10040, 10041],
        "source_identity",
    )
    runtime512, runtime1024, truth_authority, truth_heads, prior, authority, frozen, shifted = (
        values
    )

    def load(r: Json) -> Any:
        refs.append(r)
        return read(r)

    configs = {
        "native": deepcopy(runtime1024["qualified_runtime_config_pad1024"]),
        "C0": deepcopy(prior["qualified_runtime_configs"]["512"]),
        "C2": deepcopy(prior["qualified_runtime_configs"]["1024"]),
    }
    require(
        configs["native"]["llama_kwargs"]["n_ctx"] == 1024
        and configs["native"]["pad_length"] == 1024,
        "native_runtime_drift",
    )
    require(
        configs["C0"]
        == dict(
            runtime512["qualified_runtime_config_pad512"],
            llama_kwargs=dict(
                runtime512["qualified_runtime_config_pad512"]["llama_kwargs"], n_ctx=2048
            ),
        ),
        "retained_runtime_drift",
    )
    configs["C1"] = deepcopy(configs["C0"])
    configs["C1"]["llama_kwargs"].update(n_batch=1024, n_ubatch=1024)
    require(
        configs["C1"]["llama_kwargs"] == configs["C2"]["llama_kwargs"]
        and configs["C0"]["env_vars"] == configs["C2"]["env_vars"],
        "factorial_confound",
    )
    cohorts = []
    for auth, heads, role, size in [
        (authority, frozen, "TEST180", 180),
        (truth_authority, truth_heads, "TEST300", 300),
    ]:
        seal = load(heads["prediction_seal_reference"])
        require(seal[role.lower() + "_label_access_count"] == 0, "evaluator_exposure")
        public = load(auth["public_roster_reference"])["rows"]
        require(
            auth["public_roster_reference"] == heads["source_references"]["roster"],
            "roster_binding_drift",
        )
        panel = [r for r in public if r["static_role"] == role]
        static = load(heads["source_references"]["static"])["splits"][role]["rows"]
        predictions = [
            r for r in load(heads["full_prediction_reference"])["rows"] if r["static_role"] == role
        ]
        require(
            len(panel) == size
            and [r["item_id"] for r in panel]
            == [r["item_id"] for r in static]
            == [r["item_id"] for r in predictions],
            "cohort_drift",
        )
        cohort = dict(
            panel=panel[:100],
            test_features=static[:100],
            fitted=load(heads["fitted_heads_reference"]),
            expected={
                r["item_id"]: {a: v["probability"] for a, v in r["arms"].items()}
                for r in predictions
            },
        )
        cohort["fitted"]["policies"] = {
            arm: {lane: {"targets": policy[lane]["targets"]} for lane in ("fst_cp", "ecrc")}
            for arm, policy in cohort["fitted"]["policies"].items()
        }
        cohort["expected_decisions"] = {
            r["item_id"]: predict(cohort, r["features"])[1] for r in static
        }
        cohorts.append(cohort)
    codeagent, truth = cohorts
    require(
        len(truth["fitted"]["heads"]) == 24 and len(codeagent["fitted"]["heads"]) == 25,
        "head_inventory",
    )
    measured = load(prior["measurement_reference"])
    prior_runs = [measured["runs"][0], measured["runs"][3]]
    require(
        all(
            [r["item_id"] for r in run["rows"]] == [r["item_id"] for r in truth["panel"]]
            for run in prior_runs
        ),
        "prior_cohort_drift",
    )
    online_seal = load(shifted["online_seal_reference"])
    checkpoint = load(online_seal["checkpoint_references"][0])
    require(
        checkpoint["sha256"] == canonical_hash(checkpoint["state"])
        and len(checkpoint["state"]["outcomes"]) == 180,
        "released_state_drift",
    )
    progress("Exp9774_9981_10020_10026_10029_10034_10040_10041_authentication_after")
    return dict(
        codeagent,
        root=str(root),
        truthfulqa=truth,
        configs=configs,
        original_configs=deepcopy(configs),
        prior_runs=prior_runs,
        online_state=checkpoint["state"],
        online_work=load(online_seal["work_reference"]),
        pad_token_id=runtime1024["work"]["pad_token_id"],
        native_references=[
            dict(path=configs["native"]["llama_kwargs"]["model_path"], sha256=MODEL_HASH),
            *runtime1024["work"]["native_libraries"],
        ],
        source_references=refs,
    )


def prepare(model: Any, item: Json, work: Json, pad: int) -> Json:
    """Retokenize public prompts before padding exact int32 operands."""
    require(max(len(item["tokens_cond"]), len(item["tokens_uncond"])) <= pad, "padding_overflow")
    (codeagent_tokenize if "context" in item else tokenize)(model, item)
    return {
        m: np.asarray(
            item["tokens_" + m] + [work["pad_token_id"]] * (pad - len(item["tokens_" + m])),
            dtype=np.int32,
        ).tolist()
        for m in ["cond", "uncond"]
    }


def features(c: Any, u: Any, tokens: list[int]) -> Json:
    """Recompute the admission's designs from full live vocabulary rows."""
    value = native_features(c, u, tokens)
    signals = trace_values(value)
    designs, _ = derive(signals, topk(value), tokens)
    designs.update(portable_features(signals))
    paired = symmetric_cgm(signals, topk(value), tokens)
    mask = np.asarray(paired["available_mask"])
    for target, field in [
        ("cgm_semantic_energy", "energy_margin_t"),
        ("cgm_prob_control", "probability_control_t"),
    ]:
        designs[target] = pool(np.asarray(paired[field])[mask] if mask.any() else np.array([0.0]))
    return designs


def predict(work: Json, values: Json) -> tuple[Json, Json]:
    """Apply frozen heads and CAL216 policies without reading outcomes."""
    probabilities = {
        a: float(probability(h, [dict(features=values)])[0])
        for a, h in work["fitted"]["heads"].items()
    }
    decisions = {
        a: {
            lane: {
                alpha: "accept" if t["threshold"] is not None and p <= t["threshold"] else "abstain"
                for alpha, t in policy[lane]["targets"].items()
            }
            for lane in ["fst_cp", "ecrc"]
        }
        for a, p in probabilities.items()
        for policy in [work["fitted"]["policies"][a]]
    }
    return probabilities, decisions


def worker(work: Json, raw: Path, process: int) -> Json:
    """Own one leased model and release it after success or native failure."""
    import llama_cpp

    pad, config = work["pad"], work["config"]
    result: Json = dict(
        envelope(),
        process=process,
        cell=work["cell"],
        config=config,
        pid=os.getpid(),
        pad_length=pad,
        rows=[],
        error=None,
        forward_count=0,
        gpu_telemetry=[],
        phase_timings_s=[],
        model_load_s=None,
        cache_construction_s=None,
        concurrent_model_count=1,
        runner_selection=RUNNER,
        loaded_model=work["native_references"][0],
        prep_arm="reused" if process == 1 else "uncached",
    )
    worker_started = time.monotonic_ns()
    events: list[Json] = []
    model: Any = None
    lease: Any = None

    def call(name: str, fn: Any, *args: Any, **kwargs: Any) -> Any:
        began = time.monotonic()
        event = dict(
            call_id=str(len(events)),
            operation=name,
            scope="current",
            transport="owned_runtime",
            run_id=raw.name,
            owner_pid=os.getpid(),
        )
        events.append(dict(event, state="attempted", monotonic_ns=time.monotonic_ns()))
        status = "failed"
        try:
            value = fn(*args, **kwargs)
            status = "completed"
            return value
        finally:
            events.append(dict(event, state=status, monotonic_ns=time.monotonic_ns()))
            end = time.monotonic()
            result["phase_timings_s"].append(
                dict(
                    phase=name, start_monotonic_s=began, end_monotonic_s=end, duration_s=end - began
                )
            )

    def sample(stage: str) -> Json:
        v = dict(
            call("telemetry", gpu_sample, 1),
            task_id=TASK,
            experiment_id=EXPERIMENT,
            pid=os.getpid(),
            runner_selection=RUNNER,
            concurrent_model_count=1,
            stage=stage,
        )
        result["gpu_telemetry"].append(v)
        require(v["status"] == "measured" and v["index"] == 1, "gpu1_monitor_unavailable")
        return v

    try:
        require(
            llama_cpp.llama_supports_gpu_offload()
            and all(os.environ.get(k) == v for k, v in config["env_vars"].items()),
            "native_environment",
        )
        gpu = sample("before_load")
        require(gpu["free_mb"] >= 18000, "insufficient_vram")
        lease = call(
            "lease",
            GpuLease.acquire,
            runtime_dir=os.environ.get("CARNOT_GPU_LEASE_RUNTIME_DIR", "/tmp/carnot-gpu-leases"),
            task_id=TASK,
            device_uuid=gpu["uuid"],
            expected_model=config["llama_kwargs"]["model_path"],
            vram_before_mb=gpu["used_mb"],
            ttl_s=3400,
        )
        result["lease_owner"] = lease.owner_receipt()
        lease.transition("admitted")
        lease.transition("loading")
        progress(f"process_{process}_pad{pad}_model_load_before")
        model = call("model_load", llama_cpp.Llama, **config["llama_kwargs"])
        result["model_load_s"] = result["phase_timings_s"][-1]["duration_s"]
        progress(f"process_{process}_pad{pad}_model_load_after")
        require(
            model.metadata.get("general.architecture") == "qwen35"
            and model.token_eos() == work["pad_token_id"],
            "model_identity",
        )
        lease.transition("resident", vram_mb=sample("resident")["used_mb"])
        lease.transition("inferencing")
        progress(f"process_{process}_shared_prep_ab_before")
        cache = {}
        began = time.monotonic()
        for item in work["panel"]:
            cache[item["item_id"]] = call("cache_construction", prepare, model, item, work, pad)
        result["cache_construction_s"] = time.monotonic() - began
        for index, item in enumerate(work["panel"]):
            require(time.monotonic() < work["deadline"], "measurement_deadline")
            meter = Meter()
            prepared, costs = {}, {}
            for arm in ["uncached", "reused"] if index % 2 == 0 else ["reused", "uncached"]:
                before = time.monotonic()
                prepared[arm] = (
                    call("preparation", prepare, model, item, work, pad)
                    if arm == "uncached"
                    else call("preparation", deepcopy, cache[item["item_id"]])
                )
                costs[arm] = time.monotonic() - before
            require(prepared["uncached"] == prepared["reused"], "preparation_drift")
            tensors = prepared["reused" if process == 1 else "uncached"]
            began = time.monotonic()
            matrices = {}
            for mode, suffix in [("cond", ""), ("uncond", "_uncond")]:
                progress(f"process_{process}_item_{index}_forward_{mode}_before")

                def evaluate() -> Any:
                    model.reset()
                    llama_cpp.llama_memory_clear(llama_cpp.llama_get_memory(model._ctx.ctx), True)
                    model.eval(tensors[mode])
                    z = np.asarray(
                        model.scores[
                            item["answer_start" + suffix] - 1 : len(item["tokens_" + mode])
                        ],
                        dtype=np.float32,
                    ).copy()
                    require(np.isfinite(z).all(), "nonfinite_logits")
                    return z

                matrices[mode] = meter.call("inference", call, "forward", evaluate)
                result["forward_count"] += 1
                sample("forward_completed")
                lease.heartbeat()
                progress(f"process_{process}_item_{index}_forward_{mode}_after")
            tokens = item["tokens_cond"][item["answer_start"] :]
            values = meter.call(
                "statistics",
                call,
                "statistics",
                features,
                matrices["cond"],
                matrices["uncond"],
                tokens,
            )
            p, decisions = meter.call("item_heads", call, "item_heads", predict, work, values)
            path = raw / f"logits-{index:03}.npz"
            meter.call("output", call, "logits_write", write_logits, path, matrices)
            clocks = dict(meter.clocks, preparation=costs["reused" if process == 1 else "uncached"])
            clocks["orchestration"] = time.monotonic() - began - sum(meter.clocks.values())
            row = dict(
                item_id=item["item_id"],
                features=values,
                probabilities=p,
                decisions=decisions,
                component_clocks_s=clocks,
                complete_clock_s=sum(clocks.values()),
                uncached_preparation_s=costs["uncached"],
                reused_preparation_s=costs["reused"],
                prep_tensor_equal=True,
                tensor_sha256=canonical_hash(tensors),
                logits_reference=logits_ref(path),
            )
            result["rows"].append(row)
            if (index + 1) % 20 == 0:
                progress(f"process_{process}_items_{index + 1}/{len(work['panel'])}")
        progress(f"process_{process}_shared_prep_ab_after")
    except Exception as error:
        result["error"] = type(error).__name__ + ":" + str(error)
        progress("worker_error_" + result["error"])
    finally:
        progress(f"process_{process}_unload_before")
        if model is not None:
            call("model_unload", model.close)
        if lease is not None:
            if lease.document["phase"] in ("resident", "inferencing"):
                lease.transition("unloading")
                lease.transition(
                    "validating",
                    vram_mb=sample("unloaded")["used_mb"],
                    exit_code=int(result["error"] is not None),
                    unload_observed=True,
                )
            lease.transition("terminal_blocked" if result["error"] else "terminal_complete")
            result["lease_release"] = lease.release()
            lease.close()
        result["gpu_monitor_available"] = bool(result["gpu_telemetry"])
        result["current_work_receipt"] = build_current_work_receipt(
            run_id=raw.name,
            owner_pid=os.getpid(),
            events=[e for e in events if e["operation"] in ("model_load", "forward")],
            inference_substrate="live_gpu1_frozen_gguf_dual_teacher_forcing",
            inference_substrate_class="model_load_no_generation",
            execution_venue="host_gpu1",
            inference_substrate_details=dict(generated_tokens=0),
            started_monotonic_ns=worker_started,
            ended_monotonic_ns=time.monotonic_ns(),
        )
        write_json(raw / "runtime.json", result)
        progress(f"process_{process}_unload_after")
    return result


def command(name: str, argv: list[str], raw: Path, timeout: float) -> Json:
    """Retain child output and kill the whole child group at its safety limit."""
    progress(name + "_before")
    result = run_command(name, argv, raw, timeout)
    progress(name + "_after")
    return result


def measure(work: Json, raw: Path, deadline: float) -> list[Json]:
    """Authenticate native bytes and execute six fresh sequential GPU1 children."""
    for r in work["native_references"]:
        progress("native_hash_before_" + Path(r["path"]).name)
        require(sha256_file(Path(r["path"])) == r["sha256"], "native_hash_drift")
        progress("native_hash_after_" + Path(r["path"]).name)
    runs = []
    for process in range(6):
        cell = "A" + str(process) if process < 3 else "C" + str(process - 3)
        config = work["configs"]["native" if process < 3 else cell]
        cohort = work if process < 3 else work["truthfulqa"]
        current = {k: cohort[k] for k in ("panel", "fitted")}
        current.update({k: work[k] for k in ("pad_token_id", "native_references")})
        child = raw / str(process)
        write_json(
            child / "work.json",
            dict(
                current,
                process=process,
                cell=cell,
                config=config,
                pad=config["pad_length"],
                deadline=deadline,
            ),
        )
        progress(cell + "_GPU1_before")
        receipt = command(
            f"gpu1_process_{process}",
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
        require(
            receipt["passed"] and run["error"] is None, "gpu_process_failed:" + str(run["error"])
        )
        runs.append(run)
        progress(cell + "_GPU1_after")
    return runs


def adapt(work: Json, raw: Path) -> Json:
    """Replay released training updates without reopening any annotation source."""
    progress("adaptation_overhead_before")
    meter = Meter()
    current = meter.call("preparation", online_prepare, online_source(Path(work["root"])))

    def reader(reference: Json, rows: list[Json], role: str) -> Json:
        require(
            role == "TRAIN180" and all(r["static_role"] == role for r in rows),
            "forbidden_label_role",
        )
        return {r["item_id"]: work["online_state"]["outcomes"][r["item_id"]] for r in rows}

    with patch("carnot.reporting.codeagent_shifted_self_learning_10041.read_labels", reader):
        state = meter.call("KAN_CL", drive, current, raw / "learning")
    before = canonical_hash(state)
    tracks = meter.call("PACE", shadows, current, state)
    tracks["martingales"] = meter.call("SLICE_eCRC", martingale_shadows, current, state)
    tracks["OCP"] = meter.call("OCP", ocp_shadows, current, state)
    saved = json.loads((raw / "learning/state.json").read_bytes())
    result = dict(
        completed_blocks=state["block"],
        released_count=len(state["outcomes"]),
        label_access_count=0,
        evaluator_vault_opened=False,
        readback_exact=saved["sha256"] == canonical_hash(state) and saved["state"] == state,
        noninterference=before == canonical_hash(state),
        component_clocks_s=meter.clocks,
        complete_clock_s=sum(meter.clocks.values()),
        state_reference=ref(raw / "learning/state.json"),
        guard_tracks=tracks,
        scope="Released TRAIN180 CPU adaptation and diagnostic guards; no efficacy claim",
    )
    write_json(raw / "adaptation.json", result)
    progress("adaptation_overhead_after")
    return result


def contrast(left: Json, right: Json, fitted: Json) -> Json:
    """Compare authenticated matched rows and retain the population of each median."""
    require(bool(left["rows"]) and len(left["rows"]) == len(right["rows"]), "contrast_population")
    items = []
    for a, b in zip(left["rows"], right["rows"], strict=True):
        require(a["item_id"] == b["item_id"], "pair_identity_drift")
        matrices = []
        for row in (a, b):
            r = row["logits_reference"]
            require(sha256_file(Path(r["path"])) == r["sha256"], "logits_hash_drift")
            with np.load(r["path"], allow_pickle=False) as z:
                matrices.append({m: z[m] for m in ("cond", "uncond")})
        require(
            all(np.isfinite(z).all() for matrix in matrices for z in matrix.values()),
            "nonfinite_comparison",
        )
        if all(np.array_equal(matrices[0][m], matrices[1][m]) for m in ("cond", "uncond")):
            maximum = median = 0.0
        else:
            delta = np.concatenate(
                [
                    (np.asarray(matrices[1][m], dtype=np.float64) - matrices[0][m]).ravel()
                    for m in ("cond", "uncond")
                ]
            )
            require(np.isfinite(delta).all(), "nonfinite_comparison")
            maximum, median = float(np.max(np.abs(delta))), float(np.median(np.abs(delta)))
        items.append(
            dict(
                item_id=a["item_id"],
                max_abs_logit_diff=maximum,
                median_abs_logit_diff=median,
                energy_diff=(
                    np.asarray(b["features"]["localized_contrastive_energy"])
                    - np.asarray(a["features"]["localized_contrastive_energy"])
                ).tolist(),
                probability_diff={
                    h: b["probabilities"][h] - a["probabilities"][h] for h in fitted["heads"]
                },
            )
        )
    decisions = []
    for arm in fitted["heads"]:
        for lane in ("fst_cp", "ecrc"):
            for alpha in fitted["policies"][arm][lane]["targets"]:
                pairs = [
                    (a["decisions"][arm][lane][alpha], b["decisions"][arm][lane][alpha])
                    for a, b in zip(left["rows"], right["rows"], strict=True)
                ]
                flips = sum(a != b for a, b in pairs)
                decisions.append(
                    dict(
                        arm=arm,
                        policy=lane,
                        alpha=alpha,
                        flip_count=flips,
                        flip_rate=flips / len(pairs),
                        transitions={
                            a + "->" + b: sum(p == (a, b) for p in pairs)
                            for a in ("accept", "abstain")
                            for b in ("accept", "abstain")
                        },
                    )
                )
    energy = [abs(v) for r in items for v in r["energy_diff"]]
    probabilities = [abs(v) for r in items for v in r["probability_diff"].values()]
    return dict(
        matched_item_count=len(items),
        max_abs_logit_diff=max(r["max_abs_logit_diff"] for r in items),
        median_abs_logit_diff=float(np.median([r["median_abs_logit_diff"] for r in items])),
        median_per_item_max_abs_logit_diff=float(
            np.median([r["max_abs_logit_diff"] for r in items])
        ),
        max_abs_energy_diff=max(energy),
        median_abs_energy_diff=float(np.median(energy)),
        max_abs_probability_diff=max(probabilities),
        median_abs_probability_diff=float(np.median(probabilities)),
        median_basis=dict(
            logits="median of item medians over both full vocabulary matrices",
            energy="all item localized-energy design coordinates",
            probability="all matched item-head probabilities",
        ),
        per_head_probability_summary={
            h: dict(
                max_abs_diff=max(abs(r["probability_diff"][h]) for r in items),
                median_abs_diff=float(np.median([abs(r["probability_diff"][h]) for r in items])),
            )
            for h in fitted["heads"]
        },
        per_item_rows=items,
        decision_rows=decisions,
    )


def factorial(work: Json, cells: list[Json]) -> Json:
    """Decompose the requested three-cell path without inventing a fourth cell."""
    if len(cells) != 3:
        return dict(
            matched_item_count=0,
            pure_batch_kernel_effect_identified=False,
            pure_padding_effect_identified=False,
            cross_milestone_max_abs_drift={},
        )
    progress("factorial_decomposition_before")
    fitted = work["truthfulqa"]["fitted"]
    batch, padding, joint = [
        contrast(cells[i], cells[j], fitted) for i, j in ((0, 1), (1, 2), (0, 2))
    ]
    drift = {
        name: contrast(prior, current, fitted)["max_abs_logit_diff"]
        for name, prior, current in zip(
            ("C0", "C2"), work["prior_runs"], (cells[0], cells[2]), strict=True
        )
    }
    residuals = []
    for rows in zip(*(c["rows"] for c in cells), strict=True):
        values = []
        for row in rows:
            with np.load(row["logits_reference"]["path"], allow_pickle=False) as z:
                values.append({m: np.asarray(z[m], dtype=np.float64) for m in ("cond", "uncond")})
        residuals.append(
            max(
                float(
                    np.max(
                        np.abs(
                            (values[2][m] - values[0][m])
                            - (values[1][m] - values[0][m])
                            - (values[2][m] - values[1][m])
                        )
                    )
                )
                for m in ("cond", "uncond")
            )
        )
    p_residual = max(
        abs(j["probability_diff"][h] - b["probability_diff"][h] - p["probability_diff"][h])
        for b, p, j in zip(
            batch["per_item_rows"], padding["per_item_rows"], joint["per_item_rows"], strict=True
        )
        for h in fitted["heads"]
    )
    e_residual = max(
        abs(j - b - p)
        for rb, rp, rj in zip(
            batch["per_item_rows"], padding["per_item_rows"], joint["per_item_rows"], strict=True
        )
        for b, p, j in zip(rb["energy_diff"], rp["energy_diff"], rj["energy_diff"], strict=True)
    )
    progress("factorial_decomposition_after")
    return dict(
        matched_item_count=batch["matched_item_count"],
        pure_batch_kernel_effect=batch,
        pure_padding_length_effect=padding,
        joint_effect=joint,
        cross_milestone_max_abs_drift=drift,
        pure_batch_kernel_effect_identified=True,
        pure_padding_effect_identified=True,
        factorial_interaction_identified=False,
        interaction_residual=dict(
            max_abs_logit_residual=max(residuals),
            max_abs_probability_residual=p_residual,
            max_abs_energy_residual=e_residual,
            interpretation="Pointwise telescoping identity, not a factorial interaction estimate",
        ),
        missing_cell=dict(L_pad=1024, n_batch=512, n_ubatch=512, n_ctx=2048),
        identification_scope="Batch configuration effect conditional on pad512; padding effect conditional on batch1024. Three cells cannot identify unconditional main effects or a 2x2 interaction; no kernel-level mechanism proven.",
        fixed_n_ctx=2048,
        frozen_controls=[
            "model",
            "weights",
            "tokenizer",
            "prompts",
            "cohort",
            "heads",
            "CAL216",
            "seed",
            "n_ctx",
        ],
        label_access_count=0,
        generated_tokens=0,
        evaluator_vault_opened=False,
        formal_risk_guarantee_claimed=False,
        references=[
            "https://arxiv.org/abs/2610.28937",
            "https://arxiv.org/abs/2608.01460",
            "https://arxiv.org/abs/2611.06977",
            "https://arxiv.org/abs/2608.14376",
        ],
    )


def reduce(work: Json, runs: list[Json]) -> tuple[Json, Json]:
    """Measure CodeAgent reproducibility and the matched TruthfulQA contrasts."""
    native = runs[:3]
    rows = [r for run in native for r in run["rows"]]
    pairs = [
        (r, b) for run in native[1:] for r, b in zip(run["rows"], native[0]["rows"], strict=True)
    ]
    comparisons = [contrast(native[0], run, work["fitted"]) for run in native[1:]]
    tensors_equal = (
        bool(rows)
        and all(r["prep_tensor_equal"] for r in rows)
        and all(r["tensor_sha256"] == b["tensor_sha256"] for r, b in pairs)
    )
    reduced = dict(
        cross_process_max_abs_drift=max(
            (c["max_abs_logit_diff"] for c in comparisons), default=None
        ),
        max_cross_process_prob_diff=max(
            (
                abs(v - b["probabilities"][h])
                for r, b in pairs
                for h, v in r["probabilities"].items()
            ),
            default=None,
        ),
        native_max_abs_prob_diff=max(
            (
                abs(v - work["expected"][r["item_id"]][h])
                for r in rows
                for h, v in r["probabilities"].items()
            ),
            default=None,
        ),
        native_decision_parity_rate=sum(
            r["decisions"] == work["expected_decisions"][r["item_id"]] for r in rows
        )
        / len(rows)
        if rows
        else 0.0,
        all_prep_tensors_equal=tensors_equal,
        shared_prep_ab_max_abs_diff=0.0 if tensors_equal else None,
    )
    return reduced, factorial(work, runs[3:])


def scores(
    work: Json,
    measured: Json,
    checks: list[Json],
    coverage: Json,
    reduced_shift: tuple[Json, Json] | None = None,
) -> Json:
    """Gate current code checks and integrity, keeping timing and health separate."""
    reduced, shift = reduce(work, measured["runs"]) if reduced_shift is None else reduced_shift
    qa = (
        bool(checks)
        and REQUIRED <= {r["name"] for r in checks if r["passed"]}
        and all(r["passed"] for r in checks)
    )
    qa = qa and coverage.get("percent_covered") == 100.0 and coverage.get("excluded") == 0
    runs, adaptation = measured["runs"], measured["adaptation"]
    ids = [r["item_id"] for r in work["panel"]]
    truth_ids = [r["item_id"] for r in work["truthfulqa"]["panel"]]
    integrity = (
        len(runs) == 6
        and len({r["pid"] for r in runs}) == 6
        and len(ids) == 100
        and all(
            run["error"] is None
            and run["forward_count"] == 200
            and [r["item_id"] for r in run["rows"]] == (ids if run["process"] < 3 else truth_ids)
            and run["config"]
            == work["configs"]["native" if run["process"] < 3 else "C" + str(run["process"] - 3)]
            and run["cell"]
            == ("A" + str(run["process"]) if run["process"] < 3 else "C" + str(run["process"] - 3))
            and run["label_access_count"] == run["generated_tokens"] == 0
            and run["evaluator_vault_opened"] is False
            and run["lease_release"]["released"]
            and run["lease_owner"]["task_id"] == TASK
            and run["loaded_model"] == work["native_references"][0]
            and run["task_id"] == TASK
            and run["concurrent_model_count"] == 1
            and run["runner_selection"] == RUNNER
            and run["gpu_monitor_available"]
            and bool(run["gpu_telemetry"])
            and all(
                t["task_id"] == TASK
                and t["pid"] == run["pid"]
                and t["index"] == 1
                and t["status"] == "measured"
                for t in run["gpu_telemetry"]
            )
            for run in runs
        )
    )
    service = (
        qa
        and integrity
        and reduced["cross_process_max_abs_drift"] == 0.0
        and reduced["max_cross_process_prob_diff"] == 0.0
    )
    service = (
        service
        and reduced["all_prep_tensors_equal"]
        and reduced["native_decision_parity_rate"] == 1.0
    )
    service = (
        service
        and reduced["native_max_abs_prob_diff"] is not None
        and reduced["native_max_abs_prob_diff"] <= 1e-6
    )
    adapt_ok = (
        qa
        and adaptation["completed_blocks"] == 6
        and adaptation["released_count"] == 180
        and adaptation["readback_exact"]
        and adaptation["noninterference"]
        and adaptation["label_access_count"] == 0
    )
    causal = (
        qa
        and integrity
        and shift["matched_item_count"] == 100
        and shift["cross_milestone_max_abs_drift"] == {"C0": 0.0, "C2": 0.0}
    )
    return dict(
        service_cost_ready_score=int(bool(service)),
        adaptation_cost_ready_score=int(bool(adapt_ok)),
        cost_inventory_ready_score=int(bool(service and adapt_ok)),
        causal_factorial_shift_ready_score=int(bool(causal)),
    )


def external_map() -> list[Json]:
    """Map external operations without converting vendor claims into local evidence."""
    rows = prior_external_map()
    rows.append(
        dict(
            lead="Neuromorphic Constraint Compilation",
            source_url="https://arxiv.org/abs/2611.25352",
            verifier_operation="compile constraints into neuromorphic Ising dynamics",
            integration_gap="No matched local encoding, solver, precision or transfer benchmark",
            checked_on="2026-12-10",
            citation_status="primary_source_observed",
            evidence_class="external_operation_mapping_only",
            local_speedup_claim=False,
            local_speedup=None,
        )
    )
    rows.extend(
        [
            dict(
                lead="Accelerating Distributed Digital Ising Machines Nov2026",
                source_url="https://arxiv.org/abs/2611.23883",
                verifier_operation="separate compute, memory, synchronization and communication; overlap boundary exchange",
                integration_gap="No local distributed Ising solver or matched objective measured",
                citation_status="primary_source_observed",
            ),
            dict(
                lead="Nature Reviews Electrical Engineering Oct2026 probabilistic algorithms",
                source_url="https://www.nature.com/articles/s44287-026-00344-0",
                verifier_operation="Monte Carlo, annealing and variational sampling",
                integration_gap="No matched local sampling objective or hardware measured",
                citation_status="primary_source_search_observed_direct_open_failed",
            ),
            dict(
                lead="SPYRES",
                source_url="https://github.com/joshspeagle/spyres",
                verifier_operation="Differentiable Rust/Python/JAX stellar-model kernels",
                integration_gap="No matched local calibration, durable-state or transfer benchmark",
                citation_status="primary_source_observed",
            ),
            dict(
                lead="frankenjax",
                source_url="https://github.com/Dicklesworthstone/frankenjax",
                verifier_operation="Rust JAX transform semantics and differential conformance",
                integration_gap="Need exact basis, gradients, calibration, checkpoint and compilation accounting",
                citation_status="primary_source_observed",
            ),
        ]
    )
    observed_urls = {
        "https://arxiv.org/abs/2607.00170",
        "https://arxiv.org/abs/2602.15985",
        "https://arxiv.org/abs/2611.25352",
        "https://arxiv.org/abs/2611.23883",
        "https://github.com/Duchstf/KANELE",
        "https://github.com/srigas/jaxKAN",
        "https://github.com/joshspeagle/spyres",
        "https://github.com/Dicklesworthstone/frankenjax",
        "https://extropic.ai",
        "https://github.com/extropic-ai/thrml",
        "https://logicalintelligence.com/kona",
    }
    for row in rows:
        row["evidence_class"] = "external_operation_mapping_only"
        row["checked_on"] = "2026-12-10"
        row["local_speedup"] = None
        row["citation_status"] = (
            "primary_source_observed"
            if row["source_url"] in observed_urls
            else "retained_authenticated_lead"
        )
        row["verification_method"] = row["citation_status"]
        row["local_speedup_claim"] = False
        row["integration_gap"] = row["integration_gap"].replace("Wikipedia", "CodeAgent")
        if "Aleph" in row["lead"] or "Nature Reviews" in row["lead"]:
            row["citation_status"] = "retained_lead_current_web_access_failed"
            row["verification_method"] = row["citation_status"]
    return rows


def qualify(raw: Path, deadline: float) -> tuple[list[Json], Json]:
    """Run only owned code and discovered consumers with zero coverage exclusions."""
    raw.mkdir(parents=True, exist_ok=True)
    config = raw / "coverage.ini"
    config.write_text(
        "[run]\nparallel=true\npatch=subprocess, _exit\ninclude="
        + ",".join(str(ROOT / p) for p in OWNED)
        + "\n[report]\nexclude_lines=\n"
    )
    progress("ast_importers_before")
    consumers = code_importers(ROOT, OWNED, TEST)
    tests = sorted({TEST, *(p for p in consumers if p.startswith("tests/"))})
    checks = [
        dict(name="ast_importers", passed=all(p in tests for p in consumers), observed=consumers)
    ]
    progress("ast_importers_after")
    py = str(ROOT / ".venv/bin/python")
    jobs = [
        (
            "owned_pytest",
            [
                "env",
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
        (
            "coverage_combine",
            [
                py,
                "-m",
                "coverage",
                "combine",
                "--rcfile=" + str(config),
                "--data-file=" + str(raw / ".coverage"),
                str(raw),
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
        checks.append(
            command(name, argv, raw / "logs", min(240.0, max(0.01, deadline - time.monotonic())))
        )
    progress("owned_statement_coverage_before")
    cov = Coverage(data_file=str(raw / ".coverage"), config_file=str(config))
    cov.load()
    files: list[Json] = []
    for path in OWNED:
        _, statements, excluded, missing, _ = cov.analysis2(str(ROOT / path))
        files.append(
            dict(path=path, statements=len(statements), excluded=excluded, missing=missing)
        )
    total = sum(f["statements"] for f in files)
    missing_count = sum(len(f["missing"]) for f in files)
    coverage = dict(
        percent_covered=100.0 * (total - missing_count) / total if total else 0.0,
        excluded=sum(len(f["excluded"]) for f in files),
        per_file=files,
    )
    checks.append(
        dict(
            name="owned_statement_coverage",
            passed=bool(total) and missing_count == 0 and coverage["excluded"] == 0,
            observed=coverage,
        )
    )
    progress("owned_statement_coverage_after_" + str(coverage["percent_covered"]))
    return checks, coverage


def publish(path: Path, value: Json) -> None:
    """Seal exactly the published dictionary, including its complete identity."""
    value["reproducibility_checksum"] = canonical_hash(
        {k: v for k, v in value.items() if k != "reproducibility_checksum"}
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
    """Reduce measurements into a reviewable artifact without health affecting gates."""
    runs, adaptation = measured["runs"], measured["adaptation"]
    reduced, shift = reduce(work, runs)
    readiness = scores(work, measured, checks, coverage, (reduced, shift))
    costs = cost_summaries(runs[:3], adaptation)
    costs["cold_model_load_timings_s"] = [r["model_load_s"] for r in runs]
    complete = all(readiness.values())
    ended = datetime.now(UTC).isoformat()
    base = envelope()
    base["target_model"].update(
        inference_weights_loaded=True, inference_invoked=True, physical_gpu=1
    )
    return dict(
        base,
        **readiness,
        **reduced,
        **costs,
        root=work["root"],
        run_date="20261210",
        duration_s=clock["boundary"] - clock["began"],
        verdict_class="positive" if complete else "null",
        honest_verdict="complete_positive_v846_codeagent_service_and_causal_factorial_audit"
        if complete
        else "complete_null_v846_codeagent_service_and_causal_factorial_audit",
        benchmark_item_count=len(work["panel"]),
        total_live_forwards=sum(r["forward_count"] for r in runs),
        process_count=len(runs),
        concurrent_model_count=1,
        runner_selection=RUNNER,
        gpu_monitor_available=all(r["gpu_monitor_available"] for r in runs),
        gpu_telemetry=[t for r in runs for t in r["gpu_telemetry"]],
        current_work_receipts=[r.get("current_work_receipt", {}) for r in runs],
        causal_factorial_pad_vs_batch_summary=shift,
        pure_batch_kernel_effect_identified=shift.get("pure_batch_kernel_effect_identified", False),
        pure_padding_effect_identified=shift.get("pure_padding_effect_identified", False),
        formal_risk_guarantee_claimed=False,
        qualified_runtime_configs=work["configs"],
        retained_runtime_configs=work["original_configs"],
        context_capacity_control=dict(part_a_native_n_ctx=1024, part_b_fixed_n_ctx=2048),
        runner_identity=dict(
            pid=os.getpid(),
            host=platform.node(),
            task_id=TASK,
            cli=CLI,
            runner_selection=RUNNER,
            concurrent_model_count=1,
        ),
        phase_timing_basis="runner-entry append-only disjoint monotonic intervals; GPU subphases retained separately",
        phase_timings_s=deepcopy(clock["phases"]),
        gpu_phase_timings_s={str(r["process"]): r["phase_timings_s"] for r in runs},
        task_timestamps=dict(
            started_at_utc=clock["utc"],
            ended_at_utc=ended,
            wall_time_s=clock["boundary"] - clock["began"],
        ),
        task_clock_reference=ref(raw / "clock.json"),
        measurement_reference=ref(raw / "measurements.json"),
        code_references=[ref(ROOT / p) for p in [*OWNED, TEST, SPEC]],
        source_references=work["source_references"],
        native_references=work["native_references"],
        health_run=health,
        gate_check_summary=checks,
        owned_statement_coverage=coverage,
        external_hardware_rust_map=external_map(),
        rows=[
            dict(
                row_id="complete_service_and_matched_factorial",
                gate_policy=POLICY,
                absolute_metric=sum(r["forward_count"] for r in runs),
                verdict_class="positive" if complete else "null",
                **readiness,
                local_speedup_claim=False,
            )
        ],
        per_unit_rows=[
            dict(
                process=r["process"],
                pad_length=r["pad_length"],
                **{k: v for k, v in row.items() if k != "features"},
            )
            for r in runs
            for row in r["rows"]
        ],
        methodology="First100 CodeAgent TEST180, three native Exp9981 pad1024 children; first100 Exp10029 TruthfulQA TEST300, C0/C1/C2 at fixed n_ctx2048. Six fresh GPU1 children, 1200 memory-cleared forwards, no generation or annotations. Three-cell conditional path decomposition; full 2x2 interaction unidentifiable without fourth cell. Frozen Exp10040/10026 heads, TRAIN180 released adaptation guards; no formal risk or external hardware speed claim",
    )


def interrupted_artifact(
    work: Json,
    runs: list[Json],
    checks: list[Json],
    coverage: Json,
    health: Json,
    clock: Json,
    raw: Path,
    reason: str,
    interrupted_forwards: int,
) -> Json:
    """Keep genuine partial receipts without replacing missing work with prior runs."""
    completed = sum(r["forward_count"] for r in runs)
    readiness = dict.fromkeys(
        (
            "service_cost_ready_score",
            "adaptation_cost_ready_score",
            "cost_inventory_ready_score",
            "causal_factorial_shift_ready_score",
        ),
        0,
    )
    return dict(
        envelope(),
        **readiness,
        root=work["root"],
        verdict_class="null",
        honest_verdict="complete_null_measurement_safety_deadline_incomplete_C2",
        execution_blocker=reason,
        total_live_forwards=completed + interrupted_forwards,
        completed_cell_live_forwards=completed,
        interrupted_cell_completed_forward_receipts=interrupted_forwards,
        requested_live_forwards=1200,
        unreceipted_forward_may_have_started=True,
        cross_process_max_abs_drift=None,
        native_decision_parity_rate=None,
        shared_prep_ab_max_abs_diff=None,
        amdahl_ceiling_summary=[],
        complete_service_latency_summary=dict(measured=False, reason="reduction_not_completed"),
        adaptation_guard_overhead=dict(measured=False, reason="measurement_deadline"),
        causal_factorial_pad_vs_batch_summary=dict(
            measured=False,
            matched_item_count=0,
            pure_batch_kernel_effect_identified=False,
            pure_padding_effect_identified=False,
            factorial_interaction_identified=False,
            formal_risk_guarantee_claimed=False,
            evaluator_vault_opened=False,
            reason="C2 did not complete; no factorial closure claimed",
        ),
        pure_batch_kernel_effect_identified=False,
        pure_padding_effect_identified=False,
        formal_risk_guarantee_claimed=False,
        gpu_telemetry=[t for run in runs for t in run["gpu_telemetry"]],
        gpu_monitor_available=all(run["gpu_monitor_available"] for run in runs),
        concurrent_model_count=1,
        runner_selection=RUNNER,
        runner_identity=dict(pid=os.getpid(), host=platform.node(), task_id=TASK, cli=CLI),
        phase_timing_basis="Original runner-entry append-only clock; interrupted execution and CPU recovery",
        phase_timings_s=deepcopy(clock["phases"]),
        gpu_phase_timings_s={str(run["process"]): run["phase_timings_s"] for run in runs},
        task_timestamps=dict(
            started_at_utc=clock["utc"],
            ended_at_utc=datetime.now(UTC).isoformat(),
            wall_time_s=clock["boundary"] - clock["began"],
        ),
        duration_s=clock["boundary"] - clock["began"],
        task_clock_reference=ref(raw / "clock.json"),
        measurement_reference=ref(raw / "measurements.json"),
        code_references=[ref(ROOT / p) for p in [*OWNED, TEST, SPEC]],
        source_references=work["source_references"],
        native_references=work["native_references"],
        health_run=health,
        rows=[
            dict(
                row_id="interrupted_service_and_factorial",
                verdict_class="null",
                gate_policy=POLICY,
                **readiness,
            )
        ],
        per_unit_rows=[
            dict(process=run["process"], **{k: v for k, v in row.items() if k != "features"})
            for run in runs
            for row in run["rows"]
        ],
        owned_statement_coverage=coverage,
        gate_check_summary=checks,
        external_hardware_rust_map=external_map(),
    )


def replay_features(work: Json, runs: list[Json]) -> None:
    """Recompute each unique authenticated operand once within the replay budget."""
    jobs: dict[tuple[str, tuple[int, ...]], tuple[str, list[int]]] = {}
    rows = []
    for run in runs:
        current = work if run["process"] < 3 else work["truthfulqa"]
        require(
            run["config"]
            == work["configs"]["native" if run["process"] < 3 else "C" + str(run["process"] - 3)],
            "cell_config_drift",
        )
        for row, item in zip(run["rows"], current["panel"], strict=True):
            require(row["item_id"] == item["item_id"], "item_drift")
            reference = row["logits_reference"]
            require(
                sha256_file(Path(reference["path"])) == reference["sha256"], "logits_hash_drift"
            )
            tokens = item["tokens_cond"][item["answer_start"] :]
            key = reference["sha256"], tuple(tokens)
            jobs.setdefault(key, (reference["path"], tokens))
            rows.append((key, row, current))
            if len(rows) % 20 == 0:
                progress(f"cold_replay_authenticated_rows_{len(rows)}")

    def recompute(job: tuple[str, list[int]]) -> Json:
        with np.load(job[0], allow_pickle=False) as logits:
            return features(logits["cond"], logits["uncond"], job[1])

    values = {}
    with ThreadPoolExecutor(max_workers=8) as pool:
        for index, (key, value) in enumerate(
            zip(jobs, pool.map(recompute, jobs.values()), strict=True)
        ):
            values[key] = value
            if (index + 1) % 20 == 0:
                progress(f"cold_replay_recomputed_operands_{index + 1}/{len(jobs)}")
    for key, row, current in rows:
        require(values[key] == row["features"], "feature_replay_drift")
        p, decisions = predict(current, values[key])
        require(p == row["probabilities"] and decisions == row["decisions"], "head_replay_drift")


def replay(path: Path) -> Json:
    """Authenticate operands and recompute heads, full-logit differences and aggregates."""
    progress("cold_replay_before")
    try:
        value = json.loads(path.read_bytes())
        require(
            value["reproducibility_checksum"]
            == canonical_hash({k: v for k, v in value.items() if k != "reproducibility_checksum"}),
            "checksum_drift",
        )
        require(
            all(value[k] == v for k, v in envelope().items() if k != "target_model")
            and value["target_model"]["sha256"] == MODEL_HASH
            and type(value["experiment_id"]) is int
            and type(value["random_seed"]) is int,
            "identity_drift",
        )
        for r in [
            *value["source_references"],
            *value["code_references"],
            value["measurement_reference"],
            value["task_clock_reference"],
        ]:
            require(sha256_file(Path(r["path"])) == r["sha256"], "evidence_hash_drift")
        work = source(Path(value["root"]))
        measured = read(value["measurement_reference"])
        clock = read(value["task_clock_reference"])
        require(clock["phases"] == value["phase_timings_s"], "phase_drift")
        interrupted = "execution_blocker" in value
        if interrupted:
            reference = measured["interrupted_cell"]["stdout_reference"]
            log = Path(reference["path"])
            require(sha256_file(log) == reference["sha256"], "interrupted_log_drift")
            count = sum(
                line.startswith("[exp10043] process_5_item_")
                and "_forward_" in line
                and line.endswith("_after")
                for line in log.read_text().splitlines()
            )
            expected = interrupted_artifact(
                work,
                measured["runs"],
                value["gate_check_summary"],
                value["owned_statement_coverage"],
                value["health_run"],
                clock,
                Path(value["task_clock_reference"]["path"]).parent,
                measured["reason"],
                count,
            )
        else:
            replay_features(work, measured["runs"])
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
                if k not in ["runner_identity", "task_timestamps"]
            ),
            "aggregate_drift",
        )
        return dict(passed=True, gate_policy=POLICY, measurement_complete=not interrupted)
    except (OSError, ValueError, KeyError, TypeError) as error:
        return dict(passed=False, reason=str(error), gate_policy=POLICY)
    finally:
        progress("cold_replay_after")


def heartbeat(stop: Any) -> None:
    """Keep model loads, reductions and checks observable even between item receipts."""
    while not stop.wait(45):
        progress("heartbeat")


def main(
    argv: list[str] | None = None, started: float | None = None, utc_origin: str | None = None
) -> int:
    """Measure, qualify, cold replay, record bounded health and publish once."""
    began = time.monotonic() if started is None else started
    utc = datetime.now(UTC).isoformat() if utc_origin is None else utc_origin
    progress("runner_entry")
    parser = argparse.ArgumentParser()
    parser.add_argument("--date", default="20261210")
    parser.add_argument("--output", type=Path, default=ROOT / "results" / (NAME + ".json"))
    parser.add_argument("--worker", type=Path)
    parser.add_argument("--replay", type=Path)
    args = parser.parse_args(argv)
    if args.replay:
        result = replay(args.replay)
        print(json.dumps(result), flush=True)
        return int(not result["passed"])
    stop = threading.Event()
    thread = threading.Thread(target=heartbeat, args=(stop,), daemon=True)
    thread.start()
    try:
        if args.worker:
            work = json.loads((args.worker / "work.json").read_bytes())
            return int(worker(work, args.worker, work["process"])["error"] is not None)
        if args.date != "20261210":
            parser.error("date must be 20261210")
        raw = args.output.parent / "raw" / NAME / str(time.time_ns())
        clock = new_clock(began, utc)
        mark(clock, raw, "launch")
        progress("input_load_before")
        work = source(ROOT)
        mark(clock, raw, "input_load")
        progress("compute_before")
        runs = measure(work, raw / "live", began + 3300)
        adaptation = adapt(work, raw / "adaptation")
        require(time.monotonic() < began + 3300, "measurement_safety_deadline")
        measured = dict(runs=runs, adaptation=adaptation)
        write_json(raw / "measurements.json", measured)
        mark(clock, raw, "compute")
        progress("owned_gates_before")
        checks, coverage = qualify(raw / "checks", began + 4500)
        mark(clock, raw, "owned_gates")
        health: Json = dict(
            ran=[], passed=[], failed=[], timeouts=[], wall_time_s=0.0, affects_gate=False
        )
        candidate = raw / "candidate.json"
        publish(candidate, build(work, measured, checks, coverage, health, clock, raw))
        progress("cold_replay_before")
        receipt = command(
            "cold_replay",
            [sys.executable, "-I", str(ROOT / CLI), "--replay", str(candidate)],
            raw / "qa",
            min(900.0, max(0.01, began + 4500 - time.monotonic())),
        )
        checks.append(receipt)
        mark(clock, raw, "cold_replay")
        progress("artifact_gates_before")
        for name, arguments in [
            ("verifier_check", ["scripts/adversarial_verify.py", "--json", str(candidate)]),
            ("row_lint", ["scripts/verdict_row_consistency_lint.py", "--strict", str(candidate)]),
        ]:
            receipt = command(name, [sys.executable, *arguments], raw / "qa", 180)
            if name == "verifier_check":
                report = json.loads(Path(receipt["stdout_reference"]["path"]).read_bytes())
                receipt["passed"] = bool(report["reports"]) and all(
                    verifier_check(r, receipt["timed_out"], receipt["exit_code"])
                    for r in report["reports"]
                )
                receipt["verifier_report"] = report
            checks.append(receipt)
        mark(clock, raw, "artifact_gates")
        progress("post_gate_health_run_before")
        health = health_run(raw / "health", min(300.0, max(0.01, began + 4500 - time.monotonic())))
        mark(clock, raw, "health_run")
        progress("publication_before")
        final = build(work, measured, checks, coverage, health, clock, raw)
        mark(clock, raw, "publication")
        final.update(
            phase_timings_s=deepcopy(clock["phases"]),
            task_clock_reference=ref(raw / "clock.json"),
            duration_s=clock["boundary"] - began,
            task_timestamps=dict(
                started_at_utc=utc,
                ended_at_utc=datetime.now(UTC).isoformat(),
                wall_time_s=clock["boundary"] - began,
            ),
        )
        require(time.monotonic() < began + 4800, "publication_safety_deadline")
        publish(args.output, final)
        progress(
            final["honest_verdict"]
            + "_forwards="
            + str(final["total_live_forwards"])
            + "_coverage="
            + str(coverage["percent_covered"])
        )
        return int(
            not all(
                final[k]
                for k in ["cost_inventory_ready_score", "causal_factorial_shift_ready_score"]
            )
        )
    finally:
        stop.set()
        thread.join(timeout=1)
