"""REQ-REPORT-9802: measure native service costs without changing sealed producers.

Frozen JSON parameters keep scoring independent of training modules. Three fresh
processes distinguish reproducible inference from agreement with obsolete heads.
"""

from __future__ import annotations

import argparse
import json
import mmap
import os
from pathlib import Path
import platform
import time
from typing import Any

from coverage import Coverage
import numpy as np
from scipy.interpolate import BSpline
from scipy.optimize import minimize
from scipy.special import expit, logit

from carnot.gpu_lease_phase_journal import GpuLease
from carnot.reporting.current_work_receipt import (
    atomic_json,
    build_current_work_receipt,
    canonical_hash,
    sha256_file,
)
from carnot.reporting.halueval_admission_9788 import features, require
from carnot.reporting.halueval_general_cohort_9763 import token_lengths
from carnot.reporting.pad512_runtime_runner_9774 import command
from carnot.reporting.pad512_runtime_worker_9774 import forward as native_forward, telemetry
from carnot.reporting.v828_contract import verifier_check
from carnot.testing.code_importers import code_importers
from carnot.verify.direct_atomic_state_8376 import sync_directory

Json = dict[str, Any]
ROOT = Path(__file__).resolve().parents[3]
NAME, TASK, POLICY = (
    "experiment_9802_v828_complete_cost",
    "exp9802-complete-cost",
    "current_milestone_only_v1",
)
CLI = "scripts/experiments/" + NAME + ".py"
TEST = "tests/python/test_complete_cost_9802.py"
SPEC = "openspec/capabilities/research-reporting/spec.md"
OWNED = ["python/carnot/reporting/complete_cost_9802.py", CLI]
MODEL_SPECS = [{"hf_id": "unsloth/Qwen3.8-27B-GGUF", "quantization": "Q4_K_M"}]
SUBSTRATE = "live_gpu_qwen38_27b_pad512_complete_cost"
REQUIRED = {
    "owned_pytest",
    "zero_preexisting_importers",
    "ruff",
    "format",
    "mypy",
    "spec_coverage",
    "owned_statement_coverage",
    "cold_replay",
    "verifier_check",
    "row_lint",
}
PINS = {
    "results/experiment_9774_v826_pad512_runtime_determinism.json": "sha256:d25229b4ebebdb83998ef2aedbed2b5f46595c02ef49b69e629310792e8912d7",
    "results/experiment_9799_v828_prospective_contrastive_energy.json": "sha256:0070d4773bd0c21d769c082194e700b7fae1e43ad5389dc48829fd9f8f1f113d",
    "results/experiment_9800_v828_shifted_stream_self_learning.json": "sha256:49649af65948e576bb31e456c1556e4755ccbcedcfa7bc409b0b5e4f33f16576",
    "results/experiment_9797_v828_halueval_admission.json": "sha256:2f89297229a9ea661e05d88ca297049b0c2bda2bb41c01c7a6805e55aa16cc4a",
    "results/experiment_9763_v825_halueval_general_cohort_authority.json": "sha256:73010f146c68a226ad63a199a4f3bf627fde7ad975b9b58f827439e7f3bd93da",
}


def progress(phase: str) -> None:
    """Flush phase boundaries so the operator can distinguish work from a stall."""
    print("[exp9802] " + phase, flush=True)


def ref(path: Path) -> Json:
    """Bind exact bytes so independent replay can reject changed evidence."""
    return dict(path=str(path.resolve()), sha256=sha256_file(path))


def read(reference: Json) -> Json:
    """Authenticate an operand before using its fields to authorize work."""
    require(sha256_file(Path(reference["path"])) == reference["sha256"], "source_hash_drift")
    return dict(json.loads(Path(reference["path"]).read_bytes()))


def source(root: Path) -> Json:
    """Use sealed public order and native heads without importing either producer."""
    references = [dict(path=str(root / p), sha256=h) for p, h in PINS.items()]
    runtime, static, online, admission, cohort = [read(r) for r in references]
    config = runtime["qualified_runtime_config_pad512"]
    require(
        config == admission["qualified_runtime_config_pad512"]
        and config["rung_id"] == "gpu1_fa_fp32_nographs_nb512"
        and config["llama_kwargs"]["flash_attn"] is True
        and config["llama_kwargs"]["n_batch"]
        == config["llama_kwargs"]["n_ubatch"]
        == config["pad_length"]
        == 512
        and config["reset_method"] == "memory_clear"
        and config["env_vars"]
        == dict(
            CUDA_VISIBLE_DEVICES="1",
            GGML_CUDA_DISABLE_GRAPHS="1",
            GGML_CUDA_FORCE_CUBLAS_COMPUTE_32F="1",
            CUBLAS_WORKSPACE_CONFIG=":4096:8",
        ),
        "runtime_drift",
    )

    def load(reference: Json) -> Json:
        references.append(reference)
        return read(reference)

    sh = load(static["fitted_heads_reference"])
    oh = load(online["fitted_online_heads_reference"])
    sp = load(static["test_prediction_reference"])["rows"]
    op = load(online["online_prediction_seal_reference"])
    ss = load(static["prediction_seal_reference"])
    require(
        ss["test300_labels_accessed"] is False and op["test300_labels_accessed"] is False,
        "prediction_labels_opened",
    )
    public = load(cohort["public_roster_reference"])["rows"]
    view = load(admission["static_feature_view_reference"])["splits"]
    blocks = load(admission["online_stream_view_reference"])["blocks"]
    ids = [r["item_id"] for r in view["TEST300"]]
    panel = [r for r in public if r["static_role"] == "TEST300"]
    require(
        len(ids) == len(set(ids)) == len(sp) == 300
        and ids == [r["item_id"] for r in sp] == [r["item_id"] for r in panel],
        "TEST_order_drift",
    )
    expected = {
        r["item_id"]: {"static/" + a: v["probability"] for a, v in r["arms"].items()} for r in sp
    }
    for r in op["rows"]:
        require(r["role"] == "TEST300" and r["item_id"] in expected, "online_role_drift")
        expected[r["item_id"]]["online/" + r["arm"]] = r["p_error"]
    arms = {"static/" + a for a in sh["heads"]} | {"online/" + a for a in oh["heads"]}
    require(
        len(op["rows"]) == 2400 and all(set(v) == arms for v in expected.values()),
        "arm_support_drift",
    )
    return dict(
        config=config,
        pad_token_id=runtime["work"]["pad_token_id"],
        native_references=[runtime["work"]["model"], *runtime["work"]["native_libraries"]],
        panel=panel[:100],
        test_features=view["TEST300"][:100],
        train_blocks=blocks,
        cal=view["CAL150"],
        label_reference=cohort["evaluator_label_reference"],
        static_heads=sh["heads"],
        online_heads=oh,
        expected=expected,
        source_references=references,
        root=str(root),
    )


def labels(reference: Json, rows: list[Json]) -> Json:
    """Only decode released TRAIN or CAL scalars; TEST objects remain opaque bytes."""
    require(
        bool(rows) and all(r["static_role"] in ("TRAIN450", "CAL150") for r in rows),
        "forbidden_label_role",
    )
    path = Path(reference["path"])
    require(sha256_file(path) == reference["sha256"], "label_hash_drift")
    result = {}
    with path.open("rb") as stream, mmap.mmap(stream.fileno(), 0, access=mmap.ACCESS_READ) as mem:
        for row in rows:
            token = b'"item_id": ' + json.dumps(row["item_id"]).encode()
            start = mem.find(token)
            require(start >= 0 and mem.find(token, start + 1) == -1, "missing_or_duplicate_label")
            end = mem.find(b"}", start)
            pos = mem.find(b'"label": ', start, end)
            scalar = mem[pos + 9 : pos + 10]
            require(
                pos >= 0
                and scalar in (b"0", b"1")
                and mem[pos + 10 : pos + 11] in (b",", b"}", b"\n"),
                "nonbinary_label",
            )
            result[row["item_id"]] = int(scalar)
    return result


def basis(x: Any, knots: Any) -> Any:
    """Clip to the exported grid so extrapolation cannot silently change a head."""
    return BSpline.design_matrix(np.clip(x, -3, 3), knots, 3).toarray()


def raw_score(head: Json, rows: list[Json]) -> tuple[Any, Any]:
    """Decode all exported static architectures using frozen float64 arithmetic."""
    if head["kind"] in ("kan_tsl_energy", "svgp_kan_energy"):
        raw, _ = raw_score(head["input_head"], rows)
        phi = np.column_stack(
            (np.ones(len(rows)), basis((raw - head["center"]) / head["scale"], head["knots"]))
        )
        if head["kind"] == "svgp_kan_energy":
            mean = phi @ head["variational_mean"]
            variance = phi**2 @ np.exp(head["variational_log_variance"]) + np.exp(
                phi @ head["noise_weights"]
            )
            p = (
                expit(
                    mean[:, None]
                    + np.sqrt(variance)[:, None] * np.asarray(head["quadrature_nodes"])
                )
                @ head["quadrature_weights"]
            )
            return logit(np.clip(p, 1e-15, 1 - 1e-15)), variance
        return (phi @ head["coefficients"]) / head["training_temperature"], np.ones(len(rows))
    x = np.asarray([[v for g in head["feature_groups"] for v in r["features"][g]] for r in rows])
    return ((x - head["mean"]) / head["std"]) @ head["weights"] + head["bias"], np.ones(len(rows))


def designs(export: Json, rows: list[Json]) -> tuple[Any, Json]:
    """Reconstruct residual designs from the native exported transforms and prior."""
    saved = export["prior_heads"]
    cols = saved["heads"]["raw_energy"]["feature_indices"]
    x = np.asarray([r["features"]["raw_energy"] for r in rows])
    z = (x - np.asarray(saved["transform"]["mean"])[cols]) / np.asarray(
        saved["transform"]["scale"]
    )[cols]
    prior = np.column_stack((np.ones(len(rows)), z)) @ saved["heads"]["raw_energy"]["coefficients"]
    prior /= saved["heads"]["raw_energy"]["temperature"]
    result = {}
    for key in ("localized_contrastive_energy", "probability_length_rich"):
        t = export["transforms"][key]
        v = np.asarray([r["features"][key] for r in rows])
        result[key] = np.column_stack(
            (np.ones(len(rows)), np.clip((v - t["mean"]) / t["scale"], -8, 8))
        )
    result["kan"] = basis(prior / 3, export["spline_knots"])
    local = result["localized_contrastive_energy"][:, 1:]
    result["highdim"] = np.column_stack(
        (
            np.ones(len(rows)),
            *[basis(local[:, j], export["spline_knots"]) for j in range(local.shape[1])],
        )
    )
    result["scale"] = np.ones((len(rows), 1))
    return prior, result


def arm_kind(arm: str) -> str:
    """Keep frozen target controls on the same design as their adaptive counterpart."""
    return (
        "scale"
        if arm == "adaptive_scale_bias"
        else "kan"
        if arm == "adaptive_kan_tsl"
        else "highdim"
        if arm == "adaptive_highdim_spline"
        else "probability_length_rich"
        if "probability" in arm
        else "localized_contrastive_energy"
    )


def online_logit(theta: Any, prior: Any, phi: Any, kind: str) -> Any:
    """The residual parameterization preserves the original prior at zero weights."""
    w = np.asarray(theta)
    if kind == "scale":
        return prior * np.exp(-w[-1]) + w[0]
    if kind == "kan":
        return (prior + phi @ w[:-1]) * np.exp(-w[-1])
    return prior + phi @ w


def predict(work: Json, rows: list[Json]) -> Json:
    """Score both seals without accessing labels or changing any exported parameter."""
    result = {}
    for arm, head in work["static_heads"].items():
        raw, _ = raw_score(head, rows)
        c = head["calibration"]
        result["static/" + arm] = expit(
            c["platt_slope"] * raw / c["temperature"] + c["platt_intercept"]
        ).tolist()
    prior, phi = designs(work["online_heads"], rows)
    for arm, theta in work["online_heads"]["heads"].items():
        kind = arm_kind(arm)
        z = prior if arm == "frozen_ragtruth_prior" else online_logit(theta, prior, phi[kind], kind)
        result["online/" + arm] = expit(z).tolist()
    return result


def identity() -> Json:
    """Record the process that actually produced evidence, including private children."""
    return dict(pid=os.getpid(), host=platform.node(), python=platform.python_version(), cli=CLI)


def worker(work: Json, raw: Path, process: int) -> Json:
    """One leased model performs two memory-cleared passes per public request."""
    import llama_cpp
    from carnot.reporting.complete_cost_worker_v822 import Meter

    raw.mkdir(parents=True, exist_ok=True)
    began, started = time.monotonic(), time.monotonic_ns()
    result: Json = dict(
        process=process,
        pid=os.getpid(),
        error=None,
        rows=[],
        forward_count=0,
        gpu_telemetry=[],
        model_load_s=None,
        phase_timings_s={},
        runner_identity=identity(),
    )
    events: list[Json] = []
    model, lease = None, None

    def invoke(name: str, fn: Any) -> Any:
        event = dict(
            call_id=str(len(events)),
            operation=name,
            scope="current",
            transport="owned_runtime",
            run_id=raw.name,
            owner_pid=os.getpid(),
        )
        events.append(dict(event, state="attempted", monotonic_ns=time.monotonic_ns()))
        progress(f"process_{process}_{name}_before")
        state = "failed"
        try:
            value = fn()
            state = "completed"
            return value
        finally:
            events.append(dict(event, state=state, monotonic_ns=time.monotonic_ns()))
            progress(f"process_{process}_{name}_after")

    try:
        config = work["config"]
        require(
            all(os.environ.get(k) == v for k, v in config["env_vars"].items())
            and llama_cpp.llama_supports_gpu_offload(),
            "qualified_environment_or_cuda",
        )
        gpu = telemetry(1)
        result["gpu_telemetry"].append(gpu)
        require(gpu["free_mb"] >= 18000, "insufficient_vram")
        lease = GpuLease.acquire(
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
        load = time.monotonic()
        model = invoke("model_load", lambda: llama_cpp.Llama(**config["llama_kwargs"]))
        result["model_load_s"] = time.monotonic() - load
        require(
            model.metadata.get("general.architecture") == "qwen35"
            and model.token_eos() == work["pad_token_id"],
            "architecture_or_pad_token_drift",
        )
        result["phase_timings_s"]["01_loaded"] = time.monotonic() - began
        gpu = telemetry(1)
        result["gpu_telemetry"].append(gpu)
        lease.transition("resident", vram_mb=gpu["used_mb"])
        lease.transition("inferencing")
        progress(f"process_{process}_forward_batch_before")
        for index, item in enumerate(work["panel"]):
            if time.monotonic() >= work["deadline"]:
                break
            service_began = time.monotonic()
            meter = Meter()
            prepared = meter.call(
                "tokenization", token_lengths, model, item["user_query"], item["chatgpt_response"]
            )
            require(all(prepared[k] == item[k] for k in prepared), "tokenization_drift")
            matrices = []
            for mode, start_key in [
                ("cond", "answer_start_token_idx"),
                ("uncond", "answer_start_token_idx_uncond"),
            ]:
                tokens = item["tokens_" + mode]
                z = meter.call(
                    "forward",
                    invoke,
                    "forward",
                    lambda: native_forward(model, tokens, work["pad_token_id"], llama_cpp),
                )
                matrices.append(z[item[start_key] - 1 : len(tokens) - 1])
                result["forward_count"] += 1
                lease.heartbeat()
            tokens = item["tokens_cond"][item["answer_start_token_idx"] :]
            value = meter.call("statistics", features, *matrices, tokens)
            for boundary in ("warm_uncached", "cached_head_only"):
                if boundary == "cached_head_only":
                    service_began = time.monotonic()
                timer = meter if boundary == "warm_uncached" else Meter()
                scored = timer.call(
                    "heads", predict, work, [dict(item_id=item["item_id"], features=value)]
                )
                probabilities = {a: v[0] for a, v in scored.items()}
                timer.call("serialization", json.dumps, probabilities, allow_nan=False)
                elapsed = time.monotonic() - service_began
                timer.clocks["orchestration"] = max(0.0, elapsed - sum(timer.clocks.values()))
                result["rows"].append(
                    dict(
                        process=process,
                        pid=os.getpid(),
                        item_id=item["item_id"],
                        boundary=boundary,
                        status="completed",
                        probabilities=probabilities,
                        features=value,
                        component_clocks_s=timer.clocks,
                        cpu_clocks_s=timer.cpu,
                        complete_clock_s=sum(timer.clocks.values()),
                    )
                )
            if (index + 1) % 10 == 0:
                progress(f"process_{process}_items_{index + 1}/{len(work['panel'])}")
                result["gpu_telemetry"].append(telemetry(1))
        progress(f"process_{process}_forward_batch_after")
    except Exception as error:
        result["error"] = type(error).__name__ + ":" + str(error)
        progress("worker_error_" + result["error"])
    finally:
        progress(f"process_{process}_unload_before")
        if model is not None:
            model.close()
        if lease is not None:
            if lease.document["phase"] == "inferencing":
                lease.transition("unloading")
                lease.transition(
                    "validating",
                    vram_mb=telemetry(1).get("used_mb"),
                    exit_code=int(result["error"] is not None),
                    unload_observed=True,
                )
            lease.transition("terminal_complete")
            result["lease_release"] = lease.release()
            lease.close()
        result["phase_timings_s"]["02_unloaded"] = time.monotonic() - began
        result["current_work_receipt"] = build_current_work_receipt(
            run_id=raw.name,
            owner_pid=os.getpid(),
            events=events,
            inference_substrate=SUBSTRATE,
            inference_substrate_details=dict(generated_tokens=0),
            inference_substrate_class="model_load_no_generation",
            execution_venue="host_gpu1",
            started_monotonic_ns=started,
            ended_monotonic_ns=time.monotonic_ns(),
        )
        atomic_json(raw / "runtime.json", result)
        progress(f"process_{process}_unload_after")
    return result


def objective(theta: Any, prior: Any, phi: Any, targets: Any, kind: str) -> tuple[float, Any]:
    """Analytic gradients time the same bounded residual-logistic update family."""
    w = np.asarray(theta)
    z = online_logit(w, prior, phi, kind)
    error = expit(z) - targets
    gradient = phi.T @ error / len(targets)
    if kind in ("scale", "kan"):
        temperature = -float(np.mean(error * (z - w[0] if kind == "scale" else z)))
        gradient = np.r_[gradient if kind == "scale" else gradient * np.exp(-w[-1]), temperature]
    return float(np.mean(np.logaddexp(0, z) - targets * z) + 0.005 * (w @ w)), gradient + 0.01 * w


GUARDS = [
    ("ExAUL", "2506.14067", "past-residual block ranking; no expert or bandit guarantee"),
    ("Geometry-CA", "2604.27914", "p+q*(1+abs(logit(p))/10); no embedding geometry"),
    ("Conformalized-KANs", "2504.15240", "binary residual-radius sets; no KAN ensemble"),
    ("SHIFT-JEV", "2610.34329", "CAL logloss gain gate; no certified distribution-shift bound"),
    ("Pause-and-Reflect", "2605.14098", "last-block versus past residual mean; no CoT aggregation"),
    (
        "D2D-CP",
        "2611.06320",
        "maximum last-two-block residual quantile; no distribution regression",
    ),
    ("injection_v826", "2611.28579", "p+q+0.1 descriptive corruption margin"),
    (
        "model_shift_v826",
        "2610.28937",
        "mean absolute distance from probability 0.5; no model-shift certificate",
    ),
    ("residual_v826", "2610.27740", "empirical absolute residual quantile"),
    ("DASC_v825", "2606.15953", "singleton binary residual sets"),
    ("CRC_v825", "2606.15964", "past accepted-error mean; no certificate"),
    ("efficiency_v825", "2607.26577", "binary set size and descriptive coverage"),
    ("phase_v825", "2611.21542", "current versus past score variance"),
]


def guard_values(p: Any, y: Any, history: list[list[float]], gain: bool) -> Json:
    """Read-only proxies expose CPU costs without claiming the cited paper algorithms."""
    residual = np.asarray([v for block in history for v in block])
    q = float(np.quantile(residual, 0.9, method="higher")) if len(residual) else 1.0
    sets = np.column_stack((p <= q, 1 - p <= q))
    return dict(
        exaul=int(np.argmin([np.mean(v) for v in history])) if history else None,
        geometry_abstained=int(
            np.sum(p + q * (1 + abs(logit(np.clip(p, 1e-15, 1 - 1e-15))) / 10) > 0.5)
        ),
        kan_set_size=float(sets.sum(1).mean()),
        shift_gain_enabled=gain,
        pause=bool(history and np.mean(history[-1]) > np.mean(residual)),
        d2d_radius=max(
            [float(np.quantile(v, 0.9, method="higher")) for v in history[-2:]], default=1.0
        ),
        injection_abstained=int(np.sum(p + q + 0.1 > 0.5)),
        model_shift=float(np.mean(abs(p - 0.5))),
        residual_radius=q,
        dasc_accepted=int(np.sum(sets[:, 0] & ~sets[:, 1])),
        crc_past_error=float(residual.mean()) if len(residual) else None,
        efficiency_coverage=float(np.mean(abs(p - y) <= q)),
        phase_variance=float(np.var(p)),
    )


def adapt(work: Json, raw: Path, deadline: float = float("inf")) -> Json:
    """Fit five causal residual arms and persist predictions before releasing each block.

    CAL150 controls promotion. Every checkpoint is fsynced, atomically replaced,
    directory-synced and reread; named shadows cannot modify learner parameters.
    """
    from carnot.reporting.complete_cost_worker_v822 import Meter

    raw.mkdir(parents=True, exist_ok=True)
    began = time.monotonic()
    meter = Meter()
    arms = [a for a in work["online_heads"]["heads"] if a.startswith("adaptive_")]
    heads = {a: np.zeros(len(work["online_heads"]["heads"][a])).tolist() for a in arms}
    cal = work["cal"]
    known = meter.call("CAL_label_access", labels, work["label_reference"], cal)
    cy = np.asarray([known[r["item_id"]] for r in cal])
    cp, cd = meter.call("feature_designs", designs, work["online_heads"], cal)
    history: list[list[float]] = []
    rows: list[Json] = []
    released: list[Json] = []
    outcomes: Json = {}
    exact, unchanged = True, True
    updates = 0
    for block, batch in enumerate(work["train_blocks"]):
        if time.monotonic() >= deadline:
            break
        progress(f"durable_adaptation_block_{block + 1}_before")
        bp, bd = meter.call("feature_designs", designs, work["online_heads"], batch)
        probabilities = {
            a: expit(online_logit(heads[a], bp, bd[arm_kind(a)], arm_kind(a))).tolist()
            for a in arms
        }
        seal = dict(
            block=block,
            predictions=probabilities,
            item_ids=[r["item_id"] for r in batch],
            phase_timings_s={"01_prediction_sealed": time.monotonic() - began},
            runner_identity=identity(),
            gate_policy=POLICY,
        )
        meter.call("prediction_seal_fsync", atomic_json, raw / f"predictions-{block}.json", seal)
        meter.call("directory_fsync", sync_directory, raw)
        observed = meter.call("released_feedback", labels, work["label_reference"], batch)
        released.extend(batch)
        outcomes.update(observed)
        prior, phi = meter.call("feature_designs", designs, work["online_heads"], released)
        y = np.asarray([outcomes[r["item_id"]] for r in released])
        decisions = []
        for arm in arms:
            old = np.asarray(heads[arm])
            kind = arm_kind(arm)
            bounds: list[tuple[float | None, float | None]] = [(None, None)] * len(old)
            if kind in ("scale", "kan"):
                bounds[-1] = (float(np.log(0.5)), float(np.log(4.0)))
            fitted = meter.call(
                "optimizer_proposals",
                minimize,
                objective,
                old,
                args=(prior, phi[kind], y, kind),
                jac=True,
                method="L-BFGS-B",
                bounds=bounds,
                options=dict(maxiter=500, gtol=1e-7, ftol=1e-12),
            )
            require(np.isfinite(fitted.x).all(), "nonfinite_fit")
            losses = []
            for w in (old, fitted.x):
                z = meter.call("CAL_guard_scan", online_logit, w, cp, cd[kind], kind)
                losses.append(float(np.mean(np.logaddexp(0, z) - cy * z)))
            accepted = losses[1] <= losses[0]
            if accepted:
                heads[arm] = fitted.x.tolist()
            decisions.append(
                dict(arm=arm, accepted=accepted, before_loss=losses[0], candidate_loss=losses[1])
            )
            updates += 1
        before = canonical_hash(heads)
        p = np.asarray(probabilities["adaptive_localized_energy"])
        target = np.asarray([observed[r["item_id"]] for r in batch])
        shadows = meter.call(
            "guard_bundle", guard_values, p, target, history, all(r["accepted"] for r in decisions)
        )
        unchanged = unchanged and before == canonical_hash(heads)
        history.append(abs(p - target).tolist())
        state = dict(
            block=block,
            heads=heads,
            observed=outcomes,
            guards=decisions,
            shadows=shadows,
            phase_timings_s={"01_checkpoint_sealed": time.monotonic() - began},
            runner_identity=identity(),
            gate_policy=POLICY,
        )
        path = raw / "checkpoint.json"
        meter.call("checkpoint_serialization_fsync", atomic_json, path, state)
        meter.call("directory_fsync", sync_directory, raw)
        exact = exact and meter.call("authenticated_readback", read, ref(path)) == state
        rows.append(
            dict(block=block, training_support=len(released), decisions=decisions, shadows=shadows)
        )
        progress(f"durable_adaptation_block_{block + 1}_after")
    return dict(
        rows=rows,
        updates=updates,
        readback_exact=exact,
        noninterference=unchanged,
        component_clocks_s=meter.clocks,
        cpu_clocks_s=meter.cpu,
        complete_clock_s=sum(meter.clocks.values()),
        guard_tracks=[
            dict(name=n, paper_id=p, source_url="https://arxiv.org/abs/" + p, formula=f)
            for n, p, f in GUARDS
        ],
        scope="five exported residual families; fifteen released blocks; descriptive shared guard bundle; no paper reproduction or coverage certificate",
        individual_paper_cost_s=None,
        test_label_access_count=0,
        gate_policy=POLICY,
        phase_timings_s={"01_adaptation_complete": time.monotonic() - began},
        runner_identity=identity(),
    )


def external_map() -> list[Json]:
    """Map operations to cited external leads; no matched local acceleration was measured."""
    leads = [
        (
            "million_pbit_18_FPGA",
            "https://arxiv.org/abs/2606.25313",
            "Ising sampling",
            "1,000,000 p-bits on 18 FPGAs; 1-bit boundary exchange; requires graph encoding; not frozen Qwen",
        ),
        (
            "CPC_FPGA",
            "https://arxiv.org/abs/2610.31339",
            "continuous energy sampling",
            "finite-precision FPGA prototype; factorization benchmark is not verifier service",
        ),
        (
            "KANELE",
            "https://arxiv.org/abs/2512.12850",
            "cubic spline head evaluation",
            "quantization and LUT synthesis need independent probability-parity checks",
        ),
        (
            "Parallel_Inertia_PIM",
            "https://arxiv.org/abs/2604.17109",
            "parallel Ising updates",
            "inertial synchronous spin dynamics; no Qwen or spline replacement",
        ),
        (
            "Boltzmann_Attention",
            "https://arxiv.org/abs/2606.12478",
            "model attention research",
            "requires retraining a different attention architecture",
        ),
        (
            "Extropic_Z1",
            "https://extropic.ai/writing/from-one-to-one-billion",
            "sparse Ising sampling",
            "vendor hardware roadmap; no installed local Z1",
        ),
        (
            "Extropic_Z1T",
            "https://extropic.ai/writing/z1t",
            "sparse transformer research",
            "model redesign and training required; not a GGUF backend",
        ),
        (
            "Extropic_THRML",
            "https://github.com/extropic-ai/thrml",
            "graphical model simulation",
            "JAX simulation library; simulation does not measure TSU speed",
        ),
        (
            "Extropic_Torx",
            "https://extropic.ai/writing/from-one-to-one-billion",
            "stochastic program specification",
            "compiler and sampling accuracy must be validated",
        ),
        (
            "Extropic_Thermalizers",
            "https://extropic.ai/writing/from-one-to-one-billion",
            "stochastic kernel compilation",
            "variational compilation introduces approximation error",
        ),
        (
            "Kona_1.0",
            "https://logicalintelligence.com/kona",
            "constraint decision verification",
            "vendor system; no matched local model or benchmark",
        ),
        (
            "Aleph_Prover",
            "https://alephprover.logicalintelligence.com/docs",
            "formal proof validation",
            "external Lean proof service; does not compute verifier probabilities",
        ),
    ]
    leads += [
        (r, "https://github.com/" + r, op, gap)
        for r, op, gap in [
            (
                "srigas/jaxKAN",
                "KAN fit and inference",
                "JAX compilation and transfer costs unmeasured",
            ),
            (
                "stergiosba/kanx",
                "KAN inference",
                "initial JAX experiments; precision parity unmeasured",
            ),
            (
                "avitai/artifex",
                "energy-model training",
                "JAX generative library; different model training scope",
            ),
            (
                "Dicklesworthstone/frankenjax",
                "portable transform execution",
                "Rust JAX semantics; kernel and autodiff conformance needed",
            ),
            (
                "AndresCdo/kan-rust",
                "cubic B-spline evaluation",
                "fixed-grid Rust implementation; FFI and parity unmeasured",
            ),
            (
                "VlaDexa/burn-efficient-kan",
                "KAN fit and inference",
                "Burn backend and spline arithmetic require matching",
            ),
        ]
    ]
    return [
        dict(
            lead=n,
            source_url=url,
            verifier_operation=op,
            integration_gap=gap,
            evidence_class="external_estimate_only",
            local_speedup_claim=False,
            local_speedup=None,
            external_numeric_speedup=None,
            checked_on="2026-12-04",
        )
        for n, url, op, gap in leads
    ]


def reduce_rows(work: Json, rows: list[Json]) -> Json:
    """Check every planned identity, boundary and head; empty support cannot pass."""
    ids = {r["item_id"] for r in work["panel"]}
    planned = {
        (p, i, b) for p in range(3) for i in ids for b in ("warm_uncached", "cached_head_only")
    }
    keys = [(r["process"], r["item_id"], r["boundary"]) for r in rows]
    groups: dict[tuple[str, str], list[Json]] = {}
    exact, compared, maximum, valid = 0, 0, 0.0, True
    for row in rows:
        groups.setdefault((row["item_id"], row["boundary"]), []).append(row)
        expected = work["expected"][row["item_id"]]
        valid = (
            valid and set(row["probabilities"]) == set(expected) and row["status"] == "completed"
        )
        for arm, p in row["probabilities"].items():
            compared += 1
            exact += int(np.isfinite(p) and arm in expected and abs(p - expected[arm]) <= 1e-6)
    for group in groups.values():
        valid = valid and len(group) == 3 and {r["process"] for r in group} == {0, 1, 2}
        for arm in group[0]["probabilities"]:
            values = [r["probabilities"].get(arm, float("nan")) for r in group]
            if not np.isfinite(values).all():
                valid = False
                continue
            maximum = max(maximum, max(values) - min(values))
    rate = exact / compared if compared else 0.0
    return dict(
        service_complete=bool(rows)
        and len(keys) == len(planned)
        and set(keys) == planned
        and valid
        and maximum == 0.0
        and rate == 1.0,
        max_cross_process_prob_diff=maximum,
        exact_expected_match_rate=rate,
        compared_probability_rows=compared,
        matched_probability_rows=exact,
        intended_service_rows=len(planned),
        completed_service_rows=len(rows),
    )


def amdahl(rows: list[Json]) -> list[Json]:
    """Use disjoint measured warm intervals; external solver ratios never enter here."""
    selected = [r for r in rows if r["boundary"] == "warm_uncached"]
    for row in selected:
        values = list(row["component_clocks_s"].values())
        require(
            np.isfinite(values).all()
            and min(values) >= 0
            and sum(values) <= row["complete_clock_s"] * (1 + 1e-9),
            "component_overlap_or_invalid_clock",
        )
    total = sum(r["complete_clock_s"] for r in selected)
    result = []
    for name, components in [
        ("frozen_LLM", ["forward"]),
        ("statistics_and_heads", ["statistics", "heads"]),
    ]:
        cost = sum(sum(r["component_clocks_s"].get(k, 0.0) for k in components) for r in selected)
        fraction = cost / total if total else None
        result.append(
            dict(
                component=name,
                measured_fraction=fraction,
                amdahl_ceiling=1 / (1 - fraction)
                if fraction is not None and fraction < 1
                else None,
                formula="1/(1-f)",
                local_speedup_claim=False,
                scope="infinite component speed; observed host transfer included",
            )
        )
    return result


def scores(
    work: Json,
    rows: list[Json],
    runs: list[Json],
    adaptation: Json,
    checks: list[Json],
    coverage: Json,
) -> Json:
    """Readiness depends only on executed current checks and current observations."""
    validated = (
        REQUIRED <= {r["name"] for r in checks}
        and all(r["passed"] for r in checks)
        and coverage.get("percent_covered") == 100.0
        and coverage.get("excluded") == 0
        and bool(coverage.get("per_file"))
        and all(r["statements"] and not r["missing"] for r in coverage["per_file"])
    )
    service = (
        reduce_rows(work, rows)["service_complete"]
        and len(runs) == 3
        and {r["process"] for r in runs} == {0, 1, 2}
        and len({r["pid"] for r in runs}) == 3
        and all(r["forward_count"] == 200 and r["error"] is None for r in runs)
    )
    durable = (
        adaptation["readback_exact"]
        and adaptation["noninterference"]
        and adaptation["updates"] == 75
    )
    return dict(
        service_cost_ready_score=int(validated and service),
        adaptation_cost_ready_score=int(validated and durable),
        cost_inventory_ready_score=int(validated and bool(rows)),
    )


def measure(work: Json, raw: Path, deadline: float) -> list[Json]:
    """Launch three sequential fresh children, with one shared measurement deadline."""
    runs = []
    for reference in work["native_references"]:
        path = Path(reference.get("path", reference.get("model_path")))
        progress("native_authentication_before_" + path.name)
        require(sha256_file(path) == reference["sha256"], "native_bytes_drift")
        progress("native_authentication_after_" + path.name)
    for process in range(3):
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            break
        child = raw / f"process-{process}"
        atomic_json(
            child / "work.json",
            dict(
                work,
                deadline=deadline,
                process=process,
                phase_timings_s={"01_prepared": 0.0},
                runner_identity=identity(),
            ),
        )
        keys = sorted(
            {"CUBLAS_WORKSPACE_CONFIG"}
            | {k for k in os.environ if k.startswith(("CUDA_", "GGML_CUDA_"))}
        )
        argv = [
            "env",
            *["--unset=" + k for k in keys],
            *[k + "=" + v for k, v in work["config"]["env_vars"].items()],
            str(ROOT / ".venv/bin/python"),
            "-u",
            str(ROOT / CLI),
            "--worker",
            str(child),
        ]
        receipt = command("worker", argv, child, remaining)
        path = child / "runtime.json"
        result = (
            json.loads(path.read_bytes())
            if path.exists()
            else dict(rows=[], forward_count=0, pid=None, process=process, error="child_missing")
        )
        if not receipt["passed"]:
            result["error"] = result.get("error") or "child_failed_or_timeout"
        result["subprocess_receipt"] = receipt
        if path.exists():
            result["runtime_reference"] = ref(path)
        runs.append(result)
    return runs


def qualify(raw: Path, deadline: float = float("inf")) -> tuple[list[Json], Json]:
    """Trace all owned statements, including CLI children, with zero exclusions."""
    raw.mkdir(parents=True, exist_ok=True)
    config = raw / "coverage.ini"
    config.write_text(
        "[run]\nparallel=true\npatch=subprocess, _exit\ninclude="
        + ",".join(str(ROOT / p) for p in OWNED)
        + "\n[report]\nexclude_lines=\n"
    )
    existing = code_importers(ROOT, OWNED, TEST)
    tests = sorted({TEST, *(p for p in existing if p.startswith("tests/"))})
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
        ("spec_coverage", [py, "scripts/check_spec_coverage.py", *tests]),
    ]
    checks = [
        command(n, a, raw / "logs", min(180.0, max(1.0, deadline - time.monotonic())))
        for n, a in jobs
    ]
    checks.append(
        dict(
            name="zero_preexisting_importers",
            passed=not existing,
            observed=existing,
            method="Python_AST",
        )
    )
    cov = Coverage(data_file=str(raw / ".coverage"), config_file=str(config))
    cov.load()
    files: list[Json] = []
    for path in OWNED:
        _, statements, excluded, missing, _ = cov.analysis2(str(ROOT / path))
        files.append(
            dict(path=path, statements=len(statements), excluded=excluded, missing=missing)
        )
    total = sum(r["statements"] for r in files)
    missing_count = sum(len(r["missing"]) for r in files)
    coverage = dict(
        percent_covered=100.0 * (total - missing_count) / total if total else 0.0,
        excluded=sum(len(r["excluded"]) for r in files),
        per_file=files,
    )
    checks.append(
        dict(
            name="owned_statement_coverage",
            passed=bool(total) and not missing_count and coverage["excluded"] == 0,
            observed=coverage,
        )
    )
    return checks, coverage


def health_run(raw: Path, timeout: float = 600.0) -> Json:
    """Run the exact repository suite once after gates, with a non-gating 600s cap."""
    receipt = command(
        "repository_health",
        [str(ROOT / ".venv/bin/pytest"), "tests/python", "-q"],
        raw,
        min(600.0, timeout),
    )
    failures = [
        line
        for k in ("stdout_reference", "stderr_reference")
        for line in Path(receipt[k]["path"]).read_text(errors="replace").splitlines()
        if line.startswith(("FAILED", "ERROR", "E "))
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


def build(
    work: Json,
    runs: list[Json],
    adaptation: Json,
    checks: list[Json],
    coverage: Json,
    health: Json,
    phases: Json,
    began: float,
    date: str,
) -> Json:
    """Publish measured parity and costs with explicit current-code gate receipts."""
    rows = [r for run in runs for r in run["rows"]]
    summary = reduce_rows(work, rows)
    readiness = scores(work, rows, runs, adaptation, checks, coverage)
    verdict = "positive" if all(readiness.values()) else "null"
    timing = []
    for boundary in ("warm_uncached", "cached_head_only"):
        selected = [r for r in rows if r["boundary"] == boundary]
        clocks = [r["complete_clock_s"] for r in selected]
        timing.append(
            dict(
                boundary=boundary,
                n=len(clocks),
                wall_time_s=sum(clocks),
                mean_wall_time_s=float(np.mean(clocks)) if clocks else None,
                absolute_metric=sum(r["status"] == "completed" for r in selected),
            )
        )
    return dict(
        experiment_id=9802,
        milestone="2026.12.828",
        task_id=TASK,
        run_date=date,
        duration_s=time.monotonic() - began,
        phase_timings_s=dict(phases),
        runner_identity=identity(),
        phase_timing_basis="nondecreasing cumulative monotonic elapsed seconds from invocation start",
        concurrent_model_count=1,
        gpu_telemetry=[g for r in runs for g in r.get("gpu_telemetry", [])],
        task_classification="compute_bound",
        random_seed=828802,
        MODEL_SPECS=MODEL_SPECS,
        target_model="unsloth/Qwen3.8-27B-GGUF",
        inference_substrate=SUBSTRATE,
        inference_substrate_class="model_load_no_generation",
        requested_inference_substrate_class="model_load_no_generation",
        generated_tokens=0,
        verifier_is_oracle=False,
        gate_policy=POLICY,
        health_run=health,
        honest_verdict="complete_" + verdict + "_v828_complete_cost",
        verdict_class=verdict,
        **readiness,
        max_cross_process_prob_diff=summary["max_cross_process_prob_diff"],
        exact_expected_match_rate=summary["exact_expected_match_rate"],
        service_timing_summary=timing,
        cold_model_load_timings_s=[r.get("model_load_s") for r in runs],
        adaptation_guard_overhead=adaptation,
        amdahl_ceiling_summary=amdahl(rows),
        external_hardware_operation_map=external_map(),
        rows=timing,
        per_unit_rows=rows,
        owned_statement_coverage=coverage,
        gate_check_summary=checks,
        preconditions_checked=[
            dict(resource="authenticated_native_runtime_and_heads", available=True),
            dict(resource="exclusive_gpu1", available=len(runs) == 3),
        ],
        sample_size_budget=dict(
            intended_items=100,
            fresh_processes=3,
            intended_forwards=600,
            completed_forwards=sum(r.get("forward_count", 0) for r in runs),
            probability_comparisons=summary["compared_probability_rows"],
            independent_questions=100,
        ),
        current_work_receipts=[r.get("current_work_receipt", {}) for r in runs],
        source_references=work["source_references"],
        code_references=[ref(ROOT / p) for p in [*OWNED, TEST]],
        runtime_references=[r["runtime_reference"] for r in runs if "runtime_reference" in r],
        runtime_evidence=runs,
        root=work["root"],
        qualified_runtime_config_pad512=work["config"],
        test_label_access_count=0,
        claim_scope="native probability parity and measured service cost only; no TEST efficacy or local external-hardware acceleration claim",
        methodology="Three sequential fresh GPU1 processes, one leased native model each, first 100 sealed TEST300 HaluEval/general requests; two teacher-forced memory-cleared padded forwards per item. JSON-only frozen static and online heads; cached feature scoring invokes no model. Durable released TRAIN450 residual learning with CAL150 guards and descriptive paper-inspired shadows. Generated tokens zero. Timing is measurement only.",
    )


def publish(path: Path, value: Json) -> None:
    """Seal every published field so silent summary edits cannot survive cold replay."""
    value["reproducibility_checksum"] = canonical_hash(
        {k: v for k, v in value.items() if k != "reproducibility_checksum"}
    )
    require(len(json.dumps(value, allow_nan=False).encode()) < 10_000_000, "primary_over_10MB")
    atomic_json(path, value)


def replay(path: Path) -> Json:
    """Authenticate sources and recompute native probabilities and cost reductions."""
    began = time.monotonic()
    try:
        value = json.loads(path.read_bytes())
        require(
            value["reproducibility_checksum"]
            == canonical_hash({k: v for k, v in value.items() if k != "reproducibility_checksum"}),
            "checksum_drift",
        )
        for reference in [
            *value["source_references"],
            *value["code_references"],
            *value["runtime_references"],
        ]:
            require(
                sha256_file(Path(reference["path"])) == reference["sha256"], "evidence_hash_drift"
            )
        work = source(Path(value["root"]))
        require(value["source_references"] == work["source_references"], "source_reference_drift")
        rows = value["per_unit_rows"]
        runs = value["runtime_evidence"]
        require(rows == [r for run in runs for r in run["rows"]], "runtime_rows_drift")
        for reference, run in zip(value["runtime_references"], runs, strict=False):
            measured = read(reference)
            require(all(measured[k] == run[k] for k in measured), "retained_runtime_drift")
        summary = reduce_rows(work, rows)
        for key in ("max_cross_process_prob_diff", "exact_expected_match_rate"):
            require(value[key] == summary[key], "reduction_drift")
        for row in rows:
            if "features" in row:
                scored = predict(work, [row])
                require(
                    set(scored) == set(row["probabilities"])
                    and all(
                        abs(v[0] - row["probabilities"][a]) <= 1e-12 for a, v in scored.items()
                    ),
                    "native_scoring_drift",
                )
        readiness = scores(
            work,
            rows,
            runs,
            value["adaptation_guard_overhead"],
            value["gate_check_summary"],
            value["owned_statement_coverage"],
        )
        require(all(value[k] == v for k, v in readiness.items()), "readiness_drift")
        require(
            value["amdahl_ceiling_summary"] == amdahl(rows)
            and value["external_hardware_operation_map"] == external_map(),
            "inventory_drift",
        )
        return dict(
            passed=True,
            gate_policy=POLICY,
            runner_identity=identity(),
            phase_timings_s={"01_replayed": time.monotonic() - began},
        )
    except (OSError, ValueError, KeyError, TypeError) as error:
        return dict(
            passed=False,
            reason=str(error),
            gate_policy=POLICY,
            runner_identity=identity(),
            phase_timings_s={"01_rejected": time.monotonic() - began},
        )


def main(argv: list[str] | None = None) -> int:
    """Run bounded measurement, current gates, one historical health run and publication."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--date", default="20261204")
    parser.add_argument("--output", type=Path, default=ROOT / "results" / (NAME + ".json"))
    parser.add_argument("--worker", type=Path)
    parser.add_argument("--replay", type=Path)
    args = parser.parse_args(argv)
    if args.replay:
        result = replay(args.replay)
        print(json.dumps(result), flush=True)
        return int(not result["passed"])
    if args.worker:
        work = json.loads((args.worker / "work.json").read_bytes())
        return int(worker(work, args.worker, work.get("process", 0))["error"] is not None)
    if args.date != "20261204":
        parser.error("date must be 20261204")
    began = time.monotonic()
    raw = args.output.parent / "raw" / NAME / str(time.time_ns())
    progress("authentication_before")
    work = source(ROOT)
    phases = {"01_authenticated": time.monotonic() - began}
    progress("authentication_after live_measurement_before")
    runs = measure(work, raw / "live", began + 3300)
    phases["02_live_measured"] = time.monotonic() - began
    progress("live_measurement_after durable_adaptation_before")
    adaptation = adapt(work, raw / "adaptation", began + 3300)
    phases["03_adaptation_measured"] = time.monotonic() - began
    progress("durable_adaptation_after current_gates_before")
    checks, coverage = qualify(raw / "checks", began + 4500)
    phases["04_code_gates_complete"] = time.monotonic() - began
    health = dict(ran=[], passed=[], failed=[], timeouts=[], wall_time_s=0.0, affects_gate=False)
    candidate = raw / "candidate.json"
    publish(
        candidate, build(work, runs, adaptation, checks, coverage, health, phases, began, args.date)
    )
    py = str(ROOT / ".venv/bin/python")
    for name, arguments in [
        ("cold_replay", [str(ROOT / CLI), "--replay", str(candidate)]),
        ("verifier_check", ["scripts/adversarial_verify.py", "--json", str(candidate)]),
        ("row_lint", ["scripts/verdict_row_consistency_lint.py", "--strict", str(candidate)]),
    ]:
        progress(name + "_validation_before")
        check = command(
            name,
            [py, *arguments],
            raw / "qa",
            min(180.0, max(1.0, began + 4500 - time.monotonic())),
        )
        checks.append(verifier_check(check) if name == "verifier_check" else check)
        progress(name + "_validation_after")
    phases["05_all_current_gates_complete"] = time.monotonic() - began
    progress("current_gates_after health_run_before")
    health = health_run(raw / "health", min(600.0, max(1.0, began + 4500 - time.monotonic())))
    phases["06_health_complete"] = time.monotonic() - began
    progress("health_run_after publication_before")
    publish(
        args.output,
        build(work, runs, adaptation, checks, coverage, health, phases, began, args.date),
    )
    progress("publication_after_" + str(args.output))
    return 0
