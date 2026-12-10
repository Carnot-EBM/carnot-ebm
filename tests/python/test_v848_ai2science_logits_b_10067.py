"""REQ-V848-AI2SCIENCE-LOGITS-B-1/2/3/4/5/6: authenticate, collect, replay and fail closed."""

from copy import deepcopy
import json
import os
from pathlib import Path
import runpy
import subprocess
import ast
import sys
from types import SimpleNamespace

import numpy as np
import pytest

from carnot.reporting import ai2science_logits_b_10067 as c
from carnot.reporting.current_work_receipt import canonical_hash, sha256_file
from carnot.reporting.acl_logits_a_9983 import features
from carnot.reporting.mmlupro_logits_a_9954 import numeric_diff
from carnot.reporting.readme_logits_a_9903 import token_offsets


def fixture(tmp_path, monkeypatch):
    """SCENARIO-V848-AI2SCIENCE-LOGITS-B-2: use deterministic CPU logits and real sidecars."""

    def compact_json(path, value):
        path.parent.mkdir(parents=True, exist_ok=True)
        pending = path.with_suffix(".pending")
        pending.write_text(json.dumps(value, sort_keys=True))
        pending.replace(path)

    monkeypatch.setattr(c, "retained_atomic_json", compact_json)

    model_path = tmp_path / "model.gguf"
    model_path.write_bytes(b"weights")
    native = tmp_path / "native.so"
    native.write_bytes(b"native")
    row = dict(
        item_id="lettucedetect-acl:train:0",
        source_row_id="0",
        question_sha256="digest",
        shard="a",
        source_split="train",
        question="why",
        answer="é",
        static_role="TRAIN360",
        selection_order=0,
        tokens_cond=[9, 1, 2],
        tokens_uncond=[8, 1, 2],
        total_tokens_cond=3,
        total_tokens_uncond=3,
        answer_start=1,
        answer_start_uncond=1,
        answer_token_count=2,
    )
    rows = [
        dict(
            row,
            item_id=f"lettucedetect-acl:train:{i}",
            source_row_id=str(i),
            source_split="train" if i < 360 else ("validation" if i < 600 else "test"),
            selection_order=i,
            question_sha256=str(i),
            shard="a" if i < 450 else "b",
            static_role="TRAIN360" if i < 360 else ("CAL240" if i < 600 else "TEST300"),
        )
        for i in range(900)
    ]
    cfg = dict(
        env_vars={"CUDA_VISIBLE_DEVICES": "1"},
        pad_length=512,
        llama_kwargs=dict(
            model_path=str(model_path), n_ctx=2048, n_batch=512, n_ubatch=512, flash_attn=True
        ),
        cuda_device_index=1,
        generated_tokens=0,
        execution_mode="dual_pass",
        reset_method="memory_clear",
    )
    runtime = dict(
        qualified_runtime_config_pad512=cfg,
        pad512_runtime_ready_score=1,
        dual_pass_isolation_ready_score=1,
        work=dict(
            model=dict(sha256=sha256_file(model_path)),
            native_libraries=[c.ref(native)],
            pad_token_id=0,
        ),
        gpu_telemetry=dict(samples=[dict(index=1, uuid="gpu1")]),
    )
    c.atomic_json(tmp_path / "public.json", dict(rows=rows))
    c.atomic_json(tmp_path / "shard-b.json", dict(rows=rows[450:900]))
    authority = dict(
        evaluator_vault_unopened=True,
        ai2science_cohort_authority_ready_score=1,
        public_roster_reference=c.ref(tmp_path / "public.json"),
        shard_roster_references={"b": c.ref(tmp_path / "shard-b.json")},
    )
    pins = {}
    for name, value in zip(
        c.PINS,
        [authority, runtime, dict(contract_ready_score=1, milestone="2026.12.848")],
        strict=True,
    ):
        c.atomic_json(tmp_path / name, value)
        pins[name] = sha256_file(tmp_path / name)
    monkeypatch.setattr(c, "PINS", pins)
    monkeypatch.setattr(c, "SHARD_PIN", authority["shard_roster_references"]["b"]["sha256"])
    monkeypatch.setattr(c, "CONFIG_PIN", canonical_hash(cfg))
    monkeypatch.setattr(c, "MODEL_HASH", sha256_file(model_path))
    monkeypatch.setattr(
        c,
        "gpu_sample",
        lambda name: dict(
            phase=name,
            uuid="gpu1",
            used_mb=4,
            monitor_available=True,
            task_id=c.TASK,
            experiment_id=10067,
        ),
    )
    for key in list(os.environ):
        if key.startswith(("CUDA_", "GGML_CUDA_")) or key == "CUBLAS_WORKSPACE_CONFIG":
            monkeypatch.delenv(key)
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "1")

    class Model:
        metadata = {"general.architecture": "qwen35"}

        def __init__(self, **kwargs):
            self.closed = False

        def token_eos(self):
            return 0

        def tokenize(self, text, **kwargs):
            return [9 if text.startswith(b"Question") else 8] + (
                [1, 2] if text.endswith("é".encode()) else []
            )

        def detokenize(self, tokens):
            return {1: b"\xc3", 2: b"\xa9"}[tokens[0]]

        def close(self):
            self.closed = True

    class Lease:
        document = {"phase": "preflight"}

        @classmethod
        def acquire(cls, **kwargs):
            return cls()

        def transition(self, phase, **kwargs):
            self.document = {"phase": phase}

        def heartbeat(self):
            pass

        def release(self):
            return {"released": True}

        def close(self):
            pass

    monkeypatch.setattr(c, "GpuLease", Lease)
    monkeypatch.setitem(
        sys.modules,
        "llama_cpp",
        SimpleNamespace(Llama=Model, llama_supports_gpu_offload=lambda: True),
    )
    monkeypatch.setattr(
        c, "forward", lambda *args: np.arange(24, dtype=np.float32).reshape(3, 8) / 7
    )
    return c.source(tmp_path)


def test_sources_and_offsets(tmp_path, monkeypatch):
    """REQ-V848-AI2SCIENCE-LOGITS-B-1/3: pins precede model access and offsets preserve split UTF-8."""
    work = fixture(tmp_path, monkeypatch)
    assert len(work["roster"]) == 450
    assert [r["selection_order"] for r in work["roster"]] == list(range(450, 900))
    assert work["config"]["llama_kwargs"]["n_ctx"] == 512
    assert c.envelope()["milestone"] == "2026.12.848"
    assert c.envelope()["task_id"] == "exp10067-ai2science-logits-b"
    assert c.envelope()["experiment_id"] == 10067
    assert isinstance(c.envelope()["random_seed"], int)
    assert c.envelope()["reproducibility_checksum"].startswith("sha256:")
    model = sys.modules["llama_cpp"].Llama()
    assert c.prepare(model, work["roster"][0]) == [1, 2]
    assert token_offsets(model, [1, 2], "é") == [[0, 1], [1, 2]]
    bad = deepcopy(work["roster"][0])
    bad["answer_start"] = 2
    with pytest.raises(ValueError):
        c.prepare(model, bad)
    bad = deepcopy(work["roster"])
    bad[0]["labels"] = []
    with pytest.raises(ValueError):
        c.validate_roster(bad)
    with pytest.raises(ValueError):
        c.validate_roster([])
    with pytest.raises(ValueError):
        c.read(dict(path=str(tmp_path / "evaluator_vault.json"), sha256="x"))
    with pytest.raises(ValueError):
        c.read(dict(path=str(tmp_path / "public.json"), sha256="x"))
    monkeypatch.setattr(c, "CONFIG_PIN", "bad")
    with pytest.raises(ValueError):
        c.source(tmp_path)


@pytest.mark.parametrize("severity,passed", [(-1, True), (0, True), (1, False), (2, False)])
def test_verifier(tmp_path, severity, passed):
    """REQ-V848-AI2SCIENCE-LOGITS-B-6: all four severity branches use the unified predicate."""
    report = dict(
        reports=[
            dict(
                loaded=True,
                max_severity=severity,
                warning_count=int(severity == 1),
                critical_count=int(severity == 2),
                flags=[]
                if severity == -1
                else [dict(severity={0: "info", 1: "warning", 2: "critical"}[severity])],
            )
        ]
    )
    p = tmp_path / "report.json"
    c.atomic_json(p, report)
    result = dict(stdout_reference=c.ref(p), timed_out=False, exit_code=int(severity >= 0))
    assert c.verifier_check(result)["passed"] is passed
    result["timed_out"] = True
    assert not c.verifier_check(result)["passed"]
    assert not c.verifier_check({})["passed"]
    report["reports"][0].update(max_severity=0, warning_count=1, flags=[])
    c.atomic_json(p, report)
    result.update(stdout_reference=c.ref(p), timed_out=False)
    assert not c.verifier_check(result)["passed"]


def test_collection_publication_and_replay(tmp_path, monkeypatch):
    """REQ-V848-AI2SCIENCE-LOGITS-B-2/4/5/6: 900 collection calls and 45 exact archived pairs."""
    work = fixture(tmp_path, monkeypatch)
    raw = tmp_path / "run"
    clock = c.Clock(raw / "phases.jsonl")
    runtime = c.collect(work, raw / "worker", clock)
    assert not runtime["error"]
    assert len(runtime["rows"]) == 450
    assert len(runtime["raw_pairs"]) == 45
    assert [r["selection_order"] for r in runtime["rows"]] == list(range(450, 900))
    assert [r["selection_order"] for r in runtime["raw_pairs"]] == list(range(450, 900, 10))
    assert runtime["current_work_receipt"]["invocation_counts"]["forward_calls_completed"] == 902
    assert runtime["spot_check_max_abs_logit_error"] == 0.0
    assert len(list((raw / "worker/checkpoints").glob("*.jsonl"))) == 450
    coverage = dict(percent_covered=100.0, excluded=0)
    checks = [dict(name=n, passed=True) for n in c.REQUIRED]
    health = dict(affects_gate=False, ran=[], failed=["historical"], timeouts=[])
    artifact = c.build(work, runtime, checks, coverage, health, raw, "20261210", clock)
    assert artifact["ai2science_logits_b_ready_score"] == 1
    verify_payload(tmp_path, artifact, "completed")
    assert artifact["milestone"] == "2026.12.848"
    assert artifact["task_id"] == "exp10067-ai2science-logits-b"
    assert artifact["experiment_id"] == 10067
    assert type(artifact["experiment_id"]) is int
    assert artifact["gate_policy"] == "current_milestone_only_v1"
    assert artifact["verifier_is_oracle"] is False
    assert artifact["per_unit_rows"]
    assert len(json.dumps(artifact).encode()) < 10_000_000
    assert isinstance(artifact["random_seed"], int)
    assert artifact["random_seed"] == 10067
    assert artifact["reproducibility_checksum"].startswith("sha256:")
    assert artifact["reproducibility_checksum"] == canonical_hash(
        {k: v for k, v in artifact.items() if k != "reproducibility_checksum"}
    )
    assert (
        artifact["checkpoint_resume_reference"]
        == artifact["checkpoint_resume_summary"]["sidecar_reference"]
    )
    assert artifact["evaluator_vault_opened"] is False
    assert artifact["label_access_count"] == 0
    assert artifact["run_spec"]["collection_forwards"] == 900
    assert artifact["total_live_forwards"] == 902
    assert artifact["raw_pair_count"] == 45
    assert artifact["shard_spec"] == dict(shard_id="b", start=450, end=900, item_count=450)
    assert not {
        "requested_live_forwards",
        "slice_start",
        "slice_end",
        "shard_item_count",
    }.intersection(artifact)
    assert isinstance(artifact["phase_timings_s"], dict)
    assert set(c.PHASES) <= artifact["phase_timings_s"].keys()
    assert "references" not in artifact["checkpoint_resume_summary"]
    assert (
        len(c.read(artifact["checkpoint_resume_summary"]["sidecar_reference"])["references"]) == 450
    )
    ingredients = c.read(artifact["prefix_drift_reference"])
    assert len(ingredients["rows"]) == 450
    assert ingredients["rows"][0]["prefix_energy_drift_t"][0] == 0.0
    assert ingredients["rows"][0]["prefix_probability_drift_t"][0] == 0.0
    assert artifact["checkpoint_resume_summary"]["max_abs_diff"] == 0.0
    assert artifact["health_run"]["failed"] == ["historical"]
    path = raw / "candidate.json"
    c.publish(path, artifact)
    cold = subprocess.run(
        [
            str(c.ROOT / ".venv/bin/python"),
            "-I",
            "-c",
            "import runpy; runpy.run_path(" + repr(str(c.ROOT / c.CLI)) + ",run_name='__main__')",
            "--verify",
            str(path),
        ],
        cwd="/tmp",
        capture_output=True,
        text=True,
        check=False,
        timeout=90,
    )
    assert cold.returncode == 0, cold.stdout + cold.stderr
    assert artifact["owned_statement_coverage"]["percent_covered"] == 100.0
    assert artifact["checkpoint_resume_max_abs_diff"] == 0.0
    outcome = c.replay(path)
    assert outcome["passed"], outcome
    originals = {
        key: c.read(artifact[key])
        for key in [
            "work_reference",
            "runtime_reference",
            "shard_records_reference",
            "token_traces_reference",
            "sidecar_manifest_reference",
        ]
    }
    pristine = deepcopy(artifact)

    def reset():
        artifact.clear()
        artifact.update(deepcopy(pristine))
        for key, value in originals.items():
            c.atomic_json(Path(artifact[key]["path"]), value)
            artifact[key] = c.ref(Path(artifact[key]["path"]))
        c.publish(path, artifact)

    def rebind(key, value):
        c.atomic_json(Path(artifact[key]["path"]), value)
        artifact[key] = c.ref(Path(artifact[key]["path"]))

    bad = deepcopy(originals["work_reference"])
    bad["code_references"][0]["sha256"] = "bad"
    rebind("work_reference", bad)
    c.publish(path, artifact)
    assert c.replay(path)["error"] == "source_or_code_drift"
    reset()
    bad = deepcopy(originals["shard_records_reference"])
    bad["rows"][0]["status"] = "bad"
    rebind("shard_records_reference", bad)
    c.publish(path, artifact)
    assert c.replay(path)["error"] == "sidecar_drift"
    reset()
    bad_runtime = deepcopy(originals["runtime_reference"])
    bad_runtime["token_traces"][0]["answer_byte_offsets"][0] = [0, 2]
    rebind("runtime_reference", bad_runtime)
    rebind("token_traces_reference", dict(rows=bad_runtime["token_traces"]))
    c.publish(path, artifact)
    assert c.replay(path)["error"] == "trace_alignment_drift"
    reset()
    bad_runtime = deepcopy(originals["runtime_reference"])
    bad_manifest = deepcopy(originals["sidecar_manifest_reference"])
    pair = bad_manifest["rows"][0]
    original_array = c.read(pair["conditional"])
    changed = original_array.copy()
    changed[0, 1] += 1
    array_path = Path(pair["conditional"]["path"])
    np.save(array_path, changed)
    pair["conditional"] = c.ref(array_path)
    bad_runtime["raw_pairs"] = bad_manifest["rows"]
    rebind("runtime_reference", bad_runtime)
    rebind("sidecar_manifest_reference", bad_manifest)
    c.publish(path, artifact)
    assert c.replay(path)["error"] == "raw_feature_drift"
    np.save(array_path, original_array)
    reset()
    corrupted = dict(artifact, experiment_id=1)
    path.write_text(json.dumps(corrupted))
    assert c.replay(path)["error"] == "artifact_checksum_drift"
    reset()
    checkpoint_path = raw / "worker/checkpoints/001.jsonl"
    checkpoint_bytes = checkpoint_path.read_bytes()
    changed_checkpoint = json.loads(checkpoint_bytes)
    changed_checkpoint["row"]["status"] = "tampered"
    c.checkpoint(checkpoint_path, work, 1, changed_checkpoint)
    bad_runtime = deepcopy(originals["runtime_reference"])
    summary = bad_runtime["checkpoint_resume_summary"]
    sidecar_path = Path(summary["sidecar_reference"]["path"])
    sidecar = c.read(summary["sidecar_reference"])
    sidecar["references"][1] = c.ref(checkpoint_path)
    c.atomic_json(sidecar_path, sidecar)
    summary["sidecar_reference"] = c.ref(sidecar_path)
    rebind("runtime_reference", bad_runtime)
    artifact["checkpoint_resume_summary"] = bad_runtime["checkpoint_resume_summary"]
    c.publish(path, artifact)
    assert c.replay(path)["error"] == "checkpoint_replay_drift"
    checkpoint_path.write_bytes(checkpoint_bytes)
    sidecar["references"][1] = c.ref(checkpoint_path)
    c.atomic_json(sidecar_path, sidecar)
    reset()
    artifact["total_live_forwards"] += 1
    c.publish(path, artifact)
    assert not c.replay(path)["passed"]
    reset()
    summary = artifact["checkpoint_resume_summary"]
    sidecar_path = Path(summary["sidecar_reference"]["path"])
    original_sidecar = c.read(summary["sidecar_reference"])
    c.atomic_json(sidecar_path, dict(references=[]))
    bad_runtime = deepcopy(originals["runtime_reference"])
    bad_runtime["checkpoint_resume_summary"]["sidecar_reference"] = c.ref(sidecar_path)
    rebind("runtime_reference", bad_runtime)
    c.publish(path, artifact)
    assert c.replay(path)["error"] == "checkpoint_sidecar_count_drift"
    c.atomic_json(sidecar_path, original_sidecar)
    reset()
    drift_path = Path(artifact["prefix_drift_reference"]["path"])
    original_drift = c.read(artifact["prefix_drift_reference"])
    c.atomic_json(drift_path, dict(rows=[]))
    artifact["prefix_drift_reference"] = c.ref(drift_path)
    c.publish(path, artifact)
    assert c.replay(path)["error"] == "prefix_drift_sidecar_drift"
    c.atomic_json(drift_path, original_drift)
    reset()
    c.publish(path, artifact)
    data = json.loads(Path(artifact["token_traces_reference"]["path"]).read_text())
    data["rows"][0]["answer_byte_offsets"][0] = [0, 2]
    c.atomic_json(Path(artifact["token_traces_reference"]["path"]), data)
    assert not c.replay(path)["passed"]
    assert not c.ready(work, runtime, [], coverage)
    runtime["error"] = "external unavailable"
    assert (
        c.build(work, runtime, checks, coverage, health, raw, "20261210", clock)["verdict_class"]
        == "disqualified"
    )
    assert features(np.arange(24).reshape(3, 8), np.arange(24).reshape(3, 8), [1, 2])[
        "evidence_alignment"
    ]["diagnostic_only"]


@pytest.mark.parametrize(
    "failure", ["environment", "device", "model", "forward", "deadline", "fresh_deadline"]
)
def test_collection_failure_releases(tmp_path, monkeypatch, failure):
    """SCENARIO-V848-AI2SCIENCE-LOGITS-B-2: cleanup retains honest evidence on failure."""
    work = fixture(tmp_path, monkeypatch)
    budget = 3272
    if failure == "environment":
        monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "0")
    elif failure == "device":
        work["device_uuid"] = "other"
    elif failure == "model":
        sys.modules["llama_cpp"].Llama.metadata = {}
    elif failure == "forward":

        def broken(*args):
            raise RuntimeError("native failed")

        monkeypatch.setattr(c, "forward", broken)
    elif failure == "fresh_deadline":
        real_forward = c.forward
        expiry = c.time.monotonic_ns() + 10**15
        calls = []

        def expire(*args):
            calls.append(1)
            result = real_forward(*args)
            if len(calls) == 2:
                monkeypatch.setattr(c.time, "monotonic_ns", lambda: expiry)
            return result

        monkeypatch.setattr(c, "forward", expire)
    else:
        budget = 0
    result = c.collect(work, tmp_path / "failed", c.Clock(tmp_path / "phases.jsonl"), budget)
    assert result["error"]
    assert result["spot_check_max_abs_logit_error"] is None
    if failure == "environment":
        blocked = c.build(
            work,
            result,
            [],
            dict(percent_covered=100.0, excluded=0),
            {},
            tmp_path,
            "20261210",
            c.Clock(tmp_path / "phases.jsonl"),
        )
        assert blocked["inference_substrate_class"] == "blocked_no_run"
        assert blocked["honest_verdict"].startswith("blocked_")
        verify_payload(tmp_path, blocked, "blocked")


def test_qualify(tmp_path, monkeypatch):
    """REQ-V848-AI2SCIENCE-LOGITS-B-6: actual owned statement analysis and AST consumers define gates."""
    calls = []
    monkeypatch.setattr(c, "code_importers", lambda *args: ["tests/python/test_other.py"])
    monkeypatch.setattr(
        c,
        "command",
        lambda name, argv, raw, timeout: calls.append((name, argv)) or dict(name=name, passed=True),
    )

    class Cov:
        def __init__(self, **kwargs):
            pass

        def load(self):
            pass

        def set_option(self, *args):
            pass

        def analysis2(self, name):
            return name, [1, 2], [], [], ""

    monkeypatch.setattr(c, "Coverage", Cov)
    checks, coverage = c.qualify(tmp_path)
    assert coverage["percent_covered"] == 100.0
    assert all(r["passed"] for r in checks)
    assert "tests/python/test_other.py" in calls[0][1]

    class Stop:
        def __init__(self):
            self.count = 0

        def wait(self, n):
            self.count += 1
            return self.count == 2

    c.heartbeat(Stop())
    sample = c.gpu_sample("test")
    assert sample["task_id"] == c.TASK and sample["experiment_id"] == 10067


def test_runner(tmp_path, monkeypatch):
    """REQ-V848-AI2SCIENCE-LOGITS-B-5/6: runner clocks precede work, gates precede bounded health."""
    work = fixture(tmp_path, monkeypatch)
    real_collect = c.collect
    runtime = real_collect(work, tmp_path / "worker", c.Clock(tmp_path / "worker-phases"))
    monkeypatch.setattr(c, "source", lambda root: work)
    monkeypatch.setattr(c, "collect", lambda *args, **kwargs: runtime)
    monkeypatch.setattr(
        c,
        "qualify",
        lambda raw: (
            [
                dict(name=n, passed=True)
                for n in c.REQUIRED
                if n not in ["cold_replay", "adversarial", "row_lint"]
            ],
            dict(percent_covered=100.0, excluded=0),
        ),
    )

    def check(name, argv, *args):
        passed = c.replay(Path(argv[-1]))["passed"] if name == "cold_replay" else True
        return dict(name=name, passed=passed)

    monkeypatch.setattr(c, "command", check)
    monkeypatch.setattr(c, "verifier_check", lambda r: r)
    health_calls = []
    monkeypatch.setattr(
        c,
        "health_run",
        lambda raw, budget: (
            health_calls.append(budget)
            or dict(affects_gate=False, ran=["repository_suite"], failed=[], timeouts=[])
        ),
    )
    output = tmp_path / "final.json"
    assert c.main(["--raw", str(tmp_path / "main"), "--output", str(output)]) == 0
    assert health_calls
    assert json.loads(output.read_text())["ai2science_logits_b_ready_score"] == 1
    monkeypatch.setattr(c, "replay", lambda path: dict(passed=True))
    assert c.main(["--verify", str(output)]) == 0
    monkeypatch.setattr(c, "main", lambda *args, **kwargs: 0)
    monkeypatch.setattr(sys, "argv", [c.CLI])
    with pytest.raises(SystemExit) as outcome:
        runpy.run_path(str(c.ROOT / c.CLI), run_name="__main__")
    assert outcome.value.code == 0


def test_source_native_and_roster_controls(tmp_path, monkeypatch):
    """SCENARIO-V848-AI2SCIENCE-LOGITS-B-1: rehashed invalid authority inputs still fail closed."""
    fixture(tmp_path, monkeypatch)
    names = list(c.PINS)
    runtime_path = tmp_path / names[1]
    runtime = json.loads(runtime_path.read_text())
    runtime["work"]["model"]["sha256"] = "wrong"
    c.atomic_json(runtime_path, runtime)
    c.PINS[names[1]] = sha256_file(runtime_path)
    with pytest.raises(ValueError, match="model_native_hash_drift"):
        c.source(tmp_path)
    runtime["work"]["model"]["sha256"] = c.MODEL_HASH
    c.atomic_json(runtime_path, runtime)
    c.PINS[names[1]] = sha256_file(runtime_path)
    public_path = tmp_path / "public.json"
    c.atomic_json(public_path, dict(rows=[]))
    authority_path = tmp_path / names[0]
    authority = json.loads(authority_path.read_text())
    authority["public_roster_reference"] = c.ref(public_path)
    c.atomic_json(authority_path, authority)
    c.PINS[names[0]] = sha256_file(authority_path)
    with pytest.raises(ValueError, match="public_roster_identity_drift"):
        c.source(tmp_path)


def test_rehashed_shard_must_match_public_roster(tmp_path, monkeypatch):
    """REQ-V848-AI2SCIENCE-LOGITS-B-1: valid hashes cannot excuse changed shard contents."""
    fixture(tmp_path, monkeypatch)
    authority_name = next(iter(c.PINS))
    authority_path = tmp_path / authority_name
    authority = json.loads(authority_path.read_bytes())
    shard_path = Path(authority["shard_roster_references"]["b"]["path"])
    shard = c.read(authority["shard_roster_references"]["b"])
    shard["rows"][0]["question"] = "changed question"
    c.atomic_json(shard_path, shard)
    authority["shard_roster_references"]["b"] = c.ref(shard_path)
    monkeypatch.setattr(c, "SHARD_PIN", sha256_file(shard_path))
    c.atomic_json(authority_path, authority)
    c.PINS[authority_name] = sha256_file(authority_path)
    with pytest.raises(ValueError, match="shard_public_binding_drift"):
        c.source(tmp_path)


def test_logit_only_diagnostics():
    """REQ-V848-AI2SCIENCE-LOGITS-B-3: exact causal probabilities, token identities and branch stability."""
    z = np.arange(36, dtype=np.float32).reshape(3, 12) / 7
    u = z.copy()
    u[:, 1] += 2
    value = features(z, u, [1, 2])
    p = np.exp(z[:-1] - z[:-1].max(axis=1, keepdims=True))
    p /= p.sum(axis=1, keepdims=True)
    assert np.allclose(value["evidence_alignment"]["predictability_t"], p[[0, 1], [1, 2]])
    assert value["gray_box_stability"]["k"] == 10
    assert all(0 <= x <= 1 for x in value["gray_box_stability"]["topk_jaccard_t"])
    top = value["gray_box_stability"]["conditional"]
    assert top["topk_token_ids_t"][0] == list(range(11, 1, -1))
    assert np.allclose(top["topk_probabilities_t"][0], p[0, 11:1:-1])
    drift = c.prefix_drift(
        [
            dict(
                item_id="x",
                delta_E_tok_ctx_t=[2.0, 6.0],
                nll_cond_t=[1.0, 5.0],
                nll_uncond_t=[1.0, 3.0],
            )
        ]
    )
    assert drift["rows"][0]["prefix_energy_drift_t"] == [0.0, 2.0]
    assert drift["rows"][0]["prefix_probability_drift_t"] == [0.0, 1.0]


def test_checkpoint_resume_and_tamper(tmp_path, monkeypatch):
    """REQ-V848-AI2SCIENCE-LOGITS-B-4: resumed outputs equal uninterrupted outputs exactly."""
    work = fixture(tmp_path, monkeypatch)
    baseline = c.collect(work, tmp_path / "baseline", c.Clock(tmp_path / "base-phases"))
    real_forward = c.forward
    calls = []

    def interrupted(*args):
        calls.append(1)
        if len(calls) == 35:
            raise RuntimeError("simulated_interruption")
        return real_forward(*args)

    monkeypatch.setattr(c, "forward", interrupted)
    raw = tmp_path / "interrupted"
    partial = c.collect(work, raw, c.Clock(tmp_path / "part-phases"))
    assert partial["error"] and 0 < len(partial["rows"]) < 450
    monkeypatch.setattr(c, "forward", real_forward)
    resumed = c.collect(work, raw, c.Clock(tmp_path / "resume-phases"))
    assert resumed["error"] is None
    assert numeric_diff(resumed["rows"], baseline["rows"]) == 0.0
    assert numeric_diff(resumed["token_traces"], baseline["token_traces"]) == 0.0
    assert resumed["checkpoint_resume_summary"]["resumed_item_count"] == len(partial["rows"])
    assert resumed["checkpoint_resume_summary"]["max_abs_diff"] == 0.0
    again = c.collect(work, raw, c.Clock(tmp_path / "again-phases"))
    assert again["checkpoint_resume_summary"]["resumed_item_count"] == 450
    assert again["collection_forwards_this_invocation"] == 0
    assert again["rows"] == baseline["rows"]
    gap = raw / "checkpoints/001.jsonl"
    saved_gap = gap.read_bytes()
    gap.unlink()
    invalid = c.collect(work, raw, c.Clock(tmp_path / "gap-phases"))
    assert "checkpoint_noncontiguous" in invalid["error"]
    gap.write_bytes(saved_gap)
    checkpoint = raw / "checkpoints/000.jsonl"
    payload = json.loads(checkpoint.read_text())
    assert isinstance(payload["random_seed"], int)
    assert payload["reproducibility_checksum"].startswith("sha256:")
    payload["row"]["token_ids"][0] += 1
    checkpoint.write_text(json.dumps(payload) + "\n")
    with pytest.raises(ValueError, match="checkpoint_checksum_drift"):
        c.load_checkpoint(checkpoint, work, 0)
    c.checkpoint(checkpoint, work, 0, payload)
    with pytest.raises(ValueError, match="checkpoint_identity_drift"):
        c.load_checkpoint(checkpoint, work, 1)
    with pytest.raises(ValueError, match="private_label_access_forbidden"):
        c.read(dict(path=str(tmp_path / "span_vault.json"), sha256="x"))


def test_fresh_forward_drift(tmp_path, monkeypatch):
    """REQ-V848-AI2SCIENCE-LOGITS-B-2: fresh-forward checks detect changing native logits."""
    work = fixture(tmp_path, monkeypatch)
    calls = []

    def changing(*args):
        calls.append(1)
        return np.arange(24, dtype=np.float32).reshape(3, 8) / 7 + len(calls)

    monkeypatch.setattr(c, "forward", changing)
    result = c.collect(work, tmp_path / "drift", c.Clock(tmp_path / "drift-phases"))
    assert result["error"] and "fresh_forward_drift" in result["error"]


def test_health_evidence(tmp_path, monkeypatch):
    """REQ-V848-AI2SCIENCE-LOGITS-B-6: preserve failures and timeouts without affecting gates."""

    def command(name, argv, raw, budget):
        output = tmp_path / (name + ".stdout")
        output.write_text("FAILED case - broken\nERROR other\nE failure detail\n")
        return dict(
            name=name,
            argv=argv,
            passed=False,
            timed_out=name == "repository_suite",
            stdout_reference=c.ref(output),
            stderr_reference=c.ref(output),
        )

    monkeypatch.setattr(c, "command", command)
    result = c.health_run(tmp_path)
    assert result["affects_gate"] is False
    assert result["failed"] == ["historical_e2e"]
    assert result["timeouts"] == ["repository_suite"]
    assert len(result["failure_details"]) == 12
    assert result["passed"] == []
    assert result["ran"][1][-2:] == ["tests/python", "-q"]


def verify_payload(tmp_path, payload, name):
    """REQ-V848-AI2SCIENCE-LOGITS-B-4: verify complete schema with real CLI."""
    payload = deepcopy(payload)
    payload["duration_s"] = 123.456
    if name == "completed":
        # Exact zero error creates an info flag. Test counts with an honest failed exactness gate.
        assert payload["total_live_forwards"] == 902
        assert payload["inference_substrate_class"] == "model_load_no_generation"
        payload.update(
            spot_check_max_abs_logit_error=0.125,
            ai2science_logits_b_ready_score=0,
            verdict_class="disqualified",
            honest_verdict="complete_disqualified_v848_ai2science_logits_b",
            methodology="Synthetic completed collection tests production counts and a failed exactness gate.",
        )
    path = tmp_path / (name + "-schema.json")
    c.publish(path, payload)
    result = subprocess.run(
        [
            str(c.ROOT / ".venv/bin/python"),
            str(c.ROOT / "scripts/adversarial_verify.py"),
            "--json",
            str(path),
        ],
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )
    report = json.loads(result.stdout)["reports"][0]
    assert report["flag_count"] == 0, report
    assert not [
        f for f in report["flags"] if f["kind"] in ("TAUTOLOGY", "SUBSTRATE_CLASS_MISMATCH")
    ]


def test_defining_imports():
    """REQ-V848-AI2SCIENCE-LOGITS-B-6: helpers come from their defining modules."""
    for name in c.OWNED:
        tree = ast.parse((c.ROOT / name).read_text())
        for node in ast.walk(tree):
            if (
                isinstance(node, ast.ImportFrom)
                and node.module
                and node.module.startswith("carnot.")
            ):
                module_path = c.ROOT / "python" / (node.module.replace(".", "/") + ".py")
                definitions = ast.parse(module_path.read_text())
                names = {getattr(n, "name", None) for n in definitions.body}
                names.update(
                    t.id
                    for n in definitions.body
                    if isinstance(n, ast.Assign)
                    for t in n.targets
                    if isinstance(t, ast.Name)
                )
                assert all(a.name in names for a in node.names), (node.module, node.names)
