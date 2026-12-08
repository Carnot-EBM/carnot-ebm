"""REQ-ACL-9983-1/2/3/4/5/6: authenticate, collect, replay and fail closed."""

from copy import deepcopy
import json
import os
from pathlib import Path
import runpy
import sys
from types import SimpleNamespace

import numpy as np
import pytest

from carnot.reporting import acl_logits_a_9983 as c


def fixture(tmp_path, monkeypatch):
    """SCENARIO-ACL-9983-2: deterministic small-vocabulary runtime, real sidecars."""

    def compact(path, value):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(value))

    monkeypatch.setattr(c, "atomic_json", compact)
    model_path = tmp_path / "model.gguf"
    model_path.write_bytes(b"weights")
    native = tmp_path / "native.so"
    native.write_bytes(b"native")
    row = dict(
        item_id="lettucedetect-acl:train:0",
        source_row_id="0",
        source_split="train",
        context="evidence",
        context_sha256="digest",
        question="why",
        answer="é",
        static_role="TRAIN300",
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
            selection_order=i,
            context_sha256=str(i),
        )
        for i in range(840)
    ]
    cfg = dict(
        env_vars={"CUDA_VISIBLE_DEVICES": "1"},
        pad_length=1024,
        llama_kwargs=dict(model_path=str(model_path), n_ctx=1024, n_batch=1024, n_ubatch=1024),
        cuda_device_index=1,
        generated_tokens=0,
        execution_mode="dual_pass",
        reset_method="memory_clear",
    )
    runtime = dict(
        qualified_runtime_config_pad1024=cfg,
        pad1024_runtime_ready_score=1,
        dual_pass_isolation_ready_score=1,
        work=dict(
            model=dict(sha256=c.sha256_file(model_path)),
            native_libraries=[c.ref(native)],
            pad_token_id=0,
        ),
        gpu_telemetry=dict(samples=[dict(index=1, uuid="gpu1")]),
    )
    c.atomic_json(tmp_path / "public.json", dict(rows=rows))
    authority = dict(
        acl_cohort_authority_ready_score=1, public_roster_reference=c.ref(tmp_path / "public.json")
    )
    pins = {}
    for name, value in zip(c.PINS, [authority, runtime], strict=True):
        c.atomic_json(tmp_path / name, value)
        pins[name] = c.sha256_file(tmp_path / name)
    monkeypatch.setattr(c, "PINS", pins)
    monkeypatch.setattr(c, "SHARD_PIN", authority["public_roster_reference"]["sha256"])
    monkeypatch.setattr(c, "CONFIG_PIN", c.canonical_hash(cfg))
    monkeypatch.setattr(c, "MODEL_HASH", c.sha256_file(model_path))
    monkeypatch.setattr(
        c,
        "gpu_sample",
        lambda name: dict(
            phase=name,
            uuid="gpu1",
            used_mb=4,
            monitor_available=True,
            task_id=c.TASK,
            experiment_id=9983,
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
            return [9 if text.startswith(b"Context") else 8] + (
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
    """REQ-ACL-9983-1/3: pins precede model access and offsets preserve split UTF-8."""
    work = fixture(tmp_path, monkeypatch)
    assert len(work["roster"]) == 280
    assert c.envelope()["milestone"] == "2026.12.842"
    assert c.envelope()["task_id"] == "exp9983-acl-logits-a"
    assert c.envelope()["experiment_id"] == 9983
    model = sys.modules["llama_cpp"].Llama()
    assert c.prepare(model, work["roster"][0]) == [1, 2]
    assert c.token_offsets(model, [1, 2], "é") == [[0, 1], [1, 2]]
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
    """REQ-ACL-9983-6: all four severity branches use the unified predicate."""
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
    """REQ-ACL-9983-2/4/5: exactly 560 calls and 28 bit-exact archived pairs."""
    work = fixture(tmp_path, monkeypatch)
    raw = tmp_path / "run"
    clock = c.Clock(raw / "phases.jsonl")
    runtime = c.collect(work, raw / "worker", clock)
    assert not runtime["error"]
    assert len(runtime["rows"]) == 280
    assert len(runtime["raw_pairs"]) == 28
    assert runtime["current_work_receipt"]["invocation_counts"]["forward_calls_completed"] == 560
    assert runtime["spot_check_max_abs_logit_error"] == 0.0
    assert len(list((raw / "worker/checkpoints").glob("*.json"))) == 280
    coverage = dict(percent_covered=100.0, excluded=0)
    checks = [dict(name=n, passed=True) for n in c.REQUIRED]
    health = dict(affects_gate=False, ran=[], failed=["historical"], timeouts=[])
    artifact = c.build(work, runtime, checks, coverage, health, raw, "20261208", clock)
    assert artifact["acl_logits_a_ready_score"] == 1
    assert artifact["milestone"] == "2026.12.842"
    assert artifact["task_id"] == "exp9983-acl-logits-a"
    assert artifact["experiment_id"] == 9983
    assert artifact["health_run"]["failed"] == ["historical"]
    path = raw / "candidate.json"
    c.publish(path, artifact)
    outcome = c.replay(path)
    assert outcome["passed"], outcome
    originals = {
        key: c.read(artifact[key])
        for key in [
            "work_reference",
            "runtime_reference",
            "shard_features_reference",
            "token_traces_reference",
            "raw_npy_manifest_reference",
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
    bad = deepcopy(originals["shard_features_reference"])
    bad["rows"][0]["status"] = "bad"
    rebind("shard_features_reference", bad)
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
    bad_manifest = deepcopy(originals["raw_npy_manifest_reference"])
    pair = bad_manifest["rows"][0]
    original_array = c.read(pair["conditional"])
    changed = original_array.copy()
    changed[0, 1] += 1
    array_path = Path(pair["conditional"]["path"])
    np.save(array_path, changed)
    pair["conditional"] = c.ref(array_path)
    bad_runtime["raw_pairs"] = bad_manifest["rows"]
    rebind("runtime_reference", bad_runtime)
    rebind("raw_npy_manifest_reference", bad_manifest)
    c.publish(path, artifact)
    assert c.replay(path)["error"] == "raw_feature_drift"
    np.save(array_path, original_array)
    reset()
    corrupted = dict(artifact, experiment_id=1)
    c.atomic_json(path, corrupted)
    assert c.replay(path)["error"] == "artifact_checksum_drift"
    reset()
    artifact["total_live_forwards"] += 1
    c.publish(path, artifact)
    assert not c.replay(path)["passed"]
    artifact["total_live_forwards"] -= 1
    c.publish(path, artifact)
    data = json.loads(Path(artifact["token_traces_reference"]["path"]).read_text())
    data["rows"][0]["answer_byte_offsets"][0] = [0, 2]
    c.atomic_json(Path(artifact["token_traces_reference"]["path"]), data)
    assert not c.replay(path)["passed"]
    assert not c.ready(work, runtime, [], coverage)
    runtime["error"] = "external unavailable"
    assert (
        c.build(work, runtime, checks, coverage, health, raw, "20261208", clock)["verdict_class"]
        == "blocked"
    )
    assert c.features(np.arange(24).reshape(3, 8), np.arange(24).reshape(3, 8), [1, 2])[
        "evidence_alignment"
    ]["diagnostic_only"]


@pytest.mark.parametrize("failure", ["environment", "device", "model", "forward", "deadline"])
def test_collection_failure_releases(tmp_path, monkeypatch, failure):
    """SCENARIO-ACL-9983-2: cleanup retains honest evidence on failure."""
    work = fixture(tmp_path, monkeypatch)
    budget = 3300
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
    else:
        budget = 0
    result = c.collect(work, tmp_path / "failed", c.Clock(tmp_path / "phases.jsonl"), budget)
    assert result["error"]
    assert result["spot_check_max_abs_logit_error"] is None


def test_qualify(tmp_path, monkeypatch):
    """REQ-ACL-9983-6: actual owned statement analysis and AST consumers define gates."""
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
    assert sample["task_id"] == c.TASK and sample["experiment_id"] == 9983


def test_runner(tmp_path, monkeypatch):
    """REQ-ACL-9983-5/6: runner clocks precede work, gates precede bounded health."""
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
    monkeypatch.setattr(c, "command", lambda name, *args: dict(name=name, passed=True))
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
    assert health_calls and health_calls[0] <= 600
    assert json.loads(output.read_text())["acl_logits_a_ready_score"] == 1
    monkeypatch.setattr(c, "replay", lambda path: dict(passed=True))
    assert c.main(["--verify", str(output)]) == 0
    monkeypatch.setattr(c, "main", lambda *args: 0)
    monkeypatch.setattr(sys, "argv", [c.CLI])
    with pytest.raises(SystemExit) as outcome:
        runpy.run_path(str(c.ROOT / c.CLI), run_name="__main__")
    assert outcome.value.code == 0


def test_source_native_and_roster_controls(tmp_path, monkeypatch):
    """SCENARIO-ACL-9983-1: rehashed invalid authority inputs still fail closed."""
    fixture(tmp_path, monkeypatch)
    names = list(c.PINS)
    runtime_path = tmp_path / names[1]
    runtime = json.loads(runtime_path.read_text())
    runtime["work"]["model"]["sha256"] = "wrong"
    c.atomic_json(runtime_path, runtime)
    c.PINS[names[1]] = c.sha256_file(runtime_path)
    with pytest.raises(ValueError, match="model_native_hash_drift"):
        c.source(tmp_path)
    runtime["work"]["model"]["sha256"] = c.MODEL_HASH
    c.atomic_json(runtime_path, runtime)
    c.PINS[names[1]] = c.sha256_file(runtime_path)
    public_path = tmp_path / "public.json"
    c.atomic_json(public_path, dict(rows=[]))
    monkeypatch.setattr(c, "SHARD_PIN", c.sha256_file(public_path))
    authority_path = tmp_path / names[0]
    authority = json.loads(authority_path.read_text())
    authority["public_roster_reference"] = c.ref(public_path)
    c.atomic_json(authority_path, authority)
    c.PINS[names[0]] = c.sha256_file(authority_path)
    with pytest.raises(ValueError, match="public_roster_identity_drift"):
        c.source(tmp_path)


def test_logit_only_diagnostics():
    """REQ-ACL-9983-3: exact causal probabilities, token identities and branch stability."""
    z = np.arange(36, dtype=np.float32).reshape(3, 12) / 7
    u = z.copy()
    u[:, 1] += 2
    value = c.features(z, u, [1, 2])
    p = np.exp(z[:-1] - z[:-1].max(axis=1, keepdims=True))
    p /= p.sum(axis=1, keepdims=True)
    assert np.allclose(value["evidence_alignment"]["predictability_t"], p[[0, 1], [1, 2]])
    assert value["gray_box_stability"]["k"] == 10
    assert all(0 <= x <= 1 for x in value["gray_box_stability"]["topk_jaccard_t"])
    top = value["gray_box_stability"]["conditional"]
    assert top["topk_token_ids_t"][0] == list(range(11, 1, -1))
    assert np.allclose(top["topk_probabilities_t"][0], p[0, 11:1:-1])
