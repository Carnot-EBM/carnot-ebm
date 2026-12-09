"""REQ-REPORT-10010-1/2/3/4/5/6: authenticate, collect, replay and fail closed."""

from copy import deepcopy
import json
import os
from pathlib import Path
import runpy
import subprocess
import sys
from types import SimpleNamespace

import numpy as np
import pytest

from carnot.reporting import wiki_logits_c_10010 as c


def test_retained_input_names():
    """REQ-REPORT-10010-1: milestone changes never rename retained authority inputs."""
    assert c.PINS == {
        "results/experiment_9994_v843_wiki_cohort_authority.json": "sha256:ce30b39e35feedae98119f65e0de282fd0cc67a4f2a48068819f8d234f3b6800",
        "results/experiment_9981_v842_pad1024_runtime_determinism.json": "sha256:dce10001e92f01918b52566cf24611fdc34be3d2856e06ed985c5b1f7cd1a4ff",
    }
    assert c.DIAGNOSTIC["path"].endswith("results/experiment_9998_v843_wiki_logits_c.json")
    assert (
        c.DIAGNOSTIC["sha256"]
        == "sha256:154010216cc6c7dad67728f01f4d2797253666e19e50a15594de2f5920b772af"
    )


def fixture(tmp_path, monkeypatch):
    """SCENARIO-REPORT-10010-2: deterministic small-vocabulary runtime, real sidecars."""

    model_path = tmp_path / "model.gguf"
    model_path.write_bytes(b"weights")
    native = tmp_path / "native.so"
    native.write_bytes(b"native")
    row = dict(
        item_id="lettucedetect-wikipedia:train1:0",
        source_row_id="0",
        source_split="test",
        context="evidence",
        context_sha256="digest",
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
            item_id=f"lettucedetect-wikipedia:train1:{i}",
            source_row_id=str(i),
            selection_order=i,
            context_sha256=str(i),
            static_role="TRAIN360" if i < 360 else ("CAL240" if i < 600 else "TEST300"),
        )
        for i in range(900)
    ]
    cfg = dict(
        env_vars={"CUDA_VISIBLE_DEVICES": "1"},
        pad_length=1024,
        rung_id="gpu1_fa_fp32_nographs_nb1024",
        llama_kwargs=dict(
            model_path=str(model_path), n_ctx=1024, n_batch=1024, n_ubatch=1024, flash_attn=True
        ),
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
        evaluator_vault_unopened=True,
        wiki_cohort_authority_ready_score=1,
        public_roster_reference=c.ref(tmp_path / "public.json"),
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
            experiment_id=10010,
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
    diagnostic_rows = [
        dict(
            item_id=r["item_id"],
            selection_order=r["selection_order"],
            status="completed",
            token_ids=[1, 2],
            features=c.features(
                np.arange(24, dtype=np.float32).reshape(3, 8) / 7,
                np.arange(24, dtype=np.float32).reshape(3, 8) / 7,
                [1, 2],
            ),
        )
        for r in rows[600:900]
    ]
    diagnostic_traces = [
        c.trace(r, [1, 2], [[0, 1], [1, 2]], r["features"]) for r in diagnostic_rows
    ]
    c.atomic_json(tmp_path / "diagnostic-features.json", dict(rows=diagnostic_rows))
    c.atomic_json(tmp_path / "diagnostic-traces.json", dict(rows=diagnostic_traces))
    c.atomic_json(
        tmp_path / "diagnostic.json",
        dict(
            shard_features_reference=c.ref(tmp_path / "diagnostic-features.json"),
            token_traces_reference=c.ref(tmp_path / "diagnostic-traces.json"),
        ),
    )
    monkeypatch.setattr(c, "DIAGNOSTIC", c.ref(tmp_path / "diagnostic.json"))
    return c.source(tmp_path)


def test_sources_and_offsets(tmp_path, monkeypatch):
    """REQ-REPORT-10010-1/3: pins precede model access and offsets preserve split UTF-8."""
    work = fixture(tmp_path, monkeypatch)
    assert len(work["roster"]) == 300
    assert [r["selection_order"] for r in work["roster"]] == list(range(600, 900))
    assert all(
        r["static_role"] == "TEST300" and r["source_split"] == "test" for r in work["roster"]
    )
    assert c.envelope()["milestone"] == "2026.12.844"
    assert c.envelope()["task_id"] == "exp10010-wiki-logits-c"
    assert c.envelope()["experiment_id"] == 10010
    assert isinstance(c.envelope()["random_seed"], int)
    assert c.envelope()["reproducibility_checksum"].startswith("sha256:")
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
    """REQ-REPORT-10010-6: all four severity branches use the unified predicate."""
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
    result.update(timed_out=False, exit_code=2)
    assert not c.verifier_check(result)["passed"]
    result["exit_code"] = 0
    report["reports"][0].update(loaded=False, warning_count=0)
    c.atomic_json(p, report)
    result["stdout_reference"] = c.ref(p)
    assert not c.verifier_check(result)["passed"]
    assert not c.verifier_check({})["passed"]
    report["reports"][0].update(max_severity=0, warning_count=1, flags=[])
    c.atomic_json(p, report)
    result.update(stdout_reference=c.ref(p), timed_out=False)
    assert not c.verifier_check(result)["passed"]


def test_collection_publication_and_replay(tmp_path, monkeypatch):
    """REQ-REPORT-10010-7: bind exact identity and 600 calls to 30 bit-exact archived pairs."""
    work = fixture(tmp_path, monkeypatch)
    raw = tmp_path / "run"
    clock = c.Clock(raw / "phases.jsonl")
    runtime = c.collect(work, raw / "worker", clock)
    assert not runtime["error"]
    assert len(runtime["rows"]) == 300
    assert len(runtime["raw_pairs"]) == 30
    assert [p["selection_order"] for p in runtime["raw_pairs"]] == list(range(600, 900, 10))
    assert runtime["current_work_receipt"]["invocation_counts"]["forward_calls_completed"] == 602
    assert runtime["spot_check_max_abs_logit_error"] == 0.0
    assert len(list((raw / "worker/checkpoints").glob("*.jsonl"))) == 300
    coverage = dict(percent_covered=100.0, excluded=0)
    checks = [dict(name=n, passed=True) for n in c.REQUIRED]
    health = dict(affects_gate=False, ran=[], failed=["historical"], timeouts=[])
    artifact = c.build(work, runtime, checks, coverage, health, raw, "20261209", clock)
    assert artifact["wiki_logits_c_ready_score"] == 1
    assert artifact["milestone"] == "2026.12.844"
    assert artifact["task_id"] == "exp10010-wiki-logits-c"
    assert artifact["experiment_id"] == 10010
    assert type(artifact["experiment_id"]) is int
    assert isinstance(artifact["random_seed"], int)
    assert artifact["random_seed"] == 10010
    assert artifact["reproducibility_checksum"].startswith("sha256:")
    assert len(artifact["reproducibility_checksum"]) == 71
    assert artifact["reproducibility_checksum"] == c.canonical_hash(
        {k: v for k, v in artifact.items() if k != "reproducibility_checksum"}
    )
    assert artifact["label_access_count"] == 0
    assert artifact["collection_forward_count"] == 600
    assert artifact["shard_spec"]["shard_id"] == "C"
    assert (artifact["shard_spec"]["slice_start"], artifact["shard_spec"]["slice_end"]) == (
        600,
        900,
    )
    assert artifact["spot_check_forward_count"] == 2
    assert artifact["checkpoint_resume_summary"]["max_abs_diff"] == 0.0
    assert artifact["health_run"]["failed"] == ["historical"]
    t = runtime["token_traces"][0]
    assert t["delta_E_tok_t"] == t["delta_E_tok_ctx_t"]
    assert t["F_cond_t"] == t["free_energy_cond_t"]
    assert t["F_uncond_t"] == t["free_energy_uncond_t"]
    assert len(t["cgm_grounding_margin_t"]) == len(t["answer_token_ids"])
    assert len(t["yamada_arase_predictability_t"]) == len(t["answer_token_ids"])
    for key in ("started_at_utc", "ended_at_utc", "wall_time_s"):
        assert key in artifact["task_timestamps"]
    for file in (raw / "worker/checkpoints").glob("*.jsonl"):
        payload = json.loads(file.read_text())
        assert isinstance(payload["random_seed"], int)
        assert payload["reproducibility_checksum"].startswith("sha256:")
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
            "raw_pairs_manifest_reference",
            "prefix_drift_reference",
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

    drift = c.read(artifact["prefix_drift_reference"])
    assert len(drift["rows"]) == 300
    assert drift["rows"][0]["prefix_energy_drift_t"][0] == 0.0
    drift["rows"][0]["prefix_energy_drift_t"][0] = 1.0
    rebind("prefix_drift_reference", drift)
    c.publish(path, artifact)
    assert c.replay(path)["error"] == "prefix_drift_sidecar_drift"
    reset()
    artifact["checkpoint_resume_summary"] = dict(
        artifact["checkpoint_resume_summary"], checkpoint_count=299
    )
    c.publish(path, artifact)
    assert c.replay(path)["error"] == "checkpoint_summary_drift"
    reset()
    artifact["cross_run_vs_exp9998_max_abs_diff"] = 0.1
    c.publish(path, artifact)
    assert c.replay(path)["error"] == "diagnostic_parity_drift"
    reset()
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
    bad_manifest = deepcopy(originals["raw_pairs_manifest_reference"])
    pair = bad_manifest["rows"][0]
    original_array = c.read(pair["conditional"])
    changed = original_array.copy()
    changed[0, 1] += 1
    array_path = Path(pair["conditional"]["path"])
    np.save(array_path, changed)
    pair["conditional"] = c.ref(array_path)
    bad_runtime["raw_pairs"] = bad_manifest["rows"]
    rebind("runtime_reference", bad_runtime)
    rebind("raw_pairs_manifest_reference", bad_manifest)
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
    checkpoint_sidecar_path = Path(summary["sidecar_reference"]["path"])
    checkpoint_sidecar_bytes = checkpoint_sidecar_path.read_bytes()
    sidecar = c.read(summary["sidecar_reference"])
    sidecar["references"][1] = c.ref(checkpoint_path)
    c.atomic_json(Path(summary["sidecar_reference"]["path"]), sidecar)
    summary["sidecar_reference"] = c.ref(Path(summary["sidecar_reference"]["path"]))
    rebind("runtime_reference", bad_runtime)
    artifact["checkpoint_resume_summary"] = bad_runtime["checkpoint_resume_summary"]
    c.publish(path, artifact)
    assert c.replay(path)["error"] == "checkpoint_replay_drift"
    checkpoint_path.write_bytes(checkpoint_bytes)
    checkpoint_sidecar_path.write_bytes(checkpoint_sidecar_bytes)
    reset()
    artifact["overall_live_forwards"] += 1
    c.publish(path, artifact)
    assert c.replay(path)["error"] == "readiness_reduction_drift"
    artifact["overall_live_forwards"] -= 1
    c.publish(path, artifact)
    for key, bad in [("shard_spec", {}), ("slice_start", 300), ("random_seed", 10010.0)]:
        changed = dict(artifact, **{key: bad})
        c.publish(path, changed)
        assert c.replay(path)["error"] == "readiness_reduction_drift", key
    c.publish(path, artifact)
    data = json.loads(Path(artifact["token_traces_reference"]["path"]).read_text())
    data["rows"][0]["answer_byte_offsets"][0] = [0, 2]
    c.atomic_json(Path(artifact["token_traces_reference"]["path"]), data)
    assert not c.replay(path)["passed"]
    assert not c.ready(work, runtime, [], coverage)
    runtime["error"] = "external unavailable"
    assert (
        c.build(work, runtime, checks, coverage, health, raw, "20261209", clock)["verdict_class"]
        == "blocked"
    )
    assert c.features(np.arange(24).reshape(3, 8), np.arange(24).reshape(3, 8), [1, 2])[
        "input_evidence_predictability"
    ]["diagnostic_only"]


@pytest.mark.parametrize(
    "failure", ["environment", "device", "model", "forward", "deadline", "fresh_deadline"]
)
def test_collection_failure_releases(tmp_path, monkeypatch, failure):
    """SCENARIO-REPORT-10010-2: cleanup retains honest evidence on failure."""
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


def test_qualify(tmp_path, monkeypatch):
    """REQ-REPORT-10010-6: actual owned statement analysis and AST consumers define gates."""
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
    assert sample["task_id"] == c.TASK and sample["experiment_id"] == 10010


def test_runner(tmp_path, monkeypatch):
    """REQ-REPORT-10010-5/6: runner clocks precede work, gates precede bounded health."""
    work = fixture(tmp_path, monkeypatch)
    real_collect = c.collect
    runtime = real_collect(work, tmp_path / "worker", c.Clock(tmp_path / "worker-phases"))
    monkeypatch.setattr(c, "source", lambda root: work)
    monkeypatch.setattr(c, "collect", lambda *args, **kwargs: runtime)
    monkeypatch.setattr(
        c,
        "qualify",
        lambda raw, **kwargs: (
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
    assert health_calls and health_calls[0] <= 600
    assert json.loads(output.read_text())["wiki_logits_c_ready_score"] == 1
    monkeypatch.setattr(c, "replay", lambda path: dict(passed=True))
    assert c.main(["--verify", str(output)]) == 0
    monkeypatch.setattr(c, "main", lambda *args, **kwargs: 0)
    monkeypatch.setattr(sys, "argv", [c.CLI])
    with pytest.raises(SystemExit) as outcome:
        runpy.run_path(str(c.ROOT / c.CLI), run_name="__main__")
    assert outcome.value.code == 0


def test_source_native_and_roster_controls(tmp_path, monkeypatch):
    """SCENARIO-REPORT-10010-1: rehashed invalid authority inputs still fail closed."""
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
    """REQ-REPORT-10010-3: exact causal probabilities, token identities and branch stability."""
    z = np.arange(36, dtype=np.float32).reshape(3, 12) / 7
    u = z.copy()
    u[:, 1] += 2
    value = c.features(z, u, [1, 2])
    p = np.exp(z[:-1] - z[:-1].max(axis=1, keepdims=True))
    p /= p.sum(axis=1, keepdims=True)
    assert np.allclose(
        value["input_evidence_predictability"]["conditional_probability_t"], p[[0, 1], [1, 2]]
    )
    assert len(value["topk"]["conditional"]["token_ids"][0]) == 5
    assert all(0 <= x <= 1 for x in value["topk"]["overlap_fraction_t"])
    top = value["topk"]["conditional"]
    assert top["token_ids"][0] == list(range(11, 6, -1))
    assert np.allclose(top["probabilities"][0], p[0, 11:6:-1])


def test_checkpoint_resume_and_tamper(tmp_path, monkeypatch):
    """REQ-REPORT-10010-4: resumed outputs equal uninterrupted outputs exactly."""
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
    assert partial["error"] and 0 < len(partial["rows"]) < 300
    monkeypatch.setattr(c, "forward", real_forward)
    resumed = c.collect(work, raw, c.Clock(tmp_path / "resume-phases"))
    assert resumed["error"] is None
    assert c.numeric_diff(resumed["rows"], baseline["rows"]) == 0.0
    assert c.numeric_diff(resumed["token_traces"], baseline["token_traces"]) == 0.0
    assert resumed["checkpoint_resume_summary"]["resumed_item_count"] == len(partial["rows"])
    assert resumed["checkpoint_resume_summary"]["max_abs_diff"] == 0.0
    again = c.collect(work, raw, c.Clock(tmp_path / "again-phases"))
    assert again["checkpoint_resume_summary"]["resumed_item_count"] == 300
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
    """REQ-REPORT-10010-2: fresh-forward checks detect changing native logits."""
    work = fixture(tmp_path, monkeypatch)
    calls = []

    def changing(*args):
        calls.append(1)
        return np.arange(24, dtype=np.float32).reshape(3, 8) / 7 + len(calls)

    monkeypatch.setattr(c, "forward", changing)
    result = c.collect(work, tmp_path / "drift", c.Clock(tmp_path / "drift-phases"))
    assert result["error"] and "fresh_forward_drift" in result["error"]


def test_health_evidence(tmp_path, monkeypatch):
    """REQ-REPORT-10010-6: preserve failures and timeouts without affecting gates."""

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
    assert result["ran"][1][-2:] == ["tests/python", "-q"]


@pytest.mark.parametrize("start,end,shard", [(0, 300, "A"), (300, 600, "B"), (600, 900, "C")])
def test_three_range_adversarial_schema(tmp_path, start, end, shard):
    """SCENARIO-REPORT-10010-4: real verifier accepts every clean shard count schema."""
    artifact = dict(
        c.envelope(),
        shard_spec=dict(
            shard_id=shard, slice_range=f"{start}:{end}", slice_start=start, slice_end=end
        ),
        item_count=300,
        collection_forward_count=600,
        spot_check_forward_count=2,
        overall_live_forwards=602,
        raw_pair_count=30,
        duration_s=60.125,
        task_classification="compute_bound",
        inference_substrate=c.SUBSTRATE,
        preconditions_checked=True,
        methodology="Frozen GPU1 model loaded for dual teacher-forced logits; no generation.",
    )
    path = tmp_path / "candidate.json"
    c.publish(path, artifact)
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
        cwd="/tmp",
    )
    report = json.loads(result.stdout)["reports"][0]
    assert report["loaded"]
    assert not [f for f in report["flags"] if f["kind"] == "TAUTOLOGY"]
    assert not [f for f in report["flags"] if f["severity"] != "info"]
    assert report["max_severity"] <= 0
    # The historical B/C bounds/count collision must still be caught by the real verifier.
    if start:
        c.publish(path, dict(artifact, slice_start=start, slice_end=end))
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
            cwd="/tmp",
        )
        assert any(
            f["kind"] == "TAUTOLOGY" for f in json.loads(result.stdout)["reports"][0]["flags"]
        )


def test_diagnostic_parity_and_timing_schema(tmp_path, monkeypatch):
    """REQ-REPORT-10010-3/5: diagnostic data never supplies current measurements."""
    work = fixture(tmp_path, monkeypatch)
    runtime = c.collect(work, tmp_path / "run", c.Clock(tmp_path / "phases"))
    assert runtime["cross_run_vs_exp9998"]["passed"]
    assert runtime["cross_run_vs_exp9998"]["max_abs_diff"] == 0.0
    changed = deepcopy(runtime)
    changed["rows"][0]["features"]["input_evidence_predictability"]["conditional_probability_t"][
        0
    ] += 0.01
    assert not c.cross_run(work, changed)["passed"]
    assert not c.cross_run(work, dict(runtime, token_traces=[]))["passed"]
    changed["rows"][0]["features"]["input_evidence_predictability"]["conditional_probability_t"][
        0
    ] = float("nan")
    assert not c.cross_run(work, changed)["passed"]
    assert not c.cross_run(work, dict(runtime, rows=[]))["passed"]
    broken = dict(
        work, diagnostic_features_reference=dict(path="/tmp/absent-exp10010", sha256="bad")
    )
    assert not c.cross_run(broken, runtime)["passed"]
    summary = runtime["checkpoint_resume_summary"]
    assert "references" not in summary
    assert len(c.read(summary["sidecar_reference"])["references"]) == 300
    clock = c.Clock(tmp_path / "build-phases")
    clock.phase("input_load")
    artifact = c.build(
        work,
        runtime,
        [],
        dict(percent_covered=100.0, excluded=0),
        {},
        tmp_path / "artifact",
        "20261209",
        clock,
    )
    assert set(c.PHASES) <= artifact["phase_timings_s"].keys()
    assert isinstance(artifact["phase_timings_s"], dict)
    assert not c.FORBIDDEN & artifact.keys()
    assert artifact["shard_spec"] == dict(
        shard_id="C", slice_range="600:900", slice_start=600, slice_end=900
    )
    assert isinstance(artifact["experiment_id"], int)
    assert artifact["gpu_telemetry"]["gpu_monitor_available"] is True
