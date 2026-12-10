"""REQ-REPORT-10037-1/2/3/4/5/6: authenticate, collect, replay and fail closed."""

from copy import deepcopy
import json
import os
from pathlib import Path
import runpy
import sys
from types import SimpleNamespace

import numpy as np
import pytest

from carnot.reporting import codeagent_logits_b_10037 as c


def token_to_piece(vocab, token, buffer, size, *_):
    """SCENARIO-REPORT-10037-5: match native required-capacity signaling."""
    piece = vocab[token]
    if len(piece) > size:
        return -len(piece)
    buffer[: len(piece)] = piece
    return len(piece)


def test_long_code_token_byte_offsets(monkeypatch):
    """REQ-REPORT-10037-8: code indentation and split UTF-8 survive native decoding."""
    model = SimpleNamespace(
        _model=SimpleNamespace(vocab={1: b"\xc3", 2: b"\xa9", 3: b" " * 64, 4: b"", 5: b"z"})
    )
    monkeypatch.setitem(
        sys.modules, "llama_cpp", SimpleNamespace(llama_token_to_piece=token_to_piece)
    )
    assert c.token_offsets(model, [1, 2, 3], "é" + " " * 64) == [[0, 1], [1, 2], [2, 66]]
    for tokens, answer in [([4], "x"), ([5], "x"), ([], "x")]:
        with pytest.raises(ValueError, match="answer_byte_alignment_drift"):
            c.token_offsets(model, tokens, answer)
    monkeypatch.setitem(
        sys.modules, "llama_cpp", SimpleNamespace(llama_token_to_piece=lambda *args: -64)
    )
    with pytest.raises(ValueError, match="answer_byte_alignment_drift"):
        c.token_offsets(model, [3], " " * 64)


def test_retained_source_paths():
    """REQ-REPORT-10037-1: rollover changes owned identity, preserving retained input paths."""
    assert c.PINS == {
        "results/experiment_10034_v846_codeagent_cohort_authority.json": "sha256:6bf942cf4b03f02503bc93e31e71aac36c7b858cc0751554b420231bf4b11abb",
        "results/experiment_9981_v842_pad1024_runtime_determinism.json": "sha256:dce10001e92f01918b52566cf24611fdc34be3d2856e06ed985c5b1f7cd1a4ff",
        "results/experiment_10033_v846_contract.json": "sha256:46def2cb279b20186e3482e83bc982971e6765bbc592646ab95fdaa8e80d10ff",
    }


def fixture(tmp_path, monkeypatch):
    """SCENARIO-REPORT-10037-2: deterministic small-vocabulary runtime, real sidecars."""

    model_path = tmp_path / "model.gguf"
    model_path.write_bytes(b"weights")
    native = tmp_path / "native.so"
    native.write_bytes(b"native")
    row = dict(
        item_id="lettucedetect-code-agent:train2:0",
        source_row_id="0",
        source_split="train",
        context="evidence",
        context_sha256="digest",
        question="why",
        answer="é",
        static_role="TRAIN180",
        shard="b",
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
            item_id=f"lettucedetect-code-agent:train2:{i}",
            source_row_id=str(i),
            selection_order=i,
            context_sha256=str(i),
            static_role="TRAIN180" if i < 180 else ("CAL150" if i < 330 else "TEST180"),
        )
        for i in range(510)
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
        codeagent_cohort_authority_ready_score=1,
        public_roster_reference=c.ref(tmp_path / "public.json"),
    )
    contract = dict(v842_pad1024_runtime_retained_score=1, retained_exp9981_reference={})
    pins = {}
    for name, value in zip(c.PINS, [authority, runtime, contract], strict=True):
        if value is contract:
            contract["retained_exp9981_reference"] = dict(
                path=str(tmp_path / list(pins)[1]), sha256=list(pins.values())[1]
            )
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
            experiment_id=10037,
        ),
    )
    for key in list(os.environ):
        if key.startswith(("CUDA_", "GGML_CUDA_")) or key == "CUBLAS_WORKSPACE_CONFIG":
            monkeypatch.delenv(key)
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "1")

    class Model:
        metadata = {"general.architecture": "qwen35"}
        _model = SimpleNamespace(vocab={1: b"\xc3", 2: b"\xa9"})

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
        SimpleNamespace(
            Llama=Model,
            llama_supports_gpu_offload=lambda: True,
            llama_token_to_piece=token_to_piece,
        ),
    )
    monkeypatch.setattr(
        c, "forward", lambda *args: np.arange(24, dtype=np.float32).reshape(3, 8) / 7
    )
    return c.source(tmp_path)


def test_sources_and_offsets(tmp_path, monkeypatch):
    """REQ-REPORT-10037-1/3: pins precede model access and offsets preserve split UTF-8."""
    work = fixture(tmp_path, monkeypatch)
    assert len(work["roster"]) == 170
    assert [r["selection_order"] for r in work["roster"]] == list(range(170, 340))
    assert [r["static_role"] for r in work["roster"]].count("TRAIN180") == 10
    assert [r["static_role"] for r in work["roster"]].count("CAL150") == 150
    assert [r["static_role"] for r in work["roster"]].count("TEST180") == 10
    assert c.envelope()["milestone"] == "2026.12.846"
    assert c.envelope()["task_id"] == "exp10037-codeagent-logits-b"
    assert c.envelope()["experiment_id"] == 10037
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
    """REQ-REPORT-10037-6: all four severity branches use the unified predicate."""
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
    """REQ-REPORT-10037-2/4/5: exactly 340 collection calls and 17 bit-exact archived pairs."""
    work = fixture(tmp_path, monkeypatch)
    raw = tmp_path / "run"
    clock = c.Clock(raw / "phases.jsonl")
    runtime = c.collect(work, raw / "worker", clock)
    assert not runtime["error"]
    assert len(runtime["rows"]) == 170
    assert len(runtime["raw_pairs"]) == 17
    assert [p["selection_order"] for p in runtime["raw_pairs"]] == list(range(170, 340, 10))
    assert runtime["current_work_receipt"]["invocation_counts"]["forward_calls_completed"] == 342
    assert runtime["spot_check_max_abs_logit_error"] == 0.0
    assert len(list((raw / "worker/checkpoints").glob("*.jsonl"))) == 170
    coverage = dict(percent_covered=100.0, excluded=0)
    checks = [dict(name=n, passed=True) for n in c.REQUIRED]
    health = dict(affects_gate=False, ran=[], failed=["historical"], timeouts=[])
    artifact = c.build(work, runtime, checks, coverage, health, raw, "20261210", clock)
    assert artifact["codeagent_logits_b_ready_score"] == 1
    assert artifact["milestone"] == "2026.12.846"
    assert artifact["task_id"] == "exp10037-codeagent-logits-b"
    assert artifact["experiment_id"] == 10037
    assert type(artifact["experiment_id"]) is int
    assert isinstance(artifact["random_seed"], int)
    assert artifact["random_seed"] == 10037
    assert artifact["reproducibility_checksum"].startswith("sha256:")
    assert len(artifact["reproducibility_checksum"]) == 71
    int(artifact["reproducibility_checksum"][7:], 16)
    assert artifact["label_access_count"] == 0
    assert artifact["collection_forward_count"] == 340
    assert artifact["spot_check_forward_count"] == 2
    assert artifact["overall_live_forwards"] == 342
    assert artifact["raw_pair_count"] == 17
    assert artifact["shard_spec"] == dict(
        shard_id="B", slice_range="170:340", slice_start=170, slice_end=340
    )
    assert not {
        "slice_start",
        "slice_end",
        "shard_item_count",
        "raw_npy_pair_count",
        "live_forward_count",
    }.intersection(artifact)
    assert isinstance(artifact["gpu_phase_timings_s"], dict)
    assert isinstance(artifact["phase_timings_s"], dict)
    assert set(c.PHASES) <= artifact["phase_timings_s"].keys()
    assert "references" not in artifact["checkpoint_resume_summary"]
    assert (
        len(c.read(artifact["checkpoint_resume_summary"]["sidecar_reference"])["references"]) == 170
    )
    ingredients = c.read(artifact["prefix_drift_reference"])
    assert len(ingredients["rows"]) == 170
    assert ingredients["rows"][0]["prefix_energy_drift_t"][0] == 0.0
    assert ingredients["rows"][0]["prefix_probability_drift_t"][0] == 0.0
    assert artifact["checkpoint_resume_summary"]["max_abs_diff"] == 0.0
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
            "raw_pairs_manifest_reference",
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
    artifact["overall_live_forwards"] += 1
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
        == "blocked"
    )
    assert c.features(np.arange(24).reshape(3, 8), np.arange(24).reshape(3, 8), [1, 2])[
        "evidence_alignment"
    ]["diagnostic_only"]


@pytest.mark.parametrize(
    "failure", ["environment", "device", "model", "forward", "deadline", "fresh_deadline"]
)
def test_collection_failure_releases(tmp_path, monkeypatch, failure):
    """SCENARIO-REPORT-10037-2: cleanup retains honest evidence on failure."""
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
    """REQ-REPORT-10037-6: actual owned statement analysis and AST consumers define gates."""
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
    assert sample["task_id"] == c.TASK and sample["experiment_id"] == 10037


def test_runner(tmp_path, monkeypatch):
    """REQ-REPORT-10037-5/6: runner clocks precede work, gates precede bounded health."""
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
    assert json.loads(output.read_text())["codeagent_logits_b_ready_score"] == 1
    monkeypatch.setattr(c, "replay", lambda path: dict(passed=True))
    assert c.main(["--verify", str(output)]) == 0
    monkeypatch.setattr(c, "main", lambda *args, **kwargs: 0)
    monkeypatch.setattr(sys, "argv", [c.CLI])
    with pytest.raises(SystemExit) as outcome:
        runpy.run_path(str(c.ROOT / c.CLI), run_name="__main__")
    assert outcome.value.code == 0


def test_source_native_and_roster_controls(tmp_path, monkeypatch):
    """SCENARIO-REPORT-10037-1: rehashed invalid authority inputs still fail closed."""
    fixture(tmp_path, monkeypatch)
    names = list(c.PINS)
    runtime_path = tmp_path / names[1]
    runtime = json.loads(runtime_path.read_text())

    def repin_runtime():
        c.atomic_json(runtime_path, runtime)
        c.PINS[names[1]] = c.sha256_file(runtime_path)
        contract_path = tmp_path / names[2]
        contract = json.loads(contract_path.read_text())
        contract["retained_exp9981_reference"] = c.ref(runtime_path)
        c.atomic_json(contract_path, contract)
        c.PINS[names[2]] = c.sha256_file(contract_path)

    runtime["work"]["model"]["sha256"] = "wrong"
    repin_runtime()
    with pytest.raises(ValueError, match="model_native_hash_drift"):
        c.source(tmp_path)
    runtime["work"]["model"]["sha256"] = c.MODEL_HASH
    repin_runtime()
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
    """REQ-REPORT-10037-3: exact causal probabilities, token identities and branch stability."""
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
    """REQ-REPORT-10037-4: resumed outputs equal uninterrupted outputs exactly."""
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
    assert partial["error"] and 0 < len(partial["rows"]) < 170
    monkeypatch.setattr(c, "forward", real_forward)
    resumed = c.collect(work, raw, c.Clock(tmp_path / "resume-phases"))
    assert resumed["error"] is None
    assert c.numeric_diff(resumed["rows"], baseline["rows"]) == 0.0
    assert c.numeric_diff(resumed["token_traces"], baseline["token_traces"]) == 0.0
    assert resumed["checkpoint_resume_summary"]["resumed_item_count"] == len(partial["rows"])
    assert resumed["checkpoint_resume_summary"]["max_abs_diff"] == 0.0
    again = c.collect(work, raw, c.Clock(tmp_path / "again-phases"))
    assert again["checkpoint_resume_summary"]["resumed_item_count"] == 170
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
    """REQ-REPORT-10037-2: fresh-forward checks detect changing native logits."""
    work = fixture(tmp_path, monkeypatch)
    calls = []

    def changing(*args):
        calls.append(1)
        return np.arange(24, dtype=np.float32).reshape(3, 8) / 7 + len(calls)

    monkeypatch.setattr(c, "forward", changing)
    result = c.collect(work, tmp_path / "drift", c.Clock(tmp_path / "drift-phases"))
    assert result["error"] and "fresh_forward_drift" in result["error"]


def test_health_evidence(tmp_path, monkeypatch):
    """REQ-REPORT-10037-6: preserve failures and timeouts without affecting gates."""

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


@pytest.mark.parametrize("start,end,shard", [(0, 170, "A"), (170, 340, "B"), (340, 510, "C")])
def test_all_three_ranges_have_clean_verifier(tmp_path, start, end, shard):
    """REQ-REPORT-10037-4: real verifier CLI rejects no clean shard count schema."""
    import subprocess

    candidate = dict(
        c.envelope(),
        shard_spec=dict(
            shard_id=shard, slice_range=f"{start}:{end}", slice_start=start, slice_end=end
        ),
        item_count=170,
        collection_forward_count=340,
        spot_check_forward_count=2,
        overall_live_forwards=342,
        raw_pair_count=17,
        duration_s=123.456,
        methodology="Synthetic count-schema fixture for the artifact verifier; no model invocation.",
    )
    path = tmp_path / "candidate.json"
    c.publish(path, candidate)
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
    assert result.returncode in (0, 1), result.stderr
    assert not [f for f in report["flags"] if f["kind"] == "TAUTOLOGY"]
    assert report.get("warning_count", 0) == report.get("critical_count", 0) == 0
    assert all(f["severity"] == "info" for f in report["flags"])
    assert report["max_severity"] <= 0, report
