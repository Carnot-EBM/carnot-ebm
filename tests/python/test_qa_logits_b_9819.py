"""REQ-REPORT-9819-AUTH/FEATURES/ARCHIVE/GATES: sealed, label-free local fixtures."""

from copy import deepcopy
import json
import os
from pathlib import Path
import runpy
import sys
from types import SimpleNamespace

import numpy as np
import pytest

from carnot.reporting import qa_logits_b_9819 as c


def fixture(tmp_path, monkeypatch):
    # Shared atomic persistence has its own tests; retain real bytes here without pretty-print cost.
    def compact_json(path, value):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(value))

    monkeypatch.setattr(c, "atomic_json", compact_json)
    root = tmp_path / "root"
    root.mkdir()
    model = root / "model.gguf"
    model.write_bytes(b"local weights")
    lib = root / "libggml-cuda.so"
    lib.write_bytes(b"local native library")
    rows = [
        dict(
            item_id=f"halueval/qa:{i}",
            selection_order=i,
            shard="b",
            knowledge="k",
            question="q",
            response="ab",
            source_row_id=str(i),
            static_role="TRAIN450" if i < 450 else "CAL150",
            tokens_cond=[0, 1, 2, 3, 2, 3, 0],
            tokens_uncond=[1, 2, 3, 2, 3, 0],
            total_tokens_cond=7,
            total_tokens_uncond=6,
            answer_start=2,
            answer_end=6,
            answer_start_uncond=1,
            answer_end_uncond=5,
            answer_token_count=4,
        )
        for i in range(300, 600)
    ]
    c.atomic_json(root / "shard.json", dict(rows=rows))
    config = dict(
        cuda_device_index=1,
        env_vars=dict(c.ENV),
        pad_length=512,
        execution_mode="single_pass",
        reset_method="memory_clear",
        generated_tokens=0,
        rung_id="gpu1_fa_fp32_nographs_nb512",
        llama_kwargs=dict(model_path=str(model), flash_attn=True, n_batch=512, n_ubatch=512),
    )
    protocol = dict(
        templates=dict(
            conditional="Knowledge: {knowledge}\nQuestion: {question}\nAssistant: {response}\n",
            unconditional="Assistant: {response}\n",
            add_bos=False,
            special=False,
        ),
        localized_contrastive_energy=list(c.ENERGY),
        probability_length_rich=list(c.PROBABILITY),
    )
    runtime = dict(
        pad512_runtime_ready_score=1,
        dual_pass_isolation_ready_score=1,
        qualified_runtime_config_pad512=config,
        selected_rung_id="gpu1_fa_fp32_nographs_nb512",
        gpu_telemetry=dict(samples=[dict(index=1, uuid="gpu1")]),
        work=dict(
            pad_token_id=0,
            model=dict(model_path=str(model), sha256=c.sha256_file(model)),
            native_libraries=[c.ref(lib)],
        ),
    )
    authority = dict(
        qa_cohort_authority_ready_score=1,
        preregistered_protocol=protocol,
        shard_b_reference=c.ref(root / "shard.json"),
        model_reference=c.ref(model),
        evaluator_label_reference=dict(path="/never/labels"),
    )
    pins = {}
    for name, value in [("runtime.json", runtime), ("authority.json", authority)]:
        c.atomic_json(root / name, value)
        pins[name] = c.sha256_file(root / name)
    contract = dict(
        contract_ready_score=1,
        gate_policy=c.POLICY,
        retained_exp9774_reference=c.ref(root / "runtime.json"),
        full_task_objects=[dict(id=c.TASK, deliverable="results/" + c.NAME + ".json")],
    )
    for name, value in [("contract.json", contract)]:
        c.atomic_json(root / name, value)
        pins[name] = c.sha256_file(root / name)
    monkeypatch.setattr(c, "PINS", pins)
    monkeypatch.setattr(c, "SHARD_PIN", c.sha256_file(root / "shard.json"))
    monkeypatch.setattr(c, "telemetry", lambda _: dict(index=1, uuid="gpu1", used_mb=4))
    monkeypatch.setattr(c.subprocess, "check_output", lambda *a, **kw: "25, 120.0")
    for key in list(os.environ):
        if key.startswith(("CUDA_", "GGML_CUDA_")) or key == "CUBLAS_WORKSPACE_CONFIG":
            monkeypatch.delenv(key)
    for key, value in c.ENV.items():
        monkeypatch.setenv(key, value)

    class Lease:
        document = dict(phase="preflight")
        released = False

        def transition(self, phase, **kwargs):
            self.document = dict(phase=phase)

        def heartbeat(self):
            pass

        def release(self):
            self.released = True
            return dict(released=True)

        def close(self):
            pass

    lease = Lease()
    monkeypatch.setattr(c, "GpuLease", SimpleNamespace(acquire=lambda **kwargs: lease))

    class Model:
        metadata = {"general.architecture": "qwen35"}
        closed = False

        def tokenize(self, text, **kwargs):
            return {
                b"Knowledge: k\nQuestion: q\nAssistant:": [0, 1],
                b"Knowledge: k\nQuestion: q\nAssistant: ab\n": [0, 1, 2, 3, 2, 3, 0],
                b"Assistant:": [1],
                b"Assistant: ab\n": [1, 2, 3, 2, 3, 0],
                b"\n": [0],
            }[text]

        def token_eos(self):
            return 0

        def close(self):
            self.closed = True

    obj = Model()
    monkeypatch.setitem(
        sys.modules,
        "llama_cpp",
        SimpleNamespace(Llama=lambda **kwargs: obj, llama_supports_gpu_offload=lambda: True),
    )
    monkeypatch.setattr(
        c,
        "forward",
        lambda model, tokens, pad, binding: np.array(
            [[i, 1, 2, 3] for i in tokens], dtype=np.float32
        ),
    )
    return root, rows, lease, obj


def checks():
    return [dict(name=name, passed=True) for name in c.REQUIRED]


def test_authentication_and_blind_boundary(tmp_path, monkeypatch):
    """SCENARIO-REPORT-9819-AUTH: labels are rejected before any file read."""
    root, rows, _, obj = fixture(tmp_path, monkeypatch)
    work = c.source(root)
    assert len(work["roster"]) == 300 and not obj.closed
    assert [r["selection_order"] for r in work["roster"]] == list(range(300, 600))
    assert [r["static_role"] for r in work["roster"]] == ["TRAIN450"] * 150 + ["CAL150"] * 150
    with pytest.raises(ValueError, match="label"):
        c.read(dict(path=str(root / "evaluator_labels.json"), sha256="unused"))
    for mutate in [
        lambda r: r[0].update(label=1),
        lambda r: r[0].update(selection_order=2),
        lambda r: r[150].update(static_role="TRAIN450"),
        lambda r: r[0].update(shard="a"),
        lambda r: r[1].update(item_id=r[0]["item_id"]),
        lambda r: r[0].update(tokens_uncond=[1, 3, 2]),
    ]:
        bad = deepcopy(rows)
        mutate(bad)
        with pytest.raises(ValueError):
            c.validate_roster(bad)
    c.validate_roster(rows)
    c.prepare(obj, rows[0], work["protocol"])
    bad = deepcopy(rows[0])
    bad["tokens_cond"] = [0, 2, 2, 3]
    with pytest.raises(ValueError, match="alignment"):
        c.prepare(obj, bad, work["protocol"])
    (root / "libggml-cuda.so").write_bytes(b"tamper")
    with pytest.raises(ValueError, match="hash"):
        c.source(root)
    c.atomic_json(root / "runtime.json", dict(bad=True))
    with pytest.raises(ValueError, match="hash"):
        c.source(root)


def test_invalid_authorities(tmp_path, monkeypatch):
    """REQ-REPORT-9819-AUTH: authenticated but unqualified configuration fails."""
    root, _, _, _ = fixture(tmp_path, monkeypatch)
    path = root / "runtime.json"
    runtime = json.loads(path.read_bytes())
    runtime["pad512_runtime_ready_score"] = 0
    c.atomic_json(path, runtime)
    monkeypatch.setitem(c.PINS, "runtime.json", c.sha256_file(path))
    with pytest.raises(ValueError, match="qualified"):
        c.source(root)
    runtime["pad512_runtime_ready_score"] = 1
    c.atomic_json(path, runtime)
    monkeypatch.setitem(c.PINS, "runtime.json", c.sha256_file(path))
    authority_path = root / "authority.json"
    authority = json.loads(authority_path.read_bytes())
    authority["preregistered_protocol"]["localized_contrastive_energy"] = []
    c.atomic_json(authority_path, authority)
    monkeypatch.setitem(c.PINS, "authority.json", c.sha256_file(authority_path))
    with pytest.raises(ValueError, match="feature_order"):
        c.source(root)
    monkeypatch.setattr(c, "SHARD_PIN", "sha256:wrong")
    with pytest.raises(ValueError, match="shard"):
        c.source(root)


def test_all_feature_formulas():
    """SCENARIO-REPORT-9819-FEATURES: independent full-vocabulary reference."""
    z = np.array(
        [[1.0, 2.0, -3.0, 0.0], [3.0, -1.0, 0.0, 2.0], [2.0, 0.0, 4.0, -1.0]], dtype=np.float32
    )
    u = z[::-1].copy()
    ids = [0, 3, 2]

    def stats(a):
        a = a.astype(np.float64)
        lse = np.log(np.exp(a).sum(axis=1))
        e = -a[np.arange(3), ids]
        p = np.exp(a) / np.exp(a).sum(axis=1, keepdims=True)
        return -lse, e, lse + e, -(p * np.log(p)).sum(axis=1)

    m, e, n, h = stats(z)
    um, ue, un, uh = stats(u)
    spill = -z.astype(np.float64)[np.arange(2), ids[:-1]] - m[1:]
    q = lambda a, p: float(np.quantile(a, p, method="linear"))
    expected_energy = [
        np.log1p(3),
        m.mean(),
        q(m, 0.9),
        q(m, 0.95),
        m.max(),
        m.std(),
        q(m, 0.95) - q(m, 0.5),
        np.abs(spill).mean(),
        q(np.abs(spill), 0.95),
        max(0, spill.max()),
        spill.mean(),
        e.mean(),
        q(e, 0.95),
        (m - um).mean(),
        q(m - um, 0.95),
        (e - ue).mean(),
    ]
    expected_probability = [
        np.log1p(3),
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
    ]
    out = c.features(z, u, ids)
    np.testing.assert_allclose(out["localized_contrastive_energy"], expected_energy, atol=1e-14)
    np.testing.assert_allclose(out["probability_length_rich"], expected_probability, atol=1e-14)
    np.testing.assert_allclose(out["raw_energy"], [np.log1p(3), m.mean(), np.abs(spill).mean(), 0])
    assert c.features(z[:1], u[:1], ids[:1])["raw_energy"][-2:] == [0.0, 1.0]
    for a, b, tokens in [(z, u[:2], ids), (z * float("nan"), u, ids), (z, u, [99] * 3), (z, u, [])]:
        with pytest.raises(ValueError):
            c.features(a, b, tokens)


def test_collect_build_and_cold_replay(tmp_path, monkeypatch):
    """SCENARIO-REPORT-9819-ARCHIVE: all slots,30 pairs,5 repeats and tamper rejection."""
    root, _, lease, obj = fixture(tmp_path, monkeypatch)
    work = c.source(root)
    raw = tmp_path / "raw"
    runtime = c.collect(work, raw)
    assert runtime["error"] is None and lease.released and obj.closed
    assert len(runtime["rows"]) == 300 and len(runtime["raw_pairs"]) == 30
    assert len(runtime["spot_checks"]) == 5
    assert runtime["spot_check_max_abs_logit_error"] == 0.0
    assert runtime["current_work_receipt"]["invocation_counts"]["forward_calls_completed"] == 610
    coverage = dict(percent_covered=100.0, excluded=0)
    assert c.ready(work, runtime, checks(), coverage) == 1
    assert c.ready(work, runtime, [], coverage) == 0
    assert c.ready(work, runtime, checks(), dict(percent_covered=99.0, excluded=0)) == 0
    value = c.build(
        work,
        runtime,
        checks(),
        coverage,
        dict(affects_gate=False),
        raw,
        "20261205",
        1.0,
        dict(setup_s=0.0),
    )
    path = tmp_path / "artifact.json"
    c.publish(path, value)
    assert c.replay(path)["passed"]
    assert value["MODEL_SPECS"] == [dict(hf_id="unsloth/Qwen3.8-27B-GGUF", quantization="Q4_K_M")]
    assert value["target_model"] == "unsloth/Qwen3.8-27B-GGUF"
    assert value["random_seed"] == 8299819
    assert value["gate_policy"] == "current_milestone_only_v1"
    assert value["generated_tokens"] == value["label_access_count"] == 0
    assert value["honest_verdict"] == "complete_positive_v829_qa_logits_b"
    assert c.main(["--verify", str(path)]) == 0
    original = json.loads(path.read_bytes())
    for key, bad in [
        ("qa_logits_b_ready_score", 0),
        ("forward_count", 599),
        ("label_access_count", 1),
        ("item_count", 299),
    ]:
        altered = deepcopy(original)
        altered[key] = bad
        c.publish(path, altered)
        assert not c.replay(path)["passed"]
    c.publish(path, original)
    path.write_text(
        path.read_text().replace(
            '"reproducibility_checksum": "sha256:', '"reproducibility_checksum": "sha256:bad'
        )
    )
    assert not c.replay(path)["passed"]
    c.publish(path, original)
    side = Path(value["shard_feature_table_reference"]["path"])
    saved = side.read_bytes()
    side.write_text("{}")
    assert not c.replay(path)["passed"]
    side.write_bytes(saved)
    altered_table = json.loads(saved)
    altered_table["rows"] = []
    c.atomic_json(side, altered_table)
    altered = deepcopy(original)
    altered["shard_feature_table_reference"] = c.ref(side)
    c.publish(path, altered)
    assert not c.replay(path)["passed"]
    side.write_bytes(saved)
    c.publish(path, original)
    lib = root / "libggml-cuda.so"
    lib_bytes = lib.read_bytes()
    lib.write_bytes(b"changed source")
    assert not c.replay(path)["passed"]
    lib.write_bytes(lib_bytes)
    row = runtime["rows"][0]
    row["features"]["raw_energy"][0] += 1
    value = c.build(work, runtime, checks(), coverage, {}, raw, "20261205", 1.0, {})
    c.publish(path, value)
    assert not c.replay(path)["passed"]
    row["features"]["raw_energy"][0] -= 1
    work["binding"] = "bad"
    value = c.build(work, runtime, checks(), coverage, {}, raw, "20261205", 1.0, {})
    c.publish(path, value)
    assert not c.replay(path)["passed"]


def test_collection_failures(tmp_path, monkeypatch):
    """REQ-REPORT-9819-ARCHIVE: retain attempted work and always release ownership."""
    root, _, lease, obj = fixture(tmp_path, monkeypatch)
    work = c.source(root)
    runtime = c.collect(work, tmp_path / "deadline", budget_s=0)
    assert "deadline" in runtime["error"] and lease.released and obj.closed
    work["device_uuid"] = "wrong"
    assert "device" in c.collect(work, tmp_path / "wrong-device")["error"]
    work["device_uuid"] = "gpu1"
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "0")
    assert "environment" in c.collect(work, tmp_path / "wrong-env")["error"]
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "1")
    obj.metadata = {"general.architecture": "wrong"}
    assert "architecture" in c.collect(work, tmp_path / "wrong-model")["error"]
    obj.metadata = {"general.architecture": "qwen35"}
    original = c.forward
    count = [0]

    def changed(*args):
        count[0] += 1
        return original(*args) + (1 if count[0] > 600 else 0)

    monkeypatch.setattr(c, "forward", changed)
    drift = c.collect(work, tmp_path / "drift")
    assert drift["spot_check_max_abs_logit_error"] == 1.0
    assert not c.ready(work, drift, checks(), dict(percent_covered=100.0, excluded=0))


def test_qualify_health_and_main(tmp_path, monkeypatch):
    """REQ-REPORT-9819-GATES: execute orchestration with local evidence and real coverage API."""
    root, _, _, _ = fixture(tmp_path, monkeypatch)
    logs = tmp_path / "logs"
    logs.mkdir()
    out = logs / "out"
    out.write_text("FAILED local::case\nERROR local issue\n")
    calls = []

    def command(name, argv, raw, timeout):
        calls.append((name, argv))
        if name == "adversarial":
            c.atomic_json(out, dict(reports=[dict(loaded=True, max_severity=0, flags=[])]))
        return dict(
            name=name,
            passed=True,
            timed_out=False,
            wall_time_s=0.1,
            argv=argv,
            stdout_reference=c.ref(out),
            stderr_reference=c.ref(out),
        )

    monkeypatch.setattr(c, "command", command)
    monkeypatch.setattr(c, "code_importers", lambda *args: [])

    class Coverage:
        def __init__(self, **kwargs):
            pass

        def load(self):
            pass

        def analysis2(self, path):
            return path, [1, 2], [], [], ""

    monkeypatch.setattr(c, "Coverage", Coverage)
    gate, cov = c.qualify(tmp_path / "checks")
    assert all(x["passed"] for x in gate) and cov["percent_covered"] == 100.0
    assert c.health_run(tmp_path / "health")["affects_gate"] is False

    def failed_command(*args, **kwargs):
        return dict(command(*args, **kwargs), passed=False, timed_out=True)

    monkeypatch.setattr(c, "command", failed_command)
    health = c.health_run(tmp_path / "failed-health")
    assert health["failed"] and health["timeouts"] and health["failure_details"]
    monkeypatch.setattr(c, "command", command)
    work = c.source(root)
    monkeypatch.setattr(c, "ROOT", root)
    monkeypatch.setattr(c, "source", lambda _: work)
    monkeypatch.setattr(c, "qualify", lambda _: (checks(), dict(percent_covered=100.0, excluded=0)))
    monkeypatch.setattr(c, "health_run", lambda _: health)

    class Event:
        def __init__(self):
            self.calls = 0

        def wait(self, timeout):
            self.calls += 1
            return self.calls > 1

        def set(self):
            pass

    class Thread:
        def __init__(self, target, daemon):
            self.target = target

        def start(self):
            self.target()

        def join(self):
            pass

    monkeypatch.setattr(c, "threading", SimpleNamespace(Event=Event, Thread=Thread))
    path = tmp_path / "published.json"
    assert (
        c.main(["--date", "20261205", "--raw", str(tmp_path / "main"), "--output", str(path)]) == 0
    )
    published = json.loads(path.read_bytes())
    assert published["qa_logits_b_ready_score"] == 1
    assert list(published["phase_timings_s"].values()) == sorted(
        published["phase_timings_s"].values()
    )
    for name in ["cold_replay", "adversarial", "row_lint"]:
        assert sum(n == name for n, _ in calls) == 2
    with pytest.raises(SystemExit):
        c.main(["--date", "20261204"])
    monkeypatch.setattr(c, "main", lambda: 0)
    runpy.run_path(str(Path(__file__).resolve().parents[2] / c.CLI), run_name="__main__x")
    with pytest.raises(SystemExit) as done:
        runpy.run_path(str(Path(__file__).resolve().parents[2] / c.CLI), run_name="__main__")
    assert done.value.code == 0


def test_primary_size_limit(tmp_path):
    """REQ-REPORT-9819-GATES: oversized primary evidence must be moved into a sidecar."""
    with pytest.raises(ValueError, match="10MB"):
        c.publish(tmp_path / "oversized.json", dict(payload="x" * 10_000_000))


def test_verifier_severity_policy(tmp_path):
    """SCENARIO-REPORT-9819-GATES: informational findings are auditable, not failures."""
    path = tmp_path / "verifier.json"
    result = dict(
        name="adversarial",
        passed=False,
        exit_code=1,
        timed_out=False,
        stdout_reference=dict(path=str(path)),
    )
    for reports, expected in [
        ([dict(loaded=True, max_severity=0, flags=[dict(severity="info")])], True),
        ([dict(loaded=True, max_severity=-1, flags=[])], True),
        ([dict(loaded=True, max_severity=1, flags=[dict(severity="warn")])], False),
        ([dict(loaded=False, max_severity=-1, flags=[])], False),
        ([dict(loaded=True, max_severity=0, flags=[dict(severity="warn")])], False),
        ([dict(loaded=True, max_severity=0, flags=[dict(severity="critical")])], False),
        ([dict(loaded=True, max_severity=2, flags=[dict(severity="critical")])], False),
        ([], False),
    ]:
        c.atomic_json(path, dict(reports=reports))
        checked = c.verifier_check(dict(result))
        assert checked["passed"] is expected
        assert checked["exit_code"] == 1
    path.write_text("invalid json")
    assert not c.verifier_check(dict(result))["passed"]
    path.unlink()
    assert not c.verifier_check(dict(result))["passed"]


def test_label_guard_precedes_hashing(monkeypatch):
    """SCENARIO-REPORT-9819-AUTH: even hashing evaluator labels is forbidden."""
    monkeypatch.setattr(c.d, "authenticated", lambda _: pytest.fail("label bytes accessed"))
    with pytest.raises(ValueError, match="label_file_access_forbidden"):
        c.read(dict(path="/forbidden/evaluator_labels.json", sha256="unused"))


def test_contract_authentication(tmp_path, monkeypatch):
    """REQ-REPORT-9819-AUTH: current contract binds this run."""
    root, _, _, _ = fixture(tmp_path, monkeypatch)
    path = root / "contract.json"
    original = json.loads(path.read_bytes())
    for key, bad in [
        ("contract_ready_score", 0),
        ("gate_policy", "old"),
        ("retained_exp9774_reference", {}),
        ("full_task_objects", []),
    ]:
        altered = dict(original, **{key: bad})
        c.atomic_json(path, altered)
        monkeypatch.setitem(c.PINS, "contract.json", c.sha256_file(path))
        with pytest.raises(ValueError, match="contract"):
            c.source(root)
    c.atomic_json(path, original)
    monkeypatch.setitem(c.PINS, "contract.json", c.sha256_file(path))


def test_ast_importers_and_verifier_timeout(tmp_path):
    """SCENARIO-REPORT-9819-GATES: owned modules have no prior consumers; timeouts fail."""
    assert c.code_importers(c.ROOT, c.OWNED, c.TEST) == []
    path = tmp_path / "verifier.json"
    c.atomic_json(path, dict(reports=[dict(loaded=True, max_severity=0, flags=[])]))
    assert not c.verifier_check(dict(timed_out=True, stdout_reference=c.ref(path)))["passed"]


def test_checkpoint_and_configuration(tmp_path, monkeypatch):
    """REQ-REPORT-9819-ARCHIVE: completed items survive and frozen options cannot drift."""
    root, _, _, _ = fixture(tmp_path, monkeypatch)
    writes = []
    real_write = c.atomic_json

    def checkpoint(path, value):
        if path.name == "checkpoint.json":
            writes.append(len(value["rows"]))
        real_write(path, value)

    monkeypatch.setattr(c, "atomic_json", checkpoint)
    work = c.source(root)
    runtime = c.collect(work, tmp_path / "checkpoints")
    assert writes == [*range(1, 301), 300]
    assert c.ready(work, runtime, checks(), dict(percent_covered=100.0, excluded=0))
    path = root / "runtime.json"
    value = json.loads(path.read_bytes())
    value["qualified_runtime_config_pad512"]["llama_kwargs"]["n_batch"] = 256
    real_write(path, value)
    monkeypatch.setitem(c.PINS, "runtime.json", c.sha256_file(path))
    with pytest.raises(ValueError, match="qualified"):
        c.source(root)


def test_qa_grounding_and_telemetry(tmp_path, monkeypatch):
    """REQ-REPORT-9819-AUTH/ARCHIVE: QA grounding and linked measured samples."""
    root, rows, _, _ = fixture(tmp_path, monkeypatch)
    for field in ["knowledge", "question", "response"]:
        altered = deepcopy(rows)
        altered[0][field] = " "
        with pytest.raises(ValueError, match="grounding"):
            c.validate_roster(altered)
    monkeypatch.setattr(c.subprocess, "check_output", lambda *a, **kw: "25, 120.0")
    sample = c.gpu_sample("model_load")
    assert sample["experiment_id"] == 9819
    assert sample["task_id"] == "exp9819-qa-logits-b"
    assert sample["runner_selection"] == "single_gpu_leased_gpu1"
    assert sample["concurrent_model_count"] == 1
    assert sample["utilization_gpu_percent"] == 25.0
    assert sample["power_draw_w"] == 120.0
    monkeypatch.setattr(c.subprocess, "check_output", lambda *a, **kw: "bad")
    assert c.gpu_sample("preparation")["utilization_status"] == "unavailable"


def test_phase_metadata_and_health_independence(tmp_path, monkeypatch):
    """REQ-REPORT-9819-GATES: all JSON evidence carries identity and phase metadata."""
    root, _, _, _ = fixture(tmp_path, monkeypatch)
    work = c.source(root)
    runtime = c.collect(work, tmp_path / "collect")
    cov = dict(percent_covered=100.0, excluded=0)
    value = c.build(
        work,
        runtime,
        checks(),
        cov,
        dict(ran=["failed-old-suite"], failed=["old"], affects_gate=False),
        tmp_path,
        "20261205",
        1.0,
        dict(c.PHASES),
    )
    assert value["qa_logits_b_ready_score"] == 1
    assert not c.ready(work, runtime, checks(), dict(percent_covered=100.0, excluded=1))
    assert value["runner_selection"] == "single_gpu_leased_gpu1"
    assert {"model_load", "collection_forwards", "spot_checks"} <= runtime["phase_timings_s"].keys()
    for path in [
        tmp_path / "work.json",
        tmp_path / "runtime.json",
        tmp_path / "features.json",
        tmp_path / "raw-pairs.json",
        tmp_path / "collect/events.json",
        tmp_path / "collect/checkpoint.json",
    ]:
        evidence = json.loads(path.read_bytes())
        assert evidence["runner_identity"]["pid"] == os.getpid()
        assert evidence["phase_timings_s"]
        assert evidence["experiment_id"] == 9819
    assert all(s["experiment_id"] == 9819 for s in value["gpu_telemetry"])
