"""REQ-REPORT-9753-BLIND/COLLECT/GATES: local fixtures never open evaluator labels."""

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

from carnot.reporting import ragtruth_logits_c_v824 as c


def fixture(tmp_path, monkeypatch):
    """Seal public inputs independently so mutations exercise the real hash boundary."""
    for key in list(os.environ):
        if key.startswith(("CUDA_", "GGML_CUDA_")) or key == "CUBLAS_WORKSPACE_CONFIG":
            monkeypatch.delenv(key)
    root = tmp_path / "root"
    root.mkdir()
    model = root / "model.gguf"
    model.write_bytes(b"fixture model")
    roster = dict(questions=[], rows=[])
    for i in range(100):
        roster["questions"].append(dict(source_id=str(i), order=200 + i, shard=2))
        for j in range(3):
            roster["rows"].append(
                dict(
                    qid=str(i),
                    order=200 + i,
                    unit_id=f"{i}:{j}",
                    question="p",
                    answer_text="a b",
                    total_tokens=3,
                    answer_tokens=2,
                    response_id=f"{i}:{j}",
                    sibling=str(j),
                    static_role="TEST100",
                    online_role="TEST100",
                    task_type="QA",
                )
            )
    c.atomic_json(root / "shard.json", roster)
    config = dict(
        cuda_device_index=1,
        env_vars=dict(CUDA_VISIBLE_DEVICES="1"),
        llama_kwargs=dict(model_path=str(model)),
        pad_length=1024,
        execution_mode="single_pass",
        reset_method="memory_clear",
    )
    runtime = dict(
        runtime_determinism_ready_score=1,
        pad1024_ready_score=1,
        execution_mode="single_pass",
        qualified_runtime_config_pad1024=config,
        gpu_telemetry=[dict(index=1, uuid="gpu1")],
        work=dict(
            pad_token_id=0,
            model=dict(model_path=str(model), sha256=c.sha256_file(model)),
            native_libraries=[],
        ),
    )
    authority = dict(
        cohort_authority_ready_score=1,
        shard_c_roster_reference=c.ref(root / "shard.json"),
        evaluator_label_reference=dict(path="/must/not/open"),
    )
    pins = {}
    for name, value in [("runtime.json", runtime), ("cohort.json", authority)]:
        c.atomic_json(root / name, value)
        pins[name] = c.sha256_file(root / name)
    monkeypatch.setattr(c, "PINS", pins)
    monkeypatch.setattr(
        c, "telemetry", lambda device: dict(index=device, uuid="gpu1", used_mb=17000, free_mb=7000)
    )

    class Lease:
        def __init__(self):
            self.document = dict(phase="preflight")
            self.phases = []

        def transition(self, phase, **kwargs):
            self.document["phase"] = phase
            self.phases.append(phase)

        def owner_receipt(self):
            return dict(fixture=True)

        def release(self):
            return dict(released=True)

        def close(self):
            pass

    lease = Lease()
    monkeypatch.setattr(c, "GpuLease", SimpleNamespace(acquire=lambda **kwargs: lease))

    class Model:
        metadata = {"general.architecture": "qwen35"}
        closed = False

        def tokenize(self, text, **kwargs):
            return [1] if text == b"p\n\n" else [1, 2, 3]

        def token_eos(self):
            return 0

        def close(self):
            self.closed = True

    model_obj = Model()
    monkeypatch.setitem(
        sys.modules,
        "llama_cpp",
        SimpleNamespace(Llama=lambda **kwargs: model_obj, llama_supports_gpu_offload=lambda: True),
    )
    monkeypatch.setattr(
        c,
        "forward",
        lambda *args: np.array([[1, 0, 0, 0], [0, 0, 2, 0]], dtype=np.float32),
    )
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "1")
    return root, roster, lease, model_obj


def test_authentication_and_public_boundary(tmp_path, monkeypatch):
    """REQ-REPORT-9753-BLIND: only the sealed public shard is decoded."""
    root, roster, _, _ = fixture(tmp_path, monkeypatch)
    work = c.source(root)
    assert len(work["roster"]) == 300
    assert work["raw_qids"] == [str(i) for i in range(10)]
    for mutate in [
        lambda r: r["rows"][0].update(labels=[]),
        lambda r: r["rows"][1].update(unit_id="0:0"),
        lambda r: r["questions"][0].update(order=0),
    ]:
        bad = deepcopy(roster)
        mutate(bad)
        with pytest.raises(ValueError):
            c.validate_roster(bad)
    c.atomic_json(root / "runtime.json", dict(bad=True))
    with pytest.raises(ValueError, match="hash"):
        c.source(root)


def test_authority_config_rejections(tmp_path, monkeypatch):
    """SCENARIO-REPORT-9753-BLIND: no readiness or mode can be silently inferred."""
    root, _, _, _ = fixture(tmp_path, monkeypatch)
    original = json.loads((root / "runtime.json").read_text())
    for updates in [
        dict(runtime_determinism_ready_score=0),
        dict(execution_mode="bad"),
        dict(qualified_runtime_config_pad1024=dict(pad_length=256)),
    ]:
        c.atomic_json(root / "runtime.json", dict(original, **updates))
        monkeypatch.setitem(c.PINS, "runtime.json", c.sha256_file(root / "runtime.json"))
        with pytest.raises(ValueError):
            c.source(root)
    c.atomic_json(root / "runtime.json", original)
    monkeypatch.setitem(c.PINS, "runtime.json", c.sha256_file(root / "runtime.json"))
    (root / "model.gguf").write_bytes(b"changed")
    with pytest.raises(ValueError, match="hash"):
        c.source(root)


def test_features_and_alignment():
    """REQ-REPORT-9753-COLLECT: exact Exp9126 plus explicitly requested scalars."""
    z = np.array([[2, 0], [0, 2]], dtype=np.float32)
    value = c.statistics(z, [0, 1], 1)
    assert len(value["features"]) == 7
    assert value["token_count"] == 2
    assert value["answer_level_features"]["std_nll"] == 0
    assert value["answer_level_features"]["mean_spill"] == pytest.approx(np.log1p(np.exp(-2)))
    assert c.statistics(z[:1], [0], 1)["answer_level_features"]["mean_spill"] is None

    class M:
        def tokenize(self, text, **kwargs):
            return [1] if text == b"p\n\n" else [1, 2, 3]

    assert c.prepare(
        M(), dict(question="p", answer_text="ab", total_tokens=3, answer_tokens=2)
    ) == ([1, 2], [2, 3], 1)
    with pytest.raises(ValueError):
        c.prepare(M(), dict(question="p", answer_text="ab", total_tokens=4, answer_tokens=2))
    with pytest.raises(ValueError):
        c.prepare(M(), dict(question="p", answer_text="ab", total_tokens=3, answer_tokens=3))


def test_scripted_collection_and_replay(tmp_path, monkeypatch):
    """SCENARIO-REPORT-9753-COLLECT: full shard, 30 archives, 15 exact re-forwards."""
    root, _, lease, model = fixture(tmp_path, monkeypatch)
    work = c.source(root)
    raw = tmp_path / "raw"
    checkpoints = []
    atomic = c.atomic_json

    def write(path, value):
        if path.name == "checkpoint.json":
            checkpoints.append(len(value["rows"]))
        atomic(path, value)

    monkeypatch.setattr(c, "atomic_json", write)
    runtime = c.collect(work, raw)
    assert not runtime["error"]
    assert len(runtime["rows"]) == 300
    assert checkpoints == list(range(3, 301, 3))
    assert len(runtime["raw_vectors"]) == 30
    assert runtime["consensus_telemetry"]["total_raw_forwards"] == 315
    assert runtime["spot_check_max_abs_diff"] == 0
    assert model.closed and lease.document["phase"] == "terminal_complete"
    checks = [dict(name=n, passed=True) for n in c.REQUIRED]
    coverage = dict(percent_covered=100.0, excluded=0)
    artifact = c.build(
        work, runtime, checks, coverage, dict(affects_gate=False), raw, "20261203", 1, {}
    )
    assert artifact["logits_c_ready_score"] == 1
    assert artifact["gate_policy"] == "current_milestone_only_v1"
    assert artifact["generated_tokens"] == 0
    assert work["spot_qids"] == [str(i) for i in range(5)]
    assert len(runtime["spot_checks"]) == 15
    for required in c.REQUIRED:
        assert c.ready(work, runtime, [x for x in checks if x["name"] != required], coverage) == 0
    assert c.ready(work, runtime, checks, dict(percent_covered=99.0, excluded=0)) == 0
    output = tmp_path / "artifact.json"
    c.publish(output, artifact)
    assert c.replay(output)["passed"]
    child = subprocess.run(
        [sys.executable, str(c.ROOT / c.CLI), "--verify", str(output)],
        cwd=tmp_path,
        env={k: v for k, v in os.environ.items() if k != "PYTHONPATH"},
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert child.returncode == 0, child.stdout + child.stderr
    original_work = (raw / "work.json").read_bytes()
    damaged = json.loads(original_work)
    damaged["binding"] = "bad"
    c.atomic_json(raw / "work.json", damaged)
    altered = dict(artifact, work_reference=c.ref(raw / "work.json"))
    c.publish(output, altered)
    assert "binding" in c.replay(output)["error"]
    (raw / "work.json").write_bytes(original_work)
    model_path = root / "model.gguf"
    model_path.write_bytes(b"tampered")
    c.publish(output, artifact)
    assert "source_or_code" in c.replay(output)["error"]
    model_path.write_bytes(b"fixture model")
    original_features = (raw / "features.json").read_bytes()
    c.atomic_json(raw / "features.json", dict(rows=[]))
    altered = dict(artifact, features_reference=c.ref(raw / "features.json"))
    c.publish(output, altered)
    assert "sidecar_row" in c.replay(output)["error"]
    (raw / "features.json").write_bytes(original_features)
    original_runtime = (raw / "runtime.json").read_bytes()
    damaged_runtime = json.loads(original_runtime)
    damaged_runtime["rows"][0]["logits_sha256"] = "bad"
    damaged_features = json.loads(original_features)
    damaged_features["rows"] = damaged_runtime["rows"]
    c.atomic_json(raw / "runtime.json", damaged_runtime)
    c.atomic_json(raw / "features.json", damaged_features)
    altered = dict(
        artifact,
        runtime_reference=c.ref(raw / "runtime.json"),
        features_reference=c.ref(raw / "features.json"),
    )
    c.publish(output, altered)
    assert "raw_feature" in c.replay(output)["error"]
    (raw / "runtime.json").write_bytes(original_runtime)
    (raw / "features.json").write_bytes(original_features)
    c.publish(output, artifact)
    tampered = json.loads(output.read_bytes())
    tampered["response_count"] = 299
    output.write_text(json.dumps(tampered))
    assert "checksum" in c.replay(output)["error"]
    artifact["logits_c_ready_score"] = 0
    c.publish(output, artifact)
    assert not c.replay(output)["passed"]
    artifact["logits_c_ready_score"] = 1
    c.publish(output, artifact)
    Path(artifact["features_reference"]["path"]).write_text("{}")
    assert not c.replay(output)["passed"]
    output.write_text("{}")
    assert not c.replay(output)["passed"]
    artifact = c.build(work, runtime, [], coverage, {}, raw, "20261203", 1, {})
    assert artifact["honest_verdict"] == "complete_null_v824_ragtruth_logits_c"


def test_consensus_and_failed_collection(tmp_path, monkeypatch):
    """REQ-REPORT-9753-COLLECT: quorum telemetry and live null retain attempted calls."""
    root, _, _, _ = fixture(tmp_path, monkeypatch)
    work = c.source(root)
    work["config"]["execution_mode"] = "consensus_3of7"
    clean = c.forward
    calls = 0

    def glitch_then_fail(*args):
        nonlocal calls
        calls += 1
        if calls == 11:
            raise RuntimeError("scripted stop after three consensus answers")
        return clean(*args) + (1 if calls == 1 else 0)

    monkeypatch.setattr(c, "forward", glitch_then_fail)
    runtime = c.collect(work, tmp_path / "consensus")
    assert runtime["consensus_telemetry"]["total_raw_forwards"] == 11
    assert runtime["consensus_telemetry"]["max_passes_per_call"] == 4
    assert runtime["consensus_telemetry"]["single_pass_glitches_caught"] == 1

    def fail(*args):
        raise RuntimeError("native failure")

    monkeypatch.setattr(c, "forward", fail)
    result = c.collect(work, tmp_path / "failed")
    assert "native failure" in result["error"]
    assert len(result["rows"]) == 300 and result["rows"][0]["status"] == "failed"
    assert result["current_work_receipt"]["invocation_counts"]["forward_calls_failed"] == 1
    assert result["consensus_telemetry"]["total_raw_forwards"] == 1


def test_collection_preconditions_spot_drift_and_budget(tmp_path, monkeypatch):
    """SCENARIO-REPORT-9753-COLLECT: wrong GPU/env, byte drift and safety stop fail closed."""
    root, _, _, model = fixture(tmp_path, monkeypatch)
    work = c.source(root)
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "wrong")
    assert "environment" in c.collect(work, tmp_path / "env")["error"]
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "1")
    monkeypatch.setitem(work, "device_uuid", "wrong")
    assert "device" in c.collect(work, tmp_path / "gpu")["error"]
    work["device_uuid"] = "gpu1"
    model.metadata = {"general.architecture": "wrong"}
    assert "architecture" in c.collect(work, tmp_path / "architecture")["error"]
    model.metadata = {"general.architecture": "qwen35"}
    assert "deadline" in c.collect(work, tmp_path / "budget", budget_s=0)["error"]
    calls = 0

    def drift(*args):
        nonlocal calls
        calls += 1
        return np.ones((2, 4), dtype=np.float32) * (1 if calls <= 300 else 2)

    monkeypatch.setattr(c, "forward", drift)
    assert c.collect(work, tmp_path / "drift")["spot_check_max_abs_diff"] == 1


def test_qualify_health_and_cli(tmp_path, monkeypatch):
    """SCENARIO-REPORT-9753-GATES: real entrypoint and current checks, isolated health."""
    calls = []

    def command(name, argv, raw, timeout):
        calls.append(name)
        out = tmp_path / (name + ".log")
        out.write_text("FAILED example::bad\n")
        return dict(
            name=name,
            argv=argv,
            passed=True,
            timed_out=False,
            wall_time_s=0,
            stdout=dict(path=str(out)),
            stderr=dict(path=str(out)),
        )

    monkeypatch.setattr(c, "command", command)

    class Cov:
        def __init__(self, **kwargs):
            pass

        def load(self):
            pass

        def analysis2(self, path):
            return path, [1, 2], [], [], ""

    monkeypatch.setattr(c, "Coverage", Cov)
    checks, coverage = c.qualify(tmp_path / "checks")
    assert all(x["passed"] for x in checks) and coverage["percent_covered"] == 100
    health = c.health_run(tmp_path / "health")
    assert not health["affects_gate"] and health["passed"]

    def failed(*args):
        return dict(command(*args), passed=False, timed_out=True)

    monkeypatch.setattr(c, "command", failed)
    assert c.health_run(tmp_path / "timeout")["timeouts"]
    monkeypatch.setattr(c, "replay", lambda path: dict(passed=True))
    assert c.main(["--verify", str(tmp_path / "artifact")]) == 0
    with pytest.raises(SystemExit):
        c.main(["--date", "bad"])
    monkeypatch.setattr(sys, "argv", [str(c.ROOT / c.CLI), "--verify", str(tmp_path / "artifact")])
    with pytest.raises(SystemExit) as e:
        runpy.run_path(str(c.ROOT / c.CLI), run_name="__main__")
    assert e.value.code == 0


def test_parent_worker_publication_and_recovery(tmp_path, monkeypatch, capsys):
    """REQ-REPORT-9753-GATES: parent publishes only current work and survives a killed child."""
    root, _, _, _ = fixture(tmp_path, monkeypatch)
    work = c.source(root)
    monkeypatch.setattr(c, "source", lambda root: work)
    checks = [dict(name=n, passed=True) for n in c.REQUIRED]
    monkeypatch.setattr(
        c, "qualify", lambda raw: (list(checks), dict(percent_covered=100.0, excluded=0))
    )
    monkeypatch.setattr(
        c,
        "health_run",
        lambda raw: dict(
            ran=["fixture"],
            passed=[],
            failed=["old"],
            timeouts=[],
            wall_time_s=0,
            affects_gate=False,
        ),
    )

    def command(name, argv, raw, timeout):
        if name == "live_collection":
            assert c.main(argv[3:]) == 0
        return dict(name=name, passed=True, timed_out=False)

    monkeypatch.setattr(c, "command", command)

    class Event:
        def __init__(self):
            self.calls = 0

        def wait(self, timeout):
            self.calls += 1
            return self.calls > 1

        def set(self):
            pass

    class Thread:
        def __init__(self, target, **kwargs):
            self.target = target

        def start(self):
            self.target()

        def join(self):
            pass

    monkeypatch.setattr(c, "threading", SimpleNamespace(Event=Event, Thread=Thread))
    output = tmp_path / "primary.json"
    assert c.main(["--raw", str(tmp_path / "parent"), "--output", str(output)]) == 0
    value = json.loads(output.read_text())
    assert value["logits_c_ready_score"] == 1 and value["health_run"]["failed"] == ["old"]
    assert "heartbeat" in capsys.readouterr().out
    worker = tmp_path / "parent/worker"
    recovered = c.recover(work, worker)
    assert len(recovered["rows"]) == 300 and len(recovered["raw_vectors"]) == 30
    assert c.recover(work, tmp_path / "missing")["error"]
    events = json.loads((worker / "events.json").read_text())["events"]
    events.pop()
    c.atomic_json(worker / "events.json", dict(events=events))
    assert (
        c.recover(work, worker)["current_work_receipt"]["invocation_counts"][
            "forward_calls_cancelled"
        ]
        == 1
    )
    monkeypatch.setattr(
        c, "command", lambda name, *args: dict(name=name, passed=False, timed_out=True)
    )
    assert c.main(["--raw", str(tmp_path / "failed-parent"), "--output", str(output)]) == 0
    assert json.loads(output.read_text())["logits_c_ready_score"] == 0
