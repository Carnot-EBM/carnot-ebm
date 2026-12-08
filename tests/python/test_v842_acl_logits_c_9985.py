"""REQ-ACL-9985-1 through REQ-ACL-9985-5: public custody and operational gates."""

from copy import deepcopy
import json
from pathlib import Path
import runpy
import sys
from types import SimpleNamespace

import numpy as np
import pytest

from carnot.reporting import acl_logits_c_9985 as m
from carnot.reporting.current_work_receipt import atomic_json, canonical_hash


@pytest.fixture
def row():
    return dict(
        item_id="acl:560",
        selection_order=560,
        answer="é",
        context="evidence",
        question="q",
        answer_start=2,
        answer_start_uncond=2,
        tokens_cond=[6, 7, 1, 2],
        tokens_uncond=[5, 7, 1, 2],
        total_tokens_cond=4,
        total_tokens_uncond=4,
        answer_token_count=2,
    )


class Model:
    metadata = {"general.architecture": "qwen35"}

    def __init__(self, **kwargs):
        self.closed = False

    def tokenize(self, text, **kwargs):
        prefix = [6, 7] if text.startswith(b"Context:") else [5, 7]
        return prefix + ([1, 2] if text.endswith("é".encode()) else [])

    def detokenize(self, ids):
        return {1: b"\xc3", 2: b"\xa9"}[ids[0]]

    def token_eos(self):
        return 9

    def close(self):
        self.closed = True


class Lease:
    def __init__(self):
        self.document = {"phase": "loading"}

    def transition(self, phase, **kwargs):
        self.document["phase"] = phase

    def heartbeat(self):
        pass

    def release(self):
        return {"released": True}

    def close(self):
        pass


@pytest.fixture
def work(row):
    return dict(
        config={"env_vars": {}, "llama_kwargs": {"model_path": "frozen"}},
        pad_token_id=9,
        device_uuid="GPU1",
        source_references=[],
        code_references=[],
        roster=[dict(row, item_id=f"acl:{i}", selection_order=i) for i in range(560, 840)],
    )


@pytest.fixture
def native(monkeypatch):
    lease = Lease()
    monkeypatch.setattr(m.GpuLease, "acquire", lambda **kw: lease)
    monkeypatch.setitem(
        sys.modules,
        "llama_cpp",
        SimpleNamespace(Llama=Model, llama_supports_gpu_offload=lambda: True),
    )
    monkeypatch.setattr(
        m, "telemetry", lambda device: dict(status="measured", uuid="GPU1", used_mb=1)
    )
    monkeypatch.setattr(m, "forward", lambda *args: np.arange(32, dtype=np.float32).reshape(4, 8))
    for key in list(m.os.environ):
        if key.startswith(("CUDA_", "GGML_CUDA_")) or key == "CUBLAS_WORKSPACE_CONFIG":
            monkeypatch.delenv(key)
    return lease


@pytest.fixture
def runtime(tmp_path, work, native):
    return m.collect(work, tmp_path / "worker", m.Clock(tmp_path / "clock.jsonl"))


def checks():
    return [dict(name=n, passed=True) for n in m.REQUIRED]


def test_identity_clock_and_prepare(tmp_path, row):
    """REQ-ACL-9985-1/5: exact identities and lossless UTF-8 boundaries."""
    meta = m.envelope()
    assert meta["milestone"] == "2026.12.842"
    assert meta["task_id"] == "exp9985-acl-logits-c"
    assert meta["experiment_id"] == 9985
    assert meta["gate_policy"] == "current_milestone_only_v1"
    assert m.prepare(Model(), row) == [1, 2]
    assert m.token_offsets(Model(), [1, 2], "é") == [[0, 1], [1, 2]]
    with pytest.raises(ValueError, match="alignment"):
        m.prepare(Model(), dict(row, answer_start=1))
    model = Model()
    original = model.tokenize
    model.tokenize = lambda text, **kw: (
        [5, 7, 2, 1]
        if text.startswith(b"Question:") and text.endswith("é".encode())
        else original(text, **kw)
    )
    with pytest.raises(ValueError, match="answer"):
        m.prepare(model, dict(row, tokens_uncond=[5, 7, 2, 1]))
    clock = m.Clock(tmp_path / "phases.jsonl")
    clock.phase("tokenization")
    before = deepcopy(clock.spans)
    clock.phase("forward_conditional")
    assert clock.spans[:1] == before
    assert clock.spans[0]["end"] == clock.spans[1]["start"]


@pytest.mark.parametrize(
    "severity,flags,expected",
    [
        (-1, [], True),
        (0, [{"severity": "info"}], True),
        (1, [{"severity": "warning"}], False),
        (2, [{"severity": "critical"}], False),
    ],
)
def test_verifier_four_branches(severity, flags, expected):
    """REQ-ACL-9985-4: all four severity branches share one predicate."""
    report = dict(
        loaded=True,
        max_severity=severity,
        flags=flags,
        warning_count=int(severity == 1),
        critical_count=int(severity == 2),
    )
    assert m.verifier_check(report, False, int(severity >= 0)) is expected
    assert not m.verifier_check(report, True, 0)
    assert not m.verifier_check(report, False, 2)
    assert not m.verifier_check(dict(report, loaded=False), False, 0)
    assert not m.verifier_check(dict(report, warning_count=1), False, 0)
    assert not m.verifier_check(dict(report, critical_count=1), False, 0)
    assert not m.verifier_check({}, False, 0)


def test_features_and_traces(row):
    """REQ-ACL-9985-3: exact normalizers, margins and probability diagnostics."""
    c = np.array([[0, 3, 1, 2], [0, 1, 4, 2], [1, 0, 3, 2]], dtype=np.float32)
    u = c + np.array([0, 1, 0, -1], dtype=np.float32)
    v = m.features(c, u, [1, 2])
    t = m.trace(row, [1, 2], [[0, 1], [1, 2]], v)
    assert t["answer_byte_offsets"] == [[0, 1], [1, 2]]
    assert t["topk"]["conditional"]["token_ids"][0] == [1, 3, 2, 0]
    assert t["topk"]["conditional"]["top1_top2_margin_t"] == [1.0, 2.0]
    assert np.allclose(
        t["input_evidence_predictability"]["conditional_probability_t"],
        np.exp(-np.array(t["nll_cond_t"])),
    )
    assert v["concor_candidate_margin"]["competitor_token_ids"] == [3, 3]
    assert np.isfinite(v["concor_candidate_margin"]["margin_t"]).all()
    assert not v["input_evidence_predictability"]["learned_source_alignment_measured"]


def test_collection_and_readiness(tmp_path, work, runtime):
    """REQ-ACL-9985-2/4: exact budget, round-trip archives, health isolation."""
    assert runtime["error"] is None
    assert len(runtime["rows"]) == 280
    assert len(runtime["raw_pairs"]) == 28
    assert runtime["spot_check_max_abs_logit_error"] == 0.0
    assert runtime["current_work_receipt"]["invocation_counts"]["forward_calls_completed"] == 560
    cov = dict(percent_covered=100.0, excluded=0)
    assert m.ready(work, runtime, checks(), cov) == 1
    assert m.ready(work, runtime, [], cov) == 0
    assert m.ready(work, runtime, checks(), dict(cov, percent_covered=99)) == 0
    assert m.ready(work, dict(runtime, error="bad"), checks(), cov) == 0
    value = m.build(
        work,
        runtime,
        checks(),
        cov,
        {"failed": ["old"], "affects_gate": False},
        tmp_path / "artifact",
        "20261208",
        m.Clock(tmp_path / "publish.jsonl"),
    )
    assert value["acl_logits_c_ready_score"] == 1
    assert value["verdict_class"] == "positive"
    assert value["total_live_forwards"] == 560
    assert value["raw_npy_pair_count"] == 28
    p = tmp_path / "artifact.json"
    m.publish(p, value)
    assert m.replay(p)["passed"]


def test_collection_failures(tmp_path, work, native, monkeypatch):
    """SCENARIO-ACL-9985-2: failures never leave a model or lease resident."""
    clock = m.Clock(tmp_path / "clock")
    monkeypatch.setattr(
        m, "forward", lambda *a: (_ for _ in ()).throw(RuntimeError("native failed"))
    )
    failed = m.collect(work, tmp_path / "failed", clock)
    assert "native failed" in failed["error"]
    assert failed["lease_release"]["released"]
    stale = m.Clock(tmp_path / "stale", entry=m.time.monotonic() - 3301)
    assert "measurement_deadline" in m.collect(work, tmp_path / "deadline", stale)["error"]
    assert (
        "environment"
        in m.collect(
            dict(work, config=dict(work["config"], env_vars={"CUDA_VISIBLE_DEVICES": "1"})),
            tmp_path / "env",
            clock,
        )["error"]
    )
    assert (
        "device" in m.collect(dict(work, device_uuid="other"), tmp_path / "device", clock)["error"]
    )
    assert (
        "identity" in m.collect(dict(work, pad_token_id=8), tmp_path / "identity", clock)["error"]
    )


def test_read_and_source_authentication(tmp_path, monkeypatch):
    """REQ-ACL-9985-1: hash drift and private paths fail before model admission."""
    path = tmp_path / "public.json"
    atomic_json(path, {"rows": []})
    reference = m.ref(path)
    assert m.read(reference) == {"rows": []}
    with pytest.raises(ValueError, match="hash"):
        m.read(dict(reference, sha256="bad"))
    private = tmp_path / "evaluator_vault.json"
    private.write_text("secret")
    link = tmp_path / "public-link.json"
    link.symlink_to(private)
    for p in [private, link, tmp_path / "labels.json"]:
        with pytest.raises(ValueError, match="forbidden"):
            m.read({"path": str(p)})
    a = json.loads((m.ROOT / list(m.PINS)[0]).read_bytes())
    r = json.loads((m.ROOT / list(m.PINS)[1]).read_bytes())
    monkeypatch.setattr(
        m,
        "read",
        lambda receipt: (
            a
            if receipt["path"].endswith(list(m.PINS)[0])
            else r
            if receipt["path"].endswith(list(m.PINS)[1])
            else {"rows": [{}] * 840}
        ),
    )
    monkeypatch.setattr(m, "validate_public", lambda rows: None)
    hashes = {entry["path"]: entry["sha256"] for entry in r["work"]["native_libraries"]}
    hashes[r["qualified_runtime_config_pad1024"]["llama_kwargs"]["model_path"]] = m.MODEL_HASH
    original = m.sha256_file
    monkeypatch.setattr(m, "sha256_file", lambda p: hashes.get(str(p)) or original(p))
    assert len(m.source(m.ROOT)["roster"]) == 280
    hashes[r["qualified_runtime_config_pad1024"]["llama_kwargs"]["model_path"]] = "bad"
    with pytest.raises(ValueError, match="native"):
        m.source(m.ROOT)
    r["pad1024_runtime_ready_score"] = 0
    with pytest.raises(ValueError, match="unqualified"):
        m.source(m.ROOT)


def test_replay_tamper(tmp_path, work, runtime):
    """SCENARIO-ACL-9985-5: rehashing an altered claim cannot conceal drift."""
    value = m.build(
        work,
        runtime,
        checks(),
        dict(percent_covered=100.0, excluded=0),
        {},
        tmp_path / "archive",
        "20261208",
        m.Clock(tmp_path / "phases"),
    )
    path = tmp_path / "candidate.json"
    m.publish(path, value)
    for key, bad in [
        ("milestone", "old"),
        ("task_id", "wrong"),
        ("experiment_id", 1),
        ("total_live_forwards", 562),
        ("raw_npy_pair_count", 29),
        ("acl_logits_c_ready_score", 0),
        ("verdict_class", "null"),
    ]:
        changed = dict(value, **{key: bad})
        m.publish(path, changed)
        assert not m.replay(path)["passed"], key
    path.write_text("{}")
    assert not m.replay(path)["passed"]
    atomic_json(path, dict(value, task_id="altered_without_rehash"))
    assert m.replay(path)["error"] == "artifact_checksum_drift"
    changed = dict(value, task_clock_reference=dict(value["task_clock_reference"], sha256="wrong"))
    m.publish(path, changed)
    assert m.replay(path)["error"] == "source_or_code_drift"
    m.publish(path, value)
    data = m.read(value["token_traces_reference"])
    data["rows"][0]["answer_byte_offsets"][0][0] = 1
    atomic_json(Path(value["token_traces_reference"]["path"]), data)
    assert not m.replay(path)["passed"]
    value["token_traces_reference"] = m.ref(Path(value["token_traces_reference"]["path"]))
    m.publish(path, value)
    assert m.replay(path)["error"] == "sidecar_drift"
    runtime["token_traces"] = data["rows"]
    atomic_json(Path(value["runtime_reference"]["path"]), runtime)
    value["runtime_reference"] = m.ref(Path(value["runtime_reference"]["path"]))
    m.publish(path, value)
    assert m.replay(path)["error"] == "trace_drift"
    data["rows"][0]["answer_byte_offsets"][0][0] = 0
    atomic_json(Path(value["token_traces_reference"]["path"]), data)
    value["token_traces_reference"] = m.ref(Path(value["token_traces_reference"]["path"]))
    manifest = m.read(value["raw_npy_manifest_reference"])
    pair = manifest["rows"][0]
    npy = Path(pair["conditional"]["path"])
    np.save(npy, m.read(pair["conditional"]).astype(np.float64), allow_pickle=False)
    pair["conditional"] = m.ref(npy)
    runtime["raw_pairs"] = manifest["rows"]
    for key, payload in [("runtime_reference", runtime), ("raw_npy_manifest_reference", manifest)]:
        atomic_json(Path(value[key]["path"]), payload)
        value[key] = m.ref(Path(value[key]["path"]))
    m.publish(path, value)
    assert m.replay(path)["error"] == "raw_feature_drift"


def test_qualification_and_health(tmp_path, monkeypatch):
    """REQ-ACL-9985-4: owned scope and bounded health are separate receipts."""
    calls = []

    def command(name, argv, raw, timeout):
        calls.append((name, argv, timeout))
        raw.mkdir(parents=True, exist_ok=True)
        out = raw / (name + ".out")
        out.write_text("FAILED old_test\nERROR historical\nE old error\n")
        return dict(
            name=name,
            argv=argv,
            passed=False,
            timed_out=True,
            stdout_reference=m.ref(out),
            stderr_reference=m.ref(out),
        )

    monkeypatch.setattr(m, "command", command)
    monkeypatch.setattr(m, "code_importers", lambda *a: ["tests/python/consumer.py"])
    monkeypatch.setattr(
        m,
        "Coverage",
        lambda **kw: SimpleNamespace(
            load=lambda: None, analysis2=lambda p: (p, [1, 2], [], [], "")
        ),
    )
    gate, coverage = m.qualify(tmp_path / "checks")
    assert coverage["percent_covered"] == 100.0
    assert "tests/python/consumer.py" in gate[0]["tests"]
    health = m.health_run(tmp_path / "health")
    assert not health["affects_gate"]
    assert health["timeouts"] == ["repository_health"]
    assert len(health["failure_details"]) == 6
    assert calls[-1][2] <= 600
    assert calls[-1][1][1:] == ["tests/python", "-q"]


def test_main_and_cli(tmp_path, work, runtime, monkeypatch):
    """REQ-ACL-9985-5: publish after owned checks, then independent health."""
    monkeypatch.setattr(
        m, "qualify", lambda raw: (checks()[:7], dict(percent_covered=100.0, excluded=0))
    )
    monkeypatch.setattr(m, "source", lambda root: work)
    monkeypatch.setattr(m, "collect", lambda *args: runtime)
    monkeypatch.setattr(m, "health_run", lambda raw: {"ran": ["health"], "affects_gate": False})
    malformed = False
    monkeypatch.setenv("CUDA_TEST_REMOVE", "1")

    def cmd(name, argv, raw, timeout):
        raw.mkdir(parents=True, exist_ok=True)
        p = raw / (name + ".json")
        atomic_json(
            p, {} if malformed else dict(reports=[dict(loaded=True, max_severity=-1, flags=[])])
        )
        return dict(name=name, passed=True, timed_out=False, exit_code=0, stdout_reference=m.ref(p))

    monkeypatch.setattr(m, "command", cmd)
    output = tmp_path / "result.json"
    args = ["--raw", str(tmp_path / "run"), "--output", str(output)]
    assert m.main(args) == 0
    value = json.loads(output.read_bytes())
    assert value["acl_logits_c_ready_score"] == 1
    assert m.main(["--verify", str(output)]) == 0
    malformed = True
    monkeypatch.setattr(m, "source", lambda root: (_ for _ in ()).throw(OSError("upstream absent")))
    assert m.main(["--raw", str(tmp_path / "blocked"), "--output", str(output)]) == 0
    assert json.loads(output.read_bytes())["verdict_class"] == "blocked"
    monkeypatch.setattr(m, "main", lambda **kwargs: 0)
    with pytest.raises(SystemExit) as code:
        runpy.run_path(str(m.ROOT / m.CLI), run_name="__main__")
    assert code.value.code == 0


def test_heartbeat(monkeypatch, capsys):
    """REQ-ACL-9985-5: heartbeat remains active during native work."""
    states = iter([False, True])
    m.heartbeat(SimpleNamespace(wait=lambda seconds: next(states)))
    assert "heartbeat" in capsys.readouterr().out
