"""REQ-REPORT-9956-AUTH/COLLECT/FEATURES/ARCHIVE/OPS/GATES/PUBLISH: owned controls."""

from copy import deepcopy
import json
import os
from pathlib import Path
import runpy
import sys
from types import SimpleNamespace

import numpy as np
import pytest

from carnot.reporting import mmlupro_logits_c_9956 as c


def fixture(tmp_path, monkeypatch):
    """SCENARIO-REPORT-9956-COLLECT: small logits exercise the complete 300-item path."""

    def compact(path, value):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(value))

    monkeypatch.setattr(c, "atomic_json", compact)
    root = tmp_path / "root"
    root.mkdir()
    model_path = root / "model.gguf"
    model_path.write_bytes(b"weights")
    lib = root / "libggml-test.so"
    lib.write_bytes(b"native")
    public = [
        dict(
            item_id=f"mmlupro:{i}",
            question_id=i,
            shard_id="C" if i >= 600 else "A",
            role="TEST300" if i >= 600 else "TRAIN360",
            domain="test",
            src_family="test",
            question_char_len=2,
            answer_char_len=2,
            answer_text="ab",
            answer_token_span=dict(conditional=[2, 4], unconditional=[1, 3]),
            token_counts=dict(answer=2, conditional=4, unconditional=3),
            conditional_prompt=f"Evidence:\ne{i}\n\nClaim:\nab",
            unconditional_prompt="Claim:\nab",
        )
        for i in range(900)
    ]
    rows = c.normalize(public)[600:900]
    cfg = dict(env_vars=dict(c.d.ENV), llama_kwargs=dict(model_path=str(model_path), n_ctx=2048))
    runtime = dict(
        qualified_runtime_config_pad512=cfg,
        pad512_runtime_ready_score=1,
        dual_pass_isolation_ready_score=1,
        selected_rung_id="gpu1_fa_fp32_nographs_nb512",
        work=dict(
            model=dict(sha256=c.sha256_file(model_path)),
            native_libraries=[c.ref(lib)],
            pad_token_id=0,
        ),
        gpu_telemetry=dict(samples=[dict(index=1, uuid="gpu1")]),
    )
    c.atomic_json(root / "shard.json", dict(rows=public))
    authority = dict(
        mmlupro_cohort_authority_ready_score=1,
        public_roster_contains_no_labels=True,
        public_roster_reference=c.ref(root / "shard.json"),
    )
    pins = {}
    for name, value in zip(c.PINS, [runtime, authority], strict=True):
        c.atomic_json(root / name, value)
        pins[name] = c.sha256_file(root / name)
    monkeypatch.setattr(c, "PINS", pins)
    monkeypatch.setattr(c, "MODEL_HASH", c.sha256_file(model_path))
    monkeypatch.setattr(c, "SHARD_PIN", c.sha256_file(root / "shard.json"))
    monkeypatch.setattr(c, "CONFIG_PIN", c.canonical_hash(cfg))
    monkeypatch.setattr(c, "ROW_FIELDS", set(rows[0]))
    monkeypatch.setattr(
        c,
        "gpu_sample",
        lambda name: dict(
            phase=name,
            uuid="gpu1",
            used_mb=4,
            monitor_available=True,
            status="observed",
            task_id=c.TASK,
            experiment_id=9956,
        ),
    )
    for key in list(os.environ):
        if key.startswith(("CUDA_", "GGML_CUDA_")) or key == "CUBLAS_WORKSPACE_CONFIG":
            monkeypatch.delenv(key)
    for key, value in c.d.ENV.items():
        monkeypatch.setenv(key, value)

    class Model:
        metadata = {"general.architecture": "qwen35"}
        closed = False

        def tokenize(self, text, **kwargs):
            return ([0, 1] if text.startswith(b"Evidence:") else [1]) + (
                [2, 3] if text.endswith(b"ab") else []
            )

        def detokenize(self, tokens):
            return b"".join({2: b"a", 3: b"b"}[t] for t in tokens)

        def token_eos(self):
            return 0

        def close(self):
            self.closed = True

    class Lease:
        document = dict(phase="preflight")

        def transition(self, phase, **kwargs):
            self.document = dict(phase=phase)

        def heartbeat(self):
            pass

        def release(self):
            return dict(released=True)

        def close(self):
            pass

    obj, lease, calls = Model(), Lease(), []
    monkeypatch.setattr(c, "GpuLease", SimpleNamespace(acquire=lambda **kwargs: lease))
    monkeypatch.setitem(
        sys.modules,
        "llama_cpp",
        SimpleNamespace(Llama=lambda **kwargs: obj, llama_supports_gpu_offload=lambda: True),
    )

    def forward(*args):
        calls.append(args[1])
        return np.array([[i, 1, 2, 3] for i in args[1]], dtype=np.float32)

    monkeypatch.setattr(c, "forward", forward)
    z = np.array([[1, 1, 2, 3], [2, 1, 2, 3], [3, 1, 2, 3]], np.float32)
    values = c.features(z, z, [2, 3])
    diagnostic_rows = [
        dict(
            item_id=r["item_id"],
            selection_order=r["selection_order"],
            token_ids=[2, 3],
            features=deepcopy(values),
        )
        for r in rows
    ]
    diagnostic_traces = [c.trace(r, [2, 3], [[0, 1], [1, 2]], values) for r in rows]
    c.atomic_json(root / "diagnostic-features.json", dict(rows=diagnostic_rows))
    c.atomic_json(root / "diagnostic-traces.json", dict(rows=diagnostic_traces))
    diagnostic = dict(
        experiment_id=9944,
        milestone="2026.12.839",
        shard_features_reference=c.ref(root / "diagnostic-features.json"),
        token_traces_reference=c.ref(root / "diagnostic-traces.json"),
    )
    c.atomic_json(root / c.DIAGNOSTIC_PATH, diagnostic)
    monkeypatch.setattr(c, "DIAGNOSTIC_PIN", c.sha256_file(root / c.DIAGNOSTIC_PATH))
    return root, rows, obj, calls


def checks():
    return [dict(name=name, passed=True) for name in c.REQUIRED]


def test_authentication(tmp_path, monkeypatch):
    """SCENARIO-REPORT-9956-AUTH: public authority pins never authorize label reads."""
    root, rows, model, _ = fixture(tmp_path, monkeypatch)
    work = c.source(root)
    assert c.prepare(model, rows[0]) == [2, 3]
    with pytest.raises(ValueError, match="label"):
        c.read(dict(path=str(root / "evaluator_labels.json"), sha256="unused"))
    secret = root / "evaluator_labels.json"
    secret.write_bytes(b"unopened")
    link = root / "public.json"
    link.symlink_to(secret)
    with pytest.raises(ValueError, match="label"):
        c.read(dict(path=str(link), sha256="unused"))
    for mutate in [
        lambda r: r.pop(),
        lambda r: r[1].update(item_id=r[0]["item_id"]),
        lambda r: r[0].update(label=1),
        lambda r: r[0].update(answer_start=0),
    ]:
        altered = deepcopy(rows)
        mutate(altered)
        with pytest.raises(ValueError):
            c.validate_roster(altered)
    model.tokenize = lambda *args, **kwargs: []
    with pytest.raises(ValueError, match="alignment"):
        c.prepare(model, rows[0])
    monkeypatch.setattr(c, "CONFIG_PIN", "bad")
    with pytest.raises(ValueError):
        c.source(root)
    assert work["roster"] == rows
    assert work["config"]["llama_kwargs"]["n_ctx"] == 512
    assert work["runtime_overrides"] == {"n_ctx": {"retained": 2048, "requested": 512}}


def test_features():
    """SCENARIO-REPORT-9956-FEATURES: terminal same-pass rows establish seven traces."""
    z = np.array([[1, 2, 3, 4], [4, 2, 1, 3], [0, 1, 2, 3]], np.float32)
    u = z + np.array([[1], [-2], [3]], np.float32)
    f = c.features(z, u, [2, 3])
    assert len(f["localized_contrastive_energy"]) == 16
    assert len(f["localized_energy_summary_11"]) == 11
    assert f["energy_donor"] == f["localized_contrastive_energy"]
    assert f["legacy_raw_energy"] == f["raw_energy"]
    x = z.astype(np.float64)
    expected = -np.log(np.exp(x[:-1]).sum(axis=1))
    assert np.allclose(f["diagnostics"]["conditional"]["free_energy_t"], expected)
    assert f["diagnostics"]["conditional"]["top1_top2_margin_t"] == [1.0, 1.0]
    assert f["diagnostics"]["conditional"]["penultimate_logit_free_energy"] == expected[-1]
    assert np.allclose(
        f["token_potentials"]["conditional"]["D_t"],
        -x[:-1][np.arange(2), [2, 3]] + np.log(np.exp(x[1:]).sum(axis=1)),
    )
    row = dict(item_id="x", selection_order=0)
    t = c.trace(row, [2, 3], [[0, 1], [1, 2]], f)
    assert np.allclose(t["delta_E_tok_ctx_t"], [1, -2])
    assert np.allclose(t["delta_M_ctx_t"], [1, -2])
    assert np.allclose(t["delta_D_ctx_t"], [3, -5])
    assert np.allclose(t["nll_cond_t"], t["nll_uncond_t"])
    assert np.allclose(t["entropy_cond_t"], t["entropy_uncond_t"])
    with pytest.raises(ValueError):
        c.features(z[:-1], u, [2, 3])


def test_collect_publish_replay(tmp_path, monkeypatch):
    """SCENARIO-REPORT-9956-PUBLISH: identity and semantic checks precede publication."""
    root, _, model, calls = fixture(tmp_path, monkeypatch)
    work = c.source(root)
    clock = c.Clock(tmp_path / "phases.jsonl")
    raw = tmp_path / "raw"
    runtime = c.collect(work, raw / "worker", clock)
    assert len(calls) == 602
    assert model.closed
    assert len(list((raw / "worker/checkpoints").glob("*.json"))) == 300
    assert len(list((raw / "worker").glob("*.npy"))) == 60
    assert runtime["spot_check_max_abs_logit_error"] == 0.0
    cov = dict(percent_covered=100.0, excluded=0)
    health = dict(
        ran=["pytest"], failed=["historical"], timeouts=["historical"], affects_gate=False
    )
    artifact = c.build(work, runtime, checks(), cov, health, raw, "20261208", clock)
    assert artifact["milestone"] == "2026.12.840"
    assert artifact["task_id"] == "exp9956-mmlupro-logits-c"
    assert type(artifact["experiment_id"]) is int
    assert artifact["experiment_id"] == 9956
    assert artifact["shard_id"] == "C"
    assert artifact["cross_run_vs_exp9944_max_abs_diff"] == 0.0
    assert [r["selection_order"] for r in artifact["rows"]] == list(range(600, 900))
    assert [r["selection_order"] for r in runtime["raw_pairs"]] == list(range(600, 900, 10))
    assert artifact["mmlupro_logits_c_ready_score"] == 1
    assert artifact["total_live_forwards"] == 600
    assert artifact["overall_live_forwards"] == 602
    assert artifact["health_run"]["affects_gate"] is False
    path = raw / "candidate.json"
    c.publish(path, artifact)
    assert c.replay(path)["passed"]
    for key, value in [
        ("milestone", "bad"),
        ("task_id", "bad"),
        ("experiment_id", "9956"),
        ("mmlupro_logits_c_ready_score", 0),
        ("item_count", 299),
        ("total_live_forwards", 602),
        ("label_access_count", 1),
        ("cross_run_vs_exp9944_max_abs_diff", 1),
    ]:
        bad = deepcopy(artifact)
        bad[key] = value
        c.publish(path, bad)
        assert not c.replay(path)["passed"], key
    c.publish(path, artifact)
    pair = runtime["raw_pairs"][0]
    Path(pair["conditional"]["path"]).write_bytes(b"tampered")
    assert not c.replay(path)["passed"]
    assert not c.replay(tmp_path / "absent")["passed"]
    assert c.ready(work, runtime, [], cov) == 0
    spans = clock.snapshot()
    assert all(a["end"] == b["start"] for a, b in zip(spans, spans[1:]))
    assert all(r["end"] >= r["start"] for r in spans)
    assert len((tmp_path / "phases.jsonl").read_text().splitlines()) > 1


@pytest.mark.parametrize("failure", ["deadline", "forward", "env", "load", "gpu", "identity"])
def test_cleanup_and_disqualification(tmp_path, monkeypatch, failure):
    """SCENARIO-REPORT-9956-FAILURE: measurement failures retain evidence and close leases."""
    root, _, model, _ = fixture(tmp_path, monkeypatch)
    work = c.source(root)
    if failure == "forward":
        monkeypatch.setattr(
            c, "forward", lambda *args: (_ for _ in ()).throw(RuntimeError("broken"))
        )
    if failure == "env":
        monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "0")
    if failure == "gpu":
        work["device_uuid"] = "other_gpu"
    if failure == "identity":
        model.metadata = {"general.architecture": "wrong"}
    if failure == "load":
        sys.modules["llama_cpp"].Llama = lambda **kwargs: (_ for _ in ()).throw(
            RuntimeError("load")
        )
    clock = c.Clock(tmp_path / "phases.jsonl")
    runtime = c.collect(
        work, tmp_path / "raw", clock, budget_s=0 if failure == "deadline" else 3300
    )
    assert runtime["error"]
    assert c.ready(work, runtime, checks(), dict(percent_covered=100.0, excluded=0)) == 0
    assert model.closed or failure in ("load", "env", "gpu")


def test_gpu_sample_and_source_hashes(tmp_path, monkeypatch):
    """SCENARIO-REPORT-9956-AUTH: telemetry absence and source drift remain explicit."""
    root, _, _, _ = fixture(tmp_path, monkeypatch)
    monkeypatch.undo()
    monkeypatch.setattr(c.subprocess, "check_output", lambda *args, **kwargs: "gpu,4,24000,0,15,30")
    sample = c.gpu_sample("before_load")
    assert sample["task_id"] == c.TASK and sample["monitor_available"]
    monkeypatch.setattr(
        c.subprocess,
        "check_output",
        lambda *args, **kwargs: (_ for _ in ()).throw(OSError("missing")),
    )
    assert c.gpu_sample("resident")["monitor_available"] is False
    p = tmp_path / "x.json"
    c.atomic_json(p, dict(x=1))
    assert c.read(c.ref(p)) == dict(x=1)
    with pytest.raises(ValueError):
        c.read(dict(path=str(p), sha256="bad"))


def test_main_and_cli(tmp_path, monkeypatch):
    """SCENARIO-REPORT-9956-PUBLISH: orchestration executes all gates before canonical output."""
    root, _, _, _ = fixture(tmp_path, monkeypatch)
    work = c.source(root)
    monkeypatch.setattr(c, "source", lambda root: work)
    monkeypatch.setattr(
        c, "qualify", lambda raw: (checks()[:7], dict(percent_covered=100.0, excluded=0))
    )
    monkeypatch.setattr(
        c, "command", lambda name, *args: dict(name=name, passed=True, max_severity=0)
    )
    monkeypatch.setattr(c, "verifier_check", lambda result: result)
    monkeypatch.setattr(
        c,
        "health_run",
        lambda raw: dict(
            ran=[], passed=[], failed=[], timeouts=[], wall_time_s=0, affects_gate=False
        ),
    )
    out = tmp_path / "deliverable.json"
    assert c.main(["--raw", str(tmp_path / "run"), "--output", str(out)]) == 0
    assert c.main(["--verify", str(out)]) == 0
    assert c.main(["--verify", str(tmp_path / "missing")]) == 1
    monkeypatch.setattr(c, "qualify", lambda raw: ([], {}))
    with pytest.raises(AssertionError, match="owned gates"):
        c.main(["--raw", str(tmp_path / "failed"), "--output", str(out)])
    monkeypatch.setattr(c, "main", lambda: 0)
    with pytest.raises(SystemExit) as exit_info:
        runpy.run_path(str(c.ROOT / c.CLI), run_name="__main__")
    assert exit_info.value.code == 0


def test_qualification_and_heartbeat(tmp_path, monkeypatch):
    """REQ-REPORT-9956-GATES/OPS: every command is required and coverage has no exclusions."""
    monkeypatch.setattr(c, "code_importers", lambda *args: ["tests/python/existing.py"])
    invoked = []

    def command(name, argv, raw, timeout):
        invoked.append((name, argv))
        return dict(name=name, passed=True)

    class Cov:
        def __init__(self, **kwargs):
            pass

        def load(self):
            pass

        def analysis2(self, path):
            return path, [1, 2], [], [], ""

    monkeypatch.setattr(c, "command", command)
    monkeypatch.setattr(c, "Coverage", Cov)
    checks_out, coverage = c.qualify(tmp_path)
    assert coverage["percent_covered"] == 100
    assert all(row["passed"] for row in checks_out)
    assert "tests/python/existing.py" in invoked[0][1]
    event = SimpleNamespace(wait=lambda seconds: next(answers))
    answers = iter([False, True])
    c.heartbeat(event)


def test_replay_semantic_tampering(tmp_path, monkeypatch):
    """REQ-REPORT-9956-ARCHIVE: rehashing altered sidecars cannot bless semantic drift."""
    root, _, _, _ = fixture(tmp_path, monkeypatch)
    work = c.source(root)
    clock = c.Clock(tmp_path / "phases.jsonl")
    raw = tmp_path / "run"
    runtime = c.collect(work, raw / "worker", clock)
    value = c.build(
        work, runtime, checks(), dict(percent_covered=100.0, excluded=0), {}, raw, "20261208", clock
    )
    path = raw / "candidate.json"

    c.publish(path, value)
    native = root / "libggml-test.so"
    native.write_bytes(b"changed")
    assert c.replay(path)["error"] == "source_or_code_drift"
    native.write_bytes(b"native")

    def attempt(name, mutation, artifact_key):
        original = json.loads((raw / (name + ".json")).read_bytes())
        changed = deepcopy(original)
        mutation(changed)
        c.atomic_json(raw / (name + ".json"), changed)
        altered = deepcopy(value)
        altered[artifact_key] = c.ref(raw / (name + ".json"))
        c.publish(path, altered)
        assert not c.replay(path)["passed"]
        c.atomic_json(raw / (name + ".json"), original)

    attempt("work", lambda v: v.update(binding="bad"), "work_reference")
    attempt("features", lambda v: v.update(rows=[]), "shard_features_reference")
    changed = deepcopy(runtime)
    changed["token_traces"][0]["claim_byte_offsets"][0] = [0, 0]
    for name, obj in [("runtime", changed), ("token-traces", dict(rows=changed["token_traces"]))]:
        c.atomic_json(raw / (name + ".json"), obj)
    altered = deepcopy(value)
    altered.update(
        runtime_reference=c.ref(raw / "runtime.json"),
        token_traces_reference=c.ref(raw / "token-traces.json"),
    )
    c.publish(path, altered)
    assert c.replay(path)["error"] == "trace_drift"
    c.atomic_json(raw / "runtime.json", runtime)
    c.atomic_json(
        raw / "token-traces.json",
        dict(rows=runtime["token_traces"], offset_basis="half-open UTF-8 claim bytes"),
    )
    # Rehashed float32 bytes and manifest still have to match measured features.
    pair = runtime["raw_pairs"][0]
    z = c.read(pair["conditional"])
    np.save(pair["conditional"]["path"], z + 1)
    manifest = dict(rows=deepcopy(runtime["raw_pairs"]))
    manifest["rows"][0]["conditional"] = c.ref(Path(pair["conditional"]["path"]))
    changed = deepcopy(runtime)
    changed["raw_pairs"] = manifest["rows"]
    c.atomic_json(raw / "raw-pairs.json", manifest)
    c.atomic_json(raw / "runtime.json", changed)
    altered = deepcopy(value)
    altered.update(
        raw_pairs_manifest_reference=c.ref(raw / "raw-pairs.json"),
        runtime_reference=c.ref(raw / "runtime.json"),
    )
    c.publish(path, altered)
    assert c.replay(path)["error"] == "raw_feature_drift"
    c.publish(path, value)
    data = json.loads(path.read_bytes())
    data["reproducibility_checksum"] = "bad"
    c.atomic_json(path, data)
    assert c.replay(path)["error"] == "artifact_checksum_drift"
    monkeypatch.setattr(c, "MODEL_HASH", "bad")
    with pytest.raises(ValueError, match="native"):
        c.source(root)


@pytest.mark.parametrize(
    "severity,code,flags,expected",
    [
        (-1, 0, [], True),
        (0, 1, [dict(severity="info")], True),
        (0, 0, [dict(severity="info")], True),
        (1, 1, [dict(severity="warning")], False),
        (2, 1, [dict(severity="critical")], False),
        (0, 1, [dict(severity="warning")], False),
        (0, 1, [dict()], False),
        (-1, 2, [], False),
    ],
)
def test_verifier_unified(tmp_path, severity, code, flags, expected):
    """REQ-REPORT-9956-GATES: accept clean and info-only; fail closed otherwise."""
    path = tmp_path / "verifier.json"
    path.write_text(
        json.dumps(dict(reports=[dict(loaded=True, max_severity=severity, flags=flags)]))
    )
    result = c.verifier_check(
        dict(stdout_reference=c.ref(path), exit_code=code, timed_out=False, passed=code == 0)
    )
    assert result["passed"] is expected
    assert not c.verifier_check(dict(stdout_reference=c.ref(path), exit_code=code, timed_out=True))[
        "passed"
    ]


@pytest.mark.parametrize(
    "report",
    [
        "invalid",
        {},
        {"reports": []},
        {"reports": [dict(loaded=False, max_severity=-1)]},
        {"reports": [dict(loaded=True)]},
        {"reports": [None]},
        {"reports": [dict(loaded=True, max_severity=0, flags=None)]},
        {"reports": [dict(loaded=True, max_severity="bad")]},
    ],
)
def test_verifier_malformed(tmp_path, report):
    """SCENARIO-REPORT-9956-GATES: absent or malformed evidence never passes."""
    path = tmp_path / "verifier.json"
    path.write_text(report if isinstance(report, str) else json.dumps(report))
    assert not c.verifier_check(dict(stdout_reference=c.ref(path), exit_code=0, timed_out=False))[
        "passed"
    ]
    assert not c.verifier_check({})["passed"]


def test_public_projection_and_answer_token_drift(tmp_path, monkeypatch):
    """REQ-REPORT-9956-AUTH: reject added public fields and divergent answer tokens."""
    root, rows, model, _ = fixture(tmp_path, monkeypatch)
    public = c.read(c.ref(root / "shard.json"))["rows"]
    with pytest.raises(ValueError, match="identity"):
        c.normalize(public[:-1])
    public[0]["label"] = 1
    with pytest.raises(ValueError, match="projection"):
        c.normalize(public)
    tokenize = model.tokenize

    def different(text, **kwargs):
        if text == b"Claim:\nab":
            return [1, 3, 2]
        return tokenize(text, **kwargs)

    model.tokenize = different
    with pytest.raises(ValueError, match="answer_alignment"):
        c.prepare(model, rows[0])


def test_diagnostic_parity(tmp_path, monkeypatch):
    """SCENARIO-REPORT-9956-PARITY: all measured features and token traces are compared."""
    root, rows, _, _ = fixture(tmp_path, monkeypatch)
    work = c.source(root)
    diagnostic_rows = c.read(work["diagnostic_features_reference"])["rows"]
    runtime = dict(
        rows=diagnostic_rows, token_traces=c.read(work["diagnostic_traces_reference"])["rows"]
    )
    assert c.cross_run(work, runtime) == 0.0
    changed = deepcopy(runtime)
    changed["rows"][0]["features"]["raw_energy"][0] += 5e-13
    assert 0 < c.cross_run(work, changed) <= 1e-12
    changed["rows"][0]["features"]["raw_energy"][0] += 1e-3
    assert c.cross_run(work, changed) > 1e-12
    changed["rows"][0]["item_id"] = "other"
    with pytest.raises(ValueError, match="diagnostic"):
        c.cross_run(work, changed)
    for left, right in [
        ({}, {"x": 1}),
        ([1], []),
        ("a", "b"),
        (float("nan"), 0),
        (float("inf"), 0),
    ]:
        with pytest.raises(ValueError, match="diagnostic"):
            c.max_abs_diff(left, right)
    p = root / c.DIAGNOSTIC_PATH
    value = c.read(c.ref(p))
    value["experiment_id"] = 9956
    c.atomic_json(p, value)
    monkeypatch.setattr(c, "DIAGNOSTIC_PIN", c.sha256_file(p))
    with pytest.raises(ValueError, match="diagnostic"):
        c.source(root)
