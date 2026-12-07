"""REQ-REPORT-9917-AUTH/COLLECT/FEATURES/GATES/PUBLISH: CPU evidence controls."""

from copy import deepcopy
import json
import os
from pathlib import Path
import runpy
import sys
from types import SimpleNamespace

import numpy as np
import pytest

from carnot.reporting import tool_logits_b_9917 as c


def fixture(tmp_path, monkeypatch):
    def compact(path, value):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(value))

    monkeypatch.setattr(c, "atomic_json", compact)
    root = tmp_path / "root"
    root.mkdir()
    model = root / "model.gguf"
    model.write_bytes(b"fixture weights")
    lib = root / "native.so"
    lib.write_bytes(b"fixture native")
    rows = [
        dict(
            item_id=f"lettucedetect-tool-output:train:{i}",
            source_row_id=str(i),
            instance_id=f"instance-{i}",
            source_split="train",
            question="q",
            stream_order=i,
            stream_block=i // 30,
            selection_order=i,
            context=f"q{i}",
            context_sha256=str(i),
            answer="ab",
            answer_length_tertile=("short", "medium", "long")[i % 3],
            static_role="TRAIN360" if i < 360 else "CAL240",
            shard="B",
            tokens_cond=[0, 1, 2, 3],
            tokens_uncond=[1, 2, 3],
            total_tokens_cond=4,
            total_tokens_uncond=3,
            answer_start=2,
            answer_end=4,
            answer_start_uncond=1,
            answer_end_uncond=3,
            answer_token_count=2,
        )
        for i in range(300, 600)
    ]
    config = dict(
        cuda_device_index=1,
        env_vars=dict(c.d.ENV),
        pad_length=512,
        execution_mode="single_pass",
        reset_method="memory_clear",
        generated_tokens=0,
        rung_id="gpu1_fa_fp32_nographs_nb512",
        llama_kwargs=dict(
            model_path=str(model), flash_attn=True, n_batch=512, n_ubatch=512, n_gpu_layers=-1
        ),
    )
    public = [
        dict(
            rows[i % 300],
            item_id=f"lettucedetect-tool-output:train:{i}",
            context_sha256=str(i),
            instance_id=f"instance-{i}",
            selection_order=i,
            source_row_id=str(i),
            static_role="TRAIN360" if i < 360 else ("CAL240" if i < 600 else "TEST300"),
            shard="A" if i < 300 else ("B" if i < 600 else "C"),
        )
        for i in range(900)
    ]
    c.atomic_json(root / "shard.json", dict(rows=public))
    runtime = dict(
        pad512_runtime_ready_score=1,
        dual_pass_isolation_ready_score=1,
        qualified_runtime_config_pad512=config,
        selected_rung_id=config["rung_id"],
        gpu_telemetry=dict(samples=[dict(index=1, uuid="gpu1")]),
        work=dict(
            pad_token_id=0, model=dict(sha256=c.sha256_file(model)), native_libraries=[c.ref(lib)]
        ),
    )
    authority = dict(
        tool_cohort_authority_ready_score=1,
        public_roster_contains_no_labels_or_taxonomy=True,
        public_roster_reference=c.ref(root / "shard.json"),
        evaluator_labels_reference=dict(path="/never/evaluator_labels.json"),
    )
    values = [runtime, dict(v826_runtime_retained_score=1), authority, dict(retro=True)]
    pins = {}
    for name, value in zip(c.PINS, values, strict=True):
        path = root / name
        c.atomic_json(path, value)
        pins[name] = c.sha256_file(path)
    monkeypatch.setattr(c, "PINS", pins)
    monkeypatch.setattr(c, "SHARD_PIN", c.sha256_file(root / "shard.json"))
    monkeypatch.setattr(c, "MODEL_HASH", c.sha256_file(model))
    monkeypatch.setattr(
        c,
        "gpu_sample",
        lambda phase: dict(
            index=1,
            uuid="gpu1",
            used_mb=4,
            utilization_gpu_percent=50,
            status="observed",
            utilization_status="observed",
            phase=phase,
            monitor_available=True,
        ),
    )
    for key in list(os.environ):
        if key.startswith(("CUDA_", "GGML_CUDA_")) or key == "CUBLAS_WORKSPACE_CONFIG":
            monkeypatch.delenv(key)
    for key, value in c.d.ENV.items():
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
            if text == b"\n":
                return [0]
            conditional = text.startswith(b"Context:")
            return ([0, 1] if conditional else [1]) + ([2, 3] if text.endswith(b"ab") else [])

        def detokenize(self, tokens, **kwargs):
            return b"".join({2: b"a", 3: b"b"}[t] for t in tokens)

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
    c.reset_phases()
    return root, rows, lease, obj


def checks():
    return [dict(name=name, passed=True) for name in c.REQUIRED]


def test_authentication_and_token_boundaries(tmp_path, monkeypatch):
    """SCENARIO-REPORT-9917-AUTH: only authenticated, sealed public text is followed."""
    root, rows, _, obj = fixture(tmp_path, monkeypatch)
    work = c.source(root)
    assert len(work["roster"]) == 300
    assert c.prepare(obj, rows[0], work["protocol"]) == [2, 3]
    assert c.prepare(obj, rows[1], work["protocol"]) == [2, 3]
    with pytest.raises(ValueError, match="label"):
        c.read(dict(path=str(root / "evaluator_labels.json"), sha256="unused"))
    for mutation in [
        lambda r: r.pop(),
        lambda r: r[0].update(label=1),
        lambda r: r[0].update(selection_order=2),
        lambda r: r[1].update(item_id=r[0]["item_id"]),
        lambda r: r[1].update(context_sha256=r[0]["context_sha256"]),
        lambda r: r[0].update(tokens_uncond=[1, 3, 2, 0]),
        lambda r: r[0].update(context=""),
    ]:
        bad = deepcopy(rows)
        mutation(bad)
        with pytest.raises(ValueError):
            c.validate_roster(bad)
    bad = deepcopy(rows[0])
    bad["answer_end"] = 3
    with pytest.raises(ValueError, match="alignment"):
        c.prepare(obj, bad, work["protocol"])
    for name, key in [
        (list(c.PINS)[1], "v826_runtime_retained_score"),
        (list(c.PINS)[2], "tool_cohort_authority_ready_score"),
    ]:
        path = root / name
        value = json.loads(path.read_bytes())
        value[key] = 0
        c.atomic_json(path, value)
        monkeypatch.setitem(c.PINS, name, c.sha256_file(path))
        with pytest.raises(ValueError, match="authority"):
            c.source(root)
        value[key] = 1
        c.atomic_json(path, value)
        monkeypatch.setitem(c.PINS, name, c.sha256_file(path))
    monkeypatch.setattr(c, "SHARD_PIN", "bad")
    with pytest.raises(ValueError, match="shard"):
        c.source(root)


def test_public_roster_identity_rejected(tmp_path, monkeypatch):
    """REQ-REPORT-9917-AUTH: authenticate the full public projection before slicing."""
    root, _, _, _ = fixture(tmp_path, monkeypatch)
    path = root / "shard.json"
    value = json.loads(path.read_bytes())
    value["rows"].pop()
    c.atomic_json(path, value)
    authority_path = root / list(c.PINS)[2]
    authority = json.loads(authority_path.read_bytes())
    authority["public_roster_reference"] = c.ref(path)
    c.atomic_json(authority_path, authority)
    monkeypatch.setitem(c.PINS, list(c.PINS)[2], c.sha256_file(authority_path))
    monkeypatch.setattr(c, "SHARD_PIN", c.sha256_file(path))
    with pytest.raises(ValueError, match="public_roster_identity"):
        c.source(root)


def test_runtime_pins_and_protocol(tmp_path, monkeypatch):
    """REQ-REPORT-9917-AUTH: valid hashes cannot hide changed runtime semantics."""
    root, _, _, _ = fixture(tmp_path, monkeypatch)
    for index, mutate in [
        (0, lambda v: v["qualified_runtime_config_pad512"].update(pad_length=511)),
        (2, lambda v: v.update(public_roster_contains_no_labels_or_taxonomy=False)),
    ]:
        name = list(c.PINS)[index]
        path = root / name
        original = json.loads(path.read_bytes())
        value = deepcopy(original)
        mutate(value)
        c.atomic_json(path, value)
        monkeypatch.setitem(c.PINS, name, c.sha256_file(path))
        with pytest.raises(ValueError):
            c.source(root)
        c.atomic_json(path, original)
        monkeypatch.setitem(c.PINS, name, c.sha256_file(path))
    (root / "native.so").write_bytes(b"tampered")
    with pytest.raises(ValueError, match="hash"):
        c.source(root)


def test_token_formulas():
    """SCENARIO-REPORT-9917-FEATURES: compare independent full-vocabulary reductions."""
    z = np.array([[1, 2, -3, 0], [3, -1, 0, 2], [2, 0, 4, -1]], dtype=np.float32)
    u, ids = z[::-1].copy(), [0, 3, 2]
    result = c.features(np.vstack([z, z[-1]]), np.vstack([u, u[-1]]), ids)
    lse = np.log(np.exp(z.astype(float)).sum(axis=1))
    ulse = np.log(np.exp(u.astype(float)).sum(axis=1))
    energy = -z[np.arange(3), ids].astype(float)
    nll = lse + energy
    unll = ulse - u[np.arange(3), ids]
    p = np.exp(z.astype(float) - lse[:, None])
    conditional = result["token_potentials"]["conditional"]
    np.testing.assert_allclose(conditional["M_t"], -lse)
    np.testing.assert_allclose(conditional["E_tok_t"], energy)
    np.testing.assert_allclose(conditional["D_t"], np.r_[lse[1:], lse[-1]] + energy)
    np.testing.assert_allclose(conditional["entropy_t"], -(p * np.log(p)).sum(axis=1))
    np.testing.assert_allclose(result["token_potentials"]["ctx"]["nll_t"], nll - unll)
    np.testing.assert_allclose(result["delta_prm"]["gain_t"], unll - nll)
    assert result["delta_prm"]["step_gain"] == pytest.approx((unll - nll).mean())
    x = np.linspace(0.0, 1.0, 3)
    confidence = np.exp(-nll)
    expected_slope = ((x - x.mean()) * (confidence - confidence.mean())).sum() / (
        (x - x.mean()) ** 2
    ).sum()
    assert result["pacr"]["conditional_slope"] == pytest.approx(expected_slope)
    assert result["concor"]["grounding_margin"] == pytest.approx((unll - nll).mean())
    assert result["tail_span"]["start"] == 2
    assert result["tail_span"]["token_count"] == 1
    np.testing.assert_allclose(result["tail_span"]["conditional"]["nll_t"], nll[-1:])
    assert c.features(z[:2], u[:2], ids[:1])["pacr"]["conditional_slope"] == 0.0
    with pytest.raises(ValueError):
        c.features(z, u[:1], ids)


def test_collection_publication_and_replay(tmp_path, monkeypatch):
    """SCENARIO-REPORT-9917-COLLECT/PUBLISH: replay every archived pair and reject tampering."""
    root, _, lease, obj = fixture(tmp_path, monkeypatch)
    work = c.source(root)
    raw = tmp_path / "raw"
    runtime = c.collect(work, raw)
    assert runtime["error"] is None and obj.closed and lease.released
    assert len(runtime["rows"]) == 300 and len(runtime["raw_pairs"]) == 30
    assert len(runtime["spot_checks"]) == 30
    assert runtime["current_work_receipt"]["invocation_counts"]["forward_calls_completed"] == 600
    coverage = dict(percent_covered=100.0, excluded=0)
    assert c.ready(work, runtime, checks(), coverage) == 1
    assert c.ready(work, runtime, [], coverage) == 0
    assert c.ready(work, runtime, checks(), dict(percent_covered=99.0, excluded=0)) == 0
    c.phase("write")
    value = c.build(work, runtime, checks(), coverage, dict(affects_gate=False), raw, "20261207")
    path = tmp_path / "artifact.json"
    c.publish(path, value)
    assert value["milestone"] == "2026.12.837"
    assert value["task_id"] == "exp9917-tool-logits-b"
    assert type(value["experiment_id"]) is int and value["experiment_id"] == 9917
    assert value["target_model"]["inference_invoked"] is True
    assert value["target_model"]["inference_weights_loaded"] is True
    assert value["random_seed"] == 9917
    assert value["shard_slice"] == "300:600"
    assert [r["selection_order"] for r in runtime["rows"]] == list(range(300, 600))
    assert [r["selection_order"] for r in runtime["raw_pairs"]] == list(range(300, 600, 10))
    assert value["forward_count"] == 600
    assert value["spot_check_forward_count"] == 0
    assert value["gate_policy"] == "current_milestone_only_v1"
    assert value["token_trace_sidecar_reference"] == value["token_traces_reference"]
    assert value["feature_sidecar_reference"] == value["shard_features_reference"]
    assert value["task_started_at"] <= value["task_ended_at"]
    assert value["live_forward_count"] == 600
    assert value["token_trace_item_count"] == 300
    assert value["raw_pair_count"] == 30
    traces = c.read(value["token_traces_reference"])["rows"]
    assert traces[0]["answer_token_ids"] == [2, 3]
    assert traces[0]["answer_byte_offsets"] == [[0, 1], [1, 2]]
    assert set(traces[0]) >= {
        "delta_E_tok_ctx_t",
        "delta_M_ctx_t",
        "delta_D_ctx_t",
        "nll_cond_t",
        "entropy_cond_t",
    }
    assert value["MODEL_SPECS"] == ["unsloth/Qwen3.8-27B-GGUF"]
    assert value["label_access_count"] == value["generated_tokens"] == 0
    assert c.main(["--verify", str(path)]) == 0
    original = deepcopy(value)
    for key, bad in [
        ("tool_logits_b_ready_score", 0),
        ("live_forward_count", 599),
        ("label_access_count", 1),
        ("item_count", 199),
        ("raw_pair_count", 19),
        ("gpu_telemetry", {}),
        ("rows", []),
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
    side = Path(value["shard_features_reference"]["path"])
    saved = side.read_bytes()
    side.write_text("{}")
    assert not c.replay(path)["passed"]
    side.write_bytes(saved)
    altered = deepcopy(original)
    c.atomic_json(side, dict(rows=[]))
    altered["shard_features_reference"] = c.ref(side)
    c.publish(path, altered)
    assert not c.replay(path)["passed"]
    side.write_bytes(saved)
    c.publish(path, original)
    lib = root / "native.so"
    lib.write_bytes(b"tampered")
    assert not c.replay(path)["passed"]
    lib.write_bytes(b"fixture native")
    runtime["rows"][0]["features"]["raw_energy"][0] += 1
    value = c.build(work, runtime, checks(), coverage, {}, raw, "20261207")
    c.publish(path, value)
    assert not c.replay(path)["passed"]
    for key, bad in [("delta_E_tok_ctx_t", [7, 8]), ("answer_byte_offsets", [[1, 2], [2, 3]])]:
        altered_runtime = deepcopy(runtime)
        altered_runtime["token_traces"][0][key] = bad
        altered = c.build(work, altered_runtime, checks(), coverage, {}, raw, "20261207")
        c.publish(path, altered)
        assert not c.replay(path)["passed"]
    work["binding"] = "bad"
    value = c.build(work, runtime, checks(), coverage, {}, raw, "20261207")
    c.publish(path, value)
    assert not c.replay(path)["passed"]


def test_collection_failure_cleanup(tmp_path, monkeypatch):
    """REQ-REPORT-9917-COLLECT: keep attempted work and release the exclusive model."""
    root, _, lease, obj = fixture(tmp_path, monkeypatch)
    work = c.source(root)
    assert "deadline" in c.collect(work, tmp_path / "deadline", budget_s=0)["error"]
    assert lease.released and obj.closed
    work["device_uuid"] = "wrong"
    assert "device" in c.collect(work, tmp_path / "device")["error"]
    work["device_uuid"] = "gpu1"
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "0")
    assert "environment" in c.collect(work, tmp_path / "env")["error"]
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "1")
    obj.metadata = {"general.architecture": "wrong"}
    assert "architecture" in c.collect(work, tmp_path / "arch")["error"]
    obj.metadata = {"general.architecture": "qwen35"}
    original = c.read

    def changed(reference):
        result = original(reference)
        return result + 1 if reference["path"].endswith(".npy") else result

    monkeypatch.setattr(c, "read", changed)
    drift = c.collect(work, tmp_path / "drift")
    assert drift["spot_check_max_abs_logit_error"] == 1.0
    assert not c.ready(work, drift, checks(), dict(percent_covered=100.0, excluded=0))


def test_qualification_health_and_cli(tmp_path, monkeypatch):
    """SCENARIO-REPORT-9917-GATES: actual coverage API and isolated orchestration."""
    root, _, _, _ = fixture(tmp_path, monkeypatch)
    out = tmp_path / "output"
    out.write_text("FAILED local::case\nERROR local issue\n")
    calls = []

    def command(name, argv, raw, timeout):
        calls.append((name, argv))
        if name == "adversarial":
            c.atomic_json(out, dict(reports=[dict(loaded=True, max_severity=0, flags=[])]))
        return dict(
            name=name,
            argv=argv,
            passed=True,
            timed_out=False,
            wall_time_s=0.1,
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
    assert all(r["passed"] for r in gate) and cov["percent_covered"] == 100.0
    assert c.health_run(tmp_path / "health")["affects_gate"] is False
    monkeypatch.setattr(
        c, "command", lambda *a, **kw: dict(command(*a, **kw), passed=False, timed_out=True)
    )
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
        c.main(["--date", "20261207", "--raw", str(tmp_path / "main"), "--output", str(path)]) == 0
    )
    published = json.loads(path.read_bytes())
    assert published["tool_logits_b_ready_score"] == 1
    assert set(published["phase_timings_s"]) == set(c.PHASE_NAMES)
    intervals = published["phase_intervals_s"]
    previous = 0.0
    for interval in intervals.values():
        assert interval["start"] == previous
        assert interval["end"] >= interval["start"]
        previous = interval["end"]
    for name in ["cold_replay", "adversarial", "row_lint"]:
        assert sum(n == name for n, _ in calls) == 2
    with pytest.raises(SystemExit):
        c.main(["--date", "20261204"])
    monkeypatch.setattr(c, "main", lambda: 0)
    cli = Path(__file__).resolve().parents[2] / c.CLI
    runpy.run_path(str(cli), run_name="imported_cli")
    with pytest.raises(SystemExit) as done:
        runpy.run_path(str(cli), run_name="__main__")
    assert done.value.code == 0


def test_metadata_and_telemetry(tmp_path, monkeypatch):
    """REQ-REPORT-9917-PROVENANCE: measurements carry current process ownership."""
    monkeypatch.setattr(c.subprocess, "check_output", lambda *a, **k: "gpu1,4,24000,50,35,51")
    sample = c.gpu_sample("forward_pass")
    assert sample["experiment_id"] == 9917 and sample["phase"] == "forward_pass"
    assert sample["index"] == 1 and sample["status"] == "observed"
    assert sample["utilization_gpu_pct"] == 50 and sample["temperature_c"] == 51
    assert sample["runner_selection"] == "single_gpu_leased_gpu1"
    monkeypatch.setattr(c.subprocess, "check_output", lambda *a, **k: "unavailable")
    assert c.gpu_sample("model_setup")["status"] == "unavailable"
    c.reset_phases()
    for phase in c.PHASE_NAMES:
        c.phase(phase)
    assert c.metadata()["concurrent_model_count"] == 1


def test_unexcluded_coverage_and_importers(tmp_path, monkeypatch):
    """REQ-REPORT-9917-GATES: missing statements or checks cannot imply readiness."""
    out = tmp_path / "out"
    out.write_text("")
    monkeypatch.setattr(c, "command", lambda name, *a: dict(name=name, passed=True))
    monkeypatch.setattr(c, "code_importers", lambda *a: ["tests/python/test_consumer.py"])

    class Coverage:
        def __init__(self, **kwargs):
            pass

        def load(self):
            pass

        def analysis2(self, path):
            return path, [1, 2], [1], [2], ""

    monkeypatch.setattr(c, "Coverage", Coverage)
    gate, cov = c.qualify(tmp_path / "checks")
    assert cov["percent_covered"] == 50 and cov["excluded"] == 2
    assert not gate[-1]["passed"]


def test_identity_tamper_and_symlink(tmp_path, monkeypatch):
    """REQ-REPORT-9917-PUBLISH: reject rehashed identity drift and hidden vault paths."""
    root, _, _, _ = fixture(tmp_path, monkeypatch)
    work = c.source(root)
    runtime = c.collect(work, tmp_path / "runtime")
    raw = tmp_path / "sidecars"
    raw.mkdir()
    value = c.build(
        work, runtime, checks(), dict(percent_covered=100.0, excluded=0), {}, raw, "20261207"
    )
    for key, bad in [
        ("milestone", "2026.12.833"),
        ("task_id", "exp9865-prmbench-logits-b"),
        ("experiment_id", 9865),
    ]:
        altered = deepcopy(value)
        altered[key] = bad
        c.publish(tmp_path / "bad.json", altered)
        assert not c.replay(tmp_path / "bad.json")["passed"]
    hidden = root / "evaluator_labels.json"
    hidden.write_text("never read")
    link = root / "innocent.json"
    link.symlink_to(hidden)
    with pytest.raises(ValueError, match="label"):
        c.read(dict(path=str(link), sha256="unused"))


def test_utf8_offsets_and_localization(monkeypatch):
    """REQ-REPORT-9917-FEATURES: byte spans survive tokens splitting UTF-8 code points."""
    model = SimpleNamespace(detokenize=lambda ids: {0: b"A", 1: b"\xc3", 2: b"\xa9"}[ids[0]])
    assert c.token_offsets(model, [0, 1, 2], "Aé") == [[0, 1], [1, 2], [2, 3]]
    for ids, text in [([0], "B"), ([0], "AA")]:
        with pytest.raises(ValueError, match="byte_alignment"):
            c.token_offsets(model, ids, text)
    with pytest.raises(ValueError, match="byte_alignment"):
        c.token_offsets(SimpleNamespace(detokenize=lambda ids: b""), [0], "")
    z = np.array([[1, 2], [3, 1]], dtype=np.float32)
    u = np.array([[0, 3], [4, 0]], dtype=np.float32)
    f = c.features(np.vstack([z, z[-1]]), np.vstack([u, u[-1]]), [0, 1])
    trace = c.token_trace(dict(item_id="x", selection_order=0), [0, 1], [[0, 1], [1, 2]], f)
    np.testing.assert_allclose(trace["delta_E_tok_ctx_t"], [-1, -1])
    np.testing.assert_allclose(
        trace["delta_M_ctx_t"], -np.log(np.exp(z).sum(1)) + np.log(np.exp(u).sum(1)), rtol=1e-6
    )
    assert trace["nll_cond_t"] == f["token_potentials"]["conditional"]["nll_t"]
    assert trace["entropy_cond_t"] == f["token_potentials"]["conditional"]["entropy_t"]


def test_five_signals_terminal_spill_and_monitor(tmp_path, monkeypatch):
    """REQ-REPORT-9917-FEATURES/PROVENANCE: terminal spill uses measured next logits."""
    z = np.array([[1, 2, -3], [3, -1, 0], [2, 0, 4]], dtype=np.float32)
    u = np.array([[0, 3, 1], [2, 1, -2], [-1, 1, 2]], dtype=np.float32)
    ids = [0, 2]
    f = c.features(z, u, ids)
    trace = c.token_trace(dict(item_id="x", selection_order=0), ids, [[0, 1], [1, 3]], f)
    lse = np.log(np.exp(z.astype(np.float64)).sum(1))
    ulse = np.log(np.exp(u.astype(np.float64)).sum(1))
    expected = -z[np.arange(2), ids] + lse[1:] + u[np.arange(2), ids] - ulse[1:]
    np.testing.assert_allclose(trace["delta_D_ctx_t"], expected)
    assert trace["start_byte"] == [0, 1] and trace["end_byte"] == [1, 3]
    assert trace["trace_dtype"] == "float64"
    for key in [
        "delta_E_tok_ctx_t",
        "delta_M_ctx_t",
        "delta_D_ctx_t",
        "nll_cond_t",
        "entropy_cond_t",
    ]:
        assert len(trace[key]) == len(ids) and np.isfinite(trace[key]).all()
    monkeypatch.setattr(c.subprocess, "check_output", lambda *a, **k: "gpu1,4,24000,50,35,51")
    assert c.gpu_sample("inference")["monitor_available"] is True
    monkeypatch.setattr(c.subprocess, "check_output", lambda *a, **k: "unavailable")
    sample = c.gpu_sample("inference")
    assert sample["monitor_available"] is False and sample["reason"]
