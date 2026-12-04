"""REQ-REPORT-9758-SERVICE-1, REQ-REPORT-9758-ADAPTATION-2,
REQ-REPORT-9758-PUBLICATION-3, REQ-REPORT-9758-HARDWARE-4.

Local fixtures distinguish exact repeatability, scientific agreement and durable
readback. They never assert measured wall-clock durations.
"""

from copy import deepcopy
import json
import os
from pathlib import Path
import runpy
import sys
import subprocess
from types import SimpleNamespace
from unittest.mock import MagicMock

import numpy as np
import pytest

from carnot.reporting import complete_cost_v824 as d
from carnot.reporting import complete_cost_worker_v824 as w
from carnot.reporting import complete_cost_runner_v824 as r


@pytest.fixture
def work():
    return dict(
        panel=[dict(unit_id="q__a", qid="q", sibling="a")],
        heads={"static": {"head": {}}},
        expected={"static": {"q__a/head": dict(probability=0.5, decision="escalate")}},
        eligible=dict(static=True, online=False),
        checks=[dict(passed=True)],
        sources=[],
        model=dict(model_path="fixture", sha256="fixture"),
        native_libraries=[],
        config=dict(env_vars={}, llama_kwargs={}, pad_length=256, cuda_device_index=1),
        execution_mode="single_pass",
        pad_token_id=0,
        live_deadline=1e30,
    )


def complete_rows(work):
    return [
        dict(
            row,
            status="completed",
            censor_reason=None,
            numerator=1,
            complete_clock_s=10.0,
            component_clocks_s=dict(
                cuda_forward_and_transfer=7.0, score=1.0, float64_statistics=2.0
            ),
            output=dict(probability=0.5, decision="escalate"),
        )
        for row in d.v822.slots(work)
    ]


def test_exact_rows_and_missing_process(work):
    rows = complete_rows(work)
    summary = d.reduce_rows(work, rows)
    assert summary["service_complete"] and summary["max_cross_process_prob_diff"] == 0.0
    assert summary["compared_probability_rows"] == 6
    assert not d.reduce_rows(work, rows[:-1])["service_complete"]
    changed = deepcopy(rows)
    changed[-1]["output"]["probability"] += 1e-12
    assert not d.reduce_rows(work, changed)["service_complete"]
    changed = deepcopy(rows)
    changed[-1]["output"]["decision"] = "accept"
    assert not d.reduce_rows(work, changed)["service_complete"]
    changed[-1]["output"]["probability"] = float("nan")
    assert not d.reduce_rows(work, changed)["service_complete"]
    assert not d.reduce_rows(work, [])["service_complete"]
    assert not d.reduce_rows(work, rows + rows)["service_complete"]
    failed = deepcopy(rows)
    for row in failed[1:]:
        row["status"] = "failed"
    assert d.reduce_rows(work, failed)["compared_probability_rows"] == 6
    assert not d.reduce_rows(work, failed)["service_complete"]
    wrong = deepcopy(rows)
    for row in wrong:
        row["output"]["probability"] = 0.1
    assert not d.reduce_rows(work, wrong)["service_complete"]


def test_amdahl_nonoverlap(work):
    rows = complete_rows(work)
    hardware = d.amdahl(rows)
    assert hardware[0]["measured_fraction"] == 0.7
    assert hardware[0]["amdahl_ceiling"] == pytest.approx(1 / 0.3)
    assert hardware[1]["amdahl_ceiling"] == pytest.approx(1 / 0.7)
    assert all(not x["local_speedup_claim"] for x in hardware)
    assert d.amdahl([])[0]["amdahl_ceiling"] is None
    for row in rows:
        row["status"] = "failed"
    assert d.amdahl(rows)[0]["measured_fraction"] == 0.7
    rows[1]["component_clocks_s"]["score"] = 100
    with pytest.raises(ValueError, match="overlap"):
        d.amdahl(rows)


def test_source_authentication(work, tmp_path, monkeypatch):
    runtime = dict(
        runtime_determinism_ready_score=1,
        execution_mode="single_pass",
        qualified_runtime_config_pad256=work["config"],
    )
    monkeypatch.setattr(d.v822, "inspect", lambda root: deepcopy(work))
    monkeypatch.setattr(d, "read", lambda ref: runtime)
    monkeypatch.setattr(d, "sha256_file", lambda path: "fixture")
    source = d.inspect(tmp_path)
    assert source["config"] == work["config"]
    runtime["runtime_determinism_ready_score"] = True
    with pytest.raises(ValueError, match="runtime"):
        d.inspect(tmp_path)
    runtime["runtime_determinism_ready_score"] = 1
    work["checks"][0]["passed"] = False
    with pytest.raises(ValueError, match="operand"):
        d.inspect(tmp_path)


@pytest.fixture
def native(monkeypatch):
    model = MagicMock()
    model.metadata = {"general.architecture": "qwen35"}
    model.token_eos.return_value = 0
    model.scores = np.zeros((1, 2), dtype=np.float32)
    model.n_vocab.return_value = 2
    binding = SimpleNamespace(Llama=lambda **kw: model, llama_supports_gpu_offload=lambda: True)
    monkeypatch.setitem(sys.modules, "llama_cpp", binding)
    monkeypatch.setattr(
        w,
        "telemetry",
        lambda device: dict(index=device, uuid="fixture", used_mb=15000, free_mb=20000),
    )
    lease = MagicMock()
    lease.document = dict(phase="inferencing")
    lease.owner_receipt.return_value = {}
    lease.release.return_value = {}
    monkeypatch.setattr(w.GpuLease, "acquire", lambda **kw: lease)
    monkeypatch.setattr(w, "forward", lambda *args: model.scores.copy())
    monkeypatch.setattr(w, "prepare", lambda *args: dict(prefix_tokens=[0], answer_tokens=[1]))
    monkeypatch.setattr(
        d.v822.source, "statistics", lambda *args: dict(features=[0.0] * 7, token_count=1)
    )
    monkeypatch.setattr(d.v822, "predict", lambda *args: dict(probability=0.5, decision="escalate"))
    for key in list(__import__("os").environ):
        if key.startswith(("CUDA_", "GGML_CUDA_")) or key == "CUBLAS_WORKSPACE_CONFIG":
            monkeypatch.delenv(key)
    return model, binding


@pytest.mark.parametrize("mode", ["single_pass", "consensus_3of7"])
def test_native_worker(work, native, tmp_path, mode):
    work["execution_mode"] = mode
    result = w.measure(work, tmp_path, 0)
    assert result["error"] is None
    assert len(result["rows"]) == 3
    assert result["consensus_telemetry"]["total_raw_forwards"] == (
        3 if mode == "consensus_3of7" else 1
    )
    assert result["current_work_receipt"]["model_invoked"]
    native[0].close.assert_called_once()


def test_worker_failures_and_censoring(work, native, tmp_path, monkeypatch):
    work["live_deadline"] = 0
    result = w.measure(work, tmp_path / "budget", 0)
    assert result["rows"][-1]["status"] == "censored"
    work["config"]["env_vars"] = dict(CUDA_VISIBLE_DEVICES="invalid")
    result = w.measure(work, tmp_path / "env", 0)
    assert result["error"] and not result["current_work_receipt"]["model_invoked"]
    work["config"]["env_vars"] = {}
    work["live_deadline"] = 1e30
    monkeypatch.setattr(w, "forward", lambda *a: (_ for _ in ()).throw(ValueError("failure")))
    result = w.measure(work, tmp_path / "forward", 0)
    assert result["error"] and result["current_work_receipt"]["model_invoked"]


def test_durable_updates(tmp_path):
    arrays = dict(
        x=[[1.0, 0.0], [1.0, 1.0]], y=[0.0, 1.0], cal=[[1.0, 0.0]], labels=[0.0], theta=[0.0, 0.0]
    )
    result = w.durable_updates(arrays, tmp_path, "two")
    assert result["readback_exact"] and result["parameter_count"] == 2
    assert result["updates"] == 2
    assert result["component_clocks_s"].keys() >= {
        "proposals",
        "CAL_guard",
        "sqlite_commit",
        "atomic_checkpoint",
    }


def validation():
    return (
        [dict(name=n, passed=True) for n in d.REQUIRED],
        dict(
            percent_covered=100.0,
            excluded=0,
            per_file=[dict(statements=1, missing=[], excluded=[])],
        ),
    )


def adaptation():
    return dict(
        rows=[dict(parameter_count=n, readback_exact=True, updates=1) for n in [2, 5, 57]],
        guard_bundle={},
        source_references=[],
    )


def test_gate_policy_and_health_independence(work):
    rows, adapt = complete_rows(work), adaptation()["rows"]
    checks, coverage = validation()
    assert d.gate_scores(work, rows, adapt, checks, coverage)["service_cost_ready_score"] == 1
    assert d.gate_scores(work, rows, [], checks, coverage)["adaptation_cost_ready_score"] == 0
    assert d.gate_scores(work, rows, adapt, [], coverage)["service_cost_ready_score"] == 0
    assert d.gate_scores(work, rows, adapt, checks, {})["cost_inventory_ready_score"] == 0
    with pytest.raises(ValueError, match="10MB"):
        d.seal(dict(payload="x" * 10_000_000))


def test_build_replay_and_tamper(work, native, tmp_path):
    runtimes = []
    for i in range(3):
        result = w.measure(work, tmp_path / str(i), i)
        result["runtime_reference"] = d.ref(tmp_path / str(i) / "runtime.json")
        runtimes.append(result)
    checks, coverage = validation()
    value = r.build(
        work,
        runtimes,
        adaptation(),
        checks,
        coverage,
        dict(affects_gate=False, failed=["historical"]),
        tmp_path,
        {},
        0.0,
    )
    path = tmp_path / "primary.json"
    d.atomic_json(path, value)
    assert r.replay(path)["passed"]
    assert value["honest_verdict"] == "complete_positive_v824_complete_cost"
    environment = dict(os.environ)
    environment.pop("PYTHONPATH", None)
    child = subprocess.run(
        [str(d.ROOT / ".venv/bin/python"), str(d.ROOT / d.CLI), "--replay", str(path)],
        cwd=tmp_path,
        env=environment,
        capture_output=True,
        text=True,
        timeout=90,
    )
    assert child.returncode == 0, child.stderr
    assert json.loads(child.stdout)["replay_passed"]
    value["max_cross_process_prob_diff"] = 1.0
    d.atomic_json(path, d.seal(value))
    with pytest.raises(ValueError, match="reduction"):
        r.replay(path)
    value["reproducibility_checksum"] = "bad"
    d.atomic_json(path, value)
    with pytest.raises(ValueError, match="checksum"):
        r.replay(path)
    value["source_references"] = [dict(path=str(path), sha256="bad")]
    d.atomic_json(path, d.seal(value))
    with pytest.raises(ValueError, match="source"):
        r.replay(path)
    checks[0]["passed"] = False
    null = r.build(
        work, runtimes, adaptation(), checks, coverage, dict(affects_gate=False), tmp_path, {}, 0.0
    )
    assert null["honest_verdict"] == "complete_null_v824_complete_cost"


def test_adapt_fixture(tmp_path, monkeypatch):
    prepared = dict(
        roles=dict(TRAIN100=[0, 1], CAL50=[0]),
        rows=[dict(unit_id="a"), dict(unit_id="b")],
        known=dict(a=0, b=1),
        guard_labels=[0],
        initial=dict(adaptive_raw_energy=[0.0] * 5, energy_scale_bias=[0.0] * 2),
        baseline_initial=dict(adaptive_spline=[0.0] * 57),
        designs={
            key: [[1.0] + [0.0] * (n - 1)] * 2
            for key, n in [("raw", 5), ("scale", 2), ("spline", 57)]
        },
        source_references=[],
    )
    monkeypatch.setattr(w.low, "source", lambda root: prepared)
    monkeypatch.setattr(w.low, "prepare", lambda x: x)
    monkeypatch.setattr(d, "ref", lambda p: dict(path=str(p), sha256="fixture"))
    monkeypatch.setattr(
        d, "read", lambda ref: dict(recovery_evidence=dict(checkpoint_references=[{}]), state={})
    )
    monkeypatch.setattr(w.low.shadows, "summarize", lambda state: dict(tracks=[1, 2, 3, 4]))
    result = w.adapt(tmp_path, tmp_path / "adapt")
    assert [x["parameter_count"] for x in result["rows"]] == [5, 2, 57]


def test_qualify_rebinds_only_owned_files(tmp_path, monkeypatch):
    def check(raw):
        assert r.qualification.OWNED == d.OWNED
        return validation()

    monkeypatch.setattr(r.qualification, "qualify", check)
    assert r.qualify(tmp_path) == validation()


def test_main_cli_paths(work, native, tmp_path, monkeypatch):
    monkeypatch.setattr(d, "inspect", lambda root: work)
    monkeypatch.setattr(r, "qualify", lambda raw: validation())
    monkeypatch.setattr(w, "adapt", lambda root, raw: adaptation())
    monkeypatch.setattr(r, "health_run", lambda raw: dict(affects_gate=False))

    def command(name, argv, raw, timeout):
        if name.startswith("process_"):
            i = int(name.rsplit("_", 1)[1])
            w.measure(work, raw.parent / f"process_{i}", i)
        return dict(name=name, passed=True)

    monkeypatch.setattr(r, "command", command)
    monkeypatch.setattr(
        r,
        "publish_primary",
        lambda path, value, validator: (d.atomic_json(path, value), validator(path)),
    )
    output = tmp_path / "experiment_9758_private.json"
    assert r.main(["--date", "20261203", "--output", str(output)]) == 0
    invocation = next((tmp_path / "raw" / d.NAME).glob("[0-9]*"))
    assert r.main(["--resume", str(invocation), "--output", str(output)]) == 0
    assert r.main(["--replay", str(output)]) == 0
    request = tmp_path / "request.json"
    d.atomic_json(request, work)
    assert r.main(["--worker", str(request), "--raw", str(tmp_path / "worker")]) == 0
    with pytest.raises(SystemExit):
        r.main(["--date", "bad"])
    monkeypatch.setattr(r, "main", lambda: 0)
    with pytest.raises(SystemExit) as exc:
        runpy.run_path(str(d.ROOT / d.CLI), run_name="__main__")
    assert exc.value.code == 0
    stop = MagicMock()
    stop.wait.side_effect = [False, True]
    r.heartbeat(stop)


def test_native_identity_and_heartbeat_rows(work, native, tmp_path, monkeypatch):
    work["panel"] = [dict(unit_id=f"q{i}__a", qid=f"q{i}", sibling="a") for i in range(26)]
    work["expected"]["static"] = {
        row["unit_id"] + "/head": dict(probability=0.5, decision="escalate")
        for row in work["panel"]
    }
    assert len(w.measure(work, tmp_path / "many", 0)["rows"]) == 53
    monkeypatch.setattr(
        w, "telemetry", lambda device: dict(index=device, uuid="fixture", used_mb=0, free_mb=0)
    )
    assert "vram" in w.measure(work, tmp_path / "vram", 0)["error"]
    monkeypatch.setattr(
        w,
        "telemetry",
        lambda device: dict(index=device, uuid="fixture", used_mb=15000, free_mb=20000),
    )
    native[0].token_eos.return_value = 2
    assert "pad_token" in w.measure(work, tmp_path / "identity", 0)["error"]


def test_native_hash_drift(work, tmp_path, monkeypatch):
    monkeypatch.setattr(d.v822, "inspect", lambda root: work)
    monkeypatch.setattr(
        d,
        "read",
        lambda ref: dict(
            runtime_determinism_ready_score=1,
            execution_mode="single_pass",
            qualified_runtime_config_pad256=work["config"],
        ),
    )
    monkeypatch.setattr(d, "sha256_file", lambda path: "changed")
    with pytest.raises(ValueError, match="native"):
        d.inspect(tmp_path)


def test_durable_loop_heartbeat(tmp_path):
    arrays = dict(x=[[1.0, 0.0]] * 50, y=[0] * 50, cal=[[1.0, 0.0]], labels=[0.0], theta=[0.0, 0.0])
    assert w.durable_updates(arrays, tmp_path, "heartbeat")["updates"] == 50


def test_replay_rejects_bad_current_work(work, native, tmp_path):
    result = w.measure(work, tmp_path / "worker", 0)
    result["current_work_receipt"]["event_count"] = -1
    path = tmp_path / "worker/runtime.json"
    d.atomic_json(path, result)
    result["runtime_reference"] = d.ref(path)
    checks, coverage = validation()
    value = r.build(
        work, [result], adaptation(), checks, coverage, dict(affects_gate=False), tmp_path, {}, 0.0
    )
    primary = tmp_path / "primary.json"
    d.atomic_json(primary, value)
    with pytest.raises(ValueError, match="receipt"):
        r.replay(primary)
