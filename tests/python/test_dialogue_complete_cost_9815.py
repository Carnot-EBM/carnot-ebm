"""REQ-REPORT-9815-AUTH/LIVE/ADAPT/MAP/GATES: qualify only the new cost service."""

import ast
from copy import deepcopy
import json
from pathlib import Path
import runpy
import sys
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest

from carnot.reporting import dialogue_complete_cost_9815 as d


@pytest.fixture
def work():
    return d.source(d.ROOT)


def test_native_heads_replay_all_sealed_arms(work):
    """SCENARIO-REPORT-9815-AUTH: independent JSON decoders preserve native heads."""
    rows = work["test_features"]
    predictions = d.predict(work, rows)
    assert set(predictions) == set(work["expected"][rows[0]["item_id"]])
    for arm, values in predictions.items():
        expected = [work["expected"][r["item_id"]][arm] for r in rows]
        np.testing.assert_allclose(values, expected, atol=1e-6, rtol=0)
    assert len(work["panel"]) == 100
    assert all(r["static_role"] == "TEST300" for r in work["panel"])
    tree = ast.parse((d.ROOT / d.OWNED[0]).read_text())
    imports = [n.module or "" for n in ast.walk(tree) if isinstance(n, ast.ImportFrom)]
    assert not any("9799" in n or "9800" in n for n in imports)


def test_authentication_mutations(tmp_path, monkeypatch, work):
    """SCENARIO-REPORT-9815-AUTH: altered bytes and configuration fail before loading."""
    p = tmp_path / "input.json"
    d.atomic_json(p, {"a": 1})
    ref = d.ref(p)
    assert d.read(ref) == {"a": 1}
    p.write_text("{}")
    with pytest.raises(ValueError):
        d.read(ref)
    with pytest.raises(ValueError):
        d.require(False, "negative_control")
    original = d.read

    def corrupt(reference):
        result = original(reference)
        if "qualified_runtime_config_pad512" in result:
            result["qualified_runtime_config_pad512"]["llama_kwargs"]["flash_attn"] = False
        return result

    monkeypatch.setattr(d, "read", corrupt)
    with pytest.raises(ValueError):
        d.source(d.ROOT)


def test_label_boundary(tmp_path):
    """SCENARIO-REPORT-9815-ADAPT: decode only explicitly allowed scalar slices."""
    p = tmp_path / "labels.json"
    d.atomic_json(p, {"rows": [{"item_id": "train", "label": 1}, {"item_id": "test", "label": 0}]})
    row = {"item_id": "train", "static_role": "TRAIN450"}
    assert d.labels(d.ref(p), [row]) == {"train": 1}
    with pytest.raises(ValueError):
        d.labels(d.ref(p), [{"item_id": "test", "static_role": "TEST300"}])
    with pytest.raises(ValueError):
        d.labels(d.ref(p), [dict(row, item_id="absent")])
    p.write_text('{"item_id": "train", "label": 4}')
    with pytest.raises(ValueError):
        d.labels(d.ref(p), [row])


def runtime_rows(work):
    return [
        dict(
            process=p,
            pid=100 + p,
            item_id=r["item_id"],
            boundary=b,
            probabilities=work["expected"][r["item_id"]],
            scrc_accept=work["expected_scrc"][r["item_id"]],
            status="completed",
            component_clocks_s={
                "forward": 8.0 if b == "warm_uncached" else 0.0,
                "statistics": 1.0,
                "heads": 1.0,
            },
            complete_clock_s=10.0 if b == "warm_uncached" else 2.0,
        )
        for p in range(3)
        for r in work["panel"]
        for b in ("warm_uncached", "cached_head_only")
    ]


def test_reduction_and_ceilings(work):
    """SCENARIO-REPORT-9815-LIVE/MAP: complete support matters as much as parity."""
    rows = runtime_rows(work)
    summary = d.reduce_rows(work, rows)
    assert summary["service_complete"]
    assert summary["max_cross_process_prob_diff"] == 0.0
    assert summary["exact_expected_match_rate"] == 1.0
    ceilings = d.amdahl(rows)
    assert ceilings[0]["amdahl_ceiling"] == pytest.approx(5.0)
    assert d.amdahl([])[0]["amdahl_ceiling"] is None
    assert not d.reduce_rows(work, rows[:-1])["service_complete"]
    assert not d.reduce_rows(work, rows + rows[:1])["service_complete"]
    changed = deepcopy(rows)
    changed[0]["probabilities"][next(iter(changed[0]["probabilities"]))] += 0.1
    assert not d.reduce_rows(work, changed)["service_complete"]
    changed[0]["probabilities"][next(iter(changed[0]["probabilities"]))] = float("nan")
    assert not d.reduce_rows(work, changed)["service_complete"]
    assert not d.reduce_rows(work, [])["service_complete"]
    invalid = deepcopy(rows[:1])
    invalid[0]["component_clocks_s"]["forward"] = -1
    with pytest.raises(ValueError):
        d.amdahl(invalid)
    invalid[0]["component_clocks_s"]["forward"] = 100
    with pytest.raises(ValueError):
        d.amdahl(invalid)
    assert all(not r["local_speedup_claim"] and r["source_url"] for r in d.external_map())


def test_gates_are_owned_only(work):
    """SCENARIO-REPORT-9815-GATES: absent execution or coverage closes readiness."""
    checks = [dict(name=k, passed=True) for k in d.REQUIRED]
    coverage = dict(percent_covered=100.0, excluded=0, per_file=[dict(statements=1, missing=[])])
    rows = runtime_rows(work)
    lookup = {r["item_id"]: r["features"] for r in work["test_features"]}
    for row in rows:
        row["features"] = lookup[row["item_id"]]
    runs = [
        dict(
            process=i,
            pid=i + 100,
            forward_count=200,
            error=None,
            oom_count=0,
            telemetry_complete=True,
        )
        for i in range(3)
    ]
    adaptation = dict(readback_exact=True, updates=75, noninterference=True)
    assert all(d.scores(work, rows, runs, adaptation, checks, coverage).values())
    for bad in ([], [dict(name=k, passed=False) for k in d.REQUIRED]):
        assert not any(d.scores(work, rows, runs, adaptation, bad, coverage).values())
    assert not any(d.scores(work, rows, runs, adaptation, checks, {}).values())
    runs[0]["forward_count"] = 199
    assert d.scores(work, rows, runs, adaptation, checks, coverage)["service_cost_ready_score"] == 0


def test_worker_success_error_and_deadline(tmp_path, monkeypatch, work):
    """SCENARIO-REPORT-9815-LIVE: own real control flow while replacing native hardware."""
    work = deepcopy(work)
    work["panel"] = work["panel"][:10]
    work["deadline"] = float("inf")
    for key, value in work["config"]["env_vars"].items():
        monkeypatch.setenv(key, value)
    model = SimpleNamespace(
        metadata={"general.architecture": "qwen35"},
        token_eos=lambda: work["pad_token_id"],
        close=Mock(),
    )
    binding = SimpleNamespace(Llama=lambda **kw: model, llama_supports_gpu_offload=lambda: True)
    monkeypatch.setitem(sys.modules, "llama_cpp", binding)

    class Lease:
        def __init__(self):
            self.document = {"phase": "loading"}

        def transition(self, phase, **kw):
            self.document["phase"] = phase

        def owner_receipt(self):
            return {"owner_pid": 100}

        def heartbeat(self):
            pass

        def release(self):
            return {"released": True}

        def close(self):
            pass

    monkeypatch.setattr(d.GpuLease, "acquire", lambda **kw: Lease())
    monkeypatch.setattr(
        d,
        "telemetry",
        lambda device: dict(
            uuid="gpu1", used_mb=18000, free_mb=24000, status="measured", monotonic_s=1.0
        ),
    )
    monkeypatch.setattr(
        d,
        "token_lengths",
        lambda model, item: {
            k: item[k] for k in ("tokens_cond", "tokens_uncond", "answer_token_count")
        },
    )
    monkeypatch.setattr(d, "native_forward", lambda *args: np.zeros((512, 8)))
    monkeypatch.setattr(d, "features", lambda c, u, t: work["test_features"][0]["features"])
    result = d.worker(work, tmp_path / "ok", 0)
    assert result["error"] is None and result["forward_count"] == 20
    assert len(result["rows"]) == 20 and model.close.called
    monkeypatch.setattr(d, "native_forward", Mock(side_effect=ValueError("forward_failure")))
    assert d.worker(work, tmp_path / "bad", 1)["error"]
    work["deadline"] = 0.0
    assert not d.worker(work, tmp_path / "deadline", 2)["rows"]
    binding.llama_supports_gpu_offload = lambda: False
    assert d.worker(work, tmp_path / "cuda", 0)["error"]
    binding.llama_supports_gpu_offload = lambda: True
    model.metadata = {"general.architecture": "wrong"}
    assert d.worker(work, tmp_path / "architecture", 0)["error"]


def test_durable_adaptation_and_guards(tmp_path, work):
    """SCENARIO-REPORT-9815-ADAPT: exercise real fitting, fsync and readback without GPU."""
    work = deepcopy(work)
    work["train_blocks"] = work["train_blocks"][:2]
    result = d.adapt(work, tmp_path)
    assert result["readback_exact"] and result["noninterference"]
    assert result["updates"] == 10
    assert len(result["guard_tracks"]) == 4
    assert {r["paper_id"] for r in result["guard_tracks"]} == {
        "2512.12844",
        "2608.07139",
        "2509.00461",
        "2502.06884",
    }
    assert result["test_label_access_count"] == 0
    assert len(result["rows"]) == 2
    assert d.adapt(work, tmp_path / "deadline", 0.0)["updates"] == 0
    z = np.array([0.0, 1.0])
    y = np.array([0.0, 1.0])
    phi = np.eye(2)
    for kind, theta in [("linear", np.zeros(2)), ("scale", np.zeros(2)), ("kan", np.zeros(3))]:
        design = np.ones((2, 1)) if kind == "scale" else phi
        loss, grad = d.objective(theta, z, design, y, kind)
        assert np.isfinite(loss) and np.isfinite(grad).all()
        for i in range(len(theta)):
            delta = np.zeros_like(theta)
            delta[i] = 1e-5
            numerical = (
                d.objective(theta + delta, z, design, y, kind)[0]
                - d.objective(theta - delta, z, design, y, kind)[0]
            ) / 2e-5
            assert grad[i] == pytest.approx(numerical, abs=1e-7)


def test_qualify_and_health_receipts(tmp_path, monkeypatch):
    """SCENARIO-REPORT-9815-GATES: tests include AST consumers; health stays non-gating."""
    calls = []

    def command(name, argv, raw, timeout):
        calls.append((name, argv))
        raw.mkdir(parents=True, exist_ok=True)
        out = raw / (name + ".stdout")
        out.write_text("FAILED old_test\nERROR old_collection\n")
        return dict(
            name=name,
            passed=True,
            timed_out=False,
            wall_time_s=2.0,
            stdout_reference=d.ref(out),
            stderr_reference=d.ref(out),
        )

    monkeypatch.setattr(d, "command", command)
    monkeypatch.setattr(d, "code_importers", lambda *a: ["tests/python/existing_consumer.py"])
    cov = SimpleNamespace(load=lambda: None, analysis2=lambda p: (p, [1, 2], [], [], ""))
    monkeypatch.setattr(d, "Coverage", lambda **kw: cov)
    checks, coverage = d.qualify(tmp_path / "gates")
    assert coverage["percent_covered"] == 100 and coverage["excluded"] == 0
    assert not next(c for c in checks if c["name"] == "zero_preexisting_importers")["passed"]
    assert "tests/python/existing_consumer.py" in calls[0][1]
    assert d.health_run(tmp_path / "health")["affects_gate"] is False
    original = command

    def failed(*args):
        return dict(original(*args), passed=False, timed_out=True)

    monkeypatch.setattr(d, "command", failed)
    h = d.health_run(tmp_path / "failed")
    assert h["failed"] and h["timeouts"] and len(h["failure_details"]) == 8


def test_measure_children(tmp_path, monkeypatch, work):
    """SCENARIO-REPORT-9815-LIVE: child environments cannot inherit stale CUDA flags."""

    work = deepcopy(work)
    native = tmp_path / "native.bin"
    native.write_bytes(b"native fixture")
    work["native_references"] = [d.ref(native)]

    def command(name, argv, raw, timeout):
        job = Path(argv[-1])
        d.atomic_json(job / "runtime.json", dict(rows=[], error=None))
        return dict(name=name, passed=True)

    monkeypatch.setattr(d, "command", command)
    assert len(d.measure(work, tmp_path, float("inf"))) == 3
    monkeypatch.setattr(d, "command", lambda *a: dict(passed=False))
    assert all(r["error"] for r in d.measure(work, tmp_path / "bad", float("inf")))
    assert d.measure(work, tmp_path / "deadline", 0) == []


def artifact(work):
    rows = runtime_rows(work)
    lookup = {r["item_id"]: r["features"] for r in work["test_features"]}
    for row in rows:
        row["features"] = lookup[row["item_id"]]
    runs = [
        dict(
            process=i,
            pid=i + 100,
            rows=[r for r in rows if r["process"] == i],
            error=None,
            forward_count=200,
            oom_count=0,
            telemetry_complete=True,
            current_work_receipt={},
            gpu_telemetry=[],
            model_load_s=1.0,
        )
        for i in range(3)
    ]
    adaptation = dict(
        readback_exact=True, updates=75, noninterference=True, rows=[], guard_tracks=[]
    )
    checks = [dict(name=k, passed=True) for k in d.REQUIRED]
    cov = dict(percent_covered=100.0, excluded=0, per_file=[dict(statements=1, missing=[])])
    return runs, adaptation, checks, cov


def test_publication_and_cold_replay(tmp_path, monkeypatch, work):
    """SCENARIO-REPORT-9815-GATES: rehashed summary tampering fails independent reduction."""
    runs, adaptation, checks, cov = artifact(work)
    for i, run in enumerate(runs):
        retained = tmp_path / f"runtime-{i}.json"
        d.atomic_json(retained, run)
        run["runtime_reference"] = d.ref(retained)
    health = dict(
        ran=[], passed=[], failed=["historical"], timeouts=[], wall_time_s=0, affects_gate=False
    )
    value = d.build(work, runs, adaptation, checks, cov, health, {"01": 0.0}, 0.0, "20261205")
    assert value["honest_verdict"] == "complete_positive_v829_dialogue_complete_cost"
    path = tmp_path / "artifact.json"
    d.publish(path, value)
    assert d.replay(path)["passed"]
    value["max_cross_process_prob_diff"] = 0.25
    d.publish(path, value)
    assert not d.replay(path)["passed"]
    value = d.build(work, runs, adaptation, [], cov, health, {}, 0.0, "20261205")
    assert value["honest_verdict"] == "complete_null_v829_dialogue_complete_cost"
    d.publish(path, value)
    assert d.replay(path)["passed"]
    obj = json.loads(path.read_bytes())
    obj["duration_s"] = -1
    d.atomic_json(path, obj)
    assert not d.replay(path)["passed"]
    d.publish(path, value)
    Path(value["code_references"][0]["path"])  # References bind immutable implementation bytes.
    bad = deepcopy(value)
    bad["code_references"][0]["sha256"] = "sha256:bad"
    d.publish(path, bad)
    assert not d.replay(path)["passed"]


def test_main_modes_and_cli(tmp_path, monkeypatch, work, capsys):
    """SCENARIO-REPORT-9815-GATES: route CLI modes and publish after one health run."""
    runs, adaptation, checks, cov = artifact(work)
    monkeypatch.setattr(d, "source", lambda root: work)

    def measure(current, *args):
        for run in runs:
            run["phase_timings_s"] = {
                "01_model_load": d.time.monotonic() - current["invocation_began"],
                "02_inference": d.time.monotonic() - current["invocation_began"],
                "03_unloaded": d.time.monotonic() - current["invocation_began"],
            }
        return runs

    monkeypatch.setattr(d, "measure", measure)
    monkeypatch.setattr(d, "adapt", lambda *a: adaptation)
    monkeypatch.setattr(d, "qualify", lambda *a: (deepcopy(checks), cov))
    monkeypatch.setattr(
        d,
        "health_run",
        lambda *a: dict(
            ran=[], passed=[], failed=[], timeouts=[], wall_time_s=0, affects_gate=False
        ),
    )
    monkeypatch.setattr(d, "command", lambda name, *a: dict(name=name, passed=True))
    monkeypatch.setattr(d, "verifier_check", lambda c: c)
    output = tmp_path / "result.json"
    assert d.main(["--date", "20261205", "--output", str(output)]) == 0
    assert json.loads(output.read_bytes())["service_cost_ready_score"] == 1
    assert d.main(["--replay", str(output)]) == 0
    output.write_text("{}")
    assert d.main(["--replay", str(output)]) == 1
    with pytest.raises(SystemExit):
        d.main(["--date", "19000101"])
    raw = tmp_path / "worker"
    d.atomic_json(raw / "work.json", work)
    monkeypatch.setattr(d, "worker", lambda *a: dict(error=None))
    assert d.main(["--worker", str(raw)]) == 0
    monkeypatch.setattr(d, "main", lambda: 0)
    with pytest.raises(SystemExit) as result:
        runpy.run_path(str(d.ROOT / d.CLI), run_name="__main__")
    assert result.value.code == 0


def test_scrc_sealed_decisions_and_no_label_decoder(work):
    """SCENARIO-REPORT-9815-AUTH: sealed CAL cuts reproduce every TEST decision."""
    for row in work["test_features"]:
        probabilities = {a: p[0] for a, p in d.predict(work, [row]).items()}
        assert d.scrc_accept(work, probabilities) == work["expected_scrc"][row["item_id"]]
    with pytest.raises(ValueError, match="label_json_forbidden"):
        d.read(work["label_reference"])


def test_v829_guards_are_read_only_and_causal():
    """SCENARIO-REPORT-9815-ADAPT: query budget and prior residual support stay explicit."""
    p = np.array([0.01, 0.2, 0.49, 0.9])
    y = np.array([0.0, 0.0, 1.0, 1.0])
    empty = d.guard_values(p, y, [], True)
    observed = d.guard_values(p, y, [[0.0, 0.1, 0.2, 0.3]], False)
    assert empty["SCRC"]["prior_support"] == 0
    assert len(empty["OCPQ"]["query_indices"]) == 3
    assert observed["SCRC"]["prior_support"] == 4
    assert set(observed) == {"SCRC", "OCPQ", "TECP", "CAP"}
    np.testing.assert_array_equal(p, [0.01, 0.2, 0.49, 0.9])


def test_missing_telemetry_and_scrc_close_service(work):
    """SCENARIO-REPORT-9815-LIVE: complete parity cannot hide missing observations."""
    runs, adaptation, checks, cov = artifact(work)
    rows = [r for run in runs for r in run["rows"]]
    runs[0]["telemetry_complete"] = False
    assert d.scores(work, rows, runs, adaptation, checks, cov)["service_cost_ready_score"] == 0
    runs[0]["telemetry_complete"] = True
    rows[0]["scrc_accept"] = {}
    assert d.scores(work, rows, runs, adaptation, checks, cov)["service_cost_ready_score"] == 0


def test_guard_operation_measurements_and_external_inventory(tmp_path, work):
    """SCENARIO-REPORT-9815-ADAPT/MAP: operation clocks describe only exercised work."""
    w = deepcopy(work)
    w["train_blocks"] = w["train_blocks"][:1]
    result = d.adapt(w, tmp_path)
    assert set(result["individual_operation_cost_s"]) == {"SCRC", "OCPQ", "TECP", "CAP"}
    for row in result["rows"]:
        assert all("wall_time_s" in v and "cpu_time_s" in v for v in row["shadows"].values())
    urls = {r["source_url"] for r in d.external_map()}
    assert {
        "https://arxiv.org/abs/" + n
        for n in (
            "2606.25313",
            "2512.12850",
            "2512.18921",
            "2604.03345",
            "2509.05937",
            "2611.33527",
        )
    } <= urls
    assert {
        "https://github.com/" + n
        for n in (
            "VlaDexa/burn-efficient-kan",
            "srigas/jaxKAN",
            "lockwo/isax",
            "cryptopatrick/jax-rs",
            "Dicklesworthstone/frankenjax",
        )
    } <= urls
    assert all(r["evidence_class"] == "external_estimate_only" for r in d.external_map())


def test_prediction_seal_precedes_train_release(tmp_path, monkeypatch, work):
    """SCENARIO-REPORT-9815-ADAPT: a verified durable prediction exists before release."""
    work = deepcopy(work)
    work["train_blocks"] = work["train_blocks"][:1]
    original = d.labels

    def release(reference, rows):
        if rows[0]["static_role"] == "TRAIN450":
            seal = d.read(d.ref(tmp_path / "predictions-0.json"))
            assert seal["item_ids"] == [r["item_id"] for r in rows]
        return original(reference, rows)

    monkeypatch.setattr(d, "labels", release)
    result = d.adapt(work, tmp_path)
    assert "prediction_seal_verification" in result["component_clocks_s"]
