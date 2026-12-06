"""REQ-COST-9897: CPU-safe contract tests for the owned service-cost surface."""

from copy import deepcopy
import json
from pathlib import Path
import runpy

import pytest

from carnot.reporting import summ_complete_cost_9897 as d


@pytest.fixture(scope="module")
def work():
    return d.source(d.ROOT)


def fixture_evidence(work):
    runs = []
    for process in range(3):
        rows = []
        for r in work["test_features"]:
            for boundary in ("warm_uncached", "cached_head_only"):
                p = deepcopy(work["expected"][r["item_id"]])
                rows.append(
                    dict(
                        process=process,
                        item_id=r["item_id"],
                        boundary=boundary,
                        status="completed",
                        probabilities=p,
                        features=r["features"],
                        scrc_accept=d.selective_accept(work, p),
                        component_clocks_s=dict(
                            forward=8.0, statistics=1.0, heads=0.5, SCRC_decisions=0.5
                        ),
                        complete_clock_s=10.0,
                    )
                )
        phases = {
            n: [d.span(float(i), float(i + 1), process + 100)] for i, n in enumerate(d.PHASES)
        }
        samples = [
            dict(
                status="measured",
                utilization_gpu_pct=20.0,
                used_mb=16000,
                free_mb=8000,
                power_w=100.0,
                temperature_c=40.0,
                stage="forward_completed",
                pid=100 + process,
                monotonic_s=1.0,
            )
        ]
        runs.append(
            dict(
                process=process,
                pid=100 + process,
                rows=rows,
                forward_count=200,
                error=None,
                oom_count=0,
                telemetry_complete=True,
                model_load_s=1.0,
                current_work_receipt={},
                gpu_telemetry=samples,
                lease_owner=dict(task_id=d.TASK),
                concurrent_model_count=1,
                runner_selection=d.RUNNER,
                phase_timings_s=phases,
                loaded_model=work["native_references"][0],
            )
        )
    adaptation = dict(
        readback_exact=True,
        noninterference=True,
        updates=75,
        completed_blocks=15,
        test300_label_access_count=0,
        guard_tracks=[dict(key=k) for k in d.GUARDS],
        component_clocks_s=dict(guard_bundle=1.0, learning=4.0),
        complete_clock_s=5.0,
    )
    checks = [dict(name=n, passed=True) for n in d.REQUIRED]
    cov = dict(percent_covered=100.0, excluded=0, per_file=[dict(statements=1, missing=[])])
    return runs, adaptation, checks, cov


def test_authentication_and_predictions(work, monkeypatch):
    """REQ-COST-9897: use frozen 30-head lanes and never open a label path."""
    assert len(work["panel"]) == 100 and len(work["static_heads"]) == 30
    assert [r["selection_order"] for r in work["panel"]] == list(range(600, 700))
    for row in work["test_features"]:
        p = {a: v[0] for a, v in d.predict(work, [row]).items()}
        assert p == pytest.approx(work["expected"][row["item_id"]], abs=1e-6)
        assert d.selective_accept(work, p) == work["expected_scrc"][row["item_id"]]
    with pytest.raises(ValueError):
        d.read(work["online_work"]["label_reference"])
    original = d.read

    def drift(ref):
        value = original(ref)
        if value.get("experiment_id") == 9774:
            value["qualified_runtime_config_pad512"]["pad_length"] = 511
        return value

    monkeypatch.setattr(d, "read", drift)
    with pytest.raises(ValueError):
        d.source(d.ROOT)


def test_phases_gates_and_inventory(work):
    """REQ-COST-9897-1: fail closed on missing evidence; speed never gates."""
    runs, adaptation, checks, cov = fixture_evidence(work)
    rows = [r for run in runs for r in run["rows"]]
    assert all(d.scores(work, rows, runs, adaptation, checks, cov).values())
    assert not any(d.scores(work, rows, runs, adaptation, [], cov).values())
    assert not any(d.scores(work, rows, runs, adaptation, checks, {}).values())
    assert d.phase_valid(runs[0]["phase_timings_s"])
    assert not d.phase_valid({})
    assert not d.phase_valid({n: [d.span(0, 1, 1)] for n in d.PHASES})
    with pytest.raises(ValueError):
        d.span(2.0, 1.0, 1)
    runs[0]["gpu_telemetry"][0]["status"] = "unavailable"
    assert d.scores(work, rows, runs, adaptation, checks, cov)["service_cost_ready_score"] == 0
    adaptation["updates"] = 74
    assert d.scores(work, rows, runs, adaptation, checks, cov)["adaptation_cost_ready_score"] == 0
    assert d.amdahl(rows, adaptation)[0]["amdahl_ceiling"] == pytest.approx(5.0)
    assert all(r["local_speedup_claim"] is False for r in d.external_map())


def test_actual_adaptation(work, tmp_path):
    """REQ-COST-9897-2: execute real durable learning using sealed released feedback."""
    result = d.adapt(work, tmp_path)
    assert result["readback_exact"] and result["noninterference"]
    assert result["updates"] == 75 and result["completed_blocks"] == 15
    assert result["test300_label_access_count"] == 0
    assert result["individual_paper_cost_s"] is None
    assert set(d.GUARDS) <= {r["key"] for r in result["guard_tracks"]}
    with pytest.raises(ValueError):
        d.released_labels(work, work["test_features"], "TEST300")


def test_artifact_identity_and_replay(work, tmp_path, monkeypatch):
    """REQ-COST-9897-3: exact current identity precedes canonical publication."""
    monkeypatch.setitem(work, "resumed_live_measurements", True)
    runs, adaptation, checks, cov = fixture_evidence(work)
    for i, run in enumerate(runs):
        sidecar = tmp_path / f"runtime-{i}.json"
        d.atomic_json(sidecar, run)
        run["runtime_reference"] = d.ref(sidecar)
    phases = runs[0]["phase_timings_s"]
    value = d.build(
        work,
        runs,
        adaptation,
        checks,
        cov,
        {"affects_gate": False},
        phases,
        d.time.monotonic(),
        "20261206",
        tmp_path,
    )
    assert value["milestone"] == "2026.12.835"
    assert value["task_id"] == "exp9897-summ-complete-cost"
    assert type(value["experiment_id"]) is int and value["experiment_id"] == 9897
    assert value["verdict_class"] == "positive"
    assert value["honest_verdict"] == "complete_positive_v835_summ_complete_cost"
    assert value["total_live_forwards"] == 600 and value["generated_tokens"] == 0
    assert value["native_decision_parity_rate"] == 1.0
    path = tmp_path / "candidate.json"
    d.publish(path, value)
    assert d.replay(path)["passed"]
    value["process_count"] = 4
    d.publish(path, value)
    assert not d.replay(path)["passed"]
    path.write_text("{}")
    assert not d.replay(path)["passed"]
    runs[0]["rows"][0]["probabilities"][next(iter(work["static_heads"]))] += 0.01
    value = d.build(
        work, runs, adaptation, [], cov, {}, phases, d.time.monotonic(), "20261206", tmp_path
    )
    assert value["verdict_class"] == "disqualified"
    d.publish(path, value)
    assert not d.replay(path)["passed"]


def test_worker_instrumentation(work, tmp_path, monkeypatch):
    """REQ-COST-9897-1: scoped worker spans bind forward samples and restore helpers."""
    original = d.base.CLI

    def fake_worker(current, raw, process):
        assert d.base.CLI == d.CLI and d.base.predict is d.predict
        assert d.base.identity()["task_id"] == d.TASK
        for phase in (
            "model_load_before",
            "model_load_after",
        ):
            d.base.progress("process_0_" + phase)
        for _ in range(50):
            d.base.progress("process_0_forward_before")
            d.base.progress("process_0_forward_after")
        d.base.progress("process_0_unload_before")
        d.base.progress("process_0_unload_after")
        return dict(error=None, gpu_telemetry=[dict(stage="forward_completed")], rows=[])

    monkeypatch.setattr(d.base, "worker", fake_worker)
    monkeypatch.setattr(d, "telemetry", lambda gpu: dict(status="measured", monotonic_s=1.0))
    result = d.worker(work, tmp_path, 0)
    assert d.phase_valid(result["phase_timings_s"])
    assert result["loaded_model"] == work["native_references"][0]
    assert result["gpu_telemetry"][0]["experiment_id"] == 9897
    assert result["phase_timings_s"]["forward_pass"][0]["gpu_telemetry"]
    assert d.base.CLI == original


def test_helper_bindings(work, tmp_path, monkeypatch):
    """REQ-COST-9897-3: use owned tools and retain bounded non-gating health."""
    monkeypatch.setattr(d.cohort, "measure", lambda m, r, c: dict(candidate=c))
    assert d.token_lengths(object(), {"candidate": "x"}) == dict(candidate="x")
    monkeypatch.setattr(d.qa, "telemetry", lambda gpu: dict(status="unavailable"))
    sample = d.telemetry(1)
    assert sample["status"] == "unavailable" and sample["used_mb"] is None
    monkeypatch.setattr(d.base, "measure", lambda *a: [])
    assert d.measure(work, tmp_path, float("inf")) == []
    monkeypatch.setattr(d.base, "qualify", lambda *a: ([], {}))
    assert d.qualify(tmp_path) == ([], {})
    monkeypatch.setattr(d.online, "command", lambda *a: dict(passed=True))
    assert d.command("mock", [], tmp_path, 1)["passed"]
    monkeypatch.setattr(d.reference, "health_run", lambda *a: dict(affects_gate=False))
    assert d.health_run(tmp_path)["affects_gate"] is False


def test_main_and_entrypoints(work, tmp_path, monkeypatch):
    """REQ-COST-9897-3: candidate checks precede health and canonical publication."""
    runs, adaptation, checks, cov = fixture_evidence(work)
    monkeypatch.setattr(d, "source", lambda root: work)
    monkeypatch.setattr(d, "qualify", lambda *a: (checks[:], cov))
    monkeypatch.setattr(d, "measure", lambda *a: runs)
    monkeypatch.setattr(d, "adapt", lambda *a: adaptation)
    monkeypatch.setattr(d, "health_run", lambda *a: dict(affects_gate=False))
    monkeypatch.setattr(d, "command", lambda name, *a: dict(name=name, passed=True))
    monkeypatch.setattr(d.online, "verifier_check", lambda receipt: dict(receipt, max_severity=0))
    monkeypatch.setattr(d, "replay", lambda path: dict(passed=True))
    output = tmp_path / "result.json"
    assert d.main(["--output", str(output)]) == 0
    value = json.loads(output.read_bytes())
    assert value["service_cost_ready_score"] == 1
    assert value["milestone"] == "2026.12.835" and value["experiment_id"] == 9897
    assert d.main(["--replay", str(output)]) == 0
    recovered = tmp_path / "retained" / "live"
    for index, run in enumerate(runs):
        d.atomic_json(recovered / f"process-{index}/runtime.json", run)
    d.atomic_json(
        recovered / "process-0/work.json", dict(work, invocation_began=d.time.monotonic())
    )
    d.atomic_json(
        recovered.parent / "task_timestamps.json", dict(started_utc="retained", ended_utc=None)
    )
    d.atomic_json(
        recovered.parent / "measurements.json",
        dict(runs=runs, adaptation=adaptation, phase_timings_s={n: [] for n in d.PHASES}),
    )
    monkeypatch.setattr(d, "measure", lambda *a: pytest.fail("retained forwards must not rerun"))
    monkeypatch.setattr(d, "adapt", lambda *a: pytest.fail("retained adaptation must not rerun"))
    assert d.main(["--resume-live", str(recovered), "--output", str(output)]) == 0
    resumed = json.loads(output.read_bytes())
    assert resumed["resumed_live_measurements"] is True
    assert resumed["task_timestamps"]["started_utc"] == "retained"
    (tmp_path / "work.json").write_text(json.dumps(work))
    monkeypatch.setattr(d, "worker", lambda *a: dict(error=None))
    assert d.main(["--worker", str(tmp_path)]) == 0
    with pytest.raises(SystemExit):
        d.main(["--date", "20261205"])
    with pytest.raises(SystemExit):
        runpy.run_path(str(d.ROOT / d.CLI), run_name="__main__")
    monkeypatch.setattr(d, "main", lambda: 0)
    with pytest.raises(SystemExit) as result:
        runpy.run_path(str(d.ROOT / d.CLI), run_name="__main__")
    assert result.value.code == 0


def test_persistent_amortization(work):
    """REQ-COST-9897-1: reuse arithmetic is descriptive and covers every service row."""
    runs, adaptation, checks, cov = fixture_evidence(work)
    summary = d.amortization(runs)
    assert summary["measured_items"] == 300
    assert len(summary["per_item_steady_state"]) == 300
    projection = summary["multi_shard_reuse_projection"]
    assert projection[1]["saved_model_load_s"] == 2.0
    assert projection[1]["persistent_total_s"] == 3001.0
    assert projection[1]["fresh_process_total_s"] == 3003.0
    assert summary["affects_gate"] is False
    assert d.amortization([])["mean_cold_model_load_s"] is None
