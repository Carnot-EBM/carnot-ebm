"""REQ-REPORT-9871: owned CPU checks for live cost, custody and publication."""

from copy import deepcopy
import json
import runpy

import pytest

from carnot.reporting import prmbench_complete_cost_9871 as d


@pytest.fixture
def work():
    return d.source(d.ROOT)


def fixture_artifact(work):
    runs = []
    for process in range(3):
        rows = []
        for row in work["test_features"]:
            for boundary in ("warm_uncached", "cached_head_only"):
                probabilities = deepcopy(work["expected"][row["item_id"]])
                rows.append(
                    dict(
                        process=process,
                        item_id=row["item_id"],
                        boundary=boundary,
                        status="completed",
                        probabilities=probabilities,
                        scrc_accept=d.selective_accept(work, probabilities),
                        features=row["features"],
                        component_clocks_s=dict(
                            forward=8.0, statistics=1.0, heads=0.5, SCRC_decisions=0.5
                        ),
                        complete_clock_s=10.0,
                    )
                )
        samples = [
            dict(
                stage=stage,
                status="measured",
                pid=100 + process,
                uuid="gpu1",
                used_mb=4,
                free_mb=24000,
                utilization_gpu_pct=0,
                power_w=20.0,
                temperature_c=30,
                monotonic_s=1.0,
                experiment_id=9871,
                task_id=d.TASK,
                concurrent_model_count=1,
                runner_selection=d.RUNNER,
            )
            for stage in ("before_load", "resident", "forward_completed", "after_unload")
        ]
        phases = {
            name: [d.span(float(i), float(i + 1), 100 + process)] for i, name in enumerate(d.PHASES)
        }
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
            )
        )
    adaptation = dict(
        readback_exact=True,
        noninterference=True,
        updates=75,
        completed_blocks=15,
        test_label_access_count=0,
        rows=[],
        guard_tracks=[dict(key=k) for k in d.GUARDS],
        component_clocks_s=dict(guard_bundle=1.0, learning=4.0),
        complete_clock_s=5.0,
    )
    checks = [dict(name=n, passed=True) for n in d.REQUIRED]
    cov = dict(percent_covered=100.0, excluded=0, per_file=[dict(statements=1, missing=[])])
    return runs, adaptation, checks, cov


def test_source_predictions_and_seals(work, monkeypatch):
    """SCENARIO-REPORT-9871-AUTH: both lanes match without reading TEST outcomes."""
    assert len(work["panel"]) == 100 and len(work["static_heads"]) == 26
    assert [r["selection_order"] for r in work["panel"]] == list(range(400, 500))
    for row in work["test_features"]:
        p = {a: v[0] for a, v in d.predict(work, [row]).items()}
        assert p == pytest.approx(work["expected"][row["item_id"]], abs=1e-6)
        assert d.selective_accept(work, p) == work["expected_scrc"][row["item_id"]]
    with pytest.raises(ValueError):
        d.read(work["online_work"]["label_reference"])
    with pytest.raises(ValueError):
        d.released_labels({}, work["test_features"], "TEST200")
    original = d.read

    def drift(reference):
        value = original(reference)
        if value.get("experiment_id") == 9774:
            value["qualified_runtime_config_pad512"]["llama_kwargs"]["flash_attn"] = False
        return value

    monkeypatch.setattr(d, "read", drift)
    with pytest.raises(ValueError):
        d.source(d.ROOT)


def test_scores_amdahl_and_phase_contract(work):
    """SCENARIO-REPORT-9871-GATES: measurements never become latency thresholds."""
    runs, adaptation, checks, cov = fixture_artifact(work)
    rows = [r for run in runs for r in run["rows"]]
    assert all(d.scores(work, rows, runs, adaptation, checks, cov).values())
    assert not any(d.scores(work, rows, runs, adaptation, [], cov).values())
    assert not any(d.scores(work, rows, runs, adaptation, checks, {}).values())
    assert d.amdahl(rows, adaptation)[0]["amdahl_ceiling"] == pytest.approx(5.0)
    assert d.amdahl(rows, adaptation)[-1]["adaptation_bundle_ceiling"] == pytest.approx(1.25)
    assert (
        d.amdahl([], dict(component_clocks_s={}, complete_clock_s=0))[-1]["amdahl_ceiling"] is None
    )
    runs[0]["gpu_telemetry"][0].pop("power_w")
    assert d.scores(work, rows, runs, adaptation, checks, cov)["service_cost_ready_score"] == 0
    adaptation["updates"] = 74
    assert d.scores(work, rows, runs, adaptation, checks, cov)["adaptation_cost_ready_score"] == 0
    assert d.phase_valid({n: [d.span(i, i + 1, 1)] for i, n in enumerate(d.PHASES)})
    assert not d.phase_valid({})
    phases = {n: [d.span(0.0, 1.0, 1)] for n in d.PHASES}
    assert not d.phase_valid(phases)
    with pytest.raises(ValueError):
        d.span(2.0, 1.0, 1)
    leads = d.external_map()
    assert len(leads) == 13
    assert all(r["local_speedup_claim"] is False and r["local_speedup"] is None for r in leads)


def test_actual_adaptation(tmp_path, work):
    """SCENARIO-REPORT-9871-ADAPT: durable five-arm learning and causal guard work."""
    result = d.adapt(work, tmp_path)
    assert result["updates"] == 75 and result["completed_blocks"] == 15
    assert result["readback_exact"] and result["noninterference"]
    assert result["test_label_access_count"] == 0
    assert set(d.GUARDS) <= {t["key"] for t in result["guard_tracks"]}
    assert result["individual_paper_cost_s"] is None


def test_worker_measure_and_qualify_bindings(tmp_path, work, monkeypatch):
    """SCENARIO-REPORT-9871-LIVE: retained worker receives only scoped bindings."""
    old = d.base.CLI

    def fake_worker(current, raw, process):
        assert d.base.CLI == d.CLI and d.base.predict is d.predict
        assert d.base.identity()["task_id"] == d.TASK
        for phase in (
            "model_load_before",
            "model_load_after",
            "forward_batch_before",
            "forward_after",
            "forward_batch_after",
            "unload_before",
            "unload_after",
        ):
            d.base.progress("process_0_" + phase)
        return dict(error=None, gpu_telemetry=[dict(pid=100)], telemetry_complete=True)

    monkeypatch.setattr(d.base, "worker", fake_worker)
    monkeypatch.setattr(d, "telemetry", lambda gpu: dict(status="measured", pid=100))
    result = d.worker(work, tmp_path, 0)
    assert result["gpu_telemetry"][0]["experiment_id"] == 9871
    assert result["gpu_telemetry"][-1]["stage"] == "after_unload"
    assert d.phase_valid(result["phase_timings_s"])
    assert d.base.CLI == old
    monkeypatch.setattr(d.base, "measure", lambda *a: [dict(ok=True)])
    assert d.measure(work, tmp_path, 1e20) == [dict(ok=True)]

    def fake_qualify(*args):
        assert d.base.OWNED == d.OWNED and d.base.TEST == d.TEST
        return [], dict(percent_covered=100.0)

    monkeypatch.setattr(d.base, "qualify", fake_qualify)
    assert d.qualify(tmp_path)[1]["percent_covered"] == 100.0
    monkeypatch.setattr(d.qa, "telemetry", lambda gpu: dict(status="measured"))
    monkeypatch.undo()


def test_publication_replay_tampering(tmp_path, work):
    """SCENARIO-REPORT-9871-GATES: cold reduction rejects rehashed false claims."""
    runs, adaptation, checks, cov = fixture_artifact(work)
    for i, run in enumerate(runs):
        path = tmp_path / f"runtime-{i}.json"
        d.atomic_json(path, run)
        run["runtime_reference"] = d.ref(path)
    health = dict(
        ran=[], passed=[], failed=["old"], timeouts=[], wall_time_s=0.0, affects_gate=False
    )
    phases = {n: [d.span(float(i), float(i + 1), 1)] for i, n in enumerate(d.PHASES)}
    value = d.build(
        work,
        runs,
        adaptation,
        checks,
        cov,
        health,
        phases,
        d.time.monotonic(),
        "20261206",
        tmp_path,
    )
    path = tmp_path / "artifact.json"
    d.publish(path, value)
    assert d.replay(path)["passed"]
    assert value["honest_verdict"] == "complete_positive_v833_prmbench_complete_cost"
    for key, bad in [
        ("cross_process_max_abs_diff", 0.1),
        ("exact_expected_match_rate", 0.5),
        ("service_cost_ready_score", 0),
        ("external_hardware_operation_map", []),
        ("adaptation_guard_overhead", {}),
        ("inference_substrate_class", "no_model_load"),
    ]:
        changed = deepcopy(value)
        changed[key] = bad
        d.publish(path, changed)
        assert not d.replay(path)["passed"], key
    changed = deepcopy(value)
    changed["measurement_reference"]["sha256"] = "bad"
    d.publish(path, changed)
    assert not d.replay(path)["passed"]
    value["duration_s"] = -1.0
    d.atomic_json(path, value)
    assert not d.replay(path)["passed"]
    value = d.build(
        work, runs, adaptation, [], cov, health, phases, d.time.monotonic(), "20261206", tmp_path
    )
    d.publish(path, value)
    assert value["verdict_class"] == "disqualified" and d.replay(path)["passed"]


def test_main_all_modes(tmp_path, work, monkeypatch):
    """SCENARIO-REPORT-9871-GATES: all public CLI paths preserve gate policy."""
    runs, adaptation, checks, cov = fixture_artifact(work)
    for i, run in enumerate(runs):
        runtime = tmp_path / f"runtime-{i}.json"
        d.atomic_json(runtime, run)
        run["runtime_reference"] = d.ref(runtime)
    monkeypatch.setattr(d, "source", lambda root: work)
    monkeypatch.setattr(d, "measure", lambda *a: runs)
    monkeypatch.setattr(d, "adapt", lambda *a: adaptation)
    monkeypatch.setattr(d, "qualify", lambda *a: (deepcopy(checks), cov))
    monkeypatch.setattr(
        d,
        "health_run",
        lambda *a: dict(
            ran=[], passed=[], failed=[], timeouts=[], wall_time_s=0.0, affects_gate=False
        ),
    )
    monkeypatch.setattr(d, "command", lambda name, *a: dict(name=name, passed=True))
    monkeypatch.setattr(d, "verifier_check", lambda check: check)
    path = tmp_path / "artifact.json"
    assert d.main(["--output", str(path)]) == 0
    assert d.main(["--replay", str(path)]) == 0
    path.write_text("{}")
    assert d.main(["--replay", str(path)]) == 1
    with pytest.raises(SystemExit):
        d.main(["--date", "19000101"])
    d.atomic_json(tmp_path / "work.json", work)
    monkeypatch.setattr(d, "worker", lambda *a: dict(error=None))
    assert d.main(["--worker", str(tmp_path)]) == 0
    monkeypatch.setattr(d, "main", lambda: 0)
    with pytest.raises(SystemExit) as result:
        runpy.run_path(str(d.ROOT / d.CLI), run_name="__main__")
    assert result.value.code == 0


def test_health_and_command_receipts(tmp_path, monkeypatch):
    """SCENARIO-REPORT-9871-GATES: one bounded health run records all failures."""

    def fake(name, argv, raw, timeout):
        raw.mkdir(parents=True, exist_ok=True)
        p = raw / (name + ".txt")
        p.write_text("FAILED historical\n")
        return dict(
            name=name,
            passed=False,
            timed_out=True,
            stdout_reference=d.ref(p),
            stderr_reference=d.ref(p),
        )

    monkeypatch.setattr(d, "retained_command", fake)
    assert not d.command("fake", [], tmp_path, 0.01)["passed"]
    health = d.health_run(tmp_path, 0.01)
    assert not health["affects_gate"] and health["failed"] and health["timeouts"]
    assert health["failure_details"]
    monkeypatch.setattr(d.qa, "telemetry", lambda gpu: dict(status="measured"))
    assert d.telemetry(1)["pid"] > 0
    fake_model = object()
    monkeypatch.setattr(d, "native_tokens", lambda m, r, step: dict(step=step))
    assert d.token_lengths(fake_model, dict(step="public")) == dict(step="public")
