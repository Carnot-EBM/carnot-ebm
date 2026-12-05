"""REQ-REPORT-9841-AUTH/LIVE/ADAPT/MAP/GATES: qualify only the new FEVER adapter."""

from copy import deepcopy
import json
from pathlib import Path
import runpy

import pytest

from carnot.reporting import fever_complete_cost_9841 as d


@pytest.fixture
def work():
    return d.source(d.ROOT)


def fixture_artifact(work):
    rows = []
    for process in range(3):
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
            stage="after_unload",
            status="measured",
            pid=100,
            uuid="gpu1",
            used_mb=4,
            free_mb=24000,
            utilization_gpu_pct=0,
            power_w=20.0,
            temperature_c=30,
            experiment_id=9841,
        )
    ]
    runs = [
        dict(
            process=i,
            pid=100 + i,
            rows=[r for r in rows if r["process"] == i],
            forward_count=200,
            error=None,
            oom_count=0,
            telemetry_complete=True,
            model_load_s=1.0,
            current_work_receipt={},
            gpu_telemetry=deepcopy(samples),
            lease_owner=dict(task_id=d.TASK),
            concurrent_model_count=1,
        )
        for i in range(3)
    ]
    adaptation = dict(
        readback_exact=True,
        noninterference=True,
        updates=90,
        completed_blocks=15,
        test_label_access_count=0,
        rows=[],
        guard_tracks=[],
        component_clocks_s=dict(guard_bundle=1.0, learning=4.0),
        complete_clock_s=5.0,
    )
    checks = [dict(name=n, passed=True) for n in d.REQUIRED]
    cov = dict(percent_covered=100.0, excluded=0, per_file=[dict(statements=1, missing=[])])
    return runs, adaptation, checks, cov


def test_source_and_native_seals(work, monkeypatch):
    """SCENARIO-REPORT-9841-AUTH: both FEVER lanes retain exact native decisions."""
    assert len(work["panel"]) == 100 and len(work["static_heads"]) == 16
    for row in work["test_features"]:
        p = {a: v[0] for a, v in d.predict(work, [row]).items()}
        assert p == pytest.approx(work["expected"][row["item_id"]], abs=1e-6)
        assert d.selective_accept(work, p) == work["expected_scrc"][row["item_id"]]
    with pytest.raises(ValueError):
        d.read(work["online_work"]["label_reference"])
    original = d.read

    def drift(reference):
        value = original(reference)
        if value.get("experiment_id") == 9774:
            value["qualified_runtime_config_pad512"]["llama_kwargs"]["flash_attn"] = False
        return value

    monkeypatch.setattr(d, "read", drift)
    with pytest.raises(ValueError):
        d.source(d.ROOT)


def test_current_scores_and_amdahl(work):
    """SCENARIO-REPORT-9841-LIVE/MAP/GATES: measured parity and current checks gate."""
    runs, adaptation, checks, cov = fixture_artifact(work)
    rows = [r for run in runs for r in run["rows"]]
    assert all(d.scores(work, rows, runs, adaptation, checks, cov).values())
    assert not any(d.scores(work, rows, runs, adaptation, [], cov).values())
    assert not any(d.scores(work, rows, runs, adaptation, checks, {}).values())
    ceilings = d.amdahl(rows, adaptation)
    assert ceilings[0]["amdahl_ceiling"] == pytest.approx(5.0)
    assert {r["component"] for r in ceilings} == {"frozen_LLM", "statistics_and_heads", "guards"}
    assert ceilings[1]["amdahl_ceiling"] == pytest.approx(10 / 8.5)
    assert ceilings[-1]["adaptation_bundle_ceiling"] == pytest.approx(1.25)
    assert not d.reduce_rows(work, rows[:-1])["service_complete"]
    changed = deepcopy(rows)
    arm = next(iter(changed[0]["probabilities"]))
    changed[0]["probabilities"][arm] += 0.1
    assert not d.reduce_rows(work, changed)["service_complete"]
    runs[0]["gpu_telemetry"][0].pop("power_w")
    assert d.scores(work, rows, runs, adaptation, checks, cov)["service_cost_ready_score"] == 0
    adaptation["updates"] = 89
    assert d.scores(work, rows, runs, adaptation, checks, cov)["adaptation_cost_ready_score"] == 0
    bad = deepcopy(rows[:1])
    bad[0]["complete_clock_s"] = 1.0
    with pytest.raises(ValueError):
        d.amdahl(bad, adaptation)
    assert (
        d.amdahl([], dict(component_clocks_s={}, complete_clock_s=0))[-1]["amdahl_ceiling"] is None
    )
    leads = d.external_map()
    assert all(r["local_speedup_claim"] is False and r["source_url"] for r in leads)
    assert any(r.get("citation_status") == "identifier_mismatch" for r in leads)
    assert {"division_free_FPGA_KAN", "Multilevel_KAN", "FuncCode", "RustIsing"} <= {
        r["lead"] for r in leads
    }


def test_actual_adaptation(tmp_path, work):
    """SCENARIO-REPORT-9841-ADAPT: actual six-arm durable learner and causal shadows."""
    result = d.adapt(work, tmp_path)
    assert result["updates"] == 90 and result["completed_blocks"] == 15
    assert result["readback_exact"] and result["noninterference"]
    assert result["test_label_access_count"] == 0
    assert {"laci", "cop", "retro", "pricecheck", "safer", "eprocess"} <= {
        t["key"] for t in result["guard_tracks"]
    }
    assert result["individual_paper_cost_s"] is None
    assert "guard_bundle" in result["component_clocks_s"]


def test_worker_and_measure_bindings(tmp_path, work, monkeypatch):
    """SCENARIO-REPORT-9841-LIVE: retained code stays unchanged after scoped bindings."""
    old = d.base.CLI

    def fake_worker(current, raw, process):
        assert d.base.CLI == d.CLI and d.base.predict is d.predict
        for _ in range(50):
            d.base.progress("process_0_forward_after")
        return dict(error=None, gpu_telemetry=[dict(pid=100)], telemetry_complete=True)

    monkeypatch.setattr(d.base, "worker", fake_worker)
    monkeypatch.setattr(d, "telemetry", lambda gpu: dict(status="measured", pid=100))
    result = d.worker(work, tmp_path, 0)
    assert result["gpu_telemetry"][0]["experiment_id"] == 9841
    assert result["gpu_telemetry"][-1]["stage"] == "after_unload"
    assert d.base.CLI == old
    monkeypatch.setattr(d.base, "measure", lambda *a: [dict(ok=True)])
    assert d.measure(work, tmp_path, 1e20) == [dict(ok=True)]


def test_telemetry_and_qualification(tmp_path, monkeypatch):
    """SCENARIO-REPORT-9841-GATES: owned scope and AST importer tests are retained."""
    monkeypatch.setattr(d.qa, "telemetry", lambda gpu: dict(status="measured"))
    assert d.telemetry(1)["pid"] > 0

    def qualify(*args):
        assert d.base.OWNED == d.OWNED and d.base.TEST == d.TEST
        return [dict(name="zero_preexisting_importers", passed=True, observed=[])], dict(
            percent_covered=100.0
        )

    monkeypatch.setattr(d.base, "qualify", qualify)
    assert d.qualify(tmp_path)[1]["percent_covered"] == 100.0
    d.progress("test phase")


def test_publication_replay_tampering(tmp_path, work):
    """SCENARIO-REPORT-9841-GATES: authenticate evidence and recompute every public field."""
    runs, adaptation, checks, cov = fixture_artifact(work)
    for i, run in enumerate(runs):
        path = tmp_path / f"runtime-{i}.json"
        d.atomic_json(path, run)
        run["runtime_reference"] = d.ref(path)
    health = dict(
        ran=[], passed=[], failed=["old"], timeouts=[], wall_time_s=0.0, affects_gate=False
    )
    value = d.build(
        work,
        runs,
        adaptation,
        checks,
        cov,
        health,
        {"01": 0.0},
        d.time.monotonic(),
        "20261205",
        tmp_path,
    )
    path = tmp_path / "artifact.json"
    d.publish(path, value)
    assert d.replay(path)["passed"]
    assert value["honest_verdict"] == "complete_positive_v831_fever_complete_cost"
    for key, bad in [
        ("max_cross_process_drift", 0.1),
        ("native_head_parity_rate", 0.5),
        ("service_cost_ready_score", 0),
        ("external_hardware_leads", []),
        ("guard_overhead_summary", {}),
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
        work, runs, adaptation, [], cov, health, {}, d.time.monotonic(), "20261205", tmp_path
    )
    d.publish(path, value)
    assert value["verdict_class"] == "disqualified" and d.replay(path)["passed"]


def test_main_all_modes(tmp_path, work, monkeypatch):
    """SCENARIO-REPORT-9841-GATES: worker, replay and orchestrator all route through CLI."""
    runs, adaptation, checks, cov = fixture_artifact(work)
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


def test_health_has_no_gate_effect(tmp_path, monkeypatch):
    """SCENARIO-REPORT-9841-GATES: one bounded historical/full-suite health pass."""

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

    monkeypatch.setattr(d, "command", fake)
    health = d.health_run(tmp_path, 0.01)
    assert not health["affects_gate"] and health["failed"] and health["timeouts"]
    assert health["failure_details"]
