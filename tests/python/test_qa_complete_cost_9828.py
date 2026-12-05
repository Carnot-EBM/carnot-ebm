"""REQ-REPORT-9828-AUTH/LIVE/ADAPT/MAP/GATES: qualify the new QA cost adapter."""

from copy import deepcopy
import json
from pathlib import Path
import runpy
from types import SimpleNamespace

import numpy as np
import pytest

from carnot.reporting import qa_complete_cost_9828 as d


@pytest.fixture
def work():
    return d.source(d.ROOT)


def fixture_artifact(work):
    rows = []
    for process in range(3):
        for row in work["test_features"]:
            for boundary in ("warm_uncached", "cached_head_only"):
                rows.append(
                    dict(
                        process=process,
                        item_id=row["item_id"],
                        boundary=boundary,
                        status="completed",
                        probabilities=deepcopy(work["expected"][row["item_id"]]),
                        scrc_accept=work["expected_scrc"][row["item_id"]],
                        features=row["features"],
                        component_clocks_s=dict(forward=8.0, statistics=1.0, heads=1.0),
                        complete_clock_s=10.0,
                    )
                )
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
            gpu_telemetry=[dict(stage="after_unload", status="measured")],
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
    )
    checks = [dict(name=n, passed=True) for n in d.REQUIRED]
    cov = dict(percent_covered=100.0, excluded=0, per_file=[dict(statements=1, missing=[])])
    return runs, adaptation, checks, cov


def test_native_seals_and_label_boundary(work, monkeypatch):
    """SCENARIO-REPORT-9828-AUTH: all native QA heads and selective cuts agree."""
    assert len(work["panel"]) == 100
    assert all(r["static_role"] == "TEST300" for r in work["panel"])
    assert len(work["static_heads"]) == 11
    for row in work["test_features"]:
        probabilities = {a: v[0] for a, v in d.predict(work, [row]).items()}
        assert probabilities == pytest.approx(work["expected"][row["item_id"]], abs=1e-6)
        assert d.selective_accept(work, probabilities) == work["expected_scrc"][row["item_id"]]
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


def test_owned_scores_and_ceilings(work):
    """SCENARIO-REPORT-9828-LIVE/MAP/GATES: complete observations and current checks gate."""
    runs, adaptation, checks, cov = fixture_artifact(work)
    rows = [r for run in runs for r in run["rows"]]
    assert all(d.scores(work, rows, runs, adaptation, checks, cov).values())
    assert d.amdahl(rows)[0]["amdahl_ceiling"] == pytest.approx(5.0)
    assert not any(d.scores(work, rows, runs, adaptation, [], cov).values())
    assert not any(d.scores(work, rows, runs, adaptation, checks, {}).values())
    assert not d.reduce_rows(work, rows[:-1])["service_complete"]
    changed = deepcopy(rows)
    changed[0]["probabilities"][next(iter(changed[0]["probabilities"]))] += 0.1
    assert not d.reduce_rows(work, changed)["service_complete"]
    runs[0]["telemetry_complete"] = False
    assert d.scores(work, rows, runs, adaptation, checks, cov)["service_cost_ready_score"] == 0
    adaptation["updates"] = 89
    assert d.scores(work, rows, runs, adaptation, checks, cov)["adaptation_cost_ready_score"] == 0
    bad = deepcopy(rows[:1])
    bad[0]["complete_clock_s"] = 1.0
    with pytest.raises(ValueError):
        d.amdahl(bad)
    inventory = d.external_map()
    assert len(inventory) >= 20
    assert all(r["local_speedup_claim"] is False and r["source_url"] for r in inventory)
    assert {"FuncCode", "BiKA", "Embedded_RISC_V", "IEDG", "RustIsing"} <= {
        r["lead"] for r in inventory
    }


def test_adaptation_actual_path(tmp_path, work):
    """SCENARIO-REPORT-9828-ADAPT: time actual V830 training and read-only guard bundle."""
    result = d.adapt(work, tmp_path)
    assert result["updates"] == 90 and result["completed_blocks"] == 15
    assert result["readback_exact"] and result["noninterference"]
    assert result["test_label_access_count"] == 0
    assert {t["key"] for t in result["guard_tracks"]} == {
        "replay",
        "mechanism",
        "safer",
        "eprocess",
    }
    assert "guard_bundle" in result["component_clocks_s"]
    assert result["individual_paper_cost_s"] is None


def test_worker_adapter_and_measure(tmp_path, monkeypatch, work):
    """SCENARIO-REPORT-9828-LIVE: configure retained engine without changing its module."""
    before = d.base.CLI

    def fake_worker(current, raw, process):
        assert d.base.CLI == d.CLI and d.base.predict is d.predict
        return dict(error=None, gpu_telemetry=[dict(experiment_id=9815)], telemetry_complete=True)

    monkeypatch.setattr(d.base, "worker", fake_worker)
    monkeypatch.setattr(d, "telemetry", lambda gpu: dict(status="measured", index=1))
    result = d.worker(work, tmp_path, 0)
    assert result["gpu_telemetry"][0]["experiment_id"] == 9828
    assert result["gpu_telemetry"][-1]["stage"] == "after_unload"
    assert d.base.CLI == before
    monkeypatch.setattr(d.base, "measure", lambda *a: [dict(ok=True)])
    assert d.measure(work, tmp_path, 999999999.0) == [dict(ok=True)]


def test_telemetry_success_failure(monkeypatch):
    """SCENARIO-REPORT-9828-LIVE: record measured utilization or explicit absence."""
    monkeypatch.setattr(d, "memory_telemetry", lambda gpu: dict(status="measured"))
    monkeypatch.setattr(d.subprocess, "check_output", lambda *a, **kw: "37, 220.5, 61\n")
    assert d.telemetry(1)["utilization_gpu_pct"] == 37.0

    def fail(*a, **kw):
        raise OSError("absent")

    monkeypatch.setattr(d.subprocess, "check_output", fail)
    assert d.telemetry(1)["status"] == "unavailable"


def test_qualification_and_health(tmp_path, monkeypatch):
    """SCENARIO-REPORT-9828-GATES: AST consumers and health results have separate roles."""

    def qualify(*args):
        assert d.base.OWNED == d.OWNED and d.base.TEST == d.TEST
        return [dict(name="owned_pytest", passed=True)], dict(percent_covered=100.0)

    monkeypatch.setattr(d.base, "qualify", qualify)
    assert d.qualify(tmp_path)[1]["percent_covered"] == 100.0

    def command(name, argv, raw, timeout):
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

    monkeypatch.setattr(d, "command", command)
    h = d.health_run(tmp_path / "health", 0.01)
    assert not h["affects_gate"] and h["failed"] and h["timeouts"]


def test_publication_replay_and_tamper(tmp_path, work):
    """SCENARIO-REPORT-9828-GATES: cold replay authenticates sidecars and recomputes gates."""
    runs, adaptation, checks, cov = fixture_artifact(work)
    for index, run in enumerate(runs):
        retained = tmp_path / f"runtime-{index}.json"
        d.atomic_json(retained, run)
        run["runtime_reference"] = d.ref(retained)
    health = dict(
        ran=[], passed=[], failed=["historical"], timeouts=[], wall_time_s=0.0, affects_gate=False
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
    assert value["honest_verdict"] == "complete_positive_v830_qa_complete_cost"
    path = tmp_path / "artifact.json"
    d.publish(path, value)
    assert d.replay(path)["passed"]
    for key, bad in [
        ("max_cross_process_prob_diff", 0.1),
        ("exact_expected_match_rate", 0.5),
        ("service_cost_ready_score", 0),
        ("external_hardware_operation_map", []),
    ]:
        mutated = deepcopy(value)
        mutated[key] = bad
        d.publish(path, mutated)
        assert not d.replay(path)["passed"]
    broken = deepcopy(value)
    broken["measurement_reference"]["sha256"] = "bad"
    d.publish(path, broken)
    assert not d.replay(path)["passed"]
    value["duration_s"] = -1.0
    d.atomic_json(path, value)
    assert not d.replay(path)["passed"]
    value = d.build(
        work, runs, adaptation, [], cov, health, {}, d.time.monotonic(), "20261205", tmp_path
    )
    d.publish(path, value)
    assert value["verdict_class"] == "null" and d.replay(path)["passed"]


def test_main_routing(tmp_path, monkeypatch, work):
    """SCENARIO-REPORT-9828-GATES: all CLI modes and current gates execute."""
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
    monkeypatch.setattr(d, "verifier_check", lambda c: c)
    path = tmp_path / "output.json"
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
