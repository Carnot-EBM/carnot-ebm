"""REQ-COST-9961-1 through REQ-COST-9961-5: sealed service and evidence gates."""

from copy import deepcopy
import json
from pathlib import Path
import runpy
import sys
import time
from types import SimpleNamespace

import numpy as np
import pytest

from carnot.reporting import mmlupro_complete_cost_9961 as d


@pytest.fixture(scope="module")
def work():
    return d.source(d.ROOT)


def evidence(work):
    runs = []
    for process in range(3):
        rows = []
        for item, feature in zip(work["panel"], work["test_features"], strict=True):
            p, decisions = d.predict(work, feature["features"], item["evidence_length_tertile"])
            rows.append(
                dict(
                    item_id=item["item_id"],
                    process=process,
                    probabilities=p,
                    decisions=decisions,
                    features=feature["features"],
                    token_localization={},
                    component_clocks_s=dict(
                        preparation=1.0,
                        inference=8.0,
                        statistics=1.0,
                        item_heads=1.0,
                        localization=0.0,
                        output=1.0,
                    ),
                    complete_clock_s=12.0,
                    uncached_preparation_s=2.0,
                    reused_preparation_s=3.0,
                    prep_tensor_equal=True,
                    cache_key="hash",
                    tensor_sha256="hash",
                )
            )
        runs.append(
            dict(
                process=process,
                pid=10 + process,
                rows=rows,
                error=None,
                generated_tokens=0,
                test300_label_access_count=0,
                task_id=d.TASK,
                experiment_id=9961,
                forward_count=200,
                model_load_s=2.0,
                cache_construction_s=1.0,
                phase_timings_s={
                    n: [d.span(float(process * 20 + i), float(process * 20 + i + 1), 10 + process)]
                    for i, n in enumerate(d.PHASES)
                },
                gpu_telemetry=[
                    dict(status="measured", task_id=d.TASK, experiment_id=9961, pid=10 + process)
                ],
                gpu_monitor_available=True,
                lease_owner=dict(task_id=d.TASK),
                lease_release=dict(released=True),
                runner_selection=d.RUNNER,
                concurrent_model_count=1,
                loaded_model=work["native_references"][0],
                prep_arm="reused" if process == 1 else "uncached",
            )
        )
    adaptation = dict(
        completed_blocks=12,
        test300_label_access_count=0,
        readback_exact=True,
        noninterference=True,
        component_clocks_s=dict(learning=4.0, guards=1.0),
        complete_clock_s=5.0,
        guard_names=["HG-CRC", "CSA", "ConfigShift", "KAN-CL", "Corrupted-Feedback OCP"],
        state_reference={},
    )
    checks = [dict(name=n, passed=True) for n in d.REQUIRED]
    cov = dict(percent_covered=100.0, excluded=0, per_file=[dict(statements=1, missing=[])])
    return runs, adaptation, checks, cov


def artifact(work, tmp_path):
    runs, adaptation, checks, cov = evidence(work)
    path = tmp_path / "measurements.json"
    d.atomic_json(path, dict(runs=runs, adaptation=adaptation))
    phases = {n: [d.span(float(i), float(i + 1), 999)] for i, n in enumerate(d.PHASES)}
    journal = {n: [] for n in d.PHASES}
    for name, group in phases.items():
        d.record(tmp_path, journal, name, group[0])
    return d.build(
        work,
        runs,
        adaptation,
        checks,
        cov,
        dict(
            ran=[],
            passed=[],
            failed=["historical"],
            timeouts=[],
            wall_time_s=1.0,
            affects_gate=False,
        ),
        {n: [d.span(float(i), float(i + 1), 999)] for i, n in enumerate(d.PHASES)},
        dict(started_utc="start", ended_utc="end", started_monotonic_s=0.0, ended_monotonic_s=20.0),
        "20261208",
        d.ref(path),
    )


def test_source_and_all_native_heads(work):
    """REQ-COST-9961-1: all 21 sealed item heads agree without labels."""
    assert len(work["panel"]) == 100 and len(work["fitted"]["heads"]) == 21
    assert [r["selection_order"] for r in work["panel"]] == list(range(600, 700))
    assert all(r["static_role"] == "TEST300" for r in work["panel"])
    for item, f in zip(work["panel"], work["test_features"], strict=True):
        p, decisions = d.predict(work, f["features"], item["evidence_length_tertile"])
        assert p == pytest.approx(work["expected"][item["item_id"]], abs=1e-12)
        assert decisions == work["expected_decisions"][item["item_id"]]
    assert all(not r["local_speedup_claim"] for r in d.external_map())


def test_identity_before_canonical_publication(work, tmp_path):
    """REQ-COST-9961-5: exact identity is asserted before canonical publication."""
    value = artifact(work, tmp_path)
    assert value["milestone"] == "2026.12.840"
    assert value["task_id"] == "exp9961-mmlupro-complete-cost"
    assert type(value["experiment_id"]) is int and value["experiment_id"] == 9961
    assert value["cost_inventory_ready_score"] == 1
    assert value["honest_verdict"] == "complete_positive_v840_mmlupro_complete_cost"
    path = tmp_path / "candidate.json"
    d.publish(path, value)
    assert d.replay(path)["passed"]
    value["process_count"] = 2
    d.publish(path, value)
    assert not d.replay(path)["passed"]
    path.write_text("{}")
    assert not d.replay(path)["passed"]


def test_safety_gates_and_timing_is_descriptive(work):
    """SCENARIO-COST-9961-1: no evidence fails; timings and health are not gates."""
    runs, adapt, checks, cov = evidence(work)
    assert all(d.scores(work, runs, adapt, checks, cov).values())
    assert not any(d.scores(work, runs, adapt, [], cov).values())
    assert not any(d.scores(work, runs, adapt, checks, {}).values())
    assert not d.phase_valid({})
    assert not d.phase_valid({n: [d.span(0.0, 1.0, 1)] for n in d.PHASES})
    with pytest.raises(ValueError):
        d.span(2.0, 1.0, 1)
    for mutate in [
        lambda r: r[0].update(gpu_monitor_available=False),
        lambda r: r[0]["gpu_telemetry"][0].update(task_id="wrong"),
        lambda r: r[0].update(forward_count=198),
        lambda r: r[1]["rows"][0]["probabilities"].update(length_only=0.123),
        lambda r: r[0]["rows"][0].update(prep_tensor_equal=False),
    ]:
        altered = deepcopy(runs)
        mutate(altered)
        assert not d.scores(work, altered, adapt, checks, cov)["service_cost_ready_score"]
    adapt["completed_blocks"] = 11
    assert not d.scores(work, runs, adapt, checks, cov)["adaptation_cost_ready_score"]
    assert d.reductions(work, [])["native_decision_parity_rate"] == 0.0


def test_preparation_and_feature_adapter(work, monkeypatch):
    """REQ-COST-9961-2: native alignment and cache content remain mandatory."""
    item = work["panel"][0]
    model = SimpleNamespace()

    def fake_prepare(model, row):
        row["tokens_cond"] = [1] * row["answer_end"]
        row["tokens_uncond"] = [1] * row["answer_end_uncond"]

    monkeypatch.setattr(d.native, "prepare", fake_prepare)
    tensors = d.prepare(model, item, work)
    assert all(len(v) == 512 for v in tensors.values())
    key = d.cache_key(item, work)
    entry = dict(tensors=tensors, sha256=d.canonical_hash(tensors))
    assert d.reused({key: entry}, item, work) == tensors
    bad = deepcopy(entry)
    bad["tensors"]["cond"][0] += 1
    with pytest.raises(ValueError):
        d.reused({key: bad}, item, work)
    bad = dict(tensors=dict(cond=[1], uncond=[1]))
    bad["sha256"] = d.canonical_hash(bad["tensors"])
    with pytest.raises(ValueError):
        d.reused({key: bad}, item, work)
    assert key != d.cache_key(dict(item, claim="changed"), work)
    rng = np.random.default_rng(9961)
    f = d.features(rng.normal(size=(4, 10)), rng.normal(size=(4, 10)), [1, 2, 3])
    assert len(f["semantic_residual_energy"]) == 7
    assert len(f["semantic_residual_prob_control"]) == 7


def test_released_adaptation(work, tmp_path):
    """REQ-COST-9961-3: actual updates and named guards use released TRAIN360."""
    result = d.adapt(work, tmp_path)
    assert result["completed_blocks"] == 12
    assert result["readback_exact"] and result["noninterference"]
    assert result["test300_label_access_count"] == 0
    assert set(result["guard_names"]) == {
        "HG-CRC",
        "CSA",
        "ConfigShift",
        "KAN-CL",
        "Corrupted-Feedback OCP",
    }
    with pytest.raises(ValueError):
        d.released_labels(work, work["panel"], "TEST300")


def test_worker_adapters(work, monkeypatch, tmp_path):
    """REQ-COST-9961-1: the reused supervisor receives only V840 operations."""

    def run(w, raw, process):
        assert d.reference.TASK == d.TASK and d.reference.SUBSTRATE == d.SUBSTRATE
        assert d.reference.prepare is d.prepare
        for item, f in zip(w["panel"], w["test_features"], strict=True):
            assert (
                d.reference.predict(w, f["features"])[1] == w["expected_decisions"][item["item_id"]]
            )
        assert d.reference.native.token_offsets(None, [], "") == []
        assert d.reference.native.token_trace({}, [], [], {}) == {}
        assert d.reference.localize(w, {}) == {}
        return dict(experiment_id=9923, error=None)

    monkeypatch.setattr(d.reference, "worker", run)
    result = d.worker(work, tmp_path, 0)
    assert result["experiment_id"] == 9961
    monkeypatch.setattr(d.gpu, "telemetry", lambda *a: dict(status="unavailable"))
    assert d.telemetry()["gpu_monitor_available"] is False
    assert d.telemetry()["task_id"] == d.TASK


def test_supervisors_and_append_only_journal(work, monkeypatch, tmp_path):
    """REQ-COST-9961-4: owned scope, fresh CLI, health isolation and monotonic spans."""
    monkeypatch.setattr(d.online, "command", lambda *a: dict(passed=True))
    assert d.command("probe", [], tmp_path, 1.0)["passed"]
    monkeypatch.setattr(d.supervisor, "measure", lambda *a: [])
    assert d.measure(work, tmp_path, 1.0) == []
    monkeypatch.setattr(d.supervisor, "qualify", lambda *a: ([], {}))
    assert d.qualify(tmp_path) == ([], {})
    monkeypatch.setattr(d.supervisor, "health_run", lambda *a: dict(affects_gate=False))
    assert not d.health_run(tmp_path, 1.0)["affects_gate"]
    phases = {n: [] for n in d.PHASES}
    d.record(tmp_path, phases, "setup", d.span(0.0, 1.0, 1))
    before = (tmp_path / "phase_timings.jsonl").read_bytes()
    d.record(tmp_path, phases, "inference", d.span(1.0, 2.0, 1))
    assert (tmp_path / "phase_timings.jsonl").read_bytes().startswith(before)
    assert d.phase_valid(phases)
    with pytest.raises(ValueError):
        d.record(tmp_path, phases, "checks", d.span(0.5, 0.8, 1))


def test_cli_paths(work, monkeypatch, tmp_path):
    """REQ-COST-9961-4: gates and cold replay run before canonical publication."""
    monkeypatch.setattr(d, "replay", lambda p: dict(passed=True))
    assert d.main(["--replay", str(tmp_path)]) == 0
    d.atomic_json(tmp_path / "work.json", dict(process=0))
    monkeypatch.setattr(d, "worker", lambda *a: dict(error=None))
    assert d.main(["--worker", str(tmp_path)]) == 0
    with pytest.raises(SystemExit):
        d.main(["--date", "20261206"])
    runs, adapt, checks, cov = evidence(work)
    monkeypatch.setattr(d, "source", lambda *a: deepcopy(work))

    def measured(*args):
        copy = deepcopy(runs)
        for run in copy:
            now = time.monotonic()
            run["phase_timings_s"] = {n: [] for n in d.PHASES}
            run["phase_timings_s"]["inference"] = [d.span(now, now, run["pid"])]
        return copy

    monkeypatch.setattr(d, "measure", measured)
    monkeypatch.setattr(d, "adapt", lambda *a: adapt)
    monkeypatch.setattr(d, "qualify", lambda *a: (deepcopy(checks), cov))
    monkeypatch.setattr(d, "health_run", lambda *a: dict(affects_gate=False))
    monkeypatch.setattr(d, "command", lambda name, *a: dict(name=name, passed=True))
    monkeypatch.setattr(d, "verifier_check", lambda r: dict(r, max_severity=0))
    output = tmp_path / "final.json"
    assert d.main(["--output", str(output)]) == 0
    value = json.loads(output.read_bytes())
    assert value["milestone"] == "2026.12.840"
    assert (
        value["task_timestamps"]["started_monotonic_s"]
        <= value["task_timestamps"]["ended_monotonic_s"]
    )
    monkeypatch.setattr(d, "main", lambda: 0)
    monkeypatch.setattr(sys, "argv", [d.CLI])
    with pytest.raises(SystemExit) as error:
        runpy.run_path(str(d.ROOT / d.CLI), run_name="__main__")
    assert error.value.code == 0


@pytest.mark.parametrize(
    "severity,exit_code,flags,passed",
    [
        (-1, 0, [], True),
        (0, 1, [dict(severity="info")], True),
        (1, 1, [dict(severity="warning")], False),
        (2, 1, [dict(severity="critical")], False),
        (-1, 2, [], False),
    ],
)
def test_unified_v840_verifier(tmp_path, severity, exit_code, flags, passed):
    """SCENARIO-COST-9961-3: clean sentinel and info-only both pass; severe fails."""
    path = tmp_path / "verifier.json"
    path.write_text(
        json.dumps(dict(reports=[dict(loaded=True, max_severity=severity, flags=flags)]))
    )
    receipt = dict(stdout_reference=dict(path=str(path)), timed_out=False, exit_code=exit_code)
    assert d.verifier_check(receipt)["passed"] is passed
    receipt["timed_out"] = True
    assert not d.verifier_check(receipt)["passed"]
    path.write_text("{}")
    assert not d.verifier_check(receipt)["passed"]
