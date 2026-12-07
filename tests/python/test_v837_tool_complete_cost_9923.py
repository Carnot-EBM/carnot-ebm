"""REQ-COST-9923-1 through REQ-COST-9923-5: native costs and sealed evidence."""

from copy import deepcopy
import json
from pathlib import Path
import runpy
import sys
from types import SimpleNamespace

import numpy as np
import pytest

from carnot.reporting import tool_complete_cost_9923 as d


@pytest.fixture(scope="module")
def work():
    return d.source(d.ROOT)


def evidence(work):
    runs = []
    for process in range(3):
        rows = []
        for item in work["panel"]:
            item_id = item["item_id"]
            probabilities, decisions = d.predict(work, work["test_features"][len(rows)]["features"])
            rows.append(
                dict(
                    item_id=item_id,
                    process=process,
                    probabilities=probabilities,
                    decisions=decisions,
                    token_localization=deepcopy(work["expected_tokens"][item_id]),
                    features=work["test_features"][len(rows)]["features"],
                    component_clocks_s=dict(
                        preparation=1.0,
                        inference=8.0,
                        statistics=1.0,
                        item_heads=1.0,
                        localization=1.0,
                        validation=1.0,
                        artifact_write=1.0,
                    ),
                    complete_clock_s=14.0,
                    uncached_preparation_s=2.0,
                    reused_preparation_s=3.0,
                    prep_tensor_equal=True,
                    cache_key="hash",
                    tensor_sha256="hash",
                )
            )
        phases = {
            name: [
                d.span(
                    float(process * len(d.PHASES) + i),
                    float(process * len(d.PHASES) + i + 1),
                    process + 10,
                )
            ]
            for i, name in enumerate(d.PHASES)
        }
        runs.append(
            dict(
                process=process,
                pid=process + 10,
                rows=rows,
                error=None,
                forward_count=200,
                model_load_s=2.0,
                cache_construction_s=1.0,
                phase_timings_s=phases,
                gpu_telemetry=[
                    dict(
                        status="measured",
                        task_id=d.TASK,
                        concurrent_model_count=1,
                        runner_selection=d.RUNNER,
                        pid=process + 10,
                        uuid="GPU-test",
                        used_mb=16000,
                        free_mb=8000,
                        utilization_gpu_pct=50,
                        power_w=100,
                        temperature_c=40,
                    )
                ],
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
        state_reference={},
        guard_tracks=dict(
            v837=dict(
                non_interfering=True,
                tracks=[dict(key=k) for k in ("kan_cl", "ds_cp", "bcea", "cw_conformal")],
            )
        ),
    )
    checks = [dict(name=name, passed=True) for name in d.REQUIRED]
    coverage = dict(percent_covered=100.0, excluded=0, per_file=[dict(statements=1, missing=[])])
    return runs, adaptation, checks, coverage


def test_source_and_native_heads(work):
    """REQ-COST-9923-1: sealed item, token and span predictions need no labels."""
    assert len(work["panel"]) == 100
    assert [r["selection_order"] for r in work["panel"]] == list(range(600, 700))
    assert all(r["static_role"] == "TEST300" for r in work["panel"])
    for row in work["test_features"]:
        p, decisions = d.predict(work, row["features"])
        assert p == pytest.approx(work["expected"][row["item_id"]], abs=1e-12)
        assert decisions == work["expected_decisions"][row["item_id"]]
    assert all(v["local_speedup_claim"] is False for v in d.external_map())


def test_phases_scores_and_no_timing_gate(work):
    """SCENARIO-COST-9923-1: drift fails; slower reuse and unhealthy history do not."""
    runs, adaptation, checks, cov = evidence(work)
    assert d.phase_valid(runs[0]["phase_timings_s"])
    assert not d.phase_valid({})
    assert not d.phase_valid({n: [d.span(0.0, 1.0, 1)] for n in d.PHASES})
    with pytest.raises(ValueError):
        d.span(2.0, 1.0, 1)
    assert all(d.scores(work, runs, adaptation, checks, cov).values())
    assert not any(d.scores(work, runs, adaptation, [], cov).values())
    assert not any(d.scores(work, runs, adaptation, checks, {}).values())
    assert d.reductions(work, runs)["prep_reuse_max_abs_diff"] == 0.0
    runs[1]["rows"][0]["probabilities"][
        next(iter(work["expected"][work["panel"][0]["item_id"]]))
    ] += 0.01
    assert not d.scores(work, runs, adaptation, checks, cov)["service_cost_ready_score"]
    runs, adaptation, checks, cov = evidence(work)
    runs[0]["gpu_telemetry"][0]["status"] = "unavailable"
    assert not d.scores(work, runs, adaptation, checks, cov)["service_cost_ready_score"]
    adaptation["completed_blocks"] = 11
    assert not d.scores(work, runs, adaptation, checks, cov)["adaptation_cost_ready_score"]
    assert not d.reductions(work, [])["native_decision_parity_rate"]


def test_artifact_identity_before_publication(work, tmp_path):
    """REQ-COST-9923-5: exact milestone, task and integer experiment identity."""
    runs, adaptation, checks, cov = evidence(work)
    measurement = tmp_path / "measurements.json"
    d.atomic_json(measurement, dict(runs=runs, adaptation=adaptation))
    value = d.build(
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
        dict(started_utc="start", ended_utc="end", started_monotonic_s=0.0, ended_monotonic_s=10.0),
        "20261207",
        d.ref(measurement),
    )
    assert value["milestone"] == "2026.12.837"
    assert value["task_id"] == "exp9923-tool-complete-cost"
    assert type(value["experiment_id"]) is int and value["experiment_id"] == 9923
    assert value["cost_inventory_ready_score"] == 1
    assert value["honest_verdict"] == "complete_positive_v837_tool_complete_cost"
    path = tmp_path / "candidate.json"
    d.publish(path, value)
    assert d.replay(path)["passed"]
    value["process_count"] = 2
    d.publish(path, value)
    assert not d.replay(path)["passed"]
    path.write_text("{}")
    assert not d.replay(path)["passed"]


def test_released_adaptation(work, tmp_path):
    """REQ-COST-9923-3: actual learning and guards use released TRAIN360 only."""
    value = d.adapt(work, tmp_path)
    assert value["completed_blocks"] == 12
    assert value["readback_exact"] and value["noninterference"]
    assert value["test300_label_access_count"] == 0
    assert {"kan_cl", "ds_cp", "bcea", "cw_conformal"} == {
        t["key"] for t in value["guard_tracks"]["v837"]["tracks"]
    }
    with pytest.raises(ValueError):
        d.released_labels(work, work["panel"], "TEST300")


def test_localization_and_preparation(work, monkeypatch):
    """REQ-COST-9923-2: pinned tensors and native token/window outputs agree."""
    item = work["panel"][0]
    monkeypatch.setattr(d.native, "prepare", lambda *a: None)
    tensors = d.prepare(None, item, work)
    assert all(len(t) == 512 for t in tensors.values())
    key = d.cache_key(item, work)
    cache = {key: dict(tensors=tensors, sha256=d.canonical_hash(tensors))}
    assert d.reused(cache, item, work) == tensors
    cache[key]["tensors"]["cond"][0] += 1
    with pytest.raises(ValueError, match="tensor_cache_drift"):
        d.reused(cache, item, work)
    trace_ref = (
        next(r for r in work["source_references"] if r["path"].endswith("traces.json"))
        if any(r["path"].endswith("traces.json") for r in work["source_references"])
        else None
    )
    static_artifact = d.read(
        dict(
            path=str(d.ROOT / next(k for k in d.PINS if "9920" in k)),
            sha256=next(v for k, v in d.PINS.items() if "9920" in k),
        )
    )
    traces = d.read(trace_ref or static_artifact["source_references"]["traces"])["rows"]
    trace = next(t for t in traces if t["item_id"] == item["item_id"])
    assert d.localize(work, trace) == work["expected_tokens"][item["item_id"]]


def fake_worker(work, monkeypatch, tmp_path, process=0, fail=False):
    item = work["panel"][0]
    tiny = deepcopy(work)
    tiny["panel"] = [dict(item, item_id=item["item_id"])] * 25
    tiny["deadline"] = float("inf")
    model = SimpleNamespace(
        metadata={"general.architecture": "qwen35"},
        token_eos=lambda: work["pad_token_id"],
        close=lambda: None,
        reset=lambda: None,
        eval=lambda tokens: None,
        scores=np.zeros((512, 4), dtype=np.float32),
        _ctx=SimpleNamespace(ctx=None),
    )

    def load(**kwargs):
        if fail:
            raise RuntimeError("simulated load error")
        return model

    binding = SimpleNamespace(
        Llama=load,
        llama_supports_gpu_offload=lambda: True,
        llama_get_memory=lambda ctx: None,
        llama_memory_clear=lambda *a: None,
    )
    monkeypatch.setitem(sys.modules, "llama_cpp", binding)
    lease = SimpleNamespace(
        owner_receipt=lambda: dict(task_id=d.TASK),
        transition=lambda *a, **k: None,
        heartbeat=lambda: None,
        release=lambda: dict(released=True),
        close=lambda: None,
        document={"phase": "inferencing"},
    )
    monkeypatch.setattr(d, "GpuLease", SimpleNamespace(acquire=lambda **kwargs: lease))
    monkeypatch.setattr(
        d,
        "telemetry",
        lambda: dict(
            status="measured",
            free_mb=24000,
            used_mb=4,
            uuid="GPU-test",
            pid=d.os.getpid(),
            task_id=d.TASK,
        ),
    )
    monkeypatch.setattr(d.native, "prepare", lambda *a: None)
    monkeypatch.setattr(d.admission, "features", lambda *a: work["test_features"][0]["features"])
    monkeypatch.setattr(d.native, "token_trace", lambda *a: {})
    monkeypatch.setattr(d.native, "token_offsets", lambda *a: [])
    monkeypatch.setattr(d, "localize", lambda *a: work["expected_tokens"][item["item_id"]])
    for k, v in work["config"]["env_vars"].items():
        monkeypatch.setenv(k, v)
    return d.worker(tiny, tmp_path, process)


@pytest.mark.parametrize("process,fail", [(0, False), (1, False), (2, True)])
def test_worker_lifecycle(work, monkeypatch, tmp_path, process, fail):
    """REQ-COST-9923-1: each process owns one model, padded calls and lease release."""
    value = fake_worker(work, monkeypatch, tmp_path, process, fail)
    assert (value["error"] is not None) == fail
    assert value["forward_count"] == (0 if fail else 50)
    assert value["lease_release"]["released"]
    assert d.phase_valid(value["phase_timings_s"])
    assert (tmp_path / "runtime.json").exists()


def test_delegated_checks(work, monkeypatch, tmp_path):
    """REQ-COST-9923-4: shared supervisors retain the owned scope and deadlines."""
    monkeypatch.setattr(d.online, "command", lambda *a: dict(passed=True))
    assert d.command("test", [], tmp_path, 1.0)["passed"]

    def supervisor(*args):
        assert d.base.identity()["task_id"] == d.TASK
        return []

    monkeypatch.setattr(d.base, "measure", supervisor)
    assert d.measure(work, tmp_path, 1.0) == []
    monkeypatch.setattr(d.base, "qualify", lambda *a: ([], {}))
    assert d.qualify(tmp_path) == ([], {})
    monkeypatch.setattr(d.base, "health_run", lambda *a: dict(affects_gate=False))
    assert not d.health_run(tmp_path, 1.0)["affects_gate"]
    monkeypatch.setattr(d.qa, "telemetry", lambda *a: dict(status="unavailable"))
    assert d.telemetry()["task_id"] == d.TASK


def test_cli_branches(work, monkeypatch, tmp_path):
    """REQ-COST-9923-4: CLI gates precede canonical publication, including cold replay."""
    monkeypatch.setattr(d, "replay", lambda p: dict(passed=True))
    assert d.main(["--replay", str(tmp_path)]) == 0
    d.atomic_json(tmp_path / "work.json", dict(process=0))
    monkeypatch.setattr(d, "worker", lambda *a: dict(error=None))
    assert d.main(["--worker", str(tmp_path)]) == 0
    with pytest.raises(SystemExit):
        d.main(["--date", "20261206"])
    runs, adaptation, checks, cov = evidence(work)
    monkeypatch.setattr(d, "source", lambda root: deepcopy(work))
    monkeypatch.setattr(d, "qualify", lambda *a: (deepcopy(checks), cov))
    monkeypatch.setattr(d, "measure", lambda *a: deepcopy(runs))
    monkeypatch.setattr(d, "adapt", lambda *a: adaptation)
    monkeypatch.setattr(
        d,
        "health_run",
        lambda *a: dict(
            ran=[], passed=[], failed=[], timeouts=[], wall_time_s=0.0, affects_gate=False
        ),
    )
    monkeypatch.setattr(d, "command", lambda name, *a: dict(name=name, passed=True))
    monkeypatch.setattr(d.online, "verifier_check", lambda r: dict(r, max_severity=0))
    output = tmp_path / "final.json"
    assert d.main(["--date", "20261207", "--output", str(output)]) == 0
    assert json.loads(output.read_bytes())["milestone"] == "2026.12.837"
    monkeypatch.setattr(d, "main", lambda: 0)
    monkeypatch.setattr(sys, "argv", [d.CLI])
    with pytest.raises(SystemExit) as error:
        runpy.run_path(str(d.ROOT / d.CLI), run_name="__main__")
    assert error.value.code == 0


def test_token_window_drift_and_cache_boundary(work, monkeypatch):
    """REQ-COST-9923-1/2: all token outputs, bounds and content pins matter."""
    runs, adaptation, checks, cov = evidence(work)
    row = runs[1]["rows"][0]
    arm = next(iter(row["token_localization"]))
    row["token_localization"][arm]["windows"][0]["score"] += 0.001
    assert d.reductions(work, runs)["max_cross_process_token_diff"] > 0
    assert d.reductions(work, runs)["native_max_abs_token_diff"] > 0
    assert d.scores(work, runs, adaptation, checks, cov)["service_cost_ready_score"] == 0
    monkeypatch.setattr(d.native, "prepare", lambda *a: None)
    item = work["panel"][0]
    tensors = d.prepare(None, item, work)
    key = d.cache_key(item, work)
    bad = dict(tensors=dict(tensors, cond=[1]), sha256="")
    bad["sha256"] = d.canonical_hash(bad["tensors"])
    with pytest.raises(ValueError, match="invalid_cached_tensors"):
        d.reused({key: bad}, item, work)
    assert key != d.cache_key(dict(item, answer=item["answer"] + "changed"), work)
    monkeypatch.setattr(d.qa, "telemetry", lambda *a: dict(status="unavailable"))
    assert d.telemetry()["gpu_monitor_available"] is False


def test_exact_amortization_and_guard_inventory(work):
    """REQ-COST-9923-3: observed shard accounting includes separately timed cache cost."""
    runs, adaptation, checks, cov = evidence(work)
    result = d.summaries(runs, adaptation)
    for run, row in zip(
        runs, result["persistent_model_amortization_summary"]["observed_shards"], strict=True
    ):
        assert row["service_sum_s"] == sum(r["complete_clock_s"] for r in run["rows"])
        assert (
            row["resident_total_s"]
            == row["service_sum_s"] + run["model_load_s"] + row["charged_cache_construction_s"]
        )
        assert (
            row["cold_counterfactual_total_s"]
            == row["service_sum_s"]
            + len(run["rows"]) * run["model_load_s"]
            + row["charged_cache_construction_s"]
        )
        assert row["saved_load_s"] == (len(run["rows"]) - 1) * run["model_load_s"]
    assert len(work["fitted"]["heads"]) == 17
    assert len(work["fitted"]["token_heads"]) == 4
    assert d.span(0.0, 1.0, 1)["task_id"] == "exp9923-tool-complete-cost"
