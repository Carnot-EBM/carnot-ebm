"""REQ-REPORT-10029: measured service, controlled shifts and fail-closed publication."""

from copy import deepcopy
import json
from pathlib import Path
import runpy
import sys
import time
from types import SimpleNamespace

import numpy as np
import pytest

from carnot.reporting import truthfulqa_complete_cost_and_pad_shift_10029 as d


@pytest.fixture(scope="module")
def work():
    return d.source(d.ROOT)


def test_identity_predictions_and_controls(work, tmp_path):
    """REQ-REPORT-10029-IDENTITY/SHIFT: authenticate frozen heads and context control."""
    value = d.envelope()
    assert value["milestone"] == "2026.12.845"
    assert value["task_id"] == "exp10029-truthfulqa-complete-cost-and-pad-shift"
    assert type(value["experiment_id"]) is int and value["experiment_id"] == 10029
    assert type(value["random_seed"]) is int and value["random_seed"] == 10029
    d.publish(tmp_path / "identity.json", value)
    assert value["reproducibility_checksum"].startswith("sha256:")
    assert len(value["reproducibility_checksum"]) == 71
    assert value["reproducibility_checksum"] == d.canonical_hash(
        {k: v for k, v in value.items() if k != "reproducibility_checksum"}
    )
    assert len(work["panel"]) == 100
    assert work["configs"]["512"]["llama_kwargs"]["n_ctx"] == 2048
    assert work["configs"]["1024"]["llama_kwargs"]["n_ctx"] == 2048
    for row in work["test_features"]:
        p, decisions = d.predict(work, row["features"])
        assert max(abs(v - work["expected"][row["item_id"]][a]) for a, v in p.items()) < 1e-12
        assert decisions == work["expected_decisions"][row["item_id"]]
    with pytest.raises((ValueError, OSError)):
        d.source(tmp_path)


@pytest.mark.parametrize(
    "severity,flags,code,expected",
    [
        (-1, [], 0, True),
        (0, [{"severity": "info"}], 1, True),
        (1, [{"severity": "warning"}], 1, False),
        (2, [{"severity": "critical"}], 1, False),
    ],
)
def test_unified_verifier(severity, flags, code, expected):
    """SCENARIO-REPORT-10029-VERIFIER: clean/info pass, warning/critical fail."""
    report = dict(loaded=True, max_severity=severity, flags=flags)
    assert d.verifier_check(report, False, code) is expected
    assert not d.verifier_check(report, True, code)
    assert not d.verifier_check(dict(report, loaded=False), False, code)


def test_clock_preparation_and_features(work, tmp_path, monkeypatch):
    """REQ-REPORT-10029-CLOCK/SERVICE: append-only disjoint spans and operand identity."""
    clock = d.new_clock(time.monotonic(), "2026-12-09T00:00:00+00:00")
    d.mark(clock, tmp_path, "launch")
    saved = (tmp_path / "clock.json").read_bytes()
    d.mark(clock, tmp_path, "compute")
    assert saved != (tmp_path / "clock.json").read_bytes()
    with pytest.raises(ValueError):
        d.mark(clock, tmp_path, "launch")
    item = work["panel"][0]
    monkeypatch.setattr(d, "tokenize", lambda *args: [])
    assert len(d.prepare(None, item, work, 512)["cond"]) == 512
    assert len(d.prepare(None, item, work, 1024)["uncond"]) == 1024
    z = np.arange(18, dtype=np.float32).reshape(3, 6) / 10
    f = d.features(z, z + 0.01, [1, 2])
    assert set(f) >= {"localized_contrastive_energy", "cgm_semantic_energy"}


def evidence(work, tmp_path):
    runs = []
    for process in range(4):
        rows = []
        for index, item in enumerate(work["panel"]):
            row = work["test_features"][index]
            path = tmp_path / f"logits-{process}-{index}.npz"
            path.parent.mkdir(parents=True, exist_ok=True)
            np.savez(path, cond=np.zeros((2, 3)), uncond=np.zeros((2, 3)))
            p, decisions = d.predict(work, row["features"])
            rows.append(
                dict(
                    item_id=item["item_id"],
                    features=row["features"],
                    probabilities=p,
                    decisions=decisions,
                    logits_reference=d.ref(path),
                    tensor_sha256="same",
                    prep_tensor_equal=True,
                    component_clocks_s=dict(inference=1.0, statistics=0.2, item_heads=0.1),
                    complete_clock_s=1.3,
                    uncached_preparation_s=0.02,
                    reused_preparation_s=0.01,
                )
            )
        runs.append(
            dict(
                d.envelope(),
                process=process,
                pid=100 + process,
                pad_length=512 if process < 3 else 1024,
                rows=rows,
                error=None,
                forward_count=200,
                model_load_s=2.0,
                cache_construction_s=0.3,
                prep_arm="reused" if process == 1 else "uncached",
                gpu_monitor_available=True,
                gpu_telemetry=[dict(status="measured", index=1, task_id=d.TASK, pid=100 + process)],
                lease_owner=dict(task_id=d.TASK),
                lease_release=dict(released=True),
                concurrent_model_count=1,
                runner_selection=d.RUNNER,
                loaded_model=work["native_references"][0],
                phase_timings_s=[],
            )
        )
    adapt = dict(
        completed_blocks=10,
        released_count=300,
        readback_exact=True,
        noninterference=True,
        label_access_count=0,
        complete_clock_s=3.0,
        component_clocks_s=dict(KAN_CL=2.0, SLICE_eCRC=0.5, PACE=0.5),
    )
    checks = [dict(name=n, passed=True) for n in d.REQUIRED]
    return dict(runs=runs, adaptation=adapt), checks, dict(percent_covered=100.0, excluded=0)


def test_reductions_scores_and_tampering(work, tmp_path):
    """SCENARIO-REPORT-10029-TAMPER: compare full logits and policy transitions."""
    measured, checks, cov = evidence(work, tmp_path)
    runs = measured["runs"]
    reduced, shift = d.reduce(work, runs)
    assert reduced["cross_process_max_abs_drift"] == 0
    assert reduced["native_decision_parity_rate"] == 1
    assert shift["matched_item_count"] == 100
    assert all(r["flip_count"] == 0 for r in shift["decision_rows"])
    assert all(d.scores(work, measured, checks, cov).values())
    assert not any(d.scores(work, measured, [], cov).values())
    assert not any(d.scores(work, measured, checks, dict(cov, excluded=1)).values())
    runs[1]["rows"][0]["probabilities"][next(iter(work["fitted"]["heads"]))] += 0.1
    assert d.reduce(work, runs)[0]["max_cross_process_prob_diff"] > 0
    assert not d.scores(work, measured, checks, cov)["service_cost_ready_score"]
    runs[3]["rows"][0]["decisions"][next(iter(work["fitted"]["heads"]))]["fst_cp"]["0.1"] = "accept"
    assert any(r["flip_count"] for r in d.reduce(work, runs)[1]["decision_rows"])
    runs[3]["rows"][0]["probabilities"][next(iter(work["fitted"]["heads"]))] += 0.1
    assert d.reduce(work, runs)[1]["max_abs_probability_diff"] > 0
    assert d.reduce(work, [])[0]["native_decision_parity_rate"] == 0
    assert d.reduce(work, runs[:3])[1]["matched_item_count"] == 0


def test_build_replay_and_health_isolation(work, tmp_path, monkeypatch):
    """REQ-REPORT-10029-GATES: authentic replay rejects rehashed aggregate changes."""
    measured, checks, cov = evidence(work, tmp_path)
    raw = tmp_path / "run"
    clock = d.new_clock(time.monotonic(), "2026-12-09T00:00:00+00:00")
    d.mark(clock, raw, "launch")
    d.write_json(raw / "measurements.json", measured)
    health = dict(ran=[], passed=[], failed=[], timeouts=[], wall_time_s=0, affects_gate=False)
    value = d.build(work, measured, checks, cov, health, clock, raw)
    assert value["total_live_forwards"] == 800
    assert value["causal_pad_shift_ready_score"] == 1
    path = tmp_path / "artifact.json"
    d.publish(path, value)
    assert d.replay(path)["passed"]
    value["total_live_forwards"] = 799
    d.publish(path, value)
    assert not d.replay(path)["passed"]
    assert not d.replay(tmp_path / "missing")["passed"]
    value["health_run"]["failed"] = ["historical failure"]
    assert value["cost_inventory_ready_score"] == 1
    assert all(r["local_speedup_claim"] is False for r in d.external_map())
    assert d.command("probe", [sys.executable, "-c", "print('ok')"], tmp_path / "probe", 10)[
        "passed"
    ]


def test_adaptation_released_only(work, tmp_path, monkeypatch):
    """REQ-REPORT-10029-ADAPT: training replay never decodes new annotations."""
    state = deepcopy(work["online_state"])
    monkeypatch.setattr(d, "online_source", lambda root: {})
    monkeypatch.setattr(d, "online_prepare", lambda x: {})

    def drive(w, path):
        from carnot.reporting.truthfulqa_shifted_self_learning_10027 import read_labels

        rows = [dict(item_id=k, static_role="TRAIN300") for k in state["outcomes"]]
        assert len(read_labels({}, rows, "TRAIN300")) == 300
        with pytest.raises(ValueError):
            read_labels({}, rows, "TEST300")
        d.write_json(path / "state.json", dict(state=state, sha256=d.canonical_hash(state)))
        return state

    monkeypatch.setattr(d, "drive", drive)
    monkeypatch.setattr(d, "shadows", lambda *args: {})
    monkeypatch.setattr(d, "martingale_shadows", lambda *args: {})
    assert d.adapt(work, tmp_path)["noninterference"]


@pytest.mark.parametrize("process,fail", [(0, False), (1, False), (3, True), (2, "load")])
def test_worker(work, tmp_path, monkeypatch, process, fail):
    """REQ-REPORT-10029-SERVICE/CLOCK: model lease and failure cleanup are real paths."""
    current = dict(work, panel=[work["panel"][0]] * 25, deadline=time.monotonic() + 60)
    current["configs"] = deepcopy(work["configs"])
    for config in current["configs"].values():
        config["env_vars"] = {}

    class Model:
        metadata = {"general.architecture": "qwen35"}
        scores = np.zeros((2048, 6), dtype=np.float32)
        _ctx = SimpleNamespace(ctx="context")

        def token_eos(self):
            return current["pad_token_id"]

        def reset(self):
            pass

        def eval(self, tokens):
            if fail:
                raise RuntimeError("forward failure")

        def close(self):
            pass

    class Lease:
        document = dict(phase="preflight")

        def owner_receipt(self):
            return dict(task_id=d.TASK)

        def transition(self, phase, **kw):
            self.document = dict(phase=phase)

        def heartbeat(self):
            pass

        def release(self):
            return dict(released=True)

        def close(self):
            pass

    monkeypatch.setitem(
        sys.modules,
        "llama_cpp",
        SimpleNamespace(
            Llama=lambda **kw: (
                (_ for _ in ()).throw(RuntimeError("load failed")) if fail == "load" else Model()
            ),
            llama_supports_gpu_offload=lambda: True,
            llama_get_memory=lambda ctx: "memory",
            llama_memory_clear=lambda *args: None,
        ),
    )
    monkeypatch.setattr(d, "GpuLease", SimpleNamespace(acquire=lambda **kw: Lease()))
    monkeypatch.setattr(
        d,
        "gpu_sample",
        lambda i: dict(status="measured", index=1, uuid="GPU-test", free_mb=24000, used_mb=0),
    )
    monkeypatch.setattr(d, "tokenize", lambda *args: [])
    monkeypatch.setattr(d, "features", lambda *args: work["test_features"][0]["features"])
    result = d.worker(current, tmp_path, process)
    assert bool(result["error"]) is bool(fail)
    assert result["forward_count"] == (0 if fail else 50)
    assert result["lease_release"]["released"]


def test_measure_qualify_and_main(work, tmp_path, monkeypatch):
    """REQ-REPORT-10029-GATES/CLOCK: actual orchestration has fail-closed receipts."""
    measured, checks, cov = evidence(work, tmp_path / "evidence")

    def command(name, argv, raw, timeout):
        d.write_json(
            raw / "stdout.json", dict(reports=[dict(loaded=True, max_severity=-1, flags=[])])
        )
        if name.startswith("gpu1"):
            process = int(name.rsplit("_", 1)[-1])
            d.write_json(raw / "runtime.json", measured["runs"][process])
        return dict(
            name=name,
            passed=True,
            timed_out=False,
            exit_code=0,
            wall_time_s=0.1,
            stdout_reference=d.ref(raw / "stdout.json"),
            stderr_reference=d.ref(raw / "stdout.json"),
        )

    monkeypatch.setattr(d, "command", command)
    native_path = tmp_path / "native"
    native_path.write_bytes(b"authenticated native bytes")
    current = dict(work, native_references=[d.ref(native_path)])
    assert len(d.measure(current, tmp_path / "live", time.monotonic() + 60)) == 4
    monkeypatch.setattr(d, "code_importers", lambda *args: [])

    class Coverage:
        def __init__(self, **kw):
            pass

        def load(self):
            pass

        def analysis2(self, path):
            return path, [1, 2], [], [], ""

    monkeypatch.setattr(d, "Coverage", Coverage)
    assert d.qualify(tmp_path / "checks", time.monotonic() + 60)[1]["percent_covered"] == 100
    monkeypatch.setattr(d, "source", lambda root: work)
    monkeypatch.setattr(d, "measure", lambda *args: measured["runs"])
    monkeypatch.setattr(d, "adapt", lambda *args: measured["adaptation"])
    monkeypatch.setattr(d, "qualify", lambda *args: (checks, cov))
    monkeypatch.setattr(d, "health_run", lambda *args: dict(affects_gate=False))
    path = tmp_path / "deliverable.json"
    assert d.main(["--output", str(path)]) == 0
    assert d.main(["--replay", str(path)]) == 0
    monkeypatch.setattr(d, "worker", lambda *args: dict(error=None))
    d.write_json(tmp_path / "work.json", dict(process=0))
    assert d.main(["--worker", str(tmp_path)]) == 0
    with pytest.raises(SystemExit):
        d.main(["--date", "bad"])
    monkeypatch.setattr(d, "main", lambda **kw: 0)
    with pytest.raises(SystemExit) as caught:
        runpy.run_path(str(d.ROOT / d.CLI), run_name="__main__")
    assert caught.value.code == 0
    runpy.run_path(str(d.ROOT / d.CLI), run_name="imported_entry")


def test_heartbeat(monkeypatch):
    """REQ-REPORT-10029-CLOCK: long calls emit flushed progress before 60 seconds."""
    states = iter([False, True])
    d.heartbeat(SimpleNamespace(wait=lambda seconds: next(states)))
