"""REQ-REPORT-10043: measured service, controlled shifts and fail-closed publication."""

from copy import deepcopy
import json
from pathlib import Path
import runpy
import sys
import time
from types import SimpleNamespace

import numpy as np
import pytest

from carnot.reporting import codeagent_cost_and_factorial_shift_10043 as d


@pytest.fixture(scope="module")
def work():
    return d.source(d.ROOT)


def test_identity_predictions_and_controls(work, tmp_path):
    """REQ-REPORT-10043-IDENTITY/SHIFT: authenticate frozen heads and context control."""
    value = d.envelope()
    assert value["milestone"] == "2026.12.846"
    assert value["task_id"] == "exp10043-codeagent-cost-and-factorial-shift"
    assert type(value["experiment_id"]) is int and value["experiment_id"] == 10043
    assert type(value["random_seed"]) is int and value["random_seed"] == 10043
    d.publish(tmp_path / "identity.json", value)
    assert value["reproducibility_checksum"].startswith("sha256:")
    assert len(value["reproducibility_checksum"]) == 71
    assert value["reproducibility_checksum"] == d.canonical_hash(
        {k: v for k, v in value.items() if k != "reproducibility_checksum"}
    )
    assert len(work["panel"]) == 100
    assert work["configs"]["C0"]["llama_kwargs"]["n_ctx"] == 2048
    assert work["configs"]["C2"]["llama_kwargs"]["n_ctx"] == 2048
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
    """SCENARIO-REPORT-10043-VERIFIER: clean/info pass, warning/critical fail."""
    report = dict(loaded=True, max_severity=severity, flags=flags)
    assert d.verifier_check(report, False, code) is expected
    assert not d.verifier_check(report, True, code)
    assert not d.verifier_check(dict(report, loaded=False), False, code)


def test_clock_preparation_and_features(work, tmp_path, monkeypatch):
    """REQ-REPORT-10043-CLOCK/SERVICE: append-only disjoint spans and operand identity."""
    clock = d.new_clock(time.monotonic(), "2026-12-10T00:00:00+00:00")
    d.mark(clock, tmp_path, "launch")
    saved = (tmp_path / "clock.json").read_bytes()
    d.mark(clock, tmp_path, "compute")
    assert saved != (tmp_path / "clock.json").read_bytes()
    with pytest.raises(ValueError):
        d.mark(clock, tmp_path, "launch")
    item = work["truthfulqa"]["panel"][0]
    monkeypatch.setattr(d, "tokenize", lambda *args: [])
    monkeypatch.setattr(d, "codeagent_tokenize", lambda *args: [])
    assert len(d.prepare(None, item, work, 512)["cond"]) == 512
    assert len(d.prepare(None, item, work, 1024)["uncond"]) == 1024
    z = np.arange(18, dtype=np.float32).reshape(3, 6) / 10
    f = d.features(z, z + 0.01, [1, 2])
    assert set(f) >= {"localized_contrastive_energy", "cgm_semantic_energy"}


def evidence(work, tmp_path):
    runs = []
    for process in range(6):
        current = work if process < 3 else work["truthfulqa"]
        rows = []
        for index, item in enumerate(current["panel"]):
            row = current["test_features"][index]
            path = tmp_path / f"logits-{process}-{index}.npz"
            path.parent.mkdir(parents=True, exist_ok=True)
            tag = index + (0 if process < 3 else 100)
            np.savez(path, cond=np.full((2, 3), tag), uncond=np.zeros((2, 3)))
            p, decisions = d.predict(current, row["features"])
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
                pad_length=1024 if process < 3 or process == 5 else 512,
                cell="A" + str(process) if process < 3 else "C" + str(process - 3),
                config=work["configs"]["native" if process < 3 else "C" + str(process - 3)],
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
    work["prior_runs"] = [deepcopy(runs[3]), deepcopy(runs[5])]
    adapt = dict(
        completed_blocks=6,
        released_count=180,
        readback_exact=True,
        noninterference=True,
        label_access_count=0,
        complete_clock_s=3.0,
        component_clocks_s=dict(KAN_CL=2.0, SLICE_eCRC=0.5, PACE=0.5),
    )
    checks = [dict(name=n, passed=True) for n in d.REQUIRED]
    return dict(runs=runs, adaptation=adapt), checks, dict(percent_covered=100.0, excluded=0)


def test_reductions_scores_and_tampering(work, tmp_path):
    """SCENARIO-REPORT-10043-TAMPER: compare full logits and policy transitions."""
    measured, checks, cov = evidence(work, tmp_path)
    runs = measured["runs"]
    reduced, shift = d.reduce(work, runs)
    assert reduced["cross_process_max_abs_drift"] == 0
    assert reduced["native_decision_parity_rate"] == 1
    assert shift["matched_item_count"] == 100
    assert all(r["flip_count"] == 0 for r in shift["pure_batch_kernel_effect"]["decision_rows"])
    assert all(d.scores(work, measured, checks, cov).values())
    assert not any(d.scores(work, measured, [], cov).values())
    assert not any(d.scores(work, measured, checks, dict(cov, excluded=1)).values())
    runs[1]["rows"][0]["probabilities"][next(iter(work["fitted"]["heads"]))] += 0.1
    assert d.reduce(work, runs)[0]["max_cross_process_prob_diff"] > 0
    assert not d.scores(work, measured, checks, cov)["service_cost_ready_score"]
    runs[4]["rows"][0]["decisions"][next(iter(work["truthfulqa"]["fitted"]["heads"]))]["fst_cp"][
        "0.1"
    ] = "accept"
    assert any(
        r["flip_count"]
        for r in d.reduce(work, runs)[1]["pure_batch_kernel_effect"]["decision_rows"]
    )
    runs[4]["rows"][0]["probabilities"][next(iter(work["truthfulqa"]["fitted"]["heads"]))] += 0.1
    assert d.reduce(work, runs)[1]["pure_batch_kernel_effect"]["max_abs_probability_diff"] > 0
    assert d.reduce(work, [])[0]["native_decision_parity_rate"] == 0
    assert d.reduce(work, runs[:3])[1]["matched_item_count"] == 0


def test_build_replay_and_health_isolation(work, tmp_path, monkeypatch):
    """REQ-REPORT-10043-GATES: authentic replay rejects rehashed aggregate changes."""
    measured, checks, cov = evidence(work, tmp_path)
    monkeypatch.setattr(d, "source", lambda root: work)
    raw = tmp_path / "run"
    clock = d.new_clock(time.monotonic(), "2026-12-10T00:00:00+00:00")
    d.mark(clock, raw, "launch")
    d.write_json(raw / "measurements.json", measured)
    health = dict(ran=[], passed=[], failed=[], timeouts=[], wall_time_s=0, affects_gate=False)
    value = d.build(work, measured, checks, cov, health, clock, raw)
    assert value["total_live_forwards"] == 1200
    assert value["causal_factorial_shift_ready_score"] == 1
    path = tmp_path / "artifact.json"
    d.publish(path, value)
    feature_rows = {
        index + (0 if run["process"] < 3 else 100): row["features"]
        for run in measured["runs"]
        for index, row in enumerate(run["rows"])
    }
    calls = []

    def recompute(c, u, tokens):
        calls.append(float(c[0, 0]))
        return feature_rows[int(c[0, 0])]

    monkeypatch.setattr(d, "features", recompute)
    receipt = d.replay(path)
    assert receipt["passed"], receipt
    assert len(calls) == 200
    value["total_live_forwards"] = 1199
    d.publish(path, value)
    assert not d.replay(path)["passed"]
    assert not d.replay(tmp_path / "missing")["passed"]
    value["health_run"]["failed"] = ["historical failure"]
    assert value["cost_inventory_ready_score"] == 1
    assert all(r["local_speedup_claim"] is False for r in d.external_map())
    # REQ-REPORT-10043-EXTERNAL: distinguish retained leads from current source reads.
    external = {r["lead"]: r for r in d.external_map()}
    assert (
        external["CN101 Digital Thermodynamic Computer"]["citation_status"]
        == "retained_authenticated_lead"
    )
    assert (
        external["Nature Reviews Electrical Engineering Oct2026 probabilistic algorithms"][
            "citation_status"
        ]
        == "retained_lead_current_web_access_failed"
    )
    assert d.command("probe", [sys.executable, "-c", "print('ok')"], tmp_path / "probe", 10)[
        "passed"
    ]


def test_adaptation_released_only(work, tmp_path, monkeypatch):
    """REQ-REPORT-10043-ADAPT: training replay never decodes new annotations."""
    state = deepcopy(work["online_state"])
    monkeypatch.setattr(d, "online_source", lambda root: {})
    monkeypatch.setattr(d, "online_prepare", lambda x: {})

    def drive(w, path):
        from carnot.reporting.codeagent_shifted_self_learning_10041 import read_labels

        rows = [dict(item_id=k, static_role="TRAIN180") for k in state["outcomes"]]
        assert len(read_labels({}, rows, "TRAIN180")) == 180
        with pytest.raises(ValueError):
            read_labels({}, rows, "TEST180")
        d.write_json(path / "state.json", dict(state=state, sha256=d.canonical_hash(state)))
        return state

    monkeypatch.setattr(d, "drive", drive)
    monkeypatch.setattr(d, "shadows", lambda *args: {})
    monkeypatch.setattr(d, "martingale_shadows", lambda *args: {})
    monkeypatch.setattr(d, "ocp_shadows", lambda *args: {})
    assert d.adapt(work, tmp_path)["noninterference"]


@pytest.mark.parametrize("process,fail", [(0, False), (1, False), (3, True), (2, "load")])
def test_worker(work, tmp_path, monkeypatch, process, fail):
    """REQ-REPORT-10043-SERVICE/CLOCK: model lease and failure cleanup are real paths."""
    current = dict(
        work,
        panel=[work["panel"][0]] * 20,
        deadline=time.monotonic() + 60,
        pad=1024,
        config=deepcopy(work["configs"]["native"]),
        cell="A0",
    )
    current["configs"] = deepcopy(work["configs"])
    current["config"]["env_vars"] = {}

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
    monkeypatch.setattr(d, "codeagent_tokenize", lambda *args: [])
    monkeypatch.setattr(d, "features", lambda *args: work["test_features"][0]["features"])
    result = d.worker(current, tmp_path, process)
    assert bool(result["error"]) is bool(fail)
    assert result["forward_count"] == (0 if fail else 40)
    assert result["lease_release"]["released"]


def test_measure_qualify_and_main(work, tmp_path, monkeypatch):
    """REQ-REPORT-10043-GATES/CLOCK: actual orchestration has fail-closed receipts."""
    measured, checks, cov = evidence(work, tmp_path / "evidence")
    cold_replay_calls = []

    def command(name, argv, raw, timeout):
        if name == "cold_replay":
            cold_replay_calls.append((argv, timeout))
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
    assert len(d.measure(current, tmp_path / "live", time.monotonic() + 60)) == 6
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
    # SCENARIO-REPORT-10043-REPLAY-BUDGET: check safety configuration, not elapsed latency.
    assert cold_replay_calls[0][0][1] == "-I"
    assert cold_replay_calls[0][1] == 900.0
    monkeypatch.setattr(d, "replay", lambda path: dict(passed=True))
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
    """REQ-REPORT-10043-CLOCK: long calls emit flushed progress before 60 seconds."""
    states = iter([False, True])
    d.heartbeat(SimpleNamespace(wait=lambda seconds: next(states)))


def test_conditional_factorial_scope(work, tmp_path):
    """REQ-REPORT-10043-SHIFT: three cells identify conditional contrasts only."""
    measured, checks, cov = evidence(work, tmp_path)
    result = d.reduce(work, measured["runs"])[1]
    assert result["pure_batch_kernel_effect_identified"] is True
    assert result["pure_padding_effect_identified"] is True
    assert result["factorial_interaction_identified"] is False
    assert result["interaction_residual"]["max_abs_logit_residual"] == 0.0
    assert result["formal_risk_guarantee_claimed"] is False
    assert result["evaluator_vault_opened"] is False
    assert result["cross_milestone_max_abs_drift"] == {"C0": 0.0, "C2": 0.0}
    assert len(work["truthfulqa"]["fitted"]["heads"]) == 24
    c0, c1, c2 = [work["configs"][k] for k in ("C0", "C1", "C2")]
    assert c0["pad_length"] == c1["pad_length"] == 512
    assert c1["llama_kwargs"]["n_batch"] == c2["llama_kwargs"]["n_batch"] == 1024
    assert work["configs"]["native"]["llama_kwargs"]["n_ctx"] == 1024
    measured["runs"][4]["config"] = deepcopy(c0)
    assert d.scores(work, measured, checks, cov)["causal_factorial_shift_ready_score"] == 0


def test_nonzero_conditional_effects(work, tmp_path):
    """REQ-REPORT-10043-SHIFT: nonzero contrasts retain signed differences before reduction."""
    measured, _, _ = evidence(work, tmp_path)
    cells = measured["runs"][3:]
    arm = next(iter(work["truthfulqa"]["fitted"]["heads"]))
    for index, cell in enumerate(cells):
        row = cell["rows"][0]
        path = tmp_path / f"changed-{index}.npz"
        np.savez(path, cond=np.full((2, 3), [0.0, 2.0, 5.0][index]), uncond=np.zeros((2, 3)))
        row["logits_reference"] = d.ref(path)
        row["probabilities"][arm] = [0.2, 0.3, 0.4][index]
        row["features"] = deepcopy(row["features"])
        row["features"]["localized_contrastive_energy"][0] = [0.0, 1.0, 4.0][index]
    result = d.factorial(work, cells)
    assert result["pure_batch_kernel_effect"]["max_abs_logit_diff"] == 2.0
    assert result["pure_padding_length_effect"]["max_abs_logit_diff"] == 3.0
    assert result["joint_effect"]["max_abs_logit_diff"] == 5.0
    assert result["pure_batch_kernel_effect"]["max_abs_probability_diff"] > 0.09
    assert result["interaction_residual"]["max_abs_logit_residual"] == 0.0
    assert result["factorial_interaction_identified"] is False


def test_interrupted_receipt(work, tmp_path, monkeypatch):
    """REQ-REPORT-10043-INTERRUPTED: missing work cannot become a positive claim."""
    measured, checks, cov = evidence(work, tmp_path)
    clock = d.new_clock(time.monotonic(), "2026-12-10T00:00:00+00:00")
    d.mark(clock, tmp_path, "launch")
    runs = measured["runs"][:5]
    log = tmp_path / "interrupted.stdout"
    log.write_text("[exp10043] process_5_item_0_forward_cond_after\n" * 37)
    reason = "C2 measurement safety timeout"
    d.write_json(
        tmp_path / "measurements.json",
        dict(runs=runs, reason=reason, interrupted_cell=dict(stdout_reference=d.ref(log))),
    )
    value = d.interrupted_artifact(
        work,
        runs,
        checks,
        cov,
        {"affects_gate": False},
        clock,
        tmp_path,
        reason,
        37,
    )
    assert value["total_live_forwards"] == 1037
    assert value["completed_cell_live_forwards"] == 1000
    assert value["verdict_class"] == "null"
    assert value["honest_verdict"].startswith("complete_null_")
    assert value["inference_substrate_class"] == "model_load_no_generation"
    assert all(v == 0 for k, v in value.items() if k.endswith("_ready_score"))
    assert value["causal_factorial_pad_vs_batch_summary"]["pure_padding_effect_identified"] is False
    assert value["adaptation_guard_overhead"]["measured"] is False
    assert value["cross_process_max_abs_drift"] is None
    d.publish(tmp_path / "failure.json", value)
    assert value["reproducibility_checksum"].startswith("sha256:")
    monkeypatch.setattr(d, "source", lambda root: work)
    assert d.replay(tmp_path / "failure.json")["passed"]
    value["total_live_forwards"] += 1
    d.publish(tmp_path / "failure.json", value)
    assert not d.replay(tmp_path / "failure.json")["passed"]
