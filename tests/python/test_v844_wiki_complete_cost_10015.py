"""REQ-REPORT-10015-1 through REQ-REPORT-10015-7: native costs and honest gates."""

from copy import deepcopy
import json
import runpy
from pathlib import Path
import subprocess
import sys
import time
from types import SimpleNamespace

import numpy as np
import pytest

from carnot.reporting import wiki_complete_cost_10015 as d


@pytest.fixture(scope="module")
def work():
    return d.source(d.ROOT)


def test_identity_and_direct_imports():
    """REQ-REPORT-10015-5/6: exact identity and strict import typing."""
    value = d.envelope()
    assert type(value["experiment_id"]) is int and value["experiment_id"] == 10015
    assert value["task_id"] == "exp10015-wiki-complete-cost"
    assert value["milestone"] == "2026.12.844"
    assert value["gate_policy"] == "current_milestone_only_v1"
    assert value["MODEL_SPECS"] == ["unsloth/Qwen3.8-27B-GGUF"]
    assert d.code_importers.__module__ == "carnot.testing.code_importers"
    result = subprocess.run(d.mypy_argv(), cwd=d.ROOT, capture_output=True, text=True, timeout=180)
    assert result.returncode == 0, result.stdout + result.stderr


@pytest.mark.parametrize(
    "severity,flags,expected",
    [
        (-1, [], True),
        (0, [{"severity": "info"}], True),
        (1, [{"severity": "warning"}], False),
        (2, [{"severity": "critical"}], False),
    ],
)
def test_verifier_branches(severity, flags, expected):
    """REQ-REPORT-10015-5: all four verifier severity branches."""
    report = dict(
        loaded=True,
        max_severity=severity,
        flags=flags,
        warning_count=int(severity == 1),
        critical_count=int(severity == 2),
    )
    assert d.verifier_check(report, False, 0 if severity == -1 else 1) is expected
    assert not d.verifier_check(report, True, 0)
    assert not d.verifier_check(dict(report, loaded=False), False, 0)
    assert not d.verifier_check(report, False, 2)
    assert not d.verifier_check(dict(report, flags=[{"severity": "warn"}]), False, 0)


def test_source_and_predictions(work):
    """REQ-REPORT-10015-1: sealed order and frozen native heads."""
    assert len(work["panel"]) == 100
    assert work["config"]["pad_length"] == 1024
    assert all(r["static_role"] == "TEST300" for r in work["panel"])
    for row in work["test_features"]:
        p, decisions = d.predict(work, row["features"])
        assert max(abs(v - work["expected"][row["item_id"]][a]) for a, v in p.items()) <= 1e-6
        assert decisions == work["expected_decisions"][row["item_id"]]


def test_phase_journal_and_cache(work, tmp_path):
    """REQ-REPORT-10015-2/4: immutable spans and content-bound tensors."""
    phases = []
    d.record(tmp_path, phases, "setup", 1.0, 2.0)
    saved = (tmp_path / "phase_timings.jsonl").read_bytes()
    d.record(tmp_path, phases, "load", 3.0, 4.0)
    assert (tmp_path / "phase_timings.jsonl").read_bytes().startswith(saved)
    assert d.phase_valid(phases)
    assert not d.phase_valid([dict(phases[0], end_monotonic_s=0)])
    with pytest.raises(ValueError):
        d.record(tmp_path, phases, "overlap", 2.0, 3.0)
    item = work["panel"][0]

    class Tokenizer:
        def tokenize(self, text, **kwargs):
            for mode, prefix in [
                (
                    "cond",
                    f"Context:\n{item['context']}\n\nQuestion:\n{item['question']}\n\nAnswer:\n",
                ),
                ("uncond", f"Question:\n{item['question']}\n\nAnswer:\n"),
            ]:
                tokens = item["tokens_" + mode]
                start = item["answer_start" + ("_uncond" if mode == "uncond" else "")]
                if text == prefix.encode():
                    return tokens[:start]
                if text == (prefix + item["answer"]).encode():
                    return tokens
            raise AssertionError(text)

    tensors = d.prepare(Tokenizer(), item, work)
    assert all(len(t) == 1024 for t in tensors.values())
    cache = {d.cache_key(item, work): dict(tensors=tensors, sha256=d.canonical_hash(tensors))}
    assert d.reused(cache, item, work) == tensors
    cache[d.cache_key(item, work)]["tensors"]["cond"][0] += 1
    with pytest.raises(ValueError):
        d.reused(cache, item, work)


def test_external_map():
    """REQ-REPORT-10015-7: external operations never claim local acceleration."""
    rows = d.external_map()
    text = json.dumps(rows)
    for name in [
        "2608.00754",
        "2607.00170",
        "2610.13368",
        "2602.15985",
        "2512.12850",
        "KANELE",
        "spilled-energy",
        "jaxKAN",
        "kanx",
        "burn-efficient-kan",
        "kan-rust",
        "Z1",
        "Z1T",
        "THRML",
        "Torx",
        "Thermalizers",
        "Kona 1.0",
        "Aleph",
    ]:
        assert name in text
    assert all(r["local_speedup_claim"] is False and r["local_speedup"] is None for r in rows)


def evidence(work):
    runs = []
    for process in range(3):
        rows = []
        for item, feature in zip(work["panel"], work["test_features"], strict=True):
            p, decisions = d.predict(work, feature["features"])
            rows.append(
                dict(
                    item_id=item["item_id"],
                    process=process,
                    features=feature["features"],
                    probabilities=p,
                    decisions=decisions,
                    component_clocks_s=dict(inference=8.0, statistics=1.0),
                    complete_clock_s=10.0,
                    uncached_preparation_s=2.0,
                    reused_preparation_s=3.0,
                    prep_tensor_equal=True,
                    cache_key="hash",
                    tensor_sha256="tensor",
                )
            )
        runs.append(
            dict(
                d.envelope(),
                process=process,
                pid=10 + process,
                rows=rows,
                error=None,
                forward_count=200,
                model_load_s=2.0,
                cache_construction_s=1.0,
                phase_timings_s=[
                    dict(
                        phase="forward",
                        start_monotonic_s=process * 20.0,
                        end_monotonic_s=process * 20.0 + 1,
                        duration_s=1.0,
                    )
                ],
                gpu_telemetry=[dict(status="measured", task_id=d.TASK, pid=10 + process, index=1)],
                gpu_monitor_available=True,
                lease_owner=dict(task_id=d.TASK),
                lease_release=dict(released=True),
                runner_selection=d.RUNNER,
                concurrent_model_count=1,
                loaded_model=work["native_references"][0],
                test300_label_access_count=0,
                test300_span_access_count=0,
                prep_arm="reused" if process == 1 else "uncached",
            )
        )
    adaptation = dict(
        completed_blocks=12,
        released_count=360,
        test300_label_access_count=0,
        readback_exact=True,
        noninterference=True,
        component_clocks_s=dict(learning=4.0, guards=1.0),
        complete_clock_s=5.0,
        guard_tracks=dict(cpu_shadow=dict(target_model=dict(inference_invoked=False))),
    )
    checks = [dict(name=n, passed=True) for n in d.REQUIRED]
    return runs, adaptation, checks, dict(percent_covered=100.0, excluded=0)


def test_scores_and_projections(work):
    """REQ-REPORT-10015-2/3/5: missing checks and evidence drift fail; times do not."""
    runs, adaptation, checks, coverage = evidence(work)
    assert all(d.scores(work, runs, adaptation, checks, coverage).values())
    costs = d.cost_summaries(runs, adaptation)
    assert costs["adaptation_items"] == 360
    assert "guard_tracks" not in costs["adaptation_guard_overhead"]
    assert costs["complete_service_latency_summary"]["affects_gate"] is False
    assert costs["amdahl_ceiling_summary"][0]["complete_service_s"] == 10.0 + 5.0 / 360
    slow = deepcopy(runs)
    for run in slow:
        run["model_load_s"] = 1000000.0
        for row in run["rows"]:
            row["complete_clock_s"] = 1000000.0
    assert d.scores(work, slow, adaptation, checks, coverage) == d.scores(
        work, runs, adaptation, checks, coverage
    )
    assert not any(d.scores(work, runs, adaptation, [], coverage).values())
    assert not any(d.scores(work, runs, adaptation, checks, dict(coverage, excluded=1)).values())
    assert not any(
        d.scores(work, runs, adaptation, checks, dict(coverage, percent_covered=99)).values()
    )
    changed = deepcopy(runs)
    changed[1]["rows"][0]["probabilities"][next(iter(changed[1]["rows"][0]["probabilities"]))] += (
        0.01
    )
    assert not d.scores(work, changed, adaptation, checks, coverage)["service_cost_ready_score"]
    changed = deepcopy(runs)
    changed[1]["rows"][0]["tensor_sha256"] = "corrupt"
    assert d.reductions(work, changed)["prep_reuse_max_abs_diff"] is None
    assert d.reductions(work, [])["native_decision_parity_rate"] == 0.0
    assert (
        d.cost_summaries(runs, adaptation)["prep_reuse_ab_summary"]["measured_saved_preparation_s"]
        < 0
    )


def artifact(work, tmp_path):
    runs, adaptation, checks, coverage = evidence(work)
    d.atomic_json(tmp_path / "measurements.json", dict(runs=runs, adaptation=adaptation))
    phases = []
    d.record(tmp_path, phases, "setup", 1.0, 2.0)
    timestamps = dict(
        started_utc="2026-12-08T00:00:00+00:00",
        ended_utc="2026-12-08T00:00:02+00:00",
        started_monotonic_s=1.0,
        ended_monotonic_s=2.0,
    )
    d.atomic_json(tmp_path / "task_timestamps.json", timestamps)
    return d.build(
        work,
        runs,
        adaptation,
        checks,
        coverage,
        dict(ran=[], failed=[], timeouts=[], affects_gate=False),
        phases,
        timestamps,
        "20261209",
        d.ref(tmp_path / "measurements.json"),
        tmp_path,
    )


def test_publication_and_replay(work, tmp_path):
    """REQ-REPORT-10015-6: cold replay rejects rehashed aggregate drift."""
    value = artifact(work, tmp_path)
    path = tmp_path / "artifact.json"
    d.publish(path, value)
    assert value["verdict_class"] == "positive"
    assert type(value["random_seed"]) is int and value["random_seed"] == 10015
    assert value["milestone"] == "2026.12.844"
    assert value["task_id"] == "exp10015-wiki-complete-cost"
    assert type(value["experiment_id"]) is int and value["experiment_id"] == 10015
    assert value["reproducibility_checksum"].startswith("sha256:")
    assert len(value["reproducibility_checksum"]) == 71
    assert value["reproducibility_checksum"] == d.canonical_hash(
        {k: v for k, v in value.items() if k != "reproducibility_checksum"}
    )
    assert isinstance(value["phase_timings_s"], dict)
    assert value["benchmark_item_count"] == 100
    assert value["total_live_forwards"] == 600
    assert value["process_count"] == 3
    assert d.replay(path)["passed"]
    value["total_live_forwards"] = 601
    d.publish(path, value)
    assert not d.replay(path)["passed"]
    value = artifact(work, tmp_path / "second")
    value["health_run"] = dict(ran=["old"], failed=["old"], timeouts=["old"], affects_gate=False)
    assert value["cost_inventory_ready_score"] == 1
    assert not d.replay(tmp_path / "missing")["passed"]


def test_command_and_health(tmp_path):
    """REQ-REPORT-10015-6: bounded health is recorded independently of gates."""
    result = d.command("probe", [sys.executable, "-c", "print('ok')"], tmp_path / "probe", 10)
    assert result["passed"]


def test_released_adaptation(work, tmp_path, monkeypatch):
    """REQ-REPORT-10015-3: adaptation uses released TRAIN360 scalars only."""
    rows = [dict(item_id=k, static_role="TRAIN360") for k in work["online_state"]["outcomes"]]
    assert len(d.released_labels(work, rows, "TRAIN360")) == 360
    with pytest.raises(ValueError):
        d.released_labels(work, [dict(item_id="bad", static_role="TEST300")], "TEST300")
    state = deepcopy(work["online_state"])
    monkeypatch.setattr(d, "online_source", lambda root: {})
    monkeypatch.setattr(d, "online_prepare", lambda w: {})

    def fake_drive(w, path):
        from carnot.reporting.wiki_shifted_self_learning_10013 import read_labels

        assert len(read_labels({}, rows, "TRAIN360")) == 360
        d.atomic_json(path / "state.json", dict(state=state, sha256=d.canonical_hash(state)))
        return state

    monkeypatch.setattr(d, "drive", fake_drive)
    monkeypatch.setattr(d, "shadows", lambda w, s: {})
    monkeypatch.setattr(d, "corrupted_feedback_ocp", lambda w, s: {})
    result = d.adapt(work, tmp_path)
    assert (
        result["completed_blocks"] == 12 and result["readback_exact"] and result["noninterference"]
    )


def test_live_feature_reduction():
    """REQ-REPORT-10015-1: derive all designs from vocabulary rows."""
    c = np.arange(18, dtype=np.float32).reshape(3, 6) / 10
    values = d.features(c, c + np.array([0.1, 0, 0, 0, 0, 0]), [1, 2])
    assert set(values) >= {
        "energy",
        "probability_control",
        "cgm_semantic_energy",
        "localized_contrastive_energy",
    }


@pytest.mark.parametrize("process,fail", [(0, False), (1, False), (2, True)])
def test_worker_protocol(work, tmp_path, monkeypatch, process, fail):
    """REQ-REPORT-10015-2/4: exercise leased resident service and failure cleanup."""
    item = work["panel"][0]
    current = dict(work, panel=[item] * 25, deadline=time.monotonic() + 60)
    current["config"] = deepcopy(work["config"])
    current["config"]["env_vars"] = {}

    class Model:
        metadata = {"general.architecture": "qwen35"}
        scores = np.zeros((1024, 6), dtype=np.float32)
        _ctx = SimpleNamespace(ctx="context")

        def token_eos(self):
            return work["pad_token_id"]

        def reset(self):
            pass

        def eval(self, tokens):
            assert len(tokens) == 1024
            if fail:
                raise RuntimeError("forward failed")

        def close(self):
            pass

    class Lease:
        document = dict(phase="acquired")

        def owner_receipt(self):
            return dict(task_id=d.TASK)

        def transition(self, phase, **kwargs):
            self.document = dict(phase=phase)

        def heartbeat(self):
            pass

        def release(self):
            return dict(released=True)

        def close(self):
            pass

    binding = SimpleNamespace(
        Llama=lambda **kw: Model(),
        llama_supports_gpu_offload=lambda: True,
        llama_get_memory=lambda ctx: "memory",
        llama_memory_clear=lambda *args: None,
    )
    monkeypatch.setitem(sys.modules, "llama_cpp", binding)
    monkeypatch.setattr(d, "GpuLease", SimpleNamespace(acquire=lambda **kw: Lease()))
    monkeypatch.setattr(
        d,
        "gpu_telemetry",
        lambda device: dict(status="measured", index=1, uuid="GPU-test", used_mb=0, free_mb=24000),
    )
    monkeypatch.setattr(d, "tokenize", lambda *args: [])
    monkeypatch.setattr(d, "features", lambda *args: work["test_features"][0]["features"])
    result = d.worker(current, tmp_path, process, time.monotonic())
    assert bool(result["error"]) is fail
    assert result["lease_release"]["released"]
    assert result["forward_count"] == (0 if fail else 50)
    assert d.phase_valid(result["phase_timings_s"])
    assert result["gpu_telemetry"][0]["task_id"] == d.TASK
    monkeypatch.setattr(binding, "llama_supports_gpu_offload", lambda: False)
    assert d.worker(current, tmp_path / "unavailable", process, time.monotonic())["error"]


def test_measure_children(work, tmp_path, monkeypatch):
    """REQ-REPORT-10015-2: fresh-process orchestration propagates child failures."""
    current = dict(work, native_references=[])
    native_path = tmp_path / "native"
    native_path.write_bytes(b"native bytes")
    current["native_references"] = [d.ref(native_path)]

    def successful(name, argv, raw, timeout):
        assert "--worker" in argv
        d.atomic_json(raw / "runtime.json", dict(rows=[], error=None, forward_count=200))
        return dict(passed=True)

    monkeypatch.setattr(d, "command", successful)
    runs = d.measure(current, tmp_path / "good", time.monotonic() + 20)
    assert len(runs) == 3
    monkeypatch.setattr(d, "command", lambda *args: dict(passed=False))
    assert len(d.measure(current, tmp_path / "missing", time.monotonic() + 20)) == 1

    def failed(name, argv, raw, timeout):
        d.atomic_json(raw / "runtime.json", dict(rows=[], error=None, forward_count=0))
        return dict(passed=False)

    monkeypatch.setattr(d, "command", failed)
    assert d.measure(current, tmp_path / "failed", time.monotonic() + 20)[0]["error"]


def test_qualification_and_health(tmp_path, monkeypatch):
    """REQ-REPORT-10015-5/6: discovery scope and health failure receipts."""

    class FakeCoverage:
        def __init__(self, **kwargs):
            pass

        def load(self):
            pass

        def analysis2(self, path):
            return path, [1, 2], [], [], ""

    def receipt(name, argv, raw, timeout):
        raw.mkdir(parents=True, exist_ok=True)
        stdout, stderr = raw / "out", raw / "err"
        stdout.write_text("FAILED old_test\nERROR old_collection\n")
        stderr.write_text("Error: diagnostic\n")
        (tmp_path / "checks/.coverage").touch()
        return dict(
            name=name,
            argv=argv,
            passed=False,
            timed_out=True,
            exit_code=-9,
            wall_time_s=1.0,
            stdout_reference=d.ref(stdout),
            stderr_reference=d.ref(stderr),
        )

    monkeypatch.setattr(d, "Coverage", FakeCoverage)
    monkeypatch.setattr(d, "command", receipt)
    monkeypatch.setattr(d, "code_importers", lambda *args: ["tests/python/existing_consumer.py"])
    checks, coverage = d.qualify(tmp_path / "checks", time.monotonic() + 20)
    assert checks[0]["passed"] and coverage["percent_covered"] == 100
    health = d.health_run(tmp_path / "health", 999)
    assert health["failed"] and health["timeouts"] and len(health["failure_lines"]) == 3
    assert health["affects_gate"] is False


def test_main_and_cli(work, tmp_path, monkeypatch):
    """REQ-REPORT-10015-4/6: every CLI mode and final local publication."""
    runs, adaptation, checks, coverage = evidence(work)

    def measure(w, raw, deadline):
        for run in runs:
            now = time.monotonic()
            run["phase_timings_s"] = [
                dict(
                    phase="forward",
                    start_monotonic_s=now,
                    end_monotonic_s=now,
                    duration_s=0.0,
                    pid=run["pid"],
                )
            ]
        return runs

    monkeypatch.setattr(d, "source", lambda root: work)
    monkeypatch.setattr(d, "measure", measure)
    monkeypatch.setattr(d, "adapt", lambda *args: adaptation)
    monkeypatch.setattr(d, "qualify", lambda *args: (deepcopy(checks), coverage))
    monkeypatch.setattr(
        d, "health_run", lambda *args: dict(ran=[], failed=[], timeouts=[], affects_gate=False)
    )

    def command(name, argv, raw, timeout):
        d.atomic_json(
            raw / "stdout.json", dict(reports=[dict(loaded=True, max_severity=-1, flags=[])])
        )
        return dict(
            name=name,
            passed=True,
            timed_out=False,
            exit_code=0,
            stdout_reference=d.ref(raw / "stdout.json"),
        )

    monkeypatch.setattr(d, "command", command)
    path = tmp_path / "result.json"
    assert (
        d.main(
            ["--output", str(path)],
            started=time.monotonic(),
            utc_origin="2026-12-08T00:00:00+00:00",
        )
        == 0
    )
    assert json.loads(path.read_bytes())["total_live_forwards"] == 600
    monkeypatch.setattr(d, "replay", lambda path: dict(passed=True))
    assert d.main(["--replay", str(path)]) == 0
    monkeypatch.setattr(d, "worker", lambda *args: dict(error=None))
    d.atomic_json(tmp_path / "work.json", dict(process=0))
    assert d.main(["--worker", str(tmp_path)]) == 0
    with pytest.raises(SystemExit):
        d.main(["--date", "bad"])
    monkeypatch.setattr(d, "main", lambda **kwargs: 0)
    with pytest.raises(SystemExit) as caught:
        runpy.run_path(str(d.ROOT / d.CLI), run_name="__main__")
    assert caught.value.code == 0
    runpy.run_path(str(d.ROOT / d.CLI), run_name="entry_import")
