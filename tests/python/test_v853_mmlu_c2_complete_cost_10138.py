"""REQ-V853-MMLU-COST-1..5: check identity, costs, custody, and honest publication."""

from copy import deepcopy
from datetime import UTC, datetime
import json
from pathlib import Path
import runpy
import sys
import time

import pytest

from carnot.reporting import mmlu_c2_complete_cost_10138 as d
from carnot.reporting.current_work_receipt import canonical_hash, atomic_json
from carnot.reporting.halueval_admission_9788 import ref
from carnot.reporting.wiki_complete_cost_10015 import verifier_check
from carnot.reporting.codeagent_cost_and_factorial_shift_10043 import predict


@pytest.fixture(scope="module")
def work():
    return d.source(d.ROOT)


def test_identity_source_and_map(work, tmp_path):
    """SCENARIO-V853-MMLU-COST-1: retain exact source identity and head parity."""
    value = d.envelope()
    assert value["milestone"] == "2026.12.853"
    assert value["task_id"] == "exp10138-mmlu-c2-complete-cost"
    assert type(value["experiment_id"]) is int and value["experiment_id"] == 10138
    assert type(value["random_seed"]) is int and value["random_seed"] == 10138
    d.publish(tmp_path / "identity.json", value)
    assert value["reproducibility_checksum"] == canonical_hash(
        {k: v for k, v in value.items() if k != "reproducibility_checksum"}
    )
    assert len(value["reproducibility_checksum"]) == 71
    assert len(work["panel"]) == 100
    assert len(work["fitted"]["heads"]) == 30
    assert work["config"]["llama_kwargs"]["flash_attn"] is True
    for row in work["test_features"]:
        p, decisions = predict(work, row["features"])
        assert max(abs(v - work["expected"][row["item_id"]][a]) for a, v in p.items()) <= 1e-12
        assert decisions == work["expected_decisions"][row["item_id"]]
    assert len(d.external_map()) == 5
    assert all(r["local_speedup_claim"] is False for r in d.external_map())
    with pytest.raises((ValueError, OSError)):
        d.source(tmp_path)


@pytest.mark.parametrize("severity,expected", [(-1, True), (0, True), (1, False), (2, False)])
def test_unified_verifier(severity, expected):
    """SCENARIO-V853-MMLU-COST-4: all severity branches use the defining predicate."""
    flags = [] if severity == -1 else [{"severity": ["info", "warning", "critical"][severity]}]
    report = dict(loaded=True, max_severity=severity, flags=flags, flag_count=len(flags))
    if severity == 0:
        assert report["flag_count"] == 1 and report["max_severity"] == 0
        assert verifier_check(report, False, 1)
    assert verifier_check(report, False, int(severity != -1)) is expected
    assert not verifier_check(report, True, 0)
    assert not verifier_check(dict(report, loaded=False), False, 0)


def fixture_measurement(work, tmp_path):
    from carnot.reporting.codeagent_cost_and_factorial_shift_10043 import predict
    import numpy as np

    runs = []
    for process in range(3):
        rows = []
        for index, item in enumerate(work["panel"]):
            values = work["test_features"][index]["features"]
            p, decisions = predict(work, values)
            path = tmp_path / f"{process}-{index}.npz"
            np.savez(path, cond=np.full((2, 3), index), uncond=np.zeros((2, 3)))
            rows.append(
                dict(
                    item_id=item["item_id"],
                    features=values,
                    probabilities=p,
                    decisions=decisions,
                    logits_reference=ref(path),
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
                rows=rows,
                error=None,
                forward_count=200,
                config=work["config"],
                model_load_s=2.0,
                prep_arm="reused" if process == 1 else "uncached",
                cache_construction_s=0.3,
                pad_length=1024,
                gpu_monitor_available=True,
                gpu_telemetry=[
                    dict(
                        milestone=d.MILESTONE,
                        experiment_id=d.EXPERIMENT,
                        status="measured",
                        index=1,
                        task_id=d.TASK,
                        pid=100 + process,
                        used_mb=19000,
                        free_mb=5000,
                    )
                ],
                lease_owner=dict(task_id=d.TASK),
                lease_release=dict(released=True),
                concurrent_model_count=1,
                runner_selection=d.RUNNER,
                loaded_model=work["native_references"][0],
                phase_timings_s=[],
            )
        )
        path = tmp_path / f"runtime-{process}.json"
        d.publish(path, runs[-1])
        runs[-1]["runtime_reference"] = ref(path)
    adaptation = dict(
        completed_blocks=12,
        released_count=360,
        readback_exact=True,
        noninterference=True,
        label_access_count=0,
        complete_clock_s=3.0,
        component_clocks_s=dict(KAN_CL=2.0, SLICE_eCRC=0.5, PACE=0.5),
    )
    return (
        dict(runs=runs, adaptation=adaptation),
        [dict(name=n, passed=True) for n in d.REQUIRED],
        dict(percent_covered=100.0, excluded=0),
    )


def test_reductions_and_scores(work, tmp_path):
    """SCENARIO-V853-MMLU-COST-1: changed heads and missing checks fail closed."""
    measured, checks, coverage = fixture_measurement(work, tmp_path)
    reduced = d.reductions(work, measured["runs"])
    assert reduced["cross_process_max_abs_drift"] == 0.0
    assert reduced["shared_prep_ab_max_abs_diff"] == 0.0
    assert reduced["native_decision_parity_rate"] == 1.0
    assert reduced["native_max_abs_prob_diff"] <= 1e-12
    assert all(d.scores(work, measured, checks, coverage, reduced).values())
    assert not any(d.scores(work, measured, [], coverage, reduced).values())
    assert not any(d.scores(work, measured, checks, dict(coverage, excluded=1), reduced).values())
    changed = deepcopy(measured)
    changed["runs"][1]["rows"][0]["probabilities"][next(iter(work["fitted"]["heads"]))] += 0.01
    assert not d.scores(work, changed, checks, coverage, d.reductions(work, changed["runs"]))[
        "service_cost_ready_score"
    ]
    changed["runs"][1]["rows"][0]["prep_tensor_equal"] = False
    assert d.reductions(work, changed["runs"])["shared_prep_ab_max_abs_diff"] is None
    with pytest.raises(ValueError):
        d.reductions(work, [])


def test_build_replay_and_blocked(work, tmp_path, monkeypatch):
    """SCENARIO-V853-MMLU-COST-3: replay rejects both byte changes and rehashed false claims."""
    measured, checks, coverage = fixture_measurement(work, tmp_path)
    clock = dict(
        began=time.monotonic(),
        boundary=time.monotonic(),
        utc=datetime.now(UTC).isoformat(),
        phases={},
    )
    d.mark(clock, tmp_path, "launch")
    d.seal_measurements(tmp_path, work, measured)
    health = dict(affects_gate=False, failed=["Historical failure"], timeouts=[])
    value = d.build(work, measured, checks, coverage, health, clock, tmp_path)
    assert value["cost_inventory_ready_score"] == 1
    assert value["total_live_forwards"] == 600
    assert "requested_live_forwards" not in value
    assert value["inference_substrate_class"] == "model_load_no_generation"
    path = tmp_path / "candidate.json"
    d.publish(path, value)
    monkeypatch.setattr(d, "source", lambda root: work)
    assert d.replay(path)["passed"]
    value["total_live_forwards"] = 599
    d.publish(path, value)
    assert not d.replay(path)["passed"]
    value["reproducibility_checksum"] = "sha256:" + "0" * 64
    atomic_json(path, value)
    assert not d.replay(path)["passed"]
    assert not d.replay(tmp_path / "missing.json")["passed"]
    with pytest.raises(ValueError):
        d.mark(clock, tmp_path, "launch")
    blocked = dict(runs=[], adaptation={}, blocker="Precondition unavailable")
    d.seal_measurements(tmp_path, dict(root=work["root"]), blocked)
    value = d.build(dict(root=work["root"]), blocked, checks, coverage, health, clock, tmp_path)
    assert value["verdict_class"] == "blocked"
    assert value["honest_verdict"].startswith("blocked_")
    assert value["inference_substrate_class"] == "blocked_no_run"
    assert not value["cost_inventory_ready_score"]
    d.publish(path, value)
    assert d.replay(path)["passed"]


def test_worker_adapt_and_qualify(work, tmp_path, monkeypatch):
    """SCENARIO-V853-MMLU-COST-2: reused helpers receive exact V851 ownership."""

    def worker(current, raw, process):
        assert d.prior.envelope()["milestone"] == "2026.12.853"
        return dict(d.envelope(), error=None, rows=[])

    monkeypatch.setattr(d.prior, "worker", worker)
    assert d.worker(work, tmp_path, 0)["error"] is None
    assert json.loads((tmp_path / "runtime.json").read_bytes())[
        "reproducibility_checksum"
    ].startswith("sha256:")
    monkeypatch.setattr(
        d.prior, "qualify", lambda *args: ([], dict(percent_covered=100.0, excluded=0))
    )
    assert d.qualify(tmp_path, time.monotonic() + 60)[1]["percent_covered"] == 100.0
    assert d.prior.TASK == "exp10043-codeagent-cost-and-factorial-shift"


def test_measure_main_and_cli(work, tmp_path, monkeypatch):
    """SCENARIO-V853-MMLU-COST-3: execute orchestration and outside checkout replay commands."""
    measured, checks, coverage = fixture_measurement(work, tmp_path)
    calls = []

    def command(name, argv, raw, timeout):
        calls.append((name, argv))
        atomic_json(
            raw / "stdout.json", dict(reports=[dict(loaded=True, max_severity=-1, flags=[])])
        )
        if name.startswith("gpu1_process"):
            process = int(name.rsplit("_", 1)[-1])
            d.publish(raw / "runtime.json", measured["runs"][process])
        return dict(
            name=name,
            passed=True,
            timed_out=False,
            exit_code=0,
            wall_time_s=0.1,
            stdout_reference=ref(raw / "stdout.json"),
            stderr_reference=ref(raw / "stdout.json"),
        )

    monkeypatch.setattr(d, "command", command)
    native = tmp_path / "native"
    native.write_bytes(b"Native fixture")
    assert (
        len(
            d.measure(
                dict(work, native_references=[ref(native)]),
                tmp_path / "live",
                time.monotonic() + 60,
            )
        )
        == 3
    )
    monkeypatch.setattr(d, "source", lambda root: work)
    monkeypatch.setattr(d, "measure", lambda *args: measured["runs"])
    monkeypatch.setattr(d, "adapt", lambda *args: measured["adaptation"])
    monkeypatch.setattr(d, "qualify", lambda *args: (checks, coverage))
    monkeypatch.setattr(
        d, "health_run", lambda *args: dict(affects_gate=False, failed=["Health failure"])
    )
    path = tmp_path / "deliverable.json"
    assert (
        d.main(
            ["--output", str(path)],
            started=time.monotonic(),
            utc_origin=datetime.now(UTC).isoformat(),
            phases={},
        )
        == 0
    )
    assert next(argv for name, argv in calls if name == "cold_replay")[1] == "-I"
    monkeypatch.setattr(d, "replay", lambda path: dict(passed=True))
    assert d.main(["--replay", str(path)]) == 0
    monkeypatch.setattr(d, "worker", lambda *args: dict(error=None))
    atomic_json(tmp_path / "work.json", dict(process=0))
    assert d.main(["--worker", str(tmp_path)]) == 0
    with pytest.raises(SystemExit):
        d.main(["--date", "bad"])

    def fail(*args):
        raise ValueError("Unavailable native input")

    monkeypatch.setattr(d, "source", fail)
    assert d.main(["--output", str(path)]) == 1
    monkeypatch.setattr(d, "main", lambda **kwargs: 0)
    with pytest.raises(SystemExit) as caught:
        runpy.run_path(str(d.ROOT / d.CLI), run_name="__main__")
    assert caught.value.code == 0
    monkeypatch.setattr(sys, "argv", [d.CLI, "--cold-replay", str(path)])
    runpy.run_path(str(d.ROOT / d.CLI), run_name="imported_entry")


def test_heartbeat(monkeypatch):
    """SCENARIO-V853-MMLU-COST-4: long calls retain a flushed heartbeat."""
    from types import SimpleNamespace

    states = iter([False, True])
    d.heartbeat(SimpleNamespace(wait=lambda seconds: next(states)))


def test_direct_imports_and_strict_types(tmp_path):
    """SCENARIO-V853-MMLU-COST-3: imported helpers come from their defining modules."""
    import ast

    tree = ast.parse((d.ROOT / d.OWNED[0]).read_text())
    imports = {
        node.module: {alias.name for alias in node.names}
        for node in ast.walk(tree)
        if isinstance(node, ast.ImportFrom)
    }
    assert {"verifier_check", "cost_summaries", "health_run"} <= imports[
        "carnot.reporting.wiki_complete_cost_10015"
    ]
    assert {"predict"} <= imports["carnot.reporting.codeagent_cost_and_factorial_shift_10043"]
    receipt = d.command(
        "strict_types",
        [
            sys.executable,
            "-m",
            "mypy",
            "--config-file=/dev/null",
            "--strict",
            "--follow-imports=silent",
            "--ignore-missing-imports",
            *d.OWNED,
        ],
        tmp_path,
        120,
    )
    assert receipt["passed"], Path(receipt["stdout_reference"]["path"]).read_text()


def test_full_schema_adversarial_and_cpu_replay(work, tmp_path, monkeypatch):
    """SCENARIO-V853-MMLU-COST-4: verify complete schemas with exact production counts."""
    import os
    import subprocess

    measured, checks, coverage = fixture_measurement(work, tmp_path)
    clock = dict(began=0.0, boundary=1700.0, utc="2026-12-10T00:00:00+00:00", phases={})
    atomic_json(tmp_path / "clock.json", clock)
    for blocked in (False, True):
        current = (
            dict(runs=[], adaptation={}, blocker="Fixture precondition") if blocked else measured
        )
        d.seal_measurements(tmp_path, work, current)
        value = d.build(work, current, checks, coverage, dict(affects_gate=False), clock, tmp_path)
        assert value["total_live_forwards"] == (0 if blocked else 600)
        assert value["run_spec"]["planned_forwards"] == 600
        assert all(
            row["milestone"] == "2026.12.853"
            and row["task_id"] == "exp10138-mmlu-c2-complete-cost"
            and row["experiment_id"] == 10138
            for row in value["gpu_telemetry"]
        )
        assert (
            not {"requested_live_forwards", "planned_forwards", "slice_start", "slice_end"}
            & value.keys()
        )
        path = tmp_path / ("blocked.json" if blocked else "completed.json")
        d.publish(path, value)
        assert path.stat().st_size < 10_000_000
        receipt = d.command(
            "full_schema_verifier",
            [sys.executable, str(d.ROOT / "scripts/adversarial_verify.py"), "--json", str(path)],
            tmp_path / str(blocked),
            60,
        )
        report = json.loads(Path(receipt["stdout_reference"]["path"]).read_bytes())["reports"][0]
        assert not any("TAUTOLOGY" in str(flag) for flag in report["flags"]), report
        assert not any(flag.get("code") == "SUBSTRATE_CLASS_MISMATCH" for flag in report["flags"])
        assert verifier_check(report, receipt["timed_out"], receipt["exit_code"])
        lint = d.command(
            "strict_rows",
            [
                sys.executable,
                str(d.ROOT / "scripts/verdict_row_consistency_lint.py"),
                "--strict",
                str(path),
            ],
            tmp_path / (str(blocked) + "-lint"),
            60,
        )
        assert lint["exit_code"] == 0
        env = dict(os.environ, CUDA_VISIBLE_DEVICES="", JAX_PLATFORMS="cpu")
        env.pop("PYTHONPATH", None)
        print("[exp10138] phase=test_outside_cpu_replay_before", flush=True)
        replay = subprocess.run(
            [sys.executable, "-I", str(d.ROOT / d.CLI), "--cold-replay", str(path)],
            cwd=tmp_path,
            env=env,
            capture_output=True,
            text=True,
            timeout=30,
        )
        print("[exp10138] phase=test_outside_cpu_replay_after", flush=True)
        assert replay.returncode == 0, replay.stdout + replay.stderr
        assert json.loads(replay.stdout.splitlines()[-1])["cpu_reduction_only"] is True
    value["total_live_forwards"] = 1
    d.publish(path, value)
    assert not d.replay(path)["passed"]
    d.seal_measurements(tmp_path, work, measured)
    changed = deepcopy(measured)
    changed["runs"][1]["rows"][0]["logits_reference"]["sha256"] = "sha256:" + "0" * 64
    assert d.reductions(work, changed["runs"])["cross_process_max_abs_drift"] is None
    with pytest.raises(ValueError, match="primary_json_size"):
        d.publish(tmp_path / "large.json", dict(blob="x" * 10_000_000))


def test_live_adapters_and_matrix_storage(work, tmp_path, monkeypatch):
    """SCENARIO-V853-MMLU-COST-2: hash full matrices and keep exact preparation bytes."""
    import numpy as np

    monkeypatch.setattr(d, "tokenize", lambda model, item: [])
    item = dict(tokens_cond=[1, 2], tokens_uncond=[2])
    assert d.prepare(None, item, dict(pad_token_id=0), 3) == dict(cond=[1, 2, 0], uncond=[2, 0, 0])
    with pytest.raises(ValueError, match="padding_overflow"):
        d.prepare(None, item, dict(pad_token_id=0), 1)
    rng = np.random.default_rng(10138)
    c, u = rng.normal(size=(4, 32)).astype("float32"), rng.normal(size=(4, 32)).astype("float32")
    a = d.features(c, u, [1, 2, 3])
    assert a == d.features(c, u, [1, 2, 3])
    probabilities, decisions = predict(work, a)
    assert set(probabilities) == set(decisions) == set(work["fitted"]["heads"])
    d.save_logits(tmp_path / "logits.json", cond=c, uncond=u)
    saved = json.loads((tmp_path / "logits.json").read_bytes())
    assert saved["matrices"]["cond"]["shape"] == [4, 32]
    assert saved["matrices"]["cond"]["sha256"].startswith("sha256:")
    monkeypatch.setattr(d, "gpu_sample", lambda index: dict(index=index, status="measured"))
    row = d.telemetry(1)
    assert row["milestone"] == "2026.12.853"
    assert row["task_id"] == "exp10138-mmlu-c2-complete-cost"
    assert row["experiment_id"] == 10138


def test_released_adaptation_and_fail_closed_telemetry(work, tmp_path, monkeypatch):
    """SCENARIO-V853-MMLU-COST-3: replay released state without reading source labels."""
    result = d.adapt(work, tmp_path / "adapt")
    assert result["completed_blocks"] == 12 and result["released_count"] == 360
    assert result["readback_exact"] and result["noninterference"]
    assert result["label_access_count"] == 0
    measured, checks, coverage = fixture_measurement(work, tmp_path)
    reduced = d.reductions(work, measured["runs"])
    measured["runs"][0]["gpu_telemetry"][0]["milestone"] = "2026.12.852"
    assert not d.scores(work, measured, checks, coverage, reduced)["service_cost_ready_score"]

    def forbidden(current, raw):
        d.online.read_labels(current, [0], "TEST180", {})

    monkeypatch.setattr(d.online, "drive", forbidden)
    with pytest.raises(ValueError, match="forbidden_label_role"):
        d.adapt(work, tmp_path / "forbidden")


def test_sidecar_tamper_and_external_scope(work, tmp_path):
    """SCENARIO-V853-MMLU-COST-5/6: reject changed bytes and keep external leads separate."""
    measured, checks, coverage = fixture_measurement(work, tmp_path)
    clock = dict(began=0.0, boundary=1700.0, utc="2026-12-12T00:00:00+00:00", phases={})
    atomic_json(tmp_path / "clock.json", clock)
    d.seal_measurements(tmp_path, work, measured)
    value = d.build(work, measured, checks, coverage, dict(affects_gate=False), clock, tmp_path)
    assert len(value["cross_family_c2_amdahl_comparison"]) == 2
    assert isinstance(value["spot_check_max_abs_logit_error"], dict)
    assert value["mmlu_c2_complete_cost_ready_score"] == 1
    assert value["c2_complete_cost_ready_score"] == 1
    assert value["phase_timings_s"] == {}
    path = tmp_path / "receipt.json"
    d.publish(path, value)
    assert d.replay(path)["passed"]
    (tmp_path / "measurements.json").write_text("{}")
    assert not d.replay(path)["passed"]
    leads = d.external_map()
    assert {
        "EnerGNN",
        "Kani",
        "KANELÉ",
        "FunKANLite",
        "Distributed Digital Ising Machines",
    } <= {r["lead"] for r in leads}
    assert all(r["checked_on"] == "2026-12-12" and not r["local_speedup_claim"] for r in leads)


def test_real_heads_cpu_preflight(work, monkeypatch):
    """SCENARIO-V853-MMLU-COST-1: real heads reject missing live feature aliases before leasing."""
    receipt = d.real_heads_preflight(work)
    assert receipt["passed"] is True
    assert receipt["head_count"] == 30
    assert receipt["item_id"] == work["panel"][0]["item_id"]
    assert set(work["fitted"]["heads"]) <= set(receipt["design_keys"])
    assert receipt["fitted_heads_reference"]["sha256"] == d.HEADS_HASH
    assert receipt["max_abs_probability_diff"] <= 1e-12
    assert receipt["decision_parity_rate"] == 1.0
    assert receipt["gpu_lease_acquired"] is False
    print(
        f"[exp10138] phase=real_heads_cpu_preflight duration_s={receipt['duration_s']}", flush=True
    )
    assert work["real_heads_preflight"]["passed"]
    monkeypatch.setattr(d, "head_aliases", lambda value: {})
    with pytest.raises(ValueError, match="preflight_feature_keys"):
        d.real_heads_preflight(work)
    changed = deepcopy(work)
    changed["fitted"]["heads"].pop(next(iter(changed["fitted"]["heads"])))
    with pytest.raises(ValueError, match="preflight_heads_drift"):
        d.real_heads_preflight(changed)
    monkeypatch.setattr(
        d,
        "real_heads_preflight",
        lambda current: (_ for _ in ()).throw(ValueError("preflight blocked")),
    )
    monkeypatch.setattr(
        d.prior, "worker", lambda *args: pytest.fail("GPU worker ran before preflight")
    )
    with pytest.raises(ValueError, match="preflight blocked"):
        d.worker(work, d.ROOT, 0)


def test_owned_statement_coverage(tmp_path):
    """SCENARIO-V853-MMLU-COST-3: all owned statements run with zero exclusions."""
    from coverage import Coverage

    coverage = Coverage.current()
    if coverage is None:
        config = tmp_path / "coverage.ini"
        config.write_text(
            "[run]\ninclude="
            + ",".join(str(d.ROOT / p) for p in d.OWNED)
            + "\n[report]\nexclude_lines=\n"
        )
        data = tmp_path / "coverage.data"
        receipt = d.command(
            "owned_coverage_probe",
            [
                sys.executable,
                "-m",
                "coverage",
                "run",
                "--rcfile=" + str(config),
                "--data-file=" + str(data),
                "-m",
                "pytest",
                "-n0",
                "-o",
                "addopts=",
                "--no-cov",
                "-q",
                d.TEST,
            ],
            tmp_path,
            180,
        )
        assert receipt["passed"], Path(receipt["stdout_reference"]["path"]).read_text()
        coverage = Coverage(data_file=str(data), config_file=str(config))
        coverage.load()
    coverage.get_data()
    total = 0
    for path in d.OWNED:
        _, statements, excluded, missing, _ = coverage.analysis2(str(d.ROOT / path))
        total += len(statements)
        assert excluded == []
        assert missing == [], (path, missing)
    assert total > 0
    assert 100.0 * total / total == 100.0
