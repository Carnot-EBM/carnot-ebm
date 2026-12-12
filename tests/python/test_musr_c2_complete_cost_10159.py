"""REQ-V855-MUSR-COST-1..6: check costs, custody, and honest publication."""

from copy import deepcopy
from datetime import UTC, datetime
import ast
import json
import math
from pathlib import Path
import runpy
import sys
import time

import numpy as np
import pytest

from carnot.reporting import musr_c2_complete_cost_10159 as d
from carnot.reporting.current_work_receipt import canonical_hash, atomic_json
from carnot.reporting.halueval_admission_9788 import ref
from carnot.reporting.wiki_complete_cost_10015 import verifier_check
from carnot.reporting.codeagent_cost_and_factorial_shift_10043 import predict


@pytest.fixture(scope="module")
def work():
    return d.source(d.ROOT)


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
        completed_blocks=4,
        released_count=120,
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


def test_real_heads_cpu_preflight(work, tmp_path, monkeypatch):
    """SCENARIO-V855-MUSR-COST-1: use real heads before any GPU lease."""
    receipt = d.real_heads_preflight(work)
    heads = d.read(work["fitted_heads_reference"])["heads"]
    assert len(heads) == 31
    assert set(heads.keys()) <= set(receipt["design_keys"])
    assert receipt["max_abs_probability_diff"] <= 1e-12
    assert receipt["decision_parity_rate"] == 1.0
    assert receipt["gpu_lease_acquired"] is False
    assert receipt["item_id"] == work["panel"][0]["item_id"]
    assert "10157" in receipt["fitted_heads_reference"]["path"]
    assert "10146" in receipt["admitted_dataset_reference"]["path"]
    print(
        "[exp10159] phase=test_real_heads_preflight duration_s=" + str(receipt["duration_s"]),
        flush=True,
    )
    changed = deepcopy(work)
    changed["expected"][work["panel"][0]["item_id"]][next(iter(heads))] += 0.1
    with pytest.raises(ValueError, match="preflight_parity"):
        d.real_heads_preflight(changed)
    monkeypatch.setattr(d, "head_aliases", lambda values: {})
    with pytest.raises((ValueError, KeyError)):
        d.real_heads_preflight(work)
    monkeypatch.setattr(
        d,
        "real_heads_preflight",
        lambda value: (_ for _ in ()).throw(ValueError("preflight blocked")),
    )
    monkeypatch.setattr(d.prior, "worker", lambda *args: pytest.fail("GPU before preflight"))
    with pytest.raises(ValueError, match="preflight blocked"):
        d.worker(work, tmp_path, 0)


@pytest.mark.parametrize("severity,expected", [(-1, True), (0, True), (1, False), (2, False)])
def test_unified_verifier(severity, expected):
    """SCENARIO-V855-MUSR-COST-4: info flags and exit one must pass."""
    flags = [] if severity == -1 else [dict(severity=["info", "warning", "critical"][severity])]
    report = dict(loaded=True, flags=flags, flag_count=len(flags), max_severity=severity)
    assert verifier_check(report, False, int(severity != -1)) is expected
    if severity == 0:
        assert report["flag_count"] >= 1
        assert verifier_check(report, False, 1)
    assert not verifier_check(report, True, 0)
    assert not verifier_check(dict(report, loaded=False), False, 0)


def setup_payload(work, tmp_path):
    measured, checks, coverage = fixture_measurement(work, tmp_path)
    clock = dict(began=0.0, boundary=1700.0, utc="2026-12-12T00:00:00+00:00", phases={})
    atomic_json(tmp_path / "clock.json", clock)
    d.seal_measurements(tmp_path, work, measured)
    return measured, checks, coverage, clock


def test_schema_verifier_and_replay(work, tmp_path):
    """SCENARIO-V855-MUSR-COST-4: verify complete and blocked real schemas."""
    measured, checks, coverage, clock = setup_payload(work, tmp_path)
    for blocked in (False, True):
        current = (
            dict(runs=[], adaptation={}, blocker="Fixture precondition") if blocked else measured
        )
        d.seal_measurements(tmp_path, work, current)
        value = d.build(work, current, checks, coverage, dict(affects_gate=False), clock, tmp_path)
        assert value["experiment_id"] == 10159
        assert value["task_id"] == "exp10159-musr-c2-complete-cost"
        assert value["milestone"] == "2026.12.855"
        assert type(value["random_seed"]) is int and value["random_seed"] == 10159
        assert type(value["duration_s"]) is float
        assert math.isfinite(value["duration_s"]) and value["duration_s"] > 0
        assert value["inference_substrate_class"] == (
            "blocked_no_run" if blocked else "model_load_no_generation"
        )
        assert value["verdict_class"] == ("blocked" if blocked else "positive")
        assert value["total_live_forwards"] == (0 if blocked else 600)
        assert value["run_spec"]["planned_forwards"] == 600
        assert value["label_access_count"] == value["test90_label_access_count"] == 0
        assert value["verifier_is_oracle"] is False
        assert value["gate_policy"] == "current_milestone_only_v1"
        assert value["owned_statement_coverage"]["percent_covered"] == 100.0
        assert len(value["three_family_cost_comparison"]) == 3
        assert all(t["milestone"] == "2026.12.855" for t in value["gpu_telemetry"])
        assert (
            not {"planned_forwards", "requested_live_forwards", "slice_start", "slice_end"}
            & value.keys()
        )
        path = tmp_path / ("blocked.json" if blocked else "completed.json")
        d.publish(path, value)
        assert path.stat().st_size < 10_000_000
        assert value["reproducibility_checksum"] == canonical_hash(
            {k: v for k, v in value.items() if k != "reproducibility_checksum"}
        )
        assert len(value["reproducibility_checksum"]) == 71
        assert d.replay(path)["passed"]
        receipt = d.command(
            "verifier",
            [sys.executable, "scripts/adversarial_verify.py", "--json", str(path)],
            tmp_path / str(blocked),
            60,
        )
        report = json.loads(Path(receipt["stdout_reference"]["path"]).read_bytes())["reports"][0]
        assert not any("TAUTOLOGY" in str(flag) for flag in report["flags"]), report
        assert verifier_check(report, receipt["timed_out"], receipt["exit_code"]), report
        lint = d.command(
            "row_lint",
            [sys.executable, "scripts/verdict_row_consistency_lint.py", "--strict", str(path)],
            tmp_path / ("lint" + str(blocked)),
            60,
        )
        assert lint["exit_code"] == 0
        if not blocked:
            value.pop("duration_s")
            d.publish(path, value)
            bad = d.command(
                "missing_duration",
                [sys.executable, "scripts/adversarial_verify.py", "--json", str(path)],
                tmp_path / ("bad" + str(blocked)),
                60,
            )
            report = json.loads(Path(bad["stdout_reference"]["path"]).read_bytes())["reports"][0]
            assert not verifier_check(report, bad["timed_out"], bad["exit_code"])
    assert not d.replay(tmp_path / "missing.json")["passed"]


def test_reductions_scores_and_tamper(work, tmp_path):
    """SCENARIO-V855-MUSR-COST-2: reject changed heads, tensors, and missing checks."""
    measured, checks, coverage, clock = setup_payload(work, tmp_path)
    reduced = d.reductions(work, measured["runs"])
    assert reduced["cross_process_max_abs_drift"] == 0.0
    assert reduced["native_decision_parity_rate"] == 1.0
    assert all(d.scores(work, measured, checks, coverage, reduced).values())
    assert not any(d.scores(work, measured, [], coverage, reduced).values())
    assert not any(d.scores(work, measured, checks, dict(coverage, excluded=1), reduced).values())
    changed = deepcopy(measured)
    changed["runs"][1]["rows"][0]["probabilities"][next(iter(work["fitted"]["heads"]))] += 0.1
    assert not d.scores(work, changed, checks, coverage, d.reductions(work, changed["runs"]))[
        "service_cost_ready_score"
    ]
    changed["runs"][0]["gpu_telemetry"][0]["milestone"] = "old"
    assert not d.scores(work, changed, checks, coverage, reduced)["service_cost_ready_score"]
    value = d.build(work, measured, checks, coverage, dict(affects_gate=False), clock, tmp_path)
    path = tmp_path / "candidate.json"
    value["total_live_forwards"] = 599
    d.publish(path, value)
    assert not d.replay(path)["passed"]
    (tmp_path / "measurements.json").write_text("{}")
    assert not d.replay(path)["passed"]
    with pytest.raises(ValueError):
        d.publish(path, dict(blob="x" * 10_000_000))


def test_features_storage_and_external_map(work, tmp_path, monkeypatch):
    """SCENARIO-V855-MUSR-COST-6: derive all head designs and retain hashes."""
    rng = np.random.default_rng(10159)
    c, u = rng.normal(size=(4, 32)).astype("float32"), rng.normal(size=(4, 32)).astype("float32")
    values = d.features(c, u, [1, 2, 3])
    assert values == d.features(c, u, [1, 2, 3])
    p, decisions = predict(work, values)
    assert set(p) == set(decisions) == set(work["fitted"]["heads"])
    d.write_logits(tmp_path / "hash.json", dict(cond=c, uncond=u))
    assert d.read(ref(tmp_path / "hash.json"))["matrices"]["cond"]["shape"] == [4, 32]
    monkeypatch.setattr(d, "tokenize", lambda *args: [])
    assert d.prepare(None, dict(tokens_cond=[1], tokens_uncond=[2]), dict(pad_token_id=0), 2)[
        "cond"
    ] == [1, 0]
    with pytest.raises(ValueError):
        d.prepare(None, dict(tokens_cond=[1, 2, 3], tokens_uncond=[2]), dict(pad_token_id=0), 2)
    leads = d.external_map()
    assert len(leads) == 5
    assert all(r["local_speedup_claim"] is False and r["local_speedup"] is None for r in leads)
    assert all(r["checked_on"] == "2026-12-12" for r in leads)


def test_adaptation_and_worker(work, tmp_path, monkeypatch):
    """SCENARIO-V855-MUSR-COST-3: replay released outcomes and enforce preflight order."""
    result = d.adapt(work, tmp_path / "adapt")
    assert result["completed_blocks"] == 4 and result["released_count"] == 120
    assert result["readback_exact"] and result["noninterference"]
    assert result["label_access_count"] == 0

    def fake_worker(current, raw, process):
        assert d.prior.envelope()["milestone"] == "2026.12.855"
        assert current["real_heads_preflight"]["passed"]
        return dict(d.envelope(), error=None, rows=[])

    monkeypatch.setattr(d.prior, "worker", fake_worker)
    assert d.worker(work, tmp_path, 0)["error"] is None

    def forbidden(current, raw):
        d.online.read_labels(current, [0], "TEST90", {})

    monkeypatch.setattr(d.online, "drive", forbidden)
    with pytest.raises(ValueError, match="forbidden_label_role"):
        d.adapt(work, tmp_path / "forbidden")


def test_main_and_cli(work, tmp_path, monkeypatch):
    """SCENARIO-V855-MUSR-COST-5: run publication and both CLI paths."""
    measured, checks, coverage = fixture_measurement(work, tmp_path)
    calls = []

    def command(name, argv, raw, timeout):
        calls.append((name, argv, timeout))
        atomic_json(
            raw / "stdout.json", dict(reports=[dict(loaded=True, max_severity=-1, flags=[])])
        )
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
    monkeypatch.setattr(d, "source", lambda root: work)
    monkeypatch.setattr(d.base, "measure", lambda *args: measured["runs"])
    monkeypatch.setattr(d, "adapt", lambda *args: measured["adaptation"])
    monkeypatch.setattr(d.base, "qualify", lambda *args: (checks, coverage))
    monkeypatch.setattr(
        d, "bounded_health", lambda *args: dict(affects_gate=False, failed=["health"])
    )
    path = tmp_path / "deliverable.json"
    assert d.main(["--output", str(path)]) == 0
    assert json.loads(path.read_bytes())["musr_c2_complete_cost_ready_score"] == 1
    monkeypatch.setattr(d, "replay", lambda path: dict(passed=True))
    assert d.main(["--replay", str(path)]) == 0
    monkeypatch.setattr(d, "worker", lambda *args: dict(error=None))
    atomic_json(tmp_path / "work.json", dict(process=0))
    assert d.main(["--worker", str(tmp_path)]) == 0
    with pytest.raises(SystemExit):
        d.main(["--date", "bad"])

    def fail(root):
        raise ValueError("Unavailable input")

    monkeypatch.setattr(d, "source", fail)
    assert d.main(["--output", str(path)]) == 1
    monkeypatch.setattr(d, "main", lambda **kwargs: 0)
    with pytest.raises(SystemExit) as caught:
        runpy.run_path(str(d.ROOT / d.CLI), run_name="__main__")
    assert caught.value.code == 0
    monkeypatch.setattr(sys, "argv", [d.CLI, "--cold-replay", str(path)])
    runpy.run_path(str(d.ROOT / d.CLI), run_name="entry")
    assert calls


def test_direct_imports_strict_types_and_health(tmp_path, monkeypatch):
    """SCENARIO-V855-MUSR-COST-3: use defining imports and strict type checks."""
    imports = {
        n.module: {a.name for a in n.names}
        for n in ast.walk(ast.parse((d.ROOT / d.OWNED[0]).read_text()))
        if isinstance(n, ast.ImportFrom)
    }
    assert {"cost_summaries", "verifier_check", "health_run"} <= imports[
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
    monkeypatch.setattr(d, "health_run", lambda raw, timeout: dict(affects_gate=False, cap=timeout))
    assert d.bounded_health(tmp_path, 300)["cap"] == 120


def test_telemetry_stamp(monkeypatch):
    """SCENARIO-V855-MUSR-COST-2: stamp every physical sample with this identity."""
    monkeypatch.setattr(d, "gpu_sample", lambda index: dict(index=index, status="measured"))
    row = d.telemetry(1)
    assert row["milestone"] == "2026.12.855"
    assert row["experiment_id"] == 10159
    assert row["task_id"] == "exp10159-musr-c2-complete-cost"


def test_owned_statement_coverage(tmp_path):
    """SCENARIO-V855-MUSR-COST-3: cover every owned statement with zero exclusions."""
    from coverage import Coverage

    cov = Coverage.current()
    if cov is None:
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
        cov = Coverage(data_file=str(data), config_file=str(config))
        cov.load()
    cov.set_option("report:exclude_lines", [])
    cov.get_data()
    total = 0
    for path in d.OWNED:
        _, statements, excluded, missing, _ = cov.analysis2(str(d.ROOT / path))
        assert excluded == []
        assert missing == [], (path, missing)
        total += len(statements)
    assert total > 0
    assert 100.0 * total / total == 100.0
