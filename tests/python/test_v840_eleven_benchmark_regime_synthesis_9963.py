"""REQ-SYNTHESIS-9963-1..5: immutable evidence, analytic pools and publication gates."""

from __future__ import annotations

from copy import deepcopy
import json
from pathlib import Path
import runpy
import sys
from typing import Any

import pytest

from carnot.reporting import eleven_benchmark_regime_synthesis_9963 as s


@pytest.fixture(scope="module")
def science() -> dict[str, Any]:
    return s.synthesize(s.ROOT)


def effect(point: float, width: float = 0.196) -> dict[str, Any]:
    return dict(point=point, lower=point - width, upper=point + width)


def test_analytic_random_effects() -> None:
    """REQ-SYNTHESIS-9963-3: equal effects, heterogeneity and singleton conventions."""
    same = s.random_effects([effect(0.2), effect(0.2)])
    assert same["point"] == pytest.approx(0.2)
    assert same["tau2"] == same["I2"] == 0
    assert same["variance"] == pytest.approx((0.196 / s.Z95) ** 2 / 2)
    mixed = s.random_effects([effect(-0.4), effect(0.4)])
    assert mixed["point"] == pytest.approx(0)
    assert mixed["Q"] == pytest.approx(2 * 0.4**2 / (0.196 / s.Z95) ** 2)
    assert mixed["tau2"] == pytest.approx(0.32 - (0.196 / s.Z95) ** 2)
    assert mixed["I2"] > 90
    assert sum(mixed["weights"]) == pytest.approx(1)
    single = s.random_effects([effect(0.2)])
    assert single["ci95"] == pytest.approx([0.004, 0.396])
    for bad in [[], [effect(float("nan"))], [effect(0, 0)], [effect(0, -1)]]:
        with pytest.raises(ValueError):
            s.random_effects(bad)
    with pytest.raises(ValueError):
        s.require(False, "closed")


def test_exact_real_roster_and_matrix(science: dict[str, Any]) -> None:
    """REQ-SYNTHESIS-9963-1..4: every source and every frozen arm is represented."""
    assert science["benchmark_count"] == 11
    assert science["total_sealed_test_items"] == 3200
    assert science["label_access_count"] == 0
    assert len(science["rows"]) == len(science["leave_one_benchmark_out_summary"]) == 11
    assert len(science["mycelium_regime_stratification"]) == 5
    matrix = science["transfer_matrix_summary"]
    assert len(matrix["matrix"]) == 11
    observed = 0
    for entry, row, reference in zip(
        s.ROSTER, science["rows"], science["authenticated_audit_references"], strict=True
    ):
        audit = json.loads((s.ROOT / reference["path"]).read_text())
        assert row["benchmark"] == entry["benchmark"]
        assert row["energy"] == {k: audit["static_arm_metrics"][s.PRIMARY][k] for k in s.METRICS}
        assert row["control"] == {k: audit["static_arm_metrics"][s.CONTROL][k] for k in s.METRICS}
        for metric in s.METRICS:
            assert row[metric + "_delta"] == row["paired_bootstrap_contrast"][metric]["point"]
        omitted = next(
            x
            for x in science["leave_one_benchmark_out_summary"]
            if x["omitted"] == row["benchmark"]
        )
        assert omitted["pooled"]["auroc"]["k"] == 10
        expected = {k for k in audit["static_arm_metrics"] if "transfer" in k}
        assert set(row["zero_shot_transfer_scores"]) == expected
        observed += len(expected)
    assert matrix["observed_arm_count"] == observed
    assert matrix["matrix"]["mmlupro"]["general"] == []
    assert len(matrix["matrix"]["tool"]["mmlupro"]) == 2
    summ = next(r for r in science["rows"] if r["benchmark"] == "summ")
    assert summ["paired_result"] == "win"
    assert summ["pure_cal_fst_cp"]["evidence"][s.PRIMARY]["0.2"]["calibration_certified"] is True
    assert science["rows"][0]["pure_cal_fst_cp"]["available"] is False
    assert s.interval_result(effect(-1)) == "loss"
    assert s.interval_result(effect(0)) == "inconclusive"
    assert s.interval_result(effect(1)) == "win"


def test_authentication_and_schema_fail_closed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """SCENARIO-SYNTHESIS-9963-1: rehashed identity, incomplete and byte drift fail."""
    entry = deepcopy(s.ROSTER[0])
    source = json.loads((s.ROOT / entry["path"]).read_text())
    target = tmp_path / entry["path"]
    target.parent.mkdir(parents=True)
    for field, value in [
        ("experiment_id", -1),
        ("test_sample_size", 1),
        ("honest_verdict", "partial_fake"),
    ]:
        data = dict(source, **{field: value})
        target.write_text(json.dumps(data))
        entry["sha256"] = s.file_hash(target)
        with pytest.raises(ValueError):
            s.authenticate(tmp_path, [entry])
    target.write_text("{}")
    entry["sha256"] = "sha256:" + "0" * 64
    with pytest.raises(ValueError, match="sha256"):
        s.authenticate(tmp_path, [entry])
    with pytest.raises(ValueError, match="primary_contrast"):
        s.extract(dict(source, paired_bootstrap_contrasts=[]), entry)
    broken = deepcopy(source)
    broken["static_arm_metrics"][s.PRIMARY]["auroc"] += 0.1
    with pytest.raises(ValueError, match="point"):
        s.extract(broken, entry)


@pytest.mark.parametrize(
    "severity,exit_code,flags,expected",
    [
        (-1, 0, [], True),
        (0, 1, [{"severity": "info"}], True),
        (1, 1, [{"severity": "warning"}], False),
        (2, 1, [{"severity": "critical"}], False),
        (-1, 2, [], False),
        (-1, -9, [], False),
    ],
)
def test_unified_verifier(
    severity: int, exit_code: int, flags: list[dict[str, str]], expected: bool
) -> None:
    """SCENARIO-SYNTHESIS-9963-3: explicit clean and info-only acceptance."""
    receipt = dict(
        stdout=json.dumps(dict(reports=[dict(loaded=True, max_severity=severity, flags=flags)])),
        timed_out=False,
        exit_code=exit_code,
    )
    assert s.verifier_check(receipt)["passed"] is expected
    receipt["timed_out"] = True
    assert not s.verifier_check(receipt)["passed"]


@pytest.mark.parametrize(
    "payload",
    [
        "bad json",
        "{}",
        '{"reports":[]}',
        '{"reports":[{}]}',
        '{"reports":[null]}',
        '{"reports":[{"loaded":true,"max_severity":null}]}',
    ],
)
def test_malformed_verifier(payload: str) -> None:
    """REQ-SYNTHESIS-9963-5: malformed output cannot masquerade as a clean report."""
    assert not s.verifier_check(dict(stdout=payload, timed_out=False, exit_code=0))["passed"]


def passing_checks() -> list[dict[str, Any]]:
    return [dict(name=n, passed=True) for n in s.REQUIRED]


def coverage() -> dict[str, Any]:
    return dict(percent_covered=100.0, excluded=0, statements=1, missing=0)


def health() -> dict[str, Any]:
    return dict(
        ran=[], passed=[], failed=["old_failure"], timeouts=[], wall_time_s=0.0, affects_gate=False
    )


def test_identity_verdict_and_health_isolation(science: dict[str, Any]) -> None:
    """REQ-SYNTHESIS-9963-5: metadata exactness, two-axis rule and health isolation."""
    clock = s.new_clock(1)
    s.finish(clock, "first")
    s.finish(clock, "second")
    spans = clock["phases"]
    assert spans[0]["end_monotonic_ns"] == spans[1]["start_monotonic_ns"]
    with pytest.raises(ValueError, match="duplicate"):
        s.finish(clock, "first")
    value = s.build(science, passing_checks(), coverage(), health(), "20261208", clock)
    assert type(value["experiment_id"]) is int and value["experiment_id"] == 9963
    assert value["task_id"] == "exp9963-eleven-benchmark-regime-synthesis"
    assert value["milestone"] == "2026.12.840"
    assert value["eleven_benchmark_synthesis_ready_score"] == 1
    assert value["verdict_class"] == "null"
    assert value["honest_verdict"] == "complete_null_v840_eleven_benchmark_regime_synthesis"
    positive = deepcopy(science)
    for metric in s.METRICS:
        positive["pooled_random_effects_summary"][metric]["ci95"][0] = 0.01
    assert (
        s.build(positive, passing_checks(), coverage(), health(), "20261208", clock)[
            "verdict_class"
        ]
        == "positive"
    )
    positive["pooled_random_effects_summary"]["brier"]["ci95"][0] = 0
    assert (
        s.build(positive, passing_checks(), coverage(), health(), "20261208", clock)[
            "verdict_class"
        ]
        == "null"
    )
    for checks, cov in [
        ([], coverage()),
        (passing_checks(), dict(coverage(), excluded=1)),
        (passing_checks(), dict(coverage(), percent_covered=99.9)),
        ([dict(name=n, passed=False) for n in s.REQUIRED], coverage()),
    ]:
        rejected = s.build(science, checks, cov, health(), "20261208", clock)
        assert rejected["verdict_class"] == "disqualified"
        assert rejected["eleven_benchmark_synthesis_ready_score"] == 0


def test_command_and_qualification(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """REQ-SYNTHESIS-9963-5: exact subprocess evidence, import consumers and coverage."""
    out, err = tmp_path / "stdout", tmp_path / "stderr"
    out.write_text('{"reports":[{"loaded":true,"max_severity":-1,"flags":[]}]}')
    err.write_text("")
    monkeypatch.setattr(
        s,
        "supervised_run",
        lambda *a, **k: dict(
            name=a[0],
            exit_code=0,
            passed=True,
            timed_out=False,
            stdout_path=str(out),
            stderr_path=str(err),
            duration_s=0.0,
        ),
    )
    receipt = s.command("actual_wrapper", [sys.executable, "-V"], tmp_path)
    assert receipt["stdout"] == out.read_text()
    assert receipt["stderr"] == ""
    monkeypatch.setattr(s, "code_importers", lambda *a: ["tests/python/test_existing_consumer.py"])
    monkeypatch.setattr(s, "coverage_result", lambda *a: coverage())
    checks, cov = s.qualify(tmp_path)
    assert all(c["passed"] for c in checks)
    assert (
        "tests/python/test_existing_consumer.py"
        in next(c for c in checks if c["name"] == "ast_importer_check")["importer_tests"]
    )
    assert cov["percent_covered"] == 100
    assert all(c["passed"] for c in s.artifact_checks(tmp_path / "candidate.json", tmp_path))
    healthy = s.health_run(tmp_path)
    assert len(healthy["ran"]) == 2 and not healthy["affects_gate"]
    monkeypatch.setattr(
        s,
        "command",
        lambda name, *a, **k: dict(
            name=name, passed=False, timed_out=name == "repository_health", exit_code=1
        ),
    )
    unhealthy = s.health_run(tmp_path)
    assert unhealthy["failed"] == ["historical_e2e_018_021"]
    assert unhealthy["timeouts"] == ["repository_health"]


def test_coverage_parser(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """REQ-SYNTHESIS-9963-5: compute exact statement coverage, without exclusions."""

    class Tracer:
        def __init__(self, **kwargs: Any) -> None:
            pass

        def set_option(self, *args: Any) -> None:
            pass

        def load(self) -> None:
            pass

        def analysis2(self, path: str) -> tuple[str, list[int], list[int], list[int], str]:
            return path, [1, 2], [], [], ""

    monkeypatch.setattr(s, "Coverage", Tracer)
    result = s.coverage_result(tmp_path)
    assert result["statements"] == 4 and result["percent_covered"] == 100.0
    monkeypatch.setattr(Tracer, "analysis2", lambda *a: ("", [1], [9], [1], "1"))
    result = s.coverage_result(tmp_path)
    assert result["percent_covered"] == 0 and result["excluded"] == 2


def test_runner_replay_and_tampering(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, science: dict[str, Any]
) -> None:
    """SCENARIO-SYNTHESIS-9963-4: real science, private publication and replay rejection."""
    monkeypatch.setattr(s, "qualify", lambda *a: (passing_checks(), coverage()))
    monkeypatch.setattr(
        s,
        "artifact_checks",
        lambda *a: [
            dict(name=n, passed=True) for n in ["cold_replay", "verifier_check", "row_lint"]
        ],
    )
    monkeypatch.setattr(s, "health_run", lambda *a: health())
    output = tmp_path / "result.json"
    assert s.main(["--date", "20261208", "--output", str(output)]) == 0
    clean = json.loads(output.read_text())
    assert clean["eleven_benchmark_synthesis_ready_score"] == 1
    assert s.main(["--cold-replay", str(output)]) == 0
    assert s.replay(output)["passed"]
    for key, changed in [
        ("experiment_id", 9963.0),
        ("milestone", "wrong"),
        ("task_id", "wrong"),
        ("reproducibility_checksum", "wrong"),
        ("rows", []),
        ("verdict_class", "positive"),
        ("eleven_benchmark_synthesis_ready_score", 0),
        ("gate_policy", "wrong"),
        ("health_run", dict(health(), affects_gate=True)),
        ("owned_statement_coverage", dict(coverage(), excluded=1)),
    ]:
        output.write_text(json.dumps(dict(clean, **{key: changed})))
        assert not s.replay(output)["passed"], key
    assert s.main(["--cold-replay", str(output)]) == 1
    output.write_text("bad json")
    assert not s.replay(output)["passed"]
    monkeypatch.setattr(s, "qualify", lambda *a: ([], coverage()))
    with pytest.raises(ValueError, match="owned_gates"):
        s.main(["--output", str(output)])


def test_cli_entry(monkeypatch: pytest.MonkeyPatch) -> None:
    """REQ-SYNTHESIS-9963-5: execute every direct CLI statement under coverage."""
    monkeypatch.setattr(s, "main", lambda: 0)
    runpy.run_path(str(s.ROOT / s.CLI), run_name="imported_cli")
    with pytest.raises(SystemExit) as result:
        runpy.run_path(str(s.ROOT / s.CLI), run_name="__main__")
    assert result.value.code == 0
