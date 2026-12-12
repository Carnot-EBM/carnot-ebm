"""REQ-V855-MUSR-RUST-1..6: check native science and honest receipts."""

import ast
from copy import deepcopy
import importlib
import json
import math
from pathlib import Path
import runpy
from unittest.mock import Mock

import numpy as np
import pytest

from carnot.reporting import musr_rust_parity_10160 as m
from carnot.reporting.current_work_receipt import atomic_json, canonical_hash
from carnot.reporting.mmlu_admission_10134 import clock_state, verifier_check


@pytest.fixture(scope="module")
def data():
    return m.sources(m.ROOT)


@pytest.fixture(scope="module")
def python(data):
    return m.evaluate(data)


def checks():
    return [dict(name=n, passed=True) for n in m.REQUIRED]


def test_identity_and_fail_closed(data, python, tmp_path):
    """REQ-V855-MUSR-RUST-5: bind identity and complete gate evidence."""
    result = m.compare(data, python, python)
    clock = clock_state()
    m.mark(clock, "unit")
    coverage = dict(percent_covered=100.0, missing=0, excluded=0)
    value = m.build(data, result, checks(), coverage, {}, "20261212", clock)
    assert value["milestone"] == "2026.12.855"
    assert value["task_id"] == "exp10160-musr-rust-parity"
    assert type(value["experiment_id"]) is int and value["experiment_id"] == 10160
    assert type(value["random_seed"]) is int and value["random_seed"] == 10160
    assert value["gate_policy"] == "current_milestone_only_v1"
    assert value["owned_statement_coverage"]["percent_covered"] == 100.0
    assert value["head_count"] == 31 and value["item_count"] == 300
    assert value["musr_rust_parity_ready_score"] == 1
    assert value["label_access_count"] == 0 and value["evaluator_vault_unopened"] is True
    assert value["MODEL_SPECS"] == [] and value["verifier_is_oracle"] is False
    assert value["inference_substrate_class"] == "no_model_load"
    assert type(value["duration_s"]) is float
    assert math.isfinite(value["duration_s"]) and value["duration_s"] > 0
    for bad_checks, bad_cov in [
        (checks()[:-1], coverage),
        (checks() + checks()[:1], coverage),
        (checks(), dict(coverage, missing=1)),
    ]:
        assert (
            m.build(data, result, bad_checks, bad_cov, {}, "20261212", clock)[
                "musr_rust_parity_ready_score"
            ]
            == 0
        )
    path = tmp_path / "candidate.json"
    m.publish(path, value)
    saved = json.loads(path.read_bytes())
    checksum = saved.pop("reproducibility_checksum")
    assert checksum == canonical_hash(saved)
    assert checksum.startswith("sha256:") and len(checksum) == 71
    assert len(saved["per_unit_rows"]) == 300 and len(saved["rows"]) == 31
    assert path.stat().st_size < 10_000_000
    assert set(saved["parity_summary"]) == set(m.DIFFS)
    assert saved["max_abs_parity_diff_overall"] <= 1e-12


@pytest.mark.parametrize("severity,expected", [(-1, True), (0, True), (1, False), (2, False)])
def test_verifier(severity, expected):
    """REQ-V855-MUSR-RUST-4: info flags with exit one must pass."""
    flags = (
        []
        if severity == -1
        else [dict(severity={0: "info", 1: "warning", 2: "critical"}[severity])]
    )
    report = dict(
        loaded=True,
        max_severity=severity,
        flags=flags,
        flag_count=len(flags),
        warning_count=int(severity == 1),
        critical_count=int(severity == 2),
    )
    assert m.verifier_check is verifier_check
    assert verifier_check(report, False, int(severity >= 0)) is expected
    assert not verifier_check(report, True, 0)
    if severity == 0:
        assert report["flag_count"] >= 1
        assert verifier_check(report, False, 1)


@pytest.mark.parametrize("values", [[float(np.spacing(1.0))] * 2, [1e-14, 0.0]])
def test_tied_and_mixed_rows(data, python, tmp_path, values):
    """SCENARIO-V855-MUSR-RUST-3: both real checkers accept numerical ties."""
    clock = clock_state()
    result = m.compare(data, python, python)
    m.mark(clock, "synthetic_comparison")
    value = m.build(
        data,
        result,
        checks(),
        dict(percent_covered=100.0, missing=0, excluded=0),
        {},
        "20261212",
        clock,
    )
    for i, row in enumerate(value["per_unit_rows"]):
        row["parity_summary"] = dict.fromkeys(m.DIFFS, values[i % 2])
    assert all(not any(w in key for w in ["score", "rate", "mean", "delta"]) for key in m.DIFFS)
    candidate = tmp_path / "candidate.json"
    m.publish(candidate, value)
    receipts = m.qa(candidate, tmp_path / "qa")
    assert all(c["passed"] and c["exit_code"] in (0, 1) for c in receipts), receipts


def test_direct_imports():
    """REQ-V855-MUSR-RUST-4: imports name the defining module."""
    for name in m.OWNED:
        tree = ast.parse((m.ROOT / name).read_text())
        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom) and (node.module or "").startswith("carnot."):
                module = importlib.import_module(node.module)
                for alias in node.names:
                    if callable(getattr(module, alias.name)):
                        definitions = ast.parse(Path(module.__file__).read_text()).body
                        assert any(
                            isinstance(d, ast.FunctionDef | ast.ClassDef) and d.name == alias.name
                            for d in definitions
                        ), (node.module, alias.name)


def test_custody_and_drift(data, python, tmp_path):
    """SCENARIO-V855-MUSR-RUST-1: public receipts cannot drift."""
    assert len(data["input"]["rows"]) == 300
    assert len(data["input"]["heads"]) == 31
    assert "hallufield_thermo_energy" in data["input"]["heads"]
    assert set(data["input"]["cal_losses"]) == {0, 1}
    with pytest.raises(ValueError, match="ambiguous"):
        m.recover_losses(np.full(90, 0.5), data["sealed_policies"][m.PRIMARY], m.recipes())
    bad = deepcopy(python)
    bad["rows"][0]["arms"][m.CORE[0]]["probability"] += 0.1
    with pytest.raises(ValueError):
        m.compare(data, python, bad)
    bad["rows"] = bad["rows"][:-1]
    with pytest.raises(ValueError):
        m.compare(data, python, bad)
    atomic_json(tmp_path / "bad.json", {})
    assert not m.replay(tmp_path / "bad.json")["passed"]


def test_cli_entry(monkeypatch):
    """REQ-V855-MUSR-RUST-6: start the clock before imports."""
    monkeypatch.setattr(m, "main", lambda *a, **k: 0)
    with pytest.raises(SystemExit) as result:
        runpy.run_path(str(m.ROOT / m.CLI), run_name="__main__")
    assert result.value.code == 0


def test_native_and_replay(data, python, tmp_path):
    """SCENARIO-V855-MUSR-RUST-5: real native recomputation backs replay."""
    result = m.measure(data, tmp_path)
    assert result["decision_agreement_rate"] == 1.0
    assert all(v <= 1e-12 for v in result["parity_summary"].values())
    candidate = tmp_path / "candidate.json"
    m.publish(
        candidate,
        m.build(
            data,
            result,
            checks(),
            dict(percent_covered=100.0, missing=0, excluded=0),
            {},
            "20261212",
            dict(began=0.0, started_at="unit", boundary=1.0, phases={}),
        ),
    )
    assert m.replay(candidate)["passed"]
    value = json.loads(candidate.read_bytes())
    value["rows"][0]["parity_summary"][m.DIFFS[0]] = 0.1
    m.publish(candidate, value)
    assert not m.replay(candidate)["passed"]


def test_gate_plumbing(data, python, tmp_path, monkeypatch):
    """REQ-V855-MUSR-RUST-4: missing checks fail while health has no vote."""
    log = tmp_path / "out"
    log.write_text(
        '{"reports": [{"loaded": true, "max_severity": -1, "flags": []}], "ast": "Crate {"}'
    )
    receipt = dict(
        name="mock",
        passed=True,
        timed_out=False,
        exit_code=0,
        wall_time_s=1.0,
        stdout_reference=dict(path=str(log)),
        stderr_reference=dict(path=str(log)),
    )
    calls = []

    def run(name, argv, raw, timeout=600):
        calls.append((name, argv))
        return dict(receipt, name=name)

    monkeypatch.setattr(m, "run", run)
    monkeypatch.setattr(m, "code_importers", lambda *a: ["tests/python/direct.py"])
    cov = Mock()
    cov.analysis2.return_value = ("", [1, 2], [], [], "")
    monkeypatch.setattr(m, "Coverage", lambda **k: cov)
    actual, coverage = m.qualify(tmp_path)
    assert coverage["percent_covered"] == 100.0
    assert coverage["missing"] == coverage["excluded"] == 0
    assert any(c["name"] == "ast_importers" for c in actual)
    assert "--strict" in next(argv for name, argv in calls if name == "mypy")
    assert "--rcfile=/dev/null" in next(argv for name, argv in calls if name == "owned_pytest")
    cov.analysis2.return_value = ("", [1, 2], [], [2], "")
    _, missing = m.qualify(tmp_path)
    assert missing["percent_covered"] == 50.0
    qa = m.qa(tmp_path / "candidate", tmp_path)
    assert all(r["passed"] for r in qa)
    log.write_text("{}")
    assert not m.qa(tmp_path / "candidate", tmp_path)[0]["passed"]
    log.write_text('{"reports": []}')
    assert not m.qa(tmp_path / "candidate", tmp_path)[0]["passed"]
    assert m.cargo("build", release=True)[1:3] == ["build", "--release"]
    assert m.cargo("clippy")[-3:] == ["--", "-D", "warnings"]
    monkeypatch.setattr(m, "command", lambda *a: dict(receipt, name=a[0]))
    monkeypatch.undo()


def test_main_orchestration(data, python, tmp_path, monkeypatch):
    """REQ-V855-MUSR-RUST-6: publish only measured current gates."""
    result = m.compare(data, python, python)
    monkeypatch.setattr(m, "sources", lambda *a: data)
    monkeypatch.setattr(m, "measure", lambda *a: result)
    monkeypatch.setattr(
        m,
        "qualify",
        lambda *a: (
            [c for c in checks() if c["name"] not in ["nonmutation", "cold_replay", *m.QA]],
            dict(percent_covered=100.0, missing=0, excluded=0),
        ),
    )
    monkeypatch.setattr(m, "run", lambda name, *a, **k: dict(name=name, passed=True))
    monkeypatch.setattr(m, "qa", lambda *a: [dict(name=n, passed=True) for n in m.QA])
    health = dict(
        ran=["historical"], failed=["old_failure"], timeouts=["old_timeout"], affects_gate=False
    )
    monkeypatch.setattr(m, "health_run", lambda *a: health)
    output = tmp_path / "final.json"
    assert m.main(["--date", "20261212", "--output", str(output), "--raw", str(tmp_path)]) == 0
    saved = json.loads(output.read_bytes())
    assert saved["health_run"] == health
    assert saved["verdict_class"] == "positive"
    assert saved["musr_rust_parity_ready_score"] == 1


def test_child_and_health_receipts(tmp_path, monkeypatch):
    """REQ-V855-MUSR-RUST-6: retain old failures without changing gates."""
    log = tmp_path / "health.log"
    log.write_text("FAILED old_test\nERROR old_collection\nerror: shared clippy\n")
    calls = []

    def command(name, argv, raw, timeout):
        calls.append(name)
        return dict(
            name=name,
            argv=argv,
            passed=False,
            timed_out=name == "repository_health",
            exit_code=1,
            wall_time_s=0.01,
            stdout_reference=dict(path=str(log)),
            stderr_reference=dict(path=str(log)),
        )

    monkeypatch.setattr(m, "command", command)
    result = m.run("child", ["test"], tmp_path, 1)
    assert not result["passed"]
    result = m.health_run(tmp_path)
    assert result["affects_gate"] is False
    assert result["timeouts"] == ["repository_health"]
    assert result["failed"] == [
        "package_clippy",
        "package_fmt",
        "historical_e2e",
        "repository_health",
    ]
    assert "FAILED old_test" in result["failure_details"]
    assert calls == [
        "child",
        "package_clippy",
        "package_fmt",
        "historical_e2e",
        "repository_health",
    ]


def test_heartbeat(monkeypatch):
    """REQ-V855-MUSR-RUST-6: flush progress while a child is silent."""
    stop = Mock()
    stop.wait.side_effect = [False, True]
    lines = []
    monkeypatch.setattr(m, "progress", lines.append)
    m.heartbeat(stop, "child")
    assert lines == ["child_heartbeat"]


@pytest.mark.parametrize("passed", [True, False])
def test_main_cold_exit(tmp_path, monkeypatch, passed):
    """SCENARIO-V855-MUSR-RUST-5: the CLI returns the replay verdict."""
    monkeypatch.setattr(m, "replay", lambda path: dict(passed=passed))
    assert m.main(["--cold-replay", str(tmp_path / "candidate.json")]) == int(not passed)


def test_missing_duration_fails_closed(data, python, tmp_path):
    """REQ-V855-MUSR-RUST-4: absent duration must fail the real verifier."""
    clock = clock_state()
    m.mark(clock, "synthetic")
    value = m.build(
        data,
        m.compare(data, python, python),
        checks(),
        dict(percent_covered=100.0, missing=0, excluded=0),
        {},
        "20261212",
        clock,
    )
    del value["duration_s"]
    candidate = tmp_path / "candidate.json"
    m.publish(candidate, value)
    receipt = m.qa(candidate, tmp_path / "qa")[0]
    assert not receipt["passed"]
    assert receipt["exit_code"] != 0


def test_full_policy_scope(data, python):
    """REQ-V855-MUSR-RUST-2: every sealed policy has numerical evidence."""
    assert set(python["diagnostics"][m.PRIMARY]) == set(data["sealed_policies"][m.PRIMARY])
    assert {
        "cic",
        "shift_jev",
        "geoca",
        "tecp",
        "cpr",
        "compcrc",
        "fst_cp",
        "betting_ecrc",
        "slice",
    } <= set(python["diagnostics"][m.PRIMARY])
    assert sum(r["static_role"] == "TEST90" for r in data["input"]["rows"]) == 90
