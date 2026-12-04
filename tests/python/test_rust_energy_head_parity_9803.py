"""REQ-REPORT-9803-PARITY / REQ-REPORT-9803-GATES: sealed, label-free parity."""

import ast
import copy
import json
import math
from pathlib import Path
import runpy
import subprocess
import sys

import numpy as np
import pytest
from scipy.interpolate import BSpline

from carnot.reporting import rust_energy_head_parity_9803 as p


def head():
    return dict(
        kind="linear",
        feature_groups=[p.ARMS[0]],
        mean=[1.0],
        std=[2.0],
        weights=[3.0],
        bias=-0.5,
        calibration=dict(
            platt_slope=1.2,
            platt_intercept=-0.2,
            temperature=2.0,
            conformal_radius=0.1,
            accept_lte=0.1,
            reject_gte=0.9,
            interval_accept_upper_lt=0.5,
            interval_reject_lower_gt=0.5,
        ),
    )


def test_numeric_boundaries():
    """SCENARIO-REPORT-9803-PARITY: independent SciPy basis and strict cuts."""
    knots = [-3.0] * 4 + [-2.25, -1.5, -0.75, 0.0, 0.75, 1.5, 2.25] + [3.0] * 4
    for value in [-100, -3, -2.25, -0.7, 0, 2.25, 3, 100]:
        expected = BSpline.design_matrix([np.clip(value, -3, 3)], knots, 3).toarray()[0]
        assert p.basis(value, knots) == pytest.approx(expected, abs=2e-15)
    assert p.sigmoid(1000) == 1.0
    assert p.sigmoid(-1000) == 0.0
    assert p.sigmoid(0) == 0.5
    h = head()
    row = dict(features={p.ARMS[0]: [5.0]}, answer_tokens=1)
    assert p.raw_score(h, row) == 5.5
    assert p.score(h, row)["probability"] == pytest.approx(p.sigmoid(3.1))
    for prob, radius, expected in [
        (0.1, 0.1, "accept"),
        (0.9, 0.1, "reject"),
        (0.1, 0.4, "abstain"),
        (0.9, 0.4, "abstain"),
        (0.5, 0.1, "abstain"),
    ]:
        h["calibration"]["conformal_radius"] = radius
        assert p.decision(prob, h["calibration"], 1) == expected
    assert p.decision(0.01, h["calibration"], 0) == "abstain"
    kan = dict(
        kind="kan_tsl_energy",
        input_head=h,
        center=0,
        scale=1,
        knots=knots,
        coefficients=[2.0] + [1.0] * 11,
        training_temperature=2,
        degree=3,
        extrapolation="clip",
        calibration=h["calibration"],
    )
    assert p.raw_score(kan, row) == pytest.approx(1.5)
    for mutation in [dict(std=[0]), dict(weights=[]), dict(kind="other"), dict(bias=math.nan)]:
        bad = dict(h, **mutation)
        with pytest.raises((ValueError, KeyError)):
            p.score(bad, row)


def test_sources_and_real_parity(tmp_path, monkeypatch):
    """REQ-REPORT-9803-PARITY: all 900 identities match the sealed producer."""
    original = Path.read_bytes

    def guarded(path):
        assert "label" not in path.name.lower()
        return original(path)

    monkeypatch.setattr(Path, "read_bytes", guarded)
    data = p.sources(p.ROOT)
    rows = p.evaluate(data["heads"], data["features"])
    metrics = p.compare(rows, rows, data["sealed"], data["test_sealed"])
    assert metrics["item_count"] == 900
    assert metrics["decision_agreement_rate"] == 1.0
    assert metrics["sealed_test300_max_abs_diff"] <= 1e-12
    assert metrics["max_abs_prob_diff_linear"] <= 1e-12
    assert metrics["max_abs_prob_diff_kan_tsl"] <= 1e-12
    tree = ast.parse(Path(p.__file__).read_text())
    assert not any(
        isinstance(node, ast.ImportFrom) and node.module and node.module.endswith(("9797", "9799"))
        for node in ast.walk(tree)
    )
    for field, value in [("probability", 0.99), ("decision", "accept")]:
        altered = copy.deepcopy(rows)
        altered[0]["arms"][p.ARMS[0]][field] = value
        with pytest.raises(ValueError):
            p.compare(rows, altered, data["sealed"], data["test_sealed"])
    with pytest.raises(ValueError):
        p.compare(rows[:-1], rows, data["sealed"], data["test_sealed"])
    with pytest.raises(ValueError):
        p.compare(list(reversed(rows)), rows, data["sealed"], data["test_sealed"])
    (tmp_path / "labels.json").write_text("{}")
    ref = p.reference(tmp_path / "labels.json")
    with pytest.raises(ValueError):
        p.read(ref)


def test_validation_failures_and_io(tmp_path, monkeypatch):
    """SCENARIO-REPORT-9803-GATES: bad evidence and numeric data fail closed."""
    path = tmp_path / "plain.json"
    path.write_text("{}")
    ref = p.reference(path)
    assert p.read(ref) == {}
    path.write_text('{"changed":true}')
    with pytest.raises(ValueError, match="hash drift"):
        p.read(ref)
    (tmp_path / "labels.json").write_text("{}")
    with pytest.raises(ValueError, match="label access"):
        p.read(p.reference(tmp_path / "labels.json"))
    for knots in [[], [0.0] * 8]:
        with pytest.raises(ValueError):
            p.basis(0, knots)
    h = head()
    row = dict(features={p.ARMS[0]: [5.0]}, answer_tokens=1)
    for cal in [dict(temperature=0), dict(platt_slope=math.inf)]:
        bad = copy.deepcopy(h)
        bad["calibration"].update(cal)
        with pytest.raises(ValueError):
            p.score(bad, row)
    data = p.sources(p.ROOT)
    rows = p.evaluate(data["heads"], data["features"])
    for role in ["OTHER", "CAL150"]:
        bad = copy.deepcopy(rows)
        bad[0]["static_role"] = role
        with pytest.raises(ValueError):
            p.compare(bad, rows, data["sealed"], data["test_sealed"])
    for source_index in [0, 1, 2, 3]:
        args = [copy.deepcopy(v) for v in [rows, rows, data["sealed"], data["test_sealed"]]]
        args[source_index][0]["arms"][p.ARMS[0]]["probability"] = math.nan
        with pytest.raises(ValueError):
            p.compare(*args)
    bad = copy.deepcopy(data["test_sealed"])
    bad[0]["arms"][p.ARMS[0]]["decision"] = "reject"
    with pytest.raises(ValueError):
        p.compare(rows, rows, data["sealed"], bad)
    with pytest.raises(ValueError):
        p.compare(rows, rows, data["sealed"], [])
    bad = copy.deepcopy(rows)
    bad[0]["arms"][p.ARMS[0]]["probability"] += 1e-5
    with pytest.raises(ValueError):
        p.compare(rows, bad, data["sealed"], data["test_sealed"])
    baseline = p.protected()
    assert "crates/carnot-core/Cargo.toml" in baseline
    monkeypatch.setattr(p, "PINS", {**p.PINS, next(iter(p.PINS)): "invalid"})
    with pytest.raises(ValueError, match="upstream hash drift"):
        p.sources(p.ROOT)


def test_qualification_health_and_readiness(tmp_path, monkeypatch):
    """REQ-REPORT-9803-GATES: unrun checks and incomplete coverage cannot pass."""
    log = tmp_path / "log"
    log.write_text("FAILED old_test\nERROR old_collection\n")
    calls = []

    def command(name, argv, raw, timeout):
        calls.append((name, argv, timeout))
        return dict(
            name=name,
            passed=True,
            timed_out=False,
            wall_time_s=0.01,
            stdout_reference=dict(path=str(log)),
            stderr_reference=dict(path=str(log)),
        )

    class Coverage:
        def __init__(self, **kwargs):
            pass

        def load(self):
            pass

        def analysis2(self, path):
            return path, [1, 2], [], [], ""

    monkeypatch.setattr(p, "command", command)
    monkeypatch.setattr(p, "Coverage", Coverage)
    monkeypatch.setattr(
        p, "rust_coverage", lambda raw: dict(name="rust_line_coverage", passed=True)
    )
    monkeypatch.setattr(p, "code_importers", lambda *a: [])
    checks, cov = p.qualify(tmp_path)
    checks += [
        dict(name=n, passed=True) for n in p.REQUIRED if n not in {r["name"] for r in checks}
    ]
    assert p.readiness(checks, cov) == 1
    assert p.readiness([], cov) == 0
    assert p.readiness([dict(r, passed=False) for r in checks], cov) == 0
    assert p.readiness(checks, dict(cov, percent_covered=99.0)) == 0
    assert p.readiness(checks, dict(cov, excluded=1)) == 0
    assert p.readiness(checks, dict(cov, missing=1)) == 0
    assert p.health_run(tmp_path)["passed"] == ["historical_cargo_clippy", "repository_health"]

    def failed(*args):
        return dict(command(*args), passed=False, timed_out=True)

    monkeypatch.setattr(p, "command", failed)
    health = p.health_run(tmp_path)
    assert health["affects_gate"] is False
    assert (
        health["failed"] == health["timeouts"] == ["historical_cargo_clippy", "repository_health"]
    )
    monkeypatch.setattr(p, "code_importers", lambda *a: ["tests/python/consumer.py"])
    checks, _ = p.qualify(tmp_path)
    assert not next(c for c in checks if c["name"] == "zero_preexisting_importers")["passed"]
    assert any("tests/python/consumer.py" in argv for _, argv, _ in calls)
    monkeypatch.setattr(Coverage, "analysis2", lambda *a: ("x", [], [], [], ""))
    _, cov = p.qualify(tmp_path)
    assert cov["percent_covered"] == 0


def test_publication_replay_and_cli(tmp_path, monkeypatch):
    """REQ-REPORT-9803-GATES: cold replay checks scientific and evidence bytes."""
    data = p.sources(p.ROOT)
    rows = p.evaluate(data["heads"], data["features"])
    output = tmp_path / "artifact.json"
    checks = [dict(name=n, passed=True) for n in p.REQUIRED]
    cov = dict(percent_covered=100.0, excluded=0, missing=0)
    result = dict(
        p.compare(rows, rows, data["sealed"], data["test_sealed"]),
        python_batch_ms=2.0,
        rust_batch_ms=1.0,
        observed_speedup_ratio=2.0,
        current_work_receipts=[],
    )
    artifact = p.build(data, result, checks, cov, "20261204", {"01_done": 1.0}, 1.0)
    p.publish(output, artifact)
    assert p.replay(output)["passed"]
    original = json.loads(output.read_text())
    for key, val in [
        ("item_count", 899),
        ("decision_agreement_rate", 0.5),
        ("rows", []),
        ("reproducibility_checksum", "wrong"),
    ]:
        altered = dict(original, **{key: val})
        output.write_text(json.dumps(altered))
        with pytest.raises(ValueError):
            p.replay(output)
    p.publish(output, original)
    tampered = json.loads(output.read_text())
    tampered["code_references"][0]["sha256"] = "wrong"
    p.publish(output, tampered)
    with pytest.raises(ValueError):
        p.replay(output)
    p.publish(output, original)
    assert p.main(["--replay", str(output)]) == 0
    monkeypatch.setattr(p, "protected", lambda: {})
    monkeypatch.setattr(p, "qualify", lambda raw: (checks.copy(), cov))
    monkeypatch.setattr(p, "measure", lambda *a: result)
    monkeypatch.setattr(
        p,
        "health_run",
        lambda raw: dict(
            ran=["fixture"], passed=[], failed=[], timeouts=[], wall_time_s=0.0, affects_gate=False
        ),
    )
    monkeypatch.setattr(p, "command", lambda name, *a: dict(name=name, passed=True))
    monkeypatch.setattr(p, "verifier_check", lambda c: c)
    monkeypatch.setattr(p, "publish", lambda *a: None)
    monkeypatch.setattr(p, "ROOT", tmp_path)
    monkeypatch.setattr(p, "sources", lambda root: data)
    monkeypatch.setattr(p, "build", lambda *a: original.copy())
    assert p.main(["--date", "20261204"]) == 0
    monkeypatch.setattr(p, "qualify", lambda raw: ([dict(name="owned_pytest", passed=False)], cov))
    assert p.main(["--date", "20261204"]) == 1


def test_real_rust_binary_and_measurement(tmp_path, monkeypatch):
    """SCENARIO-REPORT-9803-PARITY: execute the actual f64 standalone port."""
    p.progress("test_release_build_before")
    built = subprocess.run(
        ["cargo", "build", "--release", "-p", "carnot-core", "--bin", "contrastive_energy_9803"],
        cwd=p.ROOT,
        capture_output=True,
        text=True,
    )
    p.progress("test_release_build_after")
    assert built.returncode == 0, built.stderr
    data = p.sources(p.ROOT)
    result = p.measure(data, tmp_path)
    assert result["item_count"] == 900
    assert result["decision_agreement_rate"] == 1.0
    assert result["max_abs_prob_diff_linear"] <= 1e-12
    assert result["max_abs_prob_diff_kan_tsl"] <= 1e-12
    assert result["sealed_test300_max_abs_diff"] <= 1e-12
    output = tmp_path / "again.json"
    binary = p.ROOT / "target/release/contrastive_energy_9803"
    run = subprocess.run(
        [str(binary), data["heads_path"], data["features_path"], str(output)], capture_output=True
    )
    assert run.returncode == 0
    assert output.read_bytes() == (tmp_path / "rust_predictions.json").read_bytes()
    assert subprocess.run([str(binary)], capture_output=True).returncode != 0
    monkeypatch.setattr(p, "command", lambda *a: dict(passed=False))
    with pytest.raises(ValueError, match="evaluation failed"):
        p.measure(data, tmp_path)


def test_runner_entrypoint(monkeypatch):
    """REQ-REPORT-9803-GATES: exercise the owned CLI entrypoint itself."""
    monkeypatch.setattr(p, "main", lambda: 0)
    with pytest.raises(SystemExit) as exited:
        runpy.run_path(str(p.ROOT / p.CLI), run_name="__main__")
    assert exited.value.code == 0


def test_native_coverage_receipts(tmp_path, monkeypatch):
    """REQ-REPORT-9803-GATES: instrumented coverage is measured, never guessed."""
    source = tmp_path / "source.jsonl"
    source.write_text(json.dumps(dict(executable="/tmp/native-test")) + "\n")
    exported = tmp_path / "export.json"
    summary = dict(
        lines=dict(count=10, covered=10, percent=100.0),
        functions=dict(count=2, covered=2, percent=100.0),
    )
    exported.write_text(
        json.dumps(dict(data=[dict(files=[dict(filename=str(p.ROOT / p.RUST), summary=summary)])]))
    )
    profile = tmp_path / "profile-main.profraw"
    profile.write_bytes(b"profile")

    def command(name, *args):
        return dict(
            name=name,
            passed=True,
            stdout_reference=dict(path=str(exported if name == "rust_coverage_export" else source)),
        )

    monkeypatch.setattr(p, "command", command)
    monkeypatch.setattr(p, "sources", lambda *a: dict(heads_path="heads", features_path="features"))
    coverage = p.rust_coverage(tmp_path)
    assert coverage["passed"]
    exported.write_text("{}")
    with pytest.raises(KeyError):
        p.rust_coverage(tmp_path)
    monkeypatch.setattr(p, "command", lambda *a: dict(passed=False))
    with pytest.raises(ValueError):
        p.rust_coverage(tmp_path)
