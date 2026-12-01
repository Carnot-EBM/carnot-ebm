"""REQ-REPORT-9635: current-code gates, independent health and private replay."""

from copy import deepcopy
import json
import os
from pathlib import Path
import runpy
import subprocess

import pytest
from coverage import Coverage

from carnot.reporting import v815_forward_qualification as f
from carnot.reporting import v815_contract_evidence as e


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value))
    return e.ref(path)


@pytest.fixture
def operands(tmp_path):
    work = dict(sources=[], code_references=[], checks=[e.check("authority", 1, 1)], plan=[])
    checks = [
        dict(
            name=name,
            passed=True,
            exit_code=0,
            timed_out=False,
            stdout_reference=write(tmp_path / (name + ".out"), {}),
            stderr_reference=write(tmp_path / (name + ".err"), {}),
        )
        for name in f.REQUIRED
    ]
    coverage = dict(
        percent=100.0,
        complete=True,
        files=[dict(path=p, statements=1, missing=[], excluded=[]) for p in f.OWNED],
    )
    return work, checks, coverage


def test_pinned_authorities_and_phase_one_importers(tmp_path, monkeypatch):
    """REQ-REPORT-9635-AUTHORITY: full bytes and strict fields anchor Phase 1."""
    work = f.inspect(f.ROOT)
    assert len(work["sources"]) == 2 and all(r["passed"] for r in work["checks"])
    assert work["plan"] and work["code_references"]
    target = tmp_path / "tests/python/nested"
    target.mkdir(parents=True)
    (target / "test_direct.py").write_text("from carnot.reporting import v815_contract_evidence")
    (target / "test_other.py").write_text("import json")
    assert f.importers(tmp_path) == sorted([f.TEST, "tests/python/nested/test_direct.py"])
    pins = []
    for index, (_, _, field) in enumerate(f.INPUTS):
        ref = write(tmp_path / f"source{index}.json", {field: 1, "gate_policy": f.POLICY})
        pins.append((ref["path"], ref["sha256"], field))
    monkeypatch.setattr(f, "INPUTS", pins)
    assert all(r["passed"] for r in f.authenticate(tmp_path)[0])
    path, _, field = pins[0]
    ref = write(Path(path), {field: True, "gate_policy": "wrong"})
    pins[0] = (path, ref["sha256"], field)
    assert not all(r["passed"] for r in f.authenticate(tmp_path)[0])
    Path(path).write_text("tampered")
    with pytest.raises(ValueError, match="input_drift"):
        f.authenticate(tmp_path)


@pytest.mark.parametrize(
    "mutation",
    [
        "none",
        "empty",
        "missing",
        "duplicate",
        "failed",
        "unrun",
        "timeout",
        "exit",
        "coverage",
        "excluded",
        "paths",
        "authority",
        "precondition",
    ],
)
def test_current_milestone_gates_ignore_health(operands, mutation):
    """SCENARIO-REPORT-9635-GATES: health and timing cannot change readiness."""
    work, checks, coverage = operands
    if mutation == "empty":
        checks = []
    elif mutation == "missing":
        checks.pop()
    elif mutation == "duplicate":
        checks.append(checks[0])
    elif mutation == "failed":
        checks[0]["passed"] = False
    elif mutation == "unrun":
        checks[0]["not_run"] = True
    elif mutation == "timeout":
        checks[0]["timed_out"] = True
    elif mutation == "exit":
        checks[0]["exit_code"] = 1
    elif mutation == "coverage":
        coverage["files"][0]["missing"] = [1]
    elif mutation == "excluded":
        coverage["files"][0]["excluded"] = [1]
    elif mutation == "paths":
        coverage["files"].pop()
    elif mutation == "authority":
        work["checks"] = []
    elif mutation == "precondition":
        work["checks"][0]["passed"] = False
    for health in [{}, dict(failed=["old"], timeouts=["historical"])]:
        value = f.build(work, checks, coverage, health, "20261201", 999999)
        assert value["forward_validation_ready_score"] == int(mutation == "none")
        assert value["gate_policy"] == f.POLICY
        assert value["health_run"]["affects_gate"] is False


def test_node_accounting(tmp_path):
    """REQ-REPORT-9635-GATES: collected nodes must all complete exactly once."""
    collected = tmp_path / "collected"
    collected.write_text("m.py::test_a\nm.py::test_b[x]\n\n2 tests collected\n")
    events = tmp_path / "events"
    rows = [
        dict(nodeid=node, when=phase, outcome="started" if phase == "start" else "passed")
        for node in ["m.py::test_a", "m.py::test_b[x]"]
        for phase in ["start", "setup", "call", "teardown"]
    ]
    events.write_text("\n".join(json.dumps(r) for r in rows))
    assert f.node_completion(collected, events)["complete"]
    for bad in [
        rows[:-1],
        rows + rows[:1],
        rows + [dict(nodeid="foreign", when="call", outcome="passed")],
        [dict(r, outcome="skipped") for r in rows],
        [],
    ]:
        events.write_text("\n".join(json.dumps(r) for r in bad))
        assert not f.node_completion(collected, events)["complete"]
    collected.write_text("")
    assert not f.node_completion(collected, tmp_path / "missing")["complete"]


def test_sqlite_coverage_and_scoped_commands(tmp_path, monkeypatch):
    """REQ-REPORT-9635-GATES: raw SQLite and every current importer are checked."""
    source = tmp_path / "owned.py"
    source.write_text("x = 1\n")
    monkeypatch.setattr(f, "ROOT", tmp_path)
    monkeypatch.setattr(f, "OWNED", ["owned.py"])
    monkeypatch.setattr(f, "PHASE_ONE", ["owned.py"])
    tracer = Coverage(data_file=str(tmp_path / ".coverage"), config_file=False)
    tracer.get_data().add_lines({str(source): {1}})
    tracer.save()
    assert f.coverage_result(tmp_path)["complete"]
    calls = []

    def run(name, argv, logs, **kw):
        calls.append((name, argv))
        return dict(name=name, passed=True, stdout_reference=write(tmp_path / name, {}))

    monkeypatch.setattr(f, "run", run)
    monkeypatch.setattr(f, "node_completion", lambda *a: dict(complete=True))
    checks, coverage = f.qualify(tmp_path)
    assert [r["name"] for r in checks] == list(f.REQUIRED[:-1])
    assert "e2e_018_021" in dict(calls)
    assert coverage["percent"] == 100
    tracer.get_data().erase()
    tracer.save()
    assert not f.coverage_result(tmp_path)["complete"]


def test_health_sidecar_preserves_exact_telemetry(tmp_path, monkeypatch):
    """REQ-REPORT-9635-PUBLICATION: reuse all three lanes, retaining bulky rows."""
    health = dict(
        ran=["old"],
        passed=[],
        failed=["old"],
        timeouts=[],
        wall_time_s=12,
        failures=[dict(nodeid="old::test", outcome="failed")],
        receipts=[dict(name="old", argv=["pytest"])],
        affects_gate=False,
    )
    calls = []
    monkeypatch.setattr(f.u, "health_run", lambda *a, **kw: calls.append(kw) or health)
    result = f.health_run(tmp_path, [dict(name="old")])
    assert calls == [dict(budget=900, plan=[dict(name="old")])]
    assert result["affects_gate"] is False and result["failed"] == ["old"]
    assert "receipts" not in result and "failures" not in result
    assert e.read(result["telemetry_reference"]) == health


def test_replay_reduces_and_authenticates(tmp_path, operands, monkeypatch):
    """SCENARIO-REPORT-9635-PUBLICATION: changed operands and reductions fail."""
    work, checks, coverage = operands
    work["sources"] = [write(tmp_path / "source.json", {"authority": "original"})]
    monkeypatch.setattr(f, "inspect", lambda _: deepcopy(work))
    monkeypatch.setattr(f, "coverage_result", lambda _: coverage)
    health = dict(
        telemetry_reference=write(tmp_path / "health.json", {"receipts": [], "affects_gate": False})
    )
    checks[0]["node_reference"] = write(tmp_path / "nodes.json", {})
    value = f.build(work, checks, coverage, health, "20261201", 0)
    value["work_reference"] = write(tmp_path / "work.json", work)
    path = tmp_path / "artifact.json"
    write(path, value)
    assert f.replay(path)["passed"]
    value["health_run"]["failed"] = ["invented"]
    write(path, value)
    assert not f.replay(path)["passed"]
    value["health_run"].pop("failed")
    value["forward_validation_ready_score"] = 0
    write(path, value)
    assert not f.replay(path)["passed"]
    value["forward_validation_ready_score"] = 1
    write(path, value)
    monkeypatch.setattr(f, "inspect", lambda _: dict(work, plan=["changed"]))
    assert not f.replay(path)["passed"]
    monkeypatch.setattr(f, "inspect", lambda _: deepcopy(work))
    Path(health["telemetry_reference"]["path"]).write_text("changed")
    assert not f.replay(path)["passed"]
    path.write_text("bad json")
    assert not f.replay(path)["passed"]


def test_cli_orchestration_and_failure(tmp_path, operands, monkeypatch):
    """REQ-REPORT-9635-PUBLICATION: health follows all gates; scanners publish."""
    work, checks, coverage = operands
    calls = []
    monkeypatch.setattr(f, "ROOT", tmp_path)
    monkeypatch.setattr(f, "inspect", lambda _: work)
    monkeypatch.setattr(f, "qualify", lambda _: (deepcopy(checks[:-1]), coverage))
    monkeypatch.setattr(f, "health_run", lambda *a: calls.append("health") or {})
    monkeypatch.setattr(
        f, "run", lambda name, *a, **k: calls.append(name) or dict(checks[-1], name=name)
    )

    def publish(path, value, validator):
        assert validator(path)["passed"]
        write(path, value)
        return dict(path=str(path))

    monkeypatch.setattr(f, "publish_primary", publish)
    assert f.main([]) == 0
    assert calls.index("cold_replay") < calls.index("health")
    assert {"adversarial", "strict_rows", "final_cold_replay"} <= set(calls)
    checks[0]["passed"] = False
    assert f.main([]) == 1
    monkeypatch.setattr(f, "replay", lambda _: dict(passed=True))
    assert f.main(["--replay", "fixture"]) == 0
    monkeypatch.setattr(f, "replay", lambda _: dict(passed=False))
    assert f.main(["--replay", "fixture"]) == 1
    assert f.main(["--date", "bad"]) == 1
    monkeypatch.setattr(f, "main", lambda: 0)
    with pytest.raises(SystemExit) as exc:
        runpy.run_path(str(Path(__file__).resolve().parents[2] / f.CLI), run_name="__main__")
    assert exc.value.code == 0


def test_private_e2e_018_021(tmp_path, operands):
    """SCENARIO-REPORT-9635-PUBLICATION: real foreign-directory V815 cold CLI."""
    _, checks, _ = operands
    work = f.inspect(f.ROOT)
    tracer = Coverage(data_file=str(tmp_path / ".coverage"), config_file=False)
    tracer.get_data().add_lines({str(f.ROOT / f.OWNED[0]): {1}})
    tracer.save()
    value = f.build(work, checks, f.coverage_result(tmp_path), {}, "20261201", 0)
    assert value["forward_validation_ready_score"] == 0
    value["work_reference"] = write(tmp_path / "work.json", work)
    path = tmp_path / "artifact.json"
    write(path, value)
    env = {
        k: v for k, v in os.environ.items() if k != "PYTHONPATH" and not k.startswith("COVERAGE_")
    }
    for tampered in [False, True]:
        if tampered:
            value["forward_validation_ready_score"] = 1
            write(path, value)
        print("[exp9635] private cold CLI before", flush=True)
        result = subprocess.run(
            [str(f.ROOT / ".venv/bin/python"), str(f.ROOT / f.CLI), "--replay", str(path)],
            cwd=tmp_path,
            env=env,
            capture_output=True,
            text=True,
            timeout=120,
        )
        print("[exp9635] private cold CLI after", flush=True)
        assert result.returncode == int(tampered), result.stdout + result.stderr
