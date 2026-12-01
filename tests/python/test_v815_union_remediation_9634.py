"""REQ-REPORT-9634: deterministic scheduler, gate, coverage and cold CLI controls."""

from copy import deepcopy
import json
import os
from pathlib import Path
import runpy
import subprocess
import sys
from threading import Event, Lock

import pytest
from coverage import Coverage

from carnot.reporting import v815_union_remediation as u
from carnot.reporting import v815_contract_evidence as e


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value))
    return e.ref(path)


@pytest.fixture
def operands(tmp_path):
    work = dict(
        sources=[],
        code_references=[],
        checks=[dict(name="authority", passed=True)],
        residual_remediation_rows=[dict(name=n, passed=True) for n in u.RESIDUALS],
        plan=[],
    )
    checks = [
        dict(
            name=n,
            passed=True,
            exit_code=0,
            timed_out=False,
            stdout_reference=write(tmp_path / (n + ".out"), {}),
            stderr_reference=write(tmp_path / (n + ".err"), {}),
        )
        for n in u.REQUIRED
    ]
    coverage = dict(
        percent=100.0,
        complete=True,
        files=[dict(path=p, statements=1, missing=[], excluded=[]) for p in u.OWNED],
    )
    return work, checks, coverage


def test_three_lane_barriers_and_lpt():
    """SCENARIO-REPORT-9634-SCHEDULER: corpus completes last before CLI starts."""
    corpus_started, other_done = Event(), Event()
    lock = Lock()
    finished = []
    plan = [
        dict(name=n, lane=lane, estimated_cost=cost)
        for n, lane, cost in [
            ("small", "parallel_lpt", 1),
            ("corpus", "parallel_lpt", 20),
            ("cli", "low_contention_cli", 1),
            ("victris", "serial_victris", 1),
        ]
    ]

    def run(spec):
        name = spec["name"]
        if name == "corpus":
            corpus_started.set()
            assert other_done.wait(30)
        elif name == "small":
            assert corpus_started.wait(30)
            other_done.set()
        elif name == "cli":
            assert set(finished) == {"small", "corpus"}
        else:
            assert "cli" in finished
        with lock:
            finished.append(name)
        return dict(name=name, passed=True)

    assert [r["name"] for r in u.execute_union_shards(plan, run, workers=2)] == [
        r["name"] for r in plan
    ]
    assert finished[-2:] == ["cli", "victris"]
    assert u.execute_union_shards([], run) == []
    for invalid in [[dict(name="bad", lane="unknown")], [plan[0], plan[0]]]:
        with pytest.raises(ValueError):
            u.execute_union_shards(invalid, run)


def test_clean_environment_real_child(monkeypatch, tmp_path):
    """REQ-REPORT-9634-SCHEDULER: poisoned coverage cannot reach non-owning children."""
    for key in [
        "COVERAGE_RCFILE",
        "COVERAGE_FILE",
        "COVERAGE_PROCESS_START",
        "COVERAGE_CORE",
        "COVERAGE_FUTURE_CONTROL",
        "COV_CORE_SOURCE",
        "PYTEST_ADDOPTS",
    ]:
        monkeypatch.setenv(key, "poison")
    script = 'import os; print([k for k in os.environ if k.startswith(("COVERAGE_", "COV_CORE_")) or k == "PYTEST_ADDOPTS"])'
    receipt = u.run("clean_fixture", [*u.clean_prefix(), sys.executable, "-c", script], tmp_path)
    assert receipt["passed"]
    assert Path(receipt["stdout_reference"]["path"]).read_text().strip() == "[]"
    cmd = u.pytest_command(["fixture.py"], tmp_path / "events")
    assert "--no-cov" in cmd and "addopts=" in cmd
    assert "--unset=COVERAGE_RCFILE" in cmd


def test_balanced_opposite_halves():
    """SCENARIO-REPORT-9634-SCHEDULER: expensive fixtures occupy opposite complete halves."""
    nodes = ["m::authority", "m::publication", "m::a", "m::b", "m::c", "m::d"]
    result = u.partition(nodes, {nodes[0]: 100, nodes[1]: 100})
    assert result["complete"] and result["disjoint"]
    assert nodes[0] in result["nodes_a"] and nodes[1] in result["nodes_b"]
    assert result["estimated_cost_a"] == result["estimated_cost_b"]
    assert u.partition(nodes, {nodes[0]: 100, nodes[1]: 100}) == result
    for bad in [[], ["x", "x"]]:
        with pytest.raises(ValueError):
            u.partition(bad, {})


def test_union_plan_covers_baseline_and_private_cli():
    """REQ-REPORT-9634-SCHEDULER: corpus, historical CLI and all four heavy modules remain."""
    plan = u.make_plan(u.ROOT)
    nodes = [n for s in plan for n in s["tests"]]
    assert len(nodes) == len(set(nodes))
    assert any(s["name"] == "shard_target_corpus" and s["lane"] == "parallel_lpt" for s in plan)
    assert any(
        "test_v781_capstone_9179.py::test_private_real_cli" in n
        for s in plan
        if s["lane"] == "low_contention_cli"
        for n in s["tests"]
    )
    assert any(s["lane"] == "serial_victris" for s in plan)
    for module in u.HEAVY:
        halves = [s for s in plan if s.get("module") == module]
        assert len(halves) == 2
        assert set(halves[0]["tests"]).isdisjoint(halves[1]["tests"])
        heavy = [
            next(s["name"] for s in halves if any(name in n for n in s["tests"]))
            for name in [
                "test_authentic_contract_and_compact_tables",
                "test_private_publication_tamper_and_interleaved_replay",
            ]
        ]
        assert heavy[0] != heavy[1]


def test_authority_strict_and_hash_bound(tmp_path, monkeypatch):
    """REQ-REPORT-9634-AUTHORITY: authenticate pinned bytes and strict score types."""
    a = write(
        tmp_path / "contract.json",
        dict(gate_policy=u.POLICY, contract_ready_score=1, replay_authority_ready_score=1),
    )
    b = write(tmp_path / "baseline.json", {})
    monkeypatch.setattr(u, "INPUTS", [(a["path"], a["sha256"]), (b["path"], b["sha256"])])
    rows, refs = u.authenticate(tmp_path)
    assert refs and all(r["passed"] for r in rows)
    a = write(
        tmp_path / "contract.json",
        dict(gate_policy=u.POLICY, contract_ready_score=True, replay_authority_ready_score=0),
    )
    monkeypatch.setattr(u, "INPUTS", [(a["path"], a["sha256"]), (b["path"], b["sha256"])])
    assert not all(r["passed"] for r in u.authenticate(tmp_path)[0])
    Path(a["path"]).write_text("changed")
    with pytest.raises(ValueError, match="input_drift"):
        u.authenticate(tmp_path)


@pytest.mark.parametrize(
    "bad",
    [
        "none",
        "empty",
        "missing",
        "failed",
        "unrun",
        "duplicate",
        "coverage",
        "excluded",
        "paths",
        "residual",
        "authority",
    ],
)
def test_current_gates_only(operands, bad):
    """SCENARIO-REPORT-9634-GATES: health and durations never enter a gate."""
    work, checks, coverage = operands
    if bad == "empty":
        checks = []
    elif bad == "missing":
        checks.pop()
    elif bad == "failed":
        checks[0]["passed"] = False
    elif bad == "unrun":
        checks[0]["not_run"] = True
    elif bad == "duplicate":
        checks.append(checks[0])
    elif bad == "coverage":
        coverage["files"][0]["missing"] = [1]
    elif bad == "excluded":
        coverage["files"][0]["excluded"] = [1]
    elif bad == "paths":
        coverage["files"].pop()
    elif bad == "residual":
        work["residual_remediation_rows"][0]["passed"] = False
    elif bad == "authority":
        work["checks"] = []
    for health in [{}, dict(failed=["older"], timeouts=["historical"])]:
        value = u.build(work, checks, coverage, health, "20261201", 999999)
        assert value["union_remediation_ready_score"] == int(bad == "none")
        assert value["health_run"]["affects_gate"] is False
        assert value["gate_policy"] == u.POLICY


def test_health_telemetry_and_exhaustion(tmp_path, monkeypatch):
    """REQ-REPORT-9634-PUBLICATION: every failure, timeout and unrun shard is retained."""
    plan = [
        dict(name=n, tests=["a"], lane=lane, estimated_cost=1)
        for n, lane in [
            ("pass", "parallel_lpt"),
            ("fail", "low_contention_cli"),
            ("timeout", "serial_victris"),
        ]
    ]

    def runner(name, argv, logs, **kw):
        event = next(
            (a.split("=", 1)[1] for a in argv if a.startswith("CARNOT_9125_NODE_LOG=")), None
        )
        if event:
            Path(event).parent.mkdir(parents=True, exist_ok=True)
            Path(event).write_text(
                json.dumps(dict(nodeid=name, outcome="failed", when="call")) + "\n"
            )
        return dict(name=name, argv=argv, passed=name == "pass", timed_out=name == "timeout")

    monkeypatch.setattr(u, "run", runner)
    result = u.health_run(tmp_path, plan=plan)
    assert result["ran"] == ["pass", "fail", "timeout", "repository_suite"]
    assert result["passed"] == ["pass"]
    assert result["failed"] == ["fail", "repository_suite"]
    assert result["timeouts"] == ["timeout"]
    assert result["affects_gate"] is False and result["failures"]
    assert all("--no-cov" in r["argv"] for r in result["receipts"])
    result = u.health_run(tmp_path, budget=0, plan=plan)
    assert result["ran"] == [] and len(result["not_run"]) == 4


def test_importer_discovery(tmp_path):
    """REQ-REPORT-9634-GATES: discover every current direct consumer."""
    target = tmp_path / "tests/python"
    target.mkdir(parents=True)
    (target / "test_direct.py").write_text("from carnot.reporting import v815_union_remediation")
    (target / "test_other.py").write_text("import json")
    assert u.importers(tmp_path) == ["tests/python/test_direct.py", u.TEST]


def test_sqlite_coverage_and_qualification(tmp_path, monkeypatch, operands):
    """REQ-REPORT-9634-GATES: measure statements from raw coverage data."""
    source = tmp_path / "owned.py"
    source.write_text("x = 1\n")
    monkeypatch.setattr(u, "ROOT", tmp_path)
    monkeypatch.setattr(u, "OWNED", ["owned.py"])
    tracer = Coverage(data_file=str(tmp_path / ".coverage"), config_file=False)
    tracer.get_data().add_lines({str(source): {1}})
    tracer.save()
    assert u.coverage_result(tmp_path)["complete"]
    calls = []
    monkeypatch.setattr(
        u,
        "run",
        lambda name, argv, *a, **k: calls.append((name, argv)) or dict(name=name, passed=True),
    )
    checks, coverage = u.qualify(tmp_path)
    assert [name for name, _ in calls] == list(u.REQUIRED[:-1])
    assert coverage["percent"] == 100 and len(checks) == 6
    tracer.get_data().erase()
    tracer.save()
    assert u.coverage_result(tmp_path)["complete"] is False


def test_inspection_binds_sources_code_and_residuals(tmp_path):
    """REQ-REPORT-9634-AUTHORITY: retain complete provenance for cold recomputation."""
    work = u.inspect(u.ROOT)
    assert work["sources"] and work["code_references"] and work["plan"]
    assert all(r["passed"] for r in work["checks"])
    assert [r["name"] for r in work["residual_remediation_rows"]] == list(u.RESIDUALS)


def test_replay_reauthenticates_and_reduces(tmp_path, operands, monkeypatch):
    """SCENARIO-REPORT-9634-PUBLICATION: rehashed aggregate and operand tampering fail."""
    work, checks, coverage = operands
    monkeypatch.setattr(u, "coverage_result", lambda _: coverage)
    monkeypatch.setattr(u, "inspect", lambda _: deepcopy(work))
    value = u.build(work, checks, coverage, {}, "20261201", 0)
    value["work_reference"] = write(tmp_path / "work.json", work)
    path = tmp_path / "artifact.json"
    write(path, value)
    assert u.replay(path)["passed"]
    value["union_remediation_ready_score"] = 0
    write(path, value)
    assert not u.replay(path)["passed"]
    value["union_remediation_ready_score"] = 1
    write(path, value)
    monkeypatch.setattr(u, "inspect", lambda _: dict(work, plan=["drift"]))
    assert not u.replay(path)["passed"]
    path.write_text("bad json")
    assert not u.replay(path)["passed"]


def test_cli_orchestration_and_failed_gates(tmp_path, operands, monkeypatch):
    """REQ-REPORT-9634-PUBLICATION: health starts only after successful current gates."""
    work, checks, coverage = operands
    events = []
    monkeypatch.setattr(u, "ROOT", tmp_path)
    monkeypatch.setattr(u, "inspect", lambda _: work)
    monkeypatch.setattr(u, "qualify", lambda _: (deepcopy(checks[:-1]), coverage))
    monkeypatch.setattr(
        u, "health_run", lambda *a, **kw: events.append("health") or dict(failed=["older"])
    )
    monkeypatch.setattr(
        u, "run", lambda name, *a, **k: events.append(name) or dict(checks[-1], name=name)
    )

    def publish(path, value, validator):
        assert validator(path)["passed"]
        write(path, value)
        return dict(path=str(path))

    monkeypatch.setattr(u, "publish_primary", publish)
    assert u.main([]) == 0
    assert events.index("cold_replay") < events.index("health")
    assert {"adversarial", "strict_rows", "final_cold_replay"} <= set(events)
    events.clear()
    checks[0]["passed"] = False
    assert u.main([]) == 1
    assert "health" not in events
    monkeypatch.setattr(u, "replay", lambda _: dict(passed=True))
    assert u.main(["--replay", "fixture"]) == 0
    monkeypatch.setattr(u, "replay", lambda _: dict(passed=False))
    assert u.main(["--replay", "fixture"]) == 1
    assert u.main(["--date", "bad"]) == 1
    monkeypatch.setattr(u, "main", lambda: 0)
    with pytest.raises(SystemExit) as exc:
        runpy.run_path(str(Path(__file__).resolve().parents[2] / u.CLI), run_name="__main__")
    assert exc.value.code == 0


def test_outside_checkout_cold_cli_and_tamper(tmp_path, operands):
    """SCENARIO-REPORT-9634-PUBLICATION: E2E-018/021 valid and corrupted cold replay."""
    _, checks, _ = operands
    work = u.inspect(u.ROOT)
    tracer = Coverage(data_file=str(tmp_path / ".coverage"), config_file=False)
    tracer.get_data().add_lines({str(u.ROOT / u.OWNED[0]): {1}})
    tracer.save()
    coverage = u.coverage_result(tmp_path)
    value = u.build(work, checks, coverage, {}, "20261201", 0)
    assert value["union_remediation_ready_score"] == 0
    value["work_reference"] = write(tmp_path / "work.json", work)
    path = tmp_path / "artifact.json"
    write(path, value)
    assert u.replay(path)["passed"]
    env = {
        k: v for k, v in os.environ.items() if k != "PYTHONPATH" and not k.startswith("COVERAGE_")
    }
    argv = [str(u.ROOT / ".venv/bin/python"), str(u.ROOT / u.CLI), "--replay", str(path)]
    for tampered in [False, True]:
        if tampered:
            value["union_remediation_ready_score"] = 1
            write(path, value)
        print("cold CLI before", flush=True)
        result = subprocess.run(
            argv, cwd=tmp_path, env=env, capture_output=True, text=True, timeout=120
        )
        print("cold CLI after", flush=True)
        assert result.returncode == int(tampered), result.stdout + result.stderr
