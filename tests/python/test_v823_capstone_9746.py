"""REQ-REPORT-9746-AUTHORITY/GATES/PUBLICATION: qualify current reconciliation only."""

from copy import deepcopy
import json
from pathlib import Path
import runpy
import subprocess
import sys

from coverage import CoverageData
import pytest

from carnot.reporting import v823_capstone as c
from carnot.reporting import v823_capstone_evidence as e


@pytest.fixture(scope="module")
def work(tmp_path_factory):
    return e.inspect(e.ROOT, tmp_path_factory.mktemp("v823"))


@pytest.fixture
def coverage():
    return dict(
        percent=100.0,
        complete=True,
        files=[dict(path=p, statements=1, missing=[], excluded=[]) for p in e.OWNED],
    )


@pytest.fixture
def checks():
    return [dict(name=n, passed=True, exit_code=0, timed_out=False) for n in c.REQUIRED]


def test_twelve_outcomes_and_exact_lineage(work):
    """SCENARIO-REPORT-9746-ACCOUNTING: all eleven upstream slots retain authority."""
    assert len(work["outcomes"]) == 11
    assert [r["experiment_id"] for r in work["outcomes"]] == list(range(9735, 9746))
    assert sum(r["primary_status"] == "present" for r in work["outcomes"]) == 4
    assert sum(r["verdict_class"] == "blocked" for r in work["outcomes"]) == 7
    config = json.loads((e.ROOT / e.CONFIG).read_bytes())
    prior = e.read(config["prior"])
    assert (
        e.read(work["compact_table_references"]["historical_summary"])
        == prior["historical_summary"]
    )
    old = e.read(config["v822_capstone_inputs"])
    assert config["lineage"] == old["lineage"]
    assert e.ref(Path(config["historical_module"]["path"])) == config["historical_module"]
    assert work["summaries"]["independent_ragtruth_science_summary"]["benefit_established"] is False
    assert work["summaries"]["lowdim_learning_summary"]["status"] == "blocked"
    assert work["summaries"]["cost_summary"]["repair_completed"] is False
    assert e.inspect(e.ROOT, Path(work["raw"])) == work


def test_relocation_requires_original_bytes(tmp_path):
    """SCENARIO-REPORT-9746-REPLAY: a preserved roadmap can replace active authority."""
    active, preserved = tmp_path / "active", tmp_path / "preserved"
    active.write_text("original")
    reference = e.ref(active)
    preserved.write_bytes(active.read_bytes())
    assert e.resolve(reference, [str(preserved)]) == active
    active.write_text("next roadmap")
    assert e.resolve(reference, [str(preserved)]) == preserved
    preserved.write_text("bad")
    with pytest.raises(ValueError, match="input_drift"):
        e.resolve(reference, [str(preserved)])


def test_accounting_rejects_missing_identity_and_flags(tmp_path):
    """SCENARIO-REPORT-9746-ACCOUNTING: flags never turn into clean success."""
    tasks = [dict(id=f"exp{i}-test", deliverable=f"{i}.json") for i in range(9735, 9747)]
    events = [f"Exp{i}: | GATE_BLOCK | upstream retired" for i in range(9736, 9746)]
    path = tmp_path / "primary.json"
    value = dict(
        experiment_id=9735,
        task_id=tasks[0]["id"],
        honest_verdict="complete_positive_test",
        verdict_class="positive",
        flagged_adversarial=True,
        contract_ready_score=1,
    )
    e.atomic_json(path, value)
    refs = {tasks[0]["id"]: dict(reference=e.ref(path), primary=True)}
    rows = e.outcomes(tasks, refs, events)
    assert rows[0]["clean_success"] is False
    assert rows[0]["flagged_adversarial"] is True
    with pytest.raises(ValueError, match="unaccounted"):
        e.outcomes(tasks, refs, [])
    value["experiment_id"] = 0
    e.atomic_json(path, value)
    refs[tasks[0]["id"]]["reference"] = e.ref(path)
    with pytest.raises(ValueError, match="outcome_identity"):
        e.outcomes(tasks, refs, events)
    refs[tasks[0]["id"]]["primary"] = False
    with pytest.raises(ValueError, match="scheduler_identity"):
        e.outcomes(tasks, refs, events)


def test_compactness_and_monotonic_phase_boundaries(monkeypatch):
    """SCENARIO-REPORT-9746-REPLAY: strict byte limit and synthetic monotonic spans."""
    c.compact_guard({"ok": True})
    monkeypatch.setattr(e, "MAX_BYTES", 20)
    with pytest.raises(ValueError, match="primary_size"):
        c.compact_guard({"table": "x" * 20})
    assert list(c.phase_timings([0, 1, 3, 6, 10, 15]).values()) == [1, 2, 3, 4, 5]
    for values in [[0], [0, 1, 2, 3, 4, float("nan")], [0, 1, 2, 1, 4, 5]]:
        with pytest.raises(ValueError, match="phase_boundaries"):
            c.phase_timings(values)


def test_build_health_is_non_gating(work, checks, coverage):
    """REQ-REPORT-9746-GATES: only executed current checks determine readiness."""
    health = dict(ran=["old"], passed=[], failed=["old"], timeouts=["old"], wall_time_s=1)
    value = c.build(work, checks, coverage, health, {}, "20261203", 15, dict.fromkeys(c.PHASES, 3))
    assert value["reconciliation_ready_score"] == 1
    assert len(value["outcome_rows"]) == 12
    assert value["health_run"]["affects_gate"] is False
    assert value["inference_substrate"] == "cpu_deterministic_capstone_v823"
    for altered, cov in [([], coverage), (checks, {}), (checks, dict(coverage, percent=99))]:
        assert (
            c.build(work, altered, cov, health, {}, "20261203", 0, {})["verdict_class"]
            == "disqualified"
        )
    checks[0]["timed_out"] = True
    assert (
        c.build(work, checks, coverage, {}, {}, "20261203", 0, {})["reconciliation_ready_score"]
        == 0
    )


def test_supervised_commands_and_health(tmp_path, monkeypatch):
    """REQ-REPORT-9746-GATES: safety timeout and command failures receive receipts."""
    assert c.run("ok", [sys.executable, "-c", "print('ok')"], tmp_path)["passed"]
    assert not c.run("bad", [sys.executable, "-c", "raise SystemExit(2)"], tmp_path)["passed"]
    assert c.run(
        "timeout", [sys.executable, "-c", "import time; time.sleep(10)"], tmp_path, deadline=0.01
    )["timed_out"]
    monkeypatch.setattr(
        c,
        "run",
        lambda *a, **k: dict(name="repository_health", passed=False, timed_out=True, wall_time_s=1),
    )
    result = c.health_run(tmp_path)
    assert result["affects_gate"] is False and result["timeouts"] and result["failed"]
    monkeypatch.setattr(
        c,
        "run",
        lambda *a, **k: dict(name="repository_health", passed=True, timed_out=False, wall_time_s=1),
    )
    assert c.health_run(tmp_path)["passed"]


def test_owned_membership_importers_and_qualification(tmp_path, monkeypatch, coverage):
    """REQ-REPORT-9746-GATES: SQLite statements and importer discovery are measured."""
    (tmp_path / "tests/python").mkdir(parents=True)
    (tmp_path / "tests/python/test_old.py").write_text("from carnot.reporting import v823_capstone")
    assert "tests/python/test_old.py" in c.importers(tmp_path)
    source = tmp_path / "tiny.py"
    source.write_text("value = 1\n")
    data = CoverageData(basename=str(tmp_path / ".coverage"))
    data.add_lines({str(source): {1}})
    data.write()
    monkeypatch.setattr(e, "OWNED", [str(source)])
    result = c.coverage_result(tmp_path)
    assert result["complete"] and result["percent"] == 100.0
    monkeypatch.setattr(c, "coverage_result", lambda raw: coverage)
    monkeypatch.setattr(c, "importers", lambda root: [e.TEST])
    monkeypatch.setattr(
        c, "run", lambda name, *a, **k: dict(name=name, passed=True, exit_code=0, timed_out=False)
    )
    receipts, measured = c.qualify(tmp_path)
    assert measured == coverage
    assert [r["name"] for r in receipts] == list(c.REQUIRED[:-1])


@pytest.mark.parametrize("field", ["task_hash", "conductor_events"])
def test_contract_mutation_is_rejected(tmp_path, field):
    """REQ-REPORT-9746-AUTHORITY: full contract drift fails before reconciliation."""
    config = json.loads((e.ROOT / e.CONFIG).read_bytes())
    config[field] = "sha256:wrong" if field == "task_hash" else []
    e.atomic_json(tmp_path / e.CONFIG, config)
    with pytest.raises(ValueError, match="contract_drift|conductor_event_drift"):
        e.inspect(tmp_path, tmp_path / "raw")


def test_replay_and_real_cli(work, checks, coverage, tmp_path, monkeypatch):
    """SCENARIO-REPORT-9746-REPLAY: exact reconstruction rejects rehashed claims."""
    path = tmp_path / "candidate.json"
    checks = deepcopy(checks)
    checks[0]["stdout_reference"] = work["compact_table_references"]["conductor_events"]
    value = c.build(work, checks, coverage, {}, {}, "20261203", 0, {})
    e.atomic_json(path, value)
    assert c.replay(path)["replay_passed"]
    result = subprocess.run(
        [sys.executable, str(e.ROOT / e.CLI), "--replay", str(path)],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0 and "replay_passed" in result.stdout
    monkeypatch.setattr(sys, "argv", [e.CLI, "--replay", str(path)])
    with pytest.raises(SystemExit) as exit_info:
        runpy.run_path(str(e.ROOT / e.CLI), run_name="__main__")
    assert exit_info.value.code == 0
    value["cost_summary"]["repair_completed"] = True
    value["reproducibility_checksum"] = e.canonical_hash(
        {k: v for k, v in value.items() if k != "reproducibility_checksum"}
    )
    e.atomic_json(path, value)
    with pytest.raises(ValueError, match="reduction_drift"):
        c.replay(path)


def test_main_publication_and_failed_checks(work, checks, coverage, tmp_path, monkeypatch):
    """REQ-REPORT-9746-PUBLICATION: orchestration runs current checks before health."""
    monkeypatch.setattr(e, "inspect", lambda *a: work)
    monkeypatch.setattr(c, "qualify", lambda raw: (deepcopy(checks[:-1]), coverage))
    called = []

    def child(name, argv, raw, **kwargs):
        called.append(name)
        output = raw / (name + ".json")
        e.atomic_json(output, {})
        return dict(
            name=name,
            passed=True,
            exit_code=0,
            timed_out=False,
            wall_time_s=0,
            stdout_reference=e.ref(output),
            stderr_reference=e.ref(output),
        )

    monkeypatch.setattr(c, "run", child)
    output = tmp_path / "result.json"
    assert c.main(["--output", str(output)]) == 0
    value = json.loads(output.read_bytes())
    assert value["reconciliation_ready_score"] == 1
    assert called.index("cold_replay") < called.index("repository_health")
    assert called[-3:] == ["adversarial", "strict_rows", "final_cold_replay"]
    assert list(value["phase_timings_s"]) == sorted(c.PHASES)
    checks[0]["passed"] = False
    assert c.main(["--output", str(output)]) == 1
    with pytest.raises(ValueError, match="run_date"):
        c.main(["--date", "20261204"])
    monkeypatch.setattr(c, "run", lambda *a, **k: dict(passed=False))
    with pytest.raises(ValueError, match="publication_gate_unrun"):
        c.main(["--output", str(output)])
