"""REQ-REPORT-9659-V816; SCENARIO-REPORT-9659-V816-CONTROLS; REQ-REPORT-9520-V812."""

from copy import deepcopy
import json
import os
from pathlib import Path
import subprocess
import sys

import pytest

from carnot.reporting import v816_capstone as m
from carnot.reporting.current_work_receipt import atomic_json


@pytest.fixture(scope="module")
def work(tmp_path_factory):
    """Real pinned evidence prevents fixtures from inventing a scientific primary."""
    return m.ev.inspect(m.ROOT, tmp_path_factory.mktemp("v816-capstone"))


def passing_checks():
    return [dict(name=n, passed=True, exit_code=0, timed_out=False) for n in m.REQUIRED]


def covered():
    return dict(
        percent=100.0,
        complete=True,
        files=[dict(path=p, statements=1, missing=[], excluded=[]) for p in m.OWNED],
    )


def value_for(work):
    return m.build(work, [], {}, {}, {}, 0.125)


def test_authority_and_outcomes(work):
    """REQ-REPORT-9659-V816: preserve exact full contracts and all fourteen outcomes."""
    assert work["checks"] and all(r["passed"] for r in work["checks"])
    rows = work["outcomes"]
    assert [r["experiment_id"] for r in rows] == list(range(9647, 9659))
    assert sum(r["primary_status"] == "present" for r in rows) == 2
    assert sum(r["disposition"] == "authenticated_scheduler_skip" for r in rows) == 1
    assert sum(r["disposition"] == "authenticated_scheduler_log_skip" for r in rows) == 9
    assert rows[2]["verdict_class"] == "null"
    assert rows[0]["readiness"]["contract_ready_score"] == 0
    assert rows[1]["gate_operands"][0]["observed"] == 0
    assert rows[8]["gate_operands"][0]["observed"] == "missing_file"
    assert work["historical_summary"]["preserved_v813_accounting"]["executed"] == 0
    assert work["compact_table_references"]["preserved_v805_retirement_sidecar"]["count"] > 0
    assert work["compact_table_references"]["preserved_v815_outcomes"]["count"] == 14
    assert work["historical_summary"]["preserved_v815_accounting"]["executed"] == 6
    assert all(
        not isinstance(v, list)
        for k, v in work["historical_summary"].items()
        if k.endswith("_outcomes")
    )


def test_gates_and_health_separation(work):
    """REQ-REPORT-9659-V816: external blocks are terminal, and health cannot change readiness."""
    a = m.build(work, passing_checks(), covered(), {}, {}, 1.0)
    b = m.build(work, passing_checks(), covered(), dict(failed=["old"], timeouts=["old"]), {}, 2.0)
    assert a["reconciliation_ready_score"] == b["reconciliation_ready_score"] == 1
    assert a["verdict_class"] == "positive"
    assert a["current_science_paper_ready"] is False
    assert a["health_run"]["affects_gate"] is False
    assert a["model_invocation_counts"]["current_llm_invocations"] == 0
    assert a["MODEL_SPECS"] == []
    assert len(a["two_bound_rows"]) == 2 and len(a["seven_bound_rows"]) == 7
    assert len(a["ces_summary"]["ranking_bound_rows"]) == 3
    assert all(r["absolute_metric"] is None and r["denominator"] == 0 for r in a["rows"])
    for key in ["pace_summary", "recursive_selection_summary", "conformal_abstention_summary"]:
        assert a[key]["status"] == "blocked" and a[key]["denominator"] == 0
    assert a["victris_summary"]["heldout_matches_played"] == 0
    assert a["current_milestone_accounting"]["executed"] == 3
    assert a["current_milestone_accounting"]["skipped"] == 10
    assert [r["experiment_id"] for r in a["outcome_rows"]] == list(range(9647, 9660))
    assert a["outcome_rows"][-1]["readiness"]["reconciliation_ready_score"] == 1
    for checks, coverage in [
        ([], covered()),
        (passing_checks()[:-1], covered()),
        (passing_checks(), {}),
        (passing_checks(), dict(covered(), percent=99)),
    ]:
        assert m.build(work, checks, coverage, {}, {}, 1)["reconciliation_ready_score"] == 0
    bad = passing_checks()
    bad[0]["not_run"] = True
    assert m.build(work, bad, covered(), {}, {}, 1)["verdict_class"] == "blocked"
    bad = deepcopy(work)
    bad["checks"][0]["passed"] = False
    assert m.build(bad, passing_checks(), covered(), {}, {}, 1)["reconciliation_ready_score"] == 0
    bad_coverage = covered()
    bad_coverage["files"][0]["excluded"] = [1]
    assert (
        m.build(work, passing_checks(), bad_coverage, {}, {}, 1)["reconciliation_ready_score"] == 0
    )


def test_strict_operands_and_absence(work, tmp_path):
    """REQ-REPORT-9659-V816: missing file, field, observed zero and false are different."""
    for observed in ["missing_file", "missing_field", 0, False]:
        row = m.ev.operand("u", dict(path="p", sha256="h"), "score", 1, observed)
        assert row["observed"] == observed and not row["passed"]
    assert not m.ev.operand("u", {}, "score", 0, False)["passed"]
    assert m.ev.operand("u", {}, "score", 0, 0)["passed"]
    with pytest.raises(ValueError):
        m.ev.e.read(dict(path=str(tmp_path / "missing"), sha256="sha256:no"))
    changed = deepcopy(work["tasks"])
    changed[0]["id"] = "wrong"
    wrong_refs = dict(
        work["producer_references"], wrong=work["producer_references"][work["tasks"][0]["id"]]
    )
    with pytest.raises(ValueError, match="outcome_identity"):
        m.ev.outcomes(changed, wrong_refs, work["events"], work["log_reference"])
    with pytest.raises(ValueError, match="unaccounted"):
        m.ev.outcomes(work["tasks"], {}, [], work["log_reference"])
    modified = deepcopy(work["producer_references"])
    modified[work["tasks"][0]["id"]]["primary"] = False
    with pytest.raises(ValueError, match="scheduler_identity"):
        m.ev.outcomes(work["tasks"], modified, work["events"], work["log_reference"])


def test_compactness_and_replay(work, tmp_path, monkeypatch):
    """SCENARIO-REPORT-9659-V816-CONTROLS: replay rejects rehashed rows and changed bytes."""
    assert m.replay(tmp_path / "absent")["passed"] is False
    path = tmp_path / (m.NAME + ".json")
    value = value_for(work)
    atomic_json(path, value)
    assert m.replay(path)["passed"]
    changed = deepcopy(value)
    changed["two_bound_rows"][0]["absolute_metric"] = 1
    changed["reproducibility_checksum"] = m.digest(changed)
    atomic_json(path, changed)
    assert not m.replay(path)["passed"]
    atomic_json(path, value)
    altered_work = deepcopy(work)
    altered_work["outcomes"][0]["verdict_class"] = "null"
    atomic_json(tmp_path / "work.json", altered_work)
    changed = dict(value, work_reference=m.ev.e.ref(tmp_path / "work.json"))
    changed["reproducibility_checksum"] = m.digest(changed)
    atomic_json(path, changed)
    assert not m.replay(path)["passed"]
    monkeypatch.setattr(m, "MAX_BYTES", 10)
    with pytest.raises(ValueError, match="primary_size"):
        m.compact_guard(value)


def test_private_e2e_018_021(work, tmp_path):
    """REQ-REPORT-9659-V816: execute real private CLI outside checkout and measure children."""
    env = dict(os.environ)
    env.pop("PYTHONPATH", None)
    argv = [sys.executable, "-u", str(m.ROOT / m.CLI)]
    if env.get("COVERAGE_RCFILE"):
        argv = [sys.executable, "-m", "coverage", "run", "--parallel-mode", str(m.ROOT / m.CLI)]

    def call(*args):
        return subprocess.run(
            [*argv, *args], env=env, cwd=tmp_path, capture_output=True, timeout=120
        )

    source = tmp_path / "work.json"
    output = tmp_path / (m.NAME + ".json")
    atomic_json(source, work)
    result = call("--from-work", str(source), "--output", str(output))
    assert result.returncode == 0, result.stdout + result.stderr
    assert call("--replay", str(output)).returncode == 0
    assert call("--date", "20261130").returncode == 2
    assert call("--from-work", str(source)).returncode == 2
    assert call("--from-work", str(tmp_path / "absent"), "--output", str(output)).returncode == 1
    changed = json.loads(output.read_bytes())
    changed["rows"][0]["absolute_metric"] = 1
    changed["reproducibility_checksum"] = m.digest(changed)
    atomic_json(output, changed)
    assert call("--replay", str(output)).returncode == 1


def test_orchestration_and_validation(work, tmp_path, monkeypatch):
    """REQ-REPORT-9659-V816: live orchestration runs checks before health and publishes checked bytes."""
    assert TEST_PATH_IN_SCOPE()
    monkeypatch.setattr(m.ev, "inspect", lambda *_: work)
    checks = passing_checks()[:-1]
    coverage = covered()
    monkeypatch.setattr(m, "qualify", lambda *_: (list(checks), coverage))
    seen = []

    def fake_run(name, argv, logs, **kwargs):
        seen.append(name)
        log = tmp_path / (name + ".json")
        atomic_json(
            log, dict(G1=True, G2=False, G3=True, G4=True, unmet_gates=["G2"], paper_ready=False)
        )
        return dict(
            name=name,
            argv=argv,
            passed=True,
            exit_code=0,
            timed_out=False,
            duration_s=0.01,
            stdout_reference=m.ev.e.ref(log),
            stderr_reference=m.ev.e.ref(log),
        )

    monkeypatch.setattr(m, "run", fake_run)
    health = m.health_run(tmp_path)
    assert health["ran"] == ["historical_capstone", "repository_suite"]
    assert health["affects_gate"] is False

    def publisher(output, value, validate):
        atomic_json(output, value)
        assert validate(output)["passed"]
        return dict(primary_path=str(output))

    monkeypatch.setattr(m, "publish_primary", publisher)
    output = tmp_path / (m.NAME + ".json")
    assert m.main(["--output", str(output)]) == 0
    assert seen[-3:] == ["final_cold_replay", "adversarial", "strict_rows"]
    checks[0]["passed"] = False
    assert m.main(["--output", str(output)]) == 1
    monkeypatch.setattr(
        m.ev, "inspect", lambda *_: (_ for _ in ()).throw(ValueError("input_drift"))
    )
    assert m.main([]) == 1


def TEST_PATH_IN_SCOPE():
    return m.TEST in m.importers(m.ROOT)


def test_qualify_and_raw_coverage(tmp_path, monkeypatch):
    """REQ-REPORT-9659-V816: validation records actual commands and combined child coverage."""
    commands = []

    def fake_run(name, argv, logs, **kwargs):
        commands.append((name, argv))
        if name == "coverage_combine":
            (Path(argv[-1]) / ".coverage").write_text("private coverage fixture")
        return dict(name=name, passed=True, exit_code=0)

    with monkeypatch.context() as patcher:
        patcher.setattr(m, "run", fake_run)
        patcher.setattr(m, "coverage_result", lambda _: covered())
        checks, coverage = m.qualify(tmp_path)
    assert [r["name"] for r in checks] == list(m.REQUIRED[:-1])
    assert coverage["percent"] == 100
    assert "coverage_combine" in [n for n, _ in commands]
    assert "--fail-under=100" in commands[-1][1]
    coverage_file = next(
        a.split("=", 1)[1] for a in commands[0][1] if a.startswith("COVERAGE_FILE=")
    )
    assert not Path(coverage_file).is_relative_to(m.ROOT)

    class Tracer:
        def set_option(self, *args):
            pass

        def load(self):
            pass

        def analysis2(self, path):
            return path, [1, 2], [], [], ""

    monkeypatch.setattr(m.validation, "Coverage", lambda **_: Tracer())
    (tmp_path / ".coverage").write_text("private coverage fixture")
    assert m.coverage_result(tmp_path)["complete"]


def test_receipt_and_coverage_tamper(work, tmp_path, monkeypatch):
    """REQ-REPORT-9659-V816: cold replay authenticates log bytes and remeasures raw coverage."""
    path = tmp_path / (m.NAME + ".json")
    stream = tmp_path / "command.log"
    stream.write_text("actual private check log")
    receipt = dict(
        name="private_fixture",
        passed=True,
        exit_code=0,
        stdout_reference=m.ev.e.ref(stream),
        stderr_reference=m.ev.e.ref(stream),
    )
    coverage = dict(covered(), raw=str(tmp_path))
    value = m.build(work, [receipt], coverage, {}, {}, 0.1)
    atomic_json(path, value)
    monkeypatch.setattr(m, "coverage_result", lambda _: coverage)
    assert m.replay(path)["passed"]
    stream.write_text("changed log bytes")
    assert not m.replay(path)["passed"]
    stream.write_text("actual private check log")
    monkeypatch.setattr(m, "coverage_result", lambda _: dict(coverage, percent=99))
    assert not m.replay(path)["passed"]


def test_shared_deadline(tmp_path, monkeypatch):
    """REQ-REPORT-9659-V816: process safety deadlines stop child work without timing assertions."""
    monkeypatch.setenv("CARNOT_V816_CAPSTONE_DEADLINE", "0")
    with pytest.raises(ValueError, match="shared_deadline"):
        m.run("expired", [sys.executable, "-c", "pass"], tmp_path)
    monkeypatch.delenv("CARNOT_V816_CAPSTONE_DEADLINE")
    receipt = m.run("real_private_command", [sys.executable, "-c", "print(1)"], tmp_path)
    assert (
        receipt["passed"]
        and m.ev.e.authenticated(receipt["stdout_reference"]).read_text().strip() == "1"
    )


def test_publication_gate_and_contract_drift(work, tmp_path):
    """REQ-REPORT-9659-V816: claims must agree with authenticated command output and full contracts."""
    path = tmp_path / (m.NAME + ".json")
    value = m.build(work, [], {}, {}, dict(paper_ready=True, unmet_gates=[]), 0.1)
    atomic_json(path, value)
    assert not m.replay(path)["passed"]
    log = tmp_path / "publication.json"
    publication = dict(paper_ready=False, unmet_gates=["G2"], gates=dict(G2=dict(pass_value=False)))
    atomic_json(log, publication)
    receipt = dict(stdout_reference=m.ev.e.ref(log), stderr_reference=m.ev.e.ref(log))
    value = m.build(work, [], {}, {}, dict(publication, check_receipt=receipt), 0.1)
    atomic_json(path, value)
    assert m.replay(path)["passed"]
    value["publication_gates"]["paper_ready"] = True
    value["reproducibility_checksum"] = m.digest(value)
    atomic_json(path, value)
    assert not m.replay(path)["passed"]
    import yaml

    config = m.ev.e.read(work["configuration_reference"])
    queue = yaml.safe_load(
        m.ev.e.authenticated(config["contracts"]["research-roadmap.yaml"]).read_bytes()
    )
    queue["tasks"][0]["prompt"] += " changed"
    design = m.ev.e.authenticated(config["contracts"][m.ev.e.DESIGN]).read_text()
    checks = m.ev.e.authority(design, queue, m.ev.e.read(config["contract_config"]))
    assert not checks[0]["passed"]


@pytest.mark.parametrize("private_output", [False, True])
def test_invocation_scratch_follows_output(tmp_path, monkeypatch, private_output):
    """REQ-REPORT-9734-PRIVATE-OUTPUT: private candidates stay beside their output."""
    observed = []

    def inspect(root, raw):
        observed.append(raw)
        raise ValueError("inspection_boundary")

    monkeypatch.setattr(m.ev, "inspect", inspect)
    output = tmp_path / "private" / (m.NAME + ".json")
    assert m.main(["--output", str(output)] if private_output else []) == 1
    results = output.parent if private_output else m.ROOT / "results"
    assert len(observed) == 1
    assert observed[0].parent == results / "raw" / m.NAME / "invocations"
