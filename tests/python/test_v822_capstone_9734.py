"""REQ-REPORT-9734-V822; SCENARIO-REPORT-9734-V822-CONTROLS; REQ-REPORT-9520-V812."""

from copy import deepcopy
import json
import os
from pathlib import Path
import subprocess
import sys

import pytest

from carnot.reporting import v822_capstone as m
from carnot.reporting.current_work_receipt import atomic_json


@pytest.fixture(scope="module")
def work(tmp_path_factory):
    return m.ev.inspect(m.ROOT, tmp_path_factory.mktemp("v822-capstone"))


def passing_checks():
    return [dict(name=n, passed=True, exit_code=0, timed_out=False) for n in m.REQUIRED]


def covered():
    return dict(
        percent=100.0,
        complete=True,
        files=[dict(path=p, statements=1, missing=[], excluded=[]) for p in m.OWNED],
    )


def test_authority_and_rows(work):
    """REQ-REPORT-9734-V822: twelve ordered outcomes retain nulls and external blocks."""
    assert work["checks"] and all(r["passed"] for r in work["checks"])
    value = m.build(work, passing_checks(), covered(), {}, {}, 0.1)
    assert [r["experiment_id"] for r in value["outcome_rows"]] == list(range(9723, 9735))
    assert value["current_milestone_accounting"]["executed"] == 12
    assert value["current_milestone_accounting"]["skipped"] == 0
    assert value["outcome_rows"][-2]["verdict_class"] == "blocked"
    assert value["outcome_rows"][-2]["flagged_adversarial"] is True
    assert not value["outcome_rows"][-2]["eligible_for_scientific_reduction"]
    assert value["outcome_rows"][0]["readiness"]["contract_ready_score"] == 1
    assert value["outcome_rows"][1]["readiness"]["logit_runtime_ready_score"] == 1
    assert value["victris_summary"]["readiness"] == 1
    assert value["victris_summary"]["heldout_matches_played"] == 0
    assert (
        value["victris_summary"]["requested_planning_scope"]
        != value["victris_summary"]["algorithm_scope"]
    )
    assert len(value["two_bound_rows"]) == 2
    assert len(value["seven_bound_rows"]) == 7
    assert len(value["ces_summary"]["ranking_bound_rows"]) == 3
    assert value["science_summary"]["energy_increment_score"] == 0
    assert value["science_summary"]["learning_signal_score"] == 0
    assert value["science_summary"]["entropy_reference_signal_score"] == 0
    assert value["science_summary"]["effective_support"]["static_qids"] == 100
    assert value["science_summary"]["recomputed_matches_original"] is True
    assert value["cost_summary"]["status"] == "blocked"
    assert value["cost_summary"]["eligible_for_scientific_reduction"] is False
    assert value["historical_summary"]["preserved_v821_accounting"]["executed"] == 4
    assert (
        value["historical_summary"]["authenticated_highlights"]["9311"]["readiness"][
            "replay_authority_ready_score"
        ]
        == 1
    )
    assert value["compact_table_references"]["preserved_v805_retirement_sidecar"]["count"] > 0
    assert len(json.dumps(value).encode()) < 7_000_000
    for row in value["rows"]:
        assert (
            set(
                [
                    "unit_id",
                    "qid",
                    "sibling",
                    "arm",
                    "seed",
                    "absolute_metrics",
                    "numerator",
                    "denominator",
                    "status",
                    "exclusion_reason",
                    "censor_reason",
                ]
            )
            <= row.keys()
        )


def test_gates_health_and_coverage(work):
    """REQ-REPORT-9734-V822: only current checks qualify administrative readiness."""
    value = m.build(
        work, passing_checks(), covered(), dict(failed=["old"], timeouts=["old"]), {}, 1
    )
    assert value["reconciliation_ready_score"] == 1
    assert value["honest_verdict"] == "complete_positive_v822_reconciliation"
    assert value["gate_policy"] == "current_milestone_only_v1"
    assert value["health_run"]["affects_gate"] is False
    assert value["current_science_paper_ready"] is False
    assert value["MODEL_SPECS"] == []
    assert not any(value["model_invocation_counts"].values())
    assert value["task_classification"] == "synthesis_only"
    assert set(value["phase_timings_s"]) == set(m.PHASES)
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
    coverage = covered()
    coverage["files"][0]["excluded"] = [1]
    assert m.build(work, passing_checks(), coverage, {}, {}, 1)["reconciliation_ready_score"] == 0
    altered = deepcopy(work)
    altered["checks"][0]["passed"] = False
    assert (
        m.build(altered, passing_checks(), covered(), {}, {}, 1)["reconciliation_ready_score"] == 0
    )


def test_absence_and_identity(work, tmp_path):
    """REQ-REPORT-9734-V822: observed zero differs from missing files and fields."""
    for observed in ["missing_file", "missing_field", 0, False]:
        assert not m.ev.operand("upstream", {}, "score", 1, observed)["passed"]
    assert m.ev.operand("u", {}, "score", 0, 0)["passed"]
    assert not m.ev.operand("u", {}, "score", 0, False)["passed"]
    with pytest.raises(ValueError, match="unaccounted"):
        m.ev.outcomes(work["tasks"], {}, [], {})
    tasks = deepcopy(work["tasks"])
    tasks[0]["id"] = "wrong"
    refs = dict(
        work["producer_references"], wrong=work["producer_references"][work["tasks"][0]["id"]]
    )
    with pytest.raises(ValueError, match="outcome_identity"):
        m.ev.outcomes(tasks, refs, [], {})
    refs = deepcopy(work["producer_references"])
    refs[tasks[1]["id"]]["primary"] = False
    with pytest.raises(ValueError, match="scheduler_identity"):
        m.ev.outcomes(work["tasks"], refs, [], {})
    skip = tmp_path / "skip.json"
    atomic_json(skip, dict(experiment=9723, blocked_at_layer="conductor_pre_gate"))
    refs = {work["tasks"][0]["id"]: dict(m.ev.e.ref(skip), primary=False)}
    events = [f"| SKIP | Exp{n}: explicit gate block" for n in range(9724, 9734)]
    rows = m.ev.outcomes(work["tasks"], refs, events, m.ev.e.ref(skip))
    assert rows[0]["disposition"] == "authenticated_scheduler_skip"
    assert rows[-1]["disposition"] == "authenticated_scheduler_log_skip"
    assert rows[-1]["gate_operands"][0]["observed"] == "missing_file"


def test_replay_and_private_e2e_018_021(work, tmp_path, monkeypatch):
    """SCENARIO-REPORT-9734-V822-CONTROLS: real CLI rejects rehashed claims outside checkout."""
    assert not m.replay(tmp_path / "absent")["passed"]
    source, output = tmp_path / "work.json", tmp_path / (m.NAME + ".json")
    atomic_json(source, work)
    env = dict(os.environ)
    env.pop("PYTHONPATH", None)
    argv = [sys.executable, "-u", str(m.ROOT / m.CLI)]
    if env.get("COVERAGE_RCFILE"):
        argv = [sys.executable, "-m", "coverage", "run", "--parallel-mode", str(m.ROOT / m.CLI)]

    def call(*args):
        return subprocess.run(
            [*argv, *args], env=env, cwd=tmp_path, capture_output=True, timeout=180
        )

    result = call("--from-work", str(source), "--output", str(output))
    assert result.returncode == 0, result.stdout + result.stderr
    assert call("--replay", str(output)).returncode == 0
    assert call("--date", "20261201").returncode == 2
    assert call("--from-work", str(source)).returncode == 2
    assert call("--from-work", str(tmp_path / "absent"), "--output", str(output)).returncode == 1
    value = json.loads(output.read_bytes())
    value["two_bound_rows"][0]["lower"] = 1
    value["reproducibility_checksum"] = m.digest(value)
    atomic_json(output, value)
    assert call("--replay", str(output)).returncode == 1
    monkeypatch.setattr(m, "MAX_BYTES", 10)
    with pytest.raises(ValueError, match="primary_size"):
        m.compact_guard(value)


def test_science_ineligibility(work, tmp_path):
    """REQ-REPORT-9734-V822: independently ineligible producers cannot authorize comparative claims."""
    outcomes = deepcopy(work["outcomes"])
    outcomes[7]["eligible_for_scientific_reduction"] = False
    science = m.ev.science(m.ROOT, outcomes, work["producer_references"], tmp_path)
    assert science["summary"]["static_audit_complete_score"] == 0
    assert science["summary"]["learning_audit_complete_score"] == 1
    assert science["two_bound_rows"] == []
    outcomes[9]["eligible_for_scientific_reduction"] = False
    science = m.ev.science(m.ROOT, outcomes, work["producer_references"], tmp_path / "blocked")
    assert science["summary"]["status"] == "blocked"


def test_qualify_and_main(work, tmp_path, monkeypatch):
    """REQ-REPORT-9734-V822: use the shared driver without changing historical producers."""
    commands = []
    checks = passing_checks()[:-1]

    def fake_run(name, argv, logs, **kwargs):
        commands.append(name)
        if name == "coverage_combine":
            (Path(argv[-1]) / ".coverage").write_text("private coverage fixture")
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
    with monkeypatch.context() as patcher:
        patcher.setattr(m, "coverage_result", lambda _: covered())
        actual, cov = m.qualify(tmp_path)
        assert [r["name"] for r in actual] == list(m.REQUIRED[:-1])
        assert cov["complete"]
    monkeypatch.setattr(m, "qualify", lambda _: (deepcopy(checks), covered()))
    monkeypatch.setattr(m.ev, "inspect", lambda *_: work)
    monkeypatch.setattr(
        m,
        "publish_primary",
        lambda output, value, validator: (atomic_json(output, value), validator(output))[1],
    )
    output = tmp_path / (m.NAME + ".json")
    assert m.main(["--output", str(output)]) == 0
    assert commands[-3:] == ["final_cold_replay", "adversarial", "strict_rows"]
    checks[0]["passed"] = False
    assert m.main(["--output", str(output)]) == 1
    assert m.TEST in m.importers(m.ROOT)


def test_raw_coverage_and_deadline(tmp_path, monkeypatch):
    """REQ-REPORT-9734-V822: read real statement membership and supervise safety deadlines."""

    class Tracer:
        def set_option(self, *args):
            pass

        def load(self):
            pass

        def analysis2(self, path):
            return path, [1, 2], [], [], ""

    monkeypatch.setattr(m.driver.validation, "Coverage", lambda **_: Tracer())
    (tmp_path / ".coverage").write_text("private fixture")
    assert m.coverage_result(tmp_path)["complete"]
    monkeypatch.setenv("CARNOT_V822_CAPSTONE_DEADLINE", "0")
    with pytest.raises(ValueError, match="shared_deadline"):
        m.run("expired", [sys.executable, "-c", "pass"], tmp_path)
    monkeypatch.delenv("CARNOT_V822_CAPSTONE_DEADLINE")
    assert m.run("private_child", [sys.executable, "-c", "print(1)"], tmp_path)["passed"]


def test_absent_primary_and_recomputed_drift(work, tmp_path, monkeypatch):
    """REQ-REPORT-9734-V822: missing external evidence remains absent and never becomes a zero."""
    altered = deepcopy(work)
    for i in [1, 2, 10]:
        altered["producer_references"].pop(altered["tasks"][i]["id"])
    value = m.build(altered, passing_checks(), covered(), {}, {}, 1)
    assert value["runtime_summary"]["status"] == "blocked"
    assert value["victris_summary"]["readiness"] == "missing_file"
    assert value["cost_summary"]["service_cost_ready_score"] == "missing_file"
    original = m.ev.e.read

    def changed(reference):
        result = original(reference)
        if reference == work["producer_references"]["exp9732-decision-audit"]:
            result["static_bounds"][0]["lower"] = 999
        return result

    monkeypatch.setattr(m.ev.e, "read", changed)
    with pytest.raises(ValueError, match="scientific_reduction_drift"):
        m.ev.science(m.ROOT, work["outcomes"], work["producer_references"], tmp_path)


def test_no_model_methodology_scanner(work):
    """REQ-REPORT-9734-V822: cached upstream model strings cannot imply a current model invocation."""
    from scripts.adversarial_verify import check_methodology_present

    flags = []
    value = m.build(work, passing_checks(), covered(), {}, {}, 1)
    check_methodology_present(value, flags)
    assert not flags
    assert value["inference_substrate_class"] == "no_model_load"
    assert value["MODEL_SPECS"] == []
