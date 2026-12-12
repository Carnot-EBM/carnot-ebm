"""REQ-V855-MUSR-STATIC-1 through REQ-V855-MUSR-STATIC-5: sealed MuSR decisions."""

from copy import deepcopy
import json
import math
from pathlib import Path
import runpy
import sys
from unittest.mock import Mock

import numpy as np
import pytest

from carnot.reporting import musr_prospective_energy_10157 as m
from carnot.reporting.musr_prospective_energy_10147 import authorized_annotations, train
from carnot.reporting.dialogue_prospective_energy_9812 import publish, ref
from carnot.reporting.mmlu_admission_10134 import read
from carnot.reporting.current_work_receipt import canonical_hash
from carnot.reporting.mmlu_admission_10134 import clock_state, verifier_check


@pytest.fixture(scope="module")
def work():
    return m.source(m.ROOT)


@pytest.fixture(scope="module")
def fitted(work):
    return m.fit(work)


def test_identity_and_separation(work, fitted):
    """REQ-V855-MUSR-STATIC-1: protect all label boundaries."""
    assert len(work["rows"]) == 300
    assert len(fitted["heads"]) == 31
    assert len(m.TRAINED) == 11 and len(m.TRANSFERS) == 20
    assert len(fitted["audit"][0]["label_item_ids"]) == 120
    assert len(fitted["audit"][2]["label_item_ids"]) == 90
    assert fitted["audit"][1]["cal90_accessed"] is False
    assert fitted["test_label_access_count"] == 0
    assert fitted["evaluator_vault_opened"] is False
    for arm, domain in m.TRANSFERS.items():
        assert fitted["heads"][arm] == work["frozen_heads"][domain]
    for arm in m.TRAINED:
        head = fitted["heads"][arm]
        assert head["fit_role"] == "TRAIN120" and head["training_support"] == 120
        assert head["calibration"]["calibration_role"] == "TRAIN120_OOF5"
    for fold in fitted["folds"]:
        assert not set(fold["train_indices"]) & set(fold["validation_indices"])
        assert sorted(fold["train_indices"] + fold["validation_indices"]) == list(range(120))
    for rows in [work["rows"][210:], [], work["rows"][:1] + work["rows"][120:121]]:
        with pytest.raises(ValueError):
            authorized_annotations(rows, work)
    changed = deepcopy(work["rows"][:1])
    changed[0]["answer"] += "changed"
    with pytest.raises(ValueError):
        authorized_annotations(changed, work)
    with pytest.raises(ValueError):
        train(m.PRIMARY, work["rows"][120:210], np.zeros(90))


def test_policies(work, fitted):
    """REQ-V855-MUSR-STATIC-3: retain calibration evidence and honest proxy limits."""
    required = {
        "cic",
        "shift_jev",
        "geoca",
        "tecp",
        "cpr",
        "compcrc",
        "score",
        "scope",
        "scrc_i",
        "bbcrc",
        "bcea",
        "betting_ecrc",
        "slice",
        "fst_cp",
    }
    for policy in fitted["policies"].values():
        assert required <= policy.keys()
        assert all(p["calibration_role"] == "Pure-CAL90" for p in policy.values())
        assert policy["shift_jev"]["calibration_support"] == 90
        assert policy["shift_jev"]["method"] == "Learn-then-Test"
        assert policy["geoca"]["representation_states_used"] is False
        assert policy["tecp"]["sampled_generations"] == 0
        assert policy["tecp"]["quantile_rank"] == 82
        assert policy["cpr"]["knowledge_graph_paths_used"] is False
        comp = policy["compcrc"]
        assert comp["selection_indices"] == list(range(30))
        assert comp["stage_certification_indices"] == [list(range(30, 60)), list(range(60, 90))]
        assert comp["certification_can_reselect"] is False
        assert policy["fst_cp"]["threshold_source"] == "TRAIN120 frozen candidates"
    p = np.linspace(0.01, 0.99, 300)
    for y in [np.zeros(90, dtype=int), np.ones(90, dtype=int)]:
        policy = m.cic(p, y, [0.5, 1.0])
        assert len(policy["accepts"]) == 300
        assert policy["calibration_role"] == "Pure-CAL90"
    assert m.cic(p, np.zeros(90), [1.0])["threshold"] == 1.0
    assert m.cic(p, np.ones(90), [1.0])["threshold"] is None
    for values, labels, cuts in [
        (p, np.zeros(89), [1.0]),
        (p, np.zeros(90), []),
        (p * np.nan, np.zeros(90), [1.0]),
        (p, np.full(90, 2), [1.0]),
        (p, np.zeros(90), [float("nan")]),
    ]:
        with pytest.raises(ValueError):
            m.cic(values, labels, cuts)


@pytest.mark.parametrize("severity,passed", [(-1, True), (0, True), (1, False), (2, False)])
def test_verifier_branches(severity, passed):
    """REQ-V855-MUSR-STATIC-5: info flags pass without a zero-count override."""
    report = dict(
        loaded=True,
        max_severity=severity,
        warning_count=int(severity == 1),
        critical_count=int(severity == 2),
        flag_count=int(severity >= 0),
        flags=[] if severity < 0 else [dict(severity=["info", "warning", "critical"][severity])],
    )
    assert verifier_check(report, False, 0 if severity < 0 else 1) is passed
    assert m.verifier_check is verifier_check
    if severity == 0:
        assert report["flag_count"] >= 1
        assert verifier_check(report, False, 1)


def test_publication_and_replay(tmp_path, work, fitted, monkeypatch):
    """REQ-V855-MUSR-STATIC-4: validate the final schema and reject rehashed tampering."""
    clock = clock_state()
    m.mark(clock, "test")
    refs = m.seal(work, fitted, tmp_path, clock)
    checks = [dict(name=n, passed=True) for n in m.REQUIRED]
    coverage = dict(percent_covered=100.0, missing=0, excluded=0)
    health = dict(affects_gate=False, ran=[], failed=[], timeouts=[])
    value = m.build(work, fitted, refs, checks, coverage, health, "20261212", clock)
    path = tmp_path / "final.json"
    publish(path, value)
    final = json.loads(path.read_bytes())
    assert final["milestone"] == "2026.12.855"
    assert final["task_id"] == "exp10157-musr-prospective-energy"
    assert final["experiment_id"] == 10157
    assert type(final["random_seed"]) is int and final["random_seed"] == 10157
    checksum = final.pop("reproducibility_checksum")
    assert checksum.startswith("sha256:") and checksum == canonical_hash(final)
    assert final["gate_policy"] == "current_milestone_only_v1"
    assert final["verifier_is_oracle"] is False
    assert final["evaluator_vault_unopened"] is True
    assert final["MODEL_SPECS"] == [] and final["generated_tokens"] == 0
    assert type(final["duration_s"]) is float
    assert math.isfinite(final["duration_s"]) and final["duration_s"] > 0
    assert final["duration_s"] == final["task_timestamps"]["wall_time_s"]
    assert final["verdict_class"] == "null"
    assert final["diagnostic_exp10147_max_abs_diff"] <= 1e-12
    assert final["inference_substrate"] == "no_model_load_musr_prospective_static_v855"
    assert isinstance(final["phase_timings_s"], dict)
    assert final["runner_identity"] and final["task_clock_reference"]
    assert len(final["per_unit_rows"]) == 300
    assert len(final["cic_calibration_summary"]) == 31
    assert final["musr_static_predictions_ready_score"] == 1
    assert final["owned_statement_coverage"]["percent_covered"] == 100.0
    assert path.stat().st_size < 10_000_000
    lint = m.command(
        "test_row_lint",
        [sys.executable, "scripts/verdict_row_consistency_lint.py", "--strict", str(path)],
        tmp_path,
        30,
    )
    assert lint["exit_code"] == 0
    monkeypatch.setattr(m, "fit", lambda work: fitted)
    assert m.replay(path)["passed"]
    final["arm_count"] = 32
    publish(path, final)
    assert not m.replay(path)["passed"]
    final["arm_count"] = 31
    publish(path, final)
    side = read(refs["sealed_predictions_reference"])
    side["rows"][0]["arms"][m.PRIMARY]["probability"] += 0.001
    publish(Path(refs["sealed_predictions_reference"]["path"]), side)
    final["sealed_predictions_reference"] = ref(Path(refs["sealed_predictions_reference"]["path"]))
    publish(path, final)
    assert not m.replay(path)["passed"]
    assert not m.replay(tmp_path / "missing.json")["passed"]
    assert not m.ready(fitted, [], coverage)
    assert not m.ready(fitted, checks, dict(coverage, percent_covered=99.0))


def test_gate_and_health_receipts(tmp_path, monkeypatch):
    """REQ-V855-MUSR-STATIC-5: run all gates and retain health failures."""
    calls = []

    def command(name, argv, raw, timeout):
        calls.append((name, argv))
        out = tmp_path / (name + ".stdout")
        report = dict(loaded=True, max_severity=0, flags=[dict(severity="info")], flag_count=1)
        out.write_text(
            json.dumps(dict(reports=[report])) if name == "verifier_check" else "FAILED old_test\n"
        )
        return dict(
            name=name,
            argv=argv,
            passed=True,
            exit_code=1 if name == "verifier_check" else 0,
            timed_out=False,
            wall_time_s=0.1,
            stdout_reference=ref(out),
            stderr_reference=ref(out),
        )

    monkeypatch.setattr(m, "command", command)
    monkeypatch.setattr(m, "code_importers", lambda *args: ["tests/python/test_consumer.py"])
    cov = Mock()
    cov.analysis2.return_value = ("file", [1, 2], [], [], "")
    monkeypatch.setattr(m, "Coverage", lambda **kwargs: cov)
    checks, coverage = m.qualify(tmp_path)
    assert coverage["percent_covered"] == 100.0
    assert any("tests/python/test_consumer.py" in argv for _, argv in calls)
    assert all(r["passed"] for r in checks)
    assert all(r["passed"] for r in m.run_checks(tmp_path / "candidate.json", tmp_path))
    health = m.health_run(tmp_path)
    assert health["affects_gate"] is False and health["cap_s"] == 120
    assert health["failure_details"]
    assert health["ran"] == [[str(m.ROOT / ".venv/bin/pytest"), "tests/python", "-q"]]
    monkeypatch.setattr(
        m, "command", lambda *args: dict(command(*args), passed=False, timed_out=True)
    )
    assert m.health_run(tmp_path)["timeouts"]
    (tmp_path / "verifier_check.stdout").write_text("invalid")
    monkeypatch.setattr(
        m,
        "command",
        lambda *args: dict(
            name=args[0],
            passed=True,
            timed_out=False,
            exit_code=1,
            stdout_reference=ref(tmp_path / "verifier_check.stdout"),
        ),
    )
    assert not m.run_checks(tmp_path / "candidate.json", tmp_path)[0]["passed"]
    stop = Mock()
    stop.wait.side_effect = [False, True]
    m.heartbeat(stop)


def test_main_and_cli(tmp_path, work, fitted, monkeypatch):
    """SCENARIO-V855-MUSR-STATIC-5: cover launch, publication, and verify modes."""
    monkeypatch.setattr(m, "source", lambda root: work)
    monkeypatch.setattr(m, "fit", lambda work: fitted)
    checks = [dict(name=n, passed=True) for n in m.REQUIRED if n not in m.QA]
    coverage = dict(percent_covered=100.0, missing=0, excluded=0)
    monkeypatch.setattr(m, "qualify", lambda raw: (deepcopy(checks), coverage))
    monkeypatch.setattr(
        m, "run_checks", lambda *args: [dict(name=n, passed=True) for n in m.QA[1:]]
    )
    monkeypatch.setattr(m, "command", lambda *args: dict(name=args[0], passed=True))
    monkeypatch.setattr(
        m, "health_run", lambda raw: dict(affects_gate=False, failed=[], timeouts=[], ran=[])
    )
    output = tmp_path / "primary.json"
    assert m.main(["--output", str(output), "--raw", str(tmp_path / "raw")]) == 0
    assert m.main(["--verify", str(output)], clock_state()) == 0
    monkeypatch.setattr(m, "ready", lambda *args: 0)
    assert m.main(["--output", str(output), "--raw", str(tmp_path / "failed")]) == 1
    monkeypatch.setattr(m, "main", lambda **kwargs: 0)
    monkeypatch.setattr(sys, "argv", [m.CLI])
    with pytest.raises(SystemExit) as exc:
        runpy.run_path(str(m.ROOT / m.CLI), run_name="__main__")
    assert exc.value.code == 0


def test_duration_fail_closed(tmp_path, work, fitted):
    """SCENARIO-V855-MUSR-STATIC-4: missing duration must fail the real verifier."""
    clock = clock_state()
    m.mark(clock, "test")
    refs = m.seal(work, fitted, tmp_path / "sidecars", clock)
    m.mark(clock, "sealed")
    coverage = dict(percent_covered=100.0, missing=0, excluded=0)
    checks = [dict(name=name, passed=True) for name in m.REQUIRED]
    value = m.build(
        work, fitted, refs, checks, coverage, dict(affects_gate=False), "20261212", clock
    )
    path = tmp_path / "synthetic_candidate.json"
    publish(path, value)
    clean = m.run_checks(path, tmp_path / "valid")
    assert all(row["passed"] for row in clean)
    value.pop("duration_s")
    publish(path, value)
    receipt = m.run_checks(path, tmp_path / "missing")[0]
    assert receipt["exit_code"] == 1 and not receipt["passed"]
    flags = receipt["verifier_report"]["reports"][0]["flags"]
    assert any(f["kind"] == "METHODOLOGY_MISSING" and "duration_s" in f["detail"] for f in flags)
    assert not m.replay(path)["passed"]


def test_parity_guards(work, fitted):
    """REQ-V855-MUSR-STATIC-2: all matching head parameters must retain diagnostic parity."""
    assert fitted["diagnostic_exp10147_max_abs_diff"] <= 1e-12
    assert m.parity(fitted["heads"], work["diagnostic_heads"]) <= 1e-12
    changed = deepcopy(fitted["heads"])
    changed[m.PRIMARY]["weights"][0] += 1e-5
    with pytest.raises(ValueError, match="diagnostic_head_drift"):
        m.parity(changed, work["diagnostic_heads"])
    changed = deepcopy(fitted["heads"])
    changed.pop(m.PRIMARY)
    with pytest.raises(ValueError):
        m.parity(changed, work["diagnostic_heads"])
    with pytest.raises(ValueError):
        m.envelope(work, dict(clock_state(), boundary=float("nan")))
