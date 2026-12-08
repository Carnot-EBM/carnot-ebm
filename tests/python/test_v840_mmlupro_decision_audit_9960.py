"""REQ-MMLUPRO-9960: test custody and reductions without opening real TEST labels."""

from copy import deepcopy
import json
from pathlib import Path
import runpy
import sys
from unittest.mock import Mock

import numpy as np
import pytest
from scipy.stats import rankdata

from carnot.reporting import mmlupro_decision_audit_9960 as m


@pytest.fixture(scope="module")
def public():
    """REQ-MMLUPRO-9960-AUTH: authenticate real public bytes; no evaluator access."""
    return m.authenticate(m.ROOT)


@pytest.fixture
def retained(public, tmp_path):
    """REQ-MMLUPRO-9960-AUTH: private synthetic labels cannot reveal TEST outcomes."""
    work = deepcopy(public)
    labels = {r["item_id"]: dict(label=i % 2) for i, r in enumerate(work["test_rows"])}
    vault = tmp_path / "synthetic.json"
    m.compact_json(vault, dict(rows=[dict(item_id=k, y=v["label"]) for k, v in labels.items()]))
    work.update(label_reference=m.reference(vault), opening_marker=str(tmp_path / "opening.json"))
    return work, labels


def test_identity_before_publication(public):
    """REQ-MMLUPRO-9960-PUBLISH: exact integer identity must precede publication."""
    value = m.metadata("20261208")
    assert value["milestone"] == "2026.12.840"
    assert value["task_id"] == "exp9960-mmlupro-decision-audit"
    assert type(value["experiment_id"]) is int
    assert value["experiment_id"] == 9960
    assert value["gate_policy"] == "current_milestone_only_v1"
    assert value["MODEL_SPECS"] == [] and value["generated_tokens"] == 0
    assert public["seals_authenticated"] and not public["labels_opened"]
    assert len(m.STATIC) == 21 and len(m.ONLINE) == 8 and len(m.TRANSFERS) == 11


def test_one_shot_and_restore(retained, monkeypatch):
    """REQ-MMLUPRO-9960-AUTH: one read follows authentication; replay never reopens."""
    work, labels = retained
    original = Path.read_bytes
    opened = []

    def observe(path):
        if str(path) == work["label_reference"]["path"]:
            opened.append(str(path))
        return original(path)

    monkeypatch.setattr(Path, "read_bytes", observe)
    assert m.open_labels(work) == labels
    assert len(opened) == 1
    assert work["authentication_monotonic_ns"] < work["label_open_monotonic_ns"]
    with pytest.raises(ValueError, match="already_opened"):
        m.open_labels(work)
    recovered = deepcopy(work)
    recovered["labels_opened"] = False
    assert m.restore_labels(recovered, work) == labels
    assert len(opened) == 1
    bad = deepcopy(work)
    bad["seals_authenticated"] = False
    with pytest.raises(ValueError, match="authentication"):
        m.open_labels(bad)
    receipt = json.loads(Path(work["opening_marker"]).read_text())
    receipt["test300_label_open_count"] = 2
    m.compact_json(Path(work["opening_marker"]), receipt)
    bad["opening_receipt_reference"] = m.reference(Path(work["opening_marker"]))
    with pytest.raises(ValueError, match="opening_drift"):
        m.restore_labels(recovered, bad)


def test_bad_labels_fail_closed(retained):
    """REQ-MMLUPRO-9960-AUTH: an invalid vault consumes the opening, never retries."""
    work, _ = retained
    path = Path(work["label_reference"]["path"])
    m.compact_json(path, dict(rows=[]))
    work["label_reference"] = m.reference(path)
    with pytest.raises(ValueError, match="label_support"):
        m.open_labels(work)
    assert Path(work["opening_marker"]).exists()


def test_public_panels_and_tamper(public, monkeypatch):
    """SCENARIO-MMLUPRO-9960-TAMPER: reject altered public payload and roster support."""
    static, online = m.panels(public)
    assert set(static) == set(m.STATIC) and set(online) == set(m.ONLINE)
    for field in ["test_rows", "static_rows", "online_rows"]:
        bad = deepcopy(public)
        bad[field] = bad[field][:-1]
        with pytest.raises(ValueError, match="support"):
            m.panels(bad)
    original = m.read

    def changed(ref):
        value = original(ref)
        if "prediction_seal.json" in ref["path"] and "9958" in ref["path"]:
            value["payload_sha256"] = "tampered"
        return value

    monkeypatch.setattr(m, "read", changed)
    with pytest.raises(ValueError, match="prediction_seal"):
        m.authenticate(m.ROOT)


def test_bootstrap_math_and_strict_scores():
    """SCENARIO-MMLUPRO-9960-NULL: shared draws and strict joint endpoint gates."""
    y = np.array([0, 1, 0, 1])
    p = np.array([0.1, 0.4, 0.4, 0.9])
    ids = m.bootstrap_indices(y, 40)
    assert np.array_equal(ids, m.bootstrap_indices(y, 40))
    actual = m.bootstrap_distribution(p, y, ids)
    for i, draw in enumerate(ids):
        yy, pp = y[draw], p[draw]
        n = yy.sum()
        expected = (sum(rankdata(pp) * yy) - n * (n + 1) / 2) / (n * (4 - n))
        assert actual["auroc"][i] == pytest.approx(expected)
        assert actual["brier"][i] == pytest.approx(np.mean((pp - yy) ** 2))
    with pytest.raises(ValueError, match="class_support"):
        m.bootstrap_indices([0, 0], 5)
    control = dict(auroc=np.zeros(40), brier=np.ones(40))
    c = m.contrast(
        "t", "c", actual, control, dict(auroc=0.8, brier=0.1), dict(auroc=0.5, brier=0.2), "h"
    )
    assert c["seed"] == 9940
    assert c["brier"]["point"] == pytest.approx(0.1)
    fair = dict(auroc=dict(lower=0.01), brier=dict(lower=0))
    online = [
        dict(
            treatment="adaptive_nlifever_warm_localized_energy",
            control="adaptive_nlifever_probability_length_rich",
            auroc=dict(lower=0.02),
            brier=dict(lower=-0.01),
        )
    ]
    assert m.scientific_scores(fair, online)["prospective_energy_increment_score"] == 0
    assert m.scientific_scores(fair, online)["shifted_learning_signal_score"] == 1
    fair["brier"]["lower"] = 0.01
    assert m.scientific_scores(fair, [])["independent_generalization_score"] == 1
    empty = m.mask_summary(np.zeros(4, dtype=bool), y, ids)
    assert empty["accepted_error"] == "undefined_no_accepted_items"
    assert empty["empty_bootstrap_draws"] == 40
    full = m.mask_summary(np.ones(4, dtype=bool), y, ids)
    assert full["accepted_error"] == 0.5


@pytest.fixture
def audited(retained, monkeypatch):
    """REQ-MMLUPRO-9960-BOOTSTRAP: execute every arm with synthetic held-out outcomes."""
    work, _ = retained
    monkeypatch.setattr(m, "DRAWS", 40)
    labels = m.open_labels(work)
    return work, m.audit(work, labels)


def test_all_reductions_and_certification(audited):
    """REQ-MMLUPRO-9960-CAL: all frozen methods report actual test risk separately."""
    work, data = audited
    assert len(data["rows"]) == len(data["per_unit_rows"]) == 300
    assert data["rows"] == data["per_unit_rows"]
    assert len(data["static_arm_metrics"]) == 21 and len(data["online_arm_metrics"]) == 8
    assert len(data["online_bootstrap_contrasts"]) == 32
    assert len(data["transfer_10source_metrics"]["arms"]) == 11
    assert set(data["per_domain_slices_8"]) == set(m.DOMAINS)
    assert data["reasoning_vs_factual_transfer_contrast"]["control"] == "nlifever_transfer"
    expected = int(work["heads"]["policies"][m.PRIMARY]["fst_cp"]["targets"]["0.1"]["certified"])
    assert data["pure_cal_primary_fst_certified_alpha01_score"] == expected
    assert data["pure_cal240_eclosure_test300"]["conditional_accepted_risk_certificate"] is False
    assert len(data["pure_cal240_hgcrc_test300"]["arms"][m.PRIMARY]["groups"]) == 8
    assert data["pure_cal240_csa_test300"]["diagnostic_only"]


def checks():
    """REQ-MMLUPRO-9960-GATES: a complete synthetic receipt set tests gate decisions."""
    return [dict(name=n, passed=True, max_severity=0) for n in m.REQUIRED]


def test_build_replay_and_identity_tamper(audited, tmp_path, monkeypatch):
    """REQ-MMLUPRO-9960-PUBLISH: replay rejects altered science and identity."""
    work, data = audited
    clock = m.new_clock(m.time.monotonic_ns(), "2026-12-08T00:00:00+00:00")
    m.finish(clock, "test", tmp_path)
    with pytest.raises(ValueError, match="duplicate_phase"):
        m.finish(clock, "test", tmp_path)
    coverage = dict(percent_covered=100.0, excluded=0)
    health = dict(affects_gate=False, failed=["old"], timeouts=["old_timeout"])
    args = [work, data, checks(), coverage, health, "20261208", clock]
    value = m.build(*args)
    assert value["milestone"] == "2026.12.840"
    assert value["task_id"] == "exp9960-mmlupro-decision-audit"
    assert type(value["experiment_id"]) is int and value["experiment_id"] == 9960
    assert value["mmlupro_audit_complete_score"] == 1
    assert value["verdict_class"] == (
        "positive" if data["prospective_energy_increment_score"] else "null"
    )
    args[2] = []
    assert m.build(*args)["verdict_class"] == "disqualified"
    args[2] = checks()
    positive = deepcopy(data)
    positive["prospective_energy_increment_score"] = 1
    args[1] = positive
    assert m.build(*args)["verdict_class"] == "positive"
    monkeypatch.setattr(m, "authenticate", lambda root: deepcopy(work))
    candidate = tmp_path / "candidate.json"
    m.compact_json(candidate, value)
    assert m.replay(candidate)["passed"]
    for field, changed in [
        ("experiment_id", 9934),
        ("reproducibility_checksum", "bad"),
        ("health_run", dict(affects_gate=True)),
    ]:
        bad = dict(value, **{field: changed})
        m.compact_json(candidate, bad)
        assert not m.replay(candidate)["passed"]
    m.compact_json(
        candidate,
        dict(
            value,
            gate_check_summary=[
                dict(name="x", passed=True, stdout_reference=m.reference(candidate))
            ],
        ),
    )
    assert not m.replay(candidate)["passed"]


def test_qualification_and_guards(tmp_path, monkeypatch):
    """REQ-MMLUPRO-9960-GATES: coverage and importer receipts cannot be omitted."""
    monkeypatch.setattr(
        m, "run", lambda name, argv, raw, **kw: dict(name=name, argv=argv, passed=True)
    )
    monkeypatch.setattr(m, "code_importers", lambda *args: ["tests/python/test_existing.py"])
    fake = Mock()
    fake.analysis2.return_value = ("p", [1, 2], [], [], "")
    monkeypatch.setattr(m, "Coverage", Mock(return_value=fake))
    monkeypatch.setattr(m, "reference", lambda path: dict(path=str(path), sha256="private"))
    qualified, coverage = m.qualify(tmp_path / "gates")
    assert coverage["percent_covered"] == 100 and coverage["excluded"] == 0
    assert all(c["passed"] for c in qualified)
    fake.analysis2.return_value = ("p", [1, 2], [], [2], "")
    assert not m.qualify(tmp_path / "missing")[0][-1]["passed"]
    monkeypatch.setattr(
        m,
        "verifier_check",
        lambda result: dict(result, verifier_report=dict(reports=[dict(max_severity=0)])),
    )
    assert all(c["passed"] for c in m.artifact_checks(tmp_path / "candidate.json", tmp_path))
    monkeypatch.setattr(
        m,
        "verifier_check",
        lambda result: dict(
            result, passed=False, verifier_report=dict(reports=[dict(max_severity=2)])
        ),
    )
    assert not m.artifact_checks(tmp_path / "candidate.json", tmp_path)[1]["passed"]


def test_health_records_failures(tmp_path, monkeypatch):
    """REQ-MMLUPRO-9960-GATES: older failures/timeouts have no gate authority."""
    answers = iter(
        [
            dict(name="historical_e2e_018_021", passed=False, timed_out=False),
            dict(name="repository_health", passed=False, timed_out=True),
        ]
    )
    monkeypatch.setattr(m, "run", lambda *args, **kwargs: next(answers))
    health = m.health_run(tmp_path)
    assert health["affects_gate"] is False
    assert health["failed"] == ["historical_e2e_018_021"]
    assert health["timeouts"] == ["repository_health"]


def test_main_orchestration_and_script(audited, tmp_path, monkeypatch):
    """REQ-MMLUPRO-9960-PUBLISH: exercise ordered phases and both recovery paths."""
    work, data = audited
    monkeypatch.setattr(m, "authenticate", lambda root: deepcopy(work))
    monkeypatch.setattr(m, "audit", lambda *args: deepcopy(data))
    monkeypatch.setattr(
        m, "qualify", lambda raw: (checks(), dict(percent_covered=100.0, excluded=0))
    )
    monkeypatch.setattr(m, "artifact_checks", lambda *args: [dict(name="final_guard", passed=True)])
    monkeypatch.setattr(m, "health_run", lambda raw: dict(affects_gate=False))
    output = tmp_path / "result.json"
    assert m.main(["--output", str(output), "--date", "20261208"]) == 0
    assert json.loads(output.read_text())["test300_label_open_count"] == 1
    work["labels_opened"] = False
    Path(work["opening_marker"]).unlink()
    assert m.main(["--output", str(output)]) == 0
    monkeypatch.setattr(m, "replay", lambda path: dict(passed=True))
    assert m.main(["--cold-replay", str(output)]) == 0
    monkeypatch.setattr(sys, "argv", [m.CLI, "--cold-replay", str(output)])
    with pytest.raises(SystemExit) as result:
        runpy.run_path(str(m.ROOT / m.CLI), run_name="__main__")
    assert result.value.code == 0


@pytest.mark.parametrize(
    "severity,exit_code,flags,expected",
    [
        (-1, 0, [], True),
        (0, 1, [dict(severity="info")], True),
        (1, 1, [dict(severity="warning")], False),
        (2, 2, [dict(severity="critical")], False),
        (-1, 3, [], False),
        (-1, 0, [dict(severity="warning")], False),
    ],
)
def test_unified_verifier_clean_info_warning_critical(
    severity, exit_code, flags, expected, tmp_path
):
    """REQ-MMLUPRO-9960-GATES: exact operator predicate accepts clean and info only."""
    output = tmp_path / "verify.json"
    m.compact_json(output, dict(reports=[dict(loaded=True, max_severity=severity, flags=flags)]))
    receipt = dict(exit_code=exit_code, timed_out=False, stdout_reference=m.reference(output))
    actual = m.verifier_check(receipt)
    assert actual["passed"] is expected
    assert not m.verifier_check(dict(receipt, timed_out=True))["passed"]
    m.compact_json(output, dict(reports=[]))
    assert not m.verifier_check(dict(receipt, stdout_reference=m.reference(output)))["passed"]
    output.write_text("invalid")
    assert not m.verifier_check(dict(receipt, stdout_reference=m.reference(output)))["passed"]


def test_seal_auth_never_opens_evaluator(monkeypatch, public):
    """REQ-MMLUPRO-9960-AUTH: even hashing evaluator bytes is forbidden in authentication."""
    original = Path.read_bytes

    def guarded(path):
        assert "evaluator_labels" not in str(path)
        return original(path)

    monkeypatch.setattr(Path, "read_bytes", guarded)
    work = m.authenticate(m.ROOT)
    assert work["seals_authenticated"] and not work["labels_opened"]
    assert len({r["cid"] for r in work["test_rows"]}) == 300


def test_cli_failure_and_replay_failure(tmp_path, monkeypatch):
    """REQ-MMLUPRO-9960-PUBLISH: both CLI exit paths report real replay status."""
    monkeypatch.setattr(m, "replay", lambda path: dict(passed=False))
    assert m.main(["--cold-replay", str(tmp_path / "bad.json")]) == 1
    assert not m.replay(tmp_path / "bad.json")["passed"]
