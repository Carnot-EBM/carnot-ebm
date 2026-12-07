"""REQ-REPORT-9907: prospective fits, annotation isolation and complete owned gates."""

from copy import deepcopy
import json
from pathlib import Path
import runpy
import sys
from unittest.mock import Mock

import numpy as np
import pytest

from carnot.reporting import readme_prospective_energy_9907 as m


@pytest.fixture(scope="module")
def work():
    """REQ-REPORT-9907-AUTH: real sealed operands supply meaningful fits."""
    return m.source(m.ROOT)


@pytest.fixture(scope="module")
def fitted(work):
    """REQ-REPORT-9907-FIT: exercise every real item/token arm and CAL lane."""
    return m.fit(work)


def test_identity_before_publication(work):
    """REQ-REPORT-9907-SEAL: exact milestone and task identity must precede publication."""
    artifact = m.metadata("20261207", {})
    assert artifact["milestone"] == "2026.12.836"
    assert artifact["task_id"] == "exp9907-readme-prospective-energy"
    assert type(artifact["experiment_id"]) is int
    assert artifact["experiment_id"] == 9907
    assert len(m.ARMS) == 16 and len(work["frozen_heads"]) == 7
    assert artifact["target_model"]["inference_invoked"] is False


def test_population_and_forbidden_annotations(work):
    """REQ-REPORT-9907-ISOLATION: TEST requests fail before any vault opening."""
    for rows in [[], work["rows"][600:], work["rows"][359:361]]:
        with pytest.raises(ValueError, match="forbidden"):
            m.authorized_annotations(rows, work["vault"])
    with pytest.raises(ValueError, match="population"):
        m.population(work["rows"][:-1])
    for rows in [work["rows"][360:600], []]:
        with pytest.raises(ValueError, match="train"):
            m.pure_fit(rows, np.zeros(len(rows)), {})


def test_oof_and_frozen_parameters(work, fitted):
    """REQ-REPORT-9907-FIT: target folds do not alter retained transfer parameters."""
    for arm, choice in fitted["choices"].items():
        assert sorted(i for f in choice["folds"] for i in f["validation_indices"]) == list(
            range(360)
        )
        assert all(
            not set(f["train_indices"]) & set(f["validation_indices"]) for f in choice["folds"]
        )
        assert len(choice["threshold_sequence"]) > 0
    for arm, (domain, name) in m.TRANSFERS.items():
        assert fitted["heads"][arm] == work["frozen_heads"][domain][name]
    assert fitted["audit"][1]["cal240_touched_before_cert"] is False
    assert fitted["audit"][2]["phase"] == "cal240_certification"
    assert len(fitted["predictions"]) == len(fitted["token_predictions"]) == 900
    assert all(len(r["arms"]) == 16 for r in fitted["predictions"])
    assert all(set(r["arms"]) == set(m.TOKEN_FEATURES) for r in fitted["token_predictions"])
    assert '"label":' not in json.dumps(fitted["token_predictions"])


def test_certification_lanes(fitted):
    """REQ-REPORT-9907-CERT: exact support, strata and faithful null families."""
    p = np.linspace(0.01, 0.99, 240)
    y = np.r_[np.zeros(100), np.ones(140)]
    cuts = [0.2, 0.3, 0.9]
    policy = m.fst_cp(p, y, cuts)
    assert [m.n_min(a) for a in m.ALPHAS] == [29, 14, 6]
    assert policy["targets"]["0.1"]["certified"]
    assert policy["targets"]["0.1"]["tested"][-1]["passed"] is False
    assert not m.fst_cp(p, y, [0.0])["targets"]["0.1"]["certified"]
    for arm in m.ARMS:
        lane = fitted["policies"][arm]
        assert all(g["calibration_count"] == 80 for g in lane["cfc_pac"]["groups"].values())
        assert lane["citeguard"]["null_count"] == 120
        assert not lane["eclosure"]["conditional_accepted_risk_certificate"]
    for arm in m.TOKEN_FEATURES:
        null = fitted["token_policies"][arm]
        assert null["null_context_count"] == 120
        assert null["faithful_cal_token_count"] > 120
        assert null["token_bh"]["family_size"] > 300
    assert m.tail_p([1.0, 2.0], [2.0, 3.0, 0.0]) == [2 / 3, 1 / 3, 1.0]
    for p, y in [(np.zeros(239), np.zeros(239)), (np.full(240, np.nan), np.zeros(240))]:
        with pytest.raises(ValueError):
            m.fst_cp(p, y, cuts)


def test_utf8_overlap():
    """REQ-REPORT-9907-FIT: character spans become byte-overlap token labels."""
    row = dict(answer="aéz")
    trace = dict(answer_byte_offsets=[[0, 1], [1, 3], [3, 4]])
    assert m.token_labels(row, trace, [dict(start=1, end=2)]).tolist() == [0, 1, 0]
    assert m.token_labels(row, trace, []).tolist() == [0, 0, 0]
    with pytest.raises(ValueError):
        m.token_labels(row, trace, [dict(start=0, end=9)])


@pytest.mark.parametrize("target", ["protocol", "static", "traces", "contract"])
def test_source_tamper(work, monkeypatch, target):
    """SCENARIO-REPORT-9907-TAMPER: authenticated structural drift is rejected."""
    original = m.read
    path = work["sources"][target]["path"]

    def corrupt(ref):
        value = deepcopy(original(ref))
        if ref["path"] == path:
            if target == "protocol":
                value["primary"] = "length_only"
            elif target == "static":
                value["splits"]["CAL240"][0]["features"][m.PRIMARY][0] = float("nan")
            elif target == "traces":
                value["rows"][0]["answer_byte_offsets"] = []
            else:
                value["milestone"] = "wrong"
        return value

    monkeypatch.setattr(m, "read", corrupt)
    with pytest.raises(ValueError):
        m.source(m.ROOT)


def test_seal_replay_and_aggregate(work, fitted, tmp_path, monkeypatch):
    """REQ-REPORT-9907-SEAL: full replay defeats rehashed aggregate tampering."""
    clock = m.reference.clock_state()
    m.reference.mark(clock, "fit")
    refs = m.seal(fitted, tmp_path, m.metadata("20261207", {}), work)
    checks = [dict(name=n, passed=True) for n in m.REQUIRED]
    coverage = dict(percent_covered=100.0, missing=0, excluded=0)
    health = dict(ran=[], passed=[], failed=["historical"], timeouts=[], affects_gate=False)
    value = m.build(work, fitted, refs, checks, coverage, health, "20261207", clock)
    assert value["readme_static_predictions_ready_score"] == 1
    assert value["health_run"]["failed"] == ["historical"]
    assert m.ready(fitted, checks[:-1], coverage) == 0
    assert m.ready(fitted, checks + checks[:1], coverage) == 0
    assert m.ready(fitted, checks, dict(coverage, missing=1)) == 0
    candidate = tmp_path / "candidate.json"
    m.publish(candidate, value)
    assert m.replay(candidate)["passed"]
    value["arm_count"] = 15
    m.publish(candidate, value)
    assert not m.replay(candidate)["passed"]
    candidate.write_text("{}")
    assert not m.replay(candidate)["passed"]
    with pytest.raises(ValueError):
        m.train("bad", work["rows"][:3], np.zeros(3), {})


def test_owned_gate_driver(tmp_path, monkeypatch):
    """REQ-REPORT-9907-GATES: all named checks and zero-exclusion statements gate."""
    monkeypatch.setattr(m, "code_importers", lambda *a: [m.TEST])
    monkeypatch.setattr(m, "command", lambda name, *a: dict(name=name, passed=True))
    fake = Mock()
    fake.analysis2.return_value = ("file", [1, 2], [], [], "")
    monkeypatch.setattr(m, "Coverage", lambda **k: fake)
    checks, cov = m.qualify(tmp_path)
    assert cov["percent_covered"] == 100.0
    assert all(c["passed"] for c in checks)
    fake.analysis2.return_value = ("file", [1, 2], [1], [2], "")
    assert m.qualify(tmp_path)[1]["percent_covered"] == 50.0
    monkeypatch.setattr(
        m, "verifier_check", lambda r: dict(r, verifier_report=dict(reports=[dict(max_severity=1)]))
    )
    checks = m.run_checks(tmp_path / "candidate.json", tmp_path)
    assert not checks[1]["passed"]


def test_cli_and_publication(work, fitted, tmp_path, monkeypatch):
    """SCENARIO-REPORT-9907-CLI: private output follows gates then bounded health."""
    checks = [dict(name=n, passed=True) for n in m.REQUIRED if n not in m.QA]
    monkeypatch.setattr(m, "source", lambda root: work)
    monkeypatch.setattr(m, "fit", lambda data: fitted)
    monkeypatch.setattr(
        m, "qualify", lambda raw: (checks, dict(percent_covered=100.0, missing=0, excluded=0))
    )
    monkeypatch.setattr(m, "run_checks", lambda *a: [dict(name=n, passed=True) for n in m.QA])
    monkeypatch.setattr(m, "health_run", lambda raw: dict(ran=[], failed=[], affects_gate=False))
    out, raw = tmp_path / "result.json", tmp_path / "raw"
    assert m.main(["--date", "20261207", "--output", str(out), "--raw", str(raw)]) == 0
    artifact = json.loads(out.read_text())
    assert artifact["readme_static_predictions_ready_score"] == 1
    assert artifact["test300_label_access_count"] == 0
    monkeypatch.setattr(m, "replay", lambda p: dict(passed=True))
    assert m.main(["--verify", str(out)]) == 0
    monkeypatch.setattr(sys, "argv", [m.CLI, "--verify", str(out)])
    with pytest.raises(SystemExit) as exit_info:
        runpy.run_path(str(m.ROOT / m.CLI), run_name="__main__")
    assert exit_info.value.code == 0
    runpy.run_path(str(m.ROOT / m.CLI), run_name="owned_import")
    with pytest.raises(SystemExit):
        m.main(["--date", "wrong"])
