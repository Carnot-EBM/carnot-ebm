"""REQ-NLIFEVER-9933: test sealed prospective fits without decoding TEST labels."""

from copy import deepcopy
import json
from pathlib import Path
import runpy
import sys
from unittest.mock import Mock

import numpy as np
import pytest

from carnot.reporting import nlifever_prospective_energy_9933 as m


@pytest.fixture(scope="module")
def work():
    """REQ-NLIFEVER-9933-AUTH: use real authenticated public operands."""
    return m.source(m.ROOT)


@pytest.fixture(scope="module")
def fitted(work):
    """REQ-NLIFEVER-9933-FIT: fit all real arms and calibration lanes."""
    return m.fit(work)


def test_identity_before_publication(work):
    """REQ-NLIFEVER-9933-SEAL: assert exact identity before canonical publication."""
    artifact = m.metadata("20261207", {})
    assert artifact["milestone"] == "2026.12.838"
    assert artifact["task_id"] == "exp9933-nlifever-prospective-energy"
    assert type(artifact["experiment_id"]) is int
    assert artifact["experiment_id"] == 9933
    assert artifact["target_model"]["inference_invoked"] is False
    assert len(m.TRAINED) == 9 and len(m.TRANSFERS) == 10
    assert len(work["frozen_heads"]) == 9
    assert len(work["rows"][0]["features"][m.TEMPORAL[0]]) == 18
    assert len(work["rows"][0]["features"][m.TEMPORAL[1]]) == 21


def test_role_boundary(work, monkeypatch):
    """REQ-NLIFEVER-9933-ISOLATION: forbidden requests never open the vault."""
    with monkeypatch.context() as patch:
        patch.setattr(Path, "open", Mock(side_effect=AssertionError("vault opened")))
        for rows in [[], work["rows"][600:], work["rows"][359:361]]:
            with pytest.raises(ValueError, match="forbidden"):
                m.authorized_labels(rows, work["vault"])
    for rows in [work["rows"][:-1], [work["rows"][0]] * 900]:
        with pytest.raises(ValueError, match="population"):
            m.population(rows)
    with pytest.raises(ValueError, match="train"):
        m.train(m.PRIMARY, work["rows"][360:600], np.zeros(240), {})
    with pytest.raises(ValueError, match="train"):
        m.pure_fit([], np.zeros(0), {})


def test_fits_and_pure_cal(work, fitted):
    """REQ-NLIFEVER-9933-FIT: folds partition cids and transfers remain unchanged."""
    for arm, choice in fitted["choices"].items():
        assert sorted(i for f in choice["folds"] for i in f["validation_indices"]) == list(
            range(360)
        )
        for fold in choice["folds"]:
            train = {work["rows"][i]["cid"] for i in fold["train_indices"]}
            valid = {work["rows"][i]["cid"] for i in fold["validation_indices"]}
            assert not train & valid
        assert choice["cal240_access"] is False
        assert choice["threshold_sequence"] == sorted(set(choice["threshold_sequence"]))
    for arm, (domain, name) in m.TRANSFERS.items():
        assert fitted["heads"][arm] == work["frozen_heads"][domain][name]
    assert fitted["audit"][1]["cal240_touched_before_pure_cert"] is False
    accessed = [i for event in fitted["audit"] for i in event.get("label_item_ids", [])]
    assert len(accessed) == len(set(accessed)) == 600
    assert not set(accessed) & {r["item_id"] for r in work["rows"][600:]}
    assert all(len(row["arms"]) == 19 for row in fitted["predictions"])
    assert len(fitted["predictions"]) == 900
    assert '"label":' not in json.dumps(fitted["predictions"])


def test_certification(fitted, work):
    """REQ-NLIFEVER-9933-CERT: exercise calibrated policies and numerical edges."""
    p = np.linspace(0.01, 0.99, 240)
    y = np.r_[np.zeros(100), np.ones(140)]
    result = m.reference.fst_cp(p, y, [0.2, 0.3, 0.9])
    assert result["targets"]["0.1"]["certified"]
    assert not result["targets"]["0.1"]["tested"][-1]["passed"]
    for policy in fitted["policies"].values():
        assert all(g["calibration_count"] == 80 for g in policy["hgcrc"]["groups"].values())
        assert len(policy["csa"]["grid"]) > 0
        assert all(len(g["eprocess"]) == 240 for g in policy["csa"]["grid"])
        assert not policy["eclosure"]["conditional_accepted_risk_certificate"]
        assert len(policy["dscp"]["prediction_sets"]) == 900
    safe = m.csa(np.zeros(240), np.zeros(240), [0.0, 1.0])
    assert safe["grid"][0]["crossed"]
    assert safe["grid"][0]["eprocess"][-1] > 1
    unsafe = m.csa(np.ones(240), np.ones(240), [0.0, 1.0])
    assert unsafe["grid"][0]["eprocess"] == [1.0] * 240
    assert not unsafe["grid"][1]["crossed"]
    grouped = m.hgcrc(work["rows"][360:600], np.zeros(240), np.zeros(240), [0.0, 1.0])
    assert all(v["certified"] for v in grouped["groups"].values())


@pytest.mark.parametrize("target", ["contract", "protocol", "features", "temporal"])
def test_source_tamper(work, monkeypatch, target):
    """SCENARIO-NLIFEVER-9933-TAMPER: structural drift fails after authentication."""
    original = m.read

    def corrupt(ref):
        value = deepcopy(original(ref))
        if ref["path"] == work["sources"][target]["path"]:
            if target == "contract":
                value["milestone"] = "wrong"
            elif target == "protocol":
                value["primary"] = "length_only"
            else:
                value["rows"][0]["cid"] = -1
        return value

    monkeypatch.setattr(m, "read", corrupt)
    with pytest.raises(ValueError):
        m.source(m.ROOT)


def test_seal_and_replay(work, fitted, tmp_path, monkeypatch):
    """REQ-NLIFEVER-9933-SEAL: recomputation rejects rehashed public tampering."""
    clock = m.timing.clock_state()
    m.timing.mark(clock, "fit")
    refs = m.seal(fitted, tmp_path, m.metadata("20261207", {}), work)
    checks = [dict(name=n, passed=True) for n in m.REQUIRED]
    cov = dict(percent_covered=100.0, missing=0, excluded=0)
    health = dict(ran=[], passed=[], failed=["historical"], timeouts=[], affects_gate=False)
    artifact = m.build(work, fitted, refs, checks, cov, health, "20261207", clock)
    assert artifact["nlifever_static_predictions_ready_score"] == 1
    assert artifact["health_run"]["failed"] == ["historical"]
    assert m.ready(fitted, checks[:-1], cov) == 0
    assert m.ready(fitted, checks + checks[:1], cov) == 0
    assert m.ready(fitted, checks, dict(cov, excluded=1)) == 0
    assert m.ready(fitted, checks, dict(cov, missing=1)) == 0
    assert not any("TAUTOLOGY" in key for key in artifact)
    candidate = tmp_path / "candidate.json"
    m.publish(candidate, artifact)
    monkeypatch.setattr(m, "fit", lambda w: fitted)
    assert m.replay(candidate)["passed"]
    artifact["arm_count"] = 18
    m.publish(candidate, artifact)
    assert not m.replay(candidate)["passed"]
    candidate.write_text("{}")
    assert not m.replay(candidate)["passed"]


def test_gate_driver(tmp_path, monkeypatch):
    """REQ-NLIFEVER-9933-GATES: commands and zero-exclusion accounting fail closed."""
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
    assert not m.run_checks(tmp_path / "candidate.json", tmp_path)[1]["passed"]


def test_cli_publication_order(work, fitted, tmp_path, monkeypatch):
    """SCENARIO-NLIFEVER-9933-CLI: gates precede bounded health and publication."""
    checks = [dict(name=n, passed=True) for n in m.REQUIRED if n not in m.QA]
    monkeypatch.setattr(m, "source", lambda root: work)
    monkeypatch.setattr(m, "fit", lambda w: fitted)
    monkeypatch.setattr(
        m, "qualify", lambda raw: (checks, dict(percent_covered=100.0, missing=0, excluded=0))
    )
    order = []

    def external(*args):
        order.append("gate")
        return [dict(name=n, passed=True) for n in m.QA]

    def health(*args):
        assert order[-1] == "gate"
        order.append("health")
        return dict(ran=[], passed=[], failed=[], timeouts=[], affects_gate=False)

    monkeypatch.setattr(m, "run_checks", external)
    monkeypatch.setattr(m, "health_run", health)
    output = tmp_path / "artifact.json"
    assert (
        m.main(["--date", "20261207", "--raw", str(tmp_path / "raw"), "--output", str(output)]) == 0
    )
    assert order == ["gate", "gate", "health"]
    result = json.loads(output.read_text())
    assert result["nlifever_static_predictions_ready_score"] == 1
    phases = list(result["phase_timings_s"].values())
    assert phases[0]["start_s"] == 0
    assert all(a["end_s"] == b["start_s"] for a, b in zip(phases, phases[1:]))
    monkeypatch.setattr(m, "replay", lambda p: dict(passed=True))
    assert m.main(["--verify", str(output)]) == 0
    with pytest.raises(SystemExit):
        m.main(["--date", "wrong"])
    monkeypatch.setattr(sys, "argv", [m.CLI, "--verify", str(output)])
    with pytest.raises(SystemExit) as exit_info:
        runpy.run_path(str(m.ROOT / m.CLI), run_name="__main__")
    assert exit_info.value.code == 0
