"""REQ-MMLUPRO-9958: test sealed prospective fits without decoding TEST labels."""

from copy import deepcopy
import json
from pathlib import Path
import runpy
import sys
from unittest.mock import Mock

import numpy as np
import pytest

from carnot.reporting import mmlupro_prospective_energy_9958 as m


@pytest.fixture(scope="module")
def work():
    """REQ-MMLUPRO-9958-AUTH: use real authenticated public operands."""
    return m.source(m.ROOT)


@pytest.fixture(scope="module")
def fitted(work):
    """REQ-MMLUPRO-9958-FIT: fit all real arms and calibration lanes."""
    return m.fit(work)


def test_identity_before_publication(work):
    """REQ-MMLUPRO-9958-SEAL: assert exact identity before canonical publication."""
    artifact = m.metadata("20261208", {})
    assert artifact["milestone"] == "2026.12.840"
    assert artifact["task_id"] == "exp9958-mmlupro-prospective-energy"
    assert type(artifact["experiment_id"]) is int
    assert artifact["experiment_id"] == 9958
    assert artifact["target_model"] == "not_applicable_no_model_load"
    assert len(m.TRAINED) == 10 and len(m.TRANSFERS) == 11
    assert len(work["frozen_heads"]) == 10
    assert len(work["rows"][0]["features"][m.SEMANTIC[0]]) == 7
    assert len(work["rows"][0]["features"][m.SEMANTIC[1]]) == 7


def test_role_boundary(work, monkeypatch):
    """REQ-MMLUPRO-9958-ISOLATION: forbidden requests never open the vault."""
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
    """REQ-MMLUPRO-9958-FIT: folds partition cids and transfers remain unchanged."""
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
    assert all(len(row["arms"]) == 21 for row in fitted["predictions"])
    assert len(fitted["predictions"]) == 900
    assert '"label":' not in json.dumps(fitted["predictions"])


def test_certification(fitted, work):
    """REQ-MMLUPRO-9958-CERT: exercise calibrated policies and numerical edges."""
    p = np.linspace(0.01, 0.99, 240)
    y = np.r_[np.zeros(100), np.ones(140)]
    result = m.learners.fst_cp(p, y, [0.2, 0.3, 0.9])
    assert result["targets"]["0.1"]["certified"]
    assert not result["targets"]["0.1"]["tested"][-1]["passed"]
    for policy in fitted["policies"].values():
        assert all(g["calibration_count"] == 30 for g in policy["hgcrc"]["groups"].values())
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
    assert not any(v["certified"] for v in grouped["groups"].values())
    # Thirty zero-error cases cannot clear the simultaneous eight-domain bound.
    expanded = m.hgcrc(work["rows"][360:600] * 4, np.zeros(960), np.zeros(960), [0.0, 1.0])
    assert all(v["certified"] for v in expanded["groups"].values())


@pytest.mark.parametrize("target", ["contract", "roster", "features", "role_seal"])
def test_source_tamper(work, monkeypatch, target):
    """SCENARIO-MMLUPRO-9958-TAMPER: structural drift fails after authentication."""
    original = m.read

    def corrupt(ref):
        value = deepcopy(original(ref))
        if ref["path"] == work["sources"][target]["path"]:
            if target == "contract":
                value["milestone"] = "wrong"
            elif target == "role_seal":
                value["public_roster_sha256"] = "wrong"
            else:
                value["rows"][0]["question_id"] = -1
        return value

    monkeypatch.setattr(m, "read", corrupt)
    with pytest.raises(ValueError):
        m.source(m.ROOT)


def test_seal_and_replay(work, fitted, tmp_path, monkeypatch):
    """REQ-MMLUPRO-9958-SEAL: recomputation rejects rehashed public tampering."""
    clock = m.timing.clock_state()
    m.timing.mark(clock, "fit")
    refs = m.seal(fitted, tmp_path, m.metadata("20261208", {}), work)
    checks = [dict(name=n, passed=True) for n in m.REQUIRED]
    cov = dict(percent_covered=100.0, missing=0, excluded=0)
    health = dict(ran=[], passed=[], failed=["historical"], timeouts=[], affects_gate=False)
    artifact = m.build(work, fitted, refs, checks, cov, health, "20261208", clock)
    assert artifact["mmlupro_static_predictions_ready_score"] == 1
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
    """REQ-MMLUPRO-9958-GATES: commands and zero-exclusion accounting fail closed."""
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
    assert not m.run_checks(tmp_path / "candidate.json", tmp_path)[1]["passed"]


def test_cli_publication_order(work, fitted, tmp_path, monkeypatch):
    """SCENARIO-MMLUPRO-9958-CLI: gates precede bounded health and publication."""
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
        m.main(["--date", "20261208", "--raw", str(tmp_path / "raw"), "--output", str(output)]) == 0
    )
    assert order == ["gate", "gate", "health"]
    result = json.loads(output.read_text())
    assert result["mmlupro_static_predictions_ready_score"] == 1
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


@pytest.mark.parametrize(
    "severity,exit_code,flags,expected",
    [
        (-1, 0, [], True),
        (0, 1, [{"severity": "info"}], True),
        (1, 1, [{"severity": "warning"}], False),
        (2, 2, [{"severity": "critical"}], False),
        (-1, 3, [], False),
    ],
)
def test_unified_verifier(tmp_path, severity, exit_code, flags, expected):
    """REQ-MMLUPRO-9958-GATES: clean/info pass, warning/critical/crash fail."""
    p = tmp_path / "report.json"
    p.write_text(json.dumps({"reports": [dict(loaded=True, max_severity=severity, flags=flags)]}))
    receipt = dict(stdout_reference=dict(path=str(p)), exit_code=exit_code, timed_out=False)
    assert m.verifier_check(receipt)["passed"] is expected
    assert not m.verifier_check(dict(receipt, timed_out=True))["passed"]
    p.write_text("{}")
    assert not m.verifier_check(receipt)["passed"]


def test_touckan_gradient_and_monotonicity(work, fitted):
    """REQ-MMLUPRO-9958-FIT: analytical gradients match finite differences."""
    from scipy.optimize import check_grad

    rng = np.random.default_rng(9958)
    z = rng.normal(size=(12, 4))
    y = np.arange(12) % 2
    theta = rng.normal(scale=0.1, size=22)
    error = check_grad(
        lambda t: m.touckan_loss(t, z, y)[0], lambda t: m.touckan_loss(t, z, y)[1], theta
    )
    assert error < 1e-6
    assert fitted["multialpha"]["passed"]
    assert set(fitted["policies"][m.PRIMARY]["hgcrc"]["groups"]) == set(m.admission.DOMAINS)
    assert len(fitted["heads"]["semantic_residual_energy"]["weights"]) == 7
    assert len(fitted["heads"]["semantic_residual_prob_control"]["weights"]) == 7
    nested = m.monotonicity(
        np.array([0.1, 0.3, 0.7]),
        {
            "targets": {
                "0.1": {"threshold": 0.4},
                "0.2": {"threshold": 0.2},
                "0.4": {"threshold": 0.8},
            }
        },
    )
    assert not nested["passed"] and nested["violation_count"] == 1
    assert all(len(p["clift"]["bank"]) == 2 for p in fitted["policies"].values())


def test_label_slices_only(work, monkeypatch):
    """REQ-MMLUPRO-9958-ISOLATION: no decoder receives a TEST300 record."""
    original = m.json.loads
    decoded = []

    def audit(blob, *a, **kw):
        value = original(blob, *a, **kw)
        decoded.append(value["item_id"])
        return value

    with monkeypatch.context() as patch:
        patch.setattr(m.json, "loads", audit)
        assert len(m.authorized_labels(work["rows"][:360], work["vault"])) == 360
        assert len(m.authorized_labels(work["rows"][360:600], work["vault"])) == 240
    assert decoded == [r["item_id"] for r in work["rows"][:600]]
