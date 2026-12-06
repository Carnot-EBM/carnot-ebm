"""REQ-REPORT-9894: real fits, guarded scalar access and fail-closed gates."""

from copy import deepcopy
import json
from pathlib import Path
import runpy
import sys
from unittest.mock import Mock

import numpy as np
import pytest
from scipy.special import expit

from carnot.reporting import summ_prospective_energy_9894 as m


@pytest.fixture(scope="module")
def work():
    """REQ-REPORT-9894-AUTH: authenticate real admitted operands."""
    return m.source(m.ROOT)


@pytest.fixture(scope="module")
def fitted(work):
    """REQ-REPORT-9894-FIT: exercise every real head and certification lane."""
    return m.fit(work)


def test_identity_and_source(work, monkeypatch):
    """REQ-REPORT-9894-SEAL: exact identity is checked before publication."""
    meta = m.metadata("20261206", {})
    assert meta["milestone"] == "2026.12.835"
    assert meta["task_id"] == "exp9894-summ-prospective-energy"
    assert type(meta["experiment_id"]) is int and meta["experiment_id"] == 9894
    assert meta["inference_substrate"] == "no_model_load_v835_summ_prospective_static"
    assert len(work["frozen_heads"]) == 6 and len(m.ARMS) == 15
    assert len({r["document_sha256"] for r in work["rows"]}) == 900
    original = Path.open

    def guard(path, *args, **kwargs):
        assert "label" not in str(path.resolve()).lower()
        return original(path, *args, **kwargs)

    monkeypatch.setattr(Path, "open", guard)
    assert m.source(m.ROOT) == work
    for rows in [[], work["rows"][600:], work["rows"][449:451]]:
        with pytest.raises(ValueError, match="forbidden"):
            m.labels_for(rows, work["evaluator_labels_reference"])
    with pytest.raises(ValueError, match="population"):
        m.population(work["rows"][:-1])


@pytest.mark.parametrize("target", ["protocol", "features", "roster", "contract"])
def test_source_drift(work, monkeypatch, target):
    """SCENARIO-REPORT-9894-TAMPER: hashes are supplemented by structural checks."""
    original = m.read
    path = work["source_references"][target]["path"]

    def corrupt(ref):
        value = deepcopy(original(ref))
        if ref["path"] == path:
            if target == "protocol":
                value["primary"] = "length_only"
            elif target == "features":
                value["static"]["splits"]["CAL150"][0]["features"][m.PRIMARY][0] = float("nan")
            elif target == "roster":
                value["rows"][0]["document_sha256"] = value["rows"][1]["document_sha256"]
            else:
                value["retained_exp9881_reference"]["sha256"] = "bad"
        return value

    monkeypatch.setattr(m, "read", corrupt)
    with pytest.raises(ValueError):
        m.source(m.ROOT)


def test_real_oof_and_frozen_sources(work, fitted):
    """REQ-REPORT-9894-FIT: independent folds and target-only OOF calibration."""
    choices = fitted["choices"]
    for arm, choice in choices.items():
        assert len(choice["folds"]) == 5
        assert sorted(i for f in choice["folds"] for i in f["validation_indices"]) == list(
            range(450)
        )
        for fold in choice["folds"]:
            assert len(fold["train_indices"]) == 360
            assert len(fold["validation_indices"]) == 90
            assert not set(fold["train_indices"]) & set(fold["validation_indices"])
        p = expit(np.asarray(choice["oof_raw_logits"]) / choice["temperature"])
        for alpha in m.ALPHAS:
            assert (
                choice["threshold_sequences"][str(alpha)]
                == np.unique(np.quantile(p, m.support_plan(alpha, 0.05)["quantiles"])).tolist()
            )
        assert choice["cal150_access_for_sequence"] is False
        assert set(choice["cfc_quantile_regression"]["coefficients"]) == set(m.TERTILES)
    for arm, (domain, prior) in m.TRANSFERS.items():
        assert fitted["heads"]["heads"][arm] == work["frozen_heads"][domain][prior]
    assert fitted["heads"]["heads"]["energy_donor"]["donor_seed"] == 9894
    assert fitted["access_audit"][1]["cal150_touched_before_cert"] is False
    assert fitted["access_audit"][2]["phase"] == "cal150_certification"
    assert len(fitted["predictions"]) == 900
    assert all(len(r["arms"]) == len(r["pure_arms"]) == 15 for r in fitted["predictions"])
    assert '"label":' not in json.dumps(fitted["predictions"])
    with pytest.raises(ValueError):
        m.pure_fit(work["rows"][450:600], np.zeros(150), {})


def test_primary_budget_and_first_failure(fitted):
    """SCENARIO-REPORT-9894-PRIMARY: full primary delta never inherits Bonferroni."""
    assert [m.support_plan(a, 0.05)["n_min"] for a in m.ALPHAS] == [29, 14, 6]
    assert m.FAMILY_DELTA == 0.05 / 42
    p = np.r_[np.full(34, 0.05), np.full(116, 0.9)]
    y = np.r_[1, np.zeros(33), np.ones(116)]
    cuts = {str(a): [0.05, 0.9] for a in m.ALPHAS}
    r = m.fst_cp(p, y, cuts)
    assert r["targets"]["0.1"]["certified"] is False
    assert r["targets"]["0.2"]["threshold"] == 0.05
    policies = fitted["heads"]["lane_b_policies"]
    assert policies[m.PRIMARY]["fst_cp_cal150"]["delta"] == 0.05
    for arm in m.TRANSFERS:
        assert policies[arm]["fst_cp_family_cal150"]["delta"] == m.FAMILY_DELTA


def test_b2_and_risk_separation(work, fitted):
    """REQ-REPORT-9894-LANES: QR/PAC, summary BH and marginal risks stay explicit."""
    assert m.bh([0.01, 0.03, 0.04, 0.9], 0.05)["accepted"] == [True, False, False, False]
    assert m.bh([0.001, 0.002], 0.05)["accepted"] == [True, True]
    assert m.bh([0.9], 0.05)["threshold"] is None
    with pytest.raises(ValueError):
        m.bh([float("nan")], 0.05)
    for arm, settings in fitted["heads"]["lane_b_policies"].items():
        cfc = settings["cfc_pac_cal150"]
        assert set(cfc["groups"]) == set(m.TERTILES)
        assert cfc["target_certificate_claimed"] is False
        for group in cfc["groups"].values():
            assert group["calibration_count"] == 50
            assert group["pac_margin"] > 0
        assert settings["eclosure_cal150"]["conditional_accepted_risk_certificate"] is False
        fdr = fitted["citeguard"][arm]
        assert len(fdr["test300_pvalues"]) == 300
        assert fdr["sentence_level_fdr_claimed"] is False
        assert fdr["null_calibration_role"] == "CAL150 wrong summaries only"
        assert len(fdr["pvalues"]) == 900
    null = m.citeguard(np.array([]), np.array([0.1, 0.8]))
    assert null["pvalues"] == [1.0, 1.0]


def test_cal_access_order(work, monkeypatch):
    """SCENARIO-REPORT-9894-ISOLATION: reject CAL use until TRAIN plans exist."""
    events = []
    original_labels, original_pure = m.labels_for, m.pure_fit

    def labels(rows, ref):
        events.append(rows[0]["static_role"])
        return original_labels(rows, ref)

    def pure(*args):
        value = original_pure(*args)
        events.append("frozen")
        return value

    monkeypatch.setattr(m, "labels_for", labels)
    monkeypatch.setattr(m, "pure_fit", pure)
    m.fit(work)
    assert events == ["TRAIN450", "frozen", "CAL150"]


def artifact(work, fitted, tmp_path):
    """REQ-REPORT-9894-SEAL: create private fixtures with authentic references."""
    clock = m.clock_state()
    m.mark(clock, "fit")
    refs = m.seal(fitted, tmp_path, m.metadata("20261206", clock["phases"]), work)
    checks = [dict(name=n, passed=True) for n in m.REQUIRED]
    coverage = dict(percent_covered=100.0, missing=0, excluded=0)
    health = dict(ran=[], passed=[], failed=[], timeouts=[], wall_time_s=0.0, affects_gate=False)
    return m.build(work, fitted, refs, checks, coverage, health, "20261206", clock)


def test_seal_replay_and_rehashed_tamper(work, fitted, tmp_path, monkeypatch):
    """SCENARIO-REPORT-9894-TAMPER: re-fit comparison rejects self-rehashed lies."""
    value = artifact(work, fitted, tmp_path)
    assert value["summ_static_predictions_ready_score"] == 1
    assert value["test300_label_access_count"] == 0
    assert value["milestone"] == "2026.12.835"
    assert value["task_id"] == "exp9894-summ-prospective-energy"
    assert type(value["experiment_id"]) is int and value["experiment_id"] == 9894
    path = tmp_path / "candidate.json"
    m.publish(path, value)
    assert m.replay(path)["passed"] is True
    value["primary_first_fst_cp_cal150_summary"]["delta_primary"] = 0.001
    m.publish(path, value)
    assert m.replay(path)["passed"] is False
    path.write_text("{}")
    assert m.replay(path)["passed"] is False
    path.write_text('{"reproducibility_checksum":"bad"}')
    assert m.replay(path)["passed"] is False
    assert m.replay(tmp_path / "missing.json")["passed"] is False
    assert m.ready(fitted, [], {}) == 0
    checks = [dict(name=n, passed=True) for n in m.REQUIRED]
    cov = dict(percent_covered=100.0, missing=0, excluded=0)
    assert m.ready(fitted, checks, cov) == 1
    assert m.ready(fitted, checks + [checks[0]], cov) == 0
    assert m.ready(fitted, checks, dict(cov, missing=1)) == 0
    assert m.ready(fitted, [dict(r, passed=False) for r in checks], cov) == 0


def test_qualify_receipts(tmp_path, monkeypatch):
    """REQ-REPORT-9894-GATE: exercised gate runner retains all owned importers."""
    monkeypatch.setattr(m, "code_importers", lambda *args: ["tests/python/test_consumer.py"])
    calls = []

    def command(name, argv, raw, timeout):
        calls.append((name, argv))
        return dict(name=name, passed=True)

    monkeypatch.setattr(m, "command", command)
    cov = Mock()
    cov.analysis2.return_value = ("file", [1, 2], [], [], "")
    monkeypatch.setattr(m, "Coverage", Mock(return_value=cov))
    checks, coverage = m.qualify(tmp_path)
    assert coverage["percent_covered"] == 100.0
    assert all(c["passed"] for c in checks)
    assert "tests/python/test_consumer.py" in calls[0][1]
    assert "--rcfile=/dev/null" in calls[0][1]
    cov.analysis2.return_value = ("file", [1, 2], [], [2], "")
    assert m.qualify(tmp_path)[1]["percent_covered"] == 50.0


def test_external_checks(tmp_path, monkeypatch):
    """REQ-REPORT-9894-GATE: cold replay uses /tmp and verifier severity gates."""
    calls = []

    def command(name, argv, raw, timeout):
        calls.append(argv)
        return dict(name=name, passed=True)

    monkeypatch.setattr(m, "command", command)
    monkeypatch.setattr(
        m, "verifier_check", lambda r: dict(r, verifier_report={"reports": [{"max_severity": 0}]})
    )
    checks = m.run_checks(tmp_path / "candidate.json", tmp_path)
    assert {r["name"] for r in checks} == set(m.QA)
    assert "--chdir=/tmp" in calls[0]
    assert checks[1]["max_severity"] == 0
    monkeypatch.setattr(
        m, "verifier_check", lambda r: dict(r, verifier_report={"reports": [{"max_severity": 1}]})
    )
    assert m.run_checks(tmp_path / "candidate.json", tmp_path)[1]["passed"] is False


def test_main_and_cli(work, fitted, tmp_path, monkeypatch):
    """REQ-REPORT-9894-GATE: publish only after gate, replay and bounded health."""
    monkeypatch.setattr(m, "source", lambda root: work)
    monkeypatch.setattr(m, "fit", lambda value: fitted)
    checks = [dict(name=n, passed=True) for n in m.REQUIRED if n not in m.QA]
    cov = dict(percent_covered=100.0, missing=0, excluded=0)
    monkeypatch.setattr(m, "qualify", lambda raw: (deepcopy(checks), cov))
    monkeypatch.setattr(m, "run_checks", lambda *args: [dict(name=n, passed=True) for n in m.QA])
    health = dict(
        ran=["bounded repository"],
        passed=[],
        failed=["historical"],
        timeouts=[],
        wall_time_s=1.0,
        affects_gate=False,
    )
    monkeypatch.setattr(m, "health_run", lambda raw: health)
    output = tmp_path / "result.json"
    args = ["--output", str(output), "--raw", str(tmp_path / "raw")]
    assert m.main(args) == 0
    value = json.loads(output.read_bytes())
    assert value["health_run"] == health and value["verdict_class"] == "positive"
    phases = list(value["phase_timings_s"].values())
    assert all(a["end_s"] == b["start_s"] for a, b in zip(phases, phases[1:]))
    assert value["task_started_at"] and value["task_ended_at"]
    assert (tmp_path / "raw/task_clock.json").exists()
    monkeypatch.setattr(m, "replay", lambda path: dict(passed=True))
    assert m.main(["--verify", str(output)]) == 0
    monkeypatch.setattr(sys, "argv", [m.CLI, "--verify", str(output)])
    with pytest.raises(SystemExit) as code:
        runpy.run_path(str(m.ROOT / m.CLI), run_name="__main__")
    assert code.value.code == 0
    with pytest.raises(SystemExit):
        m.main(["--date", "20261205"])
    monkeypatch.setattr(m, "run_checks", lambda *args: [dict(name=n, passed=False) for n in m.QA])
    assert m.main(args) == 1
    stop = Mock()
    stop.wait.side_effect = [False, True]
    m.heartbeat(stop)
