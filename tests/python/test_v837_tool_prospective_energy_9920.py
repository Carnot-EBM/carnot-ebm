"""REQ-REPORT-9920: prospective fits, annotation isolation and complete owned gates."""

from copy import deepcopy
import json
from pathlib import Path
import runpy
import sys
from unittest.mock import Mock

import numpy as np
import pytest

from carnot.reporting import tool_prospective_energy_9920 as m


@pytest.fixture(scope="module")
def work():
    """REQ-REPORT-9920-AUTH: real sealed operands supply meaningful fits."""
    return m.source(m.ROOT)


@pytest.fixture(scope="module")
def fitted(work):
    """REQ-REPORT-9920-FIT: exercise every real item/token arm and CAL lane."""
    return m.fit(work)


def test_identity_before_publication(work):
    """REQ-REPORT-9920-SEAL: exact milestone and task identity must precede publication."""
    artifact = m.metadata("20261207", {})
    assert artifact["milestone"] == "2026.12.837"
    assert artifact["task_id"] == "exp9920-tool-prospective-energy"
    assert type(artifact["experiment_id"]) is int
    assert artifact["experiment_id"] == 9920
    assert len(m.ARMS) == 17 and len(work["frozen_heads"]) == 8
    assert artifact["target_model"]["inference_invoked"] is False


def test_population_and_forbidden_annotations(work):
    """REQ-REPORT-9920-ISOLATION: TEST requests fail before any vault opening."""
    for rows in [[], work["rows"][600:], work["rows"][359:361]]:
        with pytest.raises(ValueError, match="forbidden"):
            m.authorized_annotations(rows, work["vault"])
    with pytest.raises(ValueError, match="population"):
        m.population(work["rows"][:-1])
    for rows in [work["rows"][360:600], []]:
        with pytest.raises(ValueError, match="train"):
            m.pure_fit(rows, np.zeros(len(rows)), {})


def test_oof_and_frozen_parameters(work, fitted):
    """REQ-REPORT-9920-FIT: target folds do not alter retained transfer parameters."""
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
    assert all(len(r["arms"]) == 17 for r in fitted["predictions"])
    assert all(set(r["arms"]) == set(m.TOKEN_FEATURES) for r in fitted["token_predictions"])
    assert '"label":' not in json.dumps(fitted["token_predictions"])


def test_certification_lanes(fitted):
    """REQ-REPORT-9920-CERT: exact support, strata and faithful null families."""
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
        assert null["pooled_window_bh"]["family_size"] > 300
        assert len(null["within_document"]) == 900
    assert m.tail_p([1.0, 2.0], [2.0, 3.0, 0.0]) == [2 / 3, 1 / 3, 1.0]
    for p, y in [(np.zeros(239), np.zeros(239)), (np.full(240, np.nan), np.zeros(240))]:
        with pytest.raises(ValueError):
            m.fst_cp(p, y, cuts)


def test_utf8_overlap():
    """REQ-REPORT-9920-FIT: character spans become byte-overlap token labels."""
    row = dict(answer="aéz")
    trace = dict(answer_byte_offsets=[[0, 1], [1, 3], [3, 4]])
    assert m.token_labels(row, trace, [dict(start=1, end=2)]).tolist() == [0, 1, 0]
    assert m.token_labels(row, trace, []).tolist() == [0, 0, 0]
    with pytest.raises(ValueError):
        m.token_labels(row, trace, [dict(start=0, end=9)])


@pytest.mark.parametrize("target", ["protocol", "static", "traces", "contract"])
def test_source_tamper(work, monkeypatch, target):
    """SCENARIO-REPORT-9920-TAMPER: authenticated structural drift is rejected."""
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
    """REQ-REPORT-9920-SEAL: full replay defeats rehashed aggregate tampering."""
    clock = m.reference.clock_state()
    m.reference.mark(clock, "fit")
    refs = m.seal(fitted, tmp_path, m.metadata("20261207", {}), work)
    checks = [dict(name=n, passed=True) for n in m.REQUIRED]
    coverage = dict(percent_covered=100.0, missing=0, excluded=0)
    health = dict(ran=[], passed=[], failed=["historical"], timeouts=[], affects_gate=False)
    value = m.build(work, fitted, refs, checks, coverage, health, "20261207", clock)
    assert value["tool_static_predictions_ready_score"] == 1
    assert value["health_run"]["failed"] == ["historical"]
    assert m.ready(fitted, checks[:-1], coverage) == 0
    assert m.ready(fitted, checks + checks[:1], coverage) == 0
    assert m.ready(fitted, checks, dict(coverage, missing=1)) == 0
    candidate = tmp_path / "candidate.json"
    m.publish(candidate, value)
    assert m.replay(candidate)["passed"]
    value["arm_count"] = 16
    m.publish(candidate, value)
    assert not m.replay(candidate)["passed"]
    candidate.write_text("{}")
    assert not m.replay(candidate)["passed"]
    with pytest.raises(ValueError):
        m.train("bad", work["rows"][:3], np.zeros(3), {})


def test_owned_gate_driver(tmp_path, monkeypatch):
    """REQ-REPORT-9920-GATES: all named checks and zero-exclusion statements gate."""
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
    """SCENARIO-REPORT-9920-CLI: private output follows gates then bounded health."""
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
    assert artifact["tool_static_predictions_ready_score"] == 1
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


def test_temporal_symmetry_and_admission(work):
    """REQ-REPORT-9920-TOKEN: authenticated centered features match direct reductions."""
    assert [len(v) for v in m.TOKEN_FEATURES.values()] == [6, 6, 12, 2]
    for trace in work["traces"][:3]:
        for raw in ["delta_E_tok_ctx_t", "nll_cond_t", "entropy_cond_t"]:
            x = np.asarray(trace[raw])
            means = [float(x[max(0, i - 2) : i + 3].mean()) for i in range(len(x))]
            np.testing.assert_allclose(trace["local_w5_mean_" + raw], means)
    rows = deepcopy(work["rows"])
    rows[1]["instance_id"] = rows[0]["instance_id"]
    with pytest.raises(ValueError, match="population"):
        m.population(rows)


def test_window_resolution_and_document_families(fitted):
    """REQ-REPORT-9920-CERT: use pooled windows and W_doc, retain max-null diagnostic."""
    assert m.ebh([1000.0, 1.0], 0.05)["accepted"] == [True, False]
    assert m.ebh([1.0, 1.0], 0.05)["accepted"] == [False, False]
    for bad in [[], [-1.0], [float("nan")]]:
        with pytest.raises(ValueError):
            m.ebh(bad, 0.05)
    for arm, policy in fitted["token_policies"].items():
        assert policy["minimum_pooled_window_pvalue"] < 1 / 121
        assert policy["minimum_context_pvalue"] == 1 / 121
        assert not policy["exchangeability_established"]
        assert policy["p_to_e_power"] == 0.5
        for pred, family in zip(
            fitted["token_predictions"], policy["within_document"], strict=True
        ):
            windows = pred["arms"][arm]["windows"]
            assert family["item_id"] == pred["item_id"]
            assert family["bh"]["family_size"] == family["ebh"]["family_size"] == len(windows)
            assert all(0 < w["pooled_pvalue"] <= 1 for w in windows)


def test_dscp_and_full_seal(work, fitted, tmp_path):
    """REQ-REPORT-9920-SEAL: one full prediction seal includes all four token arms."""
    refs = m.seal(fitted, tmp_path, m.metadata("20261207", {}), work)
    full = m.read(refs["full_prediction_reference"])
    assert len(full["rows"]) == len(full["token_rows"]) == 900
    for arm in m.ARMS:
        policy = fitted["policies"][arm]["dscp"]
        assert policy["diagnostic_only"] and not policy["target_certificate_claimed"]
        assert len(policy["prediction_sets"]) == 900
        assert len(policy["effective_calibration_sizes"]) == 900
        assert policy["covariate_transform_fit_role"] == "TRAIN360"
    assert all(len(r["arms"]) == 4 for r in full["token_rows"])


def test_freeze_precedes_cal_annotations(work, monkeypatch):
    """REQ-REPORT-9920-FIT: CAL access follows item/token freeze and frozen predictions."""
    original, events = m.authorized_annotations, []
    item_fit, token_fit = m.pure_fit, m.token_fit

    def read_annotations(rows, vault):
        events.append(rows[0]["static_role"])
        if rows[0]["static_role"] == "CAL240":
            assert events[-3:] == ["item_frozen", "token_frozen", "CAL240"]
        return original(rows, vault)

    def items(*args):
        result = item_fit(*args)
        events.append("item_frozen")
        return result

    def tokens(*args):
        result = token_fit(*args)
        events.append("token_frozen")
        return result

    monkeypatch.setattr(m, "authorized_annotations", read_annotations)
    monkeypatch.setattr(m, "pure_fit", items)
    monkeypatch.setattr(m, "token_fit", tokens)
    assert len(m.fit(work)["predictions"]) == 900
