"""REQ-REPORT-9838: leakage guards, exact fitting, stopping rules and publication."""

from copy import deepcopy
import json
from pathlib import Path
import runpy
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest
from scipy.special import expit

from carnot.reporting import fever_prospective_energy_9838 as m


@pytest.fixture(scope="module")
def work():
    """REQ-REPORT-9838-AUTH: real public seals are read without evaluator access."""
    return m.source(m.ROOT)


@pytest.fixture(scope="module")
def fitted(work):
    """REQ-REPORT-9838-FIT: exercise actual optimization and both lanes."""
    return m.fit(work)


def test_source_and_label_isolation(work, monkeypatch, tmp_path):
    """REQ-REPORT-9838-AUTH: no TEST scalar or evaluator bytes may be accessed."""
    assert len(work["rows"]) == 900 and "labels" not in work
    opened = []
    original = Path.open

    def guarded(path, *args, **kwargs):
        assert "label" not in str(path.resolve()).lower()
        opened.append(str(path))
        return original(path, *args, **kwargs)

    monkeypatch.setattr(Path, "open", guarded)
    assert m.source(m.ROOT)["source_references"] == work["source_references"]
    assert opened
    assert m.labels_for(work["rows"][:450]).tolist() == [0, 1] * 225
    for rows in [work["rows"][600:], work["rows"][449:451]]:
        with pytest.raises(ValueError):
            m.labels_for(rows)
    monkeypatch.setattr(Path, "open", original)
    vault = tmp_path / "evaluator_labels.json"
    vault.write_text("{}")
    alias = tmp_path / "alias.json"
    alias.symlink_to(vault)
    for path in [vault, alias]:
        with pytest.raises(ValueError, match="forbidden"):
            m.read(dict(path=str(path), sha256="bad"))
    reference = dict(path=str(tmp_path / "public.json"), sha256="bad")
    Path(reference["path"]).write_text("{}")
    with pytest.raises(ValueError):
        m.read(reference)


def test_population_and_source_tamper(work, monkeypatch):
    """SCENARIO-REPORT-9838-AUTH: reject identity, schema and protocol drift."""
    m.population(work["rows"])
    with pytest.raises(ValueError):
        m.population(work["rows"][:-1])
    original = m.read
    for target in ["authority", "admission", "protocol", "roster", "features"]:
        path = work["source_references"][target]["path"]

        def changed(reference):
            value = deepcopy(original(reference))
            if reference["path"] == path:
                if target == "authority":
                    value["fever_cohort_authority_ready_score"] = 0
                elif target == "admission":
                    value["label_access_count"] = 1
                elif target == "protocol":
                    value["fit"]["maxiter"] = 1
                elif target == "roster":
                    value["rows"][0]["item_id"] = "fever/gold:wrong"
                else:
                    value["splits"]["CAL150"][0]["features"][m.PRIMARY][0] = float("nan")
            return value

        monkeypatch.setattr(m, "read", changed)
        with pytest.raises(ValueError):
            m.source(m.ROOT)
    monkeypatch.setattr(m, "read", original)


def test_exact_objective_and_train(work, monkeypatch):
    """REQ-REPORT-9838-FIT: all heads retain the explicit preregistered loss."""
    rows = work["rows"][:450]
    y = m.labels_for(rows)
    phi = np.column_stack([np.ones(450), np.arange(450) / 450])
    theta = np.array([0.3, -0.8])
    loss, grad = m.objective(theta, phi, y)
    assert loss == pytest.approx(
        np.mean(np.logaddexp(0, phi @ theta) - y * (phi @ theta)) + 0.005 * theta[1] ** 2
    )
    for j in range(2):
        delta = np.eye(2)[j] * 1e-6
        numerical = (
            m.objective(theta + delta, phi, y)[0] - m.objective(theta - delta, phi, y)[0]
        ) / 2e-6
        assert grad[j] == pytest.approx(numerical, abs=1e-8)
    with pytest.raises(ValueError):
        m.train(m.PRIMARY, work["rows"][450:600], y[:150], {})
    monkeypatch.setattr(m, "minimize", lambda *a, **k: SimpleNamespace(success=False))
    with pytest.raises(ValueError, match="nonconvergence"):
        m.train(m.PRIMARY, rows, y, {})


def test_pure_has_no_cal_access(work, fitted, monkeypatch):
    """REQ-REPORT-9838-PURE: selection receives TRAIN rows and TRAIN labels only."""
    original = m.train
    calls = []

    def guarded(arm, rows, y, primary):
        assert len(rows) in (360, 450)
        assert {r["static_role"] for r in rows} == {"TRAIN450"}
        assert all(r["selection_order"] < 450 for r in rows)
        calls.append((arm, len(rows)))
        return original(arm, rows, y, primary)

    monkeypatch.setattr(m, "train", guarded)
    heads, temperatures = m.pure_fit(work["rows"][:450], m.labels_for(work["rows"][:450]))
    assert len(calls) == 24
    assert temperatures == fitted["pure_cal150_oof_temperatures"]
    assert all(h["calibration"]["cal150_touched_before_cert"] is False for h in heads.values())
    folds = temperatures[m.PRIMARY]["folds"]
    assert sorted(i for f in folds for i in f["validation_indices"]) == list(range(450))
    assert all(len(set(f["train_indices"]) & set(f["validation_indices"])) == 0 for f in folds)
    with pytest.raises(ValueError):
        m.pure_fit(work["rows"][450:600], np.zeros(150))
    assert fitted["access_audit"][1]["phase"] == "pure_heads_and_temperatures_frozen"
    assert fitted["access_audit"][2]["phase"] == "cal150_certification"
    assert fitted["test300_label_access_count"] == 0


def test_fst_stops_and_bonferroni_cliff():
    """REQ-REPORT-9838-CERT: factor one is valid only up to the first failure."""
    assert m.qa.cp_upper(0, 69, 0.05) < 0.1 < m.qa.cp_upper(0, 69, 0.05 / 101)
    p = np.r_[np.full(69, 0.005), np.full(81, 0.02)]
    y = np.r_[np.zeros(69), np.ones(81)]
    result = m.fst_cp(p, y)
    target = result["targets"]["0.1"]
    assert target["threshold"] == 0.01 and len(target["tested"]) == 2
    assert target["stopped_at"] == 0.02 and result["multiplicity_factor"] == 1
    assert m.fst_cp(np.ones(150), y)["targets"]["0.4"]["threshold"] is None
    all_pass = m.fst_cp(np.zeros(150), np.zeros(150))["targets"]["0.1"]
    assert all_pass["threshold"] == 0.50 and all_pass["stopped_at"] is None
    with pytest.raises(ValueError):
        m.fst_cp(np.array([np.nan]), np.zeros(1))


def test_lanes_predictions_and_diagnostics(work, fitted):
    """REQ-REPORT-9838-SEAL: all 900 feature-only items carry both frozen lanes."""
    assert len(fitted["predictions"]) == 900
    assert set(fitted["heads"]["heads"]) == set(m.ARMS)
    assert set(fitted["heads"]["pure_heads"]) == set(m.CORE)
    for arm, (domain, source_arm) in m.TRANSFERS.items():
        assert fitted["heads"]["heads"][arm] == work["frozen_heads"][domain][source_arm]
    for row in fitted["predictions"]:
        assert set(row["arms"]) == set(m.ARMS)
        assert set(row["pure_arms"]) == set(m.CORE)
        for value in [*row["arms"].values(), *row["pure_arms"].values()]:
            assert 0 <= value["probability"] <= 1
            assert value["decision"] in {"accept", "reject", "abstain"}
    for policy in fitted["heads"]["lane_a_policies"].values():
        assert policy["descriptive_only"] and not policy["target_certificate_claimed"]
        assert "pac_betting_cal150" in policy and "score_evalue_cal150" in policy
    tail = fitted["tail_crc_diagnostics_2611_31065"]
    assert tail["diagnostic_item_count"] == 600 and not tail["target_certificate_claimed"]
    assert fitted["tecp_diagnostic_2509_00461"]["calibration_count"] == 150
    assert m.metadata("20261205", {})["inference_substrate"] == "no_model_load_v831_fever_static"


def test_seal_build_and_replay(work, fitted, tmp_path, monkeypatch):
    """SCENARIO-REPORT-9838-SEAL: authenticate refits and reject rehashed drift."""
    refs = m.seal(fitted, tmp_path, m.metadata("20261205", {}), work)
    coverage = dict(percent_covered=100.0, excluded=0, missing=0)
    checks = [dict(name=n, passed=True) for n in m.REQUIRED]
    health = dict(ran=[], passed=[], failed=[], timeouts=[], wall_time_s=0.0, affects_gate=False)
    artifact = m.build(work, fitted, refs, checks, coverage, health, "20261205", 1.0, {})
    assert artifact["fever_static_predictions_ready_score"] == 1
    assert m.ready(fitted, [], coverage) == 0
    assert m.ready(fitted, checks, dict(coverage, missing=1)) == 0
    assert (
        m.build(work, fitted, refs, [], coverage, health, "20261205", 1.0, {})["verdict_class"]
        == "disqualified"
    )
    candidate = tmp_path / "candidate.json"
    m.publish(candidate, artifact)
    monkeypatch.setattr(m, "fit", lambda w: fitted)
    assert m.replay(candidate)["passed"]
    value = json.loads(candidate.read_text())
    value["cal150_touched_before_pure_cert"] = True
    m.publish(candidate, {k: v for k, v in value.items() if k != "reproducibility_checksum"})
    assert not m.replay(candidate)["passed"]
    candidate.write_text("{}")
    assert not m.replay(candidate)["passed"]


def test_gates_and_health(tmp_path, monkeypatch):
    """REQ-REPORT-9838-GATES: execute current commands and expose health failure."""
    commands = []

    def fake_command(name, argv, raw, timeout):
        commands.append((name, argv))
        stdout, stderr = tmp_path / "stdout", tmp_path / "stderr"
        stdout.write_text("FAILED historical\n")
        stderr.write_text("ERROR collection\n")
        return dict(
            name=name,
            passed=name != "repository_python",
            timed_out=name == "repository_python",
            wall_time_s=1.0,
            stdout_reference=m.base.ref(stdout),
            stderr_reference=m.base.ref(stderr),
        )

    monkeypatch.setattr(m, "command", fake_command)
    monkeypatch.setattr(m, "code_importers", lambda *a: ["tests/python/test_existing_consumer.py"])
    tracer = Mock()
    tracer.analysis2.return_value = ("file", [1, 2], [], [], "")
    monkeypatch.setattr(m, "Coverage", lambda **kw: tracer)
    checks, coverage = m.qualify(tmp_path)
    assert coverage["percent_covered"] == 100 and coverage["excluded"] == 0
    assert all(c["passed"] for c in checks)
    assert "tests/python/test_existing_consumer.py" in commands[0][1]
    assert next(c for c in checks if c["name"] == "ast_importer_check")["importers"]
    health = m.health_run(tmp_path)
    assert health["failed"] == health["timeouts"] == ["repository_python"]
    assert not health["affects_gate"] and len(health["failure_details"]) == 2
    monkeypatch.setattr(
        m, "command", lambda name, *a: dict(fake_command(name, *a), passed=True, timed_out=False)
    )
    assert m.health_run(tmp_path)["passed"] == ["repository_python"]
    tracer.analysis2.return_value = ("file", [], [], [], "")
    assert m.qualify(tmp_path)[1]["percent_covered"] == 0


def test_main_and_cli(work, fitted, tmp_path, monkeypatch):
    """REQ-REPORT-9838-GATES: exercise the runner, replay mode and CLI entry."""
    coverage = dict(percent_covered=100.0, excluded=0, missing=0)
    checks = [dict(name=n, passed=True) for n in m.REQUIRED if n not in m.QA]
    monkeypatch.setattr(m, "source", lambda root: work)
    monkeypatch.setattr(m, "fit", lambda w: fitted)
    monkeypatch.setattr(m, "qualify", lambda p: (deepcopy(checks), coverage))
    monkeypatch.setattr(
        m,
        "health_run",
        lambda p: dict(
            ran=[], passed=[], failed=[], timeouts=[], wall_time_s=0.0, affects_gate=False
        ),
    )
    monkeypatch.setattr(
        m, "run_checks", lambda candidate, raw: [dict(name=n, passed=True) for n in m.QA]
    )
    output = tmp_path / "artifact.json"
    assert m.main(["--output", str(output), "--raw", str(tmp_path / "raw")]) == 0
    assert json.loads(output.read_text())["verdict_class"] == "positive"
    monkeypatch.setattr(m, "replay", lambda p: dict(passed=True))
    assert m.main(["--verify", str(output)]) == 0
    with pytest.raises(SystemExit):
        m.main(["--date", "wrong"])
    monkeypatch.setattr(m, "main", lambda argv=None: 0)
    runpy.run_path(str(m.ROOT / m.CLI), run_name="cli_import")
    with pytest.raises(SystemExit) as stopped:
        runpy.run_path(str(m.ROOT / m.CLI), run_name="__main__")
    assert stopped.value.code == 0


def test_external_checks(tmp_path, monkeypatch):
    """REQ-REPORT-9838-GATES: cold replay runs from outside the checkout."""
    calls = []

    def command(name, argv, raw, timeout):
        calls.append((name, argv))
        return dict(name=name, passed=True)

    monkeypatch.setattr(m, "command", command)
    monkeypatch.setattr(m, "verifier_check", lambda receipt: receipt)
    checks = m.run_checks(tmp_path / "candidate.json", tmp_path)
    assert [r["name"] for r in checks] == m.QA
    assert calls[0][1][:3] == ["env", "--chdir=/tmp", str(m.ROOT / ".venv/bin/python")]
