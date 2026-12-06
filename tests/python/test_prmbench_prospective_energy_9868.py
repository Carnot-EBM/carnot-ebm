"""REQ-REPORT-9868: prospective isolation, real fits and fail-closed publication."""

from copy import deepcopy
import itertools
import json
from pathlib import Path
import runpy
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest
from scipy.special import expit

from carnot.reporting import prmbench_prospective_energy_9868 as m


@pytest.fixture(scope="module")
def work():
    """REQ-REPORT-9868-AUTH: real public operands exercise custody checks."""
    return m.source(m.ROOT)


@pytest.fixture(scope="module")
def fitted(work):
    """REQ-REPORT-9868-FIT: run real optimization on the admitted features."""
    return m.fit(work)


def test_authentication_and_forbidden_access(work, monkeypatch, tmp_path):
    """REQ-REPORT-9868-AUTH: vaults, aliases and TEST target requests fail early."""
    original = Path.open
    opened = []

    def guarded(path, *args, **kwargs):
        assert "label" not in str(path.resolve()).lower()
        opened.append(str(path))
        return original(path, *args, **kwargs)

    monkeypatch.setattr(Path, "open", guarded)
    assert m.source(m.ROOT) == work
    assert opened and "labels" not in work
    assert m.labels_for(work["rows"][:300]).tolist() == [0, 1] * 150
    for rows in [[], work["rows"][400:], work["rows"][299:301]]:
        with pytest.raises(ValueError, match="forbidden"):
            m.labels_for(rows)
    monkeypatch.setattr(Path, "open", original)
    vault = tmp_path / "evaluator_labels.json"
    vault.write_text("{}")
    alias = tmp_path / "alias.json"
    alias.symlink_to(vault)
    for path in [vault, alias]:
        with pytest.raises(ValueError, match="forbidden"):
            m.read(dict(path=str(path), sha256="bad"))
    public = tmp_path / "public.json"
    public.write_text("{}")
    with pytest.raises(ValueError):
        m.read(dict(path=str(public), sha256="bad"))
    with pytest.raises(ValueError):
        m.population(work["rows"][:-1])


@pytest.mark.parametrize("target", ["protocol", "roster", "features", "contract"])
def test_authenticated_content_drift(work, monkeypatch, target):
    """SCENARIO-REPORT-9868-AUTH: structural drift fails even with a decoder attack."""
    original = m.read
    path = work["source_references"][target]["path"]

    def changed(reference):
        value = deepcopy(original(reference))
        if reference["path"] == path:
            if target == "protocol":
                value["fit"]["maxiter"] = 1
            elif target == "roster":
                value["rows"][0]["question_sha256"] = value["rows"][1]["question_sha256"]
            elif target == "features":
                value["splits"]["CAL100"][0]["features"][m.PRIMARY][0] = float("nan")
            else:
                value["retained_exp9838_reference"]["sha256"] = "bad"
        return value

    monkeypatch.setattr(m, "read", changed)
    with pytest.raises(ValueError):
        m.source(m.ROOT)


def test_training_objective_and_negative_paths(work, fitted, monkeypatch):
    """REQ-REPORT-9868-FIT: ridge fits use real TRAIN data, length and donor controls."""
    rows = work["rows"][:300]
    y = m.labels_for(rows)
    theta, phi = np.array([0.3, -0.8]), np.column_stack([np.ones(300), np.arange(300) / 300])
    loss, gradient = m.objective(theta, phi, y)
    assert loss == pytest.approx(
        np.mean(np.logaddexp(0, phi @ theta) - y * (phi @ theta)) + 0.005 * 0.8**2
    )
    for j in range(2):
        delta = np.eye(2)[j] * 1e-6
        assert gradient[j] == pytest.approx(
            (m.objective(theta + delta, phi, y)[0] - m.objective(theta - delta, phi, y)[0]) / 2e-6,
            abs=1e-8,
        )
    heads = fitted["heads"]["heads"]
    assert len(heads["length_only"]["weights"]) == 1
    assert len(heads["combined_rich"]["weights"]) == 29
    assert fitted["heads"]["donor_changed_label_count"] > 0
    for arm, (domain, source_arm) in m.TRANSFERS.items():
        assert heads[arm] == work["frozen_heads"][domain][source_arm]
    assert "2506.14167" in str(heads["kan_tsl_energy"]["citations"])
    with pytest.raises(ValueError):
        m.train(m.PRIMARY, work["rows"][300:400], y[:100], {})
    monkeypatch.setattr(m, "minimize", lambda *a, **kw: SimpleNamespace(success=False))
    with pytest.raises(ValueError, match="nonconvergence"):
        m.train(m.PRIMARY, rows, y, {})


def test_pure_folds_and_no_cal_selection(work, fitted, monkeypatch):
    """REQ-REPORT-9868-PURE: fold transforms and quantiles see only TRAIN."""
    original = m.train
    calls = []

    def guarded(arm, rows, y, primary):
        assert len(rows) in (240, 300)
        assert {r["static_role"] for r in rows} == {"TRAIN300"}
        assert all(r["selection_order"] < 300 for r in rows)
        calls.append((arm, len(rows)))
        return original(arm, rows, y, primary)

    monkeypatch.setattr(m, "train", guarded)
    heads, choices = m.pure_fit(
        work["rows"][:300], m.labels_for(work["rows"][:300]), work["frozen_heads"]
    )
    assert choices == fitted["pure_cal100_oof_temperatures"]
    assert len(calls) == 8 * 6 and len(heads) == 13
    for arm, choice in choices.items():
        folds = choice["folds"]
        assert sorted(i for f in folds for i in f["validation_indices"]) == list(range(300))
        assert all(
            len(f["train_indices"]) == 240
            and not set(f["train_indices"]) & set(f["validation_indices"])
            for f in folds
        )
        for f in folds:
            assert all((i // 2) % 5 == f["fold"] for i in f["validation_indices"])
        expected = np.unique(
            np.quantile(
                expit(np.asarray(choice["oof_raw_logits"]) / choice["temperature"]), m.QUANTILES
            )
        )
        assert choice["threshold_sequence"] == expected.tolist()
        assert heads[arm]["calibration"]["cal100_touched_before_cert"] is False
    with pytest.raises(ValueError):
        m.pure_fit(work["rows"][300:400], np.zeros(100), {})
    assert fitted["access_audit"][1]["phase"] == "pure_heads_temperatures_and_sequences_frozen"
    assert fitted["access_audit"][2]["phase"] == "cal100_certification"


def test_fst_sequence_stops_without_cal_repair():
    """REQ-REPORT-9868-CERT: empty support and a failed cut terminate the sequence."""
    p = np.r_[np.full(69, 0.05), np.full(31, 0.2)]
    y = np.r_[np.zeros(69), np.ones(31)]
    result = m.fst_cp(p, y, [0.05, 0.2, 0.9])
    target = result["targets"]["0.1"]
    assert target["threshold"] == 0.05 and target["stopped_at"] == 0.2
    assert len(target["tested"]) == 2 and result["multiplicity_factor"] == 1
    empty = m.fst_cp(p, y, [0.01, 0.05])
    assert empty["targets"]["0.4"]["accepted_count"] == 0
    assert len(empty["targets"]["0.4"]["tested"]) == 1
    assert not empty["nonempty_cal_support_guaranteed"]
    all_pass = m.fst_cp(np.zeros(100), np.zeros(100), [0.1, 0.2])
    assert all_pass["targets"]["0.1"]["stopped_at"] is None
    assert m.fst_cp(p, y, [0.05], 0.05 / 39)["delta"] == 0.05 / 39
    for a, b, cuts in [(np.array([np.nan]), np.zeros(1), [0.1]), (p, y, []), (p, y, [0.2, 0.1])]:
        with pytest.raises(ValueError):
            m.fst_cp(a, b, cuts)


def test_eclosure_augmented_budgets_and_exchangeable_orbits():
    """REQ-REPORT-9868-CERT: exhaustive small laws independently check expected risk."""
    domain = [(0.1, 0), (0.1, 1), (0.8, 0), (0.8, 1)]
    cuts = [0.1, 0.8]
    for indices in itertools.combinations_with_replacement(range(4), 4):
        state = [domain[i] for i in indices]
        risk = {str(a): 0.0 for a in m.ALPHAS}
        for i, (score, label) in enumerate(state):
            cal = state[:i] + state[i + 1 :]
            result = m.eclosure(np.array([p for p, _ in cal]), np.array([y for _, y in cal]), cuts)
            for alpha in m.ALPHAS:
                row = result["targets"][str(alpha)]
                assert row["threshold"] >= row["baseline_threshold"]
                risk[str(alpha)] += label * (score <= row["threshold"]) / 4
                for hypothetical in row["states"]:
                    assert hypothetical["slack"] >= -1e-12
                    assert (
                        hypothetical["recertified_evalue"]
                        >= hypothetical["baseline_evalue"] - 1e-12
                    )
                    assert hypothetical["total_loss"] + 4 * hypothetical[
                        "allowance"
                    ] == pytest.approx(4 * alpha)
        assert all(risk[str(a)] <= a + 1e-12 for a in m.ALPHAS)


def test_calibration_and_prediction_lanes(work, fitted):
    """REQ-REPORT-9868-CERT: all 600 items carry 13 outcome-free decisions per lane."""
    assert len(fitted["predictions"]) == 600
    assert fitted["test200_label_access_count"] == 0
    for row in fitted["predictions"]:
        assert set(row["arms"]) == set(row["pure_arms"]) == set(m.ARMS)
        assert "label" not in row
        for value in [*row["arms"].values(), *row["pure_arms"].values()]:
            assert 0 <= value["probability"] <= 1
            assert value["decision"] in {"accept", "reject", "abstain"}
    for policy in fitted["heads"]["lane_a_policies"].values():
        assert policy["descriptive_only"] and not policy["target_certificate_claimed"]
    policy = m.certify(np.zeros(100), np.zeros(100))
    assert policy["safer_clopper_pearson_cal100"]["targets"]["0.1"]["accepted_count"] == 100
    score = policy["score_evalue_cal100"]["targets"]["0.1"]
    assert all(score["deploy"]) and all(e == 101.0 for e in score["evalues"])
    with pytest.raises(ValueError):
        m.certify(np.zeros(99), np.zeros(99))
    head = deepcopy(fitted["heads"]["heads"][m.PRIMARY])
    head["bias"] = float("nan")
    with pytest.raises(ValueError, match="nonfinite"):
        m.prediction(head, work["rows"][:1], policy)


def test_seal_build_and_rehashed_tampering(work, fitted, tmp_path, monkeypatch):
    """REQ-REPORT-9868-SEAL: cold reduction rejects rehashed scientific changes."""
    refs = m.seal(fitted, tmp_path, m.metadata("20261206", {}), work)
    cov = dict(percent_covered=100.0, excluded=0, missing=0)
    checks = [dict(name=n, passed=True) for n in m.REQUIRED]
    health = dict(
        ran=["historical"],
        passed=[],
        failed=["historical"],
        timeouts=[],
        wall_time_s=1.0,
        affects_gate=False,
    )
    artifact = m.build(work, fitted, refs, checks, cov, health, "20261206", 1.0, {})
    assert artifact["prmbench_static_predictions_ready_score"] == 1
    assert artifact["verdict_class"] == "positive" and artifact["arm_count"] == 13
    assert len(m.read(refs["test_prediction_reference"])["rows"]) == 200
    assert m.ready(fitted, [], cov) == 0
    assert m.ready(fitted, checks, dict(cov, missing=1)) == 0
    assert (
        m.build(work, fitted, refs, [], cov, health, "20261206", 1.0, {})["verdict_class"]
        == "disqualified"
    )
    candidate = tmp_path / "candidate.json"
    m.publish(candidate, artifact)
    monkeypatch.setattr(m, "fit", lambda w: fitted)
    assert m.replay(candidate)["passed"]
    for key, new in [("test200_label_access_count", 1), ("rows", [])]:
        m.publish(candidate, dict(artifact, **{key: new}))
        assert not m.replay(candidate)["passed"]
    m.publish(candidate, artifact)
    full = m.read(refs["full_prediction_reference"])
    full["rows"][0]["arms"][m.PRIMARY]["probability"] = 0.999
    changed_ref = m.write(Path(refs["full_prediction_reference"]["path"]), full)
    m.publish(candidate, dict(artifact, full_prediction_reference=changed_ref))
    assert not m.replay(candidate)["passed"]
    candidate.write_text("{}")
    assert not m.replay(candidate)["passed"]


def test_owned_gates_and_bounded_health(tmp_path, monkeypatch):
    """REQ-REPORT-9868-GATES: record actual commands, consumers and historical failures."""
    calls = []

    def fake_command(name, argv, raw, timeout):
        calls.append((name, argv, timeout))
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
    assert "tests/python/test_existing_consumer.py" in calls[0][1]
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
    monkeypatch.setattr(m, "verifier_check", lambda receipt: receipt)
    assert [r["name"] for r in m.run_checks(tmp_path / "candidate.json", tmp_path)] == m.QA
    assert next(argv for name, argv, _ in calls if name == "cold_replay")[:2] == [
        "env",
        "--chdir=/tmp",
    ]


def test_main_and_entrypoint(work, fitted, tmp_path, monkeypatch):
    """REQ-REPORT-9868-GATES: execute publication paths without recursive subprocesses."""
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
    assert json.loads(output.read_bytes())["verdict_class"] == "positive"
    monkeypatch.setattr(m, "replay", lambda p: dict(passed=True))
    assert m.main(["--verify", str(output)]) == 0
    with pytest.raises(SystemExit):
        m.main(["--date", "wrong"])
    monkeypatch.setattr(m, "main", lambda argv=None: 0)
    runpy.run_path(str(m.ROOT / m.CLI), run_name="cli_import")
    with pytest.raises(SystemExit) as stopped:
        runpy.run_path(str(m.ROOT / m.CLI), run_name="__main__")
    assert stopped.value.code == 0
