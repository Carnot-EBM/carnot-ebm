"""REQ-V848-AI2SCIENCE-STATIC-1: test ARC fitting and closed TEST custody."""

from copy import deepcopy
import json
from pathlib import Path
import runpy
import sys
from unittest.mock import Mock

import numpy as np
import pytest

from carnot.reporting import ai2science_prospective_energy_10069 as m
from carnot.reporting.ai2science_admission_10068 import clock_state, verifier_check
from carnot.reporting.current_work_receipt import canonical_hash
from carnot.reporting.dialogue_prospective_energy_9812 import publish


@pytest.fixture(scope="module")
def work():
    """REQ-V848-AI2SCIENCE-STATIC-1: use real authenticated inputs."""
    return m.source(m.ROOT)


@pytest.fixture(scope="module")
def fitted(work):
    """REQ-V848-AI2SCIENCE-STATIC-2: fit the real ten-head stack."""
    return m.fit(work, clock_state())


def test_identity_and_fit(work, fitted):
    """REQ-V848-AI2SCIENCE-STATIC-6: assert identities and all transfer bindings."""
    a = m.envelope(work, clock_state())
    assert a["milestone"] == "2026.12.848"
    assert a["task_id"] == "exp10069-ai2science-prospective-energy"
    assert a["experiment_id"] == 10069 and type(a["experiment_id"]) is int
    assert a["random_seed"] == 10069 and type(a["random_seed"]) is int
    assert a["MODEL_SPECS"] == [] and a["verifier_is_oracle"] is False
    assert a["inference_substrate_class"] == "no_model_load"
    assert len(m.TRAINED) == 10 and len(m.TRANSFERS) == 16
    assert len(work["frozen_heads"]) == 15
    assert len(fitted["heads"]) == 26 and len(fitted["predictions"]) == 900
    assert len(fitted["audit"][0]["label_item_ids"]) == 360
    assert len(fitted["audit"][2]["label_item_ids"]) == 240
    assert fitted["audit"][1]["cal240_accessed"] is False
    for arm, (domain, name) in m.TRANSFERS.items():
        assert fitted["heads"][arm] == work["frozen_heads"][domain][name]
    for arm in m.TRAINED:
        assert fitted["heads"][arm]["fit_role"] == "TRAIN360"
        assert fitted["heads"][arm]["training_support"] == 360
    assert fitted["heads"]["cgm_semantic_energy"]["feature_groups"] == ["symmetric_cgm_energy"]
    assert fitted["heads"]["cgm_prob_control"]["feature_groups"] == [
        "symmetric_cgm_probability_control"
    ]
    for choice in fitted["choices"].values():
        assert sorted(i for f in choice["folds"] for i in f["validation_indices"]) == list(
            range(360)
        )
        for fold in choice["folds"]:
            assert not set(fold["train_indices"]) & set(fold["validation_indices"])
    assert '"label":' not in json.dumps(fitted["predictions"])


def test_boundaries(work, monkeypatch):
    """SCENARIO-V848-AI2SCIENCE-STATIC-1: reject forbidden roles before file reads."""
    with monkeypatch.context() as patch:
        patch.setattr(Path, "open", Mock(side_effect=AssertionError("vault opened")))
        for rows in [[], work["rows"][600:], work["rows"][359:361]]:
            with pytest.raises(ValueError, match="forbidden"):
                m.authorized_annotations(rows, work["vault"])
    with pytest.raises(ValueError, match="population"):
        m.population(work["rows"][:-1])
    with pytest.raises(ValueError, match="train"):
        m.train(m.PRIMARY, work["rows"][360:600], np.zeros(240), {})
    with pytest.raises(ValueError, match="train"):
        m.pure_fit([], np.array([]), {}, clock_state())


@pytest.mark.parametrize(
    "severity,flags,code,expected",
    [
        (-1, [], 0, True),
        (0, [dict(severity="info")], 1, True),
        (1, [dict(severity="warning")], 1, False),
        (2, [dict(severity="critical")], 2, False),
    ],
)
def test_verifier(severity, flags, code, expected):
    """REQ-V848-AI2SCIENCE-STATIC-5: check all unified severity branches."""
    report = dict(
        loaded=True,
        max_severity=severity,
        flags=flags,
        warning_count=int(severity == 1),
        critical_count=int(severity == 2),
    )
    assert verifier_check(report, False, code) is expected
    assert not verifier_check(report, True, code)
    assert not verifier_check(dict(report, loaded=False), False, code)


def test_calibration_math():
    """REQ-V848-AI2SCIENCE-STATIC-3: check exact bounds and conservative loss controls."""
    p = np.linspace(0, 1, 240)
    z = np.zeros(240, dtype=int)
    cuts = [0.2, 0.5, 0.8]
    c = m.calibrate(p, z, cuts, p)
    f = c["fst_cp"]["targets"]["0.1"]
    assert f["threshold"] == 0.8
    assert f["grid"][0]["cp_upper"] == pytest.approx(1 - 0.05 ** (1 / 48))
    s = c["scrc_i"]
    assert s["coverage_lcb"] == pytest.approx(s["selection_rate"] - np.sqrt(np.log(40) / 480))
    assert s["targets"]["0.1"]["threshold"] <= s["selection_threshold"]
    assert m.tail_statistic([0, 0, 0, 1], 0.5) == 0.5
    assert m.tail_statistic([0, 0, 0, 1], 0.75) == 1.0
    assert m.tail_statistic([0, 0, 0, 1], 0.0) == 0.25
    for row in c["ctrc"]["targets"]["0.1"]["grid"]:
        assert row["upper"] >= row["l_statistic"]
    b = c["bbcrc"]
    assert np.allclose(np.sum(b["rbwa_weights"], axis=1), 1)
    assert b["batch_count"] == 24 and b["batch_size"] == 10
    for lane in ["bb_crc", "rbwa_crc"]:
        values = b[lane]["targets"]["0.1"]["grid"]
        assert all(r["upper"] >= 1 / 25 for r in values)
        assert values[-1]["upper"] == pytest.approx(1 / 25)
    bad = m.calibrate(p, np.ones(240, dtype=int), cuts, p)
    assert bad["fst_cp"]["targets"]["0.1"]["threshold"] is None
    assert bad["ecrc_and_slice"]["kotte"]["abstention_floor"]["0.1"] == 1.0
    assert (
        m.calibrate(np.ones(240), z, [0.0], p)["fst_cp"]["targets"]["0.1"]["grid"][0]["cp_upper"]
        is None
    )
    with pytest.raises(ValueError, match="calibration"):
        m.calibrate(p[:-1], z, cuts, p)


def test_bcea_partition():
    """SCENARIO-V848-AI2SCIENCE-STATIC-3: keep all three actions disjoint and bounded."""
    actions = m.bcea_actions(np.linspace(0, 1, 100), 0.1, 0.4)
    assert set(a["action"] for a in actions) == {"accept", "abstain", "escalate_evidence"}
    assert sum(a["action"] == "escalate_evidence" for a in actions) == 20
    assert len(m.bcea_actions(np.array([0.5]), None, 1.0)) == 1
    assert all(0 <= a["confidence"] <= 1 for a in actions)


def test_seal_replay(work, fitted, tmp_path, monkeypatch):
    """REQ-V848-AI2SCIENCE-STATIC-4: reject rehashed evidence and aggregate drift."""
    clock = clock_state()
    m.mark(clock, "fit")
    with pytest.raises(ValueError, match="duplicate"):
        m.mark(clock, "fit")
    refs = m.seal(work, fitted, tmp_path, clock)
    checks = [dict(name=n, passed=True) for n in m.REQUIRED]
    cov = dict(percent_covered=100.0, missing=0, excluded=0)
    health = dict(ran=[], failed=["old"], timeouts=["old"], affects_gate=False)
    value = m.build(work, fitted, refs, checks, cov, health, "20261210", clock)
    assert value["ai2science_static_predictions_ready_score"] == 1
    assert value["verdict_class"] == "positive" and value["head_count"] == 26
    assert value["test_label_access_count"] == 0 and value["evaluator_vault_opened"] is False
    assert value["per_unit_rows"][0]["primary_probability"] >= 0
    assert value["health_run"] == health
    assert m.ready(fitted, checks[:-1], cov) == 0
    assert m.ready(fitted, checks, dict(cov, missing=1)) == 0
    candidate = tmp_path / "candidate.json"
    publish(candidate, value)
    saved = json.loads(candidate.read_bytes())
    checksum = saved.pop("reproducibility_checksum")
    assert checksum == canonical_hash(saved)
    assert checksum.startswith("sha256:") and len(checksum) == 71
    assert type(saved["random_seed"]) is int and saved["random_seed"] == 10069
    monkeypatch.setattr(m, "fit", lambda *a: fitted)
    assert m.replay(candidate)["passed"]
    saved["head_count"] = 25
    publish(candidate, saved)
    assert not m.replay(candidate)["passed"]
    candidate.write_text("{}")
    assert not m.replay(candidate)["passed"]
    assert m.main(["--verify", str(candidate)]) == 1
    m.heartbeat(Mock(wait=Mock(side_effect=[False, True])), clock_state())


def test_outside_checkout(work, fitted, tmp_path):
    """SCENARIO-V848-AI2SCIENCE-STATIC-4: cold replay must work outside this checkout."""
    clock = clock_state()
    refs = m.seal(work, fitted, tmp_path, clock)
    cov = dict(percent_covered=100.0, missing=0, excluded=0)
    checks = [dict(name=n, passed=True) for n in m.REQUIRED]
    candidate = tmp_path / "candidate.json"
    publish(
        candidate,
        m.build(work, fitted, refs, checks, cov, dict(affects_gate=False), "20261210", clock),
    )
    from carnot.reporting.pad512_runtime_runner_9774 import command

    result = command(
        "cold_replay_test",
        [
            "env",
            "--unset=PYTHONPATH",
            "--chdir=/tmp",
            str(m.ROOT / ".venv/bin/python"),
            "-u",
            str(m.ROOT / m.CLI),
            "--verify",
            str(candidate),
        ],
        tmp_path / "cold",
        300,
    )
    assert result["passed"], Path(result["stdout_reference"]["path"]).read_text()


def test_qualification(tmp_path, monkeypatch):
    """REQ-V848-AI2SCIENCE-STATIC-5: inventory consumers and measure every owned statement."""
    calls = []
    consumer = "tests/python/test_consumer.py"
    monkeypatch.setattr(m, "code_importers", lambda *a: [consumer])
    monkeypatch.setattr(
        m,
        "command",
        lambda name, argv, *a: calls.append((name, argv)) or dict(name=name, passed=True),
    )
    fake = Mock()
    fake.analysis2.return_value = ("file", [1, 2], [], [], "")
    monkeypatch.setattr(m, "Coverage", lambda **k: fake)
    checks, cov = m.qualify(tmp_path, clock_state())
    assert cov["percent_covered"] == 100.0 and cov["missing"] == cov["excluded"] == 0
    assert all(c["passed"] for c in checks)
    assert consumer in next(argv for name, argv in calls if name == "owned_pytest")
    assert "--strict" in next(argv for name, argv in calls if name == "mypy")
    fake.analysis2.return_value = ("file", [1, 2], [1], [2], "")
    assert m.qualify(tmp_path, clock_state())[1]["percent_covered"] == 50.0


def test_artifact_checks_and_health(tmp_path, monkeypatch):
    """REQ-V848-AI2SCIENCE-STATIC-5: parse verifier reports and preserve health failures."""
    out = tmp_path / "stdout.json"
    out.write_text(json.dumps(dict(reports=[dict(loaded=True, max_severity=-1, flags=[])])))

    def cmd(name, *args):
        return dict(
            name=name,
            passed=True,
            exit_code=0,
            timed_out=False,
            wall_time_s=1.0,
            argv=list(args[0]),
            stdout_reference=dict(path=str(out)),
            stderr_reference=dict(path=str(out)),
        )

    monkeypatch.setattr(m, "command", cmd)
    assert all(c["passed"] for c in m.run_checks(tmp_path / "x", tmp_path, clock_state()))
    out.write_text("{}")
    assert not m.run_checks(tmp_path / "x", tmp_path, clock_state())[0]["passed"]
    health = m.health_run(tmp_path)
    assert health["affects_gate"] is False and len(health["ran"]) == 2


def test_main_and_entry(work, fitted, tmp_path, monkeypatch):
    """REQ-V848-AI2SCIENCE-STATIC-6: run publication and the direct script entry."""
    monkeypatch.setattr(m, "source", lambda *a: work)
    monkeypatch.setattr(m, "fit", lambda *a: fitted)
    monkeypatch.setattr(
        m,
        "qualify",
        lambda *a: (
            [dict(name=n, passed=True) for n in m.REQUIRED if n not in m.QA],
            dict(percent_covered=100.0, missing=0, excluded=0),
        ),
    )
    monkeypatch.setattr(m, "command", lambda name, *a: dict(name=name, passed=True))
    monkeypatch.setattr(m, "run_checks", lambda *a: [dict(name=n, passed=True) for n in m.QA[1:]])
    monkeypatch.setattr(m, "health_run", lambda *a: dict(affects_gate=False))
    output = tmp_path / "result.json"
    assert m.main(["--output", str(output)]) == 0
    value = json.loads(output.read_bytes())
    assert value["owned_statement_coverage"]["percent_covered"] == 100.0
    assert m.main(["--verify", str(output)]) == 0
    monkeypatch.setattr(m, "main", lambda **k: 0)
    monkeypatch.setattr(sys, "argv", [m.CLI])
    with pytest.raises(SystemExit) as exit_info:
        runpy.run_path(str(m.ROOT / m.CLI), run_name="__main__")
    assert exit_info.value.code == 0
