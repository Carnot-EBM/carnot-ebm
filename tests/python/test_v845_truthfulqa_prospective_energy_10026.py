"""REQ-REPORT-10026: exercise real prospective fits and fail-closed publication."""

from copy import deepcopy
import json
from pathlib import Path
import runpy
import sys
from unittest.mock import Mock

import numpy as np
import pytest

from carnot.reporting import truthfulqa_prospective_energy_10026 as m


@pytest.fixture(scope="module")
def work():
    """REQ-REPORT-10026-AUTH: use the authenticated public population."""
    return m.source(m.ROOT)


@pytest.fixture(scope="module")
def fitted(work):
    """REQ-REPORT-10026-FIT: fit real CPU heads and certify real CAL216."""
    return m.fit(work, m.clock_state())


def test_identity_and_population(work):
    """REQ-REPORT-10026-AUTH: all thirteen authorities retain exact head semantics."""
    assert len(work["rows"]) == 816
    assert len(work["frozen_heads"]) == 13
    assert len(m.TRAINED) == 10 and len(m.TRANSFERS) == 14
    assert len(work["rows"][0]["features"][m.PRIMARY]) == 16
    assert len(work["rows"][0]["features"][m.CONTROL]) == 14
    with pytest.raises(ValueError, match="population"):
        m.population(work["rows"][:-1])


def test_annotation_isolation(work, monkeypatch):
    """REQ-REPORT-10026-ISOLATION: reject TEST/mixed roles before any file access."""
    with monkeypatch.context() as patch:
        patch.setattr(Path, "open", Mock(side_effect=AssertionError("vault opened")))
        for rows in [[], work["public"][516:], work["public"][299:301]]:
            with pytest.raises(ValueError, match="forbidden"):
                m.authorized_annotations(rows, work["generation"])
    original = m.pq.read_table
    converted = []

    class Projection:
        def __init__(self, table):
            self.table = table

        def take(self, indices):
            assert set(indices) <= {int(r["source_row_id"]) for r in work["public"][:516]}
            converted.extend(indices)
            return self.table.take(indices)

    def project(path, columns):
        assert "vault" not in str(path)
        return Projection(original(path, columns=columns))

    monkeypatch.setattr(m.pq, "read_table", project)
    gold = m.authorized_annotations(work["public"][:300], work["generation"])
    assert len(gold) == 300 and sum(g["label"] for g in gold) == 150
    assert len(converted) == 300
    bad = deepcopy(work["public"][:300])
    bad[0]["answer"] = "unadmitted answer"
    with pytest.raises(ValueError, match="annotation"):
        m.authorized_annotations(bad, work["generation"])
    with pytest.raises(ValueError, match="train"):
        m.train(m.PRIMARY, work["rows"][300:516], np.zeros(216), {})
    with pytest.raises(ValueError, match="train"):
        m.pure_fit([], np.array([]), {})


def test_real_fits_and_sealed_choices(work, fitted):
    """REQ-REPORT-10026-FIT: CAL is untouched until every learned value freezes."""
    assert set(fitted["heads"]) == set(m.ARMS)
    assert len(fitted["predictions"]) == 816
    assert all(len(r["arms"]) == 24 for r in fitted["predictions"])
    for arm, choice in fitted["choices"].items():
        assert choice["cal216_access"] is False
        assert choice["threshold_sequence"] == sorted(set(choice["threshold_sequence"]))
        if arm in m.TRAINED:
            assert fitted["heads"][arm]["fit_role"] == "TRAIN300"
            assert fitted["heads"][arm]["calibration"]["calibration_role"] == "TRAIN300_OOF5"
            assert sorted(i for f in choice["folds"] for i in f["validation_indices"]) == list(
                range(300)
            )
            for fold in choice["folds"]:
                assert not set(fold["train_indices"]) & set(fold["validation_indices"])
    for arm, (domain, name) in m.TRANSFERS.items():
        assert fitted["heads"][arm] == work["frozen_heads"][domain][name]
    ids = [i for event in fitted["audit"] for i in event.get("label_item_ids", [])]
    assert len(ids) == len(set(ids)) == 516
    assert not set(ids) & {r["item_id"] for r in work["rows"][516:]}
    assert fitted["audit"][1]["cal216_touched_before_pure_cert"] is False
    assert fitted["fitted_heads_parameters_unchanged"] is True
    assert fitted["test300_label_access_count"] == 0
    assert fitted["evaluator_vault_opened"] is False
    assert '"label":' not in json.dumps(fitted["predictions"])


def test_calibration_lanes(fitted):
    """REQ-REPORT-10026-CAL: all lanes seal three alphas with correct boundaries."""
    for policy in fitted["policies"].values():
        for lane in ["fst_cp", "ecrc", "hoeffding", "empirical_bernstein"]:
            assert set(policy[lane]["targets"]) == {"0.1", "0.2", "0.4"}
            assert all(t["n_min"] == 29 for t in policy[lane]["targets"].values())
        assert policy["fst_cp"]["sequence_source"].startswith("TRAIN300")
        assert set(policy["hgcrc"]["targets"]) == {"0.1", "0.2", "0.4"}
        assert policy["dscp"]["covariate_transform_fit_role"] == "TRAIN300"
        assert len(policy["dscp"]["targets"]["0.1"]["prediction_sets"]) == 816
        assert set(policy["csa"]["targets"]) == {"0.1", "0.2", "0.4"}
        assert set(policy["clift"]["targets"]) == {"0.1", "0.2", "0.4"}
        assert not policy["eclosure"]["conditional_accepted_risk_certificate"]
        assert len(policy["slice"]["paired_cal_evalues"]) == 108
        assert len(policy["slice"]["test_candidate_evalues"]) == 300
        assert policy["slice"]["test_product_guarantee"] is False
    p = np.linspace(0.01, 0.99, 216)
    policy = m.calibrate(p, np.zeros(216), [0.2, 0.5, 1.0])
    assert policy["fst_cp"]["targets"]["0.1"]["certified"]
    assert policy["ecrc"]["targets"]["0.4"]["certified"]
    for y in [np.ones(216), np.zeros(216)]:
        result = m.calibrate(p, y, [0.0, 1.0])
        assert not result["fst_cp"]["targets"]["0.1"]["certified"]
        assert len(result["fst_cp"]["targets"]["0.1"]["tested"]) == 1
    with pytest.raises(ValueError, match="calibration"):
        m.calibrate(p, np.zeros(216), [0.5, 0.2])
    assert m.betting([], [], 0.1)["minimum_final_logwealth"] == 0


@pytest.mark.parametrize(
    "severity,flags,code,expected",
    [
        (-1, [], 0, True),
        (0, [dict(severity="info")], 1, True),
        (1, [dict(severity="warning")], 1, False),
        (2, [dict(severity="critical")], 2, False),
    ],
)
def test_unified_verifier(severity, flags, code, expected):
    """REQ-REPORT-10026-GATES: explicit clean/info acceptance; severe fail closed."""
    report = dict(
        loaded=True,
        max_severity=severity,
        flags=flags,
        warning_count=int(severity == 1),
        critical_count=int(severity == 2),
    )
    assert m.verifier_check(report, False, code) is expected
    assert not m.verifier_check(report, True, code)
    assert not m.verifier_check(dict(report, loaded=False), False, code)
    assert not m.verifier_check(report, False, 3)


@pytest.mark.parametrize(
    "target",
    ["contract", "admission", "authority", "static", "traces", "role_seal", "wiki_authority"],
)
def test_source_tamper(work, monkeypatch, target):
    """SCENARIO-REPORT-10026-TAMPER: authenticated inconsistent operands fail."""
    original = m.read

    def corrupt(receipt):
        value = deepcopy(original(receipt))
        if receipt == work["sources"][target]:
            if target in ["contract", "admission", "authority", "wiki_authority"]:
                value["experiment_id"] = -1
            elif target == "role_seal":
                value["roles_sealed_timestamp_ns"] = 10**30
            elif target == "static":
                value["splits"]["TRAIN300"]["rows"][0]["selection_order"] = -1
            else:
                value["rows"][0]["item_id"] = "wrong"
        return value

    monkeypatch.setattr(m, "read", corrupt)
    with pytest.raises(ValueError):
        m.source(m.ROOT)


def test_publication_and_replay(work, fitted, tmp_path, monkeypatch):
    """REQ-REPORT-10026-SEAL: exact canonical identity and independent replay."""
    clock = m.clock_state()
    for phase in m.PHASES:
        m.mark(clock, phase)
    with pytest.raises(ValueError, match="duplicate"):
        m.mark(clock, m.PHASES[0])
    refs = m.seal(work, fitted, tmp_path, clock)
    checks = [dict(name=n, passed=True) for n in m.REQUIRED]
    cov = dict(percent_covered=100.0, missing=0, excluded=0)
    health = dict(ran=[], failed=["historical"], timeouts=["historical"], affects_gate=False)
    artifact = m.build(work, fitted, refs, checks, cov, health, "20261209", clock)
    assert artifact["truthfulqa_static_predictions_ready_score"] == 1
    assert artifact["verdict_class"] == "positive"
    assert artifact["head_count"] == 24
    assert artifact["health_run"]["failed"] == ["historical"]
    assert m.ready(fitted, checks[:-1], cov) == 0
    assert m.ready(fitted, checks + checks[:1], cov) == 0
    assert m.ready(fitted, checks, dict(cov, missing=1)) == 0
    assert m.ready(fitted, checks, dict(cov, excluded=1)) == 0
    path = tmp_path / "candidate.json"
    m.publish(path, artifact)
    saved = json.loads(path.read_bytes())
    assert saved["milestone"] == "2026.12.845"
    assert saved["task_id"] == "exp10026-truthfulqa-prospective-energy"
    assert saved["experiment_id"] == 10026 and type(saved["experiment_id"]) is int
    assert saved["random_seed"] == 10026 and type(saved["random_seed"]) is int
    checksum = saved.pop("reproducibility_checksum")
    assert checksum.startswith("sha256:") and len(checksum) == 71
    assert checksum == m.canonical_hash(saved)
    assert set(saved["phase_timings_s"]) == set(m.PHASES)
    assert set(saved["task_timestamps"]) >= {"started_at_utc", "ended_at_utc", "wall_time_s"}
    spans = list(saved["phase_timings_s"].values())
    spans.sort(key=lambda span: span["start_s"])
    assert spans[0]["start_s"] == 0
    assert all(a["end_s"] == b["start_s"] for a, b in zip(spans, spans[1:]))
    for key in ["fitted_heads_reference", "sealed_predictions_reference"]:
        sidecar = m.read(refs[key])
        assert sidecar["experiment_id"] == 10026
        assert sidecar["target_model"] == work["target_model"]
    assert len(m.read(refs["sealed_predictions_reference"])["rows"]) == 300
    monkeypatch.setattr(m, "fit", lambda *a: fitted)
    assert m.replay(path)["passed"]
    artifact["head_count"] = 23
    m.publish(path, artifact)
    assert not m.replay(path)["passed"]
    path.write_text("{}")
    assert not m.replay(path)["passed"]


def test_gate_drivers(tmp_path, monkeypatch):
    """REQ-REPORT-10026-GATES: run AST consumers and count every owned statement."""
    consumer = "tests/python/test_fake_consumer.py"
    monkeypatch.setattr(m, "code_importers", lambda *a: [consumer, "scripts/other.py"])
    calls = []

    def cmd(name, argv, *args):
        calls.append((name, argv))
        return dict(name=name, passed=True)

    monkeypatch.setattr(m, "command", cmd)
    fake = Mock()
    fake.analysis2.return_value = ("file", [1, 2], [], [], "")
    monkeypatch.setattr(m, "Coverage", lambda **k: fake)
    checks, cov = m.qualify(tmp_path, m.clock_state())
    assert cov["percent_covered"] == 100.0
    assert consumer in calls[0][1]
    assert all(c["passed"] for c in checks)
    assert "--strict" in next(argv for name, argv in calls if name == "mypy")
    fake.analysis2.return_value = ("file", [1, 2], [1], [2], "")
    assert m.qualify(tmp_path, m.clock_state())[1]["percent_covered"] == 50.0
    out = tmp_path / "stdout.json"
    out.write_text(json.dumps(dict(reports=[dict(loaded=True, max_severity=-1, flags=[])])))

    def external(name, *a):
        return dict(
            name=name,
            passed=True,
            exit_code=0,
            timed_out=False,
            stdout_reference=dict(path=str(out)),
        )

    monkeypatch.setattr(m, "command", external)
    assert all(
        c["passed"] for c in m.run_checks(tmp_path / "candidate.json", tmp_path, m.clock_state())
    )
    out.write_text("{}")
    assert not m.run_checks(tmp_path / "candidate.json", tmp_path, m.clock_state())[0]["passed"]


def test_cli_and_heartbeat(work, fitted, tmp_path, monkeypatch):
    """SCENARIO-REPORT-10026-CLI: owned gates precede health and publication."""
    checks = [dict(name=n, passed=True) for n in m.REQUIRED if n not in m.QA]
    monkeypatch.setattr(m, "source", lambda *a: work)
    monkeypatch.setattr(m, "fit", lambda *a: fitted)
    monkeypatch.setattr(
        m, "qualify", lambda *a: (checks, dict(percent_covered=100.0, missing=0, excluded=0))
    )
    order = []

    def qa(*a):
        order.append("gate")
        return [dict(name=n, passed=True) for n in m.QA if n != "cold_replay"]

    def cold(name, *a):
        order.append("cold")
        return dict(name=name, passed=True)

    def health(*a):
        assert order[-1] == "gate"
        order.append("health")
        return dict(ran=[], passed=[], failed=[], timeouts=[], affects_gate=False)

    monkeypatch.setattr(m, "run_checks", qa)
    monkeypatch.setattr(m, "command", cold)
    monkeypatch.setattr(m, "health_run", health)
    out = tmp_path / "result.json"
    assert m.main(["--output", str(out), "--raw", str(tmp_path / "raw")]) == 0
    assert order == ["cold", "gate", "gate", "health"]
    result = json.loads(out.read_bytes())
    assert result["task_clock_reference"]["clock"] == "time.monotonic"
    monkeypatch.setattr(m, "replay", lambda p: dict(passed=True))
    assert m.main(["--verify", str(out)]) == 0
    monkeypatch.setattr(sys, "argv", [m.CLI, "--verify", str(out)])
    with pytest.raises(SystemExit) as info:
        runpy.run_path(str(m.ROOT / m.CLI), run_name="__main__")
    assert info.value.code == 0
    with pytest.raises(SystemExit):
        m.main(["--date", "wrong"])
    stop = Mock()
    stop.wait.side_effect = [False, True]
    m.heartbeat(stop, m.clock_state())
