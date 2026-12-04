"""REQ-REPORT-9757-SEAL-1, REQ-REPORT-9757-STATIC-2, REQ-REPORT-9757-GATES-4."""

from copy import deepcopy
import json
from pathlib import Path
import runpy
import sys
from typing import Any

import numpy as np
import pytest

from carnot.reporting import prospective_audit_v824 as a
from carnot.reporting.current_work_receipt import atomic_json


@pytest.fixture
def fixture(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> dict[str, Any]:
    """Local unexposed panel with all seven arms, ten snapshots and binary labels."""
    monkeypatch.setattr(a, "ROOT", tmp_path)
    monkeypatch.setattr(a, "DRAWS", 32)
    rows, static, retention, labels = [], [], [], {}
    for i in range(100):
        for j in range(3):
            uid = f"u{i}-{j}"
            y = (i + j) % 2
            row = dict(
                unit_id=uid,
                response_id=uid,
                qid=str(i),
                sibling=str(j),
                static_role="TEST100",
                online_role="TEST100",
                task_type=a.TASKS[i % 3],
            )
            rows.append(row)
            labels[uid] = y
            for arm in a.STATIC:
                p = (0.01 if not y else 0.99) if arm == "raw_energy" else 0.09 + 0.8 * y
                static.append(dict(arm=arm, probability=p, role="TEST100", **row))
            for block in range(10):
                for arm in a.LEARNING:
                    p = (0.01 if not y else 0.99) if arm in a.LOW else 0.09 + 0.8 * y
                    retention.append(dict(arm=arm, block=block, role="TEST100", p_error=p, **row))

    def save(name: str, value: dict[str, Any]) -> dict[str, Any]:
        p = tmp_path / name
        atomic_json(p, value)
        return a.reference(p)

    evaluator = save("labels.json", dict(labels=labels))
    roster = save("roster.json", dict(rows=rows))
    heads = save("heads.json", dict(primary_arm="raw_energy"))
    sr = save("static.json", dict(rows=static, fitted_heads_sha256=heads["sha256"]))
    online = save("online.json", dict(rows=[]))
    rr = save("retention.json", dict(rows=retention))
    guards = [
        dict(
            arm=arm,
            block=b,
            qid=str(q),
            passed=True,
            before_loss=0.6,
            candidate_loss=0.5,
            after_loss=0.5,
        )
        for arm in a.LEARNING
        for b in range(10)
        for q in range(5)
    ]
    rates = {
        arm: [dict(block=b, accepted=5, attempted=5, rate=1.0) for b in range(10)]
        for arm in a.LEARNING
    }
    producers = [
        dict(
            public_roster_reference=roster,
            evaluator_label_reference=evaluator,
            independent_cohort_verified=True,
        ),
        dict(independent_cohort_verified=True),
        dict(
            static_prediction_reference=sr,
            prediction_seal=sr["sha256"],
            fitted_heads_reference=heads,
            primary_arm="raw_energy",
            test_label_access_count=0,
        ),
        dict(
            online_prediction_reference=online,
            online_prediction_seal=online["sha256"],
            retention_prediction_reference=rr,
            retention_prediction_seal=rr["sha256"],
            test_label_access_count=0,
            guard_trace=guards,
            guard_acceptance_rates=rates,
            shadow_summary=dict(tracks=[]),
            recovery_exact=True,
        ),
    ]
    pins = {}
    for i, value in enumerate(producers):
        r = save(f"producer{i}.json", value)
        pins[r["path"]] = r["sha256"]
    monkeypatch.setattr(a, "PINS", pins)
    return dict(rows=rows, static=static, retention=retention, labels=labels, producers=producers)


def test_seals_before_one_label_open(
    fixture: dict[str, Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    """SCENARIO-REPORT-9757-SEAL-1: no evaluator access until every seal passes."""
    observed = []
    original_read = Path.read_bytes

    def spy(path: Path) -> bytes:
        if path.name == "labels.json":
            observed.append(str(path))
        return original_read(path)

    monkeypatch.setattr(Path, "read_bytes", spy)
    work = a.authenticate(a.ROOT)
    assert not observed
    assert work["seals_authenticated"]
    assert len(a.open_labels(work)) == 300
    assert len(observed) == 1
    with pytest.raises(ValueError, match="already_opened"):
        a.open_labels(work)
    with pytest.raises(ValueError, match="already_opened_durable"):
        a.open_labels(a.authenticate(a.ROOT))
    work["seals_authenticated"] = False
    with pytest.raises(ValueError, match="authentication"):
        a.open_labels(work)
    for index, field in [
        (2, "prediction_seal"),
        (3, "online_prediction_seal"),
        (3, "retention_prediction_seal"),
    ]:
        observed.clear()
        original = deepcopy(fixture["producers"][index])
        value = deepcopy(original)
        value[field] = "sha256:bad"
        path = Path(list(a.PINS)[index])
        atomic_json(path, value)
        monkeypatch.setitem(a.PINS, str(path), a.reference(path)["sha256"])
        with pytest.raises(ValueError, match="seal"):
            a.authenticate(a.ROOT)
        assert not observed
        atomic_json(path, original)
        monkeypatch.setitem(a.PINS, str(path), a.reference(path)["sha256"])
    path.write_text("{}")
    with pytest.raises(ValueError, match="hash"):
        a.authenticate(a.ROOT)
    atomic_json(path, fixture["producers"][3])
    monkeypatch.setitem(a.PINS, str(path), a.reference(path)["sha256"])
    predicted = Path(fixture["producers"][2]["static_prediction_reference"]["path"])
    predicted.write_text("{}")
    with pytest.raises(ValueError, match="hash"):
        a.authenticate(a.ROOT)
    assert not observed


def test_metrics_and_cluster_bootstrap() -> None:
    """SCENARIO-REPORT-9757-STATIC-2: exact Murphy identity and paired qid draws."""
    y = np.array([[0, 1, 0], [1, 0, 1], [0, 0, 1]])
    t, c = 0.02 + 0.96 * y, np.full(y.shape, 0.4)
    m = a.metrics(t, y)
    assert m["brier"] == pytest.approx(m["reliability"] - m["resolution"] + m["uncertainty"])
    assert m["auroc"] == 1.0
    assert a.metrics([0.5, 0.5], [0, 1])["auroc"] == 0.5
    assert a.metrics([0.5], [0])["auroc"] is None
    assert a.metrics([0.5], [0])["accepted_error"] is None
    b = a.bootstrap(t, c, y, draws=40)
    assert b == a.bootstrap(t, c, y, draws=40)
    ids = np.random.default_rng(a.SEED).integers(3, size=(40, 3))
    delta = ((c - y) ** 2 - (t - y) ** 2).mean(1)
    assert b["brier"]["lower"] == pytest.approx(np.quantile(delta[ids].mean(1), 0.025))
    assert b["brier"]["lower"] > 0
    assert (
        a.bootstrap(np.ones((2, 3)) * 0.5, np.ones((2, 3)) * 0.5, np.zeros((2, 3)), draws=2)[
            "auroc"
        ]["lower"]
        is None
    )
    for p, target in [([], []), ([2], [0]), ([0.5], [2]), ([float("nan")], [0])]:
        with pytest.raises(ValueError, match="metric"):
            a.metrics(p, target)


def test_audit_slices_learning_and_rows(fixture: dict[str, Any]) -> None:
    """REQ-REPORT-9757-LEARN-3 and REQ-REPORT-9757-SHADOW-5: frozen endpoints."""
    work = a.authenticate(a.ROOT)
    result = a.audit(work, a.open_labels(work))
    assert result["prospective_energy_increment_score"] == 1
    assert result["lowdim_learning_signal_score"] == 1
    assert result["legacy_learning_signal_score"] == 0
    assert len(result["per_unit_rows"]) == 100
    assert len(result["answer_rows"]) == 300
    assert set(result["task_type_slices"]) == set(a.TASKS)
    assert sum(v["question_count"] for v in result["task_type_slices"].values()) == 100
    assert len(result["v824_audit_slices"]["tracks"]) == 8
    assert len(result["deferred_reference_leads"]) == 5
    assert result["row_consistency_verified"]
    work["learning"]["guard_trace"][0]["candidate_loss"] = 0.9
    assert not a.cal_guard(work["learning"], a.LOW[0])["passed"]
    legacy = deepcopy(work["learning"])
    legacy["guard_trace"] = []
    legacy["block_rows"] = [
        dict(
            arm="adaptive_spline",
            guard_checks=[dict(passed=True, brier_increase=0.0, error_increase=0.0)] * 50,
        )
    ]
    assert a.cal_guard(legacy, "adaptive_spline")["passed"]
    legacy["guard_acceptance_rates"]["frozen_spline"] = []
    assert not a.cal_guard(legacy, "frozen_spline")["passed"]
    fixture["static"][0]["probability"] = 0.9
    with pytest.raises(ValueError, match="support"):
        a.panel(fixture["static"][:-1], a.STATIC, work["test_rows"], "probability")
    with pytest.raises(ValueError, match="support"):
        a.panel(
            fixture["static"] + [fixture["static"][0]], a.STATIC, work["test_rows"], "probability"
        )
    work["static_rows"] = [dict(r, probability=0.5) for r in work["static_rows"]]
    assert a.audit(work, fixture["labels"])["prospective_energy_increment_score"] == 0


def test_gate_policy_and_publication(fixture: dict[str, Any], tmp_path: Path) -> None:
    """SCENARIO-REPORT-9757-GATES-4: historical failures never change readiness."""
    checks = [dict(name=n, passed=True) for n in a.REQUIRED]
    cov = dict(
        percent_covered=100.0, excluded=0, per_file=[dict(statements=2, missing=[], excluded=[])]
    )
    assert a.ready(checks, cov)
    assert not a.ready([], cov)
    assert not a.ready(checks, dict(cov, percent_covered=99.0))
    assert not a.ready(checks, dict(cov, per_file=[]))
    assert not a.ready([dict(c, passed=False) for c in checks], cov)
    work = a.authenticate(a.ROOT)
    audit = a.audit(work, a.open_labels(work))
    raw = tmp_path / "raw"
    raw.mkdir()
    health = dict(
        ran=[], passed=[], failed=["old_failure"], timeouts=[], wall_time_s=0.0, affects_gate=False
    )
    value = a.build(work, audit, checks, cov, health, raw, a.time.monotonic_ns(), {}, "20261203")
    assert value["independent_generalization_score"] == 1
    assert value["health_run"] == health
    assert value["honest_verdict"] == "complete_positive_v824_decision_audit"
    output = tmp_path / "final.json"
    a.publish(output, value)
    assert json.loads(output.read_text())["reproducibility_checksum"]
    with pytest.raises(ValueError, match="existing"):
        a.publish(output, value)
    blocked = a.build(work, audit, [], cov, health, raw, a.time.monotonic_ns(), {}, "20261203")
    assert blocked["audit_complete_score"] == 0
    assert blocked["independent_generalization_score"] == 0


def test_qualification_and_cli(fixture: dict[str, Any], monkeypatch: pytest.MonkeyPatch) -> None:
    """REQ-REPORT-9757-GATES-4: exercise runner and CLI without historical work."""
    from types import SimpleNamespace

    consumer = a.ROOT / "tests/python/test_consumer.py"
    consumer.parent.mkdir(parents=True)
    consumer.write_text("import prospective_audit_v824")
    assert a.importers() == ["tests/python/test_consumer.py"]
    consumer.unlink()
    work = a.authenticate(a.ROOT)
    monkeypatch.setattr(a, "OWNED", ["module.py", "cli.py"])
    monkeypatch.setattr(a, "importers", lambda: [])
    monkeypatch.setattr(
        a,
        "Coverage",
        lambda **kw: SimpleNamespace(
            load=lambda: None, analysis2=lambda path: (path, [1, 2], [], [], "")
        ),
    )
    calls = []

    def command(name: str, argv: list[str], raw: Path, timeout: float) -> dict[str, Any]:
        calls.append((name, argv))
        raw.mkdir(parents=True, exist_ok=True)
        (raw.parent / ".coverage").write_text("fixture tracing receipt")
        return dict(
            name=name, passed=True, returncode=0, timed_out=False, wall_time_s=0.0, argv=argv
        )

    monkeypatch.setattr(a, "command", command)
    checks, cov = a.qualify(a.ROOT / "checks")
    assert cov["percent_covered"] == 100.0
    assert all(c["passed"] for c in checks)
    monkeypatch.setattr(a, "qualify", lambda raw: ([], cov))
    with pytest.raises(ValueError, match="current_gates_failed"):
        a.main(["--date", "20261203"])
    monkeypatch.setattr(a, "authenticate", lambda root: deepcopy(work))
    monkeypatch.setattr(a, "qualify", lambda raw: (checks, cov))
    assert a.main(["--date", "20261203"]) == 0
    assert (a.ROOT / "results" / (a.NAME + ".json")).exists()
    assert any(name == "health_run" for name, _ in calls)
    with pytest.raises(ValueError, match="existing"):
        a.main(["--date", "20261203"])
    with pytest.raises(SystemExit):
        a.main(["--date", "wrong"])
    monkeypatch.setattr(a, "main", lambda argv=None: 0)
    monkeypatch.setattr(sys, "argv", [a.CLI])
    cli = Path(__file__).resolve().parents[2] / a.CLI
    runpy.run_path(str(cli), run_name="fixture_import")
    with pytest.raises(SystemExit) as exited:
        runpy.run_path(str(cli), run_name="__main__")
    assert exited.value.code == 0
