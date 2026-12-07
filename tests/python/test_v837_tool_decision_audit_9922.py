"""REQ-REPORT-9922: custody, paired science and milestone-only publication tests."""

from copy import deepcopy
import json
from pathlib import Path
import runpy
import sys
from typing import Any

import numpy as np
import pytest
from scipy.stats import rankdata

from carnot.reporting import tool_decision_audit_9922 as a


@pytest.fixture(scope="module")
def public_work() -> dict[str, Any]:
    """Read only public sealed inputs; the actual evaluator remains closed."""
    return a.authenticate(a.ROOT)


@pytest.fixture
def panel(
    public_work: dict[str, Any], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> dict[str, Any]:
    """Use synthetic outcomes and spans without touching real evaluator bytes."""
    work = deepcopy(public_work)
    work["opening_marker"] = str(tmp_path / "opening.json")
    work["labels_opened"] = False
    monkeypatch.setattr(a, "DRAWS", 20)
    labels = {
        r["item_id"]: dict(
            label=i % 2,
            character_spans=[dict(start=0, end=1)] if i % 2 else [],
            category=a.CATEGORIES[i % 3] if i % 2 else None,
            subcategory=a.SUBCATEGORIES[i % 6] if i % 2 else None,
            tool_type=a.TOOL_TYPES[i % 7],
        )
        for i, r in enumerate(work["test_rows"])
    }
    vault = tmp_path / "synthetic_labels.json"
    a.compact_json(vault, dict(rows=[dict(item_id=k, **v) for k, v in labels.items()]))
    work["label_reference"] = a.reference(vault)
    return dict(work=work, labels=labels)


def test_authentication_never_opens_evaluator(monkeypatch: pytest.MonkeyPatch) -> None:
    """SCENARIO-REPORT-9922-SEALS: all public seals precede label access."""
    original = Path.read_bytes

    def guard(path: Path) -> bytes:
        assert path.name != "evaluator_labels.json"
        return original(path)

    monkeypatch.setattr(Path, "read_bytes", guard)
    work = a.authenticate(a.ROOT)
    assert work["seals_authenticated"] and not work["labels_opened"]
    assert len(work["test_rows"]) == 300
    assert len(a.STATIC) == 17 and len(a.ONLINE) == 7
    assert len(work["source_references"]) >= 20
    bad = deepcopy(a.PINS)
    first = next(iter(bad))
    bad[first] = "sha256:wrong"
    monkeypatch.setattr(a, "PINS", bad)
    with pytest.raises(ValueError, match="hash"):
        a.authenticate(a.ROOT)


def test_one_shot_and_recovery(panel: dict[str, Any], monkeypatch: pytest.MonkeyPatch) -> None:
    """SCENARIO-REPORT-9922-SEALS: one read and durable retained-scalar replay."""
    work, labels = panel["work"], panel["labels"]
    Path(work["label_reference"]["path"]).chmod(0o600)
    observed = []
    original = Path.read_bytes

    def spy(path: Path) -> bytes:
        if path.name == "synthetic_labels.json":
            observed.append(path)
        return original(path)

    monkeypatch.setattr(Path, "read_bytes", spy)
    assert a.open_labels(work) == labels
    assert len(observed) == 1
    assert work["authentication_monotonic_ns"] < work["label_open_monotonic_ns"]
    assert a.restore_labels(deepcopy(work), work) == labels
    assert len(observed) == 1
    with pytest.raises(ValueError, match="already_opened"):
        a.open_labels(work)
    work["seals_authenticated"] = False
    with pytest.raises(ValueError, match="authentication"):
        a.open_labels(work)
    bad = deepcopy(work)
    bad["label_reference"] = dict(path="wrong")
    with pytest.raises(ValueError, match="evaluator_link"):
        a.restore_labels(bad, work)


def test_shared_bootstrap_scalar_reference() -> None:
    """SCENARIO-REPORT-9922-SCIENCE: tied ranks preserve shared paired draws."""
    y = np.array([0, 1, 0, 1])
    t, c = np.array([0.1, 0.8, 0.2, 0.8]), np.array([0.2, 0.1, 0.2, 0.9])
    ix = a.bootstrap_indices(y, 40)
    assert np.array_equal(ix, a.bootstrap_indices(y, 40))
    bt = a.bootstrap_distribution(t, y, ix)
    bc = a.bootstrap_distribution(c, y, ix)
    result = a.contrast(
        "t",
        "c",
        bt,
        bc,
        a.metrics(t, y, ["abstain"] * 4),
        a.metrics(c, y, ["abstain"] * 4),
        a.canonical_hash(ix.tolist()),
    )

    def auc(p: Any, yy: Any) -> float:
        n = yy.sum()
        return float((rankdata(p)[yy == 1].sum() - n * (n + 1) / 2) / (n * (len(yy) - n)))

    av = [auc(t[j], y[j]) - auc(c[j], y[j]) for j in ix]
    bv = [np.mean((c[j] - y[j]) ** 2 - (t[j] - y[j]) ** 2) for j in ix]
    assert result["auroc"]["ci95"] == pytest.approx(np.quantile(av, [0.025, 0.975]))
    assert result["brier"]["ci95"] == pytest.approx(np.quantile(bv, [0.025, 0.975]))
    with pytest.raises(ValueError, match="class_support"):
        a.bootstrap_indices([1, 1], 2)
    with pytest.raises(ValueError, match="bootstrap_support"):
        a.bootstrap_distribution([0.1], y, ix)


def test_artifact_identity_and_gate_policy(panel: dict[str, Any]) -> None:
    """REQ-REPORT-9922-GATES: exact artifact identity is tested before publication."""
    work = panel["work"]
    a.open_labels(work)
    data = a.audit(work, panel["labels"])
    checks = [dict(name=n, passed=True) for n in sorted(a.REQUIRED)]
    coverage = dict(percent_covered=100.0, excluded=0)
    health = dict(
        ran=["unhealthy"], passed=[], failed=["unhealthy"], timeouts=[], affects_gate=False
    )
    value = a.build(work, data, checks, coverage, health, "20261206", {}, 1, "start")
    assert type(value["experiment_id"]) is int and value["experiment_id"] == 9922
    assert value["task_id"] == "exp9922-tool-decision-audit"
    assert value["milestone"] == "2026.12.837"
    assert value["gate_policy"] == "current_milestone_only_v1"
    assert value["tool_audit_complete_score"] == 1
    assert value["seals_authenticated_before_label_open"] is True
    assert value["test300_label_open_count"] == 1
    for key in [
        "shifted_learning_signal_score",
        "independent_generalization_score",
        "prospective_energy_increment_score",
        "span_localization_signal_score",
        "pure_cal_primary_fst_certified_alpha01_score",
    ]:
        data[key] = 1
    assert (
        a.build(work, data, checks, coverage, health, "date", {}, 1, "start")["verdict_class"]
        == "positive"
    )
    assert (
        a.build(work, data, [], coverage, health, "date", {}, 1, "start")["verdict_class"]
        == "disqualified"
    )


def test_replay_tamper(
    panel: dict[str, Any], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """SCENARIO-REPORT-9922-GATES: retained outcomes replay without vault IO."""
    work = panel["work"]
    a.open_labels(work)
    data = a.audit(work, panel["labels"])
    log = tmp_path / "gate.stdout"
    log.write_text("synthetic command evidence\n")
    log_ref = a.reference(log)
    value = a.build(
        work,
        data,
        [
            dict(
                name="synthetic_log",
                passed=True,
                stdout_reference=log_ref,
                stderr_reference=log_ref,
            )
        ],
        dict(percent_covered=0, excluded=0),
        dict(affects_gate=False),
        "date",
        {},
        1,
        "start",
    )
    path = tmp_path / "candidate.json"
    a.compact_json(path, value)
    monkeypatch.setattr(a, "authenticate", lambda root: deepcopy(work))
    assert a.replay(path)["passed"]
    value["milestone"] = "wrong"
    a.compact_json(path, value)
    assert not a.replay(path)["passed"]
    value["milestone"] = "2026.12.837"
    value["independent_generalization_score"] = 7
    a.compact_json(path, value)
    assert not a.replay(path)["passed"]
    assert not a.replay(tmp_path / "absent")["passed"]


def test_validation_orchestration(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """REQ-REPORT-9922-GATES: commands run and real statement analysis gates."""
    calls = []

    def run(name: str, argv: list[str], logs: Path, *, deadline: float = 600) -> dict[str, Any]:
        calls.append((name, argv))
        return dict(name=name, passed=True, timed_out=False, wall_time_s=0.1)

    class Tracer:
        def __init__(self, **kwargs: Any) -> None:
            pass

        def set_option(self, *args: Any) -> None:
            pass

        def load(self) -> None:
            pass

        def analysis2(self, path: str) -> tuple[Any, ...]:
            return path, [1], [], [], ""

    monkeypatch.setattr(a, "run", run)
    monkeypatch.setattr(a, "Coverage", Tracer)
    monkeypatch.setattr(a, "reference", lambda p: dict(path=str(p), sha256="fixture"))
    monkeypatch.setattr(a, "code_importers", lambda *args: ["tests/python/test_consumer.py"])
    checks, coverage = a.qualify(tmp_path)
    assert coverage["percent_covered"] == 100.0 and all(c["passed"] for c in checks)
    assert any("tests/python/test_consumer.py" in argv for _, argv in calls)
    monkeypatch.setattr(a, "verifier_check", lambda r: dict(r, max_severity=0))
    assert all(c["passed"] for c in a.artifact_checks(tmp_path / "x.json", tmp_path))
    health = a.health_run(tmp_path)
    assert health["affects_gate"] is False and len(health["ran"]) == 2


def test_main_and_cli(
    panel: dict[str, Any], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """REQ-REPORT-9922-GATES: candidate checks precede health and canonical write."""
    work = panel["work"]
    monkeypatch.setattr(a, "authenticate", lambda root: deepcopy(work))
    checks = [dict(name=n, passed=True) for n in sorted(a.REQUIRED)]
    monkeypatch.setattr(
        a, "qualify", lambda raw: (checks.copy(), dict(percent_covered=100.0, excluded=0))
    )
    monkeypatch.setattr(a, "artifact_checks", lambda *args: [])
    monkeypatch.setattr(a, "health_run", lambda raw: dict(affects_gate=False))
    out = tmp_path / "result.json"
    assert a.main(["--output", str(out)]) == 0
    assert a.main(["--output", str(out)]) == 0
    value = json.loads(out.read_bytes())
    assert value["tool_audit_complete_score"] == 1
    spans = list(value["phase_timings_s"].values())
    assert all(p["end_monotonic_ns"] >= p["start_monotonic_ns"] for p in spans)
    assert all(x["end_monotonic_ns"] <= y["start_monotonic_ns"] for x, y in zip(spans, spans[1:]))
    monkeypatch.setattr(a, "replay", lambda path: dict(passed=True))
    assert a.main(["--cold-replay", str(out)]) == 0
    monkeypatch.setattr(a, "main", lambda: 0)
    monkeypatch.setattr(sys, "argv", [str(a.ROOT / a.CLI)])
    with pytest.raises(SystemExit) as result:
        runpy.run_path(str(a.ROOT / a.CLI), run_name="__main__")
    assert result.value.code == 0


def test_utf8_and_scores() -> None:
    """REQ-REPORT-9922-SPANS: real byte mapping and strict effect bounds."""
    row = dict(answer="éabc")
    trace = dict(answer_byte_offsets=[[0, 1], [1, 2], [2, 3], [3, 4], [4, 5]])
    assert a.token_labels(row, trace, [dict(start=0, end=1)]).tolist() == [1, 1, 0, 0, 0]
    with pytest.raises(ValueError, match="span_bounds"):
        a.token_labels(row, trace, [dict(start=0, end=8)])
    fair = dict(auroc=dict(lower=0.1, upper=0.2), brier=dict(lower=-0.01, upper=0.1))
    online = [
        dict(
            treatment="adaptive_localized_energy",
            control="adaptive_probability_length_rich",
            **fair,
        )
    ]
    assert a.scientific_scores(fair, online)["prospective_energy_increment_score"] == 1
    assert a.scientific_scores(fair, online)["independent_generalization_score"] == 0
    fair["brier"]["upper"] = -0.001
    assert a.scientific_scores(fair, [])["prospective_energy_increment_score"] == 0
    assert a.scientific_scores(fair, [])["shifted_learning_signal_score"] == 0


def test_complete_science(panel: dict[str, Any]) -> None:
    """REQ-REPORT-9922-SCIENCE/CERT/DIAGNOSTICS: all frozen panels survive."""
    work, labels = panel["work"], panel["labels"]
    data = a.audit(work, labels)
    assert len(data["static_arm_metrics"]) == 17
    assert len(data["online_arm_metrics"]) == 7
    assert len(data["rows"]) == 300 and data["rows"] == data["per_unit_rows"]
    assert len(data["transfer_8source_metrics"]["sources"]) == 8
    assert data["token_span_localization_audit"]["hallucinated_item_count"] == 150
    assert set(data["length_tertile_slices"]) == {"short", "medium", "long"}
    assert data["category_slices"]["available"] is True
    assert set(data["category_slices"]["category"]) == set(a.CATEGORIES)
    assert set(data["category_slices"]["subcategory"]) == set(a.SUBCATEGORIES)
    assert set(a.TOOL_TYPES) <= set(data["tool_type_slices"])
    assert len(data["transfer_8source_metrics"]["arms"]) == 9
    assert "pure_cal240_dscp_test300" in data
    assert "pure_cal240_citeguard_window_ebh_test300" in data
    with pytest.raises(ValueError, match="label_support"):
        a.audit(work, {})
    for group in ["static_rows", "online_rows", "token_rows"]:
        bad = deepcopy(work)
        bad[group].append(bad[group][0])
        with pytest.raises(ValueError, match="support"):
            a.panels(bad)
    bad = deepcopy(work)
    bad["static_rows"][0]["arms"][a.PRIMARY]["probability"] = float("nan")
    with pytest.raises(ValueError, match="prediction"):
        a.panels(bad)


def test_token_metrics_scalar_reference() -> None:
    """SCENARIO-REPORT-9922-UTF8: tied windows keep answer order and real FDP."""
    y = np.array([1, 1] + [0] * 14)
    p = np.full(16, 0.5)
    windows = [dict(start=0, end=8, score=0.5), dict(start=8, end=16, score=0.5)]
    cell = a.token_statistics(p, y, windows)
    assert cell["token_auroc"] == 0.5 and cell["span_auroc"] == 0.5
    assert cell["top_1_span_precision"] == 1.0
    assert cell["top_1_span_coverage_f1"] == 0.4
    result = a.discovery_summary([0.0, 0.001, 0.5], [1, 0, 0], 0.05)
    assert result["discovery_count"] == 2 and result["false_discovery_count"] == 1
    assert result["empirical_fdp"] == 0.5 and result["guarantee_established"] is False
    with pytest.raises(ValueError, match="discovery_support"):
        a.discovery_summary([0.1], [0, 1], 0.05)


def test_primary_certificate_is_nonempty(panel: dict[str, Any]) -> None:
    """REQ-REPORT-9922-CERT: calibration alone never upgrades an empty or risky set."""
    work = panel["work"]
    policy = work["heads"]["policies"][a.PRIMARY]["fst_cp"]["targets"]["0.1"]
    policy.update(certified=True, threshold=1.0)
    for row in work["static_rows"]:
        row["arms"][a.PRIMARY]["fst_cp_accept"]["0.1"] = True
    ix = a.bootstrap_indices(np.array([0, 1] * 150), 10)
    assert (
        a.certification(work, np.zeros(300), ix)["pure_cal_primary_fst_certified_alpha01_score"]
        == 1
    )
    assert (
        a.certification(work, np.ones(300), ix)["pure_cal_primary_fst_certified_alpha01_score"] == 0
    )
    work["static_rows"][0]["arms"][a.PRIMARY]["fst_cp_accept"]["0.1"] = False
    with pytest.raises(ValueError, match="fst_mask_drift"):
        a.certification(work, np.zeros(300), ix)


def test_calibration_never_upgrades_null(panel: dict[str, Any]) -> None:
    """REQ-REPORT-9922-GATES: only measured matched primary contrasts confer gain."""
    work = panel["work"]
    a.open_labels(work)
    data = a.audit(work, panel["labels"])
    checks = [dict(name=n, passed=True) for n in sorted(a.REQUIRED)]
    coverage = dict(percent_covered=100.0, excluded=0)
    health = dict(affects_gate=False)
    for k in [
        "prospective_energy_increment_score",
        "independent_generalization_score",
        "span_localization_signal_score",
        "shifted_learning_signal_score",
    ]:
        data[k] = 0
    data["pure_cal_primary_fst_certified_alpha01_score"] = 1
    assert (
        a.build(work, data, checks, coverage, health, "date", {}, 1, "start")["verdict_class"]
        == "null"
    )
    data["shifted_learning_signal_score"] = 1
    assert (
        a.build(work, data, checks, coverage, health, "date", {}, 1, "start")["verdict_class"]
        == "positive"
    )


def test_window_families_and_all_matched_span_contrasts(panel: dict[str, Any]) -> None:
    """REQ-REPORT-9922-SPANS: all controls, cluster draws and empirical discoveries."""
    data = a.localization(panel["work"], panel["labels"])
    audit = data["token_span_localization_audit"]
    assert audit["hallucinated_item_count"] == 150
    assert len(audit["paired_within_item_contrasts"]) == 3
    assert set(audit["arms"]) == set(a.producer.TOKEN_FEATURES)
    for arm in audit["arms"].values():
        assert len(arm["within_document"]) == 300
        for method in ["pooled_window_bh", "pooled_window_ebh"]:
            assert arm[method]["family_size"] > 300
            assert 0 <= arm[method]["empirical_fdp"] <= 1
    selected = a.selected_discoveries([True, True, False], [1, 0, 0])
    assert selected["empirical_fdp"] == 0.5
    assert a.selected_discoveries([False], [0])["empirical_fdp"] == 0.0


def test_seed_override_and_taxonomy_missing_rejected(panel: dict[str, Any]) -> None:
    """REQ-REPORT-9922-SEALS/SLICES: preserve the exact operator seed and metadata."""
    assert a.SEED == 9914 and a.DRAWS == 20  # fixture reduces synthetic draws only
    labels = deepcopy(panel["labels"])
    labels[next(iter(labels))].pop("tool_type")
    with pytest.raises(ValueError, match="taxonomy"):
        a.audit(panel["work"], labels)
