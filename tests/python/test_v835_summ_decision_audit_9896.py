"""REQ-REPORT-9896: custody, paired science and milestone-only publication tests."""

from copy import deepcopy
import json
from pathlib import Path
import runpy
import sys
from typing import Any

import numpy as np
import pytest
from scipy.stats import rankdata

from carnot.reporting import summ_decision_audit_9896 as a


@pytest.fixture(scope="module")
def public_work() -> dict[str, Any]:
    """Only public sealed inputs are read; real evaluator labels stay closed."""
    return a.authenticate(a.ROOT)


@pytest.fixture
def panel(
    public_work: dict[str, Any], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> dict[str, Any]:
    """Synthetic labels exercise IO without accessing the actual TEST evaluator."""
    work = deepcopy(public_work)
    work["opening_marker"] = str(tmp_path / "opening.json")
    work["labels_opened"] = False
    monkeypatch.setattr(a, "DRAWS", 20)
    labels = {r["item_id"]: i % 2 for i, r in enumerate(work["test_rows"])}
    vault = tmp_path / "synthetic_labels.json"
    a.compact_json(vault, dict(rows=[dict(item_id=k, label=v) for k, v in labels.items()]))
    vault.chmod(0o444)
    work["label_reference"] = a.reference(vault)
    return dict(work=work, labels=labels)


def test_authentication_never_opens_evaluator(monkeypatch: pytest.MonkeyPatch) -> None:
    """SCENARIO-REPORT-9896-SEALS: all public seals precede label access."""
    original = Path.read_bytes

    def guard(path: Path) -> bytes:
        assert path.name != "evaluator_labels.json"
        return original(path)

    monkeypatch.setattr(Path, "read_bytes", guard)
    work = a.authenticate(a.ROOT)
    assert work["seals_authenticated"] and not work["labels_opened"]
    assert len(work["test_rows"]) == 300
    assert len(a.STATIC) == 15 and len(a.ONLINE) == 6
    assert len(work["source_references"]) >= 20
    bad = deepcopy(a.PINS)
    first = next(iter(bad))
    bad[first] = "sha256:wrong"
    monkeypatch.setattr(a, "PINS", bad)
    with pytest.raises(ValueError, match="hash"):
        a.authenticate(a.ROOT)


def test_one_shot_and_recovery(panel: dict[str, Any], monkeypatch: pytest.MonkeyPatch) -> None:
    """SCENARIO-REPORT-9896-SEALS: one read and durable retained-scalar replay."""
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


def test_panels_fail_closed(panel: dict[str, Any]) -> None:
    """SCENARIO-REPORT-9896-SEALS: exact support and finite probabilities matter."""
    work = panel["work"]
    for group in ("static_rows", "online_rows"):
        bad = deepcopy(work)
        bad[group].append(bad[group][0])
        with pytest.raises(ValueError, match="support"):
            a.panels(bad)
    bad = deepcopy(work)
    bad["static_rows"][0]["arms"][a.PRIMARY]["probability"] = float("nan")
    with pytest.raises(ValueError, match="prediction"):
        a.panels(bad)
    bad = deepcopy(work)
    bad["online_rows"][0]["block"] = 14
    with pytest.raises(ValueError, match="support"):
        a.panels(bad)
    with pytest.raises(ValueError, match="label_support"):
        a.audit(work, {})


def test_shared_bootstrap_scalar_reference() -> None:
    """SCENARIO-REPORT-9896-SCIENCE: tied ranks preserve shared paired draws."""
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


def test_score_boundaries() -> None:
    """SCENARIO-REPORT-9896-SCIENCE: same endpoint must beat both online controls."""

    def cell(t: str, c: str, au: float, br: float) -> dict[str, Any]:
        return dict(treatment=t, control=c, auroc=dict(lower=au), brier=dict(lower=br))

    bounds = [cell(a.PRIMARY, c, 0.1, 0.1) for c in a.CONTROLS]
    online = [cell("adaptive_localized_energy", c, 0.1, -0.1) for c in a.ONLINE_CONTROLS]
    absolute = {k: dict(accepted_count=2, accepted_error=0.0) for k in (a.PRIMARY, a.CONTROL)}
    scores = a.scientific_scores(absolute, bounds, online, np.array([0, 1] * 150))
    assert scores == dict(
        independent_generalization_score=1,
        prospective_energy_increment_score=1,
        shifted_learning_signal_score=1,
    )
    online[1]["auroc"]["lower"] = 0
    assert (
        a.scientific_scores(absolute, bounds, online, np.array([0, 1] * 150))[
            "shifted_learning_signal_score"
        ]
        == 0
    )
    bounds[0]["auroc"]["lower"] = 0
    scores = a.scientific_scores(absolute, bounds, online, np.array([0, 1] * 150))
    assert (
        scores["independent_generalization_score"] == 0
        and scores["prospective_energy_increment_score"] == 1
    )
    absolute[a.PRIMARY]["accepted_count"] = 0
    assert (
        a.scientific_scores(absolute, bounds, [], np.array([0, 1] * 150))[
            "independent_generalization_score"
        ]
        == 0
    )


def test_complete_science_and_sealed_masks(panel: dict[str, Any]) -> None:
    """REQ-REPORT-9896-CERT/DIAGNOSTICS: every arm, tertile and scope survives."""
    data = a.audit(panel["work"], panel["labels"])
    assert len(data["static_arm_metrics"]) == 15 and len(data["online_arm_metrics"]) == 6
    assert data["rows"] == data["per_unit_rows"] and len(data["rows"]) == 300
    assert len(data["transfer_6source_metrics"]["sources"]) == 6
    assert sum(s["sample_size"] for s in data["length_tertile_slices"].values()) == 300
    assert {
        c["shared_draws_checksum"]
        for c in data["paired_bootstrap_contrasts"] + data["online_bootstrap_contrasts"]
    } == {data["shared_draws_checksum"]}
    assert data["pure_cal_primary_fst_certified_alpha01_score"] == 0
    assert data["gap_oracle_distinct"]["cheap_executable_oracle_count"] == 0
    assert data["crc_feasibility_2606_29054"]["certification_claimed"] is False
    assert data["concor_grounding_margin_diagnostic"]["diagnostic_only"]
    for arm in data["pure_cal150_cfc_pac_test300"]["arms"].values():
        assert all(
            0 <= x <= 1 for group in arm["groups"].values() for x in group["accepted_coverage_ci95"]
        )
    bad = deepcopy(panel["work"])
    row = bad["static_rows"][0]["pure_arms"][a.PRIMARY]
    row["cfc_pac_accept"] = not row["cfc_pac_accept"]
    with pytest.raises(ValueError, match="cfc_mask"):
        a.audit(bad, panel["labels"])
    bad = deepcopy(panel["work"])
    row = bad["static_rows"][0]["pure_arms"][a.PRIMARY]
    row["citeguard_bh_accept"] = not row["citeguard_bh_accept"]
    with pytest.raises(ValueError, match="bh_mask"):
        a.audit(bad, panel["labels"])


def test_certified_nonempty_primary(panel: dict[str, Any]) -> None:
    """SCENARIO-REPORT-9896-CERT: full primary delta only; empty is never success."""
    work = panel["work"]
    y = np.array([panel["labels"][r["item_id"]] for r in work["test_rows"]])
    ix = a.bootstrap_indices(y, 10)
    policy = work["heads"]["lane_b_policies"][a.PRIMARY]["fst_cp_cal150"]["targets"]["0.1"]
    policy.update(threshold=1.0, certified=True)
    for row in work["static_rows"]:
        row["pure_arms"][a.PRIMARY]["selective_accept"]["fst_cp_cal150"]["0.1"] = True
    assert (
        a.certification(work, np.zeros(300), ix)["pure_cal_primary_fst_certified_alpha01_score"]
        == 1
    )
    assert a.certification(work, y, ix)["pure_cal_primary_fst_certified_alpha01_score"] == 0


def test_artifact_identity_and_gate_policy(panel: dict[str, Any]) -> None:
    """REQ-REPORT-9896-GATES: exact artifact identity is tested before publication."""
    work = panel["work"]
    a.open_labels(work)
    data = a.audit(work, panel["labels"])
    checks = [dict(name=n, passed=True) for n in sorted(a.REQUIRED)]
    coverage = dict(percent_covered=100.0, excluded=0)
    health = dict(
        ran=["unhealthy"], passed=[], failed=["unhealthy"], timeouts=[], affects_gate=False
    )
    value = a.build(work, data, checks, coverage, health, "20261206", {}, 1, "start")
    assert type(value["experiment_id"]) is int and value["experiment_id"] == 9896
    assert value["task_id"] == "exp9896-summ-decision-audit"
    assert value["milestone"] == "2026.12.835"
    assert value["gate_policy"] == "current_milestone_only_v1"
    assert value["summ_audit_complete_score"] == 1
    assert value["seals_authenticated_before_label_open"] is True
    assert value["test300_label_open_count"] == 1
    data["shifted_learning_signal_score"] = 1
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
    """SCENARIO-REPORT-9896-GATES: retained outcomes replay without vault IO."""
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
    value["milestone"] = "2026.12.835"
    value["independent_generalization_score"] = 7
    a.compact_json(path, value)
    assert not a.replay(path)["passed"]
    assert not a.replay(tmp_path / "absent")["passed"]


def test_validation_orchestration(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """REQ-REPORT-9896-GATES: commands run and real statement analysis gates."""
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
    """REQ-REPORT-9896-GATES: candidate checks precede health and canonical write."""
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
    assert value["summ_audit_complete_score"] == 1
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
