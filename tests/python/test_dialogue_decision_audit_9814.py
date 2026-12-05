"""REQ-REPORT-9814-SEALS/SCIENCE/REPORT/GATES: independent and adversarial checks."""

from copy import deepcopy
import json
from pathlib import Path
import runpy
import sys
from typing import Any

import numpy as np
import pytest
from scipy.stats import rankdata

from carnot.reporting import dialogue_decision_audit_9814 as a


@pytest.fixture
def panel(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> dict[str, Any]:
    """Synthetic labels keep tests from spending the real one-shot opening."""
    monkeypatch.setattr(a, "ROOT", tmp_path)
    monkeypatch.setattr(a, "DRAWS", 32)
    rows, static, online, labels = [], [], [], []
    for i in range(300):
        uid, y = f"u{i}", i % 3 == 0
        rows.append(dict(item_id=uid, answer_token_count=i + 1, static_role="TEST300"))
        labels.append(dict(item_id=uid, label=int(y)))
        arms = {
            arm: dict(probability=0.02 + 0.96 * y, decision="reject" if y else "accept")
            for arm in a.STATIC
        }
        arms["prevalence"] = dict(probability=0.5, decision="abstain")
        for arm in a.CONTROLS:
            arms[arm] = dict(probability=0.09 + 0.41 * ((i % 4) == 0), decision="accept")
        static.append(dict(item_id=uid, static_role="TEST300", arms=arms))
        for arm in a.ONLINE:
            online.append(
                dict(
                    item_id=uid,
                    arm=arm,
                    p_error=0.1 + 0.7 * y,
                    decision="reject" if y else "accept",
                    role="TEST300",
                    block=15,
                )
            )

    def save(name: str, value: Any) -> dict[str, Any]:
        p = tmp_path / name
        a.atomic_json(p, value)
        return a.reference(p)

    protocol = dict(
        calibration=dict(accept_lte=0.1, reject_gte=0.9),
        cross_dataset_transfer=dict(targets=[0.1, 0.2, 0.4], target_certificate_claimed=False),
        bootstrap=dict(
            draws=10000,
            seed=9804,
            sample_size=300,
            replacement=True,
            quantile_method="linear",
            shared_draws_across_arms=True,
            tail=0.025,
        ),
    )
    roster = save("roster.json", dict(rows=rows))
    proto = save("protocol.json", protocol)
    seal = save("cohort-seal.json", dict(public_roster_reference=roster, protocol_reference=proto))
    vault = save("evaluator_labels.json", dict(rows=labels))
    cohort = dict(
        dialogue_cohort_authority_ready_score=1,
        evaluator_labels_unopened=True,
        public_roster_reference=roster,
        seal_reference=seal,
        preregistered_protocol=protocol,
        evaluator_labels_reference=vault,
    )
    cr = save("cohort.json", cohort)
    view = save("view.json", dict(rows=rows))
    admission = dict(
        dialogue_admission_ready_score=1,
        label_access_count=0,
        source_references=[cr],
        static_feature_view_reference=view,
        online_stream_view_reference=view,
    )
    ar = save("admission.json", admission)
    heads = save("heads.json", dict(arms=a.STATIC))
    sr = save("static.json", dict(rows=static, fitted_heads_reference=heads))
    full = save("full.json", dict(rows=static + [dict(item_id=f"train{i}") for i in range(600)]))
    ss = save(
        "static-seal.json",
        dict(
            test300_labels_accessed=False,
            test_item_count=300,
            full_item_count=900,
            test_prediction_reference=sr,
            full_prediction_reference=full,
            fitted_heads_reference=heads,
        ),
    )
    os = save("online-seal.json", dict(rows=online, test300_labels_accessed=False))
    shadows = {
        f"v{v}_shadows": dict(
            non_interfering=True,
            affects_predictions=False,
            affects_updates=False,
            learner_state_hash_before="same",
            learner_state_hash_after="same",
            tracks=[],
        )
        for v in range(825, 830)
    }
    producers = [
        cohort,
        admission,
        dict(
            test300_labels_accessed=False,
            dialogue_static_predictions_ready_score=1,
            prediction_seal_reference=ss,
            test_prediction_reference=sr,
            full_prediction_reference=full,
            fitted_heads_reference=heads,
            scrc_cal150_certification_2512_12844=dict(
                arms={
                    arm: dict(
                        targets={
                            str(alpha): dict(threshold=None, certified=False)
                            for alpha in (0.1, 0.2, 0.4)
                        }
                    )
                    for arm in a.STATIC
                }
            ),
            source_references=[cr, ar],
        ),
        dict(
            test300_labels_accessed=False,
            dialogue_online_predictions_ready_score=1,
            online_prediction_seal_reference=os,
            fitted_online_heads_reference=heads,
            source_references=[cr, ar],
            **shadows,
        ),
    ]
    pins = {"cohort.json": cr["sha256"], "admission.json": ar["sha256"]}
    for name, value in zip(["static-producer.json", "online-producer.json"], producers[2:]):
        pins[name] = save(name, value)["sha256"]
    monkeypatch.setattr(a, "PINS", pins)
    return dict(
        producers=producers,
        rows=rows,
        static=static,
        online=online,
        labels={r["item_id"]: r["label"] for r in labels},
        save=save,
    )


def test_authentication_and_one_open(
    panel: dict[str, Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    """SCENARIO-REPORT-9814-SEALS: authentication never reads evaluator bytes."""
    observed = []
    original = Path.read_bytes

    def spy(path: Path) -> bytes:
        if path.name == "evaluator_labels.json":
            observed.append(path)
        return original(path)

    monkeypatch.setattr(Path, "read_bytes", spy)
    work = a.authenticate(a.ROOT)
    assert observed == []
    labels = a.open_labels(work)
    assert labels == panel["labels"] and len(observed) == 1
    assert work["authentication_monotonic_ns"] < work["label_open_monotonic_ns"]
    retained = {k: work[k] for k in ("opening_receipt_reference", "opened_labels_reference")}
    assert a.restore_labels(a.authenticate(a.ROOT), retained) == labels
    assert len(observed) == 1
    with pytest.raises(ValueError, match="already_opened"):
        a.open_labels(work)
    with pytest.raises(ValueError, match="already_opened"):
        a.open_labels(a.authenticate(a.ROOT))
    work["seals_authenticated"] = False
    with pytest.raises(ValueError, match="authentication"):
        a.open_labels(work)


@pytest.mark.parametrize(
    "index,key,value",
    [
        (1, "dialogue_admission_ready_score", 0),
        (2, "test300_labels_accessed", True),
        (3, "test300_labels_accessed", True),
        (2, "dialogue_static_predictions_ready_score", 0),
        (3, "dialogue_online_predictions_ready_score", 0),
    ],
)
def test_authentication_rejects_exposure(
    panel: dict[str, Any], index: int, key: str, value: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    """SCENARIO-REPORT-9814-SEALS: rehashed upstream exposure still fails."""
    name = list(a.PINS)[index]
    changed = deepcopy(panel["producers"][index])
    changed[key] = value
    ref = panel["save"](name, changed)
    monkeypatch.setitem(a.PINS, name, ref["sha256"])
    with pytest.raises(ValueError):
        a.authenticate(a.ROOT)
    assert not (a.ROOT / "results/raw" / a.NAME / "one_shot_opening.json").exists()


def test_metrics_and_bootstrap() -> None:
    """SCENARIO-REPORT-9814-SCIENCE: tied ranks and paired CIs match a slow oracle."""
    y = np.array([0, 1, 0, 1, 1, 0])
    t = np.array([0.1, 0.8, 0.1, 0.6, 0.8, 0.3])
    c = np.array([0.3, 0.6, 0.4, 0.5, 0.7, 0.6])
    ids = a.bootstrap_indices(y, 91)
    out = a.bootstrap(t, c, y, ids)
    slow_auc, slow_brier = [], []
    for ix in ids:
        yy = y[ix]
        n1 = yy.sum()
        n0 = len(yy) - n1
        auc = lambda p: (rankdata(p)[yy == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)
        slow_auc.append(auc(t[ix]) - auc(c[ix]))
        slow_brier.append(np.mean((c[ix] - yy) ** 2 - (t[ix] - yy) ** 2))
    assert out["auroc"]["ci95"] == pytest.approx(
        np.quantile(slow_auc, [0.025, 0.975], method="linear")
    )
    assert out["brier"]["ci95"] == pytest.approx(
        np.quantile(slow_brier, [0.025, 0.975], method="linear")
    )
    assert np.array_equal(ids, a.bootstrap_indices(y, 91))
    assert a.metrics(t, y, ["abstain"] * 6)["accepted_error"] == "undefined_no_accepted_items"
    assert a.metrics([0.2, 0.3], [0, 0], ["accept"] * 2)["auroc"] == "undefined_single_class"
    for p, yy in [([], []), ([2], [0]), ([float("nan")], [0]), ([0.1], [2])]:
        with pytest.raises(ValueError):
            a.metrics(p, yy, ["accept"] * len(p))
    with pytest.raises(ValueError):
        a.bootstrap_indices(np.zeros(3), 2)
    with pytest.raises(ValueError):
        a.bootstrap(t, c[:-1], y, ids)


def test_scientific_gates_and_rows(panel: dict[str, Any], monkeypatch: pytest.MonkeyPatch) -> None:
    """SCENARIO-REPORT-9814-SCIENCE/REPORT: every gate operand matters."""
    work = a.authenticate(a.ROOT)
    data = a.audit(work, panel["labels"])
    assert len(data["rows"]) == 300 and data["rows"] == data["per_unit_rows"]
    assert data["prospective_energy_increment_score"] == 1
    assert data["independent_generalization_score"] == 1
    assert len(data["paired_bootstrap_contrasts"]) == 7
    assert len(data["online_bootstrap_contrasts"]) == 6
    assert sum(s["sample_size"] for s in data["length_tertile_slices"].values()) == 300
    assert all(len(r["static"]) == 10 for r in data["rows"])
    assert len(data["deferred_reference_leads"]) == 12
    for r in work["static_rows"]:
        r["arms"][a.PRIMARY]["decision"] = "abstain"
    assert a.audit(work, panel["labels"])["prospective_energy_increment_score"] == 0
    bounds = deepcopy(data["paired_bootstrap_contrasts"])
    metrics = deepcopy(data["static_arm_metrics"])
    assert a.energy_signal(metrics, bounds)
    assert not a.energy_signal(metrics, [])
    bounds[0]["auroc"]["lower"] = 0
    assert not a.energy_signal(metrics, bounds)
    bounds[0]["auroc"]["lower"] = 1
    metrics[a.PRIMARY]["accepted_error"] = 1
    assert not a.energy_signal(metrics, bounds)
    metrics[a.PRIMARY]["accepted_count"] = 0
    assert not a.energy_signal(metrics, bounds)
    with pytest.raises(ValueError, match="label_support"):
        a.audit(work, {})
    with pytest.raises(ValueError, match="hash"):
        a.read(dict(path=str(a.ROOT / "roster.json"), sha256="bad"))


def test_support_tampering(panel: dict[str, Any]) -> None:
    """SCENARIO-REPORT-9814-SEALS: duplicated and missing predictions cannot pair."""
    work = a.authenticate(a.ROOT)
    for key in ("static_rows", "online_rows"):
        changed = deepcopy(work)
        changed[key].pop()
        with pytest.raises(ValueError):
            a.panels(changed)
    changed = deepcopy(work)
    changed["static_rows"][0]["static_role"] = "TRAIN450"
    with pytest.raises(ValueError):
        a.panels(changed)
    changed = deepcopy(work)
    changed["online_rows"][0]["p_error"] = 2
    with pytest.raises(ValueError):
        a.panels(changed)


def test_crc_empty_and_nonempty() -> None:
    """SCENARIO-REPORT-9814-REPORT: zero-support diagnostics stay explicit."""
    diagram = a.crc_phase(np.array([0, 1, 0]), np.array([0.05, 0.4, 0.8]))
    assert diagram["descriptive_only"] and not diagram["affects_gate"]
    assert len(diagram["cells"]) == 20
    assert all(cell["sample_size"] >= 0 for cell in diagram["cells"])
    empty = a.crc_phase(np.ones(3), np.ones(3))
    assert empty["cells"][0]["hoeffding_upper"] == 1


def test_build_replay_and_main(
    panel: dict[str, Any], monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """SCENARIO-REPORT-9814-GATES: replay rejects drift without evaluator IO."""
    actual_root = Path(a.__file__).resolve().parents[3]
    monkeypatch.setattr(a, "OWNED", [str(actual_root / p) for p in a.OWNED])
    monkeypatch.setattr(a, "TEST", str(actual_root / a.TEST))
    work = a.authenticate(a.ROOT)
    labels = a.open_labels(work)
    checks = [
        dict(name=n, passed=True, stdout_reference=a.reference(tmp_path / "roster.json"))
        for n in a.REQUIRED
    ]
    coverage = dict(percent_covered=100.0, excluded=0)
    monkeypatch.setattr(a, "qualify", lambda raw: (deepcopy(checks), coverage))
    health = dict(
        ran=[dict(name="repository_health", passed=True)],
        passed=[],
        failed=[],
        timeouts=[],
        wall_time_s=0,
        affects_gate=False,
    )
    monkeypatch.setattr(a, "health_run", lambda raw: health)
    monkeypatch.setattr(a, "run", lambda name, *args, **kw: dict(name=name, passed=True))
    monkeypatch.setattr(a, "verifier_check", lambda r: r)
    data = a.audit(work, labels)
    value = a.build(work, data, checks, coverage, health, "20261204", 1.0, {"a": 1.0}, 1)
    path = tmp_path / "result.json"
    a.atomic_json(path, value)
    assert (
        value["authentication_monotonic_timestamp_ns"] < value["label_open_monotonic_timestamp_ns"]
    )
    assert a.replay(path)["passed"]
    value["rows"][0]["label"] ^= 1
    a.atomic_json(path, value)
    assert not a.replay(path)["passed"]
    value = a.build(work, data, [], coverage, health, "20261204", 1.0, {}, 1)
    assert value["dialogue_audit_complete_score"] == 0 and value["verdict_class"] == "disqualified"
    assert not a.replay(tmp_path / "missing.json")["passed"]
    monkeypatch.setattr(a, "authenticate", lambda root: work)
    monkeypatch.setattr(a, "open_labels", lambda w: labels)
    monkeypatch.setattr(a, "replay", lambda p: dict(passed=True))
    assert a.main(["--date", "20261204", "--output", str(path)]) == 0
    assert a.main(["--resume", str(path), "--output", str(tmp_path / "resumed.json")]) == 0
    resumed = json.loads(path.read_bytes())
    resumed["health_run"]["ran"] = []
    a.atomic_json(path, resumed)
    a.atomic_json(tmp_path / "health/repository_health.receipt.json", dict(passed=False))
    assert a.main(["--resume", str(path), "--output", str(tmp_path / "recovered.json")]) == 0
    assert a.main(["--cold-replay", str(path)]) == 0
    monkeypatch.setattr(a, "replay", lambda p: dict(passed=False))
    assert a.main(["--cold-replay", str(path)]) == 1
    monkeypatch.setattr(a, "main", lambda argv=None: 0)
    with pytest.raises(SystemExit) as exc:
        runpy.run_path(str(actual_root / a.CLI), run_name="__main__")
    assert exc.value.code == 0


def test_qualification_and_health(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """SCENARIO-REPORT-9814-GATES: historical failures never enter readiness."""
    calls = []

    def fake_run(name: str, argv: list[str], raw: Path, **kwargs: Any) -> dict[str, Any]:
        calls.append((name, argv))
        return dict(
            name=name,
            passed=name != "repository_health",
            timed_out=name == "repository_health",
            duration_s=0.1,
        )

    monkeypatch.setattr(a, "run", fake_run)
    monkeypatch.setattr(a, "code_importers", lambda *args: ["tests/python/consumer.py"])

    class Tracer:
        def __init__(self, **kwargs: Any) -> None:
            pass

        def set_option(self, *args: Any) -> None:
            pass

        def load(self) -> None:
            pass

        def analysis2(self, path: str) -> Any:
            return path, [1, 2], [], [], ""

    monkeypatch.setattr(a, "Coverage", Tracer)
    checks, coverage = a.qualify(tmp_path)
    assert coverage["percent_covered"] == 100
    assert not next(c for c in checks if c["name"] == "zero_preexisting_importers")["passed"]
    assert "tests/python/consumer.py" in calls[0][1]
    health = a.health_run(tmp_path)
    assert health["failed"] == ["repository_health"]
    assert health["timeouts"] == ["repository_health"] and not health["affects_gate"]
    monkeypatch.setattr(
        a,
        "run",
        lambda *args, **kwargs: dict(name=args[0], passed=True, timed_out=False, duration_s=0),
    )
    assert "repository_health" in a.health_run(tmp_path)["passed"]
    out = tmp_path / "health.stdout"
    out.write_text("historical failure")
    receipt = dict(
        name="repository_health",
        passed=False,
        timed_out=True,
        duration_s=600,
        stdout_path=str(out),
        stdout_sha256=a.sha256_file(out),
        stderr_path=str(out),
        stderr_sha256=a.sha256_file(out),
    )
    a.atomic_json(tmp_path / "repository_health.receipt.json", receipt)
    assert a.health_run(tmp_path)["wall_time_s"] == 600
    out.write_text("tampered")
    with pytest.raises(ValueError, match="health_receipt_log_drift"):
        a.health_run(tmp_path)


def test_redraw_scrc_and_online_operands(panel: dict[str, Any]) -> None:
    """SCENARIO-REPORT-9814-SCIENCE/REPORT: all score bounds remain strict."""
    draws = a.bootstrap_indices(np.array([0, 1]), 80)
    assert np.all(np.ptp(np.array([0, 1])[draws], axis=1) == 1)
    work = a.authenticate(a.ROOT)
    static, _ = a.panels(work)
    y = np.array([panel["labels"][r["item_id"]] for r in work["test_rows"]])
    targets = work["static"]["scrc_cal150_certification_2512_12844"]["arms"]
    targets[a.PRIMARY]["targets"]["0.1"] = dict(threshold=0.99, certified=True)
    summary = a.scrc_summary(work, static, y)
    assert summary["arms"][a.PRIMARY]["0.1"]["risk_violation"] is True
    assert summary["arms"][a.PRIMARY]["0.1"]["accepted_count"] == 300
    static[a.PRIMARY][0]["scrc_accept"] = {"0.1": False}
    with pytest.raises(ValueError, match="mask_drift"):
        a.scrc_summary(work, static, y)
    del static[a.PRIMARY][0]["scrc_accept"]
    for row in work["online_rows"]:
        if row["arm"] in ("frozen_general_prior", "adaptive_probability_length_rich"):
            row["p_error"] = 0.5
    data = a.audit(work, panel["labels"])
    assert data["shifted_learning_signal_score"] == 1
    assert set(data["online_arm_signal"]) == set(a.ADAPTIVE_ENERGY)
    assert all(data["online_arm_signal"].values())
    for row in work["online_rows"]:
        if row["arm"] in a.ADAPTIVE_ENERGY:
            row["decision"] = "abstain"
    assert a.audit(work, panel["labels"])["shifted_learning_signal_score"] == 0


def test_verdict_conjunction(panel: dict[str, Any], monkeypatch: pytest.MonkeyPatch) -> None:
    """SCENARIO-REPORT-9814-GATES: one zero score always forces a null verdict."""
    actual_root = Path(a.__file__).resolve().parents[3]
    monkeypatch.setattr(a, "OWNED", [str(actual_root / p) for p in a.OWNED])
    monkeypatch.setattr(a, "TEST", str(actual_root / a.TEST))
    work = a.authenticate(a.ROOT)
    a.open_labels(work)
    data = a.audit(work, panel["labels"])
    checks = [dict(name=n, passed=True) for n in a.REQUIRED]
    coverage = dict(percent_covered=100.0, excluded=0)
    scores = [
        "prospective_energy_increment_score",
        "independent_generalization_score",
        "shifted_learning_signal_score",
    ]
    for key in scores:
        data[key] = 1
    health = dict(ran=["failed history"], failed=["failed history"], affects_gate=False)
    assert (
        a.build(work, data, checks, coverage, health, "20261205", 1.0, {}, 1)["verdict_class"]
        == "positive"
    )
    for key in scores:
        data[key] = 0
        value = a.build(work, data, checks, coverage, health, "20261205", 1.0, {}, 1)
        assert value["verdict_class"] == "null"
        assert value["dialogue_audit_complete_score"] == 1
        data[key] = 1
    checks[0]["passed"] = False
    assert (
        a.build(work, data, checks, coverage, health, "20261205", 1.0, {}, 1)[
            "dialogue_audit_complete_score"
        ]
        == 0
    )


def test_score_boundaries(panel: dict[str, Any], monkeypatch: pytest.MonkeyPatch) -> None:
    """SCENARIO-REPORT-9814-SCIENCE: prevalence and online AUROC cannot be waived."""
    work = a.authenticate(a.ROOT)
    original = a.bootstrap

    def controlled(t: Any, c: Any, y: Any, ids: Any) -> dict[str, Any]:
        result = original(t, c, y, ids)
        result["auroc"]["lower"] = 0.01
        result["brier"]["lower"] = 0.01
        if np.all(np.asarray(c) == 0.5):
            result["brier"]["lower"] = 0.0
        return result

    monkeypatch.setattr(a, "bootstrap", controlled)
    data = a.audit(work, panel["labels"])
    assert data["prospective_energy_increment_score"] == 1
    assert data["independent_generalization_score"] == 0
    for row in work["online_rows"]:
        if row["arm"] in ("frozen_general_prior", "adaptive_probability_length_rich"):
            row["p_error"] = 0.5
    assert a.audit(work, panel["labels"])["shifted_learning_signal_score"] == 0
