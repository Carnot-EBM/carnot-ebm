"""REQ-REPORT-9883: synthetic custody, science, certification and gate checks."""

from copy import deepcopy
import json
from pathlib import Path
import runpy
import sys
from typing import Any

import numpy as np
import pytest
from scipy.stats import rankdata

from carnot.reporting import gsmplus_decision_audit_9883 as a


@pytest.fixture
def panel(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> dict[str, Any]:
    """Exercise real hash joins and one-shot reads using only synthetic labels."""
    monkeypatch.setattr(a, "ROOT", tmp_path)
    monkeypatch.setattr(a, "DRAWS", 24)
    rows, static, online, labels = [], [], [], {}
    methods = a.METHODS + a.PURE_METHODS
    policies = {}
    for arm in a.STATIC:
        policies[arm] = {
            m: dict(
                targets={
                    str(x): dict(
                        threshold=None if x == 0.1 else 0.5,
                        certified=x != 0.1,
                        baseline_threshold=None if x == 0.1 else 0.4,
                        deploy=[False] * 101 if x == 0.1 else [j <= 50 for j in range(101)],
                    )
                    for x in a.ALPHAS
                }
            )
            for m in methods
        }
        policies[arm]["cal150_touched_before_cert"] = False
        policies[arm]["sampling_assumptions_established"] = False
    for i in range(300):
        uid, y = f"u{i:03}", i % 2
        labels[uid] = y
        rows.append(
            dict(
                item_id=uid,
                seed_question_sha256=uid,
                answer_token_count=i + 1,
                perturbation_type=a.CATEGORIES[i % 5],
                static_role="TEST300",
            )
        )
        arms = {}
        for arm in a.STATIC:
            p = (
                0.08 + 0.6 * (i % 3 == 0)
                if arm in [a.CONTROL, "energy_donor", "legacy_raw_energy"]
                else 0.02 + 0.96 * y
            )
            if arm == "length_only":
                p = 0.5
            arms[arm] = dict(
                probability=p,
                raw_logit=float(np.log(p / (1 - p))),
                decision="accept" if p <= 0.1 else "abstain",
                selective_accept={
                    m: {str(x): x != 0.1 and p <= 0.5 for x in a.ALPHAS} for m in methods
                },
            )
        static.append(dict(item_id=uid, static_role="TEST300", arms=arms, pure_arms=deepcopy(arms)))
        for arm in a.ONLINE:
            p = 0.02 + 0.96 * y if arm == "adaptive_localized_energy" else 0.15 + 0.5 * (i % 3 == 0)
            online.append(
                dict(
                    item_id=uid,
                    arm=arm,
                    role="TEST300",
                    block=15,
                    p_error=p,
                    decision="accept" if p <= 0.1 else "abstain",
                )
            )

    def save(name: str, value: Any) -> dict[str, Any]:
        path = tmp_path / name
        a.atomic_json(path, value)
        return a.reference(path)

    protocol = dict(
        primary=a.PRIMARY,
        comparator=a.CONTROL,
        bootstrap=dict(
            draws=10000,
            seed=9875,
            paired=True,
            sample_size=300,
            replacement=True,
            quantile_method="linear",
            shared_draws_across_arms=True,
            tail=0.025,
        ),
        cross_dataset_transfer={},
    )
    roster = save("roster.json", dict(rows=rows))
    proto = save(
        "protocol.json",
        dict(protocol, gate_policy=a.POLICY, phase_timings_s={}, runner_identity={}),
    )
    seal = save("public-seal.json", dict(public_roster_reference=roster, protocol_reference=proto))
    vault = save(
        "evaluator_labels.json", dict(rows=[dict(item_id=k, label=v) for k, v in labels.items()])
    )
    Path(vault["path"]).chmod(0o444)
    cohort = dict(
        gsmplus_cohort_authority_ready_score=1,
        evaluator_labels_unopened=True,
        public_roster_reference=roster,
        seal_reference=seal,
        preregistered_protocol=protocol,
        target_model=dict(hf_id="pinned", sha256="sha256:fixture", inference_invoked=False),
        evaluator_labels_reference=vault,
    )
    cr = save("cohort.json", cohort)
    heads = save("heads.json", dict(lane_a_policies=policies, lane_b_policies=deepcopy(policies)))
    test = save("test.json", dict(rows=static, fitted_heads_reference=heads))
    full_rows = [dict(item_id=f"train{i}") for i in range(600)] + static
    full = save("full.json", dict(rows=full_rows))
    refs = dict(
        test_prediction_reference=test, full_prediction_reference=full, fitted_heads_reference=heads
    )
    ss = save(
        "static-seal.json",
        dict(
            **refs,
            test300_label_access_count=0,
            evaluator_vault_opened=True,
            test300_labels_accessed=False,
            access_audit=[],
            cal150_touched_before_pure_cert=False,
            full_item_count=900,
            test_item_count=300,
            source_references={"authority": cr, "public_seal": seal},
            evaluator_labels_reference=vault,
            payload_sha256=a.canonical_hash(refs),
        ),
    )
    online_ref = save("online-test.json", dict(rows=online))
    osr = save(
        "online-seal.json",
        dict(
            rows=online,
            test300_label_access_count=0,
            test300_labels_accessed=False,
            heads_reference=heads,
            checkpoint_references=[],
            prediction_reference=online_ref,
        ),
    )
    sp = dict(
        **refs,
        gsmplus_static_predictions_ready_score=1,
        test300_labels_accessed=False,
        test300_label_access_count=0,
        prediction_seal_reference=ss,
        source_references={"authority": cr, "public_seal": seal},
        cal150_touched_before_pure_cert=False,
        evaluator_vault_opened=True,
        access_audit=[],
    )
    op = dict(
        gsmplus_online_predictions_ready_score=1,
        test300_labels_accessed=False,
        test300_label_access_count=0,
        online_prediction_seal_reference=osr,
        fitted_online_heads_reference=heads,
        source_references=[cr],
    )
    monkeypatch.setattr(
        a,
        "PINS",
        {
            "cohort.json": cr["sha256"],
            "static-producer.json": save("static-producer.json", sp)["sha256"],
            "online-producer.json": save("online-producer.json", op)["sha256"],
        },
    )
    a.PINS["admission.json"] = save(
        "admission.json", dict(gsmplus_admission_ready_score=1, label_access_count=0)
    )["sha256"]
    monkeypatch.setattr(a, "LABEL_PIN", vault["sha256"])
    for path in [*a.OWNED, a.TEST]:
        dest = tmp_path / path
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_text("# fixture\n")
    features = []
    for i, row in enumerate(rows):
        features.append(
            dict(row, features=dict(pacr=dict(conditional_slope=i / 300, ctx_slope=-i / 600)))
        )
    training = [dict(item_id=f"train{i}", answer_token_count=i + 1) for i in range(450)]
    view = save("features.json", dict(splits=dict(TRAIN450=training, TEST300=features)))
    admission = dict(
        gsmplus_admission_ready_score=1,
        label_access_count=0,
        evaluator_vault_opened=False,
        static_view_reference=view,
    )
    a.PINS["admission.json"] = save("admission.json", admission)["sha256"]
    for i, row in enumerate(full_rows[:450]):
        row["arms"] = {arm: dict(raw_logit=float(i % 3)) for arm in a.STATIC}
    full = save("full.json", dict(rows=full_rows))
    sp["full_prediction_reference"] = full
    refs["full_prediction_reference"] = full
    ss_value = a.read(ss)
    sp["access_audit"] = ss_value["access_audit"] = [
        dict(phase="frozen"),
        dict(label_item_ids=["train0"]),
    ]
    ss_value.update(full_prediction_reference=full, payload_sha256=a.canonical_hash(refs))
    sp["prediction_seal_reference"] = save("static-seal.json", ss_value)
    a.PINS["static-producer.json"] = save("static-producer.json", sp)["sha256"]
    return dict(labels=labels, save=save, static=static, online=online, producers=[cohort, sp, op])


def test_custody(panel: dict[str, Any], monkeypatch: pytest.MonkeyPatch) -> None:
    """SCENARIO-REPORT-9883-SEALS: one real read follows authentication."""
    observed = []
    original = Path.read_bytes

    def spy(path: Path) -> bytes:
        if path.name == "evaluator_labels.json":
            observed.append(path)
        return original(path)

    monkeypatch.setattr(Path, "read_bytes", spy)
    work = a.authenticate(a.ROOT)
    assert not observed
    assert a.open_labels(work) == panel["labels"]
    assert len(observed) == 1
    value = {k: work[k] for k in ("opened_labels_reference", "opening_receipt_reference")}
    assert a.restore_labels(a.authenticate(a.ROOT), value) == panel["labels"]
    assert len(observed) == 1
    for candidate in [work, a.authenticate(a.ROOT)]:
        with pytest.raises(ValueError, match="already_opened"):
            a.open_labels(candidate)
    work["seals_authenticated"] = False
    with pytest.raises(ValueError, match="authentication"):
        a.open_labels(work)
    assert work["authentication_monotonic_ns"] < work["label_open_monotonic_ns"]


def test_tampered_upstream(panel: dict[str, Any]) -> None:
    """SCENARIO-REPORT-9883-SEALS: pinned upstream bytes cannot drift."""
    path = a.ROOT / "static-producer.json"
    path.write_text("{}")
    with pytest.raises(ValueError):
        a.authenticate(a.ROOT)


def test_science(panel: dict[str, Any]) -> None:
    """SCENARIO-REPORT-9883-SCIENCE: complete panels and fixed slices survive."""
    result = a.audit(a.authenticate(a.ROOT), panel["labels"])
    assert len(result["static_arm_metrics"]) == 14
    assert len(result["online_arm_metrics"]) == 6
    assert result["rows"] == result["per_unit_rows"] and len(result["rows"]) == 300
    assert result["prospective_energy_increment_score"] == 1
    assert result["independent_generalization_score"] == 1
    assert result["shifted_learning_signal_score"] == 1
    assert {r["shared_draws_checksum"] for r in result["paired_bootstrap_contrasts"]} == {
        result["shared_draws_checksum"]
    }
    assert (
        sum(v["sample_size"] for v in result["cold_length_tertile_slices"]["tertiles"].values())
        == 300
    )
    assert set(result["per_perturbation_slices"]) == set(a.CATEGORIES)
    assert sum(v["sample_size"] for v in result["per_perturbation_slices"].values()) == 300
    assert len(result["transfer_5source_metrics"]["sources"]) == 5
    assert result["pacr_diagnostic_slice"]["affects_gate"] is False
    cold = result["cold_length_tertile_slices"]
    assert cold["residualizer_fit_role"].startswith("TRAIN450")
    assert len(cold["per_unit"]) == 300
    assert set(cold["residual_arm_metrics"]) == {a.PRIMARY, a.CONTROL}
    assert all(
        set(s["residual_arm_metrics"]) == {a.PRIMARY, a.CONTROL} for s in cold["tertiles"].values()
    )
    assert result["cct_transfer_calibration_diagnostic_2609_10737"]["labels_used"] == 0
    assert {c["control"] for c in result["online_bootstrap_contrasts"]} >= set(a.ONLINE) - {
        "adaptive_localized_energy"
    }
    assert result["crc_feasibility_2606_29054"]["certification_claimed"] is False


def test_bootstrap_scalar_reference() -> None:
    """SCENARIO-REPORT-9883-SCIENCE: tied AUROCs use shared independent draws."""
    y = np.array([0, 1, 0, 1])
    t = np.array([0.1, 0.8, 0.2, 0.8])
    c = np.array([0.2, 0.1, 0.2, 0.9])
    ix = a.bootstrap_indices(y, 40)
    assert np.array_equal(ix, a.bootstrap_indices(y, 40))
    result = a.bootstrap(t, c, y, ix)

    def auc(p: Any, yy: Any) -> float:
        n = yy.sum()
        return float((rankdata(p)[yy == 1].sum() - n * (n + 1) / 2) / (n * (len(yy) - n)))

    av = [auc(t[j], y[j]) - auc(c[j], y[j]) for j in ix]
    bv = [np.mean((c[j] - y[j]) ** 2 - (t[j] - y[j]) ** 2) for j in ix]
    assert result["auroc"]["ci95"] == pytest.approx(
        np.quantile(av, [0.025, 0.975], method="linear")
    )
    assert result["brier"]["ci95"] == pytest.approx(
        np.quantile(bv, [0.025, 0.975], method="linear")
    )
    with pytest.raises(ValueError):
        a.bootstrap_indices([1, 1], 2)
    with pytest.raises(ValueError):
        a.bootstrap([0.1], [0.1], [0, 1], ix)


def test_fail_closed(panel: dict[str, Any]) -> None:
    """SCENARIO-REPORT-9883-SEALS/REPORT: malformed panels and masks fail."""
    work = a.authenticate(a.ROOT)
    bad = deepcopy(work)
    bad["static_rows"].append(bad["static_rows"][0])
    with pytest.raises(ValueError):
        a.panels(bad)
    bad = deepcopy(work)
    bad["online_rows"][0]["block"] = 14
    with pytest.raises(ValueError):
        a.panels(bad)
    bad = deepcopy(work)
    bad["static_rows"][0]["arms"][a.PRIMARY]["probability"] = float("nan")
    with pytest.raises(ValueError):
        a.panels(bad)
    bad = deepcopy(work)
    bad["static_rows"][0]["arms"][a.PRIMARY]["selective_accept"][a.METHODS[0]]["0.2"] = False
    with pytest.raises(ValueError, match="mask"):
        a.audit(bad, panel["labels"])
    with pytest.raises(ValueError, match="label_support"):
        a.audit(work, {})


def test_primary_boundaries(panel: dict[str, Any]) -> None:
    """SCENARIO-REPORT-9883-SCIENCE: strict CI, acceptance and risk guard the primary."""
    absolute = {
        a.PRIMARY: dict(accepted_count=2, accepted_error=0.1),
        a.CONTROL: dict(accepted_count=3, accepted_error=0.2),
    }
    contrast = dict(auroc=dict(lower=0.01), brier=dict(lower=0.01))
    assert a.primary_signal(absolute, contrast)
    for key in ["auroc", "brier"]:
        bad = deepcopy(contrast)
        bad[key]["lower"] = 0
        assert not a.primary_signal(absolute, bad)
    for arm in absolute:
        bad = deepcopy(absolute)
        bad[arm]["accepted_count"] = 0
        assert not a.primary_signal(bad, contrast)
    bad = deepcopy(absolute)
    bad[a.PRIMARY]["accepted_error"] = 0.3
    assert not a.primary_signal(bad, contrast)


def built(panel: dict[str, Any]) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
    """Build an actual synthetic reduction to exercise replay without fake science."""
    work = a.authenticate(a.ROOT)
    labels = a.open_labels(work)
    data = a.audit(work, labels)
    checks = [dict(name=k, passed=True) for k in sorted(a.REQUIRED)]
    checks[0]["stdout_reference"] = panel["save"]("check-log.json", {"passed": True})
    coverage = dict(percent_covered=100.0, excluded=0)
    health = dict(
        ran=[dict(name="old")],
        passed=[],
        failed=["old"],
        timeouts=[],
        wall_time_s=1.0,
        affects_gate=False,
    )
    value = a.build(
        work,
        data,
        checks,
        coverage,
        health,
        "20261206",
        2.0,
        dict(done=1.0),
        work["started_monotonic_ns"],
    )
    return work, data, value


def test_verdict_and_replay(panel: dict[str, Any]) -> None:
    """SCENARIO-REPORT-9883-GATES: health cannot rescue science or alter readiness."""
    work, data, value = built(panel)
    path = a.ROOT / "candidate.json"
    a.atomic_json(path, value)
    assert value["milestone"] == "2026.12.834"
    assert value["task_id"] == "exp9883-gsmplus-decision-audit"
    assert type(value["experiment_id"]) is int and value["experiment_id"] == 9883
    assert value["verdict_class"] == "positive"
    assert value["gsmplus_audit_complete_score"] == 1
    assert a.replay(path)["passed"]
    for key, val in [
        ("independent_generalization_score", 0),
        ("milestone", "wrong"),
        ("reproducibility_checksum", "wrong"),
        ("test300_label_open_count", 2),
    ]:
        bad = deepcopy(value)
        bad[key] = val
        a.atomic_json(path, bad)
        assert not a.replay(path)["passed"]
    bad = deepcopy(value)
    bad["rows"][0]["label"] = 1 - bad["rows"][0]["label"]
    a.atomic_json(path, bad)
    assert not a.replay(path)["passed"]
    args = [
        work,
        dict(data, independent_generalization_score=0, shifted_learning_signal_score=1),
        value["gate_check_summary"],
        value["owned_statement_coverage"],
        value["health_run"],
        "20261206",
        2.0,
        {},
        1,
    ]
    assert a.build(*args)["verdict_class"] == "null"
    args[2] = []
    assert a.build(*args)["gsmplus_audit_complete_score"] == 0
    assert a.build(*args)["verdict_class"] == "disqualified"
    a.atomic_json(path, value)
    (a.ROOT / a.OWNED[0]).write_text("changed")
    assert not a.replay(path)["passed"]


def test_qualification(panel: dict[str, Any], monkeypatch: pytest.MonkeyPatch) -> None:
    """SCENARIO-REPORT-9883-GATES: exact commands and coverage omissions affect gates."""

    def fake_run(name: str, argv: list[str], logs: Path, **kwargs: Any) -> dict[str, Any]:
        logs.mkdir(parents=True, exist_ok=True)
        return dict(name=name, argv=argv, passed=True, timed_out=False, duration_s=0.1)

    class FakeCoverage:
        def __init__(self, **kw: Any):
            pass

        def set_option(self, *args: Any) -> None:
            pass

        def load(self) -> None:
            pass

        def analysis2(self, path: str) -> Any:
            return path, [1], [], [], ""

    monkeypatch.setattr(a, "run", fake_run)
    monkeypatch.setattr(a, "Coverage", FakeCoverage)
    monkeypatch.setattr(a, "code_importers", lambda *args: [])
    raw = a.ROOT / "checks"
    raw.mkdir()
    (raw / ".coverage").write_text("data")
    checks, cov = a.qualify(raw)
    assert cov["percent_covered"] == 100 and all(c["passed"] for c in checks)
    monkeypatch.setattr(a, "code_importers", lambda *args: ["tests/python/test_consumer.py"])
    monkeypatch.setattr(FakeCoverage, "analysis2", lambda *args: ("", [1, 2], [], [2], ""))
    checks, cov = a.qualify(raw)
    assert cov["percent_covered"] == 50
    assert next(c for c in checks if c["name"] == "ast_importer_check")["passed"]
    assert (
        "tests/python/test_consumer.py"
        in next(c for c in checks if c["name"] == "owned_pytest")["argv"]
    )
    health = a.health_run(a.ROOT / "health")
    assert health["affects_gate"] is False and health["passed"]
    monkeypatch.setattr(
        a,
        "run",
        lambda name, *args, **kw: dict(name=name, passed=False, timed_out=True, duration_s=0.1),
    )
    health = a.health_run(a.ROOT / "health2")
    assert health["failed"] and health["timeouts"]


def test_orchestration_and_cli(panel: dict[str, Any], monkeypatch: pytest.MonkeyPatch) -> None:
    """SCENARIO-REPORT-9883-GATES: final-byte checks and the real CLI entrypoint run."""
    # Fixture source files bind the private root without importing producer modules.
    for p in [*a.OWNED, a.TEST]:
        dest = a.ROOT / p
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_text("# fixture\n")
    coverage = dict(percent_covered=100.0, excluded=0)
    monkeypatch.setattr(
        a,
        "qualify",
        lambda raw: (
            [
                dict(name=k, passed=True)
                for k in a.REQUIRED - {"cold_replay", "verifier_check", "row_lint"}
            ],
            coverage,
        ),
    )
    monkeypatch.setattr(
        a,
        "health_run",
        lambda raw: dict(
            ran=["old"], passed=[], failed=["old"], timeouts=[], wall_time_s=1.0, affects_gate=False
        ),
    )
    monkeypatch.setattr(
        a, "run", lambda name, *args, **kw: dict(name=name, passed=True, timed_out=False)
    )
    monkeypatch.setattr(a, "verifier_check", lambda r: r)
    output = a.ROOT / "result.json"
    assert a.main(["--output", str(output)]) == 0
    value = json.loads(output.read_text())
    assert value["test300_label_open_count"] == 1
    # A restart reuses only the retained labels, never the evaluator vault.
    assert a.main(["--output", str(output)]) == 0
    assert a.main(["--cold-replay", str(output)]) == 0
    value["milestone"] = "wrong"
    a.atomic_json(output, value)
    assert a.main(["--cold-replay", str(output)]) == 1
    monkeypatch.setattr(
        a, "run", lambda name, *args, **kw: dict(name=name, passed=False, timed_out=False)
    )
    with pytest.raises(ValueError, match="final_artifact_checks"):
        a.main(["--output", str(output)])
    real_cli = Path(__file__).resolve().parents[2] / a.CLI
    monkeypatch.setattr(a, "main", lambda: 0)
    monkeypatch.setattr(sys, "argv", [str(real_cli)])
    runpy.run_path(str(real_cli), run_name="imported_cli")
    with pytest.raises(SystemExit) as exit_code:
        runpy.run_path(str(real_cli), run_name="__main__")
    assert exit_code.value.code == 0


def test_pure_cal_certification(panel: dict[str, Any]) -> None:
    """SCENARIO-REPORT-9883-CERT: sealed family cuts and risk scopes stay separate."""
    work = a.authenticate(a.ROOT)
    result = a.audit(work, panel["labels"])
    pure = result["pure_cal150_min_support_oof_fst_cp_test300"]
    assert result["pure_cal_fst_certified_alpha01_score"] == 0
    cell = pure["arms"][a.PRIMARY]["0.1"]
    assert cell["accepted_count"] == 0
    assert cell["accepted_error"] == "undefined_no_accepted_items"
    assert not pure["target_certificate_claimed"]
    bad = deepcopy(work)
    bad["heads"]["lane_b_policies"][a.PRIMARY]["cal150_touched_before_cert"] = True
    with pytest.raises(ValueError, match="pure_cal"):
        a.audit(bad, panel["labels"])
    changed = deepcopy(work)
    policy = changed["heads"]["lane_b_policies"][a.PRIMARY]["fst_cp_family_cal150"]["targets"][
        "0.1"
    ]
    policy.update(threshold=0.05, certified=True)
    for r in changed["static_rows"]:
        v = r["pure_arms"][a.PRIMARY]
        v["selective_accept"]["fst_cp_family_cal150"]["0.1"] = v["probability"] <= 0.05
    assert a.audit(changed, panel["labels"])["pure_cal_fst_certified_alpha01_score"] == 1


def test_compact_publication(tmp_path: Path) -> None:
    """SCENARIO-REPORT-9883-GATES: retain complete rows within the publication cap."""
    value = {"rows": [{"item_id": "claim", "nested": {"p": 0.123}}] * 200, "unicode": "é"}
    path = tmp_path / "nested" / "artifact.json"
    a.compact_json(path, value)
    assert json.loads(path.read_bytes()) == value
    assert path.stat().st_size < len(json.dumps(value, indent=2).encode())
    assert not list(path.parent.glob("*.tmp-*"))


def test_upstream_exposure_and_train_diagnostics(panel: dict[str, Any]) -> None:
    """REQ-REPORT-9883-SEALS: rehashed TEST exposure fails before evaluator IO."""
    producer = panel["producers"][1]
    seal = a.read(producer["prediction_seal_reference"])
    seal["access_audit"] = [dict(label_item_ids=["u000"])]
    producer["access_audit"] = seal["access_audit"]
    producer["prediction_seal_reference"] = panel["save"]("static-seal.json", seal)
    a.PINS["static-producer.json"] = panel["save"]("static-producer.json", producer)["sha256"]
    with pytest.raises(ValueError, match="upstream_TEST300_exposure"):
        a.authenticate(a.ROOT)
    assert not (a.ROOT / "results/raw" / a.NAME / "one_shot_opening.json").exists()
