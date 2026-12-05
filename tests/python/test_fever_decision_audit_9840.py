"""REQ-REPORT-9840-SEALS/SCIENCE/REPORT/GATES: synthetic, unopened-label checks."""

from copy import deepcopy
import json
from pathlib import Path
import runpy
import sys
from typing import Any

import numpy as np
import pytest
from scipy.stats import rankdata

from carnot.reporting import fever_decision_audit_9840 as a


@pytest.fixture
def panel(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> dict[str, Any]:
    """Synthetic seals exercise custody without spending the real label opening."""
    monkeypatch.setattr(a, "ROOT", tmp_path)
    monkeypatch.setattr(a, "DRAWS", 24)
    rows, static, online, labels = [], [], [], {}
    for i in range(300):
        uid, y = f"u{i:03}", i % 2
        rows.append(dict(item_id=uid, answer_token_count=i + 1, static_role="TEST300"))
        labels[uid] = y
        arms = {
            arm: dict(
                probability=0.02 + 0.96 * y,
                decision="reject" if y else "accept",
                selective_accept={
                    m: {str(x): (not y and x != 0.1) for x in a.ALPHAS} for m in a.METHODS
                },
            )
            for arm in a.STATIC
        }
        for arm in [a.CONTROL, "energy_donor"]:
            arms[arm].update(probability=0.08 + 0.6 * (i % 3 == 0))
        arms["prevalence"].update(probability=0.5, decision="abstain")
        for arm, v in arms.items():
            v["selective_accept"] = {
                m: {str(x): x != 0.1 and v["probability"] <= 0.5 for x in a.ALPHAS}
                for m in a.METHODS
            }
        static.append(dict(item_id=uid, static_role="TEST300", arms=arms))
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
        bootstrap=dict(
            draws=10000,
            seed=9830,
            sample_size=300,
            replacement=True,
            quantile_method="linear",
            shared_draws_across_arms=True,
            tail=0.025,
        ),
        cross_dataset_transfer=dict(targets=a.ALPHAS),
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
    cohort = dict(
        fever_cohort_authority_ready_score=1,
        evaluator_labels_unopened=True,
        public_roster_reference=roster,
        seal_reference=seal,
        preregistered_protocol=protocol,
        evaluator_labels_reference=vault,
    )
    cr = save("cohort.json", cohort)
    policy = {
        arm: dict(
            cal150_touched_before_cert=False,
            descriptive_only=False,
            **{
                m: dict(
                    targets={
                        str(x): (
                            dict(deploy=[x != 0.1 and i <= 50 for i in range(101)])
                            if m == "score_evalue_cal150"
                            else dict(
                                threshold=None if x == 0.1 else 0.5,
                                certified=x != 0.1,
                                accepted_count=150,
                                upper_risk=None if x == 0.1 else 0.15,
                            )
                        )
                        for x in a.ALPHAS
                    }
                )
                for m in a.METHODS
            },
        )
        for arm in a.STATIC
    }
    head_data = dict(
        heads={},
        lane_a_policies=deepcopy(policy),
        lane_b_policies={k: deepcopy(policy[k]) for k in a.PURE},
    )
    for v in head_data["lane_a_policies"].values():
        v.update(cal150_touched_before_cert=True, descriptive_only=True)
    heads = save("heads.json", head_data)
    for row in static:
        row["pure_arms"] = {k: deepcopy(row["arms"][k]) for k in a.PURE}
    sr = save("static.json", dict(rows=static, fitted_heads_reference=heads))
    full = save("full.json", dict(rows=static + [dict(item_id=f"train{i}") for i in range(600)]))
    refs = dict(
        test_prediction_reference=sr, full_prediction_reference=full, fitted_heads_reference=heads
    )
    ss = save(
        "static-seal.json",
        dict(
            **refs,
            test300_label_access_count=0,
            evaluator_vault_opened=False,
            full_item_count=900,
            test_item_count=300,
            source_references={"authority": cr, "public_seal": seal},
            evaluator_labels_reference=vault,
            payload_sha256=a.canonical_hash(refs),
        ),
    )
    osr = save(
        "online-seal.json",
        dict(
            rows=online,
            test300_label_access_count=0,
            test300_labels_accessed=False,
            heads_reference=heads,
            checkpoint_references=[],
        ),
    )
    cal = dict(
        arms={
            arm: dict(
                grid=[dict(accepted_count=150, errors=75)],
                targets={
                    str(x): dict(
                        threshold=None if x == 0.1 else 0.5,
                        certified=x != 0.1,
                        upper_risk=None if x == 0.1 else 0.15,
                    )
                    for x in a.ALPHAS
                },
                score_mdr_risk_adjusted_evalues={
                    str(x): dict(evalues=[2.0] * 101, deploy=[False] * 101) for x in a.ALPHAS
                },
            )
            for arm in a.STATIC
        },
        citation="sealed",
        scope="descriptive",
    )
    shadows = {
        f"v{v}_shadows" + ("_summary" if v >= 830 else ""): dict(
            non_interfering=True,
            affects_predictions=False,
            affects_updates=False,
            learner_state_hash_before="same",
            learner_state_hash_after="same",
            tracks=[dict(name="monitor", trace=[dict(block=0), dict(block=15)])],
        )
        for v in range(825, 832)
    }
    sp = dict(
        **refs,
        fever_static_predictions_ready_score=1,
        test300_labels_accessed=False,
        test300_label_access_count=0,
        prediction_seal_reference=ss,
        source_references={"authority": cr, "public_seal": seal},
        **{k: deepcopy(cal) for k in a.CAL_KEYS},
        cal150_touched_before_pure_cert=False,
        evaluator_vault_opened=False,
        train_cal_diagnostics={a.PRIMARY: {"CAL150": dict(brier=0.1)}},
    )
    op = dict(
        fever_online_predictions_ready_score=1,
        test300_labels_accessed=False,
        test300_label_access_count=0,
        online_prediction_seal_reference=osr,
        fitted_online_heads_reference=heads,
        source_references=[cr],
        **shadows,
    )
    pins = {
        "cohort.json": cr["sha256"],
        "static-producer.json": save("static-producer.json", sp)["sha256"],
        "online-producer.json": save("online-producer.json", op)["sha256"],
    }
    monkeypatch.setattr(a, "PINS", pins)
    monkeypatch.setattr(a, "LABEL_PIN", vault["sha256"])
    for owned_path in [*a.OWNED, a.TEST]:
        dest = tmp_path / owned_path
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_text("# fixture\n")
    return dict(labels=labels, save=save, static=static, online=online, producers=[cohort, sp, op])


def test_custody(panel: dict[str, Any], monkeypatch: pytest.MonkeyPatch) -> None:
    """SCENARIO-REPORT-9840-SEALS: one real read follows authentication."""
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
    """SCENARIO-REPORT-9840-SEALS: pinned upstream bytes cannot drift."""
    path = a.ROOT / "static-producer.json"
    path.write_text("{}")
    with pytest.raises(ValueError):
        a.authenticate(a.ROOT)


def test_science(panel: dict[str, Any]) -> None:
    """SCENARIO-REPORT-9840-SCIENCE: every endpoint and descriptive table is retained."""
    work = a.authenticate(a.ROOT)
    result = a.audit(work, panel["labels"])
    assert len(result["static_arm_metrics"]) == 12
    assert len(result["online_arm_metrics"]) == 9
    assert result["rows"] == result["per_unit_rows"] and len(result["rows"]) == 300
    assert result["prospective_energy_increment_score"] == 1
    assert result["independent_generalization_score"] == 1
    assert result["shifted_learning_signal_score"] == 1
    assert {r["shared_draws_checksum"] for r in result["paired_bootstrap_contrasts"]} == {
        result["shared_draws_checksum"]
    }
    assert sum(v["sample_size"] for v in result["length_tertile_slices"].values()) == 300
    for key in a.SUMMARY_KEYS:
        assert result[key]["affects_gate"] is False
        assert result[key]["arms"][a.PRIMARY]["0.1"]["accepted_count"] == 0
        assert (
            result[key]["arms"][a.PRIMARY]["0.1"]["accepted_error"] == "undefined_no_accepted_items"
        )
    assert result["crc_feasibility_phase_2606_29054"]["calibration"]["sample_size"] == 150


def test_bootstrap_scalar_reference() -> None:
    """SCENARIO-REPORT-9840-SCIENCE: tied AUROCs use shared independent draws."""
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
    """SCENARIO-REPORT-9840-SEALS/REPORT: malformed panels and masks fail."""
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
    bad = deepcopy(work)
    bad["online"]["v830_shadows_summary"]["learner_state_hash_after"] = "changed"
    with pytest.raises(ValueError, match="interference"):
        a.audit(bad, panel["labels"])
    with pytest.raises(ValueError, match="label_support"):
        a.audit(work, {})


def test_primary_boundaries(panel: dict[str, Any]) -> None:
    """SCENARIO-REPORT-9840-SCIENCE: strict CI, acceptance and risk guard the primary."""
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
        "20261205",
        2.0,
        dict(done=1.0),
        work["started_monotonic_ns"],
    )
    return work, data, value


def test_verdict_and_replay(panel: dict[str, Any]) -> None:
    """SCENARIO-REPORT-9840-GATES: health cannot rescue science or alter readiness."""
    work, data, value = built(panel)
    path = a.ROOT / "candidate.json"
    a.atomic_json(path, value)
    assert value["verdict_class"] == "positive"
    assert value["fever_audit_complete_score"] == 1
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
        dict(data, independent_generalization_score=0, shifted_learning_signal_score=0),
        value["gate_check_summary"],
        value["owned_statement_coverage"],
        value["health_run"],
        "20261205",
        2.0,
        {},
        1,
    ]
    assert a.build(*args)["verdict_class"] == "null"
    args[2] = []
    assert a.build(*args)["fever_audit_complete_score"] == 0
    assert a.build(*args)["verdict_class"] == "disqualified"
    a.atomic_json(path, value)
    (a.ROOT / a.OWNED[0]).write_text("changed")
    assert not a.replay(path)["passed"]


def test_qualification(panel: dict[str, Any], monkeypatch: pytest.MonkeyPatch) -> None:
    """SCENARIO-REPORT-9840-GATES: exact commands and coverage omissions affect gates."""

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
    """SCENARIO-REPORT-9840-GATES: final-byte checks and the real CLI entrypoint run."""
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
    """SCENARIO-REPORT-9840-CERT: pure cuts and SCoRE retain distinct validity."""
    work = a.authenticate(a.ROOT)
    result = a.audit(work, panel["labels"])
    pure = result["pure_cal150_fst_cp_test300_summary"]
    assert pure["cal150_touched_before_cert"] is False
    assert result["pure_cal_fst_certified_alpha01_score"] == 0
    assert pure["arms"][a.PRIMARY]["0.2"]["accepted_count"] > 0
    assert pure["arms"][a.PRIMARY]["0.2"]["finite_sample_certificate_holds"]
    bad = deepcopy(work)
    bad["heads"]["lane_b_policies"][a.PRIMARY]["cal150_touched_before_cert"] = True
    with pytest.raises(ValueError, match="pure_cal"):
        a.audit(bad, panel["labels"])
    # Fixed, predeclared primary FST cut passes under a synthetic zero-error panel.
    changed = deepcopy(work)
    p = changed["heads"]["lane_b_policies"][a.PRIMARY]["fst_cp_cal150"]["targets"]["0.1"]
    p.update(threshold=0.5, certified=True, accepted_count=150, upper_risk=0.05)
    for r in changed["static_rows"]:
        v = r["pure_arms"][a.PRIMARY]
        v["selective_accept"]["fst_cp_cal150"]["0.1"] = v["probability"] <= 0.5
    assert a.audit(changed, panel["labels"])["pure_cal_fst_certified_alpha01_score"] == 1


def test_compact_publication(tmp_path: Path) -> None:
    """SCENARIO-REPORT-9840-GATES: retain complete rows within the publication cap."""
    value = {"rows": [{"item_id": "claim", "nested": {"p": 0.123}}] * 300, "unicode": "é"}
    path = tmp_path / "nested" / "artifact.json"
    a.compact_json(path, value)
    assert json.loads(path.read_bytes()) == value
    assert path.stat().st_size < len(json.dumps(value, indent=2).encode())
    assert not list(path.parent.glob("*.tmp-*"))
