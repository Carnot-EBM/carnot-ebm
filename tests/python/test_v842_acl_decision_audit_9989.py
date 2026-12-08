"""REQ-ACL-9989: verify custody, numerical reductions and current-code gates."""

from copy import deepcopy
import json
from pathlib import Path
import runpy
import sys
from unittest.mock import Mock

import numpy as np
import pytest
from scipy.stats import rankdata

from carnot.reporting import acl_decision_audit_9989 as a


@pytest.fixture(scope="module")
def public():
    """REQ-ACL-9989: public sealed evidence contains no evaluator outcomes."""
    return a.authenticate(a.ROOT)


@pytest.fixture
def fixture(public, tmp_path, monkeypatch):
    """REQ-ACL-9989: synthetic labels and spans keep actual annotations sealed."""
    work = deepcopy(public)
    labels = {
        r["item_id"]: dict(label=i % 2, character_spans=[dict(start=0, end=1)] if i % 2 else [])
        for i, r in enumerate(work["test_rows"])
    }
    path = tmp_path / "synthetic.json"
    a.write_json(path, dict(rows=[dict(item_id=k, **v) for k, v in labels.items()]))
    work.update(label_reference=a.reference(path), opening_marker=str(tmp_path / "opening.json"))
    monkeypatch.setattr(a, "DRAWS", 20)
    return work, labels


def test_identity_and_authentication(public, monkeypatch):
    """REQ-ACL-9989-4: identity is exact and authentication never reads vaults."""
    value = a.metadata("20261208")
    assert value["milestone"] == "2026.12.842"
    assert value["task_id"] == "exp9989-acl-decision-audit"
    assert type(value["experiment_id"]) is int and value["experiment_id"] == 9989
    assert value["gate_policy"] == "current_milestone_only_v1"
    assert value["MODEL_SPECS"] == [] and value["verifier_is_oracle"] is False
    assert value["target_model"]["inference_weights_loaded"] is False
    assert public["seals_authenticated"] and not public["labels_opened"]
    assert len(public["test_rows"]) == 300 and len(a.TRANSFERS) == 12
    original = a.read

    def guard(ref):
        assert "evaluator_vault" not in ref["path"]
        result = original(ref)
        if Path(ref["path"]).name == "prediction_seal.json":
            result["item_payload_sha256"] = "tamper"
        return result

    monkeypatch.setattr(a, "read", guard)
    with pytest.raises(ValueError, match="static_seal"):
        a.authenticate(a.ROOT)


def test_open_restore_and_tamper(fixture, monkeypatch):
    """SCENARIO-ACL-9989: exactly one evaluator read after durable authentication."""
    work, labels = fixture
    original = Path.read_bytes
    reads = []

    def spy(path):
        if str(path) == work["label_reference"]["path"]:
            reads.append(str(path))
        return original(path)

    monkeypatch.setattr(Path, "read_bytes", spy)
    assert a.open_labels(work) == labels and len(reads) == 1
    assert work["authentication_monotonic_ns"] < work["label_open_monotonic_ns"]
    assert a.restore_labels(deepcopy(work), work) == labels and len(reads) == 1
    with pytest.raises(ValueError, match="already_opened"):
        a.open_labels(work)
    bad = deepcopy(work)
    bad["seals_authenticated"] = False
    with pytest.raises(ValueError, match="authentication"):
        a.open_labels(bad)
    receipt = json.loads(Path(work["opening_marker"]).read_text())
    receipt["test300_label_open_count"] = 2
    a.write_json(Path(work["opening_marker"]), receipt)
    bad["opening_receipt_reference"] = a.reference(Path(work["opening_marker"]))
    with pytest.raises(ValueError, match="opening_drift"):
        a.restore_labels(work, bad)


def test_bad_support(fixture):
    """REQ-ACL-9989: malformed support fails after consuming the only opening."""
    work, _ = fixture
    for key in ["test_rows", "static_rows", "online_rows", "token_rows"]:
        bad = deepcopy(work)
        bad[key] = bad[key][:-1]
        with pytest.raises(ValueError, match="support"):
            a.panels(bad)
    path = Path(work["label_reference"]["path"])
    a.write_json(path, dict(rows=[]))
    work["label_reference"] = a.reference(path)
    with pytest.raises(ValueError, match="label_support"):
        a.open_labels(work)
    assert Path(work["opening_marker"]).exists()


def test_paired_bootstrap_and_null():
    """REQ-ACL-9989-1: check tied AUROC and paired Brier against scalar math."""
    y = np.array([0, 1, 0, 1])
    p = np.array([0.1, 0.4, 0.4, 0.9])
    ix = a.bootstrap_indices(y, 50)
    assert np.array_equal(ix, a.bootstrap_indices(y, 50))
    bt = a.bootstrap_distribution(p, y, ix)
    for i, ids in enumerate(ix):
        yy, pp = y[ids], p[ids]
        n = yy.sum()
        assert bt["auroc"][i] == pytest.approx(
            (sum(rankdata(pp) * yy) - n * (n + 1) / 2) / (n * (4 - n))
        )
        assert bt["brier"][i] == pytest.approx(np.mean((pp - yy) ** 2))
    with pytest.raises(ValueError, match="class_support"):
        a.bootstrap_indices([0, 0], 2)
    c = a.paired(
        "t",
        "c",
        {"t": bt, "c": bt},
        {"t": dict(auroc=0.5, brier=0.2), "c": dict(auroc=0.5, brier=0.2)},
        "h",
    )
    assert c["seed"] == 9980 and c["result"] == "null"
    assert a.interval_result(dict(lower=0.1, upper=0.2)) == "win"
    assert a.interval_result(dict(lower=-0.2, upper=-0.1)) == "loss"
    assert a.primary_pass(dict(auroc=dict(lower=0.1), brier=dict(lower=0))) is False
    assert a.primary_pass(dict(auroc=dict(lower=0.1), brier=dict(lower=0.1))) is True


def test_dl_math(public):
    """REQ-ACL-9989-3: equal-variance hand calculation and immutable append."""
    effects = [dict(point=x, lower=x - 0.196, upper=x + 0.196) for x in [0.1, 0.2, 0.3]]
    result = a.random_effects(effects)
    assert result["k"] == 3 and result["point"] == pytest.approx(0.2)
    assert sum(result["weights"]) == pytest.approx(1)
    assert result["tau2"] == pytest.approx(max(0, 0.01 - (0.196 / a.Z95) ** 2))
    meta = a.meta_update(
        public,
        dict(
            paired_bootstrap_contrasts=[
                dict(treatment=a.PRIMARY, control=a.CONTROL, auroc=effects[0], brier=effects[1])
            ]
        ),
    )
    assert meta["benchmark_count"] == 12 and meta["total_sealed_test_items"] == 3500
    assert meta["grounded_long_form_synthesis"]["benchmark_count"] == 3
    assert meta["grounded_long_form_synthesis"]["benchmarks"] == ["dialogue", "summ", "acl"]
    assert len(meta["leave_one_benchmark_out"]) == 12 and meta["refitting_performed"] is False


def test_localization_math():
    """REQ-ACL-9989-2: perfect ranking/span hits, ties and no-positive cases."""
    windows = [
        dict(start=0, end=2, score=0.1, pvalue=0.9),
        dict(start=2, end=4, score=0.9, pvalue=0.01),
    ]
    cell = a.token_statistics([0.1, 0.1, 0.9, 0.9], [0, 0, 1, 1], windows)
    assert cell["token_auroc"] == cell["token_auprc"] == cell["span_f1"] == 1
    assert cell["span_auprc"] == 1
    assert cell["exact_span_f1"] == 1
    assert (
        a.token_statistics([0.5, 0.5], [0, 1], [dict(start=0, end=2, score=0.5, pvalue=1)])[
            "token_auprc"
        ]
        == 0.5
    )
    assert (
        a.token_statistics([0.1, 0.1], [0, 0], [dict(start=0, end=2, score=0.1, pvalue=1)])[
            "token_auprc"
        ]
        is None
    )
    assert a.spans([0, 1, 1, 0, 1]) == [(1, 3), (4, 5)]


@pytest.fixture
def audited(fixture, tmp_path):
    """REQ-ACL-9989-1: exercise all arms and frozen diagnostics with synthetic truth."""
    work, _ = fixture
    labels = a.open_labels(work)
    clock = a.new_clock(a.time.monotonic_ns(), "synthetic")
    return work, a.audit(work, labels, clock, tmp_path)


def gate_checks():
    return [dict(name=n, passed=True) for n in a.REQUIRED]


def test_audit_and_calibration(audited):
    """REQ-ACL-9989-2: all contexts carry outcomes, spans and sealed policies."""
    work, data = audited
    assert len(data["rows"]) == len(data["per_unit_rows"]) == 300
    assert all("token_span_metrics" in r and "item_metrics" in r for r in data["rows"])
    assert len(data["static_arm_metrics"]) == 22 and len(data["online_arm_metrics"]) == 8
    assert data["official_split_diagnostic"]["official_test"]["sample_size"] == 79
    assert data["official_split_diagnostic"]["disjoint"]["sample_size"] == 221
    assert data["official_split_diagnostic"]["requested_count_discrepancy"] is True
    assert len(data["transfer_11source_metrics"]["arms"]) == 12
    assert set(data["length_tertile_breakdown"]) == {"short", "medium", "long"}
    assert data["twelve_benchmark_mycelium_meta_update"]["benchmark_count"] == 12
    assert data["pure_cal_primary_fst_certified_alpha01_score"] == int(
        work["heads"]["policies"][a.PRIMARY]["fst_cp"]["targets"]["0.1"]["certified"]
    )
    assert data["literature_diagnostics"]["GURI"]["full_method_reproduced"] is False
    assert data["token_localization_summary"]["target_certificate_claimed"] is False


def test_build_and_replay(audited, tmp_path, monkeypatch):
    """REQ-ACL-9989-4: health cannot change gates; replay rejects rehashed tampering."""
    work, data = audited
    clock = a.new_clock(a.time.monotonic_ns(), "start")
    a.finish(clock, "test", tmp_path)
    with pytest.raises(ValueError, match="duplicate_phase"):
        a.finish(clock, "test", tmp_path)
    health = dict(affects_gate=False, failures=["historical"], timeouts=["old"])
    coverage = dict(percent_covered=100.0, missing=0, excluded=0)
    value = a.build(work, data, gate_checks(), coverage, health, "20261208", clock)
    assert value["acl_audit_complete_score"] == 1
    assert value["seals_authenticated_before_label_open"] is True
    assert value["test300_label_open_count"] == 1
    assert value["reproducibility_checksum"] == a.canonical_hash(data)
    assert value["verdict_class"] in ["positive", "null"]
    assert (
        a.build(work, data, [], coverage, health, "date", clock)["verdict_class"] == "disqualified"
    )
    positive = dict(data, prospective_energy_increment_score=1)
    assert (
        a.build(work, positive, gate_checks(), coverage, health, "date", clock)["verdict_class"]
        == "positive"
    )
    path = tmp_path / "result.json"
    a.write_json(path, value)
    monkeypatch.setattr(a, "authenticate", lambda root: deepcopy(work))
    assert a.replay(path) == 0
    value["static_arm_metrics"][a.PRIMARY]["brier"] = 99
    value["science_checksum"] = a.canonical_hash({k: value[k] for k in data})
    a.write_json(path, value)
    with pytest.raises(ValueError, match="reduction_drift"):
        a.replay(path)


@pytest.mark.parametrize(
    "severity,flags,expected",
    [
        (-1, [], True),
        (0, [dict(severity="info")], True),
        (1, [dict(severity="warning")], False),
        (2, [dict(severity="critical")], False),
    ],
)
def test_verifier_four_severities(tmp_path, severity, flags, expected):
    """REQ-ACL-9989-4: exact clean/info/warning/critical verifier predicate."""
    path = tmp_path / "verifier.json"
    a.write_json(
        path,
        dict(
            reports=[
                dict(
                    loaded=True,
                    max_severity=severity,
                    flags=flags,
                    warning_count=int(severity == 1),
                    critical_count=int(severity == 2),
                )
            ]
        ),
    )
    receipt = dict(stdout_reference=a.reference(path), timed_out=False, exit_code=1)
    assert a.verifier_check(receipt)["passed"] is expected
    for change in [dict(timed_out=True), dict(exit_code=2)]:
        assert not a.verifier_check(dict(receipt, **change))["passed"]
    a.write_json(
        path,
        dict(
            reports=[
                dict(loaded=False, max_severity=-1, flags=[], warning_count=0, critical_count=0)
            ]
        ),
    )
    assert not a.verifier_check(dict(receipt, stdout_reference=a.reference(path)))["passed"]
    a.write_json(path, {})
    assert not a.verifier_check(dict(receipt, stdout_reference=a.reference(path)))["passed"]


def test_qualification_and_health(tmp_path, monkeypatch):
    """REQ-ACL-9989-4: actual job inventory, owned coverage and post-gate health."""

    def command(name, argv, raw, timeout):
        raw.mkdir(parents=True, exist_ok=True)
        p = raw / (name + ".stdout")
        a.write_json(
            p,
            dict(
                reports=[
                    dict(loaded=True, max_severity=-1, flags=[], warning_count=0, critical_count=0)
                ]
            ),
        )
        return dict(
            name=name,
            argv=argv,
            passed=True,
            exit_code=0,
            timed_out=False,
            stdout_reference=a.reference(p),
            wall_time_s=0,
        )

    monkeypatch.setattr(a, "command", command)
    monkeypatch.setattr(a, "code_importers", lambda *args: ["tests/python/test_consumer.py"])
    tracer = Mock()
    tracer.analysis2.return_value = ("", [1, 2], [], [], "")
    monkeypatch.setattr(a, "Coverage", lambda **kwargs: tracer)
    checks, coverage = a.qualify(tmp_path / "checks")
    assert all(c["passed"] for c in checks) and coverage["percent_covered"] == 100.0
    assert "tests/python/test_consumer.py" in coverage["importer_tests"]
    assert all(c["passed"] for c in a.artifact_checks(tmp_path / "a.json", tmp_path / "artifact"))
    health = a.health_run(tmp_path / "health")
    assert health["affects_gate"] is False and health["failed"] == []

    def failed(name, argv, raw, timeout):
        return dict(name=name, passed=False, timed_out=name == "repository_health", exit_code=1)

    monkeypatch.setattr(a, "command", failed)
    health = a.health_run(tmp_path / "failed")
    assert health["failed"] == ["historical_e2e"] and health["timeouts"] == ["repository_health"]


def test_main_and_cli(audited, tmp_path, monkeypatch):
    """REQ-ACL-9989-4: exercise publication and retained replay without real label IO."""
    work, data = audited
    output = tmp_path / "primary.json"
    raw = tmp_path / "raw"
    monkeypatch.setattr(a, "authenticate", lambda root: deepcopy(work))
    monkeypatch.setattr(a, "open_labels", lambda work: {})
    monkeypatch.setattr(a, "audit", lambda work, labels, clock=None, raw=None: deepcopy(data))
    monkeypatch.setattr(
        a,
        "qualify",
        lambda path: (gate_checks(), dict(percent_covered=100.0, missing=0, excluded=0)),
    )
    monkeypatch.setattr(a, "artifact_checks", lambda *args: [])
    monkeypatch.setattr(a, "health_run", lambda path: dict(affects_gate=False))
    assert a.main(["--date", "20261208", "--output", str(output), "--raw", str(raw)]) == 0
    assert json.loads(output.read_text())["acl_audit_complete_score"] == 1
    assert a.main(["--date", "20261208", "--output", str(output), "--raw", str(raw)]) == 0
    work["opening_marker"] = str(tmp_path / "not_opened.json")
    assert a.main(["--date", "20261208", "--output", str(output), "--raw", str(raw)]) == 0
    monkeypatch.setattr(a, "replay", lambda path: 0)
    assert a.main(["--cold-replay", str(output)]) == 0
    monkeypatch.setattr(a, "main", lambda argv=None, **kwargs: 0)
    monkeypatch.setattr(sys, "argv", [a.CLI])
    with pytest.raises(SystemExit) as exc:
        runpy.run_path(str(a.ROOT / a.CLI), run_name="__main__")
    assert exc.value.code == 0
    runpy.run_path(str(a.ROOT / a.CLI), run_name="imported_cli")
