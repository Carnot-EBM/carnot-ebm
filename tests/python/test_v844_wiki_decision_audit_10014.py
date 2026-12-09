"""REQ-REPORT-10014: custody and numerical checks precede the held-out audit."""

from copy import deepcopy
import json
from pathlib import Path
import re
import runpy
import sys
from unittest.mock import Mock

import numpy as np
import pytest
from scipy.stats import rankdata

from carnot.reporting import wiki_decision_audit_10014 as a


@pytest.fixture(scope="module")
def public():
    """REQ-REPORT-10014-CUSTODY: authentication does not decode evaluator bytes."""
    return a.authenticate(a.ROOT)


@pytest.fixture
def fixture(public, tmp_path, monkeypatch):
    """SCENARIO-REPORT-10014-CUSTODY: synthetic truth preserves actual blinding."""
    work = deepcopy(public)
    labels = {
        r["item_id"]: dict(label=i % 2, character_spans=[dict(start=0, end=1)] if i % 2 else [])
        for i, r in enumerate(work["test_rows"])
    }
    path = tmp_path / "synthetic.json"
    a.write_json(path, dict(rows=[dict(item_id=k, **v) for k, v in labels.items()]))
    work.update(label_reference=a.reference(path), opening_marker=str(tmp_path / "opening.json"))
    monkeypatch.setattr(a, "DRAWS", 30)
    return work, labels


def test_identity_and_authentication(public, monkeypatch):
    """REQ-REPORT-10014-ARTIFACT: exact identity and public-only authentication."""
    value = a.metadata()
    assert value["milestone"] == "2026.12.844"
    assert value["task_id"] == "exp10014-wiki-decision-audit"
    assert type(value["experiment_id"]) is int and value["experiment_id"] == 10014
    assert type(value["random_seed"]) is int and value["random_seed"] == 9994
    assert value["gate_policy"] == "current_milestone_only_v1"
    assert value["MODEL_SPECS"] == [] and value["verifier_is_oracle"] is False
    assert value["inference_substrate_class"] == "no_model_load"
    assert public["seals_authenticated"] and not public["labels_opened"]
    assert len(public["test_rows"]) == 300 and len(a.STATIC) == 23
    assert all(r["source_split"] == "test" for r in public["test_rows"])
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


def test_one_open_restore_and_support(fixture, monkeypatch):
    """SCENARIO-REPORT-10014-CUSTODY: durable receipt allows exactly one read."""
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
    for key in ["test_rows", "static_rows", "online_rows", "token_rows"]:
        bad = deepcopy(work)
        bad[key] = bad[key][:-1]
        with pytest.raises(ValueError, match="support"):
            a.panels(bad)
    receipt = json.loads(Path(work["opening_marker"]).read_text())
    receipt["test300_label_open_count"] = 2
    a.write_json(Path(work["opening_marker"]), receipt)
    bad["opening_receipt_reference"] = a.reference(Path(work["opening_marker"]))
    with pytest.raises(ValueError, match="opening_drift"):
        a.restore_labels(work, bad)


def test_bad_labels(fixture):
    """REQ-REPORT-10014-CUSTODY: bad support consumes the one-shot receipt."""
    work, _ = fixture
    path = Path(work["label_reference"]["path"])
    a.write_json(path, dict(rows=[]))
    work["label_reference"] = a.reference(path)
    with pytest.raises(ValueError, match="label_support"):
        a.open_labels(work)
    assert Path(work["opening_marker"]).exists()


def test_bootstrap_math():
    """SCENARIO-REPORT-10014-SCIENCE: scalar tied AUROC and Brier match."""
    y, p = np.array([0, 1, 0, 1]), np.array([0.1, 0.4, 0.4, 0.9])
    ix = a.bootstrap_indices(y, 100)
    assert np.array_equal(ix, a.bootstrap_indices(y, 100))
    bt = a.bootstrap_distribution(p, y, ix)
    for i, ids in enumerate(ix):
        yy, pp = y[ids], p[ids]
        n = yy.sum()
        assert bt["auroc"][i] == pytest.approx(
            (sum(rankdata(pp) * yy) - n * (n + 1) / 2) / (n * (len(yy) - n))
        )
        assert bt["brier"][i] == pytest.approx(np.mean((pp - yy) ** 2))
    with pytest.raises(ValueError, match="class_support"):
        a.bootstrap_indices([0, 0], 1)
    c = a.paired(
        "t",
        "c",
        {"t": bt, "c": bt},
        {"t": dict(auroc=0.5, brier=0.2), "c": dict(auroc=0.5, brier=0.2)},
        "h",
    )
    assert c["seed"] == 9994 and c["result"] == "null"
    assert a.ci([1, 2])["result"] == "win"
    assert a.ci([-2, -1])["result"] == "loss"
    assert not a.primary_pass(dict(auroc=dict(lower=0.1), brier=dict(lower=0)))


def test_localization_and_length_edge_cases():
    """SCENARIO-REPORT-10014-SPANS: exact hits, tied ranks and unsupported groups."""
    windows = [dict(start=0, end=2, score=0.1), dict(start=2, end=4, score=0.9)]
    result = a.token_statistics([0.1, 0.1, 0.9, 0.9], [0, 0, 1, 1], windows)
    assert result["token_auroc"] == result["token_auprc"] == result["span_f1"] == 1
    assert (
        a.token_statistics([0.5, 0.5], [0, 1], [dict(start=0, end=2, score=0.5)])["token_auprc"]
        == 0.5
    )
    assert a.token_statistics([0.1], [0], [dict(start=0, end=1, score=0.1)])["token_auprc"] is None
    assert a.subgroup(np.array([0]), {})["measured"] is False
    assert a.discoveries([1.0], [0], 0.1)["discovery_count"] == 0
    assert a.discoveries([0.001, 0.001], [0, 1], 0.1)["empirical_fdp"] == 0.5
    work = dict(
        test_rows=[dict(item_id="a", answer_length_tertile="short", answer_token_count=1)],
        length_tertile_cuts=[2, 3],
        answer_len_auroc=0.6,
    )
    result = a.lengths(
        work, np.array([0]), {a.PRIMARY: np.array([0.1]), a.CONTROL: np.array([0.2])}
    )
    assert result["length_matched_pairs"]["pair_count"] == 0
    assert result["length_matched_pairs"]["measured"] is False


@pytest.fixture(scope="function")
def audited(fixture):
    """REQ-REPORT-10014-SCIENCE: exercise every sealed arm using synthetic truth."""
    work, labels = fixture
    a.open_labels(work)
    return work, a.audit(work, labels)


def gate_checks():
    """REQ-REPORT-10014-GATES: enumerate mandatory checks for isolated build tests."""
    return [dict(name=n, passed=True) for n in a.REQUIRED]


def test_audit_schema(audited):
    """REQ-REPORT-10014-SPANS: all rows, arms, calibration and diagnostics survive."""
    work, data = audited
    assert len(data["rows"]) == len(data["per_unit_rows"]) == 300
    assert len(data["static_arm_metrics"]) == 23 and len(data["online_arm_metrics"]) == 7
    assert len(data["token_localization_summary"]["arms"]) == 3
    assert set(data["length_tertile_invariance_summary"]["tertiles"]) == {"short", "medium", "long"}
    assert len(data["transfer_twelve_source_summary"]["sources"]) == 12
    assert data["smoothed_ct_vs_citeguard_span_fdr_summary"]["randomization_seed"] == 10012
    assert not data["smoothed_ct_vs_citeguard_span_fdr_summary"]["target_certificate_claimed"]
    assert data["pure_cal_primary_fst_certified_alpha01_score"] == int(
        work["heads"]["policies"][a.PRIMARY]["fst_cp"]["targets"]["0.1"]["certified"]
    )
    assert all(
        len(r["token_span_metrics"]) == 3 and len(r["item_metrics"]) == 23 for r in data["rows"]
    )


def test_build_replay_and_clock(audited, tmp_path, monkeypatch):
    """SCENARIO-REPORT-10014-GATES: health cannot alter scores; tampering fails."""
    work, data = audited
    clock = a.new_clock(a.time.monotonic_ns(), "start")
    a.finish(clock, "launch", tmp_path)
    with pytest.raises(ValueError, match="duplicate_phase"):
        a.finish(clock, "launch", tmp_path)
    health = dict(affects_gate=False, failed=["old"], timeouts=["history"])
    cov = dict(percent_covered=100.0, missing=0, excluded=0)
    value = a.build(work, data, gate_checks(), cov, health, "20261209", clock)
    assert value["wiki_audit_complete_score"] == 1
    assert value["reproducibility_checksum"] == a.canonical_hash(data)
    assert re.fullmatch(r"sha256:[0-9a-f]{64}", value["reproducibility_checksum"])
    assert (
        value["milestone"] == "2026.12.844" and value["task_id"] == "exp10014-wiki-decision-audit"
    )
    assert type(value["experiment_id"]) is int and value["experiment_id"] == 10014
    assert type(value["random_seed"]) is int
    assert a.build(work, data, [], cov, health, "date", clock)["verdict_class"] == "disqualified"
    assert (
        a.build(
            work,
            dict(data, prospective_energy_increment_score=1),
            gate_checks(),
            cov,
            health,
            "date",
            clock,
        )["verdict_class"]
        == "positive"
    )
    path = tmp_path / "candidate.json"
    a.write_json(path, value)
    monkeypatch.setattr(a, "authenticate", lambda root: deepcopy(work))
    assert a.replay(path) == 0
    value["static_arm_metrics"][a.PRIMARY]["brier"] = 99
    value["science_checksum"] = a.canonical_hash({k: value[k] for k in data})
    a.write_json(path, value)
    with pytest.raises(ValueError, match="reduction_drift"):
        a.replay(path)


@pytest.mark.parametrize(
    "severity,exit_code,flags,expected",
    [
        (-1, 0, [], True),
        (0, 1, [dict(severity="info")], True),
        (1, 1, [dict(severity="warning")], False),
        (2, 1, [dict(severity="critical")], False),
    ],
)
def test_unified_verifier(tmp_path, severity, exit_code, flags, expected):
    """REQ-REPORT-10014-GATES: clean/info pass; warnings and critical fail closed."""
    path = tmp_path / "verify.json"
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
    receipt = dict(stdout_reference=a.reference(path), timed_out=False, exit_code=exit_code)
    assert a.verifier_check(receipt)["passed"] is expected


def test_qualification_artifacts_and_health(tmp_path, monkeypatch):
    """REQ-REPORT-10014-GATES: actual check inventory with zero excluded statements."""

    def command(name, argv, raw, timeout):
        raw.mkdir(parents=True, exist_ok=True)
        path = raw / (name + ".stdout")
        a.write_json(
            path,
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
            stdout_reference=a.reference(path),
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
    assert all(c["passed"] for c in a.artifact_checks(tmp_path / "candidate.json", tmp_path / "qa"))
    health = a.health_run(tmp_path / "health")
    assert health["affects_gate"] is False and health["failed"] == []
    monkeypatch.setattr(
        a,
        "command",
        lambda name, argv, raw, timeout: dict(
            name=name, passed=False, timed_out=name == "repository_health", exit_code=1
        ),
    )
    health = a.health_run(tmp_path / "bad")
    assert health["failed"] == ["historical_e2e"] and health["timeouts"] == ["repository_health"]


def test_main_and_cli(audited, tmp_path, monkeypatch):
    """SCENARIO-REPORT-10014-ARTIFACT: orchestration publishes only after gates."""
    work, data = audited
    output, raw = tmp_path / "primary.json", tmp_path / "raw"
    monkeypatch.setattr(a, "authenticate", lambda root: deepcopy(work))
    monkeypatch.setattr(a, "open_labels", lambda work: {})
    monkeypatch.setattr(a, "audit", lambda work, labels: deepcopy(data))
    monkeypatch.setattr(
        a,
        "qualify",
        lambda path: (gate_checks(), dict(percent_covered=100.0, missing=0, excluded=0)),
    )
    monkeypatch.setattr(a, "artifact_checks", lambda *args, **kwargs: [])
    monkeypatch.setattr(a, "command", lambda name, *args: dict(name=name, passed=True))
    monkeypatch.setattr(a, "health_run", lambda path: dict(affects_gate=False))
    assert a.main(["--output", str(output), "--raw", str(raw)]) == 0
    assert json.loads(output.read_text())["wiki_audit_complete_score"] == 1
    work["opening_marker"] = str(tmp_path / "not_opened.json")
    assert a.main(["--output", str(output), "--raw", str(raw)]) == 0
    monkeypatch.setattr(a, "replay", lambda path: 0)
    assert a.main(["--cold-replay", str(output)]) == 0
    monkeypatch.setattr(a, "main", lambda argv=None, **kwargs: 0)
    monkeypatch.setattr(sys, "argv", [a.CLI])
    with pytest.raises(SystemExit) as exc:
        runpy.run_path(str(a.ROOT / a.CLI), run_name="__main__")
    assert exc.value.code == 0
    runpy.run_path(str(a.ROOT / a.CLI), run_name="imported_cli")
