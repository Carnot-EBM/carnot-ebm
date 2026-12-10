"""REQ-REPORT-10042: synthetic tests precede any held-out annotation access."""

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

from carnot.reporting import codeagent_decision_audit_10042 as a


@pytest.fixture(scope="module")
def public():
    """REQ-REPORT-10042-CUSTODY: authenticate public seals without evaluator IO."""
    return a.authenticate(a.ROOT)


@pytest.fixture
def fixture(public, tmp_path, monkeypatch):
    """SCENARIO-REPORT-10042-CUSTODY: use synthetic labels, never TEST truth."""
    work = deepcopy(public)
    labels = {
        r["item_id"]: dict(label=i % 2, character_spans=[dict(start=0, end=4)] if i % 2 else [])
        for i, r in enumerate(work["test_rows"])
    }
    path = tmp_path / "synthetic.json"
    a.write_json(path, dict(rows=[dict(item_id=k, **v) for k, v in labels.items()]))
    work.update(label_reference=a.reference(path), opening_marker=str(tmp_path / "opening.json"))
    monkeypatch.setattr(a, "DRAWS", 30)
    return work, labels


def test_public_identity_and_authentication(public, monkeypatch):
    """REQ-REPORT-10042-ARTIFACT: exact typed identity and authenticated support."""
    value = a.metadata()
    assert value["milestone"] == "2026.12.846"
    assert value["task_id"] == "exp10042-codeagent-decision-audit"
    assert type(value["experiment_id"]) is int and value["experiment_id"] == 10042
    assert type(value["random_seed"]) is int and value["random_seed"] == 10034
    assert value["gate_policy"] == "current_milestone_only_v1"
    assert value["MODEL_SPECS"] == [] and value["verifier_is_oracle"] is False
    assert value["inference_substrate_class"] == "no_model_load"
    assert public["seals_authenticated"] and not public["labels_opened"]
    assert len(public["test_rows"]) == 180 and len(a.STATIC) == 25 and len(a.ONLINE) == 20
    assert len(a.SOURCES) == 14
    assert any(r["decision"] == "reject" for r in public["online_rows"])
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


def test_single_open_and_retained_replay(fixture, monkeypatch):
    """REQ-REPORT-10042-CUSTODY: one byte read; durable receipt precedes it."""
    work, labels = fixture
    original, reads = Path.read_bytes, []

    def spy(path):
        if str(path) == work["label_reference"]["path"]:
            assert Path(work["opening_marker"]).exists()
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
    receipt["test180_label_open_count"] = 2
    a.write_json(Path(work["opening_marker"]), receipt)
    bad["opening_receipt_reference"] = a.reference(Path(work["opening_marker"]))
    with pytest.raises(ValueError, match="opening_drift"):
        a.restore_labels(work, bad)


def test_invalid_labels_consume_receipt(fixture):
    """SCENARIO-REPORT-10042-CUSTODY: malformed truth cannot authorize a retry."""
    work, _ = fixture
    path = Path(work["label_reference"]["path"])
    a.write_json(path, dict(rows=[]))
    work["label_reference"] = a.reference(path)
    with pytest.raises(ValueError, match="label_support"):
        a.open_labels(work)
    assert Path(work["opening_marker"]).exists()


def test_bootstrap_scalar_math_and_degeneracy():
    """REQ-REPORT-10042-SCIENCE: paired ties and Brier match independent formulas."""
    y, p = np.array([0, 1, 0, 1]), np.array([0.1, 0.4, 0.4, 0.9])
    ids = a.bootstrap_indices(y, 100)
    assert np.array_equal(ids, a.bootstrap_indices(y, 100))
    bt = a.bootstrap_distribution(p, y, ids)
    for i, ix in enumerate(ids):
        yy, pp = y[ix], p[ix]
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
    assert c["seed"] == 10034 and c["result"] == "null"
    assert a.ci([1, 2])["result"] == "win"
    assert a.ci([-2, -1])["result"] == "loss"
    assert not a.primary_pass(dict(auroc=dict(lower=0.1), brier=dict(lower=0)))
    assert a.subgroup(np.array([0]), {})["measured"] is False


@pytest.fixture
def audited(fixture):
    """REQ-REPORT-10042-SCIENCE: cover all frozen arms using synthetic outcomes."""
    work, labels = fixture
    a.open_labels(work)
    return work, a.audit(work, labels)


def gate_checks():
    """REQ-REPORT-10042-GATES: isolated construction enumerates mandatory checks."""
    return [dict(name=n, passed=True) for n in a.REQUIRED]


def test_audit_schema_and_certification(audited):
    """REQ-REPORT-10042-CERTIFICATION: retain masks, empty risks and caveats."""
    work, data = audited
    assert len(data["rows"]) == len(data["per_unit_rows"]) == 180
    assert len(data["static_arm_metrics"]) == 25 and len(data["online_arm_metrics"]) == 20
    assert set(data["length_tertile_invariance_summary"]["tertiles"]) == {"short", "medium", "long"}
    assert data["official_vs_train_strata_summary"]["observed_counts"] == {
        "official_test_00000": 50,
        "disjoint_train_00002": 130,
    }
    transfer = data["transfer_fourteen_source_summary"]
    assert len(transfer["sources"]) == 14 and len(transfer["zero_shot_heads"]) == 15
    assert transfer["refitting_performed"] is False
    phase = data["ecrc_vs_fst_cp_phase_diagram_test180"]
    assert len(phase["arms"]) == 25
    for arm, lanes in phase["arms"].items():
        for lane, targets in lanes.items():
            assert set(targets) == {"0.1", "0.2", "0.4"}
            for alpha, cell in targets.items():
                assert (
                    cell["calibration_certified"]
                    == work["heads"]["policies"][arm][lane]["targets"][alpha]["certified"]
                )
                assert cell["target_certificate_claimed"] is False
                if cell["accepted_count"] == 0:
                    assert cell["accepted_error"] == "undefined_no_accepted_items"
                if lane == "eclosure":
                    assert cell["conditional_accepted_risk_certificate"] is False
    for score, lane in [
        ("pure_cal_primary_fst_certified_alpha01_score", "fst_cp"),
        ("ecrc_certified_alpha01_score", "ecrc"),
    ]:
        assert data[score] == int(
            work["heads"]["policies"][a.PRIMARY][lane]["targets"]["0.1"]["certified"]
        )
    slice_audit = data["slice_conformal_evalues_test180"]
    assert slice_audit["target_certificate_claimed"] is False
    assert len(slice_audit["arms"]) == 25
    assert all(not v["anytime_product_guarantee"] for v in slice_audit["arms"].values())
    checksums = {
        c["shared_draws_checksum"]
        for c in data["paired_bootstrap_contrasts"] + data["online_bootstrap_contrasts"]
    }
    assert checksums == {data["shared_bootstrap_draws_checksum"]}
    assert data["combined_rich_fusion_contrast"]["treatment"] == "combined_rich"
    assert "certified_acceptance_alpha01" in data["combined_rich_fusion_contrast"]
    assert data["prospective_energy_increment_score"] == int(
        a.primary_pass(data["primary_standalone_contrast"])
    )
    assert all(
        len(r["item_metrics"]) == 25 and len(r["online_metrics"]) == 20 for r in data["rows"]
    )


def test_length_pairs_and_no_support(fixture):
    """REQ-REPORT-10042-STRATA: exact matching without replacement is observable."""
    work, labels = fixture
    y = np.asarray([labels[r["item_id"]]["label"] for r in work["test_rows"]])
    probabilities = {a.PRIMARY: y * 0.8 + 0.1, a.CONTROL: np.full(180, 0.5)}
    value = a.lengths(work, y, probabilities)
    pairs = value["length_matched_pairs"]["pairs"]
    lookup = {r["item_id"]: r for r in work["test_rows"]}
    used = []
    for pair in pairs:
        n, p = pair["negative_item_id"], pair["positive_item_id"]
        assert labels[n]["label"] == 0 and labels[p]["label"] == 1
        assert (
            lookup[n]["answer_token_count"]
            == lookup[p]["answer_token_count"]
            == pair["answer_token_count"]
        )
        used.extend([n, p])
    assert len(used) == len(set(used))
    work.update(test_rows=[dict(item_id="a", answer_length_tertile="short", answer_token_count=1)])
    result = a.lengths(
        work, np.array([0]), {a.PRIMARY: np.array([0.1]), a.CONTROL: np.array([0.2])}
    )
    assert result["length_matched_pairs"]["pair_count"] == 0
    assert result["length_matched_pairs"]["measured"] is False


def test_mask_drift_fails_closed(fixture):
    """SCENARIO-REPORT-10042-CERTIFICATION: no reselection of frozen decisions."""
    work, _ = fixture
    values = work["static_rows"][0]["arms"][a.PRIMARY]["fst_cp_accept"]
    values["0.1"] = not values["0.1"]
    y = np.array([i % 2 for i in range(180)])
    with pytest.raises(ValueError, match="mask_drift"):
        a.certification(work, y, a.bootstrap_indices(y, 5))


def test_build_identity_health_and_replay(audited, tmp_path, monkeypatch):
    """REQ-REPORT-10042-ARTIFACT: complete identity, replay and honest primary verdict."""
    work, data = audited
    clock = a.new_clock(a.time.monotonic_ns(), "start")
    a.finish(clock, "launch", tmp_path)
    with pytest.raises(ValueError, match="duplicate_phase"):
        a.finish(clock, "launch", tmp_path)
    health = dict(affects_gate=False, failed=["old"], timeouts=["history"])
    cov = dict(percent_covered=100.0, missing=0, excluded=0)
    value = a.build(work, data, gate_checks(), cov, health, "20261210", clock)
    assert value["codeagent_audit_complete_score"] == 1
    assert value["reproducibility_checksum"] == a.canonical_hash(data)
    assert re.fullmatch(r"sha256:[0-9a-f]{64}", value["reproducibility_checksum"])
    assert value["milestone"] == "2026.12.846"
    assert value["task_id"] == "exp10042-codeagent-decision-audit"
    assert type(value["experiment_id"]) is int and value["experiment_id"] == 10042
    assert type(value["random_seed"]) is int and value["random_seed"] == 10034
    assert a.build(work, data, [], cov, health, "date", clock)["verdict_class"] == "disqualified"
    for score, verdict in [(0, "null"), (1, "positive")]:
        edited = dict(data, prospective_energy_increment_score=score)
        assert (
            a.build(work, edited, gate_checks(), cov, health, "date", clock)["verdict_class"]
            == verdict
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
    """REQ-REPORT-10042-GATES: clean/info pass; warning/critical fail closed."""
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


def test_qualification_and_bounded_health(tmp_path, monkeypatch):
    """REQ-REPORT-10042-GATES: run inventory includes consumers and no exclusions."""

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
    """SCENARIO-REPORT-10042-ARTIFACT: canonical publication follows owned checks."""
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
    assert json.loads(output.read_text())["codeagent_audit_complete_score"] == 1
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


def test_localization_and_three_way_fdr(audited):
    """REQ-REPORT-10042-LOCALIZATION: frozen discoveries share context draws."""
    work, data = audited
    summary = data["token_span_localization_summary"]
    fdr = data["span_fdr_ebh_vs_smoothed_ct_test180"]
    assert set(summary["arms"]) == set(a.TOKEN)
    assert summary["shared_draws_checksum"] == data["shared_bootstrap_draws_checksum"]
    assert fdr["shared_draws_checksum"] == data["shared_bootstrap_draws_checksum"]
    assert fdr["randomization_seed"] == 10040 and fdr["bootstrap_seed"] == 10034
    assert fdr["target_certificate_claimed"] is False
    for arm in a.TOKEN:
        assert isinstance(summary["arms"][arm]["token_auroc"], float)
        assert isinstance(summary["arms"][arm]["span_auroc"], float)
        policy = work["heads"]["token_policies"][arm]
        for q in ["0.1", "0.2"]:
            cells = fdr["arms"][arm][q]
            assert set(cells) == {
                "discrete_bh",
                "discrete_by",
                "smoothed_bh",
                "smoothed_by",
                "betting_ebh",
            }
            for name, cell in cells.items():
                if name == "betting_ebh":
                    frozen = policy["betting_ebh"][q]["window_ebh"]
                else:
                    scheme, method = name.split("_")
                    frozen = policy[scheme][q]["window_" + method]
                assert cell["rejected_indices"] == frozen["rejected_indices"]
                assert 0 <= cell["empirical_fdp"] <= 1 and 0 <= cell["recall"] <= 1
    assert len(data["rows"]) == 180
    assert all("token_span_metrics" in row and "token_truth" in row for row in data["rows"])
    strata = data["official_vs_train_strata_summary"]
    assert strata["requested_counts"] == {"official_test_00000": 54, "disjoint_train_00002": 126}
    assert strata["requested_counts_match_sealed_roster"] is False
    assert sum(v["sample_size"] for v in strata["strata"].values()) == 180
    assert sum(v["sample_size"] for v in data["length_512_strata_summary"].values()) == 180
    assert len(data["transfer_fourteen_source_summary"]["ranking_by_auroc"]) == 14
    assert data["shifted_learning_summary"]["target_L_pad"] == 1024


@pytest.mark.parametrize("kind", ["pvalue", "evalue", "window", "discovery"])
def test_localization_drift_rejected(fixture, kind):
    """SCENARIO-REPORT-10042-LOCALIZATION: altered sealed controllers fail."""
    work, labels = fixture
    values = work["token_rows"][0]["arms"][a.TOKEN[0]]
    if kind == "pvalue":
        values["pvalues"][0] = -1
    elif kind == "evalue":
        values["windows"][0]["evalue"] += 1
    elif kind == "window":
        values["windows"][0]["end"] -= 1
    else:
        work["heads"]["token_policies"][a.TOKEN[0]]["betting_ebh"]["0.1"]["window_ebh"][
            "rejected_indices"
        ] = [-1]
    y = np.array([labels[r["item_id"]]["label"] for r in work["test_rows"]])
    with pytest.raises(ValueError, match="drift"):
        a.localization(work, labels, a.bootstrap_indices(y, 5))


def test_bootstrap_loss_and_conditional_empty_risk():
    """SCENARIO-REPORT-10042-SCIENCE: loss and empty risk remain honest."""
    result = a.paired(
        "t",
        "c",
        {
            "t": {"auroc": np.zeros(4), "brier": np.ones(4)},
            "c": {"auroc": np.ones(4), "brier": np.zeros(4)},
        },
        {"t": {"auroc": 0.0, "brier": 1.0}, "c": {"auroc": 1.0, "brier": 0.0}},
        "checksum",
    )
    assert result["result"] == "loss"
    assert a.ci([0.0, 0.0], 0.0)["result"] == "null"


def test_authentication_checks_hash_before_parsing(public, monkeypatch):
    """SCENARIO-REPORT-10042-CUSTODY: top-level SHA drift fails before labels."""
    pins = dict(a.PINS)
    first = next(iter(pins))
    pins[first] = "sha256:" + "0" * 64
    monkeypatch.setattr(a, "PINS", pins)
    with pytest.raises(ValueError, match="reference_hash"):
        a.authenticate(a.ROOT)


def test_token_panel_range_and_probability_guards(fixture):
    """REQ-REPORT-10042-CUSTODY: malformed predictions cannot reach evaluation."""
    work, _ = fixture
    bad = deepcopy(work)
    bad["token_rows"][0]["arms"][a.TOKEN[0]]["probability"][0] = float("nan")
    with pytest.raises(ValueError, match="token_support"):
        a.panels(bad)
    bad = deepcopy(work)
    bad["static_rows"][0]["arms"][a.PRIMARY]["probability"] = 2
    with pytest.raises(ValueError, match="prediction_support"):
        a.panels(bad)
