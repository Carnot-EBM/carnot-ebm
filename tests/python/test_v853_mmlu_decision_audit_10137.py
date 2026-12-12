"""REQ-V853-MMLU-AUD-1: use synthetic truth before the single real audit."""

from copy import deepcopy
import json
from pathlib import Path
import runpy
import subprocess
import sys
from typing import Any
from unittest.mock import Mock

import numpy as np
import pytest
from scipy.stats import rankdata

import carnot.reporting.mmlu_decision_audit_10137 as a
from carnot.reporting.mmlu_admission_10134 import verifier_check
from carnot.reporting.mmlu_prospective_energy_10135 import ARMS as STATIC, PRIMARY, SOURCES
from carnot.reporting.mmlu_shifted_self_learning_10136 import ARMS as ONLINE
from carnot.reporting.current_work_receipt import atomic_json, canonical_hash
from carnot.reporting.nlifever_decision_audit_9935 import bootstrap_distribution
from carnot.reporting.prospective_decision_audit_9801 import read, reference

Json = dict[str, Any]


@pytest.fixture(scope="module")
def public() -> Json:
    """REQ-V853-MMLU-AUD-1: authenticate without evaluator reads."""
    return a.authenticate(a.ROOT)


@pytest.fixture
def synthetic(public: Json, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> tuple[Json, Json]:
    """SCENARIO-V853-MMLU-AUD-1: use a private synthetic vault."""
    work = deepcopy(public)
    labels = {r["item_id"]: dict(label=i % 2) for i, r in enumerate(work["test_rows"])}
    path = tmp_path / "synthetic.json"
    atomic_json(path, dict(rows=[dict(item_id=k, **v) for k, v in labels.items()]))
    work.update(label_reference=reference(path), opening_marker=str(tmp_path / "opening.json"))
    monkeypatch.setattr(a, "DRAWS", 25)
    return work, labels


@pytest.fixture
def audited(synthetic: tuple[Json, Json]) -> tuple[Json, Json]:
    """REQ-V853-MMLU-AUD-4: retain all synthetic item comparisons."""
    work, labels = synthetic
    assert a.open_labels(work) == labels
    return work, a.audit(work, labels)


def checks() -> list[Json]:
    """REQ-V853-MMLU-AUD-5: enumerate the required gate names."""
    return [dict(name=n, passed=True) for n in sorted(a.REQUIRED)]


def coverage() -> Json:
    """REQ-V853-MMLU-AUD-5: represent a complete owned coverage receipt."""
    return dict(percent_covered=100.0, missing=0, excluded=0)


def test_identity_and_public_custody(public: Json, monkeypatch: pytest.MonkeyPatch) -> None:
    """REQ-V853-MMLU-AUD-6: require exact identity and zero model loading."""
    meta = a.metadata()
    assert meta["milestone"] == "2026.12.853"
    assert meta["task_id"] == "exp10137-mmlu-decision-audit"
    assert type(meta["experiment_id"]) is int and meta["experiment_id"] == 10137
    assert type(meta["random_seed"]) is int and meta["random_seed"] == 10137
    assert meta["gate_policy"] == "current_milestone_only_v1"
    assert meta["verifier_is_oracle"] is False and meta["MODEL_SPECS"] == []
    assert meta["inference_substrate_class"] == "no_model_load"
    assert public["seals_authenticated"] and not public["labels_opened"]
    assert len(STATIC) == 30 and len(ONLINE) == 8 and len(SOURCES) == 19
    original = read

    def guard(ref: Json) -> Json:
        assert "evaluator_vault" not in ref["path"]
        value = original(ref)
        if Path(ref["path"]).name == "prediction_seal.json":
            value["payload_sha256"] = "tampered"
        return value

    monkeypatch.setattr(a, "read", guard)
    with pytest.raises(ValueError, match="static_seal"):
        a.authenticate(a.ROOT)


def test_single_open(synthetic: tuple[Json, Json], monkeypatch: pytest.MonkeyPatch) -> None:
    """REQ-V853-MMLU-AUD-1: write the receipt before one vault read."""
    work, labels = synthetic
    original, reads = Path.read_bytes, []

    def spy(path: Path) -> bytes:
        if str(path) == work["label_reference"]["path"]:
            assert Path(work["opening_marker"]).exists()
            reads.append(path)
        return original(path)

    monkeypatch.setattr(Path, "read_bytes", spy)
    assert a.open_labels(work) == labels
    assert a.restore_labels(deepcopy(work), work) == labels
    assert len(reads) == 1
    with pytest.raises(ValueError, match="already_opened"):
        a.open_labels(work)
    work["seals_authenticated"] = False
    with pytest.raises(ValueError, match="authentication"):
        a.open_labels(work)
    receipt = read(work["opening_receipt_reference"])
    receipt["test300_label_open_count"] = 2
    atomic_json(Path(work["opening_marker"]), receipt)
    work["opening_receipt_reference"] = reference(Path(work["opening_marker"]))
    with pytest.raises(ValueError, match="opening_drift"):
        a.restore_labels(work, work)


def test_invalid_truth_and_panels(synthetic: tuple[Json, Json]) -> None:
    """SCENARIO-V853-MMLU-AUD-1: malformed truth consumes the receipt."""
    work, _ = synthetic
    path = Path(work["label_reference"]["path"])
    atomic_json(path, dict(rows=[]))
    work["label_reference"] = reference(path)
    with pytest.raises(ValueError, match="label_support"):
        a.open_labels(work)
    assert Path(work["opening_marker"]).exists()
    for key in ("test_rows", "static_rows", "online_rows"):
        bad = deepcopy(work)
        bad[key] = bad[key][:-1]
        with pytest.raises(ValueError, match="support"):
            a.panels(bad)


def test_bootstrap_and_holm() -> None:
    """REQ-V853-MMLU-AUD-2: verify tied ranks and family adjustment independently."""
    y, p = np.array([0, 1, 0, 1]), np.array([0.1, 0.4, 0.4, 0.9])
    ids = a.bootstrap_indices(y, 80)
    assert np.array_equal(ids, a.bootstrap_indices(y, 80))
    assert a.BOOTSTRAP_SEED == 10118
    bt = bootstrap_distribution(p, y, ids)
    for i, ix in enumerate(ids):
        yy, pp = y[ix], p[ix]
        n = yy.sum()
        assert bt["auroc"][i] == pytest.approx(
            (sum(rankdata(pp) * yy) - n * (n + 1) / 2) / (n * (len(yy) - n))
        )
        assert bt["brier"][i] == pytest.approx(np.mean((pp - yy) ** 2))
    with pytest.raises(ValueError, match="class_support"):
        a.bootstrap_indices([0, 0], 1)
    measured = {"t": dict(auroc=0.8, brier=0.1), "c": dict(auroc=0.5, brier=0.3)}
    dist = {
        "t": dict(auroc=np.full(200, 0.8), brier=np.full(200, 0.1)),
        "c": dict(auroc=np.full(200, 0.5), brier=np.full(200, 0.3)),
    }
    win = a.paired("t", "c", dist, measured, "h")
    a.holm([win])
    assert a.primary_pass(win)
    assert not a.primary_pass(a.paired("c", "t", dist, measured, "h"))
    assert not a.primary_pass(a.paired("t", "t", dist, measured, "h"))
    family = [
        dict(auroc=dict(p_value=0.01), brier=dict(p_value=0.04)),
        dict(auroc=dict(p_value=0.03), brier=dict(p_value=0.8)),
    ]
    a.holm(family)
    assert [family[0]["auroc"]["holm_adjusted_p"], family[1]["auroc"]["holm_adjusted_p"]] == [
        0.04,
        0.09,
    ]
    assert not family[0]["brier"]["holm_reject"]
    assert a.stratum(np.array([0]), {})["measured"] is False


def test_rows_and_frozen_policies(audited: tuple[Json, Json]) -> None:
    """REQ-V853-MMLU-AUD-3: every policy and headline has item evidence."""
    work, data = audited
    assert len(data["rows"]) == len(data["per_unit_rows"]) == 300
    assert data["rows"] == data["per_unit_rows"]
    assert len(data["static_arm_metrics"]) == 30 and len(data["online_arm_metrics"]) == 8
    assert data["bootstrap_seed"] == 10118 and data["bootstrap_draws"] == 25
    transfer = data["nineteen_source_transfer_summary"]
    assert transfer["source_count"] == 19 and len(transfer["zero_shot_heads"]) == 19
    assert transfer["refitting_performed"] is False
    assert set(data["tract_tertile_summary"]["tertiles"]) == {"short", "medium", "long"}
    assert len(data["shifted_self_learning_audit_summary"]["contrasts"]) == 10
    for arm, summary in data["static_arm_metrics"].items():
        units = [r["item_metrics"][arm] for r in data["rows"]]
        assert summary["brier"] == pytest.approx(np.mean([r["squared_error"] for r in units]))
        assert summary["auroc"] == pytest.approx(np.mean([r["auc_contribution"] for r in units]))
        for lane, targets in data["conformal_and_tail_risk_audit_summary"]["arms"][arm][
            "lanes"
        ].items():
            for alpha, cell in targets.items():
                mask = [r["policies"][lane][alpha]["accept"] for r in units]
                assert cell["accepted_count"] == sum(mask)
                assert cell["target_certificate_claimed"] is False
                if not sum(mask):
                    assert cell["accepted_error"] == "undefined_no_accepted_items"
        assert data["bcea_three_way_summary"]["arms"][arm]["evidence_acquired"] is False
    assert work["labels_opened"]
    assert len(data["rows"][0]["comparisons"]) == len(data["paired_bootstrap_contrasts"])


def test_mask_drift(synthetic: tuple[Json, Json]) -> None:
    """SCENARIO-V853-MMLU-AUD-3: frozen actions cannot change after opening."""
    work, labels = synthetic
    work["static_rows"][0]["arms"][PRIMARY]["accepts"]["fst_cp"] ^= True
    with pytest.raises(ValueError, match="mask_drift"):
        a.audit(work, labels)


@pytest.mark.parametrize("severity,passed", [(-1, True), (0, True), (1, False), (2, False)])
def test_unified_verifier(severity: int, passed: bool) -> None:
    """REQ-V853-MMLU-AUD-5: test clean, info, warn, and critical branches."""
    report = dict(
        loaded=True,
        max_severity=severity,
        warning_count=int(severity == 1),
        critical_count=int(severity == 2),
        flags=[]
        if severity == -1
        else [dict(severity={0: "info", 1: "warn", 2: "crit"}[severity])],
    )
    report["flag_count"] = int(severity >= 0)
    assert verifier_check(report, False, 1 if severity >= 0 else 0) is passed
    assert not verifier_check(report, True, 0)
    assert not verifier_check({}, False, 0)


def test_build_and_replay(
    audited: tuple[Json, Json], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """REQ-V853-MMLU-AUD-6: reject changed science and verdicts during replay."""
    work, data = audited
    clock = a.new_clock()
    a.finish(clock, "test", tmp_path)
    health = dict(ran=[], failed=["old"], timeouts=["old"], affects_gate=False)
    value = a.build(work, data, checks(), coverage(), health, "20261212", clock)
    assert value["mmlu_audit_complete_score"] == 1
    assert value["verdict_class"] in ("positive", "null")
    assert value["reproducibility_checksum"] == canonical_hash(data)
    assert value["reproducibility_checksum"].startswith("sha256:")
    assert len(value["reproducibility_checksum"].removeprefix("sha256:")) == 64
    assert value["honest_verdict"] == value["verdict_class"]
    assert (
        a.build(work, data, [], coverage(), health, "20261212", clock)["verdict_class"]
        == "disqualified"
    )
    for lower, verdict in [(0.1, "positive"), (0.0, "null")]:
        changed = dict(data)
        changed["primary_gap_oracle_distinct_summary"] = {
            k: dict(lower=lower, holm_reject=True) for k in ("auroc", "brier")
        }
        assert (
            a.build(work, changed, checks(), coverage(), health, "20261212", clock)["verdict_class"]
            == verdict
        )
    path = tmp_path / "artifact.json"
    atomic_json(path, value)
    monkeypatch.setattr(a, "authenticate", lambda root: dict(work))
    assert a.replay(path) == 0
    value["rows"][0]["label"] ^= 1
    atomic_json(path, value)
    with pytest.raises(ValueError, match="reduction_drift"):
        a.replay(path)


def test_gate_execution(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """REQ-V853-MMLU-AUD-5: verify gate commands and measured 100.0% coverage."""
    fake_cov = Mock()
    fake_cov.analysis2.return_value = ("x", [1, 2], [], [], "")
    monkeypatch.setattr(a, "Coverage", Mock(return_value=fake_cov))
    monkeypatch.setattr(a, "code_importers", lambda *args: ["tests/python/test_consumer.py"])
    calls: list[tuple[str, list[str]]] = []

    def run(name: str, argv: list[str], raw: Path, timeout: float = 300) -> Json:
        calls.append((name, argv))
        return dict(name=name, passed=True)

    monkeypatch.setattr(a, "run", run)
    gate, cov = a.qualify(tmp_path)
    assert cov["percent_covered"] == 100.0 and cov["missing"] == cov["excluded"] == 0
    assert all(c["passed"] for c in gate)
    assert "tests/python/test_consumer.py" in next(v for n, v in calls if n == "owned_pytest")
    assert "--strict" in next(v for n, v in calls if n == "mypy")
    fake_cov.analysis2.return_value = ("x", [], [], [], "")
    assert a.qualify(tmp_path)[1]["percent_covered"] == 0.0
    stop = Mock()
    stop.wait.side_effect = [False, True]
    a.heartbeat(stop, a.new_clock())


def test_child_guards_and_health(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """REQ-V853-MMLU-AUD-5: health failures remain outside the owned gate."""
    out, err = tmp_path / "out.json", tmp_path / "err.txt"
    atomic_json(out, dict(reports=[dict(loaded=True, max_severity=-1, flags=[])], flagged_count=0))
    err.write_text("ERROR historical failure\n")
    receipt = dict(
        passed=True,
        timed_out=False,
        exit_code=0,
        stdout_reference=reference(out),
        stderr_reference=reference(err),
    )
    monkeypatch.setattr(a, "command", lambda *args: deepcopy(receipt))
    assert a.run("test", [], tmp_path)["passed"]
    assert all(c["passed"] for c in a.artifact_checks(out, tmp_path))
    assert a.artifact_checks(out, tmp_path)[1]["report"]["reports"][0]["warning_count"] == 0
    assert len(a.artifact_checks(out, tmp_path, include_cold=False)) == 2
    receipt.update(passed=False, timed_out=True)
    health = a.health_run(tmp_path)
    assert health["timeouts"] and health["failure_details"] and not health["affects_gate"]
    assert not a.artifact_checks(out, tmp_path)[1]["passed"]
    receipt.update(passed=True, timed_out=False)
    assert not a.health_run(tmp_path)["failed"]
    atomic_json(out, dict(reports=[], flagged_count=0))
    assert not a.artifact_checks(out, tmp_path)[1]["passed"]


def test_runner_and_outside_checkout(
    audited: tuple[Json, Json], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """SCENARIO-V853-MMLU-AUD-6: run the entry script from outside the checkout."""
    work, data = audited
    data = dict(primary_gap_oracle_distinct_summary=data["primary_gap_oracle_distinct_summary"])
    monkeypatch.setattr(a, "authenticate", lambda root: deepcopy(work))
    monkeypatch.setattr(a, "audit", lambda w, labels: deepcopy(data))
    monkeypatch.setattr(a, "qualify", lambda raw: (checks(), coverage()))
    monkeypatch.setattr(a, "artifact_checks", lambda *args, **kwargs: [])
    monkeypatch.setattr(
        a, "health_run", lambda raw: dict(ran=[], failed=[], timeouts=[], affects_gate=False)
    )
    out = tmp_path / "published.json"
    assert a.main(["--output", str(out), "--raw", str(tmp_path / "raw")]) == 0
    assert json.loads(out.read_bytes())["mmlu_audit_complete_score"] == 1
    work["opening_marker"] = str(tmp_path / "fresh" / "opening.json")
    work["labels_opened"] = False
    assert a.main(["--output", str(out), "--raw", str(tmp_path / "freshraw")]) == 0
    monkeypatch.setattr(a, "replay", lambda path: 0)
    assert a.main(["--cold-replay", str(out)]) == 0
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(sys, "argv", [str(a.ROOT / a.CLI), "--cold-replay", str(out)])
    with pytest.raises(SystemExit) as stopped:
        runpy.run_path(str(a.ROOT / a.CLI), run_name="__main__")
    assert stopped.value.code == 0


def test_real_cold_process(
    audited: tuple[Json, Json], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """SCENARIO-V853-MMLU-AUD-6: replay synthetic evidence in an outside child process."""
    work, data = audited
    value = a.build(
        work,
        data,
        checks(),
        coverage(),
        dict(ran=[], failed=[], timeouts=[], affects_gate=False),
        "20261212",
        a.new_clock(),
    )
    path, fixture = tmp_path / "artifact.json", tmp_path / "work.json"
    atomic_json(path, value)
    atomic_json(fixture, work)
    code = (
        "import json,runpy,sys;sys.path.insert(0,sys.argv[1]);"
        "import carnot.reporting.mmlu_decision_audit_10137 as a;"
        "a.DRAWS=25;w=json.load(open(sys.argv[2]));a.authenticate=lambda root:w;"
        "sys.argv=[sys.argv[3],'--cold-replay',sys.argv[4]];"
        "runpy.run_path(sys.argv[0],run_name='__main__')"
    )
    a.progress("synthetic_cold_process_before")
    result = subprocess.run(
        [
            sys.executable,
            "-c",
            code,
            str(a.ROOT / "python"),
            str(fixture),
            str(a.ROOT / a.CLI),
            str(path),
        ],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        timeout=90,
    )
    a.progress("synthetic_cold_process_after")
    assert result.returncode == 0, result.stdout + result.stderr
    assert "cold_replay_after_passed=true_vault_reads=0" in result.stdout


def test_extended_policies_and_strata(audited: tuple[Json, Json]) -> None:
    """REQ-V853-MMLU-AUD-3: check all frozen policy lanes and discipline rows."""
    work, data = audited
    groups = data["macro_discipline_stratification_summary"]["strata"]
    assert set(groups) == {"STEM", "Humanities", "Social Sciences", "Other"}
    assert sum(g["sample_size"] for g in groups.values()) == 300
    for name in ("geoca", "tecp", "cpr"):
        summary = data[name + "_conformal_summary"]
        assert summary["target_certificate_claimed"] is False
        assert len(summary["arms"]) == 30
    for arm, summary in data["conformal_and_tail_risk_audit_summary"]["arms"].items():
        assert set(summary["extra_lanes"]) == {
            "compcrc",
            "scope",
            "score",
            "cfc_pac",
            "caelum",
            "geoca",
            "tecp",
            "cpr",
        }
        for lane, targets in summary["extra_lanes"].items():
            for alpha, cell in targets.items():
                assert cell["accepted_count"] == sum(
                    r["item_metrics"][arm]["policies"][lane][alpha]["accept"] for r in data["rows"]
                )
                assert not cell["target_certificate_claimed"]
    assert data["hallufield_thermo_summary"]["full_paper_replication"] is False
    assert data["fes_proxy_summary"]["attention_spectra_used"] is False
    assert work["regime_comparison"]["hypotheses"]["ragtruth_qa"]["runtime"] == "C2->C2"


def test_compact_size_and_strict_rows(audited: tuple[Json, Json], tmp_path: Path) -> None:
    """REQ-V853-MMLU-AUD-6: bind full evidence and verify the final primary schema."""
    work, data = audited
    value = a.build(
        work,
        data,
        checks(),
        coverage(),
        dict(ran=[], failed=[], timeouts=[], affects_gate=False),
        "20261212",
        a.new_clock(),
    )
    assert a.expand({k: value[k] for k in value["science_keys"]}) == data
    assert value["owned_statement_coverage"]["percent_covered"] == 100.0
    path = tmp_path / "primary.json"
    a.write_primary(path, value)
    assert path.stat().st_size < 10_000_000
    result = a.run(
        "row_lint",
        [
            sys.executable,
            str(a.ROOT / "scripts/verdict_row_consistency_lint.py"),
            "--strict",
            str(path),
        ],
        tmp_path / "checks",
    )
    assert result["exit_code"] == 0 and result["passed"]
    with pytest.raises(ValueError, match="primary_json_size"):
        a.write_primary(path, dict(large="x" * 10_000_000))
    ref = value["compact_sidecar_references"]["units"]
    Path(ref["path"]).write_text("{}")
    with pytest.raises(ValueError, match="reference_hash"):
        a.expand({k: value[k] for k in value["science_keys"]})


def test_extra_action_drift(synthetic: tuple[Json, Json]) -> None:
    """SCENARIO-V853-MMLU-AUD-3: reject changed proxy and cascade actions."""
    work, labels = synthetic
    work["static_rows"][0]["arms"][PRIMARY]["accepts"]["tecp"] ^= True
    with pytest.raises(ValueError, match="extra_mask_drift"):
        a.audit(work, labels)


def test_info_report_with_nonzero_flags(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """SCENARIO-V853-MMLU-AUD-5: info flags with exit one must pass the artifact gate."""
    out = tmp_path / "report.json"
    atomic_json(
        out,
        dict(
            reports=[dict(loaded=True, max_severity=0, flag_count=1, flags=[dict(severity="info")])]
        ),
    )
    receipt = dict(passed=False, timed_out=False, exit_code=1, stdout_reference=reference(out))
    monkeypatch.setattr(a, "command", lambda *args: deepcopy(receipt))
    gate = a.artifact_checks(out, tmp_path, include_cold=False)[0]
    assert gate["passed"] and gate["exit_code"] == 1
    assert gate["report"]["reports"][0]["flag_count"] >= 1
