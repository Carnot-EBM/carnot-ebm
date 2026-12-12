"""REQ-V855-MUSR-AUDIT-1: test custody with synthetic truth first."""

from copy import deepcopy
import hashlib
import json
import math
from pathlib import Path
import runpy
import subprocess
import sys
from typing import Any
from unittest.mock import Mock

import numpy as np
import pytest
from scipy.stats import rankdata

import carnot.reporting.musr_decision_audit_10158 as a
from carnot.reporting.current_work_receipt import atomic_json, canonical_hash
from carnot.reporting.mmlu_admission_10134 import verifier_check
from carnot.reporting.mmlu_decision_audit_10137 import new_clock
from carnot.reporting.nlifever_decision_audit_9935 import bootstrap_distribution
from carnot.reporting.prospective_decision_audit_9801 import read, reference

Json = dict[str, Any]


@pytest.fixture(scope="module")
def public() -> Json:
    """SCENARIO-V855-MUSR-AUDIT-1: authenticate without TEST access."""
    return a.authenticate(a.ROOT)


@pytest.fixture
def synthetic(public: Json, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Json:
    """REQ-V855-MUSR-AUDIT-1: isolate all label reads."""
    work = deepcopy(public)
    vault = tmp_path / "vault.json"
    atomic_json(
        vault,
        dict(
            rows=[dict(item_id=r["item_id"], label=i % 2) for i, r in enumerate(work["test_rows"])]
        ),
    )
    work.update(label_reference=reference(vault), opening_marker=str(tmp_path / "receipt.json"))
    monkeypatch.setattr(a, "DRAWS", 32)
    return work


@pytest.fixture
def measured(synthetic: Json) -> tuple[Json, Json]:
    """REQ-V855-MUSR-AUDIT-2: reduce synthetic outcomes."""
    labels = a.open_labels(synthetic)
    return synthetic, a.audit(synthetic, labels)


def gate_rows() -> list[Json]:
    return [dict(name=n, passed=True) for n in sorted(a.REQUIRED)]


def covered() -> Json:
    return dict(percent_covered=100.0, missing=0, excluded=0)


def test_authentication(public: Json, monkeypatch: pytest.MonkeyPatch) -> None:
    """REQ-V855-MUSR-AUDIT-1: reject seal drift before opening."""
    assert public["seals_authenticated"] and len(public["static_rows"]) == 90
    assert len(public["arms"]) == 31 and len(public["online_arms"]) == 8
    original = read

    def changed(ref: Json) -> Json:
        assert "evaluator_vault" not in ref["path"]
        value = original(ref)
        if Path(ref["path"]).name == "seal.json":
            value["test_label_access_count"] = 1
        return value

    monkeypatch.setattr(a, "read", changed)
    with pytest.raises(ValueError, match="online_seal"):
        a.authenticate(a.ROOT)


def test_single_open(synthetic: Json, monkeypatch: pytest.MonkeyPatch) -> None:
    """SCENARIO-V855-MUSR-AUDIT-1: count raw vault reads."""
    original, reads = Path.read_bytes, []

    def spy(path: Path) -> bytes:
        if str(path) == synthetic["label_reference"]["path"]:
            assert Path(synthetic["opening_marker"]).exists()
            reads.append(path)
        return original(path)

    monkeypatch.setattr(Path, "read_bytes", spy)
    labels = a.open_labels(synthetic)
    assert a.restore_labels(synthetic, synthetic) == labels and len(reads) == 1
    with pytest.raises(ValueError, match="already_opened"):
        a.open_labels(synthetic)
    synthetic["seals_authenticated"] = False
    with pytest.raises(ValueError, match="authentication"):
        a.open_labels(synthetic)


def test_bad_labels(synthetic: Json) -> None:
    """REQ-V855-MUSR-AUDIT-1: malformed truth consumes the opening."""
    path = Path(synthetic["label_reference"]["path"])
    atomic_json(path, dict(rows=[]))
    synthetic["label_reference"] = reference(path)
    with pytest.raises(ValueError, match="label_support"):
        a.open_labels(synthetic)
    assert Path(synthetic["opening_marker"]).exists()


def test_bootstrap() -> None:
    """SCENARIO-V855-MUSR-AUDIT-2: compare tied ranks independently."""
    y, p = np.array([0, 1, 0, 1]), np.array([0.1, 0.4, 0.4, 0.9])
    ids = a.bootstrap_indices(y, 80)
    assert np.array_equal(ids, a.bootstrap_indices(y, 80)) and a.BOOTSTRAP_SEED == 10141
    dist = bootstrap_distribution(p, y, ids)
    for i, ix in enumerate(ids):
        yy, pp = y[ix], p[ix]
        n = yy.sum()
        assert dist["auroc"][i] == pytest.approx(
            (sum(rankdata(pp) * yy) - n * (n + 1) / 2) / (n * (len(yy) - n))
        )
        assert dist["brier"][i] == pytest.approx(np.mean((pp - yy) ** 2))
    with pytest.raises(ValueError, match="class_support"):
        a.bootstrap_indices([0, 0], 2)
    assert not a.primary_pass(dict(auroc=dict(lower=0.0), brier=dict(lower=0.1)))
    assert a.primary_pass(dict(auroc=dict(lower=0.1), brier=dict(lower=0.1)))


@pytest.mark.parametrize("severity,passed", [(-1, True), (0, True), (1, False), (2, False)])
def test_verifier_branches(severity: int, passed: bool) -> None:
    """REQ-V855-MUSR-AUDIT-5: info flags must pass with exit one."""
    flags = (
        []
        if severity == -1
        else [dict(kind="NOTE", severity={0: "info", 1: "warning", 2: "critical"}[severity])]
    )
    report: Json = dict(
        loaded=True,
        max_severity=severity,
        flags=flags,
        flag_count=len(flags),
        warning_count=int(severity == 1),
        critical_count=int(severity == 2),
    )
    assert verifier_check(report, False, int(severity >= 0)) is passed
    if severity == 0:
        assert report["flag_count"] >= 1


def test_science(measured: tuple[Json, Json]) -> None:
    """REQ-V855-MUSR-AUDIT-3: retain all masks, strata, and source arms."""
    work, data = measured
    assert data["test_item_count"] == 90 and data["bootstrap_draws"] == 32
    assert data["primary_comparison"]["treatment"] == "localized_contrastive_energy"
    assert data["primary_comparison"]["control"] == "probability_length_rich"
    assert data["combined_rich_comparison"]["treatment"] == "combined_rich"
    assert data["cgm_comparison"]["control"] == "cgm_prob_control"
    assert len(data["zero_shot_transfer_summary"]["heads"]) == 20
    assert set(data["subtask_strata_summary"]) == {
        "murder_mystery",
        "object_placements",
        "team_allocation",
    }
    assert len(data["full_rows"]) == 90 and len(data["full_rows"][0]["arms"]) == 39
    assert set(data["conformal_audit_summary"]["arms"]) == set(work["arms"])
    assert not data["cic_audit_summary"]["target_certificate_claimed"]
    assert data["shifted_self_learning_summary"]["runtime_confound"] is False
    assert data["shifted_self_learning_summary"]["shadows"]["cop"]["non_interfering"]


def test_schema_and_real_guards(measured: tuple[Json, Json], tmp_path: Path) -> None:
    """REQ-V855-MUSR-AUDIT-6: check identity and real artifact guards."""
    work, data = measured
    clock = new_clock()
    value = a.build(
        work,
        a.compact(data, tmp_path),
        gate_rows(),
        covered(),
        dict(affects_gate=False),
        "20261212",
        clock,
    )
    path = tmp_path / "candidate.json"
    a.publish(path, value)
    value = json.loads(path.read_bytes())
    assert value["milestone"] == "2026.12.855"
    assert value["task_id"] == "exp10158-musr-decision-audit" and value["experiment_id"] == 10158
    assert type(value["random_seed"]) is int and value["random_seed"] == 10158
    assert (
        type(value["duration_s"]) is float
        and math.isfinite(value["duration_s"])
        and value["duration_s"] > 0
    )
    assert value["owned_statement_coverage"]["percent_covered"] == 100.0
    assert (
        value["reproducibility_checksum"].startswith("sha256:")
        and len(value["reproducibility_checksum"]) == 71
    )
    assert path.stat().st_size < 10_000_000 and value["verifier_is_oracle"] is False
    for script, options in [
        ("verdict_row_consistency_lint.py", ["--strict"]),
        ("adversarial_verify.py", ["--json"]),
    ]:
        child = subprocess.run(
            [sys.executable, str(a.ROOT / "scripts" / script), *options, str(path)],
            capture_output=True,
            text=True,
            check=False,
        )
        assert child.returncode == 0, child.stdout + child.stderr
    del value["duration_s"]
    atomic_json(path, value)
    child = subprocess.run(
        [sys.executable, str(a.ROOT / "scripts/adversarial_verify.py"), "--json", str(path)],
        capture_output=True,
        text=True,
        check=False,
    )
    assert child.returncode != 0 and "DURATION" in child.stdout.upper()


def test_replay_and_tampering(
    measured: tuple[Json, Json], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """SCENARIO-V855-MUSR-AUDIT-4: reject rehashed changes after replay."""
    work, data = measured
    clock = new_clock()
    value = a.build(
        work,
        a.compact(data, tmp_path),
        gate_rows(),
        covered(),
        dict(affects_gate=False),
        "20261212",
        clock,
    )
    path = tmp_path / "candidate.json"
    a.publish(path, value)
    monkeypatch.setattr(a, "authenticate", lambda root: deepcopy(work))
    assert a.replay(path) == 0
    value["primary_comparison"]["auroc"]["estimate"] = 99
    a.publish(path, value)
    with pytest.raises(ValueError, match="aggregate_drift"):
        a.replay(path)
    value["duration_s"] = 0.0
    a.publish(path, value)
    with pytest.raises(ValueError, match="replay_metadata"):
        a.replay(path)


def test_cold_child(measured: tuple[Json, Json], tmp_path: Path) -> None:
    """REQ-V855-MUSR-AUDIT-4: replay synthetic evidence outside the checkout."""
    work, data = measured
    clock = new_clock()
    value = a.build(
        work,
        a.compact(data, tmp_path),
        gate_rows(),
        covered(),
        dict(affects_gate=False),
        "20261212",
        clock,
    )
    path, work_path = tmp_path / "candidate.json", tmp_path / "work.json"
    a.publish(path, value)
    atomic_json(work_path, work)
    script = (
        "import sys,json;from pathlib import Path;"
        f"sys.path.insert(0,{str(a.ROOT / 'python')!r});"
        "import carnot.reporting.musr_decision_audit_10158 as a;"
        f"a.authenticate=lambda root:json.loads(Path({str(work_path)!r}).read_bytes());"
        f"a.DRAWS=32;raise SystemExit(a.main(['--cold-replay',{str(path)!r}]))"
    )
    child = subprocess.run(
        [sys.executable, "-I", "-c", script],
        cwd="/tmp",
        capture_output=True,
        text=True,
        check=False,
    )
    assert child.returncode == 0, child.stdout + child.stderr
    assert "cold_replay_after_vault_reads=0" in child.stdout


def test_qualify(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """REQ-V855-MUSR-AUDIT-5: gate actual importers and coverage receipts."""
    monkeypatch.setattr(a, "code_importers", lambda *args: ["tests/python/direct_consumer.py"])
    monkeypatch.setattr(a, "run", lambda name, argv, raw: dict(name=name, passed=True, argv=argv))
    cov = Mock()
    cov.analysis2.return_value = ("path", [1, 2], [], [], "")
    monkeypatch.setattr(a, "Coverage", Mock(return_value=cov))
    checks, coverage = a.qualify(tmp_path)
    assert coverage["percent_covered"] == 100.0 and coverage["missing"] == coverage["excluded"] == 0
    assert all(r["passed"] for r in checks)
    assert "tests/python/direct_consumer.py" in checks[0]["tests"]
    assert any("--strict" in r.get("argv", []) for r in checks)
    cov.analysis2.return_value = ("path", [1, 2], [], [2], "")
    assert a.qualify(tmp_path)[1]["percent_covered"] == 50.0


def test_process_checks(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """SCENARIO-V855-MUSR-AUDIT-5: preserve health failures and info acceptance."""
    assert a.run("smoke", [sys.executable, "-c", "print('ok')"], tmp_path)["passed"]
    out, err = tmp_path / "report.json", tmp_path / "stderr"
    atomic_json(
        out,
        dict(
            reports=[
                dict(
                    loaded=True,
                    max_severity=0,
                    flag_count=1,
                    flags=[dict(severity="info", kind="NOTE")],
                )
            ]
        ),
    )
    err.write_text("FAILED old_test\nERROR old_collection\n")
    receipt: Json = dict(
        name="test",
        argv=["pytest"],
        passed=True,
        exit_code=1,
        timed_out=False,
        stdout_reference=reference(out),
        stderr_reference=reference(err),
    )
    monkeypatch.setattr(a, "command", lambda *args: deepcopy(receipt))
    checks = a.artifact_checks(out, tmp_path)
    assert checks[1]["passed"] and checks[1]["reports"][0]["flag_count"] == 1
    receipt.update(passed=False, timed_out=True)
    health = a.health_run(tmp_path)
    assert health["failed"] and health["timeouts"] and len(health["failure_details"]) == 2
    assert health["affects_gate"] is False and not a.artifact_checks(out, tmp_path)[1]["passed"]
    receipt.update(passed=True, timed_out=False)
    assert not a.health_run(tmp_path)["failed"]


def test_main_and_cli(synthetic: Json, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """REQ-V855-MUSR-AUDIT-6: exercise runner entry and retained-label resume."""
    monkeypatch.setattr(a, "authenticate", lambda root: deepcopy(synthetic))
    monkeypatch.setattr(a, "qualify", lambda raw: (gate_rows(), covered()))
    monkeypatch.setattr(a, "artifact_checks", lambda *args: [])
    monkeypatch.setattr(a, "health_run", lambda raw: dict(failed=["old_test"], affects_gate=False))
    path = tmp_path / "published.json"
    argv = ["--output", str(path), "--raw", str(tmp_path / "raw")]
    assert a.main(argv) == a.main(argv) == 0
    value = json.loads(path.read_bytes())
    assert value["musr_audit_complete_score"] == 1 and value["health_run"]["failed"]
    assert value["owned_statement_coverage"]["percent_covered"] == 100.0
    monkeypatch.setattr(a, "replay", lambda path: 0)
    assert a.main(["--cold-replay", str(path)]) == 0
    monkeypatch.setattr(sys, "argv", [str(a.ROOT / a.CLI), "--cold-replay", str(path)])
    with pytest.raises(SystemExit) as exit_value:
        runpy.run_path(str(a.ROOT / a.CLI), run_name="__main__")
    assert exit_value.value.code == 0
    stop = Mock()
    stop.wait.side_effect = [False, True]
    a.heartbeat(stop)


def test_rejections(
    measured: tuple[Json, Json], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """REQ-V855-MUSR-AUDIT-1: reject changed labels, masks, and sidecars."""
    work, data = measured
    bad = deepcopy(work)
    bad["static_rows"][0]["arms"][PRIMARY_NAME]["accepts"]["cic"] = not bad["static_rows"][0][
        "arms"
    ][PRIMARY_NAME]["accepts"]["cic"]
    labels = a.restore_labels(work, work)
    with pytest.raises(ValueError, match="frozen_mask_drift"):
        a.audit(bad, labels)
    receipt = read(work["opening_receipt_reference"])
    receipt["test90_label_open_count"] = 2
    atomic_json(Path(work["opening_marker"]), receipt)
    work["opening_receipt_reference"] = reference(Path(work["opening_marker"]))
    with pytest.raises(ValueError, match="opening_drift"):
        a.restore_labels(work, work)
    with pytest.raises(ValueError, match="primary_size_limit"):
        a.publish(tmp_path / "large.json", dict(padding="x" * 10_000_000))


PRIMARY_NAME = "localized_contrastive_energy"
