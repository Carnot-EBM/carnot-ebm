"""REQ-REPORT-9924-PARITY / REQ-REPORT-9924-GATES: independent frozen replay."""

import copy
import json
from pathlib import Path
import runpy
import subprocess
import sys

import pytest

from carnot.reporting import tool_rust_parity_9924 as p


@pytest.fixture(scope="module")
def data():
    return p.sources(p.ROOT)


@pytest.fixture(scope="module")
def python_rows(data):
    return p.evaluate(data)


def test_sealed_population_and_identity(data, python_rows):
    """REQ-REPORT-9924-ARTIFACT: exact identity is checked before publication."""
    result = p.compare(data, python_rows, python_rows)
    checks = [dict(name=n, passed=True) for n in p.REQUIRED]
    coverage = dict(percent_covered=100.0, missing=0, excluded=0)
    artifact = p.build(data, result, checks, coverage, "20261207", {}, 1.0)
    assert artifact["milestone"] == "2026.12.837"
    assert artifact["task_id"] == "exp9924-tool-rust-parity"
    assert type(artifact["experiment_id"]) is int
    assert artifact["experiment_id"] == 9924
    assert artifact["tool_rust_parity_ready_score"] == 1
    assert result["item_count"] == 900 and result["head_count"] == 17
    assert result["token_head_count"] == 4
    assert result["label_access_count"] == 0
    assert result["max_abs_prob_diff_all_heads"] <= 1e-12
    assert result["max_abs_token_score_diff"] <= 1e-12
    assert result["decision_agreement_rate"] == 1.0
    assert {k for k in result if k.startswith("max_abs_")} == {
        "max_abs_prob_diff_all_heads",
        "max_abs_token_score_diff",
    }
    artifact["python_batch_ms"] = 1e6
    artifact["rust_batch_ms"] = 1e9
    assert p.readiness(checks, coverage) == 1
    assert p.readiness([], coverage) == 0
    assert p.readiness(checks + checks[:1], coverage) == 0
    for key, value in [("percent_covered", 99.0), ("missing", 1), ("excluded", 1)]:
        assert p.readiness(checks, dict(coverage, **{key: value})) == 0
    checks[0]["passed"] = False
    assert (
        p.build(data, result, checks, coverage, "20261207", {}, 0)["verdict_class"]
        == "disqualified"
    )


def test_boundaries_and_null_tables():
    """SCENARIO-REPORT-9924-BOUNDARIES: frozen tables use conservative ties."""
    assert p.null_table([(0.1, 1.0), (0.2, 2 / 3), (0.3, 2 / 3)], 2) == [0.1, 0.3]
    assert p.tail([0.1, 0.3], [0.0, 0.1, 0.2, 0.3, 1.0]) == [1.0, 1.0, 2 / 3, 2 / 3, 1 / 3]
    for pairs, count in [([], 2), ([(0.1, 0.2)], 2), ([(0.1, 1.0), (0.2, 1.1)], 2)]:
        with pytest.raises(ValueError):
            p.null_table(pairs, count)
    assert p.accept(dict(threshold=None, certified=False), 0.1) is False
    assert p.accept(dict(threshold=0.1, certified=True), 0.1) is True
    assert p.accept(dict(threshold=0.1, certified=False), 0.1) is False
    for t in [dict(threshold=2.0, certified=True), dict(threshold=0.1, certified="yes")]:
        with pytest.raises(ValueError):
            p.accept(t, 0.1)


def test_custody_and_tampering(data, python_rows, tmp_path, monkeypatch):
    """REQ-REPORT-9924-CUSTODY: vault access and semantic drift fail closed."""
    original = Path.read_bytes

    def guarded(path):
        assert "label" not in str(path).lower()
        return original(path)

    monkeypatch.setattr(Path, "read_bytes", guarded)
    assert p.sources(p.ROOT)["input"] == data["input"]
    for mutation in ["probability", "decision", "token", "offset", "order", "correction"]:
        altered = copy.deepcopy(python_rows)
        if mutation == "probability":
            altered["rows"][0]["arms"][p.CORE[0]]["probability"] += 1e-5
        elif mutation == "decision":
            altered["rows"][0]["arms"][p.CORE[0]]["decision"] = "wrong"
        elif mutation == "token":
            altered["token_rows"][0]["arms"][p.TOKENS[0]]["probability"][0] += 1e-5
        elif mutation == "offset":
            altered["token_rows"][0]["answer_byte_offsets"][0][0] = 1
        elif mutation == "order":
            altered["rows"].reverse()
        else:
            altered["corrections"][p.CORE[0]]["citeguard_bh"][0] = not altered["corrections"][
                p.CORE[0]
            ]["citeguard_bh"][0]
        with pytest.raises(ValueError):
            p.compare(data, python_rows, altered)
    monkeypatch.setattr(p, "PINS", {**p.PINS, next(iter(p.PINS)): "bad"})
    with pytest.raises(ValueError):
        p.sources(p.ROOT)


def test_native_measurement(data, python_rows, tmp_path, monkeypatch):
    """REQ-REPORT-9924-PARITY: real binary scores every admitted item/token."""
    p.progress("exp9924_test_build_before")
    built = subprocess.run(
        [
            "cargo",
            "build",
            "--release",
            "--bin",
            "contrastive_energy_9924",
            "--features",
            "serde_json/float_roundtrip",
        ],
        cwd=p.ROOT,
        capture_output=True,
        text=True,
        timeout=180,
    )
    p.progress("exp9924_test_build_after")
    assert built.returncode == 0, built.stderr
    monkeypatch.setattr(p, "evaluate", lambda _: python_rows)
    result = p.measure(data, tmp_path)
    assert result["max_abs_prob_diff_all_heads"] <= 1e-12
    assert result["max_abs_token_score_diff"] <= 1e-12
    assert result["decision_agreement_rate"] == 1.0
    monkeypatch.setattr(p, "command", lambda *a: dict(passed=False))
    with pytest.raises(ValueError):
        p.measure(data, tmp_path)
    with pytest.raises(ValueError):
        p.rust_coverage(tmp_path / "native")


def test_gates_and_health(tmp_path, monkeypatch):
    """REQ-REPORT-9924-GATES: missing checks fail; historical failures do not gate."""
    log = tmp_path / "log"
    log.write_text("FAILED old_test\nERROR collection\n")
    calls = []

    def command(name, argv, raw, timeout):
        calls.append((name, argv))
        return dict(
            name=name,
            passed=True,
            timed_out=False,
            wall_time_s=0.01,
            stdout_reference=dict(path=str(log)),
            stderr_reference=dict(path=str(log)),
        )

    class Coverage:
        def __init__(self, **kwargs):
            pass

        def load(self):
            pass

        def analysis2(self, path):
            return path, [1, 2], [], [], ""

    monkeypatch.setattr(p, "command", command)
    monkeypatch.setattr(p, "Coverage", Coverage)
    monkeypatch.setattr(
        p, "rust_coverage", lambda raw: dict(name="rust_line_coverage", passed=True)
    )
    monkeypatch.setattr(p, "code_importers", lambda *a: ["tests/python/consumer.py"])
    checks, coverage = p.qualify(tmp_path)
    assert all(c["passed"] for c in checks)
    assert coverage["percent_covered"] == 100.0
    assert any("tests/python/consumer.py" in argv for _, argv in calls)
    health = p.health_run(tmp_path)
    assert health["affects_gate"] is False
    assert health["passed"]
    monkeypatch.setattr(p, "command", lambda *a: dict(command(*a), passed=False, timed_out=True))
    assert p.health_run(tmp_path)["timeouts"]
    monkeypatch.setattr(Coverage, "analysis2", lambda *a: ("x", [], [], [], ""))
    assert p.qualify(tmp_path)[1]["percent_covered"] == 0


def test_publication_and_rehashed_drift(data, python_rows, tmp_path, monkeypatch):
    """REQ-REPORT-9924-ARTIFACT: checksum alone cannot certify replay."""
    checks = [dict(name=n, passed=True) for n in p.REQUIRED]
    coverage = dict(percent_covered=100.0, missing=0, excluded=0)
    result = p.compare(data, python_rows, python_rows)
    result.update(python_batch_ms=1.0, rust_batch_ms=2.0, observed_speedup_ratio=0.5)
    monkeypatch.setattr(p, "measure", lambda *a: result)
    artifact = p.build(data, result, checks, coverage, "20261207", {}, 1.0)
    output = tmp_path / "candidate.json"
    p.publish(output, artifact)
    assert p.replay(output)["passed"]
    original = json.loads(output.read_bytes())
    for key, val in [
        ("item_count", 899),
        ("tool_rust_parity_ready_score", 0),
        ("milestone", "wrong"),
        ("reproducibility_checksum", "bad"),
    ]:
        altered = dict(original, **{key: val})
        if key == "reproducibility_checksum":
            output.write_text(json.dumps(altered))
        else:
            p.publish(output, altered)
        with pytest.raises(ValueError):
            p.replay(output)
    altered = copy.deepcopy(original)
    altered["source_references"][0]["sha256"] = "bad"
    p.publish(output, altered)
    with pytest.raises(ValueError):
        p.replay(output)
    p.publish(output, original)
    assert p.main(["--replay", str(output)]) == 0
    monkeypatch.setattr(p, "qualify", lambda raw: (checks.copy(), coverage))
    monkeypatch.setattr(p, "sources", lambda root: data)
    monkeypatch.setattr(p, "health_run", lambda raw: dict(affects_gate=False))
    monkeypatch.setattr(p, "command", lambda name, *a: dict(name=name, passed=True))
    monkeypatch.setattr(p, "verifier_check", lambda c: c)
    monkeypatch.setattr(p, "publish", lambda *a: None)
    monkeypatch.setattr(p, "ROOT", tmp_path)
    monkeypatch.setattr(p, "protected", lambda: {})
    monkeypatch.setattr(p, "build", lambda *a: original.copy())
    start = tmp_path / "results/raw" / p.NAME / "preparation/task_start.json"
    start.parent.mkdir(parents=True)
    clock = p.clock_state()
    start.write_text(
        json.dumps(dict(start_utc=clock["started_at"], start_monotonic=clock["began"]))
    )
    assert p.main(["--date", "20261207"]) == 0
    monkeypatch.setattr(
        p, "qualify", lambda raw: ([dict(name="owned_pytest", passed=False)], coverage)
    )
    assert p.main([]) == 1


def test_cli(monkeypatch):
    """REQ-REPORT-9924-GATES: invoke the real owned entry point."""
    monkeypatch.setattr(p, "main", lambda: 0)
    with pytest.raises(SystemExit) as exited:
        runpy.run_path(str(p.ROOT / p.CLI), run_name="__main__")
    assert exited.value.code == 0
    assert sys.executable


def test_native_coverage_receipts(data, tmp_path, monkeypatch):
    """REQ-REPORT-9924-GATES: retain real native coverage receipts and reject failures."""
    source = tmp_path / "source.jsonl"
    source.write_text(json.dumps(dict(executable="/tmp/native-test")) + "\n")
    exported = tmp_path / "export.json"
    summary = dict(
        lines=dict(count=10, covered=10, percent=100.0),
        functions=dict(count=2, covered=2, percent=100.0),
    )
    exported.write_text(
        json.dumps(dict(data=[dict(files=[dict(filename=str(p.ROOT / p.RUST), summary=summary)])]))
    )
    (tmp_path / "profile-main.profraw").write_bytes(b"profile")

    def command(name, *args):
        return dict(
            name=name,
            passed=name != "rust_profile_invalid_usage",
            timed_out=False,
            exit_code=1 if name == "rust_profile_invalid_usage" else 0,
            stdout_reference=dict(path=str(exported if name == "rust_coverage_export" else source)),
        )

    monkeypatch.setattr(p, "command", command)
    monkeypatch.setattr(p, "sources", lambda *a: data)
    assert p.rust_coverage(tmp_path)["passed"]
    monkeypatch.setattr(p, "command", lambda *a: dict(passed=False))
    with pytest.raises(ValueError):
        p.rust_coverage(tmp_path)


def test_dscp_and_window_lanes(data, python_rows):
    """REQ-REPORT-9924-PARITY: every diagnostic decision is independently checked."""
    result = p.compare(data, python_rows, python_rows)
    assert len(result["parity_breakdown"]) == 21
    for arm in p.CORE:
        evidence = result["parity_breakdown"][arm]
        assert evidence["dscp_decision_agreement_rate"] == 1.0
        assert evidence["max_abs_dscp_pvalue_diff"] <= 1e-12
    for arm in p.TOKENS:
        assert len(python_rows["corrections"][arm]["within_document"]) == 900
        assert len(python_rows["token_rows"][0]["arms"][arm]["windows"]) > 0
    for kind in ["dscp", "window_p", "window_e", "within_document"]:
        altered = copy.deepcopy(python_rows)
        if kind == "dscp":
            altered["rows"][0]["arms"][p.CORE[0]]["dscp"]["prediction_set"] = [9]
        elif kind == "within_document":
            altered["corrections"][p.TOKENS[0]]["within_document"][0]["bh"][0] = True
        else:
            window = altered["token_rows"][0]["arms"][p.TOKENS[0]]["windows"][0]
            window["pooled_pvalue" if kind == "window_p" else "evalue"] = 99.0
        with pytest.raises(ValueError):
            p.compare(data, python_rows, altered)


def test_residual_reconstruction_rejects_drift(data):
    """REQ-REPORT-9924-CUSTODY: reconstruct CAL numeric operands without vault reads."""
    arm = p.CORE[0]
    frozen = copy.deepcopy(data["frozen"]["policies"][arm]["dscp"])
    frozen["label_candidate_pvalues"][0][0] = 99.0
    with pytest.raises(ValueError):
        p.residual_operands(data["input"]["rows"], data["sealed"], arm, frozen)
    assert p.ebh([0.0, 1.0]) == [False, False]
    assert p.ebh([100.0, 50.0]) == [True, True]
    with pytest.raises(ValueError):
        p.ebh([])
