"""REQ-MMLURUST-9962: full native replay and fail-closed publication."""

import copy
import json
from pathlib import Path
import runpy
import subprocess

import pytest

from carnot.reporting import mmlupro_rust_parity_9962 as p


@pytest.fixture(scope="module")
def data():
    return p.sources(p.ROOT)


@pytest.fixture(scope="module")
def python_rows(data):
    return p.evaluate(data)


def test_identity_before_publication(data, python_rows):
    """REQ-MMLURUST-9962-2: identity and single top-level score are mandatory."""
    result = p.compare(data, python_rows, python_rows)
    checks = [dict(name=n, passed=True) for n in p.REQUIRED]
    cov = dict(percent_covered=100.0, missing=0, excluded=0)
    artifact = p.build(data, result, checks, cov, "20261208", {}, 1.0)
    assert artifact["milestone"] == "2026.12.840"
    assert artifact["task_id"] == "exp9962-mmlupro-rust-parity"
    assert type(artifact["experiment_id"]) is int
    assert artifact["experiment_id"] == 9962
    assert artifact["mmlupro_rust_parity_ready_score"] == 1
    assert result["item_count"] == 900 and result["head_count"] == 21
    assert result["label_access_count"] == result["unsafe_block_count"] == 0
    assert result["decision_agreement_rate"] == 1.0
    assert result["max_abs_prob_diff_all_heads"] <= 1e-12
    assert [k for k in result if k.startswith("max_abs_")] == ["max_abs_prob_diff_all_heads"]
    assert p.readiness([], cov) == 0
    assert p.readiness(checks + checks[:1], cov) == 0
    for key, value in [("percent_covered", 99.0), ("missing", 1), ("excluded", 1)]:
        assert p.readiness(checks, dict(cov, **{key: value})) == 0
    checks[0]["passed"] = False
    assert p.build(data, result, checks, cov, "x", {}, 0)["verdict_class"] == "disqualified"


def test_annotation_custody_and_drift(data, python_rows, monkeypatch):
    """REQ-MMLURUST-9962-1: evaluator paths remain unopened."""
    original = Path.read_bytes

    def guarded(path):
        assert "evaluator_labels" not in str(path)
        return original(path)

    monkeypatch.setattr(Path, "read_bytes", guarded)
    assert p.sources(p.ROOT)["input"] == data["input"]
    for mutation in ["probability", "decision", "order", "dscp", "hgcrc", "csa"]:
        altered = copy.deepcopy(python_rows)
        arm = altered["rows"][0]["arms"][p.CORE[0]]
        if mutation == "probability":
            arm["probability"] += 1e-4
        elif mutation == "decision":
            arm["decision"] = "wrong"
        elif mutation == "order":
            altered["rows"].reverse()
        elif mutation == "dscp":
            arm["dscp"]["prediction_set"] = [9]
        elif mutation == "hgcrc":
            arm["hgcrc_accept"] = not arm["hgcrc_accept"]
        else:
            arm["csa_accept"][0] = not arm["csa_accept"][0]
        with pytest.raises(ValueError):
            p.compare(data, python_rows, altered)
    monkeypatch.setattr(p, "PINS", {**p.PINS, next(iter(p.PINS)): "bad"})
    with pytest.raises(ValueError):
        p.sources(p.ROOT)


def test_native_measurement(data, tmp_path, monkeypatch):
    """SCENARIO-MMLURUST-9962-1: run every head through the actual Rust process."""
    p.progress("test_native_build_before")
    built = subprocess.run(
        [
            "cargo",
            "build",
            "--release",
            "--bin",
            "contrastive_energy_9962",
            "--features",
            "serde_json/float_roundtrip",
        ],
        cwd=p.ROOT,
        capture_output=True,
        text=True,
        timeout=180,
    )
    p.progress("test_native_build_after")
    assert built.returncode == 0, built.stderr
    result = p.measure(data, tmp_path)
    assert result["decision_agreement_rate"] == 1.0
    assert len(result["parity_breakdown"]) == 21
    assert result["max_abs_prob_diff_all_heads"] <= 1e-12
    monkeypatch.setattr(p, "command", lambda *a: dict(passed=False))
    with pytest.raises(ValueError):
        p.measure(data, tmp_path)
    with pytest.raises(ValueError):
        p.rust_coverage(tmp_path / "native")


def test_phase_log_never_backdates(tmp_path):
    """REQ-MMLURUST-9962-3: append closed spans, rejecting duplicate phases."""
    clock = dict(began=p.time.monotonic(), boundary=0.0, phases={})
    path = tmp_path / "events.jsonl"
    p.mark(clock, "01_authentication", path)
    first = path.read_bytes()
    p.mark(clock, "02_owned_gates", path)
    assert path.read_bytes().startswith(first)
    events = [json.loads(line) for line in path.read_text().splitlines()]
    assert events[0]["start_s"] == 0
    assert events[0]["end_s"] == events[1]["start_s"]
    assert events[1]["duration_s"] >= 0
    with pytest.raises(ValueError):
        p.mark(clock, "01_authentication", path)


def test_cli(monkeypatch):
    """REQ-MMLURUST-9962-4: the owned CLI invokes the actual entry point."""
    monkeypatch.setattr(p, "main", lambda: 0)
    with pytest.raises(SystemExit) as exited:
        runpy.run_path(str(p.ROOT / p.CLI), run_name="__main__")
    assert exited.value.code == 0


def test_gates_and_health(tmp_path, monkeypatch):
    """REQ-MMLURUST-9962-4: missing checks fail; historical failures do not gate."""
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


def test_native_coverage_receipts(data, tmp_path, monkeypatch):
    """REQ-MMLURUST-9962-4: retain real native coverage receipts and reject failures."""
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


def test_publication_replay_and_runner(data, python_rows, tmp_path, monkeypatch):
    """REQ-MMLURUST-9962-2: rehashed scientific and identity drift fail replay."""
    checks = [dict(name=n, passed=True) for n in p.REQUIRED]
    cov = dict(percent_covered=100.0, missing=0, excluded=0)
    result = p.compare(data, python_rows, python_rows)
    monkeypatch.setattr(p, "measure", lambda *a: result)
    artifact = p.build(data, result, checks, cov, "20261208", {}, 1.0)
    output = tmp_path / "candidate.json"
    p.publish(output, artifact)
    assert p.replay(output)["passed"]
    original = json.loads(output.read_bytes())
    for key, val in [
        ("item_count", 899),
        ("mmlupro_rust_parity_ready_score", 0),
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
    monkeypatch.setattr(p, "qualify", lambda raw: (checks.copy(), cov))
    monkeypatch.setattr(p, "sources", lambda root: data)
    monkeypatch.setattr(p, "health_run", lambda raw: dict(affects_gate=False))
    monkeypatch.setattr(p, "command", lambda name, *a: dict(name=name, passed=True))
    monkeypatch.setattr(p, "verifier_check", lambda c: c)
    monkeypatch.setattr(p, "publish", lambda *a: None)
    monkeypatch.setattr(p, "ROOT", tmp_path)
    monkeypatch.setattr(p, "protected", lambda: {})
    monkeypatch.setattr(p, "build", lambda *a: original.copy())
    stale = tmp_path / "results/raw" / p.NAME / "preparation/task_start.json"
    stale.parent.mkdir(parents=True)
    stale.write_text(json.dumps(dict(start_monotonic=0, start_utc="old")))
    assert p.main(["--date", "20261208"]) == 0
    event_file = next(stale.parent.parent.glob("*/phase_events.jsonl"))
    events = [json.loads(v) for v in event_file.read_text().splitlines()]
    assert [e["phase"] for e in events] == p.PHASES
    assert events[0]["start_s"] == 0
    monkeypatch.setattr(p, "qualify", lambda raw: ([dict(name="owned_pytest", passed=False)], cov))
    assert p.main([]) == 1


def test_numeric_residual_authentication(data):
    """REQ-MMLURUST-9962-1: corrupted TRAIN/CAL ranks cannot supply operands."""
    arm = p.producer.PRIMARY
    policy = copy.deepcopy(data["frozen"]["policies"][arm]["dscp"])
    policy["label_candidate_pvalues"][0][0] = 99.0
    with pytest.raises(ValueError):
        p.residual_operands(data["input"]["rows"], data["sealed"], arm, policy)


def test_unified_verifier_severity_boundary(tmp_path):
    """SCENARIO-MMLURUST-9962-2: clean and info pass; severe or absent evidence fails."""
    log = tmp_path / "verifier.json"
    for severity, code, flags, expected in [
        (-1, 0, [], True),
        (0, 1, [dict(severity="info")], True),
        (1, 1, [dict(severity="warning")], False),
        (2, 2, [dict(severity="critical")], False),
        (-1, 3, [], False),
        (0, 1, [dict(severity="warning")], False),
    ]:
        log.write_text(
            json.dumps(dict(reports=[dict(loaded=True, max_severity=severity, flags=flags)]))
        )
        receipt = dict(timed_out=False, exit_code=code, stdout_reference=dict(path=str(log)))
        assert p.verifier_check(receipt)["passed"] is expected
        assert not p.verifier_check(dict(receipt, timed_out=True))["passed"]
    for reports in [[], [dict(loaded=False, max_severity=-1)], [dict(loaded=True)]]:
        log.write_text(json.dumps(dict(reports=reports)))
        assert not p.verifier_check(
            dict(timed_out=False, exit_code=0, stdout_reference=dict(path=str(log)))
        )["passed"]
    log.write_text("broken")
    assert not p.verifier_check(dict(stdout_reference=dict(path=str(log))))["passed"]


def test_all_policy_lanes_are_guarded(data, python_rows):
    """REQ-MMLURUST-9962-1: extra V840 CLIFT and nesting lanes cannot silently drift."""
    assert len(p.producer.TRANSFERS) == 11
    for key in ["clift_accept", "multialpha_accept", "selective_accept"]:
        altered = copy.deepcopy(python_rows)
        altered["rows"][0]["arms"][p.CORE[0]][key] = "corrupt"
        with pytest.raises(ValueError):
            p.compare(data, python_rows, altered)
