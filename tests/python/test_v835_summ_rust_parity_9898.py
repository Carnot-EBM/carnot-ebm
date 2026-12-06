"""REQ-REPORT-9898-PARITY / REQ-REPORT-9898-GATES: sealed, label-free parity."""

import ast
import copy
import json
import math
from pathlib import Path
import runpy
import subprocess
import sys

import pytest

from carnot.reporting import summ_rust_parity_9898 as p


def test_primary_and_scrc_boundaries():
    """SCENARIO-REPORT-9898-PARITY: every policy uses inclusive sealed cuts."""
    data = p.sources(p.ROOT)
    h = copy.deepcopy(data["heads"][p.ARMS[0]])
    policies = copy.deepcopy(data["policies"][p.ARMS[0]])
    row = data["features"]["splits"][p.ROLES[0]][0]
    for prob, expected in [(0.1, "accept"), (0.9, "reject"), (0.5, "abstain")]:
        assert p.decision(prob) == expected
    for threshold in [None, 0.0, 1.0]:
        for method in p.A_METHODS:
            for alpha in p.ALPHAS:
                policies[method]["targets"][alpha].update(
                    certified=threshold is not None,
                    threshold=threshold,
                    deploy=[threshold is not None] * 101,
                )
        result = p.score(h, row, policies)
        assert all(
            v == (threshold is not None and result["probability"] <= threshold)
            for method, values in result["selective_accept"].items()
            if method != "score_evalue_cal150"
            for v in values.values()
        )
    for mutation in [dict(temperature=0), dict(platt_slope=math.inf)]:
        bad = copy.deepcopy(h)
        bad["calibration"].update(mutation)
        with pytest.raises(ValueError):
            p.score(bad, row, policies)
    for threshold in [0.5, math.nan, 2.0]:
        policies[p.A_METHODS[0]]["targets"]["0.1"].update(certified=False, threshold=threshold)
        with pytest.raises(ValueError):
            p.score(h, row, policies)
    policies[p.A_METHODS[0]]["targets"].pop("0.1")
    with pytest.raises(ValueError):
        p.score(h, row, policies)
    with pytest.raises(ValueError):
        p.score(h, row, {})


def test_sources_and_real_parity(tmp_path, monkeypatch):
    """REQ-REPORT-9898-PARITY: all 900 identities match the sealed producer."""
    original = Path.read_bytes

    def guarded(path):
        assert "label" not in path.name.lower()
        return original(path)

    monkeypatch.setattr(Path, "read_bytes", guarded)
    data = p.sources(p.ROOT)
    rows = p.evaluate(data["heads"], data["features"], data["policies"])
    metrics = p.compare(rows, rows, data["sealed"], data["test_sealed"])
    assert [k for k in metrics if k.startswith("max_abs_prob_diff_")] == [
        "max_abs_prob_diff_all_heads"
    ]
    assert [k for k in metrics if k.endswith("agreement_rate")] == ["decision_agreement_rate"]
    assert metrics["item_count"] == 900
    assert metrics["decision_agreement_rate"] == 1.0
    assert metrics["parity_breakdown"]["sealed_test300"]["max_abs_prob_diff"] <= 1e-12
    assert metrics["max_abs_prob_diff_all_heads"] <= 1e-12
    assert metrics["parity_breakdown"]["kan_tsl_energy"]["max_abs_prob_diff"] <= 1e-12
    tree = ast.parse(Path(p.__file__).read_text())
    assert not any(
        isinstance(node, ast.ImportFrom)
        and node.module
        and node.module.endswith(("9797", "9799", "9825"))
        for node in ast.walk(tree)
    )
    for field, value in [("probability", 0.99), ("decision", "reject")]:
        altered = copy.deepcopy(rows)
        altered[0]["arms"][p.ARMS[0]][field] = value
        with pytest.raises(ValueError):
            p.compare(rows, altered, data["sealed"], data["test_sealed"])
    with pytest.raises(ValueError):
        p.compare(rows[:-1], rows, data["sealed"], data["test_sealed"])
    with pytest.raises(ValueError):
        p.compare(list(reversed(rows)), rows, data["sealed"], data["test_sealed"])
    (tmp_path / "labels.json").write_text("{}")
    ref = p.reference(tmp_path / "labels.json")
    with pytest.raises(ValueError):
        p.read(ref)


def test_validation_failures_and_io(tmp_path, monkeypatch):
    """SCENARIO-REPORT-9898-GATES: bad evidence and numeric data fail closed."""
    path = tmp_path / "plain.json"
    path.write_text("{}")
    ref = p.reference(path)
    assert p.read(ref) == {}
    path.write_text('{"changed":true}')
    with pytest.raises(ValueError, match="hash drift"):
        p.read(ref)
    (tmp_path / "labels.json").write_text("{}")
    with pytest.raises(ValueError, match="label access"):
        p.read(p.reference(tmp_path / "labels.json"))
    data = p.sources(p.ROOT)
    rows = p.evaluate(data["heads"], data["features"], data["policies"])
    for role in ["OTHER", "CAL150"]:
        bad = copy.deepcopy(rows)
        bad[0]["static_role"] = role
        with pytest.raises(ValueError):
            p.compare(bad, rows, data["sealed"], data["test_sealed"])
    for source_index in [0, 1, 2, 3]:
        args = [copy.deepcopy(v) for v in [rows, rows, data["sealed"], data["test_sealed"]]]
        args[source_index][0]["arms"][p.ARMS[0]]["probability"] = math.nan
        with pytest.raises(ValueError):
            p.compare(*args)
    bad = copy.deepcopy(data["test_sealed"])
    bad[0]["arms"][p.ARMS[0]]["decision"] = "reject"
    with pytest.raises(ValueError):
        p.compare(rows, rows, data["sealed"], bad)
    with pytest.raises(ValueError):
        p.compare(rows, rows, data["sealed"], [])
    bad = copy.deepcopy(rows)
    bad[0]["arms"][p.ARMS[0]]["probability"] += 1e-5
    with pytest.raises(ValueError):
        p.compare(rows, bad, data["sealed"], data["test_sealed"])
    baseline = p.protected()
    assert "crates/carnot-core/src/bin/contrastive_energy_9885.rs" in baseline
    monkeypatch.setattr(p, "PINS", {**p.PINS, next(iter(p.PINS)): "invalid"})
    with pytest.raises(ValueError, match="upstream hash drift"):
        p.sources(p.ROOT)


def test_qualification_health_and_readiness(tmp_path, monkeypatch):
    """REQ-REPORT-9898-GATES: unrun checks and incomplete coverage cannot pass."""
    log = tmp_path / "log"
    log.write_text("FAILED old_test\nERROR old_collection\n")
    calls = []

    def command(name, argv, raw, timeout):
        calls.append((name, argv, timeout))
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
    monkeypatch.setattr(p, "code_importers", lambda *a: [])
    checks, cov = p.qualify(tmp_path)
    for name, argv, _ in calls:
        if name in {"cargo_clippy", "cargo_test", "cargo_build"}:
            assert "serde_json/float_roundtrip" in argv
    checks += [
        dict(name=n, passed=True) for n in p.REQUIRED if n not in {r["name"] for r in checks}
    ]
    assert p.readiness(checks, cov) == 1
    assert p.readiness([], cov) == 0
    assert p.readiness([dict(r, passed=False) for r in checks], cov) == 0
    assert p.readiness(checks, dict(cov, percent_covered=99.0)) == 0
    assert p.readiness(checks, dict(cov, excluded=1)) == 0
    assert p.readiness(checks, dict(cov, missing=1)) == 0
    assert p.health_run(tmp_path)["passed"] == [
        "historical_workspace_fmt",
        "historical_library_clippy",
        "repository_health",
    ]

    def failed(*args):
        return dict(command(*args), passed=False, timed_out=True)

    monkeypatch.setattr(p, "command", failed)
    health = p.health_run(tmp_path)
    assert health["affects_gate"] is False
    assert (
        health["failed"]
        == health["timeouts"]
        == [
            "historical_workspace_fmt",
            "historical_library_clippy",
            "repository_health",
        ]
    )
    monkeypatch.setattr(p, "code_importers", lambda *a: ["tests/python/consumer.py"])
    checks, _ = p.qualify(tmp_path)
    assert next(c for c in checks if c["name"] == "ast_importer_check")["passed"]
    assert any("tests/python/consumer.py" in argv for _, argv, _ in calls)
    monkeypatch.setattr(Coverage, "analysis2", lambda *a: ("x", [], [], [], ""))
    _, cov = p.qualify(tmp_path)
    assert cov["percent_covered"] == 0


def test_publication_replay_and_cli(tmp_path, monkeypatch):
    """REQ-REPORT-9898-GATES: cold replay checks scientific and evidence bytes."""
    data = p.sources(p.ROOT)
    rows = p.evaluate(data["heads"], data["features"], data["policies"])
    output = tmp_path / "artifact.json"
    checks = [dict(name=n, passed=True) for n in p.REQUIRED]
    cov = dict(percent_covered=100.0, excluded=0, missing=0)
    result = dict(
        p.compare(rows, rows, data["sealed"], data["test_sealed"]),
        python_batch_ms=2.0,
        rust_batch_ms=1.0,
        observed_speedup_ratio=2.0,
        current_work_receipts=[],
    )
    monkeypatch.setattr(p, "measure", lambda *a: result)
    artifact = p.build(data, result, checks, cov, "20261206", {"01_done": 1.0}, 1.0)
    assert artifact["milestone"] == "2026.12.835"
    assert artifact["task_id"] == "exp9898-summ-rust-parity"
    assert type(artifact["experiment_id"]) is int and artifact["experiment_id"] == 9898
    assert artifact["random_seed"] == 9898
    assert artifact["target_model"]["inference_invoked"] is False
    p.publish(output, artifact)
    assert p.replay(output)["passed"]
    original = json.loads(output.read_text())
    for key, val in [
        ("item_count", 899),
        ("decision_agreement_rate", 0.5),
        ("rows", []),
        ("summ_rust_parity_ready_score", 0),
        ("honest_verdict", "complete_disqualified_v835_summ_rust_parity"),
        ("verdict_class", "disqualified"),
        ("reproducibility_checksum", "wrong"),
    ]:
        altered = dict(original, **{key: val})
        output.write_text(json.dumps(altered))
        with pytest.raises(ValueError):
            p.replay(output)
        if key != "reproducibility_checksum":
            p.publish(output, altered)
            with pytest.raises(ValueError, match="scientific drift"):
                p.replay(output)
    p.publish(output, original)
    tampered = json.loads(output.read_text())
    tampered["code_references"][0]["sha256"] = "wrong"
    p.publish(output, tampered)
    with pytest.raises(ValueError):
        p.replay(output)
    p.publish(output, original)
    assert p.main(["--replay", str(output)]) == 0
    monkeypatch.setattr(p, "protected", lambda: {})
    monkeypatch.setattr(p, "qualify", lambda raw: (checks.copy(), cov))
    monkeypatch.setattr(p, "measure", lambda *a: result)
    monkeypatch.setattr(
        p,
        "health_run",
        lambda raw: dict(
            ran=["fixture"], passed=[], failed=[], timeouts=[], wall_time_s=0.0, affects_gate=False
        ),
    )
    monkeypatch.setattr(p, "command", lambda name, *a: dict(name=name, passed=True))
    monkeypatch.setattr(p, "verifier_check", lambda c: c)
    monkeypatch.setattr(p, "publish", lambda *a: None)
    monkeypatch.setattr(p, "ROOT", tmp_path)
    monkeypatch.setattr(p, "sources", lambda root: data)
    monkeypatch.setattr(p, "build", lambda *a: original.copy())
    assert p.main(["--date", "20261206"]) == 0
    monkeypatch.setattr(p, "qualify", lambda raw: ([dict(name="owned_pytest", passed=False)], cov))
    assert p.main(["--date", "20261206"]) == 1


def test_real_rust_binary_and_measurement(tmp_path, monkeypatch):
    """SCENARIO-REPORT-9898-PARITY: execute the actual f64 standalone port."""
    p.progress("test_release_build_before")
    built = subprocess.run(
        [
            "cargo",
            "build",
            "--release",
            "-p",
            "carnot-core",
            "--bin",
            "contrastive_energy_9898",
            "--features",
            "serde_json/float_roundtrip",
        ],
        cwd=p.ROOT,
        capture_output=True,
        text=True,
    )
    p.progress("test_release_build_after")
    assert built.returncode == 0, built.stderr
    data = p.sources(p.ROOT)
    result = p.measure(data, tmp_path)
    assert result["item_count"] == 900
    assert result["decision_agreement_rate"] == 1.0
    assert result["max_abs_prob_diff_all_heads"] <= 1e-12
    assert result["parity_breakdown"]["kan_tsl_energy"]["max_abs_prob_diff"] <= 1e-12
    assert (
        result["parity_breakdown"]["frozen_dialogue_localized_transfer"]["max_abs_prob_diff"]
        <= 1e-12
    )
    assert result["parity_breakdown"]["scrc"]["agreement_rate"] == 1.0
    assert result["parity_breakdown"]["sealed_test300"]["max_abs_prob_diff"] <= 1e-12
    output = tmp_path / "again.json"
    binary = p.ROOT / "target/release/contrastive_energy_9898"
    run = subprocess.run(
        [str(binary), data["heads_path"], data["features_path"], str(output)], capture_output=True
    )
    assert run.returncode == 0
    assert output.read_bytes() == (tmp_path / "rust_predictions.json").read_bytes()
    assert subprocess.run([str(binary)], capture_output=True).returncode != 0
    monkeypatch.setattr(p, "command", lambda *a: dict(passed=False))

    with pytest.raises(ValueError):
        p.rust_coverage(tmp_path)
    with pytest.raises(ValueError, match="evaluation failed"):
        p.measure(data, tmp_path)


def test_runner_entrypoint(monkeypatch):
    """REQ-REPORT-9898-GATES: exercise the owned CLI entrypoint itself."""
    monkeypatch.setattr(p, "main", lambda: 0)
    with pytest.raises(SystemExit) as exited:
        runpy.run_path(str(p.ROOT / p.CLI), run_name="__main__")
    assert exited.value.code == 0


def test_rule_tampering_and_unsafe_tokens(tmp_path):
    """SCENARIO-REPORT-9898-SCHEMA: every rule and unsafe keyword is inspected."""
    data = p.sources(p.ROOT)
    rows = p.evaluate(data["heads"], data["features"], data["policies"])
    for method in p.A_METHODS:
        bad = copy.deepcopy(rows)
        decision = bad[0]["arms"][p.ARMS[0]]["selective_accept"][method]
        decision["0.2"] = not decision["0.2"]
        with pytest.raises(ValueError, match="selective drift"):
            p.compare(rows, bad, data["sealed"], data["test_sealed"])
    bad = copy.deepcopy(rows)
    bad[0]["arms"][p.ARMS[0]]["selective_accept"][p.A_METHODS[0]]["0.2"] = 1
    with pytest.raises(ValueError, match="invalid selective"):
        p.compare(rows, bad, data["sealed"], data["test_sealed"])
    source = tmp_path / "scan.rs"
    source.write_text('#![forbid(unsafe_code)]\n// unsafe {}\nfn main() { let _ = "unsafe {}"; }')
    assert p.unsafe_scan(source)["passed"]
    source.write_text("#![forbid(unsafe_code)]\nfn main() { unsafe {} }")
    assert p.unsafe_scan(source)["rust_unsafe_blocks_count"] == 1
    assert not p.unsafe_scan(source)["passed"]
    source.write_text("fn main() {}")
    assert not p.unsafe_scan(source)["passed"]


def test_native_coverage_receipts(tmp_path, monkeypatch):
    """REQ-REPORT-9898-GATES: instrumented coverage is measured, never guessed."""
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
    profile = tmp_path / "profile-main.profraw"
    profile.write_bytes(b"profile")

    def command(name, *args):
        return dict(
            name=name,
            passed=True,
            stdout_reference=dict(path=str(exported if name == "rust_coverage_export" else source)),
        )

    monkeypatch.setattr(p, "command", command)
    monkeypatch.setattr(p, "sources", lambda *a: dict(heads_path="heads", features_path="features"))
    coverage = p.rust_coverage(tmp_path)
    assert coverage["passed"]
    exported.write_text("{}")
    with pytest.raises(KeyError):
        p.rust_coverage(tmp_path)
    monkeypatch.setattr(p, "command", lambda *a: dict(passed=False))
    with pytest.raises(ValueError):
        p.rust_coverage(tmp_path)


def test_v835_lane_boundaries():
    """REQ-REPORT-9898-LANES: frozen tertiles, null ties and one TEST family."""
    data = p.sources(p.ROOT)
    arm = "pure_cal150::" + p.CORE[0]
    policy = copy.deepcopy(data["policies"][arm])
    head = dict(
        kind="linear",
        feature_groups=[p.CORE[0]],
        mean=[0.0],
        std=[1.0],
        weights=[0.0],
        bias=0.0,
        calibration=dict(temperature=1.0),
    )
    row = dict(features={p.CORE[0]: [0.0]}, summary_length_tertile="short")
    policy["cfc_pac_cal150"]["groups"]["short"].update(certified=True, threshold=0.5)
    policy["citeguard_null_calibration"]["null_scores"] = [0.25, 0.5, 0.75]
    scored = p.score(head, row, policy)
    assert scored["cfc_pac_accept"] is True
    assert scored["citeguard_pvalue"] == 0.75
    assert scored["citeguard_rank_bounds"] == [0.5, 0.75]
    assert p.bh([0.001, 0.01, 0.9], 0.05) == [True, True, False]
    assert p.bh([0.8, 0.9], 0.05) == [False, False]
    assert p.bh([0.025, 0.05], 0.05) == [True, True]
    for values, q in [([], 0.05), ([math.nan], 0.05), ([0.5], 1.0)]:
        with pytest.raises(ValueError):
            p.bh(values, q)
    assert "fst_cp_family_cal150" not in scored["selective_accept"]
    with pytest.raises(ValueError):
        p.score(head, dict(row, summary_length_tertile="other"), policy)
    policy["citeguard_null_calibration"]["null_scores"] = []
    with pytest.raises(ValueError):
        p.score(head, row, policy)


def test_v835_clock_and_gate_integrity(monkeypatch):
    """REQ-REPORT-9898-ARTIFACT: spans are disjoint; duplicate gates fail."""
    clock = p.clock_state()
    p.mark(clock, "one")
    p.mark(clock, "two")
    assert clock["phases"]["one"]["start_s"] == 0
    assert clock["phases"]["one"]["end_s"] == clock["phases"]["two"]["start_s"]
    checks = [dict(name=n, passed=True) for n in p.REQUIRED]
    cov = dict(percent_covered=100.0, excluded=0, missing=0)
    assert p.readiness(checks + [checks[0]], cov) == 0

    class Stop:
        def __init__(self):
            self.calls = 0

        def wait(self, seconds):
            self.calls += 1
            return self.calls > 1

    p.heartbeat(Stop())
