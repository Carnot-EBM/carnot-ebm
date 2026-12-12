"""REQ-V852-SUMM-RUST-1..6: verify independent native scoring and custody."""

from copy import deepcopy
import ast
import json
from pathlib import Path
import runpy
import subprocess
import sys
from unittest.mock import Mock

import numpy as np
import pytest

from carnot.reporting import ragtruth_summary_rust_parity_10120 as m
from carnot.reporting.ai2science_admission_10068 import verifier_check
from carnot.reporting.current_work_receipt import atomic_json, canonical_hash


@pytest.fixture(scope="module")
def data():
    """REQ-V852-SUMM-RUST-1: use authenticated public operands."""
    return m.sources(m.ROOT)


@pytest.fixture(scope="module")
def python(data):
    """REQ-V852-SUMM-RUST-3: compute independent Python results."""
    return m.evaluate(data)


def checks():
    """REQ-V852-SUMM-RUST-4: use complete receipts for envelope tests."""
    return [dict(name=n, passed=True) for n in m.REQUIRED]


def test_identity(data, python, tmp_path):
    """REQ-V852-SUMM-RUST-5: bind exact identity and coverage fields."""
    result = m.compare(data, python, python)
    clock = m.clock_state()
    m.mark(clock, "unit")
    with pytest.raises(ValueError, match="phase"):
        m.mark(clock, "unit")
    coverage = dict(percent_covered=100.0, missing=0, excluded=0)
    value = m.build(data, result, checks(), coverage, {}, "20261212", clock)
    assert value["milestone"] == "2026.12.852"
    assert value["task_id"] == "exp10120-ragtruth-summary-rust-parity"
    assert type(value["experiment_id"]) is int and value["experiment_id"] == 10120
    assert type(value["random_seed"]) is int and value["random_seed"] == 10120
    assert value["gate_policy"] == "current_milestone_only_v1"
    assert value["owned_statement_coverage"]["percent_covered"] == 100.0
    assert value["decision_agreement_exact"] is True
    assert value["head_count"] == 28 and value["item_count"] == 510
    assert value["ragtruth_summary_rust_parity_ready_score"] == 1
    assert value["test_label_access_count"] == 0 and not value["evaluator_vault_opened"]
    assert value["MODEL_SPECS"] == [] and value["verifier_is_oracle"] is False
    assert value["inference_substrate_class"] == "no_model_load"
    for bad_checks, bad_cov, bad_result in [
        (checks()[:-1], coverage, result),
        (checks() + checks()[:1], coverage, result),
        (checks(), dict(coverage, missing=1), result),
        (checks(), coverage, dict(result, decision_agreement_rate=0.99)),
        (
            checks(),
            coverage,
            dict(
                result,
                parity_summary=dict(result["parity_summary"], prob_all_heads_diff=float("nan")),
            ),
        ),
    ]:
        assert (
            m.build(data, bad_result, bad_checks, bad_cov, {}, "20261212", clock)[
                "ragtruth_summary_rust_parity_ready_score"
            ]
            == 0
        )
    path = tmp_path / "candidate.json"
    m.publish(path, value)
    saved = json.loads(path.read_bytes())
    checksum = saved.pop("reproducibility_checksum")
    assert checksum == canonical_hash(saved)
    assert checksum.startswith("sha256:") and len(checksum) == 71
    assert len(saved["per_unit_rows"]) == 510
    assert len(saved["rows"]) == 28
    assert path.stat().st_size < 10_000_000
    assert set(saved["parity_summary"]) == set(m.DIFFS)
    assert "sc_conformal_diff" in saved["parity_summary"]
    assert "score" not in saved["parity_summary"]
    assert [k for k in saved if "diff" in k] == ["max_abs_parity_diff_overall"]
    assert saved["max_abs_parity_diff_overall"] == max(saved["parity_summary"].values())
    assert all(set(r["parity_summary"]) == set(m.DIFFS) for r in saved["rows"])
    assert not any(word in key for key in m.DIFFS for word in ["score", "rate", "mean", "delta"])
    assert set(m.DIFFS) == {
        "prob_all_heads_diff",
        "tok_head_diff",
        "sc_conformal_diff",
        "scope_diff",
        "sev_ctrc_diff",
        "cfc_pac_diff",
        "caelum_diff",
        "bbcrc_bcea_diff",
        "ecrc_slice_diff",
        "fst_cp_diff",
        "span_fdr_diff",
    }


@pytest.mark.parametrize("severity,expected", [(-1, True), (0, True), (1, False), (2, False)])
def test_verifier(severity, expected):
    """REQ-V852-SUMM-RUST-4: use one predicate for all severity branches."""
    flags = (
        []
        if severity == -1
        else [dict(severity={0: "info", 1: "warning", 2: "critical"}[severity])]
    )
    report = dict(
        loaded=True,
        max_severity=severity,
        flags=flags,
        warning_count=int(severity == 1),
        critical_count=int(severity == 2),
    )
    assert verifier_check(report, False, int(severity >= 0)) is expected
    assert not verifier_check(report, True, 0)
    assert not verifier_check(dict(report, loaded=False), False, 0)
    assert not verifier_check({}, False, 0)


def test_custody_and_math(data, python, tmp_path):
    """SCENARIO-V852-SUMM-RUST-1: reject source and numerical drift."""
    with pytest.raises(ValueError, match="private_access_forbidden"):
        m.reference(tmp_path / "evaluator_vault.json")
    assert len(data["input"]["rows"]) == 510
    assert len(data["input"]["heads"]) == 28
    assert sum(data["input"]["cal_losses"]) == 75
    assert set(data["input"]["cal_losses"]) == {0, 1}
    assert m.tree_diff([1.0, 2.0], [1.0, 2.0 + 1e-13]) < 1e-12
    for left, right in [(True, False), (1, 2), ({"x": 1}, {}), ([1], []), (float("inf"), 1.0)]:
        with pytest.raises(ValueError):
            m.tree_diff(left, right)
    bad = deepcopy(python)
    bad["rows"][0]["arms"][m.CORE[0]]["probability"] += 0.1
    with pytest.raises(ValueError):
        m.compare(data, python, bad)
    bad["rows"] = bad["rows"][:-1]
    with pytest.raises(ValueError):
        m.compare(data, python, bad)
    path = tmp_path / "bad.json"
    atomic_json(path, {})
    with pytest.raises(ValueError):
        m.read(dict(path=str(path), sha256="sha256:bad"))
    assert not m.replay(path)["passed"]
    with pytest.raises(ValueError):
        m.recover_losses(
            np.full(150, 0.5), data["sealed_policies"][m.PRIMARY], data["input"]["recipes"]
        )


def test_safety_scan(tmp_path):
    """SCENARIO-V852-SUMM-RUST-2: catch code tokens, ignoring string text."""
    assert m.safety_scan(m.ROOT / m.RUST)["passed"]
    for text in ["unsafe { work(); }", "fn f() { x.unwrap(); }", "fn f() { x[0]; }"]:
        path = tmp_path / "bad.rs"
        path.write_text(text)
        assert not m.safety_scan(path)["passed"]
    path.write_text('fn f() { let x = "unsafe { unwrap() }"; /* unsafe {} */ }')
    assert m.safety_scan(path)["passed"]
    assert m.tautology_scan(m.ROOT / m.OWNED[0])["passed"]
    path = tmp_path / "bad.py"
    path.write_text("def f(x):\n    assert x == x\n")
    assert not m.tautology_scan(path)["passed"]


def test_direct_imports():
    """REQ-V852-SUMM-RUST-4: strict types require defining-module imports."""
    import importlib

    for name in m.OWNED:
        tree = ast.parse((m.ROOT / name).read_text())
        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom) and (node.module or "").startswith("carnot."):
                module = importlib.import_module(node.module)
                for alias in node.names:
                    value = getattr(module, alias.name)
                    if callable(value):
                        definitions = ast.parse(Path(module.__file__).read_text()).body
                        assert any(
                            isinstance(d, ast.FunctionDef | ast.ClassDef) and d.name == alias.name
                            for d in definitions
                        ), (node.module, alias.name)


def test_cli_entry(monkeypatch):
    """REQ-V852-SUMM-RUST-6: start clocks before scientific imports."""
    stop = Mock()
    stop.wait.side_effect = [False, True]
    m.heartbeat(stop, m.clock_state())
    assert stop.wait.call_count == 2
    monkeypatch.setattr(m, "main", lambda *a, **k: 0)
    with pytest.raises(SystemExit) as result:
        runpy.run_path(str(m.ROOT / m.CLI), run_name="__main__")
    assert result.value.code == 0


def test_native_parity_and_cold_replay(data, python, tmp_path, monkeypatch):
    """SCENARIO-V852-SUMM-RUST-5: replay all items outside the checkout."""
    # The fixture already computes every Python score from authenticated inputs.
    monkeypatch.setattr(m, "evaluate", lambda *a: python)
    binary = m.ROOT / "target/release/contrastive_energy_10120"
    if not binary.exists():
        receipt = m.run("test_cargo_build", m.cargo("build", release=True), tmp_path, 510)
        assert receipt["passed"]
    result = m.measure(data, tmp_path)
    assert result["decision_agreement_rate"] == 1.0
    for key in m.DIFFS:
        assert result["parity_summary"][key] <= 1e-12
    value = m.build(
        data,
        result,
        checks(),
        dict(percent_covered=100.0, missing=0, excluded=0),
        {},
        "20261212",
        m.clock_state(),
    )
    value["work_directory"] = str(tmp_path)
    candidate = tmp_path / "candidate.json"
    m.publish(candidate, value)
    env = dict(m.os.environ)
    env.pop("PYTHONPATH", None)
    child = subprocess.run(
        [sys.executable, str(m.ROOT / m.CLI), "--cold-replay", str(candidate)],
        cwd="/tmp",
        env=env,
        text=True,
        capture_output=True,
        timeout=180,
    )
    assert child.returncode == 0, child.stdout + child.stderr
    assert '"passed": true' in child.stdout
    # Reuse authenticated operands after the real child checks source loading.
    monkeypatch.setattr(m, "sources", lambda *a: data)
    assert m.replay(candidate)["passed"]
    # Reuse validated outputs so tamper checks do not repeat native inference.
    baseline = deepcopy(result)
    monkeypatch.setattr(m, "measure", lambda *a: deepcopy(baseline))
    original_native = deepcopy(value["prediction_references"]["rust"])
    value["prediction_references"]["rust"]["sha256"] = "sha256:bad"
    m.publish(candidate, value)
    assert not m.replay(candidate)["passed"]
    value["prediction_references"]["rust"] = original_native
    value["item_count"] = 509
    m.publish(candidate, value)
    assert not m.replay(candidate)["passed"]
    value["item_count"] = 510
    value["per_unit_rows"][0]["max_abs_diff"] = 0.9
    m.publish(candidate, value)
    assert not m.replay(candidate)["passed"]
    assert m.main(["--cold-replay", str(candidate)]) == 1


def test_gate_plumbing(data, python, tmp_path, monkeypatch):
    """REQ-V852-SUMM-RUST-4: missing checks fail while health has no vote."""
    log = tmp_path / "out"
    log.write_text('{"reports": [{"loaded": true, "max_severity": -1, "flags": []}]}')
    receipt = dict(
        name="mock",
        passed=True,
        timed_out=False,
        exit_code=0,
        wall_time_s=1.0,
        stdout_reference=dict(path=str(log)),
        stderr_reference=dict(path=str(log)),
    )
    calls = []

    def run(name, argv, raw, timeout=510):
        calls.append((name, argv))
        return dict(receipt, name=name)

    monkeypatch.setattr(m, "run", run)
    monkeypatch.setattr(m, "code_importers", lambda *a: ["tests/python/direct.py"])
    cov = Mock()
    cov.analysis2.return_value = ("", [1, 2], [], [], "")
    monkeypatch.setattr(m, "Coverage", lambda **k: cov)
    actual, coverage = m.qualify(tmp_path)
    assert coverage["percent_covered"] == 100.0
    assert coverage["missing"] == coverage["excluded"] == 0
    assert any(c["name"] == "ast_importers" for c in actual)
    assert "--strict" in next(argv for name, argv in calls if name == "mypy")
    assert "--rcfile=/dev/null" in next(argv for name, argv in calls if name == "owned_pytest")
    cov.analysis2.return_value = ("", [1, 2], [], [2], "")
    _, missing = m.qualify(tmp_path)
    assert missing["percent_covered"] == 50.0
    qa = m.qa(tmp_path / "candidate", tmp_path)
    assert all(r["passed"] for r in qa)
    log.write_text("{}")
    assert not m.qa(tmp_path / "candidate", tmp_path)[0]["passed"]
    log.write_text('{"reports": []}')
    assert not m.qa(tmp_path / "candidate", tmp_path)[0]["passed"]
    assert m.cargo("build", release=True)[1:3] == ["build", "--release"]
    assert m.cargo("clippy")[-3:] == ["--", "-D", "warnings"]
    monkeypatch.setattr(m, "command", lambda *a: dict(receipt, name=a[0]))
    monkeypatch.undo()


def test_main_orchestration(data, python, tmp_path, monkeypatch):
    """REQ-V852-SUMM-RUST-6: publish only measured current gates."""
    result = m.compare(data, python, python)
    monkeypatch.setattr(m, "sources", lambda *a: data)
    monkeypatch.setattr(m, "measure", lambda *a: result)
    monkeypatch.setattr(
        m,
        "qualify",
        lambda *a: (
            [c for c in checks() if c["name"] not in ["nonmutation", "cold_replay", *m.QA]],
            dict(percent_covered=100.0, missing=0, excluded=0),
        ),
    )
    monkeypatch.setattr(m, "run", lambda name, *a, **k: dict(name=name, passed=True))
    monkeypatch.setattr(m, "qa", lambda *a: [dict(name=n, passed=True) for n in m.QA])
    health = dict(
        ran=["historical"], failed=["old_failure"], timeouts=["old_timeout"], affects_gate=False
    )
    monkeypatch.setattr(m, "health_run", lambda *a: health)
    output = tmp_path / "final.json"
    assert m.main(["--date", "20261212", "--output", str(output), "--raw", str(tmp_path)]) == 0
    saved = json.loads(output.read_bytes())
    assert saved["health_run"] == health
    assert saved["verdict_class"] == "positive"
    assert saved["ragtruth_summary_rust_parity_ready_score"] == 1
    source = tmp_path / "health.json"
    atomic_json(source, dict(health_run=health))
    monkeypatch.setattr(m, "health_run", lambda *a: pytest.fail("health must run only once"))
    assert (
        m.main(["--output", str(output), "--raw", str(tmp_path), "--health-from", str(source)]) == 0
    )
    reused = json.loads(output.read_bytes())["health_run"]
    assert reused["reused_from"] == m.reference(source)
    assert reused["failed"] == health["failed"]


def test_child_and_health_receipts(tmp_path, monkeypatch):
    """REQ-V852-SUMM-RUST-6: retain old failures without changing gates."""
    log = tmp_path / "health.log"
    log.write_text("FAILED old_test\nERROR old_collection\nerror: shared clippy\n")
    calls = []

    def command(name, argv, raw, timeout):
        calls.append(name)
        return dict(
            name=name,
            argv=argv,
            passed=False,
            timed_out=name == "repository_health",
            exit_code=1,
            wall_time_s=0.01,
            stdout_reference=dict(path=str(log)),
            stderr_reference=dict(path=str(log)),
        )

    monkeypatch.setattr(m, "command", command)
    result = m.run("child", ["test"], tmp_path, 1)
    assert not result["passed"]
    result = m.health_run(tmp_path)
    assert result["affects_gate"] is False
    assert result["timeouts"] == ["repository_health"]
    assert result["failed"] == [
        "package_clippy",
        "package_format",
        "historical_e2e",
        "repository_health",
    ]
    assert "FAILED old_test" in result["failure_details"]
    assert calls == [
        "child",
        "package_clippy",
        "package_format",
        "historical_e2e",
        "repository_health",
    ]


def test_equal_ulp_full_schema(data, python, tmp_path):
    """SCENARIO-V852-SUMM-RUST-5: equal ULP errors are valid parity evidence."""
    clock = m.clock_state()
    result = m.compare(data, python, python)
    tie = 1.3322676295501878e-15
    result["parity_summary"] = dict.fromkeys(m.DIFFS, tie)
    result["max_abs_parity_diff_overall"] = tie
    for row in result["rows"]:
        row["parity_summary"] = dict.fromkeys(m.DIFFS, tie)
    m.mark(clock, "synthetic_comparison")
    value = m.build(
        data,
        result,
        checks(),
        dict(percent_covered=100.0, missing=0, excluded=0),
        dict(ran=[], failed=[], timeouts=[], affects_gate=False),
        "20261212",
        clock,
    )
    assert value["ragtruth_summary_rust_parity_ready_score"] == 1
    candidate = tmp_path / "synthetic.json"
    m.publish(candidate, value)
    m.progress("equal_ulp_verifier_before")
    child = subprocess.run(
        [sys.executable, str(m.ROOT / "scripts/adversarial_verify.py"), "--json", str(candidate)],
        capture_output=True,
        text=True,
        timeout=60,
    )
    m.progress("equal_ulp_verifier_after")
    report = json.loads(child.stdout)["reports"][0]
    assert report["flag_count"] == 0, report
    assert child.returncode == 0, child.stderr
    value["parity_summary"]["sc_conformal_diff"] = 1.42e-14
    value["parity_summary"]["tok_head_diff"] = 0.0
    for row in value["rows"]:
        row["parity_summary"]["sc_conformal_diff"] = 1.42e-14
        row["parity_summary"]["tok_head_diff"] = 0.0
    m.publish(candidate, value)
    m.progress("zero_token_error_row_lint_before")
    child = subprocess.run(
        [
            sys.executable,
            str(m.ROOT / "scripts/verdict_row_consistency_lint.py"),
            "--strict",
            str(candidate),
        ],
        capture_output=True,
        text=True,
        timeout=60,
    )
    m.progress("zero_token_error_row_lint_after")
    assert child.returncode == 0, child.stdout + child.stderr
    with pytest.raises(ValueError, match="primary_json_size_limit"):
        m.publish(tmp_path / "oversize.json", dict(padding="x" * 10_000_000))


def test_severity_and_token_controls(data, python, tmp_path):
    """REQ-V852-SUMM-RUST-3: reject policy, token, and severity drift."""
    assert len(data["input"]["traces"]) == 510
    assert len(data["input"]["token_heads"]) == 4
    assert set(data["input"]["cal_severity"]) <= {0, 1, 2}
    assert len(python["token_rows"]) == 510
    bad = deepcopy(python)
    bad["token_rows"][0]["arms"][next(iter(data["input"]["token_heads"]))]["probability"][0] += 0.01
    with pytest.raises(ValueError):
        m.compare(data, python, bad)
    bad = deepcopy(python)
    bad["diagnostics"][m.CORE[0]]["cfc_pac"]["groups"]["short"]["support"] += 1
    with pytest.raises(ValueError):
        m.compare(data, python, bad)
    bad = deepcopy(data)
    bad["sealed_policies"][m.CORE[0]]["ctrc"]["targets"]["0.1"]["grid"][0]["l_statistic"] = 100.0
    with pytest.raises(ValueError):
        m.recover_severity(bad["sealed"], bad["sealed_policies"], data["input"]["cal_losses"])


def test_selective_policy_controls(data, python):
    """SCENARIO-V852-SUMM-RUST-3: catch selective severity and judge decision drift."""
    assert "token_critical_attribution" in data["input"]["token_heads"]
    for field in ["score", "scope"]:
        assert field in python["diagnostics"][m.PRIMARY]
    assert (
        python["diagnostics"]["touckan_energy"]["scope"]["targets"]["0.2"]["threshold"]
        == 0.6502253609546007
    )
    for field, value in [("score_test_selected", True), ("scope_judge_label", 3)]:
        bad = deepcopy(python)
        bad["rows"][0]["arms"][m.PRIMARY][field] = value
        with pytest.raises(ValueError):
            m.compare(data, python, bad)
    bad = deepcopy(data)
    bad["sealed_policies"][m.PRIMARY]["score"]["calibration_weighted_loss_sum"] = -100.0
    with pytest.raises(ValueError):
        m.recover_severity(bad["sealed"], bad["sealed_policies"], data["input"]["cal_losses"])
