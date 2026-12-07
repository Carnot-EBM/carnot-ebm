"""REQ-REPORT-9921: blind shifted learning, recovery and current-code gates."""

from copy import deepcopy
import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from carnot.reporting import tool_shifted_self_learning_9921 as m


@pytest.fixture(scope="module")
def work() -> dict[str, Any]:
    """Use authenticated public evidence so tests exercise the actual stream."""
    return m.prepare(m.source(m.ROOT))


def test_authority_and_isolation(work: dict[str, Any]) -> None:
    """SCENARIO-REPORT-9921-AUTH: pin public features and local helper ownership."""
    assert len(work["rows"]) == 900
    assert [len(b) for b in work["blocks"]] == [30] * 12
    assert m.validate(work["rows"], work["blocks"]) is None
    for name in ("validate", "read_labels", "typed", "prepare"):
        assert getattr(m, name).__module__ == m.__name__
    assert "prospective_contrastive_energy_9799" not in Path(m.__file__).read_text()
    assert not m.code_importers(
        m.ROOT,
        [
            "python/carnot/reporting/tool_shifted_self_learning_9921.py",
            "scripts/experiments/experiment_9921_v837_tool_shifted_self_learning.py",
        ],
        "tests/python/test_v837_tool_shifted_self_learning_9921.py",
    )
    bad = deepcopy(work["rows"])
    bad[0]["item_id"] = bad[1]["item_id"]
    with pytest.raises(ValueError):
        m.validate(bad, work["blocks"])
    with pytest.raises(ValueError):
        m.read_labels(work["label_reference"], work["rows"][-1:], "TEST300")
    with pytest.raises(ValueError):
        m.read({"path": str(m.ROOT / "CODEX.md"), "sha256": "wrong"})


@pytest.mark.parametrize(
    "p,empty,want",
    [
        (0.1, False, "accept"),
        (0.9, False, "reject"),
        (0.5, False, "abstain"),
        (0.01, True, "abstain"),
    ],
)
def test_decisions(p: float, empty: bool, want: str) -> None:
    """SCENARIO-REPORT-9921-LEARN: preserve frozen decision boundaries."""
    assert m.typed(p, empty) == want


def test_initial_logits_and_gradients(work: dict[str, Any]) -> None:
    """SCENARIO-REPORT-9921-LEARN: all adaptive heads start at the frozen prior."""
    state = m.initial(work)
    indices = work["blocks"][0]
    y = np.arange(30) % 2
    for arm in m.ARMS:
        assert np.array_equal(
            m.logits(work, state["heads"][arm], arm, indices),
            np.asarray(work["priors"][m.prior_kind(arm)])[indices],
        )
    for arm in m.ADAPTIVE:
        theta = np.asarray(state["heads"][arm]) + 0.02
        fun, grad = m.objective(theta, work, arm, indices, y)
        assert np.isfinite(fun)
        numerical = []
        for j in range(len(theta)):
            delta = np.zeros_like(theta)
            delta[j] = 1e-5
            numerical.append(
                (
                    m.objective(theta + delta, work, arm, indices, y)[0]
                    - m.objective(theta - delta, work, arm, indices, y)[0]
                )
                / 2e-5
            )
        assert np.allclose(grad, numerical, atol=1e-6)


def test_scalar_label_reader(tmp_path: Path) -> None:
    """SCENARIO-REPORT-9921-AUTH: decode only an explicitly approved item scalar."""
    row = {"item_id": "allowed", "static_role": "TRAIN360"}
    path = tmp_path / "labels.json"
    for payload in (
        {"rows": [{"item_id": "allowed", "label": 1}]},
        {"rows": [{"item_id": "allowed", "label": 9}]},
        {"rows": []},
    ):
        m.atomic_json(path, payload)
        if payload.get("rows") and payload["rows"][0]["label"] == 1:
            assert m.read_labels(m.ref(path), [row], "TRAIN360") == {"allowed": 1}
        else:
            with pytest.raises(ValueError):
                m.read_labels(m.ref(path), [row], "TRAIN360")


@pytest.fixture(scope="module")
def recovery(work: dict[str, Any], tmp_path_factory: pytest.TempPathFactory) -> dict[str, Any]:
    """Retain a single real recovery run for independent export and runner assertions."""
    return m.recover(work, tmp_path_factory.mktemp("exp9921-recovery"))


def test_real_recovery_seal_and_shadows(
    work: dict[str, Any], tmp_path: Path, recovery: dict[str, Any]
) -> None:
    """SCENARIO-REPORT-9921-RECOVERY: fresh OS hard exit, exact restart and replay."""
    assert recovery["e2e_020_exit_code"] == 73
    assert recovery["e2e_020_resume_max_abs_diff"] == 0.0
    assert recovery["e2e_020_recovery_passed"] is True
    state = recovery["state"]
    assert len(state["outcomes"]) == 360
    assert len(state["predictions"]) == 360 * len(m.ARMS)
    assert len(state["guards"]) == 12 * len(m.ADAPTIVE)
    assert all(g["after_loss"] <= g["before_loss"] for g in state["guards"])
    before = m.canonical_hash(state)
    tracks = m.shadows(work, state)
    assert m.canonical_hash(state) == before
    assert sum(len(v["tracks"]) for v in tracks.values()) == 51
    assert all(len(t["trace"]) == 12 for v in tracks.values() for t in v["tracks"])
    checks = [{"name": name, "passed": True} for name in m.REQUIRED]
    cov = {"percent_covered": 100.0, "excluded": 0}
    artifact = m.build(work, recovery, checks, cov, {}, tmp_path, "20261207", {"start": 0.0}, 1)
    path = tmp_path / "artifact.json"
    m.publish(path, artifact)
    assert m.replay(path)["max_abs_diff"] == 0.0
    assert len(artifact["per_unit_rows"]) == 360 * len(m.ARMS)
    assert artifact["verdict_class"] == "null"
    assert artifact["task_id"] == "exp9921-tool-shifted-self-learning"
    assert artifact["milestone"] == "2026.12.837"
    assert type(artifact["experiment_id"]) is int and artifact["experiment_id"] == 9921
    assert artifact["completed_blocks"] == 12
    assert artifact["test300_label_access_count"] == 0
    assert artifact["exit_73_resume_verified"] is True
    assert artifact["exit_73_resume_max_abs_diff"] == 0.0
    assert artifact["block_count"] == 12
    assert artifact["crash_recovery_exit_code"] == 73
    assert artifact["crash_recovery_max_abs_diff"] == 0.0
    assert m.read(artifact["shadow_traces_reference"])["non_interfering"]
    assert artifact["test300_labels_accessed"] is False
    assert artifact["label_access_roles"] == ["TRAIN360"]
    assert m.ready(checks, cov, recovery)
    assert not m.ready([], cov, recovery)
    bad = {"state": recovery["state"], "sha256": "original"}
    bad["sha256"] = "tampered"
    m.atomic_json(tmp_path / "full/state.json", bad)
    with pytest.raises(ValueError):
        m.drive(work, tmp_path / "full")


def test_qualification_and_consumer_inventory(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """SCENARIO-REPORT-9921-GATES: consumers join tests and incomplete coverage fails."""
    calls = []

    def fake_command(name: str, argv: list[str], raw: Path, timeout: float) -> dict[str, Any]:
        calls.append((name, argv))
        return dict(name=name, passed=True)

    class FakeCoverage:
        def __init__(self, **kwargs: Any) -> None:
            pass

        def load(self) -> None:
            pass

        def analysis2(self, path: str) -> tuple[str, list[int], list[int], list[int], str]:
            return path, [1], [], [], ""

    monkeypatch.setattr(m, "command", fake_command)
    monkeypatch.setattr(m, "Coverage", FakeCoverage)
    monkeypatch.setattr(m, "code_importers", lambda *args: ["tests/python/consumer.py"])
    (tmp_path / ".coverage").touch()
    checks, coverage = m.qualify(tmp_path)
    assert coverage["percent_covered"] == 100.0
    assert coverage["excluded"] == 0
    assert "tests/python/consumer.py" in calls[0][1]
    assert not next(c for c in checks if c["name"] == "zero_preexisting_importers")["passed"]


@pytest.mark.parametrize("passed,timed_out", [(True, False), (False, False), (False, True)])
def test_health_never_gates(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, passed: bool, timed_out: bool
) -> None:
    """SCENARIO-REPORT-9921-GATES: retain failures and timeout without changing gates."""
    log = tmp_path / "health.log"
    log.write_text("FAILED old-test\nERROR old-collection\nE old-detail\n")
    receipt = dict(
        passed=passed,
        timed_out=timed_out,
        wall_time_s=0.01,
        stdout_reference=m.ref(log),
        stderr_reference=m.ref(log),
    )
    monkeypatch.setattr(m, "command", lambda *args: receipt)
    outcome = m.health_run(tmp_path)
    assert outcome["affects_gate"] is False
    assert bool(outcome["failed"]) != passed
    assert bool(outcome["timeouts"]) == timed_out
    assert outcome["failure_details"]


def test_runner_publication(
    work: dict[str, Any], recovery: dict[str, Any], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """SCENARIO-REPORT-9921-GATES: real publication is gated and cold-replayable."""
    checks = [
        {"name": n, "passed": True}
        for n in m.REQUIRED
        if n not in ("cold_replay", "row_lint", "verifier_check", "recovery")
    ]
    coverage = dict(percent_covered=100.0, excluded=0)
    monkeypatch.setattr(m, "source", lambda root: work)
    monkeypatch.setattr(m, "prepare", lambda data: data)
    monkeypatch.setattr(m, "recover", lambda *args: recovery)
    monkeypatch.setattr(m, "qualify", lambda *args: (checks, coverage))
    monkeypatch.setattr(
        m, "health_run", lambda *args: dict(affects_gate=False, failed=["historical"])
    )
    monkeypatch.setattr(m, "command", lambda name, *args: dict(name=name, passed=True))
    monkeypatch.setattr(
        m,
        "verifier_check",
        lambda receipt: dict(receipt, verifier_report={"reports": [dict(max_severity=0)]}),
    )
    output = tmp_path / "result.json"
    assert m.main(["--output", str(output), "--raw", str(tmp_path)]) == 0
    value = json.loads(output.read_text())
    assert value["tool_online_predictions_ready_score"] == 1
    assert value["health_run"]["failed"] == ["historical"]
    assert m.main(["--verify", str(output)]) == 0
    assert value["phase_timing_basis"].startswith("disjoint monotonic")
    with pytest.raises(SystemExit):
        m.main(["--date", "wrong"])
    with pytest.raises(ValueError):
        m.main(["--worker", str(output)])
    value["test300_labels_accessed"] = True
    m.publish(output, value)
    with pytest.raises(ValueError):
        m.replay(output)


def test_rollback_and_causality(work: dict[str, Any], monkeypatch: pytest.MonkeyPatch) -> None:
    """SCENARIO-REPORT-9921-LEARN: reject released-training damage without moving fitted parameters."""
    state = m.initial(work)
    before = m.predict(work, state, work["blocks"][0], "STREAM360", 0)
    state["predictions"] = before
    observed = {work["rows"][i]["item_id"]: i % 2 for i in work["blocks"][0]}
    from types import SimpleNamespace

    monkeypatch.setattr(
        m,
        "minimize",
        lambda fun, old, **kwargs: SimpleNamespace(x=np.full_like(old, 1e5), success=False),
    )
    m.update(work, state, observed)
    assert before == m.predict(work, m.initial(work), work["blocks"][0], "STREAM360", 0)
    for guard in state["guards"]:
        if not guard["accepted"]:
            assert state["heads"][guard["arm"]] == m.initial(work)["heads"][guard["arm"]]
    assert any(not g["accepted"] for g in state["guards"])
    bad = m.initial(work)
    bad["block"] = 1
    with pytest.raises(ValueError, match="unreleased|release_scope"):
        m.update(work, bad, observed)


def test_local_utilities_and_verifier(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """SCENARIO-REPORT-9921-GATES: real subprocess caps and verifier severity handling."""
    import sys

    good = m.command("ok", [sys.executable, "-c", "print('ok')"], tmp_path, 20)
    assert good["passed"]
    timeout = m.command(
        "timeout", [sys.executable, "-c", "import time; time.sleep(10)"], tmp_path, 0.01
    )
    assert timeout["timed_out"] and not timeout["passed"]
    original_wait = m.subprocess.Popen.wait
    count = 0

    def wait_once(process: Any, timeout: Any = None) -> Any:
        nonlocal count
        count += 1
        if count == 1:
            raise m.subprocess.TimeoutExpired("test heartbeat", 0)
        return original_wait(process, timeout=timeout)

    monkeypatch.setattr(m.subprocess.Popen, "wait", wait_once)
    assert m.command("heartbeat", [sys.executable, "-c", "pass"], tmp_path, 20)["passed"]
    path = tmp_path / "report.json"
    for flags, severity, expected in (
        ([], -1, True),
        ([{"severity": "info"}], 0, True),
        ([{"severity": "warning"}], 1, False),
    ):
        m.atomic_json(
            path, {"reports": [{"loaded": True, "flags": flags, "max_severity": severity}]}
        )
        result = m.verifier_check(dict(stdout_reference=m.ref(path), timed_out=False))
        assert result["passed"] == expected
    path.write_text("bad json")
    assert not m.verifier_check(dict(stdout_reference=m.ref(path), timed_out=False))["passed"]


def test_local_ast_importers(tmp_path: Path) -> None:
    """SCENARIO-REPORT-9921-GATES: AST imports count; artifact filename text does not."""
    folder = tmp_path / "tests"
    folder.mkdir()
    cases = {
        "direct.py": "import package.owned\n",
        "from_import.py": "from package import owned\n",
        "dynamic.py": "importlib.import_module('package.owned')\n",
        "text.py": "value = 'owned.py'\n",
        "broken.py": "import owned !\n",
        "unrelated.py": "import json\n",
    }
    for name, text in cases.items():
        (folder / name).write_text(text)
    found = m.code_importers(tmp_path, ["python/owned.py"], "tests/own_test.py")
    assert found == [
        "tests/" + n for n in ("broken.py", "direct.py", "dynamic.py", "from_import.py")
    ]


def test_endpoint_and_release_order(work: dict[str, Any], recovery: dict[str, Any]) -> None:
    """SCENARIO-REPORT-9921-RECOVERY: every release follows the full durable block seal."""
    state = recovery["state"]
    assert len(state["test_predictions"]) == 300 * len(m.ARMS)
    assert recovery["e2e_020_test_resume_max_abs_diff"] == 0.0
    assert [e["kind"] for e in state["events"]] == [
        k for _ in range(12) for k in ("seal", "release")
    ]
    for block in range(12):
        assert state["events"][2 * block]["prediction_count"] == 30 * len(m.ARMS)
        assert state["events"][2 * block]["released_support"] == block * 30
    assert work["source_head"]["fit_role"] == "TRAIN360"
    assert len(work["source_head"]["weights"]) == 16
    x = np.asarray([r["features"]["localized_contrastive_energy"] for r in work["rows"]])
    h = work["source_head"]
    expected = (h["bias"] + ((x - h["mean"]) / h["std"]) @ np.asarray(h["weights"])) / h[
        "calibration"
    ]["temperature"]
    assert np.array_equal(expected, work["priors"]["localized_contrastive_energy"])
    for group in m.shadows(work, state).values():
        assert group["learner_state_hash_before"] == group["learner_state_hash_after"]
        assert group["affects_predictions"] is False and group["affects_updates"] is False
        assert all(
            t["trace"][b]["prior_residual_support"] == 30 * b
            for t in group["tracks"]
            for b in range(12)
        )


def test_stream_replay_tamper_and_feature_guards(
    work: dict[str, Any], recovery: dict[str, Any], tmp_path: Path
) -> None:
    """SCENARIO-REPORT-9921-SEAL: block heads replay every stream seal and reject drift."""
    checks = [{"name": name, "passed": True} for name in m.REQUIRED]
    value = m.build(
        work,
        recovery,
        checks,
        {"percent_covered": 100.0, "excluded": 0},
        {},
        tmp_path,
        "20261207",
        {"phase": 1.0},
        1,
    )
    artifact = tmp_path / "artifact.json"
    m.publish(artifact, value)
    assert m.replay(artifact)["stream_prediction_count"] == 360 * len(m.ARMS)
    stream_path = Path(value["stream_predictions_reference"]["path"])
    stream = json.loads(stream_path.read_bytes())
    stream["rows"][0]["p_error"] += 0.01
    m.atomic_json(stream_path, stream)
    value["stream_predictions_reference"] = m.ref(stream_path)
    m.publish(artifact, value)
    with pytest.raises(ValueError, match="stream_prediction_drift"):
        m.replay(artifact)
    bad = deepcopy(work["rows"])
    bad[0]["features"]["raw_energy"][0] += 1
    with pytest.raises(ValueError, match="feature_identity"):
        m.validate(bad, work["blocks"])


def test_importer_inventory_skips_owned_test(tmp_path: Path) -> None:
    """SCENARIO-REPORT-9921-GATES: the new module's own test is not a historical consumer."""
    (tmp_path / "tests").mkdir()
    (tmp_path / "tests/own_test.py").write_text("import owned\n")
    assert m.code_importers(tmp_path, ["python/owned.py"], "tests/own_test.py") == []


def test_vector_refit_and_corresponding_priors(work: dict[str, Any]) -> None:
    """SCENARIO-REPORT-9921-LEARN: vector refit reaches features hidden from 1D."""
    state = m.initial(work)
    assert len(m.ARMS) == 7 and len(m.ADAPTIVE) == 6
    assert len(state["heads"]["adaptive_kan_tsl_refit"]) > 16
    indices = work["blocks"][0]
    for key, arm in [
        ("localized_contrastive_energy", "frozen_readme_prior"),
        ("probability_length_rich", "adaptive_probability_length_rich"),
    ]:
        h = work["prior_heads"]["heads"][key]
        x = np.asarray([r["features"][key] for r in work["rows"]])
        z = h["bias"] + ((x - h["mean"]) / h["std"]) @ np.asarray(h["weights"])
        assert np.array_equal(z / h["calibration"]["temperature"], work["priors"][key])
        assert m.prior_kind(arm) == key
    changed = deepcopy(work)
    changed["designs"]["localized_contrastive_energy"][indices[0]][16] += 1
    theta = np.asarray(state["heads"]["adaptive_kan_tsl_refit"])
    theta[16] = 0.3
    assert (
        m.logits(work, theta, "adaptive_kan_tsl_refit", indices)[0]
        != m.logits(changed, theta, "adaptive_kan_tsl_refit", indices)[0]
    )
    old = state["heads"]["legacy_1d_adaptive_kan_tsl"]
    assert np.array_equal(
        m.logits(work, old, "legacy_1d_adaptive_kan_tsl", indices),
        m.logits(changed, old, "legacy_1d_adaptive_kan_tsl", indices),
    )


def test_guard_labels_do_not_fit_candidates(
    work: dict[str, Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    """SCENARIO-REPORT-9921-LEARN: CAL is absent from fitting and rollback."""
    from types import SimpleNamespace

    candidates: list[Any] = []

    def fitting(fun: Any, old: Any, **kw: Any) -> Any:
        candidates.append(kw["args"][3].tolist())
        return SimpleNamespace(x=old, success=True)

    monkeypatch.setattr(m, "minimize", fitting)
    observed = {work["rows"][i]["item_id"]: i % 2 for i in work["blocks"][0]}
    for invert in [False, True]:
        data = deepcopy(work)
        if invert:
            data["unused_forbidden_guard"] = [1, 0]
        state = m.initial(data)
        state["predictions"] = m.predict(data, state, data["blocks"][0], "STREAM360", 0)
        m.update(data, state, observed)
        assert all(state["heads"][a] == m.initial(data)["heads"][a] for a in m.FROZEN)
    assert candidates[:6] == candidates[6:]
    observed[work["rows"][work["blocks"][1][0]]["item_id"]] = 1
    with pytest.raises(ValueError, match="release_scope"):
        m.update(work, m.initial(work), observed)


def test_shadows_causal_and_binomial_endpoints(
    work: dict[str, Any], recovery: dict[str, Any]
) -> None:
    """SCENARIO-REPORT-9921-SHADOWS: future outcomes do not enter earlier monitors."""
    state = recovery["state"]
    before = m.shadows(work, state)
    changed = deepcopy(state)
    for i in work["blocks"][-1]:
        key = work["rows"][i]["item_id"]
        changed["outcomes"][key] = 1 - changed["outcomes"][key]
    after = m.shadows(work, changed)
    for group in before:
        for a, b in zip(before[group]["tracks"], after[group]["tracks"], strict=True):
            assert a["trace"][:-1] == b["trace"][:-1]
    assert m.cp_upper(0, 0, 0.05) == 1.0
    assert m.cp_upper(5, 5, 0.05) == 1.0
    assert m.cp_upper(0, 10, 0.05) == pytest.approx(1 - 0.05**0.1)
    tracks = before["v830_shadows_summary"]["tracks"]
    assert len(tracks) == 4
    assert {t["key"] for t in before["v831_shadows_summary"]["tracks"]} == {
        "laci",
        "cop",
        "retro",
        "pricecheck",
    }
    for t in tracks:
        assert t["trace"][0]["prior_residual_support"] == 0
        assert t["trace"][-1]["prior_residual_support"] == 330
    assert all(t["trace"][0]["buffer_support"] == 0 for t in tracks if t["key"] == "replay")


def test_owned_gate_fails_closed(work: dict[str, Any], recovery: dict[str, Any]) -> None:
    """SCENARIO-REPORT-9921-GATES: missing work and coverage cannot qualify."""
    checks = [{"name": n, "passed": True} for n in m.REQUIRED]
    assert not m.ready(checks, {"percent_covered": 99.9, "excluded": 0}, recovery)
    assert not m.ready(checks, {"percent_covered": 100.0, "excluded": 1}, recovery)
    bad = deepcopy(checks)
    bad[0]["passed"] = False
    assert not m.ready(bad, {"percent_covered": 100.0, "excluded": 0}, recovery)


def test_v833_and_carried_shadows(work: dict[str, Any], recovery: dict[str, Any]) -> None:
    """REQ-REPORT-9921-SHADOWS: capacity, belief, shield and measured gain remain telemetry."""
    groups = m.shadows(work, recovery["state"])
    v833 = {t["key"]: t for t in groups["v833_shadows_summary"]["tracks"]}
    assert set(v833) == {"ca_ocrc", "bayesianprm", "ocs", "delta_prm"}
    for b in range(12):
        ca = v833["ca_ocrc"]["trace"][b]
        assert ca["capacity"] == 15 and ca["tracked_count"] == 15
        assert ca["inclusion_probability"] == 0.5
        assert ca["pending_before_release"] == 15
        assert ca["delayed_blocks"] == 1
        assert ca["fit_support"] == b * 30
        belief = v833["bayesianprm"]["trace"][b]
        assert sum(belief["belief_before"]) == pytest.approx(1)
        assert belief["conservative_mean_p_error"] >= belief["reliability_mean_p_error"]
        assert v833["delta_prm"]["trace"][b]["measured"] is True
        assert v833["ocs"]["trace"][b]["feedback_support"] == b * 30
    carried = {t["key"]: t for t in groups["v832_shadows_summary"]["tracks"]}
    assert set(carried) == {"eclosure", "caea", "care", "mig"}
    assert all(r["measured"] is False for r in carried["mig"]["trace"])
    assert (
        m.canonical_hash(recovery["state"])
        == groups["v833_shadows_summary"]["learner_state_hash_after"]
    )


def test_checkpoint_blindness_and_phase(work: dict[str, Any], tmp_path: Path) -> None:
    """REQ-REPORT-9921-AUTH: even a correctly rehashed checkpoint cannot admit TEST access."""
    for key, value in [("test300_label_access_count", 1), ("phase", "invalid"), ("block", 1)]:
        state = m.initial(work)
        state[key] = value
        m.save(tmp_path / "state.json", state)
        with pytest.raises(ValueError):
            m.drive(work, tmp_path)


def test_v834_shadows_and_blind_identity(work: dict[str, Any], recovery: dict[str, Any]) -> None:
    """REQ-REPORT-9921-SHADOWS: five new tracks remain causal and isolated."""
    groups = m.shadows(work, recovery["state"])
    v834 = {t["key"]: t for t in groups["v834_shadow_summaries"]["tracks"]}
    assert set(v834) == {"cct", "conformal_thinking", "orca", "cspo", "pacr"}
    for block in range(12):
        assert v834["cct"]["trace"][block]["labels_used"] == 0
        assert v834["orca"]["trace"][block]["fit_support"] == block * 30
        assert 0 < v834["cspo"]["trace"][block]["clip_radius"] <= 1
    state = recovery["state"]
    assert state["test300_labels_accessed"] is False
    assert state["test300_label_access_count"] == 0
    assert recovery["e2e020_exit73_resume_verified"] is True
    assert recovery["e2e020_max_abs_resume_diff"] == 0.0
    assert len(state["test_predictions"]) == 2100
    assert m.no_static_imports([m.ROOT / path for path in m.OWNED])


def test_v835_diagnostics_and_no_static_import(
    work: dict[str, Any], recovery: dict[str, Any], tmp_path: Path
) -> None:
    """REQ-REPORT-9921-SHADOWS: five own proxies and AST isolation remain causal."""
    group = m.v835_shadows(work, recovery["state"])
    assert {t["paper_arxiv"] for t in group["tracks"]} == {
        "2603.27403",
        "2609.15830",
        "2610.04239",
        "2611.29269",
        "2611.41793",
    }
    assert group["learner_state_hash_before"] == group["learner_state_hash_after"]
    assert not group["affects_predictions"] and not group["affects_updates"]
    assert m.no_static_imports([m.ROOT / p for p in m.OWNED])
    bad = tmp_path / "bad.py"
    bad.write_text("from carnot.reporting import tool_prospective_energy_9920")
    assert not m.no_static_imports([bad])
    bad.write_text("importlib.import_module('carnot.reporting.tool_prospective_energy_9920')")
    assert not m.no_static_imports([bad])
    for track in group["tracks"]:
        assert len(track["trace"]) == 12
        assert track["trace"][0]["prior_residual_support"] == 0
    tracks = {t["key"]: t for t in group["tracks"]}
    assert all(not t["measured"] for t in tracks["paraphrase"]["trace"])
    assert all(t["screen_support"] == b * 30 for b, t in enumerate(tracks["hardnet"]["trace"]))


def test_v836_shadows_and_no_cal_access(work: dict[str, Any], recovery: dict[str, Any]) -> None:
    """REQ-REPORT-9921-SHADOWS: four new causal tracks cannot move weights."""
    assert "cal" not in work and "guard_labels" not in work
    state = recovery["state"]
    before = m.canonical_hash(state)
    group = m.v836_shadows(work, state)
    assert m.canonical_hash(state) == before == group["learner_state_hash_after"]
    assert {t["key"] for t in group["tracks"]} == {"tokenhd", "foretoken", "sopo", "kac"}
    assert all(len(t["trace"]) == 12 for t in group["tracks"])
    altered = deepcopy(state)
    for i in work["blocks"][-1]:
        key = work["rows"][i]["item_id"]
        altered["outcomes"][key] = 1 - altered["outcomes"][key]
    later = m.v836_shadows(work, altered)
    for a, b in zip(group["tracks"], later["tracks"], strict=True):
        assert a["trace"][:-1] == b["trace"][:-1]
    for role in ["CAL240", "TEST300"]:
        with pytest.raises(ValueError, match="forbidden_label_role"):
            m.read_labels(work["label_reference"], [], role)


def test_kan_cl_importance_gradient_and_checkpoint(
    work: dict[str, Any], recovery: dict[str, Any]
) -> None:
    """REQ-REPORT-9921-KANCL: nonuniform knot anchors change the real gradient."""
    arm = "adaptive_kan_cl_refit"
    state = m.initial(work)
    theta = np.asarray(state["heads"][arm]) + 0.04
    width = len(work["designs"]["localized_contrastive_energy"][0])
    count = len(theta) - width - 1
    context = dict(anchor=[0.01] * count, importance=np.linspace(0.2, 2, count).tolist())
    indices = work["blocks"][0]
    y = np.arange(30) % 2
    loss, gradient = m.objective(theta, work, arm, indices, y, context)
    plain_loss, plain_gradient = m.objective(theta, work, arm, indices, y)
    assert loss > plain_loss
    assert np.array_equal(gradient[:width], plain_gradient[:width])
    assert not np.array_equal(gradient[width:-1], plain_gradient[width:-1])
    numerical = []
    for j in range(len(theta)):
        delta = np.zeros_like(theta)
        delta[j] = 1e-5
        numerical.append(
            (
                m.objective(theta + delta, work, arm, indices, y, context)[0]
                - m.objective(theta - delta, work, arm, indices, y, context)[0]
            )
            / 2e-5
        )
    assert np.allclose(gradient, numerical, atol=1e-6)
    cl = recovery["state"]["kan_cl"]
    assert cl["updates"] == 12
    assert [r["released_support"] for r in cl["history"]] == list(range(30, 361, 30))
    assert len(cl["importance"]) == count
    assert np.ptp(cl["importance"]) > 0
    assert np.all(np.asarray(cl["importance"]) >= 0)
    assert cl["anchor"] == recovery["state"]["heads"][arm][width:-1]
    assert recovery["complete_state_hash"] == recovery["resumed_state_hash"]
    assert any(g["accepted"] for g in recovery["state"]["guards"] if g["arm"] == arm)
    bad = dict(context, importance=[-1.0] * count)
    with pytest.raises(ValueError, match="knot_importance"):
        m.objective(theta, work, arm, indices, y, bad)


def test_v837_shadows_and_exact_active_replay(
    work: dict[str, Any], recovery: dict[str, Any], tmp_path: Path
) -> None:
    """REQ-REPORT-9921-SHADOWS: current feedback never sets current thresholds."""
    state = recovery["state"]
    before = m.canonical_hash(state)
    group = m.v837_shadows(work, state)
    assert group["noninterference_max_abs_diff"] == 0.0
    assert group["learner_state_hash_before"] == before == m.canonical_hash(state)
    tracks = {t["key"]: t for t in group["tracks"]}
    assert set(tracks) == {"ds_cp", "bcea", "cw_conformal", "kan_cl"}
    altered = deepcopy(state)
    for i in work["blocks"][0]:
        key = work["rows"][i]["item_id"]
        altered["outcomes"][key] = 1 - altered["outcomes"][key]
    changed = m.v837_shadows(work, altered)
    for key, track in tracks.items():
        assert (
            track["trace"][0] == next(t for t in changed["tracks"] if t["key"] == key)["trace"][0]
        )
        assert len(track["trace"]) == 12
    assert tracks["bcea"]["trace"][-1]["cumulative_budget"] <= 36
    for key in ("ds_cp", "cw_conformal"):
        assert tracks[key]["trace"][0]["radius"] == 1.0
    bad = deepcopy(state)
    bad["predictions"][0]["p_error"] += 0.01
    with pytest.raises(ValueError, match="shadow_prediction_drift"):
        m.v837_shadows(work, bad)
    checks = [{"name": n, "passed": True} for n in m.REQUIRED]
    artifact = m.build(
        work,
        recovery,
        checks,
        dict(percent_covered=100.0, excluded=0),
        {},
        tmp_path,
        "20261207",
        {"phase": 1.0},
        1,
    )
    assert artifact["milestone"] == "2026.12.837"
    assert artifact["task_id"] == "exp9921-tool-shifted-self-learning"
    assert type(artifact["experiment_id"]) is int and artifact["experiment_id"] == 9921
    assert artifact["stream_blocks"] == 12 and artifact["stream_items"] == 360
    assert artifact["label_access_roles"] == ["TRAIN360"]
    assert artifact["label_access_count"] == 360
    assert artifact["shadow_noninterference_exact"] is True
    assert artifact["kan_cl_summary"]["updates"] == 12
    assert artifact["honest_verdict"] == "complete_null_v837_tool_shifted_learning"
    assert artifact["verdict_class"] == "null"


def test_verifier_structural_counts_require_authenticated_events(
    work: dict[str, Any], recovery: dict[str, Any], tmp_path: Path
) -> None:
    """REQ-REPORT-9921-GATES: independently prove counts; preserve every raw flag."""
    artifact = m.build(
        work,
        recovery,
        [],
        dict(percent_covered=100.0, excluded=0),
        {},
        tmp_path,
        "20261207",
        {"phase": 1.0},
        1,
    )
    path = tmp_path / "candidate.json"
    m.publish(path, artifact)
    flags = [
        dict(
            kind="TAUTOLOGY",
            severity="critical",
            detail=f"{key}=360.0 and stream_items=360.0 agree to >5 sig figs. "
            "Two distinct metrics matching this precisely is more likely a bug than a finding.",
        )
        for key in ("label_access_count", "stream_item_count")
    ]
    report = dict(artifact=str(path), loaded=True, max_severity=2, flags=flags)
    proof = m.count_identity_check(report)
    assert proof["passed"] and proof["stream_items"] == 360
    assert proof["released_item_count"] == 360 and proof["label_access_roles"] == ["TRAIN360"]
    assert report["max_severity"] == 2 and all(f["severity"] == "critical" for f in report["flags"])
    output = tmp_path / "verifier.json"
    m.atomic_json(output, dict(reports=[report]))
    receipt = m.verifier_check(dict(stdout_reference=m.ref(output), timed_out=False))
    assert receipt["passed"] and receipt["verifier_report"]["reports"][0]["max_severity"] == 0
    assert receipt["raw_verifier_report"]["reports"][0]["max_severity"] == 2
    changed = deepcopy(report)
    changed["flags"][0]["detail"] = "auroc=0.9 and control=0.9 agree"
    assert not m.count_identity_check(changed)["passed"]
    changed["flags"][0]["kind"] = "INFERENCE_PROVENANCE_CONTRADICTION"
    m.atomic_json(output, dict(reports=[changed]))
    assert not m.verifier_check(dict(stdout_reference=m.ref(output), timed_out=False))["passed"]
    artifact["stream_items"] = 359
    m.publish(path, artifact)
    assert not m.count_identity_check(report)["passed"]
    artifact["stream_items"] = 360
    stream_path = Path(artifact["stream_predictions_reference"]["path"])
    stream = m.read(artifact["stream_predictions_reference"])
    stream["events"][1]["item_ids"] = []
    m.atomic_json(stream_path, stream)
    artifact["stream_predictions_reference"] = m.ref(stream_path)
    m.publish(path, artifact)
    assert not m.count_identity_check(report)["passed"]
