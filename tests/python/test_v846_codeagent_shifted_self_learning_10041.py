"""REQ-REPORT-10041: test causal online learning before canonical publication."""

from copy import deepcopy
import json
from pathlib import Path
import runpy
from typing import Any

import numpy as np
import pytest

from carnot.reporting import codeagent_shifted_self_learning_10041 as m


@pytest.fixture(scope="module")
def work() -> dict[str, Any]:
    """REQ-REPORT-10041-AUTH: bind real admitted public features and priors."""
    return m.prepare(m.source(m.ROOT))


@pytest.fixture(scope="module")
def recovery(work: dict[str, Any], tmp_path_factory: pytest.TempPathFactory) -> dict[str, Any]:
    """REQ-REPORT-10041-RECOVERY: use independent real OS children."""
    return m.recover(work, tmp_path_factory.mktemp("exp10041-recovery"))


def test_authority_and_priors(work: dict[str, Any], tmp_path: Path) -> None:
    """REQ-REPORT-10041-AUTH: source transforms and zero residuals stay exact."""
    assert len(work["rows"]) == 510 and len(work["blocks"]) == 6
    assert len(m.ARMS) == 20
    state = m.initial(work)
    indices = work["blocks"][0]
    for arm in m.ARMS:
        assert np.array_equal(
            m.logits(work, state["heads"][arm], arm, indices),
            np.asarray(work["priors"][m.prior_kind(arm)])[indices],
        )
    assert m.no_static_imports([Path(m.__file__), m.ROOT / m.CLI])
    bad = tmp_path / "bad.py"
    for text in [
        "import carnot.reporting.codeagent_prospective_energy_10040",
        "from carnot.reporting import codeagent_prospective_energy_10040",
        "importlib.import_module('codeagent_prospective_energy_10040')",
    ]:
        bad.write_text(text)
        assert not m.no_static_imports([bad])
    bad.write_text("x = 1")
    assert m.no_static_imports([bad])
    with pytest.raises(ValueError):
        m.read_labels(work["label_reference"], work["rows"][-1:], "TEST180")
    changed = deepcopy(work)
    changed["prior_heads"]["readme"]["heads"]["localized_contrastive_energy"]["std"][0] = 0
    with pytest.raises(ValueError, match="prior_schema"):
        m.prepare(changed)


def test_gradient_and_knot_penalty(work: dict[str, Any]) -> None:
    """REQ-REPORT-10041-CAUSAL: analytic spline gradients match finite differences."""
    state = m.initial(work)
    indices = work["blocks"][0]
    targets = np.arange(30) % 2
    for arm in m.ADAPTIVE:
        theta = np.asarray(state["heads"][arm]) + 0.02
        context = deepcopy(state["kan_cl"][m.origin(arm)])
        context["importance"] = [2.0] * len(context["importance"])
        loss, gradient = m.objective(theta, work, arm, indices, targets, context)
        numerical = []
        for j in range(len(theta)):
            delta = np.zeros_like(theta)
            delta[j] = 1e-5
            numerical.append(
                (
                    m.objective(theta + delta, work, arm, indices, targets, context)[0]
                    - m.objective(theta - delta, work, arm, indices, targets, context)[0]
                )
                / 2e-5
            )
        assert np.isfinite(loss) and np.allclose(gradient, numerical, atol=1e-6)


def test_recovery_and_causality(
    work: dict[str, Any], recovery: dict[str, Any], tmp_path: Path
) -> None:
    """SCENARIO-REPORT-10041-CRASH: 0/73/0 restores every saved numeric value."""
    assert recovery["passed"] and recovery["max_abs_diff"] == 0.0
    assert [r["exit_code"] for r in recovery["receipts"]] == [0, 73, 0]
    assert recovery["checkpoint_bytes_identical"]
    assert recovery["complete_state_hash"] == recovery["resumed_state_hash"]
    assert recovery["shadows_enabled_vs_disabled_verified"]
    assert recovery["shadow_noninterference_max_abs_diff"] == 0.0
    state = recovery["state"]
    assert len(state["outcomes"]) == 180 and len(state["test_predictions"]) == 3600
    assert all(g["after_loss"] <= g["before_loss"] for g in state["guards"])
    for b in range(6):
        seal, release = state["events"][2 * b : 2 * b + 2]
        assert seal["kind"] == "seal" and release["kind"] == "release"
        assert seal["released_support"] == 30 * b
        assert set(release["item_ids"]) == {work["rows"][i]["item_id"] for i in work["blocks"][b]}
    assert state["kan_cl"]["readme"]["updates"] == 6
    assert np.ptp(state["kan_cl"]["readme"]["importance"]) > 0
    for arm in m.FROZEN:
        assert all(h[arm] == state["heads"][arm] for h in state["block_heads"])
    fresh = m.initial(work)
    predictions = m.predict(work, fresh, work["blocks"][0], "STREAM180", 0)
    fresh["predictions"] = deepcopy(predictions)
    labels = {work["rows"][i]["item_id"]: i % 2 for i in work["blocks"][0]}
    m.update(work, fresh, labels)
    assert fresh["predictions"] == predictions
    with pytest.raises(ValueError, match="release_scope"):
        m.update(work, m.initial(work), {"future": 1})
    directory = tmp_path / "checkpoint"
    assert m.drive(work, directory) == state
    assert m.drive(work, directory) == state
    path = directory / "state.json"
    payload = json.loads(path.read_bytes())
    payload["sha256"] = "bad"
    m.atomic_json(path, payload)
    with pytest.raises(ValueError, match="checkpoint_or_request_drift"):
        m.drive(work, directory)


def test_shadows_and_seal(work: dict[str, Any], recovery: dict[str, Any], tmp_path: Path) -> None:
    """REQ-REPORT-10041-SHADOWS / SEAL: diagnosis cannot mutate a sealed score."""
    state = recovery["state"]
    before = m.canonical_hash(state)
    shadow = m.shadows(work, state)
    assert m.canonical_hash(state) == before
    assert set(shadow) == {
        "config_shift_shadow_summary",
        "pace_shadow_summary",
        "diagnostic_shadows_summary",
        "slice_martingale_shadow_summary",
        "ecrc_shadow_summary",
        "pace_and_config_shift_shadow_summary",
        "e_gai_shadow_summary",
        "care_dual_bound_shadow_summary",
    }
    for summary in shadow.values():
        assert summary["non_interfering"] and not summary["affects_predictions"]
        assert summary["learner_state_hash_before"] == summary["learner_state_hash_after"] == before
    traces = shadow["diagnostic_shadows_summary"]["tracks"]
    assert set(traces) == {
        "cost_aware_aci",
        "cpv_trajectory_crc",
        "up_ocp",
        "olcp",
        "counterfactual_ipw_ocp",
    }
    for track in traces.values():
        assert len(track["trace"]) == 6
        assert all(t["prior_support"] == 30 * t["block"] for t in track["trace"])
    assert all(t["radius_before"] == 1.0 for t in traces["cpv_trajectory_crc"]["trace"])
    config = shadow["config_shift_shadow_summary"]
    assert not config["formal_guarantee_claimed"]
    assert all(len(t["fragility_weights"]) == 2 for t in config["trace"])
    refs = m.export(work, recovery, tmp_path)
    assert m.replay(refs["online_seal_reference"]["path"])["passed"]
    seal = m.read(refs["online_seal_reference"])
    seal["prediction_reference"]["sha256"] = "bad"
    seal["seal_checksum"] = m.canonical_hash(
        {k: v for k, v in seal.items() if k != "seal_checksum"}
    )
    m.atomic_json(tmp_path / "badseal.json", seal)
    with pytest.raises(ValueError):
        m.replay(str(tmp_path / "badseal.json"))


def test_scalar_selection(tmp_path: Path) -> None:
    """REQ-REPORT-10041-CAUSAL: decode only authorized TRAIN metadata offsets."""
    import pyarrow as pa
    import pyarrow.parquet as pq

    path = tmp_path / "feedback.parquet"
    pq.write_table(
        pa.table(
            dict(
                metadata=[
                    json.dumps(dict(is_hallucinated=False)),
                    "UNOPENED_TEST_NOT_JSON",
                    json.dumps(dict(is_hallucinated=True)),
                    json.dumps(dict(is_hallucinated="invalid")),
                ]
            )
        ),
        path,
    )
    row = dict(item_id="lettucedetect-code-agent:train2:0", static_role="TRAIN180")
    receipt = m.ref(path)
    assert m.read_labels(receipt, [row], "TRAIN180") == {row["item_id"]: 0}
    other = dict(row, item_id="lettucedetect-code-agent:train2:2")
    assert m.read_labels(receipt, [other], "TRAIN180") == {other["item_id"]: 1}
    with pytest.raises(ValueError, match="nonbinary_source_label"):
        m.read_labels(receipt, [dict(row, item_id="lettucedetect-code-agent:train2:3")], "TRAIN180")
    with pytest.raises(ValueError, match="missing_source_label"):
        m.read_labels(
            receipt, [dict(row, item_id="lettucedetect-code-agent:train2:99")], "TRAIN180"
        )
    with pytest.raises(ValueError, match="label_hash_drift"):
        m.read_labels(dict(path=str(path), sha256="bad"), [row], "TRAIN180")
    for changed, role in [
        (dict(row, static_role="TEST180"), "TRAIN180"),
        (row, "TEST180"),
        (dict(row, item_id="lettucedetect-code-agent:test:0"), "TRAIN180"),
    ]:
        with pytest.raises(ValueError, match="forbidden_label_role"):
            m.read_labels(receipt, [changed], role)


@pytest.mark.parametrize(
    ("severity", "exit_code", "flags", "expected"),
    [
        (-1, 0, [], True),
        (0, 1, [dict(severity="info", kind="BIT_EXACT")], True),
        (1, 1, [dict(severity="warning", kind="TAUTOLOGY")], False),
        (2, 1, [dict(severity="critical", kind="TAUTOLOGY")], False),
        (-1, 73, [], False),
        (0, 1, [dict(severity="warning", kind="BAD")], False),
    ],
)
def test_unified_verifier_predicate(
    severity: int, exit_code: int, flags: list[dict[str, Any]], expected: bool, tmp_path: Path
) -> None:
    """REQ-REPORT-10041-GATES: clean/info pass and warning/critical fail closed."""
    path = tmp_path / "report.json"
    m.atomic_json(
        path,
        dict(
            reports=[
                dict(
                    loaded=True,
                    max_severity=severity,
                    warning_count=int(severity == 1),
                    critical_count=int(severity == 2),
                    flags=flags,
                )
            ]
        ),
    )
    receipt = dict(exit_code=exit_code, timed_out=False, stdout_reference=m.ref(path))
    assert m.verifier_check(receipt)["passed"] is expected
    receipt["timed_out"] = True
    assert not m.verifier_check(receipt)["passed"]


def test_artifact_identity_before_publication(
    work: dict[str, Any], recovery: dict[str, Any], tmp_path: Path
) -> None:
    """REQ-REPORT-10041-ARTIFACT: exact types and checksum precede publication."""
    refs = m.export(work, recovery, tmp_path / "seal")
    checks = [dict(name=n, passed=True) for n in m.REQUIRED]
    coverage = dict(percent_covered=100.0, excluded=0)
    value = m.build(
        work, recovery, refs, checks, coverage, dict(affects_gate=False), {}, "20261210", 0.0
    )
    out = tmp_path / "candidate.json"
    m.publish(out, value)
    saved = json.loads(out.read_bytes())
    assert saved["milestone"] == "2026.12.846"
    assert saved["task_id"] == "exp10041-codeagent-shifted-self-learning"
    assert type(saved["experiment_id"]) is int and saved["experiment_id"] == 10041
    assert type(saved["random_seed"]) is int and saved["random_seed"] == 10041
    assert saved["gate_policy"] == "current_milestone_only_v1"
    assert saved["reproducibility_checksum"].startswith("sha256:")
    assert len(saved["reproducibility_checksum"]) == 71
    assert saved["reproducibility_checksum"] == m.canonical_hash(
        {k: v for k, v in saved.items() if k != "reproducibility_checksum"}
    )
    assert saved["codeagent_online_predictions_ready_score"] == 1
    assert saved["stream_item_count"] == 180 and saved["stream_block_count"] == 6
    assert saved["test180_label_access_count"] == 0
    assert not m.ready([], coverage, recovery)
    assert not m.ready(checks, dict(percent_covered=99.9, excluded=0), recovery)
    assert not m.ready(checks, coverage, dict(passed=False))
    value["experiment_id"] = True
    with pytest.raises(ValueError, match="artifact_identity"):
        m.publish(tmp_path / "bad.json", value)


def test_qualification_and_health(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """REQ-REPORT-10041-GATES: zero exclusions and isolated historical health."""

    def command(name: str, argv: list[str], raw: Path, timeout: float) -> dict[str, Any]:
        path = tmp_path / (name + ".log")
        path.write_text("FAILED illustrative-health-failure\nERROR illustrative-error\n")
        (tmp_path / ".coverage").write_text("unit mock")
        return dict(
            name=name,
            argv=argv,
            passed=name != "repository_health",
            timed_out=name == "repository_health",
            wall_time_s=0.1,
            stdout_reference=m.ref(path),
            stderr_reference=m.ref(path),
        )

    class Cov:
        def __init__(self, **kwargs: Any) -> None:
            pass

        def load(self) -> None:
            pass

        def analysis2(self, path: str) -> tuple[str, list[int], list[int], list[int], str]:
            return path, [1, 2], [], [], ""

    monkeypatch.setattr(m, "command", command)
    monkeypatch.setattr(m, "Coverage", Cov)
    checks, cov = m.qualify(tmp_path)
    assert cov["percent_covered"] == 100.0 and cov["excluded"] == 0
    assert all(c["passed"] for c in checks)
    health = m.health_run(tmp_path)
    assert not health["affects_gate"] and health["failed"] and health["timeouts"]
    assert health["failure_details"]


def test_main_orchestration(
    work: dict[str, Any], recovery: dict[str, Any], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """SCENARIO-REPORT-10041-CLI: real artifact gates run before canonical replace."""
    with pytest.raises(SystemExit):
        m.main(["--date", "bad"])
    monkeypatch.setattr(m, "source", lambda root: work)
    monkeypatch.setattr(m, "prepare", lambda value: value)
    monkeypatch.setattr(m, "recover", lambda w, raw: recovery)
    monkeypatch.setattr(
        m,
        "qualify",
        lambda raw: (
            [
                dict(name=n, passed=True)
                for n in m.REQUIRED
                if n not in {"cold_replay", "verifier_check", "row_lint", "recovery"}
            ],
            dict(percent_covered=100.0, excluded=0),
        ),
    )
    monkeypatch.setattr(
        m,
        "health_run",
        lambda raw: dict(
            ran=[], passed=[], failed=[], timeouts=[], wall_time_s=0.0, affects_gate=False
        ),
    )
    output = tmp_path / "artifact.json"
    assert m.main(["--raw", str(tmp_path / "raw"), "--output", str(output)]) == 0
    saved = json.loads(output.read_bytes())
    assert saved["codeagent_online_predictions_ready_score"] == 1
    spans = list(saved["phase_timings_s"].values())
    assert set(saved["phase_timings_s"]) == {
        "launch",
        "input_load",
        "compute",
        "owned_gates",
        "cold_replay",
        "artifact_gates",
        "health_run",
        "publication",
    }
    assert all(
        a["end_s"] == b["start_s"]
        for a, b in zip(
            sorted(spans, key=lambda s: s["start_s"]), sorted(spans, key=lambda s: s["start_s"])[1:]
        )
    )
    assert saved["task_timestamps"]["started_at_utc"]
    assert saved["task_timestamps"]["ended_at_utc"]
    assert m.main(["--verify", saved["online_seal_reference"]["path"]]) == 0
    request = tmp_path / "work.json"
    m.atomic_json(request, work)
    assert m.main(["--worker", str(request), "--raw", str(tmp_path / "worker")]) == 0
    monkeypatch.setattr(m.sys, "argv", [m.CLI, "--verify", saved["online_seal_reference"]["path"]])
    with pytest.raises(SystemExit) as exited:
        runpy.run_path(str(m.ROOT / m.CLI), run_name="__main__")
    assert exited.value.code == 0


def test_slice_and_ecrc_mechanics(work: dict[str, Any], recovery: dict[str, Any]) -> None:
    """REQ-REPORT-10041-SHADOWS: independent arithmetic checks on real traces."""
    shadow = m.shadows(work, recovery["state"])
    summary = shadow["slice_martingale_shadow_summary"]
    wealth = 1.0
    for step in summary["trace"]:
        score = step["observed_score"]
        factor = 65 * score / (score + sum(step["reference_scores"]))
        assert step["e_value"] == pytest.approx(factor)
        wealth *= factor
        assert step["wealth_after_release"] == pytest.approx(wealth)
        assert step["prior_support"] == 30 * step["block"]
    assert len(summary["trace"]) == 180
    ecrc = shadow["ecrc_shadow_summary"]
    assert len(ecrc["trace"]) == 6
    assert all(0 <= cell["kelly_bet_before"] <= 0.5 for b in ecrc["trace"] for cell in b["cells"])
    assert all(b["prior_support"] == b["block"] * 30 for b in ecrc["trace"])


def test_arm_feature_matching_and_gate_failures(
    work: dict[str, Any], recovery: dict[str, Any]
) -> None:
    """REQ-REPORT-10041-ARMS / GATES: source layouts and missing gates fail closed."""
    state = m.initial(work)
    for source in ("readme", "acl"):
        cl = state["kan_cl"][source]
        assert cl["updates"] == 0
        combined = f"adaptive_combined_rich_from_{source}"
        assert len(work["designs"][m.design_kind(combined)][0]) == (30)
        scale = f"adaptive_kan_tsl_1d_legacy_from_{source}"
        assert len(state["heads"][scale]) == 11
    checks = [dict(name=n, passed=True) for n in m.REQUIRED]
    cov = dict(percent_covered=100.0, excluded=0)
    assert m.ready(checks, cov, recovery) == 1
    assert m.ready([], cov, recovery) == 0
    assert m.ready(checks, dict(percent_covered=99, excluded=0), recovery) == 0
    assert m.ready(checks, dict(percent_covered=100.0, excluded=1), recovery) == 0


def test_wealth_and_care_arithmetic(work: dict[str, Any], recovery: dict[str, Any]) -> None:
    """REQ-REPORT-10041-SHADOWS: predictable spending and safety bounds have real traces."""
    shadow = m.shadows(work, recovery["state"])
    egai = shadow["e_gai_shadow_summary"]["trace"]
    wealth, omega, discoveries = 0.05, 1 / 6, 0
    for step in egai:
        assert step["wealth_before"] == pytest.approx(wealth)
        alpha = omega * wealth * (discoveries + 1)
        assert step["alpha_before"] == pytest.approx(alpha)
        rejected = step["block_e_value_after_release"] >= 1 / alpha
        assert step["rejected_after_release"] == rejected
        wealth -= alpha / (discoveries + 1)
        discoveries += rejected
        omega += (1 / 6) * (
            0.5 ** (step["block"] + 1 - discoveries) * (not rejected) - 0.5**discoveries * rejected
        )
        assert step["wealth_after_release"] == pytest.approx(wealth)
        assert step["discoveries_after_release"] == discoveries
        assert step["omega_after_release"] == pytest.approx(omega)
    care = shadow["care_dual_bound_shadow_summary"]["trace"]
    for step in care:
        assert step["prior_support"] == step["block"] * 30
        assert 0 <= step["hallucination_bound_before"] <= 1
        assert 0 <= step["omission_proxy_bound_before"] <= 1
        assert step["safe_before"] == (
            step["hallucination_bound_before"] <= 0.1 and step["omission_proxy_bound_before"] <= 0.1
        )


def test_future_outcomes_do_not_change_earlier_predictions(work: dict[str, Any]) -> None:
    """REQ-REPORT-10041-CAUSAL: forbidden feedback cannot enter the outcome-free predictor."""
    state = m.initial(work)
    before = m.predict(work, state, work["blocks"][0], "STREAM180", 0)
    state["outcomes"]["future"] = 1
    assert m.predict(work, state, work["blocks"][0], "STREAM180", 0) == before
    with pytest.raises(ValueError, match="unreleased_training_label"):
        m.update(work, state, {work["rows"][i]["item_id"]: 0 for i in work["blocks"][0]})
