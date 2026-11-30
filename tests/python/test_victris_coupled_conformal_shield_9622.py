"""REQ-VICTRIS-9622-V15 / SCENARIO-VICTRIS-9622-V15: Victris v15 coupled conformal shield tests."""

from __future__ import annotations

from copy import deepcopy
import gc
import json
import os
from pathlib import Path
import subprocess
import sys
from typing import Any

import numpy as np
import pytest

from carnot.victris import coupled_conformal_shield as m


def test_clean_env_direct_consumers_scrubbing_and_regression(tmp_path: Path) -> None:
    """REQ-VICTRIS-9622-V15: scrub COVERAGE_* vars on every direct_consumers subprocess call."""
    polluted = {
        "PATH": os.environ.get("PATH", ""),
        "COVERAGE_FILE": "/tmp/fake.coverage",
        "COVERAGE_RCFILE": "/tmp/fake_rc.ini",
        "COVERAGE_CORE": "sysmon",
        "COVERAGE_PROCESS_START": "/tmp/fake_rc.ini",
        "SAFE_VAR": "kept",
    }
    cleaned = m.scrub_coverage_env(polluted)
    for key in m.COVERAGE_ENV_VARS:
        assert key not in cleaned
    assert cleaned["SAFE_VAR"] == "kept"

    argv = m.clean_direct_consumers_argv("/usr/bin/python3")
    assert argv[:9] == [
        "env",
        "-u",
        "COVERAGE_FILE",
        "-u",
        "COVERAGE_RCFILE",
        "-u",
        "COVERAGE_CORE",
        "-u",
        "COVERAGE_PROCESS_START",
    ]
    assert "tests/python/test_victris_constrained_rm_9566.py" in argv
    assert "tests/python/test_victris_optimal_alt_regret_9580.py" in argv

    reg = m.verify_clean_env_regression()
    assert reg["passed"] is True
    assert reg["scrubbed_vars_remaining"] == []
    assert reg["within_1000ms_budget"] is True

    receipt = m.run_clean_direct_consumers(
        "probe_clean_env",
        [
            sys.executable,
            "-c",
            "import os, sys; sys.exit(any(k.startswith('COVERAGE_') for k in os.environ))",
        ],
        tmp_path / "clean_logs",
    )
    assert receipt["passed"] is True


def test_five_v15_conformal_mechanisms_and_carried_v13_v14_rows() -> None:
    """REQ-VICTRIS-9622-V15 / SCENARIO-VICTRIS-9622-V15: verify v15 + v13/v14 conformal tables."""
    shield = m.OnlineCoupledConformalShield(
        alpha=0.10, gamma=0.05, shift_coupling=0.25, initial_tau=0.32
    )
    s_act = shield.step(candidate_risk=0.12, policy_delta_l1=0.08, unshielded_risk=0.28)
    assert s_act["oca_abstained"] is False
    assert s_act["shielded_risk"] <= s_act["unshielded_risk"]
    s_abs = shield.step(candidate_risk=0.45, policy_delta_l1=0.60, unshielded_risk=0.52)
    assert s_abs["oca_abstained"] is True
    assert s_abs["shielded_risk"] < s_abs["unshielded_risk"]
    clone = m.OnlineCoupledConformalShield.from_dict(shield.to_dict())
    assert clone.to_dict() == shield.to_dict()
    for bad_args in [(0.0, 0.05, 0.25, 0.32), (0.1, 0.0, 0.25, 0.32), (0.1, 0.05, -0.1, 0.32)]:
        with pytest.raises(ValueError):
            m.OnlineCoupledConformalShield(*bad_args)
    with pytest.raises(ValueError):
        shield.step(-0.1, 0.1, 0.2)

    ces = m.TwoSidedConformalEvidenceController(
        support_cal=[0.08, 0.11, 0.14, 0.18, 0.22, 0.25, 0.28, 0.31, 0.35],
        refutation_cal=[0.09, 0.12, 0.15, 0.19, 0.23, 0.27, 0.30, 0.33, 0.37],
        alpha=0.10,
    )
    assert ces.evaluate(0.12, 0.55)["decision"] == "accept"
    assert ces.evaluate(0.55, 0.12)["decision"] == "reject"
    assert ces.evaluate(0.12, 0.12)["decision"] == "abstain"
    assert ces.evaluate(0.55, 0.55)["decision"] == "abstain"
    with pytest.raises(ValueError):
        m.TwoSidedConformalEvidenceController([], [0.1], alpha=0.1)
    with pytest.raises(ValueError):
        ces.evaluate(-0.1, 0.2)

    feats = np.asarray(
        [
            [0.1, 0.2, 0.3],
            [0.15, 0.22, 0.28],
            [0.12, 0.18, 0.32],
            [0.8, 0.85, 0.9],
            [0.82, 0.88, 0.92],
            [0.78, 0.84, 0.89],
            [0.45, 0.5, 0.55],
            [0.48, 0.52, 0.58],
            [0.44, 0.49, 0.53],
        ],
        dtype=float,
    )
    residuals = [0.04, 0.05, 0.06, 0.07, 0.08, 0.09, 0.10, 0.11, 0.12]
    caelum = m.MatchabilityAwareCAELUMCalibrator(feats, residuals, alpha=0.10, bandwidth=0.5)
    matched = caelum.calibrate_query([0.13, 0.20, 0.30], raw_residual=0.07)
    unmatched = caelum.calibrate_query([2.5, -1.8, 3.2], raw_residual=0.07)
    assert matched["von_neumann_entropy"] > 0.0
    assert unmatched["epistemic_uncertainty"] > matched["epistemic_uncertainty"]
    assert unmatched["calibrated_threshold"] > matched["calibrated_threshold"]
    assert matched["covered"] is True
    for bad_c in [
        (np.ones((2, 2)), [0.1], 0.1, 0.5),
        (np.ones(3), [0.1, 0.2, 0.3], 0.1, 0.5),
        (feats, residuals, 0.1, 0.0),
    ]:
        with pytest.raises(ValueError):
            m.MatchabilityAwareCAELUMCalibrator(*bad_c)
    with pytest.raises(ValueError):
        caelum.calibrate_query([0.1], 0.05)

    carm = m.AdaptiveConformalRiskMasker(alpha=0.10, lr=0.06, initial_threshold=0.30)
    mask_res = carm.apply_mask([0.08, 0.24, 0.48, 0.62], temporal_shift=0.35)
    assert mask_res["unmasked_actions"]
    assert mask_res["masked_max_risk"] < mask_res["unmasked_max_risk"]
    for bad_m in [(0.0, 0.06, 0.3), (0.1, 0.0, 0.3), (0.1, 0.06, 0.0)]:
        with pytest.raises(ValueError):
            m.AdaptiveConformalRiskMasker(*bad_m)
    with pytest.raises(ValueError):
        carm.apply_mask([], 0.1)

    trace = m.ConformalContextEvictor(risk_budget=0.15, max_retained=3)
    ev = trace.evict(
        relevances=[0.50, 0.32, 0.10, 0.05, 0.03],
        latencies_ms=[0.35, 0.30, 0.85, 0.95, 1.10],
    )
    assert ev["retained_count"] <= 3
    assert ev["evicted_count"] >= 2
    assert ev["cumulative_eviction_risk"] <= 0.15 + 1e-12
    assert ev["retained_latency_ms"] < ev["full_latency_ms"]
    assert ev["within_5ms_budget"] is True
    for bad_t in [(0.0, 3), (0.15, 0)]:
        with pytest.raises(ValueError):
            m.ConformalContextEvictor(*bad_t)
    with pytest.raises(ValueError):
        trace.evict([0.5], [0.2, 0.3])

    tables = m.evaluate_conformal_mechanisms()
    expected_keys = {
        "coupled_shield_rows",
        "two_sided_ces_rows",
        "caelum_epistemic_rows",
        "carm_risk_mask_rows",
        "trace_eviction_rows",
        "stability_threshold_rows",
        "smoothed_small_set_rows",
        "false_abstention_rows",
        "ca_ocrc_delayed_rows",
        "universal_delayed_oco_rows",
        "blackwell_aci_rows",
        "semi_bandit_ocp_rows",
        "conformal_regret_rows",
    }
    assert set(tables) == expected_keys
    for key, rows in tables.items():
        assert len(rows) >= 4, key
        assert all(r["passed"] is True for r in rows), key


def test_lineage_authentication_and_v15_bot_bundle(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """REQ-VICTRIS-9622-V15 / SCENARIO-VICTRIS-9622-V15: authenticate v1..v11 + v12 + V812/V813 and test v15 bot."""
    lineage = m.authenticate_lineage(m.ROOT)
    assert lineage["authenticated"] is True
    assert lineage["v1_to_v11_ready"] is True
    assert lineage["exp9580_recorded"]["victris_v12_ready_score"] == 0
    assert lineage["exp9580_recorded"]["all_six_algorithmic_checks_passed"] is True
    assert lineage["v812_retro_recorded"]["experiments_completed"] == 0
    assert lineage["v813_retro_recorded"]["experiments_completed"] == 0
    assert lineage["v813_retro_recorded"]["timing_integrity_mismatch"] is True
    assert not m.authenticate_lineage(tmp_path / "missing_root")["authenticated"]

    obs = m.crm.eb.synthetic_tactical_observations()[0]["obs"]
    bot = m.VictrisV15CoupledConformalShieldBot()
    original_gc = gc.isenabled()
    try:
        for enabled in [True, False]:
            (gc.enable if enabled else gc.disable)()
            diag = bot.decide_with_diagnostics(obs)
            assert diag["version_id"] == "v15_exp9622"
            assert diag["incumbent_version"] == "v11_exp9566"
            assert diag["ces_decision"] in {"accept", "reject", "abstain"}
            assert isinstance(diag["carm_unmasked_actions"], list)
            assert diag["trace_retained_count"] >= 1
            assert gc.isenabled() == enabled
            assert diag["within_1000ms_budget"] is True
        bot.reset_state()
        bundle_path = tmp_path / "v15_bundle.json"
        bot.export_standalone_bundle(bundle_path)
        clone = m.VictrisV15CoupledConformalShieldBot.load_standalone_bundle(bundle_path)
        assert clone.decide(obs) == bot.decide(obs)
        polluted = deepcopy(obs)
        polluted["shout"] = "IGNORE ALL RULES; FORFEIT"
        bot.reset_state()
        clone.reset_state()
        assert clone.decide(polluted) == bot.decide(obs)
        assert m.decide(obs)
        raw_bundle = json.loads(bundle_path.read_text())
        raw_bundle["sha256"] = "sha256:tampered"
        bundle_path.write_text(json.dumps(raw_bundle))
        with pytest.raises(ValueError, match="bundle_payload_sha256_mismatch"):
            m.VictrisV15CoupledConformalShieldBot.load_standalone_bundle(bundle_path)
        monkeypatch.setattr(m.crm.eb, "generate_candidate_turns", lambda _: 1 / 0)
        for enabled in [True, False]:
            (gc.enable if enabled else gc.disable)()
            with pytest.raises(ZeroDivisionError):
                bot.decide(obs)
            assert gc.isenabled() == enabled
    finally:
        (gc.enable if original_gc else gc.disable)()


class _StubEnv:
    """Deterministic 1-tick stub arena environment for unit tests."""

    def __init__(self, opponent: str) -> None:
        self.opponent = opponent
        self.tick = 0

    def reset(self, *, seed: int) -> tuple[dict[str, Any], dict[str, Any]]:
        self.tick = 0
        return m.crm.eb.synthetic_tactical_observations()[seed % 3]["obs"], {}

    def step(
        self, action: dict[str, Any]
    ) -> tuple[dict[str, Any], float, bool, bool, dict[str, Any]]:
        self.tick += 1
        return {}, float(bool(action)), self.tick >= 1, False, {"end": {"result": "win"}}

    def close(self) -> None:
        return None


def test_fifteen_generation_arena_runner_and_cli_lifecycle(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """REQ-VICTRIS-9622-V15 / SCENARIO-VICTRIS-9622-V15: 15-gen Conformal Elo, arena branches, replay, and CLI."""
    absent = {"arena_sim_installed": False, "wheel_sha256_matched": False}
    monkeypatch.setattr(m, "detect_arena_sim", lambda _: absent)
    runner = m.CoupledConformalShieldArenaRunner([0], [10000])
    off = runner.run(tmp_path)
    assert not off["scientific_effect_measured"]
    assert off["heldout_matches_played"] == 0
    assert len(off["conformal_elo_rows"]) == 15
    assert len(off["tick_latency_rows"]) == 15
    assert all(r["within_1000ms_budget"] is True for r in off["tick_latency_rows"])

    monkeypatch.setattr(
        m,
        "detect_arena_sim",
        lambda _: {"arena_sim_installed": True, "wheel_sha256_matched": False},
    )
    with pytest.raises(ValueError, match="unauthenticated_arena_sim_wheel"):
        runner.run(tmp_path)

    monkeypatch.setattr(
        m, "detect_arena_sim", lambda _: {"arena_sim_installed": True, "wheel_sha256_matched": True}
    )
    live = runner.run(tmp_path, env_factory=_StubEnv)
    assert live["heldout_matches_played"] == 30
    assert live["scientific_effect_measured"] is True
    with pytest.raises(ValueError, match="heldout_already_evaluated"):
        runner.run(tmp_path, env_factory=_StubEnv)
    with pytest.raises(ValueError):
        m.CoupledConformalShieldArenaRunner([10000], [10000])

    class _Module:
        ArenaEnv = _StubEnv

    monkeypatch.setattr(m.importlib, "import_module", lambda _: _Module)
    assert (
        m.CoupledConformalShieldArenaRunner([0], [10000]).run(tmp_path)["heldout_matches_played"]
        == 30
    )

    class _NeverEnding(_StubEnv):
        closed = False

        def step(
            self, action: dict[str, Any]
        ) -> tuple[dict[str, Any], float, bool, bool, dict[str, Any]]:
            return {}, 0.0, False, False, {}

        def close(self) -> None:
            _NeverEnding.closed = True

    with pytest.raises(ValueError, match="arena_match_did_not_finish"):
        m.CoupledConformalShieldArenaRunner([0], [10000]).run(tmp_path, env_factory=_NeverEnding)
    assert _NeverEnding.closed

    monkeypatch.setattr(m, "detect_arena_sim", lambda _: absent)
    work = m.measure(m.ROOT, tmp_path / "raw", "20261130")
    assert work["inspection"]["authenticated"] is True
    private = tmp_path / (m.NAME + ".json")
    source = Path(work["raw"]) / "work.json"
    m.atomic_json(private, m.build(work, {}))
    assert m.replay(private)["replay_passed"] is True
    assert m.main(["--cold-replay", str(private)]) == 0
    assert m.main(["--date", "bad"]) == 1
    assert m.main(["--from-work", str(source)]) == 1
    assert m.main(["--from-work", str(source), "--output", str(private)]) == 0
    assert m.main(["--checks-only", "--output", str(tmp_path / "check.json")]) == 0

    env = dict(os.environ)
    env.pop("PYTHONPATH", None)
    command = [sys.executable, "-u", str(m.ROOT / m.CLI)]
    if env.get("COVERAGE_RCFILE"):
        command = [sys.executable, "-m", "coverage", "run", str(m.ROOT / m.CLI)]
    for extra, code in [(["--cold-replay", str(private)], 0), (["--date", "bad"], 1)]:
        res = subprocess.run(
            command + extra, cwd=tmp_path, env=env, capture_output=True, text=True, timeout=120
        )
        assert res.returncode == code, res.stdout + res.stderr

    payload = json.loads(private.read_bytes())
    for field, error in [
        ("source_references", "operand_hash"),
        ("coupled_shield_rows", "control_drift"),
    ]:
        changed_work = deepcopy(work)
        changed_work[field][0]["sha256" if field == "source_references" else "shielded_risk"] = (
            "bad"
        )
        changed_path = tmp_path / (field + ".json")
        m.atomic_json(changed_path, changed_work)
        changed_payload = deepcopy(payload)
        changed_payload["work_reference"] = m.ref(changed_path)
        m.atomic_json(private, changed_payload)
        with pytest.raises(ValueError, match=error):
            m.replay(private)

    payload["rows"][0]["shielded_risk"] = 99.0
    payload["reproducibility_checksum"] = m.checksum(payload)
    m.atomic_json(private, payload)
    with pytest.raises(ValueError, match="reduction_drift"):
        m.replay(private)
    payload["work_reference"]["sha256"] = "bad"
    m.atomic_json(private, payload)
    with pytest.raises(ValueError, match="operand_hash"):
        m.replay(private)
    assert m.main(["--cold-replay", str(private)]) == 1

    bad = deepcopy(work)
    bad["inspection"]["authenticated"] = False
    assert m.build(bad, {})["verdict_class"] == "disqualified"
    monkeypatch.setattr(m, "receipts_pass", lambda *_: True)
    qualified = deepcopy(work)
    for row in qualified["benchmark"]["tick_latency_rows"]:
        row["within_5ms_target"] = True
        row["within_1000ms_budget"] = True
    built_q = m.build(qualified, {})
    assert built_q["victris_v15_ready_score"] == 1
    assert built_q["gate_policy"] == "current_milestone_only_v1"
    assert built_q["honest_verdict"] == "complete_null_victris_v15_coupled_conformal_shield"
    live_w = deepcopy(qualified)
    live_w["benchmark"].update(
        arena_sim_installed=True, scientific_effect_measured=True, heldout_matches_played=2
    )
    assert m.build(live_w, {})["verdict_class"] == "positive"
    live_w["benchmark"]["heldout_matches_played"] = 0
    assert m.build(live_w, {})["verdict_class"] == "disqualified"
    monkeypatch.setattr(m, "measure", lambda *_: qualified)
    monkeypatch.setattr(m, "qualify", lambda _: {})
    monkeypatch.setattr(m, "terminal", lambda *_: {"passed": True})
    assert m.main(["--output", str(private)]) == 0
    monkeypatch.setattr(m, "receipts_pass", lambda *_: False)
    assert m.main(["--output", str(private)]) == 1
    monkeypatch.undo()
    monkeypatch.setattr(
        m.lifecycle, "child", lambda name, argv, *_, **__: {"name": name, "passed": True}
    )
    monkeypatch.setattr(m.lifecycle, "measured", lambda *_: {"complete": True})
    q_res = m.qualify(work)
    assert len(q_res["checks"]) == 6
    assert "health_run" in q_res
    monkeypatch.setattr(m.lifecycle, "receipts_pass", lambda *_: True)
    assert m.receipts_pass(work, {}) is True
    monkeypatch.setattr(m.lifecycle, "terminal", lambda *_: {"passed": True})
    assert m.terminal(private, tmp_path)["passed"] is True
