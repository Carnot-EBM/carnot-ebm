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
    assert reg["max_tick_ms"] < 5.0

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
    assert ev["retained_latency_ms"] < ev["full_latency_ms"] < 5.0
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
