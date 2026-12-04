"""REQ-VICTRIS-9749: independent arithmetic and local qualification fixtures."""

from copy import deepcopy
import json
import math
from pathlib import Path
import runpy
import sys
from typing import Any

import pytest

from carnot.reporting import victris_v25_runner_9749 as r
from carnot.victris import counterfactual_nonmono_bandit_conformal as m


def test_ipw_recursion_and_boundaries() -> None:
    """SCENARIO-VICTRIS-9749-IPW: unselected actions still receive target drift."""
    g = m.CounterfactualIPWOnlineConformalGuard(2, alpha=0.1, gamma=0.02, clip_floor=0.1)
    issued = g.issue([0.8, 0.2])
    assert issued["ipw_thresholds"] == [1.0, 1.0]
    with pytest.raises(ValueError):
        g.issue([0.8, 0.2])
    update = g.observe(1, 0.9)
    assert update["signals"] == [0.0, 0.0]
    g.ipw_indices = [1.1, 1.1]
    g.naive_indices = [-0.1, -0.1]
    issued = g.issue([0.95, 0.05])
    assert issued["ipw_thresholds"] == [-1.0, -1.0]
    assert issued["naive_thresholds"] == [1.0, 1.0]
    update = g.observe(1, 0.5)
    assert update["signals"] == [0.0, 10.0]
    assert update["clipping_active"]
    assert g.ipw_indices == pytest.approx([1.102, 0.902])
    assert g.naive_indices == pytest.approx([-0.1, -0.098])
    assert g.scores == [[], [0.9, 0.5]]
    g.ipw_indices = [0.5, 0.5]
    g.naive_indices = [0.5, 0.5]
    assert g.issue([0.5, 0.5])["ipw_thresholds"][1] == 0.5
    g.observe(0, 0.2)
    with pytest.raises(ValueError):
        g.observe(0, 0.2)
    for args in [(0,), (2, 0.0), (2, 1.0), (2, 0.1, 0.0), (2, 0.1, 0.1, 0.0)]:
        with pytest.raises(ValueError):
            m.CounterfactualIPWOnlineConformalGuard(*args)
    for p in [[], [0.0, 1.0], [0.2, 0.2], [math.nan, 0.2]]:
        with pytest.raises(ValueError):
            g.issue(p)
    g.issue([0.5, 0.5])
    before = deepcopy(g.__dict__)
    for action, score in [(2, 0.3), (-1, 0.3), (True, 0.3), (0, math.nan)]:
        with pytest.raises(ValueError):
            g.observe(action, score)
        assert g.__dict__ == before
    g.observe(0, 0.4)


def test_nonmonotonic_grid_correction() -> None:
    """SCENARIO-VICTRIS-9749-NONMONO: disconnected safe points require enumeration."""
    grid = [(0.0, 0.0), (0.0, 1.0), (1.0, 0.0), (1.0, 1.0)]
    c = m.NonMonotonicConformalRiskController(grid, alpha=0.3)
    losses = [[0.8, 0.05, 0.9, 0.02]] * 400
    result = c.certify(losses)
    beta = result["beta"]
    s = result["lambert_lower_magnitude"]
    assert s > 1 and s - math.log(s) == pytest.approx(math.log(4 * 400 * 16))
    assert beta == pytest.approx((math.sqrt(s) + 1 / math.sqrt(s)) / 40)
    assert result["selected_index"] == 1
    assert [row["eligible"] for row in result["grid_rows"]] == [False, True, False, True]
    assert result == c.certify(list(reversed(losses)))
    assert c.certify([[1.0] * 4] * 400)["selected_index"] is None
    for bad in [[], [[0.0]], [[0.0, 0.0, 0.0, math.inf]], [[-0.1] * 4]]:
        with pytest.raises(ValueError):
            c.certify(bad)
    for bad in [[], [(0.0,)], [(0.0, 0.0), (0.0, 0.0)], [(math.nan, 0.0)]]:
        with pytest.raises(ValueError):
            m.NonMonotonicConformalRiskController(bad)


def test_conformal_bandit_order_statistic_and_causal_selection() -> None:
    """SCENARIO-VICTRIS-9749-BANDITS: use heldout residuals, never current rewards."""
    assert m.conformal_radius([], 0.1) == 1.0
    assert m.conformal_radius([0.1, 0.2], 0.1) == 1.0
    assert m.conformal_radius([i / 100 for i in range(19)], 0.1) == 0.17
    residuals = [i / 100 for i in range(20)]
    covered_ranks = sum(
        score <= m.conformal_radius(residuals[:i] + residuals[i + 1 :], 0.05)
        for i, score in enumerate(residuals)
    )
    assert covered_ranks == 19
    g = m.ConformalBanditArmSelector([0.5, 0.51], [[0.02] * 99] * 2, seed=4)
    assert g.intervals() == pytest.approx([(0.48, 0.52), (0.49, 0.53)])
    with pytest.raises(ValueError):
        g.observe(0.5)
    for index in [0, 1, 0, 1]:
        row = g.issue()
        assert row["arm"] == index
        assert row["indices"] == pytest.approx([0.5, 0.51])
        with pytest.raises(ValueError):
            g.issue()
        g.observe(0.5)
    assert g.issue()["arm"] == 1
    with pytest.raises(ValueError):
        g.observe(math.nan)
    g.observe(0.51)
    assert g.counts == [2, 3]
    g.exploration = 1.0
    assert g.issue()["arm"] == 0
    g.observe(0.5)
    for args in [([], []), ([0.5], [[0.1]]), ([0.5, 0.5], [[]]), ([2.0, 0.5], [[], []])]:
        with pytest.raises(ValueError):
            m.ConformalBanditArmSelector(*args)
    for value in [0.0, 1.0, math.nan]:
        with pytest.raises(ValueError):
            m.conformal_radius([0.1], value)


def validation_fixture(tmp_path: Path) -> dict[str, Any]:
    """Local logs test gate reduction without importing historical ready scores."""
    r.write_json(
        tmp_path / "coverage.json",
        dict(
            files={
                p: dict(executed_lines=[1], missing_lines=[], excluded_lines=[]) for p in r.OWNED
            }
        ),
    )
    checks = []
    for name in r.CHECK_NAMES:
        log = tmp_path / (name + ".log")
        log.write_text("fixture receipt")
        checks.append(dict(name=name, exit_code=0, timed_out=False, log=r.reference(log)))
    return dict(checks=checks, coverage=r.coverage_summary(tmp_path))


def test_controls_benchmark_and_lineage(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """REQ-VICTRIS-9749-QUALIFY: retain all authenticated generations verbatim."""
    controls = m.controls()
    assert controls == m.controls()
    assert all(row["passed"] for key in r.TABLES for row in controls[key])
    assert controls["counterfactual_ipw_rows"][0]["naive_logged_miscoverage"] != pytest.approx(
        controls["counterfactual_ipw_rows"][0]["ipw_miscoverage_estimate"]
    )
    prior = r.authenticate(r.ROOT)
    bench = m.benchmark()
    assert len(bench["utilities"]) == 24
    assert all(math.isfinite(t) for t in bench["ticks_ms"])
    elo = r.conformal_elo(prior, bench["utilities"])
    assert len(elo) == 25 and elo[:24] == prior["conformal_elo_rows"]
    assert elo[-1]["version_id"] == "v25_exp9749"
    assert elo[-1]["games_played"] == 24 * 24
    with pytest.raises(ValueError):
        r.authenticate(tmp_path)


def test_coverage_and_gate_isolation(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """SCENARIO-VICTRIS-9749-QUALIFY: absent or forged evidence fails closed."""
    assert not r.coverage_summary(tmp_path)["complete"]
    valid = validation_fixture(tmp_path)
    work = r.measure()
    assert not work["direct_importers"]
    assert r.build(work, valid)["victris_v25_ready_score"] == 1
    assert (
        r.build(work, dict(checks=[], coverage=valid["coverage"]))["victris_v25_ready_score"] == 0
    )
    work["health_run"] = dict(
        ran=["old"],
        failed=["old"],
        timeouts=["old"],
        passed=[],
        wall_time_s=180,
        affects_gate=False,
    )
    work["tick_latency_measurements"]["mean_tick_ms"] = 99
    assert r.build(work, valid)["victris_v25_ready_score"] == 1
    for key, value in [("within_1000ms_budget", False), ("direct_importers", ["old.py"])]:
        altered = deepcopy(work)
        altered[key] = value
        assert r.build(altered, valid)["victris_v25_ready_score"] == 0
    altered = deepcopy(work)
    altered["source_hashes"][0]["sha256"] = "tampered"
    assert r.build(altered, valid)["victris_v25_ready_score"] == 0
    altered = deepcopy(work)
    altered["deterministic_work"]["conformal_elo_rows"][0]["version_id"] = "tampered"
    assert r.build(altered, valid)["victris_v25_ready_score"] == 0
    for field in ["missing_lines", "excluded_lines"]:
        files = {p: dict(executed_lines=[1], missing_lines=[], excluded_lines=[]) for p in r.OWNED}
        files[r.OWNED[0]][field] = [2]
        r.write_json(tmp_path / "coverage.json", dict(files=files))
        assert not r.coverage_summary(tmp_path)["complete"]
    r.write_json(tmp_path / "coverage.json", dict(files={}))
    assert not r.coverage_summary(tmp_path)["complete"]
    valid = validation_fixture(tmp_path)
    artifact = r.build(work, valid)
    path = tmp_path / "artifact.json"
    r.write_json(path, work)
    assert r.replay(path)
    tampered = deepcopy(work)
    tampered["reproducibility_checksum"] = "tampered"
    r.write_json(path, tampered)
    with pytest.raises(ValueError):
        r.replay(path)
    r.write_json(path, artifact)
    assert r.replay(path)
    artifact["victris_v25_ready_score"] = 0
    r.write_json(path, artifact)
    with pytest.raises(ValueError):
        r.replay(path)
    monkeypatch.setattr(r, "ROOT", tmp_path)
    (tmp_path / "tests/python").mkdir(parents=True)
    (tmp_path / "tests/python/test_old.py").write_text(
        "import counterfactual_nonmono_bandit_conformal"
    )
    assert r.direct_importers() == ["tests/python/test_old.py"]


def test_commands_health_and_terminal(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """REQ-VICTRIS-9749-QUALIFY: all checks run before bounded repository health."""
    seen = []

    def fake(command: list[str], name: str, raw: Path, **kwargs: Any) -> dict[str, Any]:
        seen.append((command, name, kwargs))
        return dict(name=name, exit_code=0, timed_out=False, failed_nodes=[], duration_s=0)

    monkeypatch.setattr(r, "run", fake)
    qualified = r.qualify(tmp_path)
    assert {v["name"] for v in qualified["checks"]} == set(r.CHECK_NAMES)
    health = r.health_run(tmp_path)
    assert health["passed"] == ["repository_python_health"]
    assert seen[-1][2]["timeout"] == 180
    assert seen[-1][0][1:3] == ["tests/python", "-q"]
    assert not health["affects_gate"]
    assert r.terminal(tmp_path / "candidate.json", tmp_path)
    monkeypatch.setattr(
        r,
        "run",
        lambda *a, **kw: dict(
            name=a[1], exit_code=-9, timed_out=True, failed_nodes=["old::failed"], duration_s=180
        ),
    )
    health = r.health_run(tmp_path)
    assert health["failed"][0]["failed_nodes"] == ["old::failed"]
    assert health["timeouts"] == ["repository_python_health"]
    assert not r.terminal(tmp_path / "candidate.json", tmp_path)


def test_cli_publication_and_failures(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """REQ-VICTRIS-9749-QUALIFY: real entrypoint and every publication refusal."""
    work = r.measure()
    monkeypatch.setattr(r, "measure", lambda: deepcopy(work))
    validation = validation_fixture(tmp_path)
    monkeypatch.setattr(r, "qualify", lambda raw: validation)
    monkeypatch.setattr(
        r,
        "health_run",
        lambda raw: dict(
            ran=[], passed=[], failed=[], timeouts=[], wall_time_s=0.0, affects_gate=False
        ),
    )

    def terminal_fixture(candidate: Path, raw: Path) -> bool:
        r.write_json(raw / "terminal_receipts.json", [])
        return True

    monkeypatch.setattr(r, "terminal", terminal_fixture)
    path = tmp_path / "output.json"
    assert r.main(["--output", str(path)]) == 0
    artifact = json.loads(path.read_text())
    assert artifact["gate_policy"] == "current_milestone_only_v1"
    assert artifact["verdict_class"] == "null"
    assert artifact["heldout_matches_played"] == 0
    assert list(artifact["phase_timings_s"].values()) == sorted(
        artifact["phase_timings_s"].values()
    )
    assert path.stat().st_size < 10_000_000
    assert r.main(["--replay", str(path)]) == 0
    assert r.main(["--date", "wrong"]) == 1
    monkeypatch.setattr(r, "terminal", lambda *args: False)
    assert r.main(["--output", str(path)]) == 1
    validation["checks"] = []
    assert r.main(["--output", str(path)]) == 1
    validation.update(validation_fixture(tmp_path))
    original_build = r.build

    def oversized(work: dict[str, Any], validation: dict[str, Any]) -> dict[str, Any]:
        candidate = original_build(work, validation)
        candidate["oversized_probe"] = "x" * 10_000_000
        return candidate

    monkeypatch.setattr(r, "build", oversized)
    assert r.main(["--output", str(path)]) == 1
    monkeypatch.setattr(sys, "argv", [r.CLI, "--date", "wrong"])
    with pytest.raises(SystemExit) as error:
        runpy.run_path(str(r.ROOT / r.CLI), run_name="__main__")
    assert error.value.code == 1
    path = tmp_path / r.PRIOR_PATH
    r.write_json(path, {})
    monkeypatch.setattr(r, "PRIOR_SHA", r.file_hash(path))
    with pytest.raises(ValueError):
        r.authenticate(tmp_path)
