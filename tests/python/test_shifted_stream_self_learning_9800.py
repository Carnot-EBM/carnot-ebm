"""REQ-REPORT-9800: blind shifted learning, recovery and current-code gates."""

from copy import deepcopy
import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from carnot.reporting import shifted_stream_self_learning_9800 as m


@pytest.fixture(scope="module")
def work() -> dict[str, Any]:
    """Use authenticated public evidence so tests exercise the actual stream."""
    return m.prepare(m.source(m.ROOT))


def test_authority_and_isolation(work: dict[str, Any]) -> None:
    """SCENARIO-REPORT-9800-AUTH: pin public features and local helper ownership."""
    assert len(work["rows"]) == 900
    assert [len(b) for b in work["blocks"]] == [30] * 15
    assert m.validate(work["rows"], work["blocks"]) is None
    for name in ("validate", "read_labels", "typed", "prepare"):
        assert getattr(m, name).__module__ == m.__name__
    assert "prospective_contrastive_energy_9799" not in Path(m.__file__).read_text()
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
    """SCENARIO-REPORT-9800-LEARN: preserve frozen decision boundaries."""
    assert m.typed(p, empty) == want


def test_initial_logits_and_gradients(work: dict[str, Any]) -> None:
    """SCENARIO-REPORT-9800-LEARN: all adaptive heads start at the frozen prior."""
    state = m.initial(work)
    indices = work["blocks"][0]
    y = np.arange(30) % 2
    for arm in m.ARMS:
        assert np.array_equal(
            m.logits(work, state["heads"][arm], arm, indices), np.asarray(work["prior"])[indices]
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
    """SCENARIO-REPORT-9800-AUTH: decode only an explicitly approved item scalar."""
    row = {"item_id": "allowed", "static_role": "TRAIN450"}
    path = tmp_path / "labels.json"
    for payload in (
        {"rows": [{"item_id": "allowed", "label": 1}]},
        {"rows": [{"item_id": "allowed", "label": 9}]},
        {"rows": []},
    ):
        m.atomic_json(path, payload)
        if payload.get("rows") and payload["rows"][0]["label"] == 1:
            assert m.read_labels(m.ref(path), [row], "TRAIN450") == {"allowed": 1}
        else:
            with pytest.raises(ValueError):
                m.read_labels(m.ref(path), [row], "TRAIN450")


@pytest.fixture(scope="module")
def recovery(work: dict[str, Any], tmp_path_factory: pytest.TempPathFactory) -> dict[str, Any]:
    """Retain a single real recovery run for independent export and runner assertions."""
    return m.recover(work, tmp_path_factory.mktemp("exp9800-recovery"))


def test_real_recovery_seal_and_shadows(
    work: dict[str, Any], tmp_path: Path, recovery: dict[str, Any]
) -> None:
    """SCENARIO-REPORT-9800-RECOVERY: fresh OS hard exit, exact restart and replay."""
    assert recovery["e2e_020_exit_code"] == 73
    assert recovery["e2e_020_resume_max_abs_diff"] == 0.0
    assert recovery["e2e_020_recovery_passed"] is True
    state = recovery["state"]
    assert len(state["outcomes"]) == 450
    assert len(state["predictions"]) == 450 * len(m.ARMS)
    assert len(state["guards"]) == 15 * len(m.ADAPTIVE)
    assert all(g["after_loss"] <= g["before_loss"] for g in state["guards"])
    before = m.canonical_hash(state)
    tracks = m.shadows(work, state)
    assert m.canonical_hash(state) == before
    assert sum(len(v["tracks"]) for v in tracks.values()) == 13
    assert all(len(t["trace"]) == 15 for v in tracks.values() for t in v["tracks"])
    checks = [{"name": name, "passed": True} for name in m.REQUIRED]
    cov = {"percent_covered": 100.0, "excluded": 0}
    artifact = m.build(work, recovery, checks, cov, {}, tmp_path, "20261204", {"start": 0.0}, 1)
    path = tmp_path / "artifact.json"
    m.publish(path, artifact)
    assert m.replay(path)["max_abs_diff"] == 0.0
    assert len(artifact["per_unit_rows"]) == 450 * len(m.ARMS)
    assert artifact["test300_labels_accessed"] is False
    assert artifact["label_access_roles"] == ["TRAIN450", "CAL150"]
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
    """SCENARIO-REPORT-9800-GATES: consumers join tests and incomplete coverage fails."""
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
    """SCENARIO-REPORT-9800-GATES: retain failures and timeout without changing gates."""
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
    """SCENARIO-REPORT-9800-GATES: real publication is gated and cold-replayable."""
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
    assert value["online_predictions_ready_score"] == 1
    assert value["health_run"]["failed"] == ["historical"]
    assert m.main(["--verify", str(output)]) == 0
    assert list(value["phase_timings_s"].values()) == sorted(value["phase_timings_s"].values())
    with pytest.raises(SystemExit):
        m.main(["--date", "wrong"])
    with pytest.raises(ValueError):
        m.main(["--worker", str(output)])
    value["test300_labels_accessed"] = True
    m.publish(output, value)
    with pytest.raises(ValueError):
        m.replay(output)


def test_rollback_and_causality(work: dict[str, Any], monkeypatch: pytest.MonkeyPatch) -> None:
    """SCENARIO-REPORT-9800-LEARN: reject CAL damage without moving fitted parameters."""
    state = m.initial(work)
    before = m.predict(work, state, work["blocks"][0], "STREAM450", 0)
    state["predictions"] = before
    observed = {work["rows"][i]["item_id"]: i % 2 for i in work["blocks"][0]}
    from types import SimpleNamespace

    monkeypatch.setattr(
        m,
        "minimize",
        lambda fun, old, **kwargs: SimpleNamespace(x=np.full_like(old, 1e5), success=False),
    )
    m.update(work, state, observed)
    assert before == m.predict(work, m.initial(work), work["blocks"][0], "STREAM450", 0)
    for guard in state["guards"]:
        if not guard["accepted"]:
            assert state["heads"][guard["arm"]] == m.initial(work)["heads"][guard["arm"]]
    assert any(not g["accepted"] for g in state["guards"])
    bad = m.initial(work)
    bad["block"] = 1
    with pytest.raises(ValueError, match="unreleased"):
        m.update(work, bad, observed)
