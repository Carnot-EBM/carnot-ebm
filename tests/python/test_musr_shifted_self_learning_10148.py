"""REQ-V854-MUSR-SL-1: qualify causal learning with real public evidence."""

import json
from pathlib import Path
import sys
from typing import Any

import numpy as np
import pytest

import carnot.reporting.musr_shifted_self_learning_10148 as m
from carnot.reporting.acl_shifted_self_learning_9988 import ref, verifier_check
from carnot.reporting.current_work_receipt import atomic_json, canonical_hash


@pytest.fixture(scope="module")
def work() -> dict[str, Any]:
    return m.source(m.ROOT)


@pytest.fixture(scope="module")
def recovery(work: dict[str, Any], tmp_path_factory: pytest.TempPathFactory) -> dict[str, Any]:
    return m.recover(work, tmp_path_factory.mktemp("v854-recovery"))


def test_identity_and_authority(work: dict[str, Any], tmp_path: Path) -> None:
    """REQ-V854-MUSR-SL-1: authenticate source roles and equal pad lengths."""
    identity = m.envelope(work)
    assert identity["milestone"] == "2026.12.854"
    assert identity["task_id"] == "exp10148-musr-shifted-self-learning"
    assert identity["experiment_id"] == 10148
    assert type(identity["random_seed"]) is int and identity["random_seed"] == 10148
    assert identity["gate_policy"] == "current_milestone_only_v1"
    assert identity["verifier_is_oracle"] is False
    assert identity["MODEL_SPECS"] == []
    assert len(work["rows"]) == 300 and len(work["blocks"]) == 4
    assert work["pad_lengths"] == dict(musr=1024, mmlu=1024, ragtruth_summary=1024)
    state = m.initial(work)
    for arm in m.ARMS:
        p = m.predict(work, state, work["blocks"][0], "STREAM120", 0)
        assert len(p) == 30 * len(m.ARMS)
        assert np.array_equal(
            m.logits(work, state["heads"][arm], arm, [0]), [work["priors"][m.prior_key(arm)][0]]
        )
    for role, index in [("TEST90", -1), ("CAL90", 120)]:
        with pytest.raises(ValueError, match="forbidden_label_role"):
            m.read_labels(work, [index], role)
    with pytest.raises(FileNotFoundError):
        m.source(tmp_path)


def test_causality_recovery_and_shadows(
    work: dict[str, Any], recovery: dict[str, Any], tmp_path: Path
) -> None:
    """REQ-V854-MUSR-SL-2: seal blocks before feedback.

    REQ-V854-MUSR-SL-3: shadows preserve state.
    REQ-V854-MUSR-SL-4: real exit 73 preserves pending predictions.
    """
    assert [r["exit_code"] for r in recovery["receipts"]] == [0, 73, 0]
    assert recovery["passed"] and recovery["max_abs_diff"] == 0.0
    assert recovery["shadow_non_interference_max_abs_diff"] == 0.0
    assert recovery["checkpoint_bytes_identical"]
    state = recovery["state"]
    assert len(state["outcomes"]) == 120
    assert len(state["test_predictions"]) == 90 * len(m.ARMS)
    for block in range(4):
        seal, release = state["events"][2 * block : 2 * block + 2]
        assert seal["kind"] == "seal" and release["kind"] == "release"
        assert seal["released_support"] == block * 30
    assert all(g["after_loss"] <= g["before_loss"] for g in state["guards"])
    assert all(c["updates"] == 4 for c in state["consolidation"].values())
    assert any(np.ptp(c["importance"]) > 0 for c in state["consolidation"].values())
    before = canonical_hash(state)
    shadows = m.shadows(work, state)
    assert set(shadows) == set(m.SHADOWS)
    assert canonical_hash(state) == before
    for mmlu in shadows.values():
        assert mmlu["non_interfering"] and not mmlu["formal_guarantee_claimed"]
        assert len(mmlu["trace"]) == 8
        assert [r["prior_support"] for r in mmlu["trace"]] == list(range(0, 120, 30)) * 2
    path = tmp_path / "resume"
    assert m.drive(work, path) == state
    assert m.drive(work, path) == state
    payload = json.loads((path / "state.json").read_bytes())
    payload["sha256"] = "changed"
    atomic_json(path / "state.json", payload)
    with pytest.raises(ValueError, match="checkpoint_drift"):
        m.drive(work, path)
    with pytest.raises(ValueError, match="release_scope"):
        m.update(work, m.initial(work), {"future": 1})


def test_sealed_replay(work: dict[str, Any], recovery: dict[str, Any], tmp_path: Path) -> None:
    """REQ-V854-MUSR-SL-5: replay has no outcome reader and rejects changed predictions."""
    refs = m.export(work, recovery, tmp_path)
    assert m.replay(refs["online_seal_reference"]["path"])["passed"]
    receipt = m.run(
        "cold_replay",
        [
            sys.executable,
            str(m.ROOT / m.CLI),
            "--cold-replay",
            refs["online_seal_reference"]["path"],
        ],
        tmp_path / "logs",
        120,
    )
    assert receipt["passed"]
    seal = json.loads(Path(refs["online_seal_reference"]["path"]).read_bytes())
    pred_path = Path(seal["predictions_reference"]["path"])
    predictions = json.loads(pred_path.read_bytes())
    predictions["test_predictions"][0]["p_error"] = 0.123
    atomic_json(pred_path, predictions)
    seal["predictions_reference"] = ref(pred_path)
    atomic_json(tmp_path / "changed.json", seal)
    with pytest.raises(ValueError):
        m.replay(str(tmp_path / "changed.json"))


@pytest.mark.parametrize("severity,passed", [(-1, True), (0, True), (1, False), (2, False)])
def test_unified_verifier(tmp_path: Path, severity: int, passed: bool) -> None:
    """REQ-V854-MUSR-SL-5: all severity branches use the defining module."""
    flags = (
        [] if severity == -1 else [dict(severity={0: "info", 1: "warn", 2: "critical"}[severity])]
    )
    path = tmp_path / "verifier.json"
    atomic_json(
        path,
        dict(
            reports=[dict(loaded=True, max_severity=severity, flags=flags, flag_count=len(flags))]
        ),
    )
    result = verifier_check(
        dict(stdout_reference=ref(path), exit_code=int(severity >= 0), timed_out=False)
    )
    assert result["passed"] is passed
    if severity == 0:
        assert result["exit_code"] == 1
        assert result["verifier_report"]["reports"][0]["flag_count"] >= 1


def test_gradient(work: dict[str, Any]) -> None:
    """REQ-V854-MUSR-SL-2: spline loss gradients agree with finite differences."""
    arm = "kan_cl_from_ragtruth_summary"
    theta = np.full(len(work["designs"]["ragtruth_summary"][0]), 0.02)
    x = np.asarray(work["designs"]["ragtruth_summary"])[work["blocks"][0]]
    z = np.asarray(work["priors"]["ragtruth_summary"])[work["blocks"][0]]
    y = np.arange(30) % 2
    importance = np.ones(len(theta))
    anchor = np.zeros(len(theta))
    loss, gradient = m.objective(theta, x, z, y, importance, anchor)
    numerical = []
    for j in range(len(theta)):
        delta = np.eye(len(theta))[j] * 1e-5
        numerical.append(
            (
                m.objective(theta + delta, x, z, y, importance, anchor)[0]
                - m.objective(theta - delta, x, z, y, importance, anchor)[0]
            )
            / 2e-5
        )
    assert np.isfinite(loss) and np.allclose(gradient, numerical, atol=1e-7)
    assert m.origin(arm) == "ragtruth_summary"


def test_owned_qualification(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """REQ-V854-MUSR-SL-5: missing checks fail and coverage requires every statement."""
    from carnot.testing.code_importers import code_importers

    assert code_importers(m.ROOT, m.OWNED, m.TEST) == []
    monkeypatch.setattr(m, "code_importers", lambda *args: ["tests/python/consumer.py"])
    monkeypatch.setattr(m, "run", lambda name, argv, raw, timeout: dict(name=name, passed=True))

    class MeasuredCoverage:
        def __init__(self, **kwargs: Any) -> None:
            pass

        def load(self) -> None:
            pass

        def analysis2(self, path: str) -> tuple[str, list[int], list[int], list[int], str]:
            return path, [1, 2], [], [], ""

    monkeypatch.setattr(m, "Coverage", MeasuredCoverage)
    (tmp_path / ".coverage").write_bytes(b"private test database")
    checks, coverage = m.qualify(tmp_path)
    assert coverage["percent_covered"] == 100.0
    assert all(not f["missing"] and not f["excluded"] for f in coverage["per_file"])
    assert checks[-2]["tests"] == sorted([m.TEST, "tests/python/consumer.py"])
    checks = [dict(name=name, passed=True) for name in m.REQUIRED]
    assert m.ready(checks, coverage, dict(passed=True)) == 1
    assert m.ready(checks[:-1], coverage, dict(passed=True)) == 0
    checks[0]["passed"] = False
    assert m.ready(checks, coverage, dict(passed=True)) == 0


@pytest.mark.parametrize("passed,timed_out", [(True, False), (False, False), (False, True)])
def test_health_isolation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, passed: bool, timed_out: bool
) -> None:
    """REQ-V854-MUSR-SL-5: health records failures and timeouts without changing gates."""
    stdout, stderr = tmp_path / "stdout", tmp_path / "stderr"
    stdout.write_text("FAILED old_test\n")
    stderr.write_text("ERROR old_import\n")
    monkeypatch.setattr(
        m,
        "run",
        lambda *args: dict(
            passed=passed,
            timed_out=timed_out,
            stdout_reference=ref(stdout),
            stderr_reference=ref(stderr),
        ),
    )
    health = m.health_run(tmp_path)
    assert health["affects_gate"] is False
    assert health["timeouts"] == (["repository_health"] if timed_out else [])
    assert health["failed"] == ([] if passed else ["repository_health"])
    assert health["failure_details"] == ["FAILED old_test", "ERROR old_import"]


def test_publication(
    work: dict[str, Any], recovery: dict[str, Any], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """SCENARIO-V854-MUSR-SL-5: publication requires all owned gates and sealed predictions."""
    monkeypatch.setattr(m, "source", lambda root: work)
    monkeypatch.setattr(m, "recover", lambda *args: recovery)
    coverage = dict(percent_covered=100.0)
    monkeypatch.setattr(
        m,
        "qualify",
        lambda raw: (
            [
                dict(name=n, passed=True)
                for n in m.REQUIRED - {"recovery", "cold_replay", "verifier_check", "row_lint"}
            ],
            coverage,
        ),
    )
    monkeypatch.setattr(
        m,
        "health_run",
        lambda raw: dict(ran=[], failed=["old_failure"], timeouts=[], affects_gate=False),
    )

    def fake_run(name: str, argv: list[str], raw: Path, timeout: float) -> dict[str, Any]:
        report = tmp_path / (name + ".stdout")
        atomic_json(report, dict(reports=[dict(loaded=True, max_severity=-1, flags=[])]))
        return dict(
            name=name, passed=True, exit_code=0, timed_out=False, stdout_reference=ref(report)
        )

    monkeypatch.setattr(m, "run", fake_run)
    output = tmp_path / "published.json"
    assert m.main(["--raw", str(tmp_path / "raw"), "--output", str(output)]) == 0
    artifact = json.loads(output.read_bytes())
    assert output.stat().st_size < 10_000_000
    assert artifact["evaluator_vault_unopened"] is True
    assert artifact["milestone"] == "2026.12.854"
    assert artifact["task_id"] == "exp10148-musr-shifted-self-learning"
    assert artifact["experiment_id"] == 10148
    assert type(artifact["random_seed"]) is int
    checksum = artifact["reproducibility_checksum"]
    assert checksum.startswith("sha256:") and len(checksum) == 71
    int(checksum[7:], 16)
    assert artifact["musr_online_predictions_ready_score"] == 1
    assert artifact["owned_statement_coverage"]["percent_covered"] == 100.0
    assert artifact["shadow_non_interference_max_abs_diff"] == 0.0
    assert artifact["shadow_interference_max_abs_diff"] == 0.0
    assert artifact["stream_item_count"] == 120 and artifact["block_count"] == 4
    assert artifact["e2e_020_recovery_exit_code"] == 73
    assert artifact["e2e_020_recovery_max_abs_diff"] == 0.0
    assert artifact["test_label_access_count"] == 0 and not artifact["evaluator_vault_opened"]
    assert len(artifact["per_unit_rows"]) == 120 * len(m.ARMS)
    assert len(artifact["rows"]) == 4 * len(m.ARMS)
    for row in artifact["rows"]:
        units = [
            r
            for r in artifact["per_unit_rows"]
            if (r["arm"], r["block"]) == (row["arm"], row["block"])
        ]
        assert np.isclose(row["brier"], np.mean([r["brier"] for r in units]))
    assert artifact["verdict_class"] == "null" and artifact["phase_timings_s"]
    lint = m.run(
        "schema_lint",
        [sys.executable, "scripts/verdict_row_consistency_lint.py", "--strict", str(output)],
        tmp_path / "lint",
        120,
    )
    # Use the real subprocess despite mocked publication commands.
    import subprocess

    assert (
        subprocess.run(
            lint["argv"]
            if "argv" in lint
            else [
                sys.executable,
                "scripts/verdict_row_consistency_lint.py",
                "--strict",
                str(output),
            ],
            cwd=m.ROOT,
            check=False,
        ).returncode
        == 0
    )
    assert m.replay(str(output))["passed"]
    assert m.main(["--cold-replay", str(output)], phase_timings_s={}) == 0
    with pytest.raises(SystemExit):
        m.main(["--date", "wrong"])
    with pytest.raises(ValueError, match="worker_needs_raw"):
        m.main(["--worker", str(output)])


def test_feedback_decode_boundary(work: dict[str, Any], monkeypatch: pytest.MonkeyPatch) -> None:
    """REQ-V854-MUSR-SL-1: source answer keys are accessed only for released selectors."""
    import csv

    original = csv.DictReader
    selected = {
        (work["rows"][i]["subtask"], int(work["rows"][i]["source_row_id"].split(":")[1]))
        for i in work["blocks"][0]
    }
    seen: list[tuple[str, int]] = []

    class RestrictedRow(dict[str, str]):
        def __init__(self, raw: dict[str, str], subtask: str, index: int) -> None:
            super().__init__(raw)
            self.identity = subtask, index

        def __getitem__(self, key: str) -> str:
            if key == "answer_choice":
                assert self.identity in selected
                seen.append(self.identity)
            return super().__getitem__(key)

    def restricted(stream: Any) -> Any:
        subtask = next(k for k, r in work["label_sources"].items() if r["path"] == stream.name)
        return (RestrictedRow(row, subtask, i) for i, row in enumerate(original(stream)))

    monkeypatch.setattr(csv, "DictReader", restricted)
    labels = m.read_labels(work, work["blocks"][0], "TRAIN120")
    assert len(labels) == 30
    assert set(seen) == selected


def test_strict_types(tmp_path: Path) -> None:
    """REQ-V854-MUSR-SL-5: owned production code and tests pass the strict type gate."""
    result = m.run(
        "strict_types",
        [
            sys.executable,
            "-m",
            "mypy",
            "--config-file=/dev/null",
            "--strict",
            "--follow-imports=silent",
            "--ignore-missing-imports",
            *m.OWNED,
            m.TEST,
        ],
        tmp_path,
        120,
    )
    assert result["passed"], Path(result["stdout_reference"]["path"]).read_text()


def test_no_future_label_effect(work: dict[str, Any], recovery: dict[str, Any]) -> None:
    """SCENARIO-V854-MUSR-SL-2: future targets cannot change an earlier sealed block."""
    from copy import deepcopy

    state = recovery["state"]
    changed = deepcopy(state)
    changed["outcomes"] = {key: 1 - value for key, value in state["outcomes"].items()}
    assert m.predict(work, state, work["blocks"][0], "STREAM120", 0) == m.predict(
        work, changed, work["blocks"][0], "STREAM120", 0
    )
    assert work["regime_comparison"]["hypotheses"]["mmlu"]["runtime"] == "C2->C2"
    assert work["regime_comparison"]["hypotheses"]["ragtruth_summary"]["runtime"] == "C2->C2"


def test_subprocess_heartbeat_and_timeout(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """REQ-V854-MUSR-SL-5: child heartbeats and safety timeouts leave complete receipts."""
    import os
    import signal
    import subprocess

    class Child:
        pid = 12345
        returncode = 0
        calls = 0

        def wait(self, timeout: float | None = None) -> int:
            self.calls += 1
            if self.calls == 1 and timeout is not None:
                raise subprocess.TimeoutExpired("child", timeout)
            return self.returncode

    child = Child()
    monkeypatch.setattr(subprocess, "Popen", lambda *args, **kwargs: child)
    killed: list[tuple[int, int]] = []
    monkeypatch.setattr(os, "killpg", lambda pid, sig: killed.append((pid, sig)))
    assert m.run("heartbeat", ["child"], tmp_path, 5)["passed"]
    receipt = m.run("timeout", ["child"], tmp_path, -1)
    assert receipt["timed_out"] and not receipt["passed"]
    assert killed == [(child.pid, signal.SIGKILL)]


def test_shadow_proxy_inputs(work: dict[str, Any], recovery: dict[str, Any]) -> None:
    """REQ-V854-MUSR-SL-3: five online diagnostics use only earlier released feedback."""
    traces = m.shadows(work, recovery["state"])
    assert set(traces) == {"cop", "ocira", "shift_jev", "exaul", "geoca"}
    for prior in m.ORIGINS:
        for shadow in traces.values():
            rows = [row for row in shadow["trace"] if row["prior"] == prior]
            assert [row["prior_support"] for row in rows] == [0, 30, 60, 90]
            assert all(row["fit_blocks"] == list(range(row["block"])) for row in rows)
            assert shadow["affects_predictions"] is False
            assert shadow["affects_updates"] is False
        retrospective = [r for r in traces["ocira"]["trace"] if r["prior"] == prior]
        assert retrospective[0]["retrospective_support"] == 0
        assert retrospective[-1]["retrospective_support"] == 90
        assert all(0 <= r["threshold_before"] <= 1 for r in retrospective)
