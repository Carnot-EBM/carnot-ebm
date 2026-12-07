"""REQ-REPORT-9934-1 through REQ-REPORT-9934-8: owned online qualification."""

from copy import deepcopy
import json
from pathlib import Path
import runpy
from typing import Any

import numpy as np
import pytest

from carnot.reporting import nlifever_shifted_self_learning_9934 as m


@pytest.fixture(scope="module")
def work() -> dict[str, Any]:
    return m.prepare(m.source(m.ROOT))


@pytest.fixture(scope="module")
def recovery(work: dict[str, Any], tmp_path_factory: pytest.TempPathFactory) -> dict[str, Any]:
    return m.recover(work, tmp_path_factory.mktemp("exp9934-recovery"))


def test_authority_and_priors(work: dict[str, Any], tmp_path: Path) -> None:
    assert len(work["rows"]) == 900
    assert len(m.ARMS) == 8
    state = m.initial(work)
    ix = work["blocks"][0]
    for arm in m.ARMS:
        assert np.array_equal(
            m.logits(work, state["heads"][arm], arm, ix),
            np.asarray(work["priors"][m.prior_kind(arm)])[ix],
        )
    assert m.no_static_imports([Path(m.__file__), m.ROOT / m.CLI])
    bad = tmp_path / "bad.py"
    for text in [
        "import carnot.reporting.nlifever_prospective_energy_9933",
        "from carnot.reporting import nlifever_prospective_energy_9933",
        "importlib.import_module('nlifever_prospective_energy_9933')",
    ]:
        bad.write_text(text)
        assert not m.no_static_imports([bad])
    bad.write_text("x = 1")
    assert m.no_static_imports([bad])
    with pytest.raises(ValueError):
        m.read({"path": str(m.ROOT / "CODEX.md"), "sha256": "bad"})
    with pytest.raises(ValueError):
        m.read_labels(work["label_reference"], work["rows"][-1:], "TEST300")
    for p, empty, expected in [
        (0.1, False, "accept"),
        (0.9, False, "reject"),
        (0.5, False, "abstain"),
        (0.01, True, "abstain"),
    ]:
        assert m.typed(p, empty) == expected


def test_gradient_and_knot_penalty(work: dict[str, Any]) -> None:
    state = m.initial(work)
    ix = work["blocks"][0]
    y = np.arange(30) % 2
    for arm in m.ADAPTIVE:
        theta = np.asarray(state["heads"][arm]) + 0.02
        context = deepcopy(state["kan_cl"])
        context["importance"] = [2.0] * len(context["importance"])
        loss, gradient = m.objective(theta, work, arm, ix, y, context)
        numerical = []
        for j in range(len(theta)):
            delta = np.zeros_like(theta)
            delta[j] = 1e-5
            numerical.append(
                (
                    m.objective(theta + delta, work, arm, ix, y, context)[0]
                    - m.objective(theta - delta, work, arm, ix, y, context)[0]
                )
                / 2e-5
            )
        assert np.isfinite(loss)
        assert np.allclose(gradient, numerical, atol=1e-6)


def test_scalar_reader(tmp_path: Path) -> None:
    row = dict(item_id="allowed", static_role="TRAIN360")
    path = tmp_path / "labels.json"
    for rows in [
        [dict(item_id="allowed", label=1)],
        [dict(item_id="allowed", label=9)],
        [],
        [dict(item_id="allowed")],
        [dict(item_id="allowed", label=1)] * 2,
    ]:
        m.atomic_json(path, dict(rows=rows))
        if rows == [dict(item_id="allowed", label=1)]:
            assert m.read_labels(m.ref(path), [row], "TRAIN360") == {"allowed": 1}
        else:
            with pytest.raises(ValueError):
                m.read_labels(m.ref(path), [row], "TRAIN360")
    with pytest.raises(ValueError):
        m.read_labels(dict(path=str(path), sha256="bad"), [row], "TRAIN360")


def test_recovery_export_and_shadows(
    work: dict[str, Any], recovery: dict[str, Any], tmp_path: Path
) -> None:
    assert recovery["passed"]
    assert recovery["max_abs_diff"] == 0.0
    assert [r["exit_code"] for r in recovery["receipts"]] == [0, 73, 0]
    state = recovery["state"]
    assert len(state["outcomes"]) == 360
    assert len(state["test_predictions"]) == 2400
    assert all(g["after_loss"] <= g["before_loss"] for g in state["guards"])
    assert state["kan_cl"]["updates"] == 12
    assert np.ptp(state["kan_cl"]["importance"]) > 0
    before = m.canonical_hash(state)
    shadows = m.shadows(work, state)
    assert m.canonical_hash(state) == before
    assert set(shadows) == {f"v{v}_shadows_summary" for v in range(825, 839)}
    refs = m.export(work, recovery, tmp_path)
    assert m.replay(refs["online_prediction_seal_reference"]["path"])["passed"]
    seal = m.read(refs["online_prediction_seal_reference"])
    seal["prediction_reference"]["sha256"] = "bad"
    m.atomic_json(tmp_path / "badseal.json", seal)
    with pytest.raises(ValueError):
        m.replay(str(tmp_path / "badseal.json"))
    checkpoint = tmp_path / "resume"
    m.drive(work, checkpoint)
    assert m.drive(work, checkpoint) == state
    path = checkpoint / "state.json"
    env = json.loads(path.read_bytes())
    env["sha256"] = "bad"
    m.atomic_json(path, env)
    with pytest.raises(ValueError):
        m.drive(work, checkpoint)


def test_artifact_identity_before_publication(
    work: dict[str, Any], recovery: dict[str, Any], tmp_path: Path
) -> None:
    refs = m.export(work, recovery, tmp_path)
    value = m.build(
        work,
        recovery,
        refs,
        [],
        dict(percent_covered=100.0, excluded=0),
        dict(affects_gate=False),
        [],
        "20261207",
        0.0,
    )
    assert type(value["experiment_id"]) is int and value["experiment_id"] == 9934
    assert value["task_id"] == "exp9934-nlifever-shifted-self-learning"
    assert value["milestone"] == "2026.12.838"
    assert value["label_access_count"] == 360
    assert value["stream_schedule"] == dict(block_count=12, block_size=30, label_delay_blocks=1)
    assert [k for k, v in value.items() if type(v) in (int, float) and v == 360] == [
        "label_access_count"
    ]
    assert not m.ready([], dict(percent_covered=100.0, excluded=0), recovery)
    checks = [dict(name=n, passed=True) for n in m.REQUIRED]
    assert m.ready(checks, dict(percent_covered=100.0, excluded=0), recovery) == 1
    assert (
        m.build(
            work,
            recovery,
            refs,
            checks,
            dict(percent_covered=100.0, excluded=0),
            {},
            [],
            "20261207",
            0.0,
        )["nlifever_online_predictions_ready_score"]
        == 1
    )
    m.publish(tmp_path / "candidate.json", value)
    written = json.loads((tmp_path / "candidate.json").read_bytes())
    assert written["reproducibility_checksum"] == m.canonical_hash(
        {k: v for k, v in written.items() if k != "reproducibility_checksum"}
    )
    value["stream_item_count"] = 360
    with pytest.raises(ValueError):
        m.publish(tmp_path / "bad.json", value)


def test_commands_verifier_and_importers(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """REQ-REPORT-9934-7: fail closed on missing, warning or malformed checks."""
    for payload, expected in [
        ({}, False),
        ({"reports": []}, False),
        (
            {
                "reports": [
                    {
                        "loaded": True,
                        "max_severity": 0,
                        "flags": [{"kind": "INFO", "severity": "info"}],
                    }
                ]
            },
            True,
        ),
        (
            {
                "reports": [
                    {
                        "loaded": True,
                        "max_severity": 2,
                        "flags": [{"kind": "TAUTOLOGY", "severity": "critical"}],
                    }
                ]
            },
            False,
        ),
    ]:
        path = tmp_path / "stdout"
        path.write_text(json.dumps(payload))
        receipt = dict(passed=True, timed_out=False, stdout_reference=m.ref(path))
        assert m.verifier_check(receipt)["passed"] is expected
    path.write_text("invalid")
    assert not m.verifier_check(receipt)["passed"]
    result = m.command("success", [m.sys.executable, "-c", "print('ok')"], tmp_path, 10)
    assert result["passed"]
    assert not m.command(
        "timeout", [m.sys.executable, "-c", "import time; time.sleep(30)"], tmp_path, 0
    )["passed"]

    class Process:
        returncode = 0
        count = 0

        def __init__(self, *args: Any, **kwargs: Any) -> None:
            pass

        def wait(self, **kwargs: Any) -> int:
            self.count += 1
            if self.count == 1:
                raise m.subprocess.TimeoutExpired("fake", 1)
            return 0

    monkeypatch.setattr(m.subprocess, "Popen", Process)
    assert m.command("heartbeat", ["fake"], tmp_path, 100)["passed"]
    root = tmp_path / "root"
    (root / "tests").mkdir(parents=True)
    consumer = root / "tests" / "test_consumer.py"
    consumer.write_text("from carnot.reporting import nlifever_shifted_self_learning_9934")
    assert m.code_importers(root, m.OWNED, m.TEST) == ["tests/test_consumer.py"]
    consumer.write_text("importlib.import_module('nlifever_shifted_self_learning_9934')")
    assert m.code_importers(root, m.OWNED, m.TEST) == ["tests/test_consumer.py"]
    consumer.write_text("# nlifever_shifted_self_learning_9934\nx = 2")
    assert m.code_importers(root, m.OWNED, m.TEST) == []
    consumer.write_text("# nlifever_shifted_self_learning_9934\nbroken @")
    assert m.code_importers(root, m.OWNED, m.TEST) == ["tests/test_consumer.py"]


def test_qualification_and_health(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """REQ-REPORT-9934-7: coverage includes both owned files, no excluded lines."""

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
    """REQ-REPORT-9934-6: exercise publication independently of expensive qualification."""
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
    out = tmp_path / "artifact.json"
    assert m.main(["--raw", str(tmp_path / "raw"), "--output", str(out)]) == 0
    value = json.loads(out.read_bytes())
    assert value["nlifever_online_predictions_ready_score"] == 1
    assert value["phase_timing_basis"].startswith("runner_entry")
    spans = value["phase_timings_s"]
    assert all(a["end_monotonic_s"] == b["start_monotonic_s"] for a, b in zip(spans, spans[1:]))
    assert m.main(["--verify", value["online_prediction_seal_reference"]["path"]]) == 0
    request = tmp_path / "work.json"
    m.atomic_json(request, work)
    assert m.main(["--worker", str(request), "--raw", str(tmp_path / "worker")]) == 0
    monkeypatch.setattr(
        m.sys, "argv", [m.CLI, "--verify", value["online_prediction_seal_reference"]["path"]]
    )
    with pytest.raises(SystemExit) as exited:
        runpy.run_path(str(m.ROOT / m.CLI), run_name="__main__")
    assert exited.value.code == 0
