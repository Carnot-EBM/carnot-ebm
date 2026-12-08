"""REQ-REPORT-9988-1 through REQ-REPORT-9988-8: owned online qualification."""

from copy import deepcopy
import json
from pathlib import Path
import runpy
from typing import Any

import numpy as np
import pytest

from carnot.reporting import acl_shifted_self_learning_9988 as m


@pytest.fixture(scope="module")
def work() -> dict[str, Any]:
    return m.prepare(m.source(m.ROOT))


@pytest.fixture(scope="module")
def recovery(work: dict[str, Any], tmp_path_factory: pytest.TempPathFactory) -> dict[str, Any]:
    return m.recover(work, tmp_path_factory.mktemp("exp9988-recovery"))


def test_authority_and_priors(work: dict[str, Any], tmp_path: Path) -> None:
    assert len(work["rows"]) == 840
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
        "import carnot.reporting.acl_prospective_energy_9987",
        "from carnot.reporting import acl_prospective_energy_9987",
        "importlib.import_module('acl_prospective_energy_9987')",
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
        context = deepcopy(state["kan_cl"][m.origin(arm)])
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
    row = dict(item_id="allowed", static_role="TRAIN300")
    path = tmp_path / "labels.json"
    for rows in [
        [dict(item_id="allowed", y=1)],
        [dict(item_id="allowed", y=9)],
        [],
        [dict(item_id="allowed")],
        [dict(item_id="allowed", y=1)] * 2,
    ]:
        m.atomic_json(path, dict(rows=rows))
        if rows == [dict(item_id="allowed", y=1)]:
            assert m.read_labels(m.ref(path), [row], "TRAIN300") == {"allowed": 1}
        else:
            with pytest.raises(ValueError):
                m.read_labels(m.ref(path), [row], "TRAIN300")
    with pytest.raises(ValueError):
        m.read_labels(dict(path=str(path), sha256="bad"), [row], "TRAIN300")


def test_recovery_export_and_shadows(
    work: dict[str, Any], recovery: dict[str, Any], tmp_path: Path
) -> None:
    assert recovery["passed"]
    assert recovery["max_abs_diff"] == 0.0
    assert [r["exit_code"] for r in recovery["receipts"]] == [0, 73, 0]
    state = recovery["state"]
    assert len(state["outcomes"]) == 300
    assert len(state["test_predictions"]) == 2400
    assert all(g["after_loss"] <= g["before_loss"] for g in state["guards"])
    for cl in state["kan_cl"].values():
        assert cl["updates"] == 10
        assert np.ptp(cl["importance"]) > 0
    before = m.canonical_hash(state)
    shadows = m.shadows(work, state)
    assert m.canonical_hash(state) == before
    assert set(shadows) == {f"v{v}_shadows_summary" for v in [842, *range(825, 841)]}
    refs = m.export(work, recovery, tmp_path)
    assert m.replay(refs["online_seal_reference"]["path"])["passed"]
    seal = m.read(refs["online_seal_reference"])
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
        "20261208",
        0.0,
    )
    assert type(value["experiment_id"]) is int and value["experiment_id"] == 9988
    assert value["task_id"] == "exp9988-acl-shifted-self-learning"
    assert value["milestone"] == "2026.12.842"
    assert value["label_access_count"] == 300
    assert value["stream_schedule"] == dict(block_count=10, block_size=30, label_delay_blocks=1)
    assert [k for k, v in value.items() if type(v) in (int, float) and v == 300] == [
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
            "20261208",
            0.0,
        )["acl_online_predictions_ready_score"]
        == 1
    )
    m.publish(tmp_path / "candidate.json", value)
    written = json.loads((tmp_path / "candidate.json").read_bytes())
    assert written["reproducibility_checksum"] == m.canonical_hash(
        {k: v for k, v in written.items() if k != "reproducibility_checksum"}
    )
    value["stream_item_count"] = 300
    with pytest.raises(ValueError):
        m.publish(tmp_path / "bad.json", value)


def test_commands_verifier_and_importers(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """REQ-REPORT-9988-7: fail closed on missing, warning or malformed checks."""
    for payload, expected in [
        ({}, False),
        ({"reports": []}, False),
        (
            {
                "reports": [
                    {
                        "loaded": True,
                        "warning_count": 0,
                        "critical_count": 0,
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
                        "warning_count": 0,
                        "critical_count": 0,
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
        receipt = dict(passed=True, exit_code=1, timed_out=False, stdout_reference=m.ref(path))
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
    consumer.write_text("from carnot.reporting import acl_shifted_self_learning_9988")
    assert m.code_importers(root, m.OWNED, m.TEST) == ["tests/test_consumer.py"]
    consumer.write_text("importlib.import_module('acl_shifted_self_learning_9988')")
    assert m.code_importers(root, m.OWNED, m.TEST) == ["tests/test_consumer.py"]
    consumer.write_text("# acl_shifted_self_learning_9988\nx = 2")
    assert m.code_importers(root, m.OWNED, m.TEST) == []
    consumer.write_text("# acl_shifted_self_learning_9988\nbroken @")
    assert m.code_importers(root, m.OWNED, m.TEST) == ["tests/test_consumer.py"]


def test_qualification_and_health(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """REQ-REPORT-9988-7: coverage includes both owned files, no excluded lines."""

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
    """REQ-REPORT-9988-6: exercise publication independently of expensive qualification."""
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
    assert value["acl_online_predictions_ready_score"] == 1
    assert value["phase_timing_basis"].startswith("runner_entry")
    spans = value["phase_timings_s"]
    assert all(a["end_monotonic_s"] == b["start_monotonic_s"] for a, b in zip(spans, spans[1:]))
    assert m.main(["--verify", value["online_seal_reference"]["path"]]) == 0
    request = tmp_path / "work.json"
    m.atomic_json(request, work)
    assert m.main(["--worker", str(request), "--raw", str(tmp_path / "worker")]) == 0
    monkeypatch.setattr(m.sys, "argv", [m.CLI, "--verify", value["online_seal_reference"]["path"]])
    with pytest.raises(SystemExit) as exited:
        runpy.run_path(str(m.ROOT / m.CLI), run_name="__main__")
    assert exited.value.code == 0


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
    """REQ-REPORT-9988-7: raw clean and info reports pass; stronger findings fail."""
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


def test_delayed_feedback_and_shadow_isolation(
    work: dict[str, Any], recovery: dict[str, Any], tmp_path: Path
) -> None:
    """REQ-REPORT-9988-2 / REQ-REPORT-9988-5: future feedback has no earlier effect."""
    state = recovery["state"]
    assert len(work["blocks"]) == 10
    for b in range(10):
        seal, release = state["events"][2 * b : 2 * b + 2]
        assert seal["kind"] == "seal" and release["kind"] == "release"
        assert seal["released_support"] == b * 30
        assert set(release["item_ids"]) == {work["rows"][i]["item_id"] for i in work["blocks"][b]}
    s = m.initial(work)
    before = m.predict(work, s, work["blocks"][0], "STREAM300", 0)
    s["predictions"] = before
    labels = {work["rows"][i]["item_id"]: i % 2 for i in work["blocks"][0]}
    m.update(work, s, labels)
    assert s["predictions"] == before
    assert s["heads"] != state["block_heads"][0]
    with pytest.raises(ValueError, match="release_scope"):
        m.update(work, m.initial(work), {"future": 1})
    shadow = m.corrupted_feedback_ocp(work, state)
    assert shadow["non_interfering"] and not shadow["affects_updates"]
    assert len(shadow["trace"]) == 10
    assert sum(t["flip_count"] for t in shadow["trace"]) > 0
    assert shadow["learner_state_hash_before"] == shadow["learner_state_hash_after"]
    assert all(t["prior_support"] == 30 * t["block"] for t in shadow["trace"])


def test_new_ocp_shadows(work: dict[str, Any], recovery: dict[str, Any]) -> None:
    """REQ-REPORT-9988-4: all four named OCP shadows leave learner state intact."""
    state = recovery["state"]
    before = m.canonical_hash(state)
    result = m.ocp_shadows(work, state)
    assert set(result) == {
        "counterfactual_ipw_ocp_shadow_summary",
        "universal_portfolio_ocp_shadow_summary",
        "online_localized_conformal_prediction_shadow_summary",
    }
    for track in result.values():
        assert track["non_interfering"] and not track["affects_predictions"]
        assert track["learner_state_hash_before"] == before
        assert track["learner_state_hash_after"] == before
        assert len(track["trace"]) == 10
        assert all(t["prior_support"] == 30 * t["block"] for t in track["trace"])
    assert m.canonical_hash(state) == before


def test_train_metadata_selection(tmp_path: Path) -> None:
    """REQ-REPORT-9988-2: forbidden metadata is never parsed into outcomes."""
    import pyarrow as pa
    import pyarrow.parquet as pq

    path = tmp_path / "feedback.parquet"
    pq.write_table(pa.table({"metadata": ['{"is_hallucinated": true}', "TEST300_NOT_JSON"]}), path)
    row = dict(item_id="lettucedetect-acl:train:0", static_role="TRAIN300")
    assert m.read_labels(m.ref(path), [row], "TRAIN300") == {row["item_id"]: 1}
    with pytest.raises(ValueError, match="forbidden_label_role"):
        m.read_labels(m.ref(path), [dict(row, static_role="TEST300")], "TEST300")
    with pytest.raises(ValueError, match="missing_source_label"):
        m.train_scalars(path, [dict(row, item_id="lettucedetect-acl:train:9")])
    pq.write_table(pa.table({"metadata": ['{"is_hallucinated": 1}']}), path)
    with pytest.raises(ValueError, match="nonbinary_source_label"):
        m.train_scalars(path, [row])


@pytest.mark.parametrize("count_key", ["warning_count", "critical_count"])
def test_verifier_explicit_counts(count_key: str, tmp_path: Path) -> None:
    """REQ-REPORT-9988-6: severity fields cannot conceal nonzero finding counts."""
    path = tmp_path / "verifier.json"
    report = dict(loaded=True, max_severity=-1, warning_count=0, critical_count=0, flags=[])
    report[count_key] = 1
    m.atomic_json(path, dict(reports=[report]))
    assert not m.verifier_check(dict(exit_code=0, timed_out=False, stdout_reference=m.ref(path)))[
        "passed"
    ]
