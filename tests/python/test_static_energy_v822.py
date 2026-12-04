"""REQ-REPORT-9516-V812, SCENARIO-REPORT-9516-V812, REQ-REPORT-9730-V822."""

import copy
import json
import os
from pathlib import Path
import subprocess
import time
from typing import Any

import numpy as np
import pytest

from carnot.reporting import static_energy_v822 as d
from carnot.reporting import static_energy_runner_v822 as runner


def fixture() -> tuple[list[dict[str, Any]], dict[str, int]]:
    rows, labels = [], {}
    for i in range(300):
        role = "TRAIN" if i < 150 else "CAL" if i < 200 else "TEST"
        for j, sibling in enumerate("abc"):
            unit = f"q{i:03}__{sibling}"
            rows.append(
                dict(
                    unit_id=unit,
                    qid=f"q{i:03}",
                    group_id=f"g{i}",
                    sibling=sibling,
                    role=role,
                    token_count=0 if i == 299 else 2,
                    features=[
                        float(i % 9),
                        float(j),
                        1.0,
                        2.0,
                        float(i % 5),
                        None if i % 7 == 0 else 3.0,
                        0.0,
                    ],
                )
            )
            if role != "TEST":
                labels[unit] = (i + j) % 2
    return rows, labels


def work_fixture(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> dict[str, Any]:
    rows, labels = fixture()

    def save(name: str, value: Any) -> dict[str, Any]:
        path = tmp_path / name
        d.atomic_json(path, value)
        return d.ref(path)

    authority = save(
        "authority.json", dict(rows=[dict(r, annotator1=labels.get(r["unit_id"], 9)) for r in rows])
    )
    static = save(
        "static.json",
        dict(
            rows=rows,
            fit_role="TRAIN150",
            fit_qids=sorted({r["qid"] for r in rows if r["role"] == "TRAIN"}),
        ),
    )
    protocol = save("protocol.json", d.protocol())
    values = [
        dict(
            admission_ready_score=1, static_features_reference=static, source_references=[authority]
        ),
        dict(static_methods_ready_score=1),
        dict(methods_ready_score=1, static_protocol_reference=protocol),
    ]
    pins = {}
    for i, value in enumerate(values):
        reference = save(f"upstream{i}.json", value)
        field = ["admission_ready_score", "static_methods_ready_score", "methods_ready_score"][i]
        pins[f"upstream{i}.json"] = (reference["sha256"], field)
    monkeypatch.setattr(d, "PINS", pins)
    monkeypatch.setattr(d, "AUTHORITY_NAME", "authority.json")
    return d.inspect(tmp_path)


def test_authentication_operands(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    work = work_fixture(tmp_path, monkeypatch)
    assert all(c["passed"] for c in work["checks"])
    assert len(work["labels"]) == 600 and len(work["rows"]) == 900
    for value, expected in [({}, "missing_field"), ({"static_methods_ready_score": 0}, 0)]:
        path = tmp_path / "upstream1.json"
        d.atomic_json(path, value)
        monkeypatch.setitem(
            d.PINS, "upstream1.json", (d.ref(path)["sha256"], "static_methods_ready_score")
        )
        checks = d.inspect(tmp_path)["checks"]
        assert (
            next(c for c in checks if c["artifact_field"] == "static_methods_ready_score")[
                "observed"
            ]
            == expected
        )
    path.unlink()
    assert any(c["observed"] == "missing_file" for c in d.inspect(tmp_path)["checks"])


def test_hash_and_transitive_refusal(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    work_fixture(tmp_path, monkeypatch)
    (tmp_path / "static.json").write_text("{}")
    assert not all(c["passed"] for c in d.inspect(tmp_path)["checks"])
    work_fixture(tmp_path, monkeypatch)
    (tmp_path / "upstream0.json").write_text("{}")
    assert not all(c["passed"] for c in d.inspect(tmp_path)["checks"])


def test_train_only_scaling_and_donor(tmp_path: Path) -> None:
    rows, labels = fixture()
    data = d.train(rows, labels, tmp_path)
    assert len(data["rows"]) == 1500
    assert len(data["heads"]["heads"]) == 5
    assert all(h["gradient_inf"] <= 1e-6 for h in data["heads"]["heads"].values())
    assert all(r["decision"] == "escalate" for r in data["rows"] if r["qid"] == "q299")
    assert sum(r["changed"] for r in data["donor_change_rows"]) == 450
    assert data["donor_change_rows"][0]["donor_qid"] == "q001"
    assert data["donor_change_rows"][-1]["donor_qid"] == "q000"
    changed = copy.deepcopy(rows)
    for r in changed:
        if r["role"] == "TEST":
            r["features"] = [1e5] * 7
    other = d.train(changed, labels, tmp_path / "other")
    assert other["heads"] == data["heads"]
    assert d.read(data["static_prediction_reference"])["prediction_seal"] == data["prediction_seal"]
    assert d.read(data["fitted_heads_reference"]) == data["heads"]
    labels = dict.fromkeys(labels, 0)
    assert not any(r["changed"] for r in d.donors(rows, labels))


def test_objective_and_typed_boundaries() -> None:
    phi = np.array([[1.0, -2.0], [1.0, 1.0], [1.0, 3.0]])
    y, theta = np.array([0.0, 1.0, 0.0]), np.array([0.2, -0.4])
    loss, gradient = d.objective(theta, phi, y)
    assert loss > 0
    for k in range(2):
        step = np.eye(2)[k] * 1e-5
        numerical = (
            d.objective(theta + step, phi, y)[0] - d.objective(theta - step, phi, y)[0]
        ) / 2e-5
        assert gradient[k] == pytest.approx(numerical, abs=1e-9)
    assert [d.typed(p, False) for p in [0.1, 0.1001, 0.8999, 0.9]] == [
        "accept",
        "escalate",
        "escalate",
        "reject",
    ]
    assert d.typed(0.0, True) == "escalate"
    assert d.temperature(np.zeros(4), np.array([0, 1, 0, 1]))[0] == 0.5


@pytest.mark.parametrize(
    "mutation", ["duplicate", "role", "feature", "all_missing", "label", "empty", "fit_role"]
)
def test_reject_bad_inputs(tmp_path: Path, mutation: str) -> None:
    rows, labels = fixture()
    if mutation == "duplicate":
        rows[0] = rows[1]
    if mutation == "role":
        rows[0]["role"] = "TEST"
    if mutation == "feature":
        rows[0]["features"][0] = float("inf")
    if mutation == "all_missing":
        for r in rows:
            r["features"][0] = None
    if mutation == "label":
        labels[rows[0]["unit_id"]] = -1
    if mutation == "empty":
        for r in rows:
            if r["role"] == "CAL":
                r["token_count"] = 0
    if mutation == "fit_role":
        rows.pop()
    with pytest.raises(ValueError):
        d.train(rows, labels, tmp_path)


def test_nonconvergence(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    rows, labels = fixture()
    from scipy.optimize import OptimizeResult

    monkeypatch.setattr(
        d,
        "minimize",
        lambda *a, **k: OptimizeResult(
            x=np.full(1, float("nan")), success=False, nit=0, message="failed"
        ),
    )
    with pytest.raises(ValueError, match="convergence"):
        d.train(rows, labels, tmp_path)


def case(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, *, real: bool = False) -> dict[str, Any]:
    work = d.inspect(d.ROOT) if real else work_fixture(tmp_path, monkeypatch)
    work["code_config_hashes"] = [d.ref(d.ROOT / p) for p in [*d.OWNED, d.TEST]]
    data = d.train(work["rows"], work["labels"], tmp_path / "fit")
    validation = [dict(name=n, exit_code=0) for n in runner.REQUIRED]
    return runner.build(
        work,
        data,
        validation,
        dict(complete=True),
        dict(affects_gate=False),
        tmp_path,
        time.monotonic_ns(),
        {},
    )


def test_replay_and_mutations(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    value = case(tmp_path, monkeypatch)
    path = tmp_path / "candidate.json"
    d.atomic_json(path, value)
    assert runner.replay(path)["passed"]
    bad = copy.deepcopy(value)
    bad["code_config_hashes"][0]["sha256"] = "sha256:changed-code"
    d.atomic_json(path, bad)
    with pytest.raises(ValueError, match="source_drift"):
        runner.replay(path)
    for key, changed in [
        ("static_predictions_ready_score", 1 - value["static_predictions_ready_score"]),
        ("sample_size_budget", {}),
        ("rows", []),
        ("prediction_seal", "tampered"),
    ]:
        bad = dict(value, **{key: changed})
        d.atomic_json(path, bad)
        with pytest.raises(ValueError):
            runner.replay(path)
    bad = copy.deepcopy(value)
    predictions = d.read(bad["static_prediction_reference"])
    predictions["rows"][0]["probability"] = 0.999
    private = tmp_path / "edited.json"
    d.atomic_json(private, predictions)
    bad["static_prediction_reference"] = d.ref(private)
    d.atomic_json(path, bad)
    with pytest.raises(ValueError, match="sidecar"):
        runner.replay(path)
    d.atomic_json(path, value)
    work = d.read(value["work_reference"])
    work["labels"]["q000__a"] = 1
    d.atomic_json(Path(value["work_reference"]["path"]), work)
    value["work_reference"] = d.ref(Path(value["work_reference"]["path"]))
    d.atomic_json(path, value)
    with pytest.raises(ValueError, match="authentication"):
        runner.replay(path)
    (tmp_path / "upstream0.json").write_text("tamper")
    with pytest.raises(ValueError, match="authentication_drift"):
        runner.replay(path)


def test_blocked_and_health_do_not_change_gate(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    work_fixture(tmp_path, monkeypatch)
    (tmp_path / "upstream0.json").unlink()
    work = d.inspect(tmp_path)
    work["code_config_hashes"] = []
    health = dict(affects_gate=False, failed=["historical_failure"], timeouts=["old_timeout"])
    value = runner.build(work, {}, [], {}, health, tmp_path, time.monotonic_ns(), {})
    assert value["verdict_class"] == "blocked" and value["static_predictions_ready_score"] == 0
    assert not value["required_checks_passed"]
    path = tmp_path / "blocked.json"
    d.atomic_json(path, value)
    assert runner.replay(path)["passed"]
    value["rows"] = [dict(qid="q")]
    d.atomic_json(path, value)
    with pytest.raises(ValueError, match="blocked_rows"):
        runner.replay(path)
    assert not runner.gates(dict(checks=[]), {}, [], {})["provenance"]


def test_cli_outside_checkout(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    value = case(tmp_path, monkeypatch, real=True)
    path = tmp_path / "candidate.json"
    d.atomic_json(path, value)
    env = dict(os.environ)
    env.pop("PYTHONPATH", None)
    command = [str(d.ROOT / ".venv/bin/python"), str(d.ROOT / d.CLI)]
    for args, expected in [
        (["--replay", str(path)], 0),
        (["--date", "20261201"], 2),
        (["--replay", str(tmp_path / "missing.json")], 1),
    ]:
        result = subprocess.run(
            [*command, *args], cwd=tmp_path, env=env, capture_output=True, text=True, timeout=60
        )
        assert result.returncode == expected, result.stdout + result.stderr
    value["rows"][0]["raw_logit"] += 1
    value["prediction_seal"] = d.canonical_hash(
        dict(rows=value["rows"], heads=d.read(value["fitted_heads_reference"]))
    )
    d.atomic_json(path, value)
    result = subprocess.run(
        [*command, "--replay", str(path)],
        cwd=tmp_path,
        env=env,
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert result.returncode == 1 and "reduction_drift" in result.stdout


def test_terminal_and_health_receipts(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    seen = []
    monkeypatch.setattr(runner, "replay", lambda p: dict(passed=True))

    def run(name: str, argv: list[str], logs: Path, **kw: Any) -> dict[str, Any]:
        seen.append((name, argv))
        return dict(
            name=name,
            argv=argv,
            exit_code=0 if name == "e2e_018_021" else -9,
            timed_out=name == "repository_health",
            duration_s=0.1,
        )

    monkeypatch.setattr(runner, "run", run)
    assert not runner.terminal(tmp_path / "candidate.json", tmp_path)["passed"]
    health = runner.health_run(tmp_path)
    assert (
        health["passed"] == ["e2e_018_021"]
        and len(health["timeouts"]) == 1
        and not health["affects_gate"]
    )
    assert any("--chdir=/tmp" in argv for _, argv in seen)


def test_qualification_orchestration(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        runner, "run", lambda name, argv, *a, **kw: dict(name=name, argv=argv, exit_code=0)
    )

    class Measured:
        def __init__(self, **kw: Any) -> None:
            pass

        def combine(self, **kw: Any) -> None:
            pass

        def save(self) -> None:
            (tmp_path / ".coverage").write_text("test")

        def json_report(self, *, outfile: str) -> float:
            Path(outfile).write_text("{}")
            return 100.0

        def analysis2(self, path: str) -> tuple[Any, ...]:
            return path, [1], [], [], ""

    monkeypatch.setattr(runner, "Coverage", Measured)
    receipts, cov = runner.qualify(tmp_path)
    assert cov["complete"] and {r["name"] for r in receipts} == runner.REQUIRED
    monkeypatch.setattr(Measured, "analysis2", lambda *a: ("", [1], [], [1], ""))
    assert not runner.qualify(tmp_path)[1]["complete"]


@pytest.mark.parametrize("mode", ["success", "missing", "training_error"])
def test_main_lifecycle(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, mode: str) -> None:
    work = work_fixture(tmp_path, monkeypatch)
    if mode == "missing":
        work["checks"][0]["passed"] = False
    if mode == "training_error":

        def refuse(*a: Any) -> Any:
            raise ValueError("owned_fit_failure")

        monkeypatch.setattr(d, "train", refuse)
    monkeypatch.setattr(d, "ROOT", tmp_path)
    monkeypatch.setattr(d, "inspect", lambda root: work)
    monkeypatch.setattr(runner, "qualify", lambda raw: ([], {}))
    monkeypatch.setattr(runner, "health_run", lambda raw: dict(affects_gate=False))
    monkeypatch.setattr(runner, "terminal", lambda *a: dict(passed=True))
    published = []

    def publish(output: Path, value: dict[str, Any], validator: Any) -> Any:
        assert validator(output)["passed"]
        published.append(value)

    monkeypatch.setattr(runner, "publish_primary", publish)
    assert runner.main([]) == 0
    assert len(published) == 1 and published[0]["task_classification"] == "synthesis_only"
    assert list(published[0]["phase_timings_s"].values()) == sorted(
        published[0]["phase_timings_s"].values()
    )
    monkeypatch.setattr(runner, "replay", lambda p: dict(passed=True))
    assert runner.main(["--replay", "candidate"]) == 0
    monkeypatch.setattr(runner, "replay", lambda p: (_ for _ in ()).throw(ValueError("bad")))
    assert runner.main(["--replay", "candidate"]) == 1
    with pytest.raises(SystemExit):
        runner.main(["--date", "wrong"])


@pytest.mark.parametrize("field,value", [("fit_role", "initial100"), ("fit_qids", [])])
def test_transitive_protocol_and_training_roster(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, field: str, value: Any
) -> None:
    work_fixture(tmp_path, monkeypatch)
    path = tmp_path / "static.json"
    static = json.loads(path.read_text())
    static[field] = value
    d.atomic_json(path, static)
    path = tmp_path / "upstream0.json"
    upstream = json.loads(path.read_text())
    upstream["static_features_reference"] = d.ref(tmp_path / "static.json")
    d.atomic_json(path, upstream)
    monkeypatch.setitem(d.PINS, "upstream0.json", (d.ref(path)["sha256"], "admission_ready_score"))
    assert not d.inspect(tmp_path)["checks"][-1]["passed"]


def test_receipts_need_real_logs_and_complete_database(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    assert not runner.validation_ok(
        [dict(name=k, exit_code=0) for k in runner.REQUIRED], dict(complete=True)
    )
    log, database = tmp_path / "stdout", tmp_path / ".coverage"
    log.write_text("actual command output")
    database.write_text("private test database")
    refs = dict(
        stdout_path=str(log),
        stdout_sha256=d.ref(log)["sha256"],
        stderr_path=str(log),
        stderr_sha256=d.ref(log)["sha256"],
    )
    receipts = [dict(name=k, exit_code=0, **refs) for k in runner.REQUIRED]
    files = [dict(path=p, statements=1, missing=[], excluded=[]) for p in d.OWNED]
    coverage = dict(complete=True, files=files, data_reference=d.ref(database))

    class Measured:
        def __init__(self, **kw: Any) -> None:
            pass

        def set_option(self, *a: Any) -> None:
            pass

        def load(self) -> None:
            pass

        def analysis2(self, path: str) -> tuple[Any, ...]:
            return path, [1], [], [], ""

    monkeypatch.setattr(runner, "Coverage", Measured)
    assert runner.validation_ok(receipts, coverage)
    database.write_text("changed database bytes")
    assert not runner.validation_ok(receipts, coverage)
    database.write_text("private test database")
    log.write_text("altered")
    assert not runner.validation_ok(receipts, coverage)
    log.write_text("actual command output")
    monkeypatch.setattr(Measured, "analysis2", lambda *a: ("", [1], [], [1], ""))
    assert not runner.validation_ok(receipts, coverage)


def test_missing_transitive_input_publishes_blocked_replay(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    work_fixture(tmp_path, monkeypatch)
    (tmp_path / "static.json").unlink()
    work = d.inspect(tmp_path)
    work["code_config_hashes"] = []
    assert any(
        c["observed"] == "missing_file" and c["path"].endswith("static.json")
        for c in work["checks"]
    )
    value = runner.build(
        work, {}, [], {}, dict(affects_gate=False), tmp_path, time.monotonic_ns(), {}
    )
    path = tmp_path / "blocked.json"
    d.atomic_json(path, value)
    assert runner.replay(path)["passed"]


def test_training_failure_publishes_blocked_replay(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    work = work_fixture(tmp_path, monkeypatch)
    work["code_config_hashes"] = []
    work["checks"].append(d.operand(tmp_path, "training", True, "nonconvergence:prevalence"))
    value = runner.build(
        work, {}, [], {}, dict(affects_gate=False), tmp_path, time.monotonic_ns(), {}
    )
    path = tmp_path / "blocked.json"
    d.atomic_json(path, value)

    def refuse(*a: Any) -> Any:
        raise ValueError("nonconvergence:prevalence")

    monkeypatch.setattr(d, "train", refuse)
    assert runner.replay(path)["passed"]
    monkeypatch.setattr(
        d, "train", lambda *a: (_ for _ in ()).throw(ValueError("different_failure"))
    )
    with pytest.raises(ValueError):
        runner.replay(path)
