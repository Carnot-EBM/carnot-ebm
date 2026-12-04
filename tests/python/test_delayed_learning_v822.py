"""REQ-REPORT-9731-V822 / SCENARIO-REPORT-9517-V812: causal small-head learning."""

from copy import deepcopy
import json
from pathlib import Path

import numpy as np
import pytest

from carnot.memory import human_online_9099 as learner
from carnot.reporting import delayed_learning_v822 as d
from carnot.reporting import delayed_learning_worker_v822 as w
from carnot.reporting import delayed_learning_shadows_v822 as s
from carnot.reporting import delayed_learning_runner_v822 as r
from carnot.reporting.current_work_receipt import atomic_json, canonical_hash
from carnot.reporting.online_methods_9132 import operands


@pytest.fixture
def fixture(tmp_path):
    """REQ-REPORT-9731-V822: construct mechanics data without claiming human benefit."""
    request, labels = operands("positive")
    request["stream_id"] = "stream_00"
    path = tmp_path / "labels.json"
    atomic_json(path, labels)
    return request, path


def test_authentication_and_branch_independence(tmp_path):
    """REQ-REPORT-9731-V822: missing evidence differs from an observed zero."""
    work = d.inspect(d.ROOT)
    assert work["checks"] and all(c["passed"] for c in work["checks"])
    assert len(work["online"]["rows"]) == 900
    assert all(c["passed"] for c in work["shadow_checks"])
    missing = d.inspect(tmp_path)
    assert missing["checks"][0]["observed"] == "missing_file"
    assert not any(c["passed"] for c in missing["checks"])
    assert all("TEST" != row["role"] for row in work["label_rows"])
    assert len(d.requests(work)) == 10
    bad = deepcopy(work)
    bad["online"]["fitted"]["mean"][0] += 1
    with pytest.raises(ValueError, match="initial_transform"):
        d.requests(bad)


def test_worker_exact_frozen_parity_and_logits(fixture, tmp_path):
    """SCENARIO-REPORT-9731-V822: instrumentation preserves every original update."""
    request, labels = fixture
    state = w.drive(request, tmp_path / "owned", labels)
    old = learner.drive(request, tmp_path / "old", labels)
    assert {k: state[k] for k in old} == old
    assert state == w.drive(request, tmp_path / "owned", labels)
    assert len(state["snapshots"]) == 11
    assert state["acknowledgments"] == list(range(5))
    assert len(state["events"]) == 10
    assert all(
        e["sealed_groups"] >= e["group"] + 2
        for e in state["events"]
        if e["kind"] == "feedback" and e["group"] < 4
    )
    for arm in learner.arms(request):
        z = state["snapshots"][0]["logits"][arm]["retention"]
        assert np.isfinite(z).all()
        p = 1 / (1 + np.exp(-np.asarray(z)))
        assert p.shape == (100, 3)
    changed = deepcopy(state)
    changed["request_hash"] = "wrong"
    atomic_json(tmp_path / "owned/state.json", dict(state=changed, sha256=canonical_hash(changed)))
    with pytest.raises(ValueError, match="resume_state"):
        w.drive(request, tmp_path / "owned", labels)


def test_future_labels_cannot_change_predictions(fixture, tmp_path):
    """SCENARIO-REPORT-9517-V812: the last feedback cannot improve earlier scores."""
    request, path = fixture
    first = w.drive(request, tmp_path / "one", path)
    changed = json.loads(path.read_bytes())
    changed["labels"][4] = [0, 0, 0]
    atomic_json(path, changed)
    second = w.drive(request, tmp_path / "two", path)
    assert first["rows"] == second["rows"]
    assert first["snapshots"][:-1] == second["snapshots"][:-1]


def test_shadow_isolation_and_capacity(fixture, tmp_path):
    """SCENARIO-REPORT-9517-V812: masked updates cannot write primary optimizer state."""
    request, path = fixture
    state = w.drive(request, tmp_path / "store", path)
    before = canonical_hash(state)
    audit = {(q, j): 0.05 for q in request["online_qids"] for j in range(3)}
    tracking = {(q, j): 0.1 for q in request["online_qids"] for j in range(3)}
    rows = s.replay(request, json.loads(path.read_bytes())["labels"], audit, tracking)
    assert canonical_hash(state) == before
    assert len(rows) == 270
    assert {z["arm"] for z in rows} == {"adaptive_spline", "temperature_only_spline"}
    assert all(z["pending_after"] <= z["capacity"] for z in rows if z["capacity"] is not None)
    assert all(
        z["ipw_loss"] == z["loss"] / z["pi_i"] if z["queried"] else z["ipw_loss"] == 0 for z in rows
    )
    assert len(s.replay(request, [[0, 0, 0]] * 5, None, None)) == 0


def test_diagnostics_are_finite_and_label_free(fixture, tmp_path):
    """REQ-REPORT-9731-V822: diagnostics expose proxy formulas and never inspect TEST labels."""
    request, path = fixture
    state = w.drive(request, tmp_path / "store", path)
    rows = s.diagnostics(request, state, json.loads(path.read_bytes())["labels"])
    assert len(rows) == 5 * len(s.TRACKS)
    assert all(np.isfinite(z["value"]) and z["non_interfering"] for z in rows)
    assert {z["track"] for z in rows} >= {"PITMonitor", "UP-OCP", "CCO", "ITCR", "ProbeGuard"}
    assert all(z["implementation_scope"] == "descriptive_proxy_not_paper_replication" for z in rows)


def test_real_hard_exit_children_and_outside_cli(fixture, tmp_path, monkeypatch):
    """SCENARIO-REPORT-9731-V822 / E2E-018/020/021: actual private processes."""
    import os
    import subprocess
    import sys
    from carnot.reporting.online_methods_9132 import protocol

    request, path = fixture
    work = d.inspect(tmp_path / "absent")
    work.update(protocol=protocol(), shadows={})
    item = dict(request=request, labels=json.loads(path.read_bytes())["labels"])
    data = r.execute([item], work, tmp_path / "run")
    assert len(data["recovery_rows"]) == 3
    assert all(
        z["passed"] and z["hard_exit"]["exit_code"] == 73 and z["prediction_equal"]
        for z in data["recovery_rows"]
    )
    assert len(r.scored_rows([item], data)) == 90
    monkeypatch.setattr(d, "requests", lambda value: [item])
    monkeypatch.setattr(d, "inspect", lambda root: deepcopy(work))
    work["code_config_hashes"] = [d.ref(d.ROOT / p) for p in d.OWNED]
    # Authentication returns the pre-code-hash operand set during cold replay.
    monkeypatch.setattr(
        d,
        "inspect",
        lambda root: {k: deepcopy(v) for k, v in work.items() if k != "code_config_hashes"},
    )
    value = r.build(work, data, [], {}, dict(affects_gate=False), tmp_path / "artifact", 1, {})
    artifact = tmp_path / "artifact.json"
    atomic_json(artifact, value)
    assert r.replay(artifact)["passed"]
    bad = deepcopy(value)
    bad["rows"][0]["numerator"] += 1
    atomic_json(artifact, bad)
    with pytest.raises(ValueError, match="row_reduction_drift"):
        r.replay(artifact)
    bad = deepcopy(value)
    bad["sample_size_budget"]["completed"] = 0
    atomic_json(artifact, bad)
    with pytest.raises(ValueError, match="budget_drift"):
        r.replay(artifact)
    for kind, expected in [
        ("state", "trajectory_drift"),
        ("sidecar", "sidecar_drift"),
        ("recovery", "recovery_drift"),
        ("logs", "recovery_log_drift"),
    ]:
        changed_data = deepcopy(data)
        touched = None
        if kind == "state":
            touched = Path(data["streams"][0]["state"]["path"])
        if kind == "sidecar":
            touched = Path(data["diagnostics_reference"]["path"])
        if touched:
            saved = touched.read_bytes()
            changed = json.loads(saved)
            if kind == "state":
                changed["state"]["rows"][0]["value"] += 1
            else:
                changed["rows"][0]["value"] += 1
            atomic_json(touched, changed)
            if kind == "state":
                changed_data["streams"][0]["state"] = d.ref(touched)
            else:
                changed_data["diagnostics_reference"] = d.ref(touched)
        elif kind == "logs":
            changed_data["recovery_rows"][0]["hard_exit"]["stdout_sha256"] = "changed"
        else:
            changed_data["recovery_rows"][0]["prediction_equal"] = False
        atomic_json(tmp_path / "changed-data.json", changed_data)
        bad = deepcopy(value)
        bad["data_reference"] = d.ref(tmp_path / "changed-data.json")
        atomic_json(artifact, bad)
        with pytest.raises(ValueError, match=expected):
            r.replay(artifact)
        if touched:
            touched.write_bytes(saved)
    env = dict(os.environ)
    env.pop("PYTHONPATH", None)
    base = [sys.executable, str(d.ROOT / d.CLI)]
    for args, expected in [
        (["--date", "bad"], 2),
        (["--replay", str(tmp_path / "missing.json")], 1),
    ]:
        out = subprocess.run(
            base + args, cwd=tmp_path, env=env, capture_output=True, text=True, timeout=60
        )
        assert out.returncode == expected, out.stderr


def test_gate_rejects_no_checks_and_health_is_separate(tmp_path):
    """REQ-REPORT-9731-V822: unrun checks cannot authorize readiness."""
    assert not r.validated([], {})
    work = d.inspect(tmp_path)
    work["code_config_hashes"] = []
    value = r.build(
        work,
        {},
        [],
        {},
        dict(
            ran=[],
            failed=["old failure"],
            passed=[],
            timeouts=[],
            wall_time_s=0,
            affects_gate=False,
        ),
        tmp_path / "raw",
        1,
        {},
    )
    assert value["honest_verdict"].startswith("complete_blocked")
    assert value["online_predictions_ready_score"] == 0
    assert value["MODEL_SPECS"] == []
    assert not any(value["model_invocation_counts"].values())
    assert value["inference_substrate_class"] == "blocked_no_run"
    assert value["sample_size_budget"]["attempted"] == 0
    path = tmp_path / "blocked.json"
    atomic_json(path, value)
    assert r.replay(path)["passed"]
    assert r.main(["--replay", str(path)]) == 0
    changed = deepcopy(value)
    changed["code_config_hashes"] = [dict(path=str(tmp_path / "absent.py"), sha256="wrong")]
    atomic_json(path, changed)
    with pytest.raises(ValueError, match="code_drift"):
        r.replay(path)
    bad_work = deepcopy(work)
    bad_work["online"] = {"changed": True}
    atomic_json(tmp_path / "changed-work.json", bad_work)
    changed = deepcopy(value)
    changed["work_reference"] = d.ref(tmp_path / "changed-work.json")
    atomic_json(path, changed)
    with pytest.raises(ValueError, match="authentication_drift"):
        r.replay(path)
    changed = deepcopy(value)
    changed["online_prediction_reference"] = {"wrong": True}
    atomic_json(path, changed)
    with pytest.raises(ValueError, match="artifact_binding_drift"):
        r.replay(path)
    value["online_predictions_ready_score"] = 1
    atomic_json(path, value)
    with pytest.raises(ValueError):
        r.replay(path)


def test_terminal_uses_unchanged_scanners(tmp_path, monkeypatch):
    """REQ-REPORT-9731-V822: terminal checks have durable external command receipts."""
    calls = []

    def fake(name, argv, logs, **kwargs):
        calls.append((name, argv))
        return dict(name=name, passed=True, exit_code=0, duration_s=0, timed_out=False)

    monkeypatch.setattr(r, "child", fake)
    assert r.terminal(tmp_path / "candidate.json", tmp_path)["passed"]
    assert any("--strict" in argv for _, argv in calls)
    health = r.health_run(tmp_path)
    assert health["affects_gate"] is False
    assert len(health["ran"]) == 2
    assert health["ran"][1]["name"] == "repository_health"


def test_authentication_negative_controls(tmp_path, monkeypatch):
    """REQ-REPORT-9731-V822: pinned zeros, corrupt references and fit order refuse work."""
    original = d.inspect(d.ROOT)
    bad = deepcopy(original)
    bad["online"]["fit_unit_ids"] = []
    with pytest.raises(ValueError, match="initial_unit_order"):
        d.requests(bad)
    with pytest.raises(ValueError, match="reference_hash"):
        d.read(dict(path=str(tmp_path / "missing"), sha256="wrong"))
    assert not d.check(tmp_path, "score", 1, True)["passed"]
    path = tmp_path / "results/experiment_local.json"
    atomic_json(path, dict(ready=0))
    pin = d.ref(path)["sha256"].removeprefix("sha256:")
    monkeypatch.setattr(d, "PINS", {"local": (pin, "ready")})
    failed = d.inspect(tmp_path)
    assert failed["checks"][1]["observed"] == 0
    assert not failed["checks"][1]["passed"]
    monkeypatch.setattr(d, "PINS", {})
    empty = d.inspect(tmp_path)
    assert empty["checks"][-1]["artifact_field"] == "transitive_custody"
    monkeypatch.setattr(d, "PINS", dict(digest=(pin, "ready")))


def test_receipt_validation_uses_real_statement_data(tmp_path, monkeypatch):
    """REQ-REPORT-9731-V822: log and SQLite mutations independently invalidate checks."""
    from coverage import Coverage

    source = tmp_path / "owned.py"
    source.write_text("x = 1\n")
    cov = Coverage(data_file=str(tmp_path / ".coverage"), config_file=False)
    cov.start()
    exec(compile(source.read_text(), str(source), "exec"), {})
    cov.stop()
    cov.save()
    monkeypatch.setattr(d, "ROOT", tmp_path)
    monkeypatch.setattr(d, "OWNED", ["owned.py"])
    log = tmp_path / "check.log"
    log.write_text("passed\n")
    receipts = [
        dict(
            name=name,
            passed=True,
            exit_code=0,
            stdout_path=str(log),
            stderr_path=str(log),
            stdout_sha256=d.ref(log)["sha256"],
            stderr_sha256=d.ref(log)["sha256"],
        )
        for name in r.REQUIRED
    ]
    coverage = dict(
        complete=True,
        data_reference=d.ref(tmp_path / ".coverage"),
        files=[dict(path="owned.py", statements=1, excluded=[], missing=[])],
    )
    assert r.validated(receipts, coverage)
    changed = deepcopy(coverage)
    changed["data_reference"]["sha256"] = "wrong"
    assert not r.validated(receipts, changed)
    log.write_text("mutated")
    assert not r.validated(receipts, coverage)
    assert not r.validated([dict(name=n, passed=True) for n in r.REQUIRED], coverage)


def test_qualify_freezes_subprocess_and_exit_coverage(tmp_path, monkeypatch):
    """REQ-REPORT-9731-V822: every owned path and direct importer enters the checks."""
    calls = []

    class Tracer:
        def __init__(self, **kwargs):
            pass

        def combine(self, **kwargs):
            pass

        def save(self):
            (tmp_path / ".coverage").write_text("test tracer only")

        def analysis2(self, path):
            return path, [1], [], [], ""

        def json_report(self, **kwargs):
            Path(kwargs["outfile"]).write_text("{}")

    def fake(name, argv, logs, **kwargs):
        calls.append((name, argv))
        return dict(name=name, passed=True, exit_code=0)

    monkeypatch.setattr(r, "Coverage", Tracer)
    monkeypatch.setattr(r, "child", fake)
    receipts, coverage = r.qualify(tmp_path)
    assert len(receipts) == 6 and coverage["complete"]
    assert "patch = subprocess, _exit" in (tmp_path / "coverage.ini").read_text()
    assert set(z["name"] for z in receipts) == r.REQUIRED
    assert d.TEST in calls[0][1]
    assert not r.validated(receipts, coverage)


def test_main_blocked_and_execution_failure(tmp_path, monkeypatch):
    """SCENARIO-REPORT-9731-V822: the public command records failures and publishes locally."""
    work = d.inspect(tmp_path)
    monkeypatch.setattr(d, "ROOT", tmp_path)
    monkeypatch.setattr(d, "inspect", lambda root: deepcopy(work))
    monkeypatch.setattr(r, "qualify", lambda raw: ([], {}))
    monkeypatch.setattr(r, "health_run", lambda raw: dict(affects_gate=False))
    published = []
    monkeypatch.setattr(
        r, "publish_primary", lambda output, value, validator: published.append(value)
    )
    assert r.main([]) == 0
    assert published[-1]["verdict_class"] == "blocked"
    work["checks"] = [d.check(tmp_path, "present", True, True)]
    monkeypatch.setattr(d, "requests", lambda value: [])

    def fail(*args, **kwargs):
        raise ValueError("owned failure")

    monkeypatch.setattr(r, "execute", fail)
    assert r.main([]) == 0
    assert published[-1]["gate_check_summary"][-1]["observed"] == "owned failure"


def test_real_admitted_roles_and_exact_abstention_floor():
    """REQ-REPORT-9517-V812: token tails, domains and finite-sample floors have real operands."""
    work = d.inspect(d.ROOT)
    item = d.requests(work)[0]
    request = item["request"]
    assert len(request["online_token_surprise"]) == 5
    assert len(request["guard_domains"]) == 150
    assert request["online_domains"][0] == request["online_qids"][0].split("_")[0]
    for errors, n, alpha, expected in [(5, 5, 0.1, 1), (0, 5, 0.1, 0), (2, 5, 0.1, 0.4)]:
        assert s.abstention_floor(errors, n, alpha) == expected


@pytest.mark.parametrize("operand", ["evaluator", "protocol", "roster", "shadow"])
def test_transitive_custody_mutations(operand, monkeypatch):
    """REQ-REPORT-9731-V822: transitive byte failure cannot become primary or shadow authority."""
    actual_read, actual_ref = d.read, d.ref

    def changed(reference):
        value = actual_read(reference)
        if operand == "shadow" and reference.get("version") == "v785-selective-deferral-v1":
            raise ValueError("shadow changed")
        if reference["path"].endswith("/online.json"):
            if operand == "protocol":
                value["fit_role"] = "TRAIN150"
            if operand == "roster":
                value["rows"] = []
        return value

    def changed_ref(path):
        value = actual_ref(path)
        if operand == "evaluator" and path.name == "evaluator_labels.json":
            value["sha256"] = "wrong"
        return value

    monkeypatch.setattr(d, "read", changed)
    monkeypatch.setattr(d, "ref", changed_ref)
    work = d.inspect(d.ROOT)
    if operand == "shadow":
        assert all(z["passed"] for z in work["checks"])
        assert "9225" not in work["shadows"]
        assert any(not z["passed"] for z in work["shadow_checks"])
    else:
        assert not work["checks"][-1]["passed"]


def test_snapshot_seals_probability_and_logit_pairs(fixture):
    """REQ-REPORT-9731-V822: retained probabilities trace to original logits, not inversions."""
    request, _ = fixture
    state = learner.initial(request)
    value = w.snapshot(state, request, "initial", -1)
    for arm in learner.arms(request):
        for role in ["online", "retention"]:
            z = np.asarray(value["logits"][arm][role])
            assert np.allclose(np.asarray(value["probabilities"][arm][role]), 1 / (1 + np.exp(-z)))


def test_process_safety_and_causal_refusal(fixture, tmp_path, monkeypatch):
    """REQ-REPORT-9731-V822: safety deadlines and incomplete causal state refuse measurement."""
    request, path = fixture
    item = dict(request=request, labels=json.loads(path.read_bytes())["labels"])
    with monkeypatch.context() as patch:
        clock = iter([0, 3301])
        patch.setattr(r.time, "monotonic", lambda: next(clock))
        with pytest.raises(ValueError, match="measurement_safety_timeout"):
            r.execute([item], {}, tmp_path / "deadline")
    monkeypatch.setattr(w, "drive", lambda *args, **kwargs: learner.initial(request))
    with pytest.raises(ValueError, match="causal_execution"):
        r.execute([item], {}, tmp_path / "causal")
