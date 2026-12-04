"""REQ-REPORT-9732-V822; SCENARIO-REPORT-9518-V812: independent row controls."""

from copy import deepcopy
import json
from pathlib import Path

import numpy as np
import pytest

from carnot.reporting import decision_audit_v822 as d


def test_population_identity_and_ties():
    """REQ-REPORT-9732-V822: exact population identity and ties have separate references."""
    p, y = [0.1, 0.1, 0.8, 0.7], [0, 1, 1, 0]
    got = d.metrics(p, y, [0, 0, 1, 1])
    assert got["direct_brier"] == pytest.approx(sum((a - b) ** 2 for a, b in zip(p, y)) / 4)
    assert abs(got["identity_residual"]) <= 1e-12
    assert got["auroc"] == 0.625
    assert d.metrics([0.2], [0], [0])["auroc"] is None
    assert d.metrics([0.5], [1], [0])["accepted_error"] is None
    with pytest.raises(ValueError):
        d.metrics([], [], [])
    with pytest.raises(ValueError):
        d.metrics([float("nan")], [0], [0])


def test_authentication_and_independent_branches(tmp_path, monkeypatch):
    """SCENARIO-REPORT-9732-V822: missing files differ from measured zero."""
    absent = d.inspect(tmp_path)
    assert all(not b["available"] for b in absent["branches"].values())
    assert absent["checks"][0]["observed"] == "missing_file"
    assert d.reduce(absent)["static_audit_complete_score"] == 0
    path = tmp_path / "upstream.json"
    path.write_text(json.dumps({"ready": 0}))
    monkeypatch.setattr(
        d, "PINS", {"admission": ("upstream.json", d.ref(path)["sha256"], ["ready"])}
    )
    assert d.inspect(tmp_path)["checks"][-1]["observed"] == 0
    path.write_text("{}")
    assert not d.inspect(tmp_path)["checks"][0]["passed"]


@pytest.fixture(scope="module")
def work():
    return d.inspect(d.ROOT)


def test_primary_recomputation_and_branch_isolation(work):
    """REQ-REPORT-9732-V822: every headline comes from original paired rows."""
    assert all(b["available"] for b in work["branches"].values())
    result = d.reduce(work)
    assert result["static_audit_complete_score"] == 1
    assert result["learning_audit_complete_score"] == 1
    assert result["recovery_exact"] is True
    assert result["entropy_reference_complete_score"] == 1
    assert len(result["static_bounds"]) == 2
    assert len(result["learning_bounds"]) == 7
    assert len(result["entropy_bounds"]) == 3
    assert all(abs(r["identity_residual"]) <= 1e-12 for r in result["brier_components"])
    assert {r["gauge"] for r in result["gauge_rows"]} == {"original", "constant", "alternating"}
    assert len(result["entropy_reference_rows"]) == 300
    assert result["effective_support"] == {
        "static_qids": 100,
        "future_qids": 40,
        "retention_qids": 100,
        "streams": 10,
    }
    reduced = deepcopy(work)
    reduced["branches"]["static"]["available"] = False
    assert d.reduce(reduced)["learning_audit_complete_score"] == 1
    reduced["branches"]["learning"]["available"] = False
    assert d.reduce(reduced)["static_audit_complete_score"] == 0


def test_bootstrap_control_and_reselection():
    """SCENARIO-REPORT-9518-V812: positive paired differences and null controls."""
    a = np.full((4, 3), 0.2)
    y = np.zeros((4, 3))
    got = d.static_bootstrap(a, a + 0.1, y)
    assert got["lower"] > 0
    assert got["half_coverage_difference"] == 0
    assert d.static_bootstrap(a, a, y)["lower"] == 0


def test_secondary_controls_and_missing_authority(work):
    """SCENARIO-REPORT-9732-SLICES: secondary branches never change primary gates."""
    from carnot.reporting import decision_audit_slices_v822 as s

    result = d.reduce(work)
    assert result["label_ambiguity_rows"]
    assert result["spline_support_rows"]
    assert result["conformal_risk_rows"]
    assert result["ca_ocrc_audit_rows"]
    assert all(r["non_interfering"] for r in result["v822_audit_slices"])
    assert any("NeSySy" in r["name"] for r in result["deferred_reference_leads"])
    assert s.shadow_risk([dict(value=0.1, y=1, queried=False, pi_i=0)])["ipw_risk"] is None
    assert s.shadow_risk([dict(value=0.1, y=1, queried=True, pi_i=0.5)])[
        "ipw_risk"
    ] == pytest.approx(1.62)
    copied = deepcopy(work)
    for b in ["ambiguity", "deferral", "conformal"]:
        copied["branches"][b]["available"] = False
    other = d.reduce(copied)
    assert other["energy_increment_score"] == result["energy_increment_score"]
    assert other["learning_signal_score"] == result["learning_signal_score"]
    assert not other["label_ambiguity_rows"]
    assert not other["conformal_risk_rows"]


def test_publication_replay_tampering_and_cli(work, tmp_path, monkeypatch):
    """SCENARIO-REPORT-9732-VALIDATION: replay rejects edited scores and source bytes."""
    from carnot.reporting import decision_audit_runner_v822 as runner

    monkeypatch.setattr(runner, "qualify", lambda raw: ([], {}))
    monkeypatch.setattr(
        runner,
        "health",
        lambda raw: dict(
            ran=[], passed=[], failed=[], timeouts=[], wall_time_s=0, affects_gate=False
        ),
    )
    monkeypatch.setattr(runner, "terminal", lambda path, raw: dict(passed=True))
    output = tmp_path / (d.NAME + ".json")
    assert runner.main(["--date", "20261202", "--output", str(output)]) == 0
    value = json.loads(output.read_bytes())
    assert value["required_checks_passed"] is False
    assert value["verdict_class"] == "blocked"
    assert runner.replay(output)["passed"]
    value["energy_increment_score"] = 1
    output.write_text(json.dumps(value))
    with pytest.raises(ValueError, match="reduction_drift"):
        runner.replay(output)
    assert runner.main(["--replay", str(output)]) == 1
    with pytest.raises(SystemExit):
        runner.main(["--date", "20260101"])


def test_qualification_manifest_and_coverage(tmp_path, monkeypatch):
    """SCENARIO-REPORT-9732-VALIDATION: exact owned paths, logs and measured lines govern readiness."""
    from carnot.reporting import decision_audit_runner_v822 as r

    class Tracer:
        def __init__(self, *args, **kwargs):
            pass

        def combine(self, **kwargs):
            pass

        def set_option(self, *args):
            pass

        def load(self):
            pass

        def save(self):
            (tmp_path / ".coverage").write_text("coverage")

        def json_report(self, **kwargs):
            Path(kwargs["outfile"]).write_text("{}")
            return 100.0

        def analysis2(self, path):
            return path, [1], [], [], ""

    def fake_run(name, argv, logs, **kwargs):
        logs.mkdir(parents=True, exist_ok=True)
        stdout = logs / (name + ".stdout")
        stderr = logs / (name + ".stderr")
        stdout.write_text("checked")
        stderr.write_text("")
        return dict(
            name=name,
            argv=argv,
            exit_code=0,
            timed_out=False,
            duration_s=0,
            stdout_path=str(stdout),
            stdout_sha256=d.ref(stdout)["sha256"],
            stderr_path=str(stderr),
            stderr_sha256=d.ref(stderr)["sha256"],
        )

    monkeypatch.setattr(r, "Coverage", Tracer)
    monkeypatch.setattr(r, "run", fake_run)
    receipts, coverage = r.qualify(tmp_path)
    assert coverage["complete"]
    assert r.validation_ok(receipts, coverage)
    assert not r.validation_ok([], coverage)
    receipts[0]["stdout_sha256"] = "tampered"
    assert not r.validation_ok(receipts, coverage)
    del receipts[0]["stdout_path"]
    assert not r.validation_ok(receipts, coverage)
    assert r.health(tmp_path)["affects_gate"] is False
    assert r.terminal(tmp_path / "candidate.json", tmp_path)["passed"]


def test_private_outside_checkout_cli_and_tamper(work, tmp_path, monkeypatch):
    """SCENARIO-REPORT-9732-VALIDATION: real child replay works without PYTHONPATH."""
    import os
    import subprocess
    from carnot.reporting import decision_audit_runner_v822 as r

    monkeypatch.setattr(r, "qualify", lambda raw: ([], {}))
    monkeypatch.setattr(
        r,
        "health",
        lambda raw: dict(
            ran=[], passed=[], failed=[], timeouts=[], wall_time_s=0, affects_gate=False
        ),
    )
    monkeypatch.setattr(r, "terminal", lambda path, raw: dict(passed=True))
    output = tmp_path / (d.NAME + ".json")
    assert r.main(["--output", str(output)]) == 0
    env = dict(os.environ)
    env.pop("PYTHONPATH", None)
    cmd = [str(d.ROOT / ".venv/bin/python"), str(d.ROOT / d.CLI), "--replay", str(output)]
    child = subprocess.run(cmd, cwd=tmp_path, env=env, capture_output=True, text=True, timeout=120)
    assert child.returncode == 0, child.stdout + child.stderr
    value = json.loads(output.read_bytes())
    value["static_bounds"][0]["lower"] += 1
    output.write_text(json.dumps(value))
    child = subprocess.run(cmd, cwd=tmp_path, env=env, capture_output=True, text=True, timeout=120)
    assert child.returncode == 1
    assert "reduction_drift" in child.stdout


def test_failed_custody_and_invalid_support(work, tmp_path, monkeypatch):
    """REQ-REPORT-9732-V822: rehashed refs, source drift and empty CDF cannot qualify."""
    path = tmp_path / "authority.json"
    path.write_text(
        json.dumps(
            dict(
                ready=1,
                bad_reference=dict(path=str(tmp_path / "missing.json"), sha256="sha256:bad"),
            )
        )
    )
    monkeypatch.setattr(
        d, "PINS", dict(admission=("authority.json", d.ref(path)["sha256"], ["ready"]))
    )
    result = d.inspect(tmp_path)
    assert result["checks"][-1]["artifact_field"] == "transitive_references"
    assert not result["branches"]["admission"]["available"]
    bad = deepcopy(work)
    bad["branches"]["static"]["value"]["prediction_seal"] = "wrong"
    with pytest.raises(ValueError, match="static_seal_drift"):
        d.static_reduce(bad, {})
    with pytest.raises(ValueError, match="empty_entropy_reference"):
        d.entropy_reduce([], [], {})


def test_hash_failure_controls(work, tmp_path, monkeypatch):
    """SCENARIO-REPORT-9732-VALIDATION: changed code and original source are rejected."""
    from carnot.reporting import decision_audit_runner_v822 as r

    out = tmp_path / "copy.json"
    source = tmp_path / "source.json"
    dpath = tmp_path / "authority.json"
    dpath.write_text(
        json.dumps(
            dict(ready=1, reducer_reference=dict(path=str(tmp_path / "missing.py"), sha256="wrong"))
        )
    )
    monkeypatch.setattr(
        d, "PINS", dict(admission=("authority.json", d.ref(dpath)["sha256"], ["ready"]))
    )
    assert "reducer_hash" in d.inspect(tmp_path)["checks"][-1]["observed"]
    dpath.write_text(
        json.dumps(
            dict(ready=1, work_reference=dict(path=str(tmp_path / "missing.json"), sha256="wrong"))
        )
    )
    monkeypatch.setattr(
        d, "PINS", dict(admission=("authority.json", d.ref(dpath)["sha256"], ["ready"]))
    )
    assert "reference_hash" in d.inspect(tmp_path)["checks"][-1]["observed"]
    source.write_text(json.dumps(work))
    value = dict(
        work_reference=d.ref(source),
        code_config_hashes=[dict(path=str(tmp_path / "missing.py"), sha256="wrong")],
    )
    out.write_text(json.dumps(value))
    monkeypatch.setattr(d, "inspect", lambda root: work)
    with pytest.raises(ValueError, match="code_drift"):
        r.replay(out)
    monkeypatch.setattr(d, "inspect", lambda root: {})
    with pytest.raises(ValueError, match="source_drift"):
        r.replay(out)
