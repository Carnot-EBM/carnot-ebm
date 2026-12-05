"""REQ-REPORT-9812-AUTH/FIT/CAL/SEAL/GATES: prospective dialogue floor."""

from copy import deepcopy
import json
from pathlib import Path
import runpy
import sys

import numpy as np
import pytest
from scipy.optimize._numdiff import approx_derivative

from carnot.reporting import dialogue_prospective_energy_9812 as c
from carnot.reporting.halueval_dialogue_cohort_9804 import protocol


@pytest.fixture
def evidence(tmp_path, monkeypatch):
    """Use forbidden TEST scalar text so accidentally decoding it cannot succeed."""
    rng = np.random.default_rng(23)
    rows, targets = [], []
    for i in range(900):
        energy, probability = rng.normal(size=16), rng.normal(size=14)
        energy[0] = probability[0] = np.log1p(i % 30 + 1)
        energy[-1] = 2.0
        rows.append(
            dict(
                item_id=f"halueval/dialogue:{i}",
                selection_order=i,
                static_role=c.ROLES[0 if i < 450 else 1 if i < 600 else 2],
                answer_token_count=i % 30 + 1,
                features={
                    c.PRIMARY: energy.tolist(),
                    c.CONTROL: probability.tolist(),
                    "raw_energy": [float(energy[0]), float(energy[1]), float(energy[7]), 0.0],
                },
            )
        )
        targets.append(
            dict(
                item_id=rows[-1]["item_id"],
                label=int(energy[1] + rng.normal() > 0) if i < 600 else "FORBIDDEN",
                span_count=0,
            )
        )

    def save(name, value):
        return c.write(tmp_path / name, value)

    public = save(
        "public.json", dict(rows=[{k: v for k, v in r.items() if k != "features"} for r in rows])
    )
    prot = save("protocol.json", protocol())
    seal = save("seal.json", dict(public_roster_reference=public, protocol_reference=prot))
    vault = save("evaluator_labels.json", dict(rows=targets))
    cohort = save(
        "cohort.json",
        dict(
            dialogue_cohort_authority_ready_score=1,
            preregistered_protocol=protocol(),
            evaluator_labels_reference=vault,
            public_roster_reference=public,
            seal_reference=seal,
        ),
    )
    view = save(
        "static.json",
        dict(
            feature_names={
                c.PRIMARY: protocol()[c.PRIMARY],
                c.CONTROL: protocol()[c.CONTROL],
                "raw_energy": c.LEGACY_NAMES,
            },
            splits={role: [r for r in rows if r["static_role"] == role] for role in c.ROLES},
        ),
    )
    admission = save(
        "admission.json",
        dict(
            dialogue_admission_ready_score=1,
            label_access_count=0,
            admitted_question_count=900,
            static_feature_view_reference=view,
            source_references=[cohort],
        ),
    )
    frozen = {}
    for name, groups, n in [
        (c.PRIMARY, [c.PRIMARY], 16),
        ("combined_rich", [c.PRIMARY, c.CONTROL], 30),
    ]:
        frozen[name] = dict(
            kind="linear",
            feature_groups=groups,
            mean=[0.0] * n,
            std=[1.0] * n,
            weights=np.linspace(-0.1, 0.1, n).tolist(),
            bias=-0.3,
            calibration=dict(temperature=2.0, platt_slope=1.0, platt_intercept=0.0),
            parameter_count=n + 1,
        )
    headref = save("general_heads.json", dict(heads=frozen))
    general = save(
        "general.json", dict(static_predictions_ready_score=1, fitted_heads_reference=headref)
    )
    monkeypatch.setattr(
        c, "PINS", {Path(r["path"]).name: r["sha256"] for r in [cohort, admission, general]}
    )
    return tmp_path, rows, vault


def test_authorized_scalar_slices(evidence, monkeypatch):
    """SCENARIO-REPORT-9812-AUTH: only 600 one-byte targets can leave the vault."""
    root, rows, vault = evidence
    original, slices, searches = c.mmap.mmap, [], []

    class Guard:
        def __init__(self, *args, **kwargs):
            self.memory = original(*args, **kwargs)

        def __enter__(self):
            return self

        def __exit__(self, *args):
            self.memory.close()

        def find(self, token, *args):
            if token.startswith(b'"item_id"'):
                searches.append(token)
                assert not any(json.dumps(r["item_id"]).encode() in token for r in rows[600:])
            return self.memory.find(token, *args)

        def __getitem__(self, key):
            value = self.memory[key]
            slices.append(value)
            assert len(value) == 1
            return value

    monkeypatch.setattr(c.mmap, "mmap", Guard)
    work = c.source(root)
    assert len(work["labels"]) == 600
    assert len([v for v in slices if v in [b"0", b"1"]]) == 600
    assert work["label_access_item_ids"] == [r["item_id"] for r in rows[:600]]
    assert work["test300_labels_accessed"] is False
    assert work["test_label_access_count"] == 0
    assert searches
    with pytest.raises(ValueError):
        c.read(vault)
    with pytest.raises(ValueError):
        c.training_labels(dict(vault, sha256="bad"), rows)
    with pytest.raises(ValueError):
        c.read(dict(path=str(root / "public.json"), sha256="bad"))


@pytest.mark.parametrize("fault", ["missing", "duplicate", "invalid", "missing_scalar"])
def test_label_faults(evidence, fault):
    """SCENARIO-REPORT-9812-AUTH: malformed authorized scalars fail closed."""
    root, rows, vault = evidence
    data = json.loads(Path(vault["path"]).read_bytes())
    if fault == "missing":
        data["rows"].pop(0)
    elif fault == "duplicate":
        data["rows"].append(data["rows"][0])
    elif fault == "invalid":
        data["rows"][0]["label"] = 10
    else:
        del data["rows"][0]["label"]
    with pytest.raises(ValueError):
        c.training_labels(c.write(root / "evaluator_labels.json", data), rows)


@pytest.mark.parametrize(
    "fault", ["duplicate", "role", "nan", "names", "roster", "upstream", "protocol", "source"]
)
def test_source_drift(evidence, fault):
    """SCENARIO-REPORT-9812-AUTH: public drift is rejected before vault projection."""
    root, _, _ = evidence
    if fault == "source":
        (root / "cohort.json").write_text("{}")
    else:
        path = root / "static.json"
        data = json.loads(path.read_bytes())
        row = data["splits"]["TRAIN450"][0]
        if fault == "duplicate":
            data["splits"]["TRAIN450"][1]["item_id"] = row["item_id"]
        elif fault == "role":
            row["static_role"] = "TEST300"
        elif fault == "nan":
            row["features"][c.PRIMARY][1] = float("nan")
        elif fault == "names":
            data["feature_names"][c.PRIMARY].reverse()
        elif fault == "roster":
            row["answer_token_count"] += 1
        else:
            path = root / "cohort.json"
            data = json.loads(path.read_bytes())
            if fault == "upstream":
                data["dialogue_cohort_authority_ready_score"] = 0
            else:
                data["preregistered_protocol"]["fit"]["maxiter"] = 1
        reference = c.write(path, data)
        if path.name == "cohort.json":
            c.PINS[path.name] = reference["sha256"]
        else:
            admission = json.loads((root / "admission.json").read_bytes())
            admission["static_feature_view_reference"] = reference
            c.PINS["admission.json"] = c.write(root / "admission.json", admission)["sha256"]
    with pytest.raises(ValueError):
        c.source(root)


def test_gradients_and_boundaries():
    """SCENARIO-REPORT-9812-FIT/CAL: derivatives and inclusive cuts match independent calculations."""
    rng = np.random.default_rng(3)
    phi = rng.normal(size=(12, 4))
    y, residual = np.arange(12) % 2, np.full(12, 0.2)
    theta = np.linspace(-0.2, 0.2, 9)
    loss, gradient = c.svgp_objective(theta, phi, residual, y)
    numerical = approx_derivative(lambda t: c.svgp_objective(t, phi, residual, y)[0], theta).ravel()
    assert np.isfinite(loss)
    np.testing.assert_allclose(gradient, numerical, atol=2e-7)
    coefficients = np.linspace(-0.2, 0.2, 5)
    np.testing.assert_allclose(
        c.tsl(coefficients, phi, y)[1],
        approx_derivative(lambda t: c.tsl(t, phi, y)[0], coefficients).ravel(),
        atol=2e-7,
    )
    assert [c.decision(p) for p in [0.0, 0.1, 0.1000001, 0.8999999, 0.9, 1.0]] == [
        "accept",
        "accept",
        "abstain",
        "abstain",
        "reject",
        "reject",
    ]
    assert c.temperature(np.zeros(12), y)[0] == 0.5
    assert c.metrics(np.zeros(4), np.full(4, 0.2))["auroc"] is None
    assert c.float_hex(dict(a=[0.1, -0.0, 1])) == dict(a=[(0.1).hex(), (-0.0).hex(), 1])


def test_scrc_independent_arithmetic():
    """SCENARIO-REPORT-9812-CAL: maximum coverage selection, small-n limits and empty sets."""
    p = np.linspace(0.0, 1.0, 150)
    y = np.r_[np.zeros(100), np.ones(50)]
    result = c.scrc(p, y)
    assert len(result["grid"]) == 101
    for row in result["grid"]:
        accepted = p <= row["threshold"]
        n = int(accepted.sum())
        assert row["accepted_count"] == n
        bound = (
            min(1.0, float(y[accepted].mean()) + np.sqrt(np.log(101 / 0.05) / (2 * n)))
            if n
            else None
        )
        assert row["upper_risk"] == bound
    for alpha in [0.1, 0.2, 0.4]:
        legal = [r for r in result["grid"] if r["accepted_count"] and r["upper_risk"] <= alpha]
        target = result["targets"][str(alpha)]
        assert target["threshold"] == (
            min(legal, key=lambda r: (-r["accepted_count"], r["threshold"]))["threshold"]
            if legal
            else None
        )
    assert result["targets"]["0.1"]["threshold"] is None
    assert c.scrc(np.ones(150), np.ones(150))["targets"]["0.4"]["threshold"] is None
    assert c.scrc(np.ones(150), np.zeros(150))["grid"][0]["upper_risk"] is None
    assert c.scrc(np.zeros(150), np.zeros(150))["targets"]["0.4"]["threshold"] == 0.0


@pytest.fixture
def fitted(evidence):
    root, _, _ = evidence
    work = c.source(root)
    return work, c.fit(work)


def test_fit_and_export(fitted):
    """SCENARIO-REPORT-9812-FIT/SEAL: ten reproducible heads, fair features and exact frozen transfer."""
    work, data = fitted
    heads = data["heads"]["heads"]
    assert list(heads) == c.ARMS
    assert len(data["predictions"]) == 900
    assert all(len(r["arms"]) == 10 for r in data["predictions"])
    assert len(heads["combined_rich"]["weights"]) == 29
    assert heads[c.PRIMARY]["std"][-1] == 1.0
    assert data["heads"]["donor_item_ids"] == [
        work["rows"][i]["item_id"] for i in np.random.default_rng(9804).permutation(450)
    ]
    for arm, head in heads.items():
        p = c.score(head, work["rows"])
        np.testing.assert_array_equal(
            p, [r["arms"][arm]["probability"] for r in data["predictions"]]
        )
        assert head["scrc"]["calibration_role"] == "CAL150"
        assert set(head["scrc"]["targets"]) == {"0.1", "0.2", "0.4"}
        if arm in c.TRANSFERS:
            source = work["frozen_heads"][c.TRANSFERS[arm]]
            for key in ["weights", "bias", "mean", "std", "feature_groups"]:
                assert head[key] == source[key]
            assert head["calibration"]["temperature"] == source["calibration"]["temperature"]
            assert head["dialogue_fit_label_count"] == 0
        else:
            assert len(head["calibration"]["temperature_item_ids"]) == 150
    assert heads["svgp_kan_energy"]["inducing_points"]
    assert heads["kan_tsl_energy"]["degree"] == 3
    assert data["tecp_diagnostic_2509_00461"]["calibration_count"] == 150
    assert data["epr_hallufield_diagnostics"]["diagnostic_item_count"] == 600
    assert (
        data["kan_vs_linear_summary_2611_02856"]["arms"]["kan_tsl_energy"][
            "shared_input_parameters"
        ]
        == 17
    )


def test_fit_isolation(fitted):
    """SCENARIO-REPORT-9812-FIT: CAL targets cannot fit heads; TEST features cannot select parameters."""
    work, data = fitted
    changed = deepcopy(work)
    changed["rows"][899]["features"][c.PRIMARY][1] += 100.0
    again = c.fit(changed)
    assert again["heads"] == data["heads"]
    assert again["predictions"][:899] == data["predictions"][:899]
    assert again["predictions"][899] != data["predictions"][899]
    cal_changed = deepcopy(work)
    for row in work["rows"][450:600]:
        cal_changed["labels"][row["item_id"]] ^= 1
    recalibrated = c.fit(cal_changed)
    for arm in c.ARMS:
        for key, value in data["heads"]["heads"][arm].items():
            if key not in ["calibration", "scrc", "float64_hex"]:
                assert recalibrated["heads"]["heads"][arm][key] == value
    bad = deepcopy(work)
    bad["labels"][work["rows"][899]["item_id"]] = 0
    with pytest.raises(ValueError):
        c.fit(bad)


def test_optimizer_failure(fitted, monkeypatch):
    """SCENARIO-REPORT-9812-FIT: failed convergence cannot produce a sealed head."""
    from types import SimpleNamespace

    monkeypatch.setattr(c, "minimize", lambda *a, **kw: SimpleNamespace(success=False))
    with pytest.raises(ValueError, match="nonconvergence"):
        c.fit(fitted[0])


def test_seal_replay_and_tamper(fitted, tmp_path):
    """SCENARIO-REPORT-9812-SEAL: full refit rejects recomputed-hash claim and sidecar tampering."""
    work, data = fitted
    root = Path(work["root"])
    checks = [dict(name=n, passed=True) for n in c.REQUIRED]
    coverage = dict(percent_covered=100.0, excluded=0, missing=0)
    phases = dict(fit_complete=0.1)
    refs = c.seal(data, tmp_path / "output", c.metadata("20261205", phases))
    assert c.read(refs["prediction_seal_reference"])["predictions_per_item"] == 10
    value = c.build(
        work, data, refs, checks, coverage, dict(affects_gate=False), "20261205", 1.0, phases
    )
    path = root / "result.json"
    c.publish(path, value)
    assert c.replay(path)["passed"]
    assert c.ready(data, checks, coverage) == 1
    for key, altered in [
        ("test300_labels_accessed", True),
        ("target_model", "bad"),
        ("dialogue_static_predictions_ready_score", 0),
        ("train_cal_diagnostics", {}),
        ("rows", []),
    ]:
        c.publish(path, dict(value, **{key: altered}))
        assert not c.replay(path)["passed"]
    c.publish(path, value)
    blob = json.loads(path.read_bytes())
    blob["reproducibility_checksum"] = "bad"
    path.write_text(json.dumps(blob))
    assert not c.replay(path)["passed"]
    head_path = Path(refs["fitted_heads_reference"]["path"])
    head = json.loads(head_path.read_bytes())
    head["heads"]["prevalence"]["bias"] += 0.1
    c.publish(path, dict(value, fitted_heads_reference=c.write(head_path, head)))
    assert not c.replay(path)["passed"]
    assert not c.replay(root / "missing")["passed"]
    assert c.ready(data, checks[:-1], coverage) == 0
    assert c.ready(data, checks, dict(coverage, excluded=1)) == 0
    assert c.ready(data, checks, dict(coverage, missing=1)) == 0
    assert c.ready(data, checks, dict(coverage, percent_covered=99.0)) == 0
    checks[0]["passed"] = False
    assert c.ready(data, checks, coverage) == 0


def test_qualification_and_health(tmp_path, monkeypatch):
    """SCENARIO-REPORT-9812-GATES: actual AST importers join owned checks; health never gates."""
    calls = []

    def command(name, argv, raw, timeout):
        raw.mkdir(parents=True, exist_ok=True)
        path = raw / (name + ".stdout")
        path.write_text("FAILED historical::case\n")
        calls.append((name, argv, timeout))
        return dict(
            name=name,
            passed=True,
            timed_out=False,
            wall_time_s=0.1,
            stdout_reference=c.ref(path),
            stderr_reference=c.ref(path),
        )

    class Cov:
        def __init__(self, **kw):
            pass

        def load(self):
            pass

        def analysis2(self, path):
            return path, [1], [], [], ""

    monkeypatch.setattr(c, "command", command)
    monkeypatch.setattr(c, "Coverage", Cov)
    monkeypatch.setattr(c, "code_importers", lambda *a: ["tests/python/test_existing.py"])
    checks, coverage = c.qualify(tmp_path)
    assert coverage["percent_covered"] == 100.0
    assert not next(r for r in checks if r["name"] == "zero_preexisting_importers")["passed"]
    assert "tests/python/test_existing.py" in calls[0][1]
    monkeypatch.setattr(Cov, "analysis2", lambda self, p: (p, [], [], [], ""))
    assert c.qualify(tmp_path)[1]["percent_covered"] == 0.0
    health = c.health_run(tmp_path)
    assert health["passed"] and health["affects_gate"] is False

    def failed(*a):
        return dict(command(*a), passed=False, timed_out=True)

    monkeypatch.setattr(c, "command", failed)
    health = c.health_run(tmp_path)
    assert health["failed"] and health["timeouts"] and health["failure_details"]
    assert any(call[1][1:] == ["tests/python", "-q"] for call in calls)


def test_main_and_entrypoint(fitted, tmp_path, monkeypatch):
    """SCENARIO-REPORT-9812-GATES/SEAL: both readiness outcomes and CLI modes are exercised."""
    work, data = fitted
    checks = [dict(name=n, passed=True) for n in c.REQUIRED if n not in c.QA]
    monkeypatch.setattr(c, "source", lambda *a: deepcopy(work))
    monkeypatch.setattr(c, "fit", lambda *a: deepcopy(data))
    monkeypatch.setattr(
        c,
        "qualify",
        lambda *a: (deepcopy(checks), dict(percent_covered=100.0, excluded=0, missing=0)),
    )
    monkeypatch.setattr(
        c,
        "health_run",
        lambda *a: dict(
            ran=[], passed=[], failed=[], timeouts=[], wall_time_s=0.0, affects_gate=False
        ),
    )
    monkeypatch.setattr(c, "replay", lambda *a: dict(passed=True))
    monkeypatch.setattr(c, "command", lambda name, *a: dict(name=name, passed=True))
    monkeypatch.setattr(c, "verifier_check", lambda r: r)
    out = tmp_path / "final.json"
    assert c.main(["--output", str(out), "--raw", str(tmp_path / "raw")]) == 0
    value = json.loads(out.read_bytes())
    assert value["dialogue_static_predictions_ready_score"] == 1
    assert value["gate_policy"] == c.POLICY
    assert value["label_access_count"] == 600
    assert value["target_model"] == "not_applicable_no_model_load"
    times = list(value["phase_timings_s"].values())
    assert times == sorted(times)
    assert c.main(["--verify", str(out)]) == 0
    monkeypatch.setattr(c, "replay", lambda *a: dict(passed=False))
    assert c.main(["--verify", str(out)]) == 1
    with pytest.raises(SystemExit):
        c.main(["--date", "bad"])
    monkeypatch.setattr(c, "command", lambda name, *a: dict(name=name, passed=False))
    assert c.main(["--output", str(out), "--raw", str(tmp_path / "raw2")]) == 1
    assert (
        json.loads(out.read_bytes())["honest_verdict"]
        == "complete_null_v829_dialogue_prospective_static"
    )
    monkeypatch.setattr(c, "main", lambda *a: 0)
    monkeypatch.setattr(sys, "argv", [c.CLI])
    with pytest.raises(SystemExit) as status:
        runpy.run_path(str(c.ROOT / c.CLI), run_name="__main__")
    assert status.value.code == 0


def test_external_cli_rejects_missing_artifact(tmp_path):
    """SCENARIO-REPORT-9812-SEAL: direct script works without checkout cwd or PYTHONPATH."""
    import os
    import subprocess

    env = {k: v for k, v in os.environ.items() if k != "PYTHONPATH"}
    result = subprocess.run(
        [sys.executable, str(c.ROOT / c.CLI), "--verify", str(tmp_path / "missing.json")],
        cwd=tmp_path,
        env=env,
        text=True,
        capture_output=True,
        check=False,
    )
    assert result.returncode == 1
    assert json.loads(result.stdout.splitlines()[-1])["passed"] is False


def test_optimizer_heartbeat(evidence, monkeypatch, capsys):
    """SCENARIO-REPORT-9812-GATES: a virtual clock exercises progress without a latency assertion."""
    from types import SimpleNamespace

    work = c.source(evidence[0])
    ticks = iter(range(0, 100000, 31))
    monkeypatch.setattr(c, "time", SimpleNamespace(monotonic=lambda: float(next(ticks))))
    y = np.asarray([work["labels"][r["item_id"]] for r in work["rows"][:450]])
    head = c.train_head(c.PRIMARY, work["rows"], y, {})
    assert head["optimizer_success"]
    assert "optimizer_heartbeat" in capsys.readouterr().out


def test_terminal_label_scalar(evidence):
    """SCENARIO-REPORT-9812-AUTH: dialogue vault rows end immediately after the label field."""
    root, rows, vault = evidence
    data = json.loads(Path(vault["path"]).read_bytes())
    for row in data["rows"]:
        del row["span_count"]
    reference = c.write(root / "evaluator_labels.json", data)
    labels = c.training_labels(reference, rows)
    assert len(labels) == 600
    assert set(labels) == {row["item_id"] for row in rows[:600]}
    data["rows"][0]["label"] = 10
    with pytest.raises(ValueError):
        c.training_labels(c.write(root / "evaluator_labels.json", data), rows)
