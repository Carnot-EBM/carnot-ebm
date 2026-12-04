"""REQ-REPORT-9799-AUTH/FIT/CAL/SEAL/GATES: prospective binary energy heads."""

from copy import deepcopy
import json
from pathlib import Path
import runpy
import sys

import numpy as np
import pytest
from scipy.optimize._numdiff import approx_derivative

from carnot.reporting import prospective_contrastive_energy_9799 as c
from carnot.reporting.halueval_general_cohort_9763 import protocol


@pytest.fixture
def evidence(tmp_path, monkeypatch):
    """Create a public cohort and an evaluator whose TEST targets cannot decode."""
    rng = np.random.default_rng(12)
    rows, labels = [], []
    names = protocol()
    for i in range(900):
        role = "TRAIN450" if i < 450 else "CAL150" if i < 600 else "TEST300"
        local = rng.normal(size=16)
        probability = rng.normal(size=14)
        local[0] = probability[0] = np.log1p(i % 30 + 1)
        rows.append(
            dict(
                item_id=f"halueval/general:{i}",
                static_role=role,
                selection_order=i,
                answer_tokens=i % 30 + 1,
                features=dict(
                    localized_contrastive_energy=local.tolist(),
                    probability_length_rich=probability.tolist(),
                    raw_energy=[float(local[0]), float(local[1]), float(local[7]), 0.0],
                ),
            )
        )
        labels.append(
            dict(
                item_id=rows[-1]["item_id"],
                label=int(local[1] + rng.normal() > 0) if i < 600 else "FORBIDDEN_TEST_VALUE",
                span_count=0,
            )
        )

    def save(name, value):
        return c.write(tmp_path / name, value)

    public = save(
        "public.json", dict(rows=[{k: v for k, v in r.items() if k != "features"} for r in rows])
    )
    prot = save("protocol.json", names)
    seal = save("seal.json", dict(public_roster_reference=public, protocol_reference=prot))
    vault = save("evaluator_labels.json", dict(rows=labels))
    cohort = save(
        "cohort.json",
        dict(
            cohort_authority_ready_score=1,
            independent_cohort_verified=True,
            preregistered_protocol=names,
            evaluator_label_reference=vault,
            public_roster_reference=public,
            seal_reference=seal,
        ),
    )
    contract = save(
        "contract.json", dict(contract_ready_score=1, retained_exp9763_reference=cohort)
    )
    view = save(
        "static.json",
        dict(
            feature_names={
                k: names[k] for k in ["localized_contrastive_energy", "probability_length_rich"]
            }
            | {
                "raw_energy": [
                    "log1p_answer_length",
                    "mean_marginal_energy",
                    "mean_absolute_spill",
                    "no_adjacent_pair",
                ]
            },
            splits={role: [r for r in rows if r["static_role"] == role] for role in c.ROLES},
        ),
    )
    admission = save(
        "admission.json",
        dict(
            admission_ready_score=1,
            label_access_count=0,
            admitted_question_count=900,
            static_feature_view_reference=view,
            source_references=[cohort],
        ),
    )
    monkeypatch.setattr(
        c,
        "PINS",
        {
            str(Path(r["path"]).relative_to(tmp_path)): r["sha256"]
            for r in [contract, cohort, admission]
        },
    )
    return tmp_path, rows, vault


def test_source_and_restricted_labels(evidence, monkeypatch):
    """SCENARIO-REPORT-9799-AUTH: TEST scalar bytes are never sliced or decoded."""
    root, rows, vault = evidence
    original = c.mmap.mmap
    slices = []

    class Guard:
        def __init__(self, *a, **kw):
            self.memory = original(*a, **kw)

        def __enter__(self):
            return self

        def __exit__(self, *a):
            self.memory.close()

        def find(self, *args):
            return self.memory.find(*args)

        def __getitem__(self, key):
            value = self.memory[key]
            slices.append(value)
            assert value in [b"0", b"1"]
            return value

    monkeypatch.setattr(c.mmap, "mmap", Guard)
    work = c.source(root)
    assert len(work["labels"]) == len(slices) == 600
    assert work["label_access_roles"] == ["TRAIN450", "CAL150"]
    assert not work["test300_labels_accessed"]
    assert work["label_access_item_ids"] == [r["item_id"] for r in rows[:600]]
    with pytest.raises(ValueError):
        c.read(vault)
    with pytest.raises(ValueError):
        c.read(dict(vault, sha256="bad"))
    with pytest.raises(ValueError):
        c.training_labels(dict(vault, sha256="bad"), rows)


@pytest.mark.parametrize(
    "mutation",
    ["duplicate", "role", "nan", "names", "roster", "upstream", "protocol", "seal", "source"],
)
def test_source_rejects_drift(evidence, mutation):
    """SCENARIO-REPORT-9799-AUTH: evidence changes fail before label projection."""
    root, _, _ = evidence
    if mutation == "source":
        (root / "cohort.json").write_text("{}")
    else:
        path = root / "static.json"
        data = json.loads(path.read_text())
        if mutation == "duplicate":
            data["splits"]["TRAIN450"][1]["item_id"] = data["splits"]["TRAIN450"][0]["item_id"]
        if mutation == "role":
            data["splits"]["TRAIN450"][0]["static_role"] = "TEST300"
        if mutation == "nan":
            data["splits"]["TRAIN450"][0]["features"]["raw_energy"][0] = float("nan")
        if mutation == "names":
            data["feature_names"]["localized_contrastive_energy"].reverse()
        if mutation == "roster":
            data["splits"]["TRAIN450"][0]["answer_tokens"] += 1
        if mutation in ["upstream", "protocol", "seal"]:
            path = root / "cohort.json"
            data = json.loads(path.read_text())
            if mutation == "upstream":
                data["cohort_authority_ready_score"] = 0
            if mutation == "protocol":
                data["preregistered_protocol"]["fit"]["maxiter"] = 1
            if mutation == "seal":
                data["seal_reference"]["sha256"] = "bad"
        reference = c.write(path, data)
        if path.name == "cohort.json":
            c.PINS["cohort.json"] = reference["sha256"]
        else:
            p = root / "admission.json"
            a = json.loads(p.read_text())
            a["static_feature_view_reference"] = reference
            c.PINS["admission.json"] = c.write(p, a)["sha256"]
    with pytest.raises(ValueError):
        c.source(root)


@pytest.mark.parametrize("kind", ["missing", "duplicate", "invalid"])
def test_label_faults(evidence, kind):
    """SCENARIO-REPORT-9799-AUTH: only unique binary approved targets are legal."""
    root, rows, vault = evidence
    v = json.loads(Path(vault["path"]).read_text())
    if kind == "missing":
        v["rows"].pop(0)
    if kind == "duplicate":
        v["rows"].append(v["rows"][0])
    if kind == "invalid":
        v["rows"][0]["label"] = 2
    vault = c.write(root / "evaluator_labels.json", v)
    with pytest.raises(ValueError):
        c.training_labels(vault, rows)


def test_objective_gradients():
    """SCENARIO-REPORT-9799-FIT: independent finite differences cover both nonlinear heads."""
    phi = np.column_stack((np.ones(12), np.random.default_rng(3).normal(size=(12, 3))))
    y = np.arange(12) % 2
    for fun, theta in [
        (c.tsl, np.linspace(-0.2, 0.2, 5)),
        (c.svgp_objective, np.linspace(-0.2, 0.2, 12)),
    ]:
        loss, gradient = fun(theta, phi, y)
        numerical = approx_derivative(lambda t: fun(t, phi, y)[0], theta).ravel()
        assert np.isfinite(loss)
        np.testing.assert_allclose(gradient, numerical, atol=2e-7, rtol=2e-6)


def test_fit_replay_and_isolation(evidence):
    """SCENARIO-REPORT-9799-FIT/CAL/SEAL: frozen parameters reproduce every probability."""
    root, _, _ = evidence
    work = c.source(root)
    data = c.fit(work)
    assert list(data["heads"]["heads"]) == c.ARMS
    assert len(data["predictions"]) == 900
    assert all(len(r["arms"]) == 8 for r in data["predictions"])
    for arm, head in data["heads"]["heads"].items():
        prediction, spread = c.score(head, work["rows"])
        np.testing.assert_array_equal(
            prediction, [r["arms"][arm]["probability"] for r in data["predictions"]]
        )
        assert np.all(spread > 0)
        assert head["calibration"]["conformal_n"] == 75
        assert head["calibration"]["conformal_rank"] == 69
    changed = deepcopy(work)
    changed["rows"][899]["features"]["localized_contrastive_energy"][1] += 100
    again = c.fit(changed)
    assert again["heads"] == data["heads"]
    assert again["predictions"][:899] == data["predictions"][:899]
    assert again["predictions"][899] != data["predictions"][899]
    assert c.float_hex([0.1, -0.0]) == [(0.1).hex(), (-0.0).hex()]
    assert c.float_hex(dict(a=1)) == dict(a=1)
    bad = deepcopy(work)
    bad["labels"][work["rows"][899]["item_id"]] = 0
    with pytest.raises(ValueError):
        c.fit(bad)


def test_calibration_edges():
    """SCENARIO-REPORT-9799-CAL: finite-sample ranks, boundaries and descriptive diagnostics."""
    assert c.conformal_radius(np.array([0.1]), 0.01) == (None, 2)
    assert c.conformal_radius(np.arange(9) / 10, 0.1) == (0.8, 9)
    assert c.decision(0.1, 0, 0.4) == "accept"
    assert c.decision(0.9, 0.6, 1) == "reject"
    assert c.decision(0.1, 0, 0.8) == "abstain"
    assert c.decision(0.5, 0.1, 0.9) == "abstain"
    assert c.metrics(np.zeros(4), np.full(4, 0.2))["auroc"] is None
    assert c.separability(np.zeros(4), np.full(4, 0.2))["max_survival_gap"] is None
    result = c.separability(np.array([0, 1, 0, 1]), np.array([0.1, 0.9, 0.8, 0.2]))
    assert result["max_survival_gap"] == 1
    assert result["separable_on_calibration"]
    knots = np.r_[np.repeat(-3.0, 3), np.linspace(-3, 3, 9), np.repeat(3.0, 3)]
    basis = c.basis(np.array([-10.0, 0.0, 10.0]), knots)
    np.testing.assert_allclose(basis[:, 1:].sum(1), 1)


def test_seal_and_tamper(evidence, tmp_path, monkeypatch):
    """SCENARIO-REPORT-9799-SEAL: refit replay rejects attacker-rehashed claims."""
    root, _, _ = evidence
    work = c.source(root)
    data = c.fit(work)
    checks = [dict(name=n, passed=True) for n in c.REQUIRED]
    coverage = dict(percent_covered=100.0, excluded=0, missing=0)
    phases = dict(fit_complete=0.1)
    metadata = c.metadata("20261204", phases)
    refs = c.seal(data, tmp_path / "output", metadata)
    assert c.read(refs["prediction_seal_reference"])["test_item_count"] == 300
    value = c.build(
        work, data, refs, checks, coverage, dict(affects_gate=False), root, "20261204", 1.0, phases
    )
    path = root / "result.json"
    c.publish(path, value)
    assert c.replay(path)["passed"]
    for key, v in [
        ("test300_labels_accessed", True),
        ("target_model", "bad"),
        ("static_predictions_ready_score", 0),
        ("train_cal_diagnostics", {}),
        ("rows", []),
    ]:
        altered = dict(value, **{key: v})
        c.publish(path, altered)
        assert not c.replay(path)["passed"]
    c.publish(path, value)
    head_path = Path(refs["fitted_heads_reference"]["path"])
    h = json.loads(head_path.read_text())
    h["heads"]["prevalence"]["bias"] += 0.1
    altered = dict(value, fitted_heads_reference=c.write(head_path, h))
    c.publish(path, altered)
    assert not c.replay(path)["passed"]
    assert not c.replay(root / "missing")["passed"]
    assert c.ready(data, checks, coverage) == 1
    assert c.ready(data, checks[:-1], coverage) == 0
    assert c.ready(data, checks, dict(coverage, excluded=1)) == 0
    checks[0]["passed"] = False
    assert c.ready(data, checks, coverage) == 0


def test_qualification_and_health(tmp_path, monkeypatch):
    """SCENARIO-REPORT-9799-GATES: executed receipts, AST inventory and bounded health."""
    commands = []

    def command(name, argv, raw, timeout):
        raw.mkdir(parents=True, exist_ok=True)
        p = raw / (name + ".stdout")
        p.write_text("FAILED historical::case\n")
        commands.append((name, argv, timeout))
        return dict(
            name=name,
            passed=True,
            timed_out=False,
            wall_time_s=0.1,
            stdout_reference=c.ref(p),
            stderr_reference=c.ref(p),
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
    assert coverage["percent_covered"] == 100
    assert not next(r for r in checks if r["name"] == "zero_preexisting_importers")["passed"]
    assert "tests/python/test_existing.py" in commands[0][1]
    monkeypatch.setattr(Cov, "analysis2", lambda self, path: (path, [], [], [], ""))
    assert c.qualify(tmp_path)[1]["percent_covered"] == 0
    health = c.health_run(tmp_path)
    assert health["passed"] and not health["affects_gate"]

    def failed(*args):
        return dict(command(*args), passed=False, timed_out=True)

    monkeypatch.setattr(c, "command", failed)
    health = c.health_run(tmp_path)
    assert health["failed"] and health["timeouts"] and health["failure_details"]
    assert commands[-1][-1] == 600


def test_main_and_script(evidence, tmp_path, monkeypatch):
    """SCENARIO-REPORT-9799-GATES/SEAL: both CLI modes and terminal readiness outcomes."""
    root, _, _ = evidence
    work = c.source(root)
    data = c.fit(work)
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
    monkeypatch.setattr(c, "replay", lambda p: dict(passed=True))

    def command(name, argv, raw, timeout):
        return dict(name=name, passed=True)

    monkeypatch.setattr(c, "command", command)
    monkeypatch.setattr(c, "verifier_check", lambda r: r)
    out = tmp_path / "final.json"
    assert c.main(["--output", str(out), "--raw", str(tmp_path / "raw")]) == 0
    value = json.loads(out.read_text())
    assert value["static_predictions_ready_score"] == 1
    assert value["gate_policy"] == c.POLICY
    assert c.main(["--verify", str(out)]) == 0
    monkeypatch.setattr(c, "replay", lambda p: dict(passed=False))
    assert c.main(["--verify", str(out)]) == 1
    with pytest.raises(SystemExit):
        c.main(["--date", "bad"])
    monkeypatch.setattr(c, "command", lambda name, *a: dict(name=name, passed=False))
    assert c.main(["--output", str(out), "--raw", str(tmp_path / "raw2")]) == 1
    assert json.loads(out.read_text())["honest_verdict"] == "complete_null_v828_prospective_static"
    monkeypatch.setattr(c, "main", lambda *a: 0)
    monkeypatch.setattr(sys, "argv", [c.CLI])
    with pytest.raises(SystemExit) as ex:
        runpy.run_path(str(c.ROOT / c.CLI), run_name="__main__")
    assert ex.value.code == 0
