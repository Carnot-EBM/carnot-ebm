"""REQ-REPORT-9825-AUTH/FIT/CAL/SEAL/GATES: isolated prospective QA fitting."""

from copy import deepcopy
import json
from pathlib import Path
import runpy
import sys

import numpy as np
import pytest
from scipy.integrate import quad
from scipy.stats import binom

from carnot.reporting import qa_prospective_energy_9825 as c


@pytest.fixture
def evidence(tmp_path, monkeypatch):
    """Seal public synthetic features without constructing any TEST outcome."""
    rng = np.random.default_rng(25)
    rows, public = [], []
    for i in range(900):
        e, p = rng.normal(size=16), rng.normal(size=14)
        e[0] = p[0] = np.log1p(i % 30 + 1)
        e[-1] = 2.0
        identity = f"halueval/qa:{i}"
        role = c.ROLES[0 if i < 450 else 1 if i < 600 else 2]
        row = dict(
            item_id=identity, static_role=role, selection_order=i, answer_token_count=i % 30 + 1
        )
        public.append(dict(row, source_row_id=str(i)))
        rows.append(
            dict(
                row,
                features={
                    c.PRIMARY: e.tolist(),
                    c.CONTROL: p.tolist(),
                    "raw_energy": [float(e[0]), float(e[1]), float(e[7]), 0.0],
                },
            )
        )
    roster = c.write(tmp_path / "public.json", dict(rows=public))
    prot = c.write(tmp_path / "protocol.json", c.qa.protocol())
    seal = c.write(
        tmp_path / "seal.json", dict(public_roster_reference=roster, protocol_reference=prot)
    )
    vault = dict(path=str(tmp_path / "evaluator_labels.json"), sha256=c.VAULT_SHA)
    cohort = c.write(
        tmp_path / "cohort.json",
        dict(
            qa_cohort_authority_ready_score=1,
            preregistered_protocol=c.qa.protocol(),
            public_roster_reference=roster,
            seal_reference=seal,
            evaluator_labels_reference=vault,
        ),
    )
    view = c.write(
        tmp_path / "view.json",
        dict(
            feature_names={
                c.PRIMARY: c.qa.protocol()[c.PRIMARY],
                c.CONTROL: c.qa.protocol()[c.CONTROL],
                "raw_energy": c.base.LEGACY_NAMES,
            },
            splits={r: [x for x in rows if x["static_role"] == r] for r in c.ROLES},
        ),
    )
    admission = c.write(
        tmp_path / "admission.json",
        dict(
            qa_admission_ready_score=1,
            label_access_count=0,
            admitted_question_count=900,
            static_feature_view_reference=view,
        ),
    )
    frozen = {}
    for arm, groups, n, drop in [
        (c.PRIMARY, [c.PRIMARY], 16, False),
        ("combined_rich", [c.PRIMARY, c.CONTROL], 29, True),
    ]:
        frozen[arm] = dict(
            kind="linear",
            feature_groups=groups,
            drop_shared_length=drop,
            mean=[0.0] * n,
            std=[1.0] * n,
            weights=np.linspace(-0.1, 0.1, n).tolist(),
            bias=-0.3,
            calibration=dict(temperature=2.0, platt_slope=1.0, platt_intercept=0.0),
            parameter_count=n + 1,
            scrc=dict(source_policy=True),
        )
    dialogue = c.write(tmp_path / "dialogue.json", dict(heads=frozen))
    general = c.write(tmp_path / "general.json", dict(heads=frozen))
    monkeypatch.setattr(
        c,
        "PINS",
        {
            k: (Path(v["path"]).name, v["sha256"])
            for k, v in dict(
                authority=cohort, admission=admission, dialogue=dialogue, general=general
            ).items()
        },
    )
    return tmp_path, rows


def test_label_isolation(evidence, monkeypatch):
    """SCENARIO-REPORT-9825-AUTH: never open vaults or derive any TEST labels."""
    root, rows = evidence
    original, observed = c.qa.polarity, []

    def derive(sid):
        observed.append(sid)
        assert int(sid) < 600
        return original(sid)

    monkeypatch.setattr(c.qa, "polarity", derive)
    work = c.source(root)
    assert observed == list(map(str, range(600)))
    assert len(work["labels"]) == 600
    assert work["test300_label_access_count"] == 0
    assert not (root / "evaluator_labels.json").exists()
    assert work["label_access_item_ids"] == [r["item_id"] for r in rows[:600]]
    with pytest.raises(ValueError, match="label"):
        c.read(dict(path=str(root / "evaluator_labels.json"), sha256="bad"))
    (root / "alias.json").symlink_to(root / "evaluator_labels.json")
    with pytest.raises(ValueError, match="label"):
        c.read(dict(path=str(root / "alias.json"), sha256="bad"))


@pytest.mark.parametrize(
    "fault",
    [
        "hash",
        "role",
        "duplicate",
        "names",
        "nan",
        "roster",
        "protocol",
        "upstream",
        "vault",
        "nonlinear",
    ],
)
def test_authentication_fails_closed(evidence, fault):
    """SCENARIO-REPORT-9825-AUTH: rehashed incompatible evidence cannot release labels."""
    root, _ = evidence
    file = (
        "cohort.json"
        if fault in ["protocol", "upstream", "vault"]
        else "dialogue.json"
        if fault == "nonlinear"
        else "view.json"
    )
    p = root / file
    d = json.loads(p.read_bytes())
    if fault == "hash":
        p.write_text("{}")
    else:
        if fault == "protocol":
            d["preregistered_protocol"]["fit"]["maxiter"] = 1
        elif fault == "upstream":
            d["qa_cohort_authority_ready_score"] = 0
        elif fault == "vault":
            d["evaluator_labels_reference"]["sha256"] = "bad"
        elif fault == "nonlinear":
            d["heads"][c.PRIMARY]["kind"] = "bad"
        elif fault == "names":
            d["feature_names"][c.PRIMARY].reverse()
        else:
            row = d["splits"]["TRAIN450"][0]
            if fault == "role":
                row["static_role"] = "TEST300"
            elif fault == "duplicate":
                d["splits"]["TRAIN450"][1]["item_id"] = row["item_id"]
            elif fault == "nan":
                row["features"][c.PRIMARY][1] = float("nan")
            else:
                row["answer_token_count"] += 1
        reference = c.write(p, d)
        if file in ["cohort.json", "dialogue.json"]:
            key = "authority" if file == "cohort.json" else "dialogue"
            c.PINS[key] = (file, reference["sha256"])
        else:
            a = json.loads((root / "admission.json").read_bytes())
            a["static_feature_view_reference"] = reference
            c.PINS["admission"] = ("admission.json", c.write(root / "admission.json", a)["sha256"])
    with pytest.raises(ValueError):
        c.source(root)


def test_exact_bounds_and_betting():
    """SCENARIO-REPORT-9825-CAL: compare exact tails and independent likelihood integrals."""
    for n, k in [(7, 0), (25, 3), (150, 0), (150, 75), (3, 3)]:
        u = c.cp_upper(k, n, 0.05 / 101)
        assert u == 1.0 if k == n else binom.cdf(k, n, u) == pytest.approx(0.05 / 101)
        b = c.betting_upper(k, n, 0.05 / 101)
        if k < n:
            integrand = lambda v: (v**k) * ((1 - b * v) / (1 - b)) ** (n - k)
            e = quad(integrand, 0.0, 1.0)[0]
            assert np.exp(c.log_bet(k, n, b)) == pytest.approx(e, rel=1e-8)
            assert e == pytest.approx(101 / 0.05, rel=1e-8)
        else:
            assert b == 1.0
    assert c.cp_upper(0, 0, 0.05) is None
    assert c.betting_upper(0, 0, 0.05) is None
    assert c.cp_upper(0, 7, 0.05) == pytest.approx(1 - 0.05 ** (1 / 7))
    with pytest.raises(ValueError):
        c.certify(np.zeros(149), np.zeros(149))
    result = c.certify(np.linspace(0, 1, 150), np.r_[np.zeros(100), np.ones(50)])
    for method, certificate in result.items():
        assert len(certificate["grid"]) == 101
        for a, selected in certificate["targets"].items():
            legal = [
                r
                for r in certificate["grid"]
                if r["accepted_count"] and r["upper_risk"] <= float(a)
            ]
            expected = (
                min(legal, key=lambda r: (-r["accepted_count"], r["threshold"])) if legal else None
            )
            assert selected["threshold"] == (expected["threshold"] if expected else None)
    empty = c.certify(np.ones(150), np.ones(150))
    assert all(v["grid"][0]["upper_risk"] is None for v in empty.values())
    assert all(not v["targets"]["0.4"]["certified"] for v in empty.values())
    assert (
        c.certify(np.zeros(150), np.zeros(150))[c.METHODS[1]]["targets"]["0.4"]["threshold"] == 0.0
    )


@pytest.fixture
def fitted(evidence):
    work = c.source(evidence[0])
    return work, c.fit(work)


def test_fit_export_and_isolation(fitted):
    """SCENARIO-REPORT-9825-FIT: frozen scoring, TRAIN-only fitting and CAL-only policies."""
    work, data = fitted
    heads = data["heads"]["heads"]
    assert list(heads) == c.ARMS
    assert len(data["predictions"]) == 900
    assert all(len(r["arms"]) == 11 for r in data["predictions"])
    assert len(heads["combined_rich"]["weights"]) == 29
    assert heads[c.PRIMARY]["std"][-1] == 1.0
    for arm, head in heads.items():
        np.testing.assert_array_equal(
            c.base.score(head, work["rows"]),
            [r["arms"][arm]["probability"] for r in data["predictions"]],
        )
        if arm in c.TRANSFERS:
            source, name = c.TRANSFERS[arm]
            original = work["frozen_heads"][source][name]
            for key in original:
                assert head[key] == original[key]
            assert head["qa_fit_label_count"] == head["qa_temperature_label_count"] == 0
        else:
            assert head["qa_fit_label_count"] == 450
            assert len(head["calibration"]["temperature_item_ids"]) == 150
    assert data["tecp_diagnostic_2509_00461"]["changes_primary_heads"] is False
    assert data["epr_hallufield_diagnostics"]["diagnostic_item_count"] == 600
    changed = deepcopy(work)
    changed["rows"][899]["features"][c.PRIMARY][1] += 100.0
    again = c.fit(changed)
    assert again["heads"] == data["heads"]
    assert again["predictions"][:899] == data["predictions"][:899]
    assert again["predictions"][899] != data["predictions"][899]
    cal = deepcopy(work)
    for row in work["rows"][450:600]:
        cal["labels"][row["item_id"]] ^= 1
    recalibrated = c.fit(cal)
    for arm in c.ARMS:
        for key, value in heads[arm].items():
            if key not in ["calibration", "float64_hex"]:
                assert recalibrated["heads"]["heads"][arm][key] == value
    bad = deepcopy(work)
    bad["labels"][work["rows"][899]["item_id"]] = 0
    with pytest.raises(ValueError):
        c.fit(bad)


def test_seal_replay_and_tamper(fitted, tmp_path):
    """SCENARIO-REPORT-9825-SEAL: independent refitting rejects rehashed tampering."""
    work, data = fitted
    checks = [dict(name=n, passed=True) for n in c.REQUIRED]
    coverage = dict(percent_covered=100.0, excluded=0, missing=0)
    phases = dict(fit_complete=0.1)
    refs = c.seal(data, tmp_path / "out", c.metadata("20261205", phases), work)
    assert c.read(refs["prediction_seal_reference"])["predictions_per_item"] == 11
    health = dict(ran=[], passed=[], failed=[], timeouts=[], wall_time_s=0.0, affects_gate=False)
    value = c.build(work, data, refs, checks, coverage, health, "20261205", 1.0, phases)
    path = tmp_path / "result.json"
    c.publish(path, value)
    assert c.replay(path)["passed"]
    for key, altered in [
        ("test300_label_access_count", 1),
        ("qa_static_predictions_ready_score", 0),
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
    assert not c.replay(tmp_path / "missing")["passed"]
    assert c.ready(data, checks, coverage) == 1
    assert c.ready(data, checks[:-1], coverage) == 0
    assert c.ready(data, checks, dict(coverage, excluded=1)) == 0
    checks[0]["passed"] = False
    assert c.ready(data, checks, coverage) == 0


def test_gates_and_health(tmp_path, monkeypatch):
    """SCENARIO-REPORT-9825-GATES: AST consumers participate, health cannot gate."""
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
        def __init__(self, **kwargs):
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
    assert c.health_run(tmp_path)["affects_gate"] is False
    monkeypatch.setattr(c, "command", lambda *a: dict(command(*a), passed=False, timed_out=True))
    health = c.health_run(tmp_path)
    assert health["failed"] and health["timeouts"] and health["failure_details"]
    assert any(call[1][1:] == ["tests/python", "-q"] for call in calls)


def test_cli_lifecycle(fitted, tmp_path, monkeypatch):
    """SCENARIO-REPORT-9825-GATES: entrypoint, negative gates and verification modes."""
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
    result = json.loads(out.read_bytes())
    assert result["qa_static_predictions_ready_score"] == 1
    assert result["test300_label_access_count"] == 0
    times = list(result["phase_timings_s"].values())
    assert times == sorted(times)
    assert c.main(["--verify", str(out)]) == 0
    monkeypatch.setattr(c, "replay", lambda *a: dict(passed=False))
    assert c.main(["--verify", str(out)]) == 1
    with pytest.raises(SystemExit):
        c.main(["--date", "bad"])
    monkeypatch.setattr(c, "command", lambda name, *a: dict(name=name, passed=False))
    assert c.main(["--output", str(out), "--raw", str(tmp_path / "raw2")]) == 1
    assert (
        json.loads(out.read_bytes())["honest_verdict"] == "complete_null_v830_qa_prospective_static"
    )
    monkeypatch.setattr(c, "main", lambda *a: 0)
    monkeypatch.setattr(sys, "argv", [c.CLI])
    with pytest.raises(SystemExit) as status:
        runpy.run_path(str(c.ROOT / c.CLI), run_name="__main__")
    assert status.value.code == 0


def test_score_mdr_is_distinct_from_pac_bounds():
    """SCENARIO-REPORT-9825-CAL: zero-error SCoRE e-values retain infinite intermediate ratios."""
    p, y = np.zeros(150), np.zeros(150)
    output = c.score_mdr_grid(p, y)
    for row in output.values():
        assert row["evalues"] == [151.0] * 101
        assert row["deploy"] == [True] * 101
    errors = c.score_mdr_grid(p, np.ones(150))
    assert all(row["evalues"] == [0.0] * 101 for row in errors.values())
    json.dumps(output, allow_nan=False)
