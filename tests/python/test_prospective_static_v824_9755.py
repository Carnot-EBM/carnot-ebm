"""REQ-REPORT-9755-BLIND-1/FIT-2/SEAL-3/GATES-4: local blind fixtures."""

import copy
import json
from pathlib import Path
import runpy

import numpy as np
import pytest
from scipy.optimize import check_grad

from carnot.reporting import prospective_static_v824 as d


@pytest.fixture
def fixture(tmp_path):
    """TEST values deliberately cannot be decoded as labels or ordinary JSON."""
    rows, labels = [], {}
    rng = np.random.default_rng(9755)
    for q in range(300):
        role = "TRAIN150" if q < 150 else "CAL50" if q < 200 else "TEST100"
        for sibling in range(3):
            unit = f"u{q:03}_{sibling}"
            rows.append(
                dict(
                    unit_id=unit,
                    response_id=unit,
                    qid=f"q{q:03}",
                    sibling=sibling,
                    static_role=role,
                    token_count=12,
                    features=rng.normal(size=7).tolist(),
                )
            )
            labels[unit] = str((q + sibling) % 2) if q < 200 else "DO_NOT_DECODE_TEST"
    path = tmp_path / "evaluator.json"
    path.write_text(
        '{"labels": {' + ",".join(json.dumps(k) + ": " + v for k, v in labels.items()) + "}}"
    )
    reference = d.ref(path)
    return rows, reference


def test_blind_reader_and_guard(fixture, monkeypatch):
    """SCENARIO-REPORT-9755-BLIND-1: no full JSON decode or TEST value slice."""
    rows, reference = fixture
    original = d.mmap.mmap
    captured = []

    class Guard:
        def __init__(self, *args, **kwargs):
            self.inner = original(*args, **kwargs)

        def __enter__(self):
            return self

        def __exit__(self, *args):
            self.inner.close()

        def find(self, token, *args):
            return self.inner.find(token, *args)

        def __getitem__(self, key):
            result = self.inner[key]
            assert result in (b"0", b"1")
            captured.append(result)
            return result

    monkeypatch.setattr(d.mmap, "mmap", Guard)
    labels = d.training_labels(reference, rows)
    assert len(labels) == len(captured) == 600
    assert not set(labels) & {r["unit_id"] for r in rows if r["static_role"] == "TEST100"}
    assert d.typed(0.1, False) == "accept"
    assert d.typed(0.9, False) == "reject"
    assert d.typed(0.5, False) == d.typed(0, True) == "abstain"
    with pytest.raises(ValueError, match="hash"):
        d.training_labels(dict(reference, sha256="wrong"), rows)


def test_fit_seal_and_replay(fixture, tmp_path):
    """SCENARIO-REPORT-9755-FIT-2/SEAL-3: deterministic fit and exact file seals."""
    rows, reference = fixture
    for row in rows:
        row["sibling"] = f"model-{row['sibling'] + int(row['qid'][1:]) % 2}"
    labels = d.training_labels(reference, rows)
    first = d.fit(rows, labels, tmp_path / "first")
    second = d.fit(rows, labels, tmp_path / "second")
    assert first["prediction_seal"] == second["prediction_seal"]
    assert first["prediction_seal"] == first["static_prediction_reference"]["sha256"]
    assert first["fitted_heads_reference"]["sha256"] == second["fitted_heads_reference"]["sha256"]
    assert len(first["rows"]) == 2100
    assert first["donor_changed_label_count"] > 0
    assignments = first["heads"]["donor_assignments"]
    by_id = {r["unit_id"]: r for r in rows}
    assert all(by_id[a["unit_id"]]["qid"] != by_id[a["donor_unit_id"]]["qid"] for a in assignments)
    assert all(a["unit_id"][-1] == a["donor_unit_id"][-1] for a in assignments)
    heads = first["heads"]["heads"]
    assert set(heads) == set(d.ARMS)
    assert heads["raw_energy"]["feature_indices"] == [0, 4, 5, 6]
    assert heads["probability_length"]["feature_indices"] == [0, 1, 2, 3]
    assert len({r["probability"] for r in first["rows"] if r["arm"] == "prevalence"}) == 1
    phi = np.column_stack([np.ones(12), np.arange(12) / 12])
    target = np.arange(12) % 2
    theta = np.array([0.1, -0.2, 0.3])
    assert (
        check_grad(lambda t: d.tsl(t, phi, target)[0], lambda t: d.tsl(t, phi, target)[1], theta)
        < 1e-6
    )
    assert d.temperature(np.zeros(4), np.array([0, 1, 0, 1]))[0] == 0.5


@pytest.mark.parametrize("change", ["population", "labels", "features", "empty", "donor"])
def test_invalid_inputs(fixture, tmp_path, change):
    """REQ-REPORT-9755-BLIND-1/FIT-2: incomplete or leaked inputs fail closed."""
    rows, reference = fixture
    labels = d.training_labels(reference, rows)
    if change == "population":
        rows.pop()
    elif change == "labels":
        labels[rows[-1]["unit_id"]] = 1
    elif change == "features":
        rows[0]["features"][0] = float("inf")
    elif change == "empty":
        for r in rows:
            r["token_count"] = 0
    else:
        labels = dict.fromkeys(labels, 0)
    with pytest.raises(ValueError):
        d.fit(rows, labels, tmp_path / change)


def make_source(tmp_path, fixture, monkeypatch):
    """Build only new private upstream fixtures; never touch real evaluator bytes."""
    rows, reference = fixture
    public_path, static_path = tmp_path / "public.json", tmp_path / "static.json"
    d.atomic_json(public_path, dict(rows=rows))
    d.atomic_json(
        static_path,
        dict(
            data=dict(
                rows=rows,
                feature_names=d.protocol()["features"],
                fit_role="TRAIN150",
                fit_qids=sorted({r["qid"] for r in rows[:450]}),
            )
        ),
    )
    cohort = dict(
        cohort_authority_ready_score=1,
        independent_cohort_verified=True,
        evaluator_label_reference=reference,
        public_roster_reference=d.ref(public_path),
    )
    admission = dict(admission_ready_score=1, static_features_reference=d.ref(static_path))
    pins = {}
    for name, data in [("cohort.json", cohort), ("admission.json", admission)]:
        d.atomic_json(tmp_path / name, data)
        pins[name] = d.ref(tmp_path / name)["sha256"]
    monkeypatch.setattr(d, "PINS", pins)
    return d.source(tmp_path)


def test_source_and_nonconvergence(tmp_path, fixture, monkeypatch):
    """REQ-REPORT-9755-BLIND-1/FIT-2: authenticate inputs and reject failed optimization."""
    work = make_source(tmp_path, fixture, monkeypatch)
    assert work["test_label_access_count"] == 0
    assert len(work["labels"]) == 600
    real = d.minimize

    def fail(*args, **kwargs):
        result = real(*args, **kwargs)
        result.success = False
        return result

    monkeypatch.setattr(d, "minimize", fail)
    with pytest.raises(ValueError, match="nonconvergence"):
        d.fit(work["rows"], work["labels"], tmp_path / "bad")
    path = Path(next(iter(d.PINS)))
    with pytest.raises((OSError, ValueError)):
        d.source(tmp_path / path)


def test_gates_main_and_cli(tmp_path, fixture, monkeypatch):
    """SCENARIO-REPORT-9755-GATES-4: run orchestration with bounded failing health."""
    work = make_source(tmp_path, fixture, monkeypatch)
    monkeypatch.setattr(d, "source", lambda root: work)
    checks = [dict(name=k, passed=True) for k in d.REQUIRED]
    coverage = dict(
        percent_covered=100.0, excluded=0, per_file=[dict(statements=1, missing=[], excluded=[])]
    )
    monkeypatch.setattr(
        d,
        "qualify",
        lambda raw: (
            [c for c in checks if c["name"] not in {"cold_replay", "adversarial", "row_lint"}],
            coverage,
        ),
    )
    log = tmp_path / "check.log"
    log.write_text("fixture subprocess completed\n")
    monkeypatch.setattr(
        d, "command", lambda name, *a: dict(name=name, passed=True, stdout=d.ref(log))
    )
    monkeypatch.setattr(
        d,
        "health_run",
        lambda raw: dict(
            ran=["fixture"],
            passed=[],
            failed=["old"],
            timeouts=["old"],
            wall_time_s=0,
            affects_gate=False,
        ),
    )
    output, raw = tmp_path / "result.json", tmp_path / "run"
    assert d.main(["--output", str(output), "--raw", str(raw)]) == 0
    value = json.loads(output.read_bytes())
    assert value["static_predictions_ready_score"] == 1
    assert value["health_run"]["failed"] == ["old"]
    assert value["gate_policy"] == "current_milestone_only_v1"
    assert value["prediction_seal"] == value["static_prediction_reference"]["sha256"]
    assert d.replay(output)["passed"]
    value["per_unit_rows"][0]["probability"] += 0.01
    d.publish(output, value)
    assert not d.replay(output)["passed"]
    value = json.loads(output.read_bytes())
    value["reproducibility_checksum"] = "wrong"
    d.atomic_json(output, value)
    assert not d.replay(output)["passed"]
    assert d.main(["--verify", str(output)]) == 1
    with pytest.raises(SystemExit):
        d.main(["--date", "wrong"])
    monkeypatch.setattr(
        d, "source", lambda root: (_ for _ in ()).throw(ValueError("refused input"))
    )
    assert (
        d.main(["--output", str(tmp_path / "null.json"), "--raw", str(tmp_path / "null-run")]) == 1
    )
    monkeypatch.setattr(d, "main", lambda: 0)
    with pytest.raises(SystemExit) as stopped:
        runpy.run_path(str(d.ROOT / d.CLI), run_name="__main__")
    assert stopped.value.code == 0
    assert d.ready({}, checks, coverage) == 0
    for bad in [
        [],
        [dict(name="missing", passed=True)],
        [dict(name=k, passed=False) for k in d.REQUIRED],
    ]:
        assert (
            d.ready(
                dict(
                    rows=value["per_unit_rows"],
                    heads={"heads": d.ARMS},
                    donor_changed_label_count=1,
                ),
                bad,
                coverage,
            )
            == 0
        )


def test_qualification_and_importers(tmp_path, monkeypatch):
    """REQ-REPORT-9755-GATES-4: actually execute every required command and measure lines."""

    class Tracer:
        def __init__(self, **kwargs):
            pass

        def load(self):
            pass

        def analysis2(self, path):
            return path, [1, 2], [], [], ""

    monkeypatch.setattr(d, "Coverage", Tracer)
    names = []

    def run(name, argv, raw, timeout):
        names.append(name)
        return dict(name=name, passed=True, argv=argv)

    monkeypatch.setattr(d, "command", run)
    monkeypatch.setattr(d, "importers", lambda: ["tests/python/existing.py"])
    checks, coverage = d.qualify(tmp_path)
    assert names == ["owned_tests", "ruff", "format", "mypy", "spec_coverage"]
    assert coverage["percent_covered"] == 100.0
    assert not next(c["passed"] for c in checks if c["name"] == "zero_preexisting_importers")
    monkeypatch.undo()
    assert d.importers() == []


def test_import_inventory(tmp_path, monkeypatch):
    """SCENARIO-REPORT-9755-IMPORTERS: data paths preserve the zero-consumer gate."""
    monkeypatch.setattr(d, "ROOT", tmp_path)
    consumer = tmp_path / "tests/python/test_consumer.py"
    consumer.parent.mkdir(parents=True)
    consumer.write_text(f'path = "results/{Path(d.CLI).stem}.json"\n')
    assert d.importers() == []
    consumer.write_text(f"from carnot.reporting import {Path(d.OWNED[0]).stem}\n")
    assert d.importers() == ["tests/python/test_consumer.py"]
