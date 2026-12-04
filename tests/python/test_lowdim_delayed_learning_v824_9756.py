"""REQ-REPORT-9756-BLIND-1, REQ-REPORT-9756-LEARN-2, REQ-REPORT-9756-RECOVERY-3.

REQ-REPORT-9756-SHADOW-4 and REQ-REPORT-9756-GATES-5 cover diagnostics and gates.
"""

from copy import deepcopy
import json
from pathlib import Path
import runpy
from typing import Any

import numpy as np
import pytest

from carnot.reporting import lowdim_delayed_learning_v824 as d
from carnot.reporting import lowdim_delayed_shadows_v824 as shadows
from carnot.reporting.current_work_receipt import atomic_json, canonical_hash
from carnot.reporting.ragtruth_admission_v824 import ref


def test_import_inventory(tmp_path: Path, monkeypatch: Any) -> None:
    """SCENARIO-REPORT-9756-IMPORTERS: only code imports create consumers."""
    monkeypatch.setattr(d, "ROOT", tmp_path)
    consumer = tmp_path / "tests/python/test_consumer.py"
    consumer.parent.mkdir(parents=True)
    consumer.write_text(f'path = "results/{Path(d.CLI).stem}.json"\n')
    assert d.importers() == []
    consumer.write_text(f"from carnot.reporting import {Path(d.OWNED[0]).stem}\n")
    assert d.importers() == ["tests/python/test_consumer.py"]


@pytest.fixture(scope="module")
def fixture_source(tmp_path_factory: Any) -> dict[str, Any]:
    """Local targets are learnable; TEST scalars cannot be decoded as JSON."""
    root = tmp_path_factory.mktemp("lowdim")
    rng = np.random.default_rng(9756)
    rows, labels = [], {}
    streams = [[f"q{i:03}" for i in range(100 + 5 * b, 105 + 5 * b)] for b in range(10)]
    for q in range(300):
        role = (
            "TRAIN100"
            if q < 100
            else f"STREAM{(q - 100) // 5 + 1:02}"
            if q < 150
            else "CAL50"
            if q < 200
            else "TEST100"
        )
        for sibling in range(3):
            x = rng.normal(size=7)
            rows.append(
                dict(
                    qid=f"q{q:03}",
                    unit_id=f"u{q}-{sibling}",
                    response_id=f"r{q}-{sibling}",
                    sibling=str(sibling),
                    online_role=role,
                    static_role="TRAIN150" if q < 150 else role,
                    features=x.tolist(),
                    answer_tokens=4,
                    task_type="QA",
                )
            )
            labels[f"r{q}-{sibling}"] = int(x[4] + 0.2 * x[0] > 0.15)
    evaluator = root / "labels.json"
    atomic_json(evaluator, dict(labels=labels))
    text = evaluator.read_text()
    for r in rows[600:]:
        text = text.replace(
            json.dumps(r["response_id"]) + ": " + str(labels[r["response_id"]]),
            json.dumps(r["response_id"]) + ": X",
        )
    evaluator.write_text(text)
    online = dict(
        rows=rows,
        fit_role="TRAIN100",
        fit_qids=sorted({r["qid"] for r in rows[:300]}),
        stream_roster=streams,
    )
    atomic_json(root / "online.json", dict(data=online))
    atomic_json(root / "public.json", dict(rows=rows))
    atomic_json(
        root / "cohort.json",
        dict(
            cohort_authority_ready_score=1,
            independent_cohort_verified=True,
            public_roster_reference=ref(root / "public.json"),
            evaluator_label_reference=ref(evaluator),
        ),
    )
    atomic_json(
        root / "admission.json",
        dict(admission_ready_score=1, online_features_reference=ref(root / "online.json")),
    )
    return dict(
        root=root,
        rows=rows,
        pins={
            "cohort.json": ref(root / "cohort.json")["sha256"],
            "admission.json": ref(root / "admission.json")["sha256"],
        },
    )


@pytest.fixture(scope="module")
def work(fixture_source: Any) -> dict[str, Any]:
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(d, "PINS", fixture_source["pins"])
        return d.prepare(d.source(fixture_source["root"]))


def test_source_and_restricted_labels(fixture_source: Any, monkeypatch: Any) -> None:
    monkeypatch.setattr(d, "PINS", fixture_source["pins"])
    value = d.source(fixture_source["root"])
    assert len(value["rows"]) == 900
    label_ref = value["evaluator_label_reference"]
    assert len(d.labels(label_ref, value["rows"][:300], {"TRAIN100"})) == 300
    with pytest.raises(ValueError, match="forbidden_label_role"):
        d.labels(label_ref, value["rows"][600:], {"TEST100"})
    with pytest.raises(ValueError, match="hash"):
        d.labels(dict(label_ref, sha256="bad"), [], {"TRAIN100"})
    with pytest.raises(ValueError, match="missing_or_duplicate"):
        d.labels(label_ref, [dict(value["rows"][0], response_id="absent")], {"TRAIN100"})
    with pytest.raises(ValueError, match="binary"):
        d.labels(label_ref, [dict(value["rows"][600], online_role="TRAIN100")], {"TRAIN100"})
    bad = deepcopy(value)
    bad["rows"][0]["online_role"] = "TEST100"
    with pytest.raises(ValueError, match="roster"):
        d.prepare(bad)
    monkeypatch.setattr(d, "PINS", {"missing.json": "bad"})
    with pytest.raises((ValueError, OSError)):
        d.source(fixture_source["root"])


def test_ordering_guards_and_shadow_noninterference(
    work: Any, tmp_path: Path, monkeypatch: Any
) -> None:
    calls, original = [], d.labels

    def gateway(reference: Any, rows: Any, allowed: Any) -> Any:
        saved = json.loads((tmp_path / "state.json").read_bytes())["state"]
        assert saved["phase"] == "release"
        assert len(saved["rows"]) == (saved["block"] + 1) * 150
        assert len(rows) == 15
        calls.append(rows[0]["online_role"])
        return original(reference, rows, allowed)

    monkeypatch.setattr(d, "labels", gateway)
    state = d.drive(work, tmp_path)
    assert calls == [f"STREAM{i:02}" for i in range(1, 11)]
    assert len(state["rows"]) == 1500 and len(state["retention_rows"]) == 30000
    assert all(len(v) == 5 for k, v in state["coefficients"].items() if k != "energy_scale_bias")
    assert len(state["coefficients"]["energy_scale_bias"]) == 2
    assert state["coefficients"]["frozen_raw_energy"] == work["initial"]["frozen_raw_energy"]
    assert len(state["guards"]) == 150
    assert all(g["after_loss"] <= g["before_loss"] for g in state["guards"] if g["passed"])
    assert all(
        g["after_parameters"] == g["before_parameters"] for g in state["guards"] if not g["passed"]
    )
    before = canonical_hash(state)
    result = shadows.summarize(state)
    assert canonical_hash(state) == before
    assert len(result["tracks"]) == 8
    assert result == shadows.summarize(state)
    assert all(len(t["trace"]) == 10 for t in result["tracks"])
    assert d.drive(work, tmp_path) == state
    envelope = json.loads((tmp_path / "state.json").read_bytes())
    envelope["sha256"] = "bad"
    atomic_json(tmp_path / "state.json", envelope)
    with pytest.raises(ValueError, match="checkpoint"):
        d.drive(work, tmp_path)


def test_real_e2e020_recovery(work: Any, tmp_path: Path) -> None:
    result = d.recover(work, tmp_path)
    assert result["recovery_exact"] is True
    assert [r["returncode"] for r in result["receipts"]] == [0, 73, 0]
    assert result["crash_checkpoint"]["block"] == 4
    assert result["crash_checkpoint"]["phase"] == "release"
    assert result["complete_hash"] == result["resumed_hash"]


def test_baseline_update_parity_and_rejection(work: Any) -> None:
    from carnot.memory import human_online_9099 as learner

    state = d.initial(work)
    state["rows"] = d.predict(work, state, work["roles"]["STREAM01"], "STREAM01", 0)
    request = d.request(work, 0)
    rows = [r for r in work["rows"] if r["online_role"] == "STREAM01"]
    ys = d.labels(work["evaluator_label_reference"], rows, {"STREAM01"})
    expected = deepcopy(state["legacy"])
    expected.update(pending=list(range(5)), query=5)
    for g, qid in enumerate(work["streams"][0]):
        learner.feedback(expected, request, g, [ys[r["unit_id"]] for r in rows if r["qid"] == qid])
    d.update(state, work, 0, ys)
    assert state["legacy"]["coefficients"] == expected["coefficients"]
    assert state["legacy"]["accumulators"] == expected["accumulators"]
    assert state["legacy"]["temperature"] == expected["temperature"]
    assert d.loss([0, 0], [0, 1]) == pytest.approx(np.log(2))


def test_gate_scope_and_publication(tmp_path: Path, monkeypatch: Any) -> None:
    checks = [dict(name=n, passed=True) for n in d.REQUIRED]
    coverage = dict(
        percent_covered=100.0, excluded=0, per_file=[dict(statements=1, missing=[], excluded=[])]
    )
    assert d.ready(checks, coverage, True) == 1
    assert d.ready([], coverage, True) == 0
    assert d.ready(checks, dict(coverage, percent_covered=99), True) == 0
    assert d.ready(checks, coverage, False) == 0
    assert d.ready([*checks, dict(name="failure", passed=False)], coverage, True) == 0
    value = dict(online_predictions_ready_score=1, gate_policy=d.POLICY)
    d.publish(tmp_path / "artifact.json", value)
    assert json.loads((tmp_path / "artifact.json").read_bytes()) == value
    assert value["reproducibility_checksum"] == canonical_hash(
        {k: v for k, v in value.items() if k != "reproducibility_checksum"}
    )
    with pytest.raises(ValueError, match="10 MB"):
        d.publish(tmp_path / "huge.json", dict(text="x" * 10_000_001))
    monkeypatch.setattr(d, "ROOT", tmp_path)
    for base in ["python", "scripts", "tests"]:
        (tmp_path / base).mkdir()
    (tmp_path / "tests/consumer.py").write_text("import lowdim_delayed_learning_v824")
    assert d.importers() == ["tests/consumer.py"]


def test_qualify_executes_all_checks(tmp_path: Path, monkeypatch: Any) -> None:
    (tmp_path / ".coverage").write_bytes(b"fixture coverage receipt")

    class FakeCoverage:
        def __init__(self, **kwargs: Any) -> None:
            pass

        def load(self) -> None:
            pass

        def analysis2(self, path: str) -> Any:
            return path, [1], [], [], ""

    monkeypatch.setattr(d, "Coverage", FakeCoverage)
    monkeypatch.setattr(d, "importers", lambda: [])
    monkeypatch.setattr(d, "command", lambda name, argv, raw, timeout: dict(name=name, passed=True))
    checks, coverage = d.qualify(tmp_path)
    assert coverage["percent_covered"] == 100.0
    assert {"owned_tests", "ruff", "format", "mypy", "spec_coverage"} <= {c["name"] for c in checks}


def test_cli_build_and_dispatch(work: Any, tmp_path: Path, monkeypatch: Any) -> None:
    state = d.drive(work, tmp_path / "drive")
    recovery = dict(
        recovery_exact=True,
        state=state,
        receipts=[],
        complete_hash=canonical_hash(state),
        resumed_hash=canonical_hash(state),
    )
    checks = [dict(name=n, passed=True) for n in d.REQUIRED]
    coverage = dict(
        percent_covered=100.0, excluded=0, per_file=[dict(statements=1, missing=[], excluded=[])]
    )
    monkeypatch.setattr(d, "source", lambda root: work)
    monkeypatch.setattr(d, "prepare", lambda source: source)
    monkeypatch.setattr(d, "recover", lambda work, raw: recovery)
    monkeypatch.setattr(d, "qualify", lambda raw: (checks.copy(), coverage))
    monkeypatch.setattr(
        d,
        "health_run",
        lambda raw: dict(
            ran=["historical"],
            passed=[],
            failed=["known"],
            timeouts=[],
            wall_time_s=0.0,
            affects_gate=False,
        ),
    )
    monkeypatch.setattr(d, "command", lambda name, argv, raw, timeout: dict(name=name, passed=True))
    output = tmp_path / "primary.json"
    assert (
        d.main(["--date", "20261203", "--output", str(output), "--raw", str(tmp_path / "raw")]) == 0
    )
    artifact = json.loads(output.read_bytes())
    assert artifact["online_predictions_ready_score"] == 1
    assert artifact["health_run"]["failed"] == ["known"]
    assert artifact["test_label_access_count"] == 0
    assert len(artifact["guard_acceptance_rates"]) == 10
    assert artifact["honest_verdict"] in [
        "complete_positive_v824_lowdim_learning",
        "complete_null_v824_lowdim_learning",
    ]
    assert len(artifact["per_unit_rows"]) == 1500
    with pytest.raises(SystemExit):
        d.main(["--date", "bad"])
    request_path = tmp_path / "request.json"
    atomic_json(request_path, work)
    monkeypatch.setattr(d, "drive", lambda *a, **k: state)
    assert d.main(["--worker", str(request_path), "--raw", str(tmp_path / "child"), "--crash"]) == 0
    monkeypatch.setattr(d, "main", lambda: 0)
    with pytest.raises(SystemExit) as result:
        runpy.run_path(str(d.ROOT / d.CLI), run_name="__main__")
    assert result.value.code == 0


def test_shadow_empty_acceptance() -> None:
    state = dict(
        rows=[dict(arm="adaptive_raw_energy", block=0, p_error=0.5, unit_id="u")], outcomes={"u": 1}
    )
    result = shadows.summarize(state)
    assert len(result["tracks"]) == 8
    assert all(t["descriptive_only"] for t in result["tracks"])


def test_owned_cohort_contract(fixture_source: Any) -> None:
    """REQ-REPORT-9756-INDEPENDENT-6: online helpers and input pins are owned locally."""
    assert d.population.__module__ == d.__name__
    assert d.typed.__module__ == d.__name__
    assert d.PINS == {
        "results/experiment_9750_v824_ragtruth_cohort_authority.json": "sha256:5b9a8c5319d5c38c70c1cce6e12dfd7ae1245e052f835bb158502d76465f55c0",
        "results/experiment_9754_v824_ragtruth_admission.json": "sha256:464b75c7742333a94811452410a9a90c803a2a5476f57557982a8a649cf83593",
    }
    d.population(fixture_source["rows"])


@pytest.mark.parametrize("change", ["missing", "unit", "response", "sibling", "role", "split"])
def test_owned_population_rejects_drift(fixture_source: Any, change: str) -> None:
    """SCENARIO-REPORT-9756-INDEPENDENT-6: preserve every cohort identity guard."""
    rows = deepcopy(fixture_source["rows"])
    if change == "missing":
        rows.pop()
    elif change in {"unit", "response", "sibling"}:
        key = {"unit": "unit_id", "response": "response_id", "sibling": "sibling"}[change]
        rows[0][key] = rows[1][key]
    elif change == "role":
        rows[0]["static_role"], rows[450]["static_role"] = (
            rows[450]["static_role"],
            rows[0]["static_role"],
        )
    else:
        for row in rows[:3]:
            row["static_role"] = "CAL50"
    with pytest.raises(ValueError, match="population_or_role_drift"):
        d.population(rows)


@pytest.mark.parametrize(
    ("probability", "empty", "expected"),
    [
        (0, False, "accept"),
        (0.1, False, "accept"),
        (0.5, False, "abstain"),
        (0.9, False, "reject"),
        (1, False, "reject"),
        (0, True, "abstain"),
        (1, True, "abstain"),
    ],
)
def test_owned_decision_boundaries(probability: float, empty: bool, expected: str) -> None:
    """SCENARIO-REPORT-9756-INDEPENDENT-6: preserve empty and boundary decisions."""
    assert d.typed(probability, empty) == expected
