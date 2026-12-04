"""REQ-REPORT-9797-AUTH/RAW/PUBLICATION/GATES: retained, label-blind admission."""

from copy import deepcopy
import json
from pathlib import Path
import runpy
import sys

import pytest
from test_halueval_admission_9788 import evidence as previous_evidence  # noqa: F401

from carnot.reporting import halueval_admission_9797 as c


@pytest.fixture
def evidence(previous_evidence, monkeypatch):
    root, old_work = previous_evidence

    def save(name, value):
        path = root / name
        c.previous.atomic_json(path, value)
        return c.previous.ref(path)

    contract = dict(contract_ready_score=1, v827_all_general_shards_retained_score=1)
    for number, (name, digest) in zip(c.SOURCE_IDS, c.previous.PINS.items(), strict=True):
        contract[f"retained_exp{number}_reference"] = dict(path=str(root / name), sha256=digest)
    contract["work_reference"] = save("contract-work.json", dict(public_only=True))
    contract["compact_table_references"] = [contract["work_reference"]]
    contract_ref = save("contract.json", contract)
    baseline = c.previous.admit(old_work)
    parity = {
        field: save(key + "-9788.json", baseline[key]) for key, field in c.VIEW_FIELDS.items()
    }
    parity_ref = save("parity.json", parity)
    for name, value in [
        ("CONTRACT_PATH", "contract.json"),
        ("CONTRACT_PIN", contract_ref["sha256"]),
        ("PARITY_PATH", "parity.json"),
        ("PARITY_PIN", parity_ref["sha256"]),
        ("VIEW_PINS", {key: parity[field]["sha256"] for key, field in c.VIEW_FIELDS.items()}),
    ]:
        monkeypatch.setattr(c, name, value)
    return root, old_work


def checks():
    return [dict(name=name, passed=True) for name in c.REQUIRED]


def test_admit_and_isolation(evidence, monkeypatch):
    """SCENARIO-REPORT-9797-AUTH/RAW: all 900 identities and 90 raw pairs are checked."""
    root, _ = evidence
    original = Path.open

    def guard(path, *args, **kwargs):
        assert "evaluator_labels" not in str(path)
        return original(path, *args, **kwargs)

    monkeypatch.setattr(Path, "open", guard)
    work = c.source(root)
    data = c.admit(work)
    assert len(data["rows"]) == 900 and len(data["recompute_rows"]) == 90
    assert data["max_abs_recompute_diff"] <= 1e-12
    assert data["cross_run_vs_exp9788_max_abs_diff"] == 0.0
    assert [len(x) for x in data["static"]["splits"].values()] == [450, 150, 300]
    assert len(data["online"]["blocks"]) == 15
    with pytest.raises(ValueError, match="label"):
        c.authenticate(dict(path="/never/evaluator_labels.json", sha256="bad"))


@pytest.mark.parametrize("target", ["contract.json", "artifact0.json", "features0.json"])
def test_authentication_before_features(evidence, monkeypatch, target):
    """SCENARIO-REPORT-9797-AUTH: bad source or sidecar bytes fail before feature loading."""
    root, _ = evidence
    (root / target).write_text("{}")
    original = c.previous.read

    def read(reference):
        assert "features" not in Path(reference["path"]).name
        return original(reference)

    monkeypatch.setattr(c.previous, "read", read)
    with pytest.raises(ValueError):
        c.source(root)


def test_retention_and_parity_pins(evidence, monkeypatch):
    """SCENARIO-REPORT-9797-AUTH/RAW: rehashed contract and comparison drift fail."""
    root, _ = evidence
    path = root / "contract.json"
    original = json.loads(path.read_bytes())
    for field, value in [("contract_ready_score", 0), ("retained_exp9763_reference", {})]:
        bad = dict(original, **{field: value})
        c.previous.atomic_json(path, bad)
        monkeypatch.setattr(c, "CONTRACT_PIN", c.previous.ref(path)["sha256"])
        with pytest.raises(ValueError):
            c.source(root)
    c.previous.atomic_json(path, original)
    monkeypatch.setattr(c, "CONTRACT_PIN", c.previous.ref(path)["sha256"])
    monkeypatch.setattr(c, "VIEW_PINS", dict(static="bad", online="bad"))
    with pytest.raises(ValueError):
        c.source(root)


@pytest.mark.parametrize(
    "mutation",
    [
        lambda w: w["public"]["rows"].pop(),
        lambda w: w["public"]["rows"][0].update(item_id=w["public"]["rows"][1]["item_id"]),
        lambda w: w["public"]["rows"][0].update(static_role="TEST300"),
        lambda w: w["shards"][0]["features"]["rows"][0]["features"]["raw_energy"].__setitem__(
            1, float("nan")
        ),
        lambda w: w["shards"][0]["raw"]["rows"].pop(),
    ],
)
def test_admission_drift(evidence, mutation):
    """SCENARIO-REPORT-9797-AUTH/RAW: sealed population and raw evidence stay binding."""
    root, _ = evidence
    work = c.source(root)
    mutation(work)
    with pytest.raises(ValueError):
        c.admit(work)


def test_view_comparison():
    """SCENARIO-REPORT-9797-RAW: compare every feature and preserve exact metadata."""
    assert c.view_diff(dict(x=[1.0, "s", None]), dict(x=[1.0, "s", None])) == 0
    assert c.view_diff([1.0], [1.0 + 1e-13]) > 0
    for actual, expected in [({}, {"x": 1}), ([], [1]), (1, 2), (1.0, float("nan"))]:
        with pytest.raises(ValueError):
            c.view_diff(actual, expected)


def test_cross_run_feature_drift(evidence, monkeypatch):
    """SCENARIO-REPORT-9797-RAW: independently admitted features cannot borrow baseline values."""
    root, _ = evidence
    work = c.source(root)
    path = Path(work["exp9788_views"]["static"]["path"])
    value = json.loads(path.read_bytes())
    value["splits"]["TRAIN450"][0]["features"]["raw_energy"][0] += 0.1
    c.previous.atomic_json(path, value)
    work["exp9788_views"]["static"] = c.previous.ref(path)
    with pytest.raises(ValueError, match="cross_run"):
        c.admit(work)


def test_build_replay_and_readiness(evidence):
    """SCENARIO-REPORT-9797-PUBLICATION/GATES: replay rederives evidence and metadata."""
    root, _ = evidence
    work = c.source(root)
    data = c.admit(work)
    coverage = dict(percent_covered=100.0, excluded=0)
    assert c.ready(data, checks(), coverage) == 1
    assert c.ready(data, [], coverage) == 0
    assert c.ready(data, checks(), dict(percent_covered=99, excluded=0)) == 0
    assert c.ready(data, checks(), dict(percent_covered=100, excluded=1)) == 0
    value = c.build(
        work,
        data,
        checks(),
        coverage,
        dict(failed=["old"], affects_gate=False),
        root / "run",
        "20261204",
        0.001,
        dict(auth=0.001),
        1,
    )
    assert value["experiment_id"] == 9797 and value["random_seed"] == 828797
    assert value["target_model"] == "not_applicable_no_model_load" and value["MODEL_SPECS"] == []
    path = root / "result.json"
    c.previous.publish(path, value)
    assert c.replay(path)["passed"]
    for field, bad_value in [
        ("target_model", "missing"),
        ("admission_ready_score", 0),
        ("cross_run_vs_exp9788_max_abs_diff", 1),
        ("label_access_count", 1),
    ]:
        bad = dict(value, **{field: bad_value})
        c.previous.publish(path, bad)
        assert not c.replay(path)["passed"]
    bad = dict(value, reproducibility_checksum="bad")
    c.previous.atomic_json(path, bad)
    assert not c.replay(path)["passed"]
    c.previous.publish(path, value)
    side = Path(value["online_stream_view_reference"]["path"])
    altered = json.loads(side.read_bytes())
    altered["blocks"].reverse()
    c.previous.atomic_json(side, altered)
    value["online_stream_view_reference"] = c.previous.ref(side)
    c.previous.publish(path, value)
    assert not c.replay(path)["passed"]
    assert not c.replay(root / "missing.json")["passed"]


def test_qualification_and_health(tmp_path, monkeypatch):
    """SCENARIO-REPORT-9797-GATES: executed coverage, AST consumers and bounded health."""
    commands = []

    def command(name, argv, raw, timeout):
        raw.mkdir(parents=True, exist_ok=True)
        path = raw / (name + ".stdout")
        path.write_text("FAILED old::test\nERROR old\n")
        commands.append((name, argv, timeout))
        return dict(
            name=name,
            passed=True,
            timed_out=False,
            wall_time_s=0.1,
            stdout_reference=c.previous.ref(path),
            stderr_reference=c.previous.ref(path),
        )

    class Cov:
        def __init__(self, **kwargs):
            pass

        def load(self):
            pass

        def analysis2(self, path):
            return path, [1], [], [], ""

    monkeypatch.setattr(c, "command", command)
    monkeypatch.setattr(c, "code_importers", lambda *args: ["tests/python/test_existing.py"])
    monkeypatch.setattr(c, "Coverage", Cov)
    rows, coverage = c.qualify(tmp_path / "checks")
    assert coverage["percent_covered"] == 100
    assert not next(x for x in rows if x["name"] == "zero_preexisting_importers")["passed"]
    assert "tests/python/test_existing.py" in commands[0][1]
    monkeypatch.setattr(Cov, "analysis2", lambda self, path: (path, [], [], [], ""))
    assert c.qualify(tmp_path / "empty")[1]["percent_covered"] == 0
    health = c.health_run(tmp_path / "health")
    assert not health["affects_gate"] and health["passed"]
    assert commands[-1][2] <= 600
    original = command

    def failed(*args):
        return dict(original(*args), passed=False, timed_out=True)

    monkeypatch.setattr(c, "command", failed)
    health = c.health_run(tmp_path / "timeout")
    assert health["failed"] and health["timeouts"] and health["failure_details"]


def test_main_and_cli(evidence, monkeypatch):
    """SCENARIO-REPORT-9797-PUBLICATION/GATES: candidate fields and both terminal outcomes."""
    root, _ = evidence
    work = c.source(root)
    data = c.admit(work)
    monkeypatch.setattr(c, "source", lambda r: work)
    monkeypatch.setattr(c, "admit", lambda w: data)
    owned = [dict(name=k, passed=True) for k in c.REQUIRED if k not in c.QA_NAMES]
    monkeypatch.setattr(
        c, "qualify", lambda r: (deepcopy(owned), dict(percent_covered=100, excluded=0))
    )
    monkeypatch.setattr(c, "health_run", lambda r: dict(affects_gate=False))
    observed = []

    def command(name, argv, raw, timeout):
        raw.mkdir(parents=True, exist_ok=True)
        candidate = json.loads((root / "raw" / "candidate.json").read_bytes())
        assert candidate["target_model"] == "not_applicable_no_model_load"
        assert candidate["MODEL_SPECS"] == []
        observed.append(name)
        path = raw / (name + ".json")
        c.previous.atomic_json(path, dict(reports=[dict(loaded=True, max_severity=-1, flags=[])]))
        return dict(name=name, passed=True, timed_out=False, stdout_reference=c.previous.ref(path))

    monkeypatch.setattr(c, "command", command)
    output = root / "output.json"
    assert c.main(["--output", str(output), "--raw", str(root / "raw")]) == 0
    assert set(c.QA_NAMES) <= set(observed)
    assert json.loads(output.read_bytes())["admission_ready_score"] == 1
    assert c.main(["--verify", str(output)]) == 0
    with pytest.raises(SystemExit):
        c.main(["--date", "20200101"])
    monkeypatch.setattr(c, "qualify", lambda r: ([], dict(percent_covered=0, excluded=0)))
    assert c.main(["--output", str(output), "--raw", str(root / "raw")]) == 1
    monkeypatch.setattr(c, "main", lambda: 0)
    monkeypatch.setattr(sys, "argv", [c.CLI])
    with pytest.raises(SystemExit) as outcome:
        runpy.run_path(str(c.ROOT / c.CLI), run_name="__main__")
    assert outcome.value.code == 0
