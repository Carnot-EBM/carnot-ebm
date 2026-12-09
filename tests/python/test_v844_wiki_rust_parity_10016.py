"""REQ-REPORT-10016-PARITY/CUSTODY/GATES/PROVENANCE: owned qualification."""

from copy import deepcopy
import json
from pathlib import Path
import runpy

import pytest

from carnot.reporting import wiki_rust_parity_10016 as p


@pytest.fixture(scope="module")
def data():
    return p.sources(p.ROOT)


@pytest.fixture(scope="module")
def scored(data):
    return p.evaluate(data)


def checks():
    return [dict(name=n, passed=True) for n in p.REQUIRED]


def test_identity_and_gates(data, scored):
    """REQ-REPORT-10016-GATES: exact ownership and missing gates fail closed."""
    result = p.compare(data, scored, scored)
    value = p.build(
        data,
        result,
        checks(),
        {"percent_covered": 100.0, "missing": 0, "excluded": 0},
        "20261209",
        p.clock_state(),
    )
    assert value["milestone"] == "2026.12.844"
    assert value["task_id"] == "exp10016-wiki-rust-parity"
    assert type(value["experiment_id"]) is int and value["experiment_id"] == 10016
    assert value["wiki_rust_parity_ready_score"] == 1
    assert type(value["random_seed"]) is int and value["random_seed"] == 10016
    assert value["gate_policy"] == "current_milestone_only_v1"
    assert value["target_model"]["inference_invoked"] is False
    assert result["item_count"] == 900 and result["head_count"] == 23
    assert result["token_head_count"] == 3
    assert result["decision_agreement_rate"] == 1.0
    for bad in [
        [],
        checks()[:-1],
        checks() + checks()[:1],
        [dict(c, passed=False) for c in checks()],
    ]:
        assert (
            p.build(data, result, bad, value["owned_statement_coverage"], "x", p.clock_state())[
                "wiki_rust_parity_ready_score"
            ]
            == 0
        )
    for key in ["max_abs_prob_diff_all_heads", "token_max_abs_diff"]:
        bad = dict(result, **{key: float("nan")})
        assert (
            p.build(data, bad, checks(), value["owned_statement_coverage"], "x", p.clock_state())[
                "verdict_class"
            ]
            == "disqualified"
        )


@pytest.mark.parametrize("severity,expected", [(-1, True), (0, True), (1, False), (2, False)])
def test_verifier_branches(severity, expected):
    """SCENARIO-REPORT-10016-SEVERITY: all four severity branches."""
    report = dict(
        loaded=True,
        max_severity=severity,
        warning_count=int(severity == 1),
        critical_count=int(severity == 2),
        flags=[]
        if severity == -1
        else [dict(severity={0: "info", 1: "warning", 2: "critical"}[severity])],
    )
    assert p.verifier_check(report, False, int(severity >= 0)) is expected
    assert not p.verifier_check(report, True, 0)
    assert not p.verifier_check(report, False, 2)
    assert not p.verifier_check(dict(report, loaded=False), False, 0)
    assert not p.verifier_check({}, False, 0)


def test_source_and_score_drift(data, scored, monkeypatch):
    """REQ-REPORT-10016-CUSTODY: corrupted heads, ranks and decisions fail."""
    for path, replacement in [
        (["rows", 0, "arms", p.CORE[0], "probability"], 0.123456),
        (["rows", 0, "arms", p.CORE[0], "decision"], "broken"),
        (["token_rows", 0, "arms", p.TOKENS[0], "pvalues", 0], 0.123456),
        (["corrections", p.CORE[0], "citeguard_bh", 0], True),
    ]:
        bad = deepcopy(scored)
        node = bad
        for k in path[:-1]:
            node = node[k]
        node[path[-1]] = replacement
        with pytest.raises(ValueError):
            p.compare(data, scored, bad)
    bad = deepcopy(data)
    bad["input"]["rows"][0]["item_id"] = "bad"
    with pytest.raises(ValueError):
        p.compare(bad, scored, scored)
    original = p.read

    def corrupt(ref):
        value = original(ref)
        if "experiment_10011" in ref["path"] and ref["path"].endswith("admission.json"):
            value["label_access_count"] = 1
        return value

    monkeypatch.setattr(p, "read", corrupt)
    with pytest.raises(ValueError):
        p.sources(p.ROOT)


def test_clock_and_unsafe(tmp_path):
    """REQ-REPORT-10016-PROVENANCE: append-only clocks and tokenized unsafe scan."""
    clock = p.clock_state()
    p.mark(clock, "launch", tmp_path / "events.jsonl")
    before = deepcopy(clock["phases"])
    p.mark(clock, "input_load", tmp_path / "events.jsonl")
    assert clock["phases"]["launch"] == before["launch"]
    with pytest.raises(ValueError):
        p.mark(clock, "launch", tmp_path / "events.jsonl")
    assert p.unsafe_scan(p.ROOT / p.RUST)["passed"]
    path = tmp_path / "unsafe.rs"
    path.write_text('#![forbid(unsafe_code)]\n// unsafe {}\nfn f() { let _ = "unsafe"; }')
    assert p.unsafe_scan(path)["passed"]
    path.write_text("#![forbid(unsafe_code)]\nfn f() { unsafe {} }")
    assert not p.unsafe_scan(path)["passed"]


def test_native_measurement(data, tmp_path):
    """SCENARIO-REPORT-10016-REPLAY: actual native binary, never timing gates."""
    result = p.measure(data, tmp_path)
    assert result["max_abs_prob_diff_all_heads"] <= 1e-12
    assert result["token_max_abs_diff"] <= 1e-12
    assert result["decision_agreement_rate"] == 1.0
    assert result["unsafe_block_count"] == result["label_access_count"] == 0
    assert "descriptive_batch_speedup_x" in result


def test_publish_replay(data, scored, tmp_path, monkeypatch):
    """SCENARIO-REPORT-10016-REPLAY: authenticated recomputation rejects drift."""
    result = p.compare(data, scored, scored)
    monkeypatch.setattr(p, "measure", lambda *args: result)
    clock = p.clock_state()
    value = p.build(
        data,
        result,
        checks(),
        dict(percent_covered=100.0, missing=0, excluded=0),
        "20261209",
        clock,
    )
    value["work_directory"] = str(tmp_path)
    path = tmp_path / "candidate.json"
    p.publish(path, value)
    assert p.replay(path)["passed"]
    value = json.loads(path.read_bytes())
    value["milestone"] = "wrong"
    p.publish(path, value)
    with pytest.raises(ValueError):
        p.replay(path)
    value["reproducibility_checksum"] = "bad"
    p.atomic_json(path, value)
    with pytest.raises(ValueError):
        p.replay(path)


def test_cli_entry(monkeypatch):
    """REQ-REPORT-10016-PROVENANCE: direct script starts clocks before imports."""
    monkeypatch.setattr(p, "main", lambda *args, **kwargs: 0)
    with pytest.raises(SystemExit) as result:
        runpy.run_path(str(p.ROOT / p.CLI), run_name="__main__")
    assert result.value.code == 0


def test_owned_qualification_and_health(tmp_path, monkeypatch):
    """REQ-REPORT-10016-GATES: consumers qualify; historical failures never gate."""
    log = tmp_path / "health.log"
    log.write_text("FAILED historical_test\nERROR collection\n")
    calls = []

    def command(name, argv, raw, timeout):
        calls.append((name, argv, timeout))
        return dict(
            name=name,
            passed=True,
            timed_out=False,
            exit_code=0,
            wall_time_s=0.01,
            stdout_reference=dict(path=str(log)),
            stderr_reference=dict(path=str(log)),
        )

    class Coverage:
        def __init__(self, **kwargs):
            pass

        def load(self):
            pass

        def analysis2(self, path):
            return path, [1, 2], [], [], ""

    monkeypatch.setattr(p, "command", command)
    monkeypatch.setattr(p, "Coverage", Coverage)
    monkeypatch.setattr(
        p, "rust_coverage", lambda raw: dict(name="rust_line_coverage", passed=True)
    )
    monkeypatch.setattr(
        p, "code_importers", lambda *args: ["tests/python/consumer.py", "scripts/consumer.py"]
    )
    qualified, coverage = p.qualify(tmp_path)
    assert all(c["passed"] for c in qualified)
    assert coverage["percent_covered"] == 100.0
    assert any("tests/python/consumer.py" in argv for _, argv, _ in calls)
    health = p.health_run(tmp_path)
    assert health["affects_gate"] is False and health["passed"]
    monkeypatch.setattr(
        p, "command", lambda *args: dict(command(*args), passed=False, timed_out=True)
    )
    health = p.health_run(tmp_path)
    assert health["failed"] and health["timeouts"] and health["failure_details"]
    assert calls[-1][-1] <= 600
    monkeypatch.setattr(Coverage, "analysis2", lambda *args: ("x", [], [], [], ""))
    assert p.qualify(tmp_path)[1]["percent_covered"] == 0


def test_native_coverage_receipts(data, tmp_path, monkeypatch):
    """REQ-REPORT-10016-GATES: native counters qualify only the owned binary."""
    source = tmp_path / "source.jsonl"
    source.write_text(json.dumps(dict(executable="/tmp/native-test")) + "\n")
    exported = tmp_path / "export.json"
    summary = dict(
        lines=dict(count=10, covered=10, percent=100.0),
        functions=dict(count=2, covered=2, percent=100.0),
    )
    exported.write_text(
        json.dumps(dict(data=[dict(files=[dict(filename=str(p.ROOT / p.RUST), summary=summary)])]))
    )
    (tmp_path / "profile-main.profraw").write_bytes(b"profile")

    def command(name, *args):
        return dict(
            name=name,
            passed=name != "rust_profile_invalid_usage",
            timed_out=False,
            exit_code=1 if name == "rust_profile_invalid_usage" else 0,
            stdout_reference=dict(path=str(exported if name == "rust_coverage_export" else source)),
        )

    monkeypatch.setattr(p, "command", command)
    monkeypatch.setattr(p, "sources", lambda *args: data)
    assert p.rust_coverage(tmp_path)["passed"]
    monkeypatch.setattr(p, "command", lambda *args: dict(passed=False))
    with pytest.raises(ValueError):
        p.rust_coverage(tmp_path)


def test_runner_and_qa(data, scored, tmp_path, monkeypatch):
    """REQ-REPORT-10016-PROVENANCE: full runner boundaries and unified QA."""
    result = p.compare(data, scored, scored)
    cov = dict(percent_covered=100.0, missing=0, excluded=0)
    value = p.build(data, result, checks(), cov, "20261209", p.clock_state())
    log = tmp_path / "verifier.json"
    log.write_text(json.dumps(dict(reports=[dict(loaded=True, max_severity=-1, flags=[])])))
    monkeypatch.setattr(
        p,
        "command",
        lambda name, *args: dict(
            name=name,
            passed=True,
            timed_out=False,
            exit_code=0,
            stdout_reference=dict(path=str(log)),
        ),
    )
    assert all(r["passed"] for r in p.qa(tmp_path / "candidate.json", tmp_path, p.QA))
    log.write_text("broken report")
    assert not p.qa(tmp_path / "candidate.json", tmp_path, ["verifier_check"])[0]["passed"]
    log.write_text(json.dumps(dict(reports=[dict(loaded=True, max_severity=-1, flags=[])])))
    monkeypatch.setattr(p, "replay", lambda path: dict(passed=True))
    assert p.main(["--replay", str(log)]) == 0
    monkeypatch.setattr(
        p,
        "qualify",
        lambda raw: ([c for c in checks() if c["name"] not in ["nonmutation", *p.QA]], cov),
    )
    monkeypatch.setattr(p, "sources", lambda root: data)
    monkeypatch.setattr(p, "measure", lambda *args: result)
    monkeypatch.setattr(p, "health_run", lambda raw: dict(affects_gate=False))
    monkeypatch.setattr(p, "publish", lambda *args: None)
    monkeypatch.setattr(p, "ROOT", tmp_path)
    monkeypatch.setattr(p, "protected", lambda: {})
    monkeypatch.setattr(p, "build", lambda *args: value.copy())
    clock = p.clock_state()
    assert p.main(["--date", "20261209"], clock) == 0
    assert list(clock["phases"]) == p.PHASES
    assert clock["phases"]["launch"]["start_s"] == 0
    assert p.main([]) == 0


@pytest.mark.parametrize("severity,expected", [(-1, True), (0, True), (1, False), (2, False)])
def test_verifier_real_payload(severity, expected, tmp_path, monkeypatch):
    """SCENARIO-REPORT-10016-SEVERITY: parse the actual verifier envelope."""
    report = dict(
        loaded=True,
        max_severity=severity,
        flags=[]
        if severity == -1
        else [dict(severity={0: "info", 1: "warning", 2: "critical"}[severity])],
    )
    log = tmp_path / "report.json"
    log.write_text(json.dumps(dict(reports=[report], flagged_count=int(severity > -1))))
    monkeypatch.setattr(
        p,
        "command",
        lambda name, *args: dict(
            name=name,
            passed=True,
            exit_code=int(severity >= 0),
            timed_out=False,
            stdout_reference=dict(path=str(log)),
        ),
    )
    assert p.qa(tmp_path / "candidate.json", tmp_path, ["verifier_check"])[0]["passed"] is expected
    for bad in [
        {},
        {"reports": []},
        {"reports": [None]},
        {"reports": [report, report]},
        {"reports": [dict(loaded=True)]},
    ]:
        log.write_text(json.dumps(bad))
        assert not p.qa(tmp_path / "candidate.json", tmp_path, ["verifier_check"])[0]["passed"]


def test_smoothed_tie_blocks_and_reordering():
    """SCENARIO-REPORT-10016-SMOOTHED: deterministic full tie-block draws."""
    import hashlib

    ids = ["tied", "below", "above"]
    scores = [0.5, 0.0, 1.0]
    actual = p.smoothed_p([0.5, 0.5], scores, ids)
    draws = [
        (int(hashlib.sha256(f"10012:{key}".encode()).hexdigest()[:13], 16) + 0.5) / 16**13
        for key in ids
    ]
    assert actual == [draws[0], (2 + draws[1]) / 3, draws[2] / 3]
    assert actual[::-1] == p.smoothed_p([0.5, 0.5], scores[::-1], ids[::-1])


def test_published_checksum_identity(data, scored, tmp_path):
    """REQ-REPORT-10016-PROVENANCE: exact typed identity and sha256 checksum."""
    value = p.build(
        data,
        p.compare(data, scored, scored),
        checks(),
        dict(percent_covered=100.0, missing=0, excluded=0),
        "20261209",
        p.clock_state(),
    )
    value["work_directory"] = str(tmp_path)
    path = tmp_path / "artifact.json"
    p.publish(path, value)
    artifact = json.loads(path.read_bytes())
    checksum = artifact.pop("reproducibility_checksum")
    assert checksum.startswith("sha256:") and len(checksum) == 71
    assert checksum == p.canonical_hash(artifact)
    assert artifact["milestone"] == "2026.12.844"
    assert artifact["task_id"] == "exp10016-wiki-rust-parity"
    assert type(artifact["experiment_id"]) is int and artifact["experiment_id"] == 10016
    assert type(artifact["random_seed"]) is int and artifact["random_seed"] == 10016


def test_close_unequal_scores_keep_distinct_ranks():
    """SCENARIO-REPORT-10016-SMOOTHED: nearby unequal null scores stay distinct."""
    assert p.rank_tail([0.5, 0.5], [0.5 + 3e-13]) == [1 / 3]
    assert p.rank_tail([0.5, 0.5], [0.5 + 1e-16]) == [1.0]
