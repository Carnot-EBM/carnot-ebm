"""REQ-REPORT-9992-AUTHORITY/OUTCOMES/SCIENCE/GATES/PROFILE: owned checks."""

from copy import deepcopy
import json
from pathlib import Path
import runpy
import time

import pytest

from carnot.reporting import v842_capstone as c
from carnot.reporting import v842_capstone_evidence as e
from carnot.reporting.v836_capstone import ManifestCache, atomic_json, checksum, read, ref, resolve


@pytest.fixture
def authority(tmp_path, monkeypatch):
    """Use genuine authenticated bytes without running historical producers."""
    monkeypatch.setattr(e, "PINNED", {})
    monkeypatch.setattr(e, "CONFIG_PIN", None)
    old = tmp_path / "old.json"
    atomic_json(old, {"retained": True})
    tasks = []
    for number, task in enumerate(e.TASK_IDS, 9979):
        path = tmp_path / f"{number}.json"
        reference = dict(path=str(path), sha256=None)
        if number < 9992:
            atomic_json(
                path,
                dict(
                    experiment_id=number,
                    task_id=task,
                    milestone=e.MILESTONE,
                    gate_policy=e.POLICY,
                    target_model="fixture_no_inference",
                    verdict_class="null" if number in (9982, 9989) else "positive",
                    honest_verdict="complete_fixture",
                ),
            )
            reference = ref(path)
        tasks.append(dict(experiment_id=number, task_id=task, reference=reference))
    config = dict(
        milestone=e.MILESTONE,
        gate_policy=e.POLICY,
        seed=9992,
        tasks=tasks,
        history=[dict(generation=n, sources={"receipt": ref(old)}) for n in range(789, 842)],
        anchors={k: ref(old) for k in ("prior", "prior_manifest", "design", "queue")},
    )
    path = tmp_path / "config.json"
    atomic_json(path, config)
    return path, config


@pytest.fixture
def work(authority, tmp_path):
    return e.inspect(authority[0], tmp_path / "raw")


@pytest.fixture
def checks():
    return [dict(name=n, passed=True, exit_code=0, timed_out=False) for n in c.REQUIRED]


@pytest.fixture
def coverage():
    return dict(
        percent=100.0,
        complete=True,
        files=[dict(path=p, statements=1, missing=[], excluded=[]) for p in e.OWNED],
    )


@pytest.fixture
def publication():
    return dict(
        gates={f"G{i}": {"pass": i != 2} for i in range(1, 5)},
        paper_ready=False,
        unmet_gates=["G2"],
    )


def build(work, checks, coverage, publication, health=None, identity=None):
    return c.build(
        work, checks, coverage, health or {}, publication, "20261208", 0.0, {}, identity or {}
    )


def test_exact_identity_and_honest_null(work, checks, coverage, publication):
    """REQ-REPORT-9992-OUTCOMES: fourteen identities and scientific boundaries."""
    v = build(work, checks, coverage, publication, dict(failed=["legacy"], timeouts=["legacy"]))
    assert v["milestone"] == "2026.12.842"
    assert v["task_id"] == "exp9992-capstone"
    assert type(v["experiment_id"]) is int and v["experiment_id"] == 9992
    assert len(v["rows"]) == 14 and v["rows"] == v["outcome_rows"] == v["per_unit_rows"]
    assert [r["task_id"] for r in v["rows"]] == e.TASK_IDS
    for n, row in enumerate(v["rows"], 9979):
        assert row["milestone"] == "2026.12.842"
        assert type(row["experiment_id"]) is int and row["experiment_id"] == n
        assert row["task_id"] == e.TASK_IDS[n - 9979]
        assert row["scientific_success_inferred"] is False
    assert v["rows"][3]["verdict_class"] == "null"
    assert v["verdict_class"] == "positive" and v["reconciliation_ready_score"] == 1
    assert v["health_run"]["affects_gate"] is False and v["unmet_gates"] == ["G2"]
    assert v["historical_lineage_count"] == 53
    assert v["MODEL_SPECS"] == [] and v["inference_substrate_class"] == "no_model_load"
    assert v["target_model"] == "not_applicable_no_model_load" and not v["verifier_is_oracle"]
    assert all(d["target_milestone"] == "2026.12.843" for d in v["continuation_decisions"].values())
    assert checksum(v) == v["reproducibility_checksum"]


@pytest.mark.parametrize(
    "field,observed",
    [
        ("experiment_id", 9979.0),
        ("experiment_id", True),
        ("task_id", "other"),
        ("milestone", "2026.12.841"),
        ("gate_policy", "legacy"),
    ],
)
def test_identity_mismatch(authority, field, observed):
    """REQ-REPORT-9992-AUTHORITY: equal-looking IDs cannot authenticate a producer."""
    task = authority[1]["tasks"][0]
    value = read(task["reference"])
    value[field] = observed
    atomic_json(Path(task["reference"]["path"]), value)
    task["reference"] = ref(Path(task["reference"]["path"]))
    row, _ = e.outcome(task, ManifestCache())
    assert field in row["identity_issues"] and row["disposition"] == "disqualified"


@pytest.mark.parametrize(
    "changes,expected",
    [
        ({"verdict_class": "positive"}, "passed"),
        ({"verdict_class": "circular_positive"}, "passed"),
        ({"verdict_class": "null"}, "null"),
        ({"verdict_class": "blocked"}, "blocked"),
        ({"verdict_class": "partial"}, "blocked"),
        ({"status": "blocked"}, "blocked"),
        ({"flagged_adversarial": True}, "disqualified"),
        ({"corrigendum_pending": True}, "disqualified"),
        ({"verdict_class": "unknown"}, "disqualified"),
        ({"gate_check_summary": [{"passed": False}]}, "blocked"),
        ({"gate_check_summary": {"complete": False}}, "blocked"),
    ],
)
def test_dispositions(authority, changes, expected):
    """REQ-REPORT-9992-OUTCOMES: producer scientific outcomes survive reduction."""
    task = authority[1]["tasks"][0]
    value = read(task["reference"])
    value.update(changes)
    atomic_json(Path(task["reference"]["path"]), value)
    task["reference"] = ref(Path(task["reference"]["path"]))
    assert e.outcome(task, ManifestCache())[0]["disposition"] == expected


@pytest.mark.parametrize(
    "severity,flags,code,timeout,loaded,counts,expected",
    [
        (-1, [], 0, False, True, {}, True),
        (0, [{"severity": "info"}], 1, False, True, {}, True),
        (1, [{"severity": "warning"}], 1, False, True, {}, False),
        (2, [{"severity": "critical"}], 1, False, True, {}, False),
        (-1, [], 0, True, True, {}, False),
        (-1, [], 2, False, True, {}, False),
        (-1, [], 0, False, False, {}, False),
        ("bad", [], 0, False, True, {}, False),
        (0, [], 0, False, True, {"warning_count": 1}, False),
        (0, [], 0, False, True, {"critical_count": 1}, False),
        (0, [{"severity": "warning"}], 0, False, True, {}, False),
    ],
)
def test_verifier(tmp_path, severity, flags, code, timeout, loaded, counts, expected):
    """SCENARIO-REPORT-9992-VERIFIER: all four severity branches and count consistency."""
    p = tmp_path / "verifier.json"
    atomic_json(
        p, dict(reports=[dict(loaded=loaded, max_severity=severity, flags=flags, **counts)])
    )
    result = c.verifier_check(dict(exit_code=code, timed_out=timeout, stdout_reference=ref(p)))
    assert result["passed"] is expected and result["verifier_validated"] is expected


def test_malformed_verifier(tmp_path):
    """SCENARIO-REPORT-9992-VERIFIER: malformed stdout fails closed."""
    p = tmp_path / "bad.json"
    p.write_text("not json")
    assert not c.verifier_check(dict(stdout_reference=ref(p)))["passed"]


def test_missing_diagnostic_and_authentication(authority, tmp_path):
    """REQ-REPORT-9992-AUTHORITY: distinguish blocked diagnostics from producer evidence."""
    task = authority[1]["tasks"][2]
    Path(task["reference"]["path"]).unlink()
    task["reference"]["sha256"] = None
    assert e.outcome(task, ManifestCache())[0]["disposition"] == "missing"
    p = tmp_path / "diagnostic.json"
    atomic_json(p, dict(experiment=9981, schema="blocked_gate_check_v1", status="blocked"))
    task["diagnostic_reference"] = ref(p)
    row, _ = e.outcome(task, ManifestCache())
    assert row["disposition"] == "blocked" and not row["producer_authenticated"]
    atomic_json(p, dict(experiment=7))
    task["diagnostic_reference"] = ref(p)
    assert e.outcome(task, ManifestCache())[0]["authentication_issues"]
    atomic_json(Path(task["reference"]["path"]), {})
    assert e.outcome(task, ManifestCache())[0]["authentication_issues"]
    task["reference"] = ref(p)
    atomic_json(p, [])
    task["reference"] = ref(p)
    assert e.outcome(task, ManifestCache())[0]["authentication_issues"]


@pytest.mark.parametrize(
    "defect",
    ["check", "coverage", "publication", "identity", "authentication", "blocked", "missing"],
)
def test_fail_closed(work, checks, coverage, publication, defect):
    """REQ-REPORT-9992-GATES: only current code checks set readiness; upstream blocks stay blocked."""
    if defect == "check":
        checks.pop()
    elif defect == "coverage":
        coverage["complete"] = False
    elif defect == "publication":
        publication["gates"]["G1"]["pass"] = 1
    elif defect in ("identity", "authentication"):
        work[defect + "_issues"].append({"issue": "drift"})
    else:
        work["outcomes"][0]["disposition"] = defect
    v = build(work, checks, coverage, publication)
    assert v["verdict_class"] == ("blocked" if defect in ("blocked", "missing") else "disqualified")
    assert v["reconciliation_ready_score"] == int(
        defect in ("identity", "authentication", "blocked", "missing")
    )


def test_contract_anchor_lineage_and_manifest_drift(authority, tmp_path, monkeypatch):
    """SCENARIO-REPORT-9992-REPLAY: no manifest or historical bytes can be silently replaced."""
    path, config = authority
    monkeypatch.setattr(e, "CONFIG_PIN", "sha256:wrong")
    with pytest.raises(ValueError, match="manifest_drift"):
        e.inspect(path, tmp_path / "pin")
    monkeypatch.setattr(e, "CONFIG_PIN", None)
    monkeypatch.setattr(e, "PINNED", {"prior": "sha256:wrong"})
    with pytest.raises(ValueError, match="anchor_drift"):
        e.inspect(path, tmp_path / "anchor")
    monkeypatch.setattr(e, "PINNED", {})
    bad = deepcopy(config)
    bad["history"].pop()
    atomic_json(path, bad)
    with pytest.raises(ValueError, match="contract_drift"):
        e.inspect(path, tmp_path / "contract")
    atomic_json(path, config)
    Path(config["history"][0]["sources"]["receipt"]["path"]).write_text("{}")
    assert e.inspect(path, tmp_path / "drift")["authentication_issues"]


def test_rollover_and_tree_authentication(tmp_path):
    """REQ-REPORT-9992-AUTHORITY: relocation accepts only byte-identical retained evidence."""
    p = tmp_path / "old.json"
    atomic_json(p, {"retained": "null"})
    reference = ref(p)
    moved = tmp_path / "preserved.json"
    p.rename(moved)
    reference["relocations"] = [str(moved)]
    assert resolve(reference) == moved
    e.authenticate_tree([{"nested": reference}, None])
    moved.write_text("{}")
    with pytest.raises(ValueError, match="input_drift"):
        e.authenticate_tree(reference)


def test_science_summaries_preserve_observed_and_intended(authority, tmp_path):
    """REQ-REPORT-9992-SCIENCE: intended twelve-benchmark N=3500 is never invented measurement."""
    path, config = authority
    task = config["tasks"][10]
    v = read(task["reference"])
    v.update(
        twelve_benchmark_mycelium_meta_update=dict(
            benchmark_count=12,
            total_sealed_test_items=3500,
            grounded_long_form_synthesis=dict(benchmark_count=3, total_sealed_test_items=900),
        ),
        pooled_random_effects_summary={"point": -0.01},
        scientific_limitations=["dependent cohorts"],
    )
    atomic_json(Path(task["reference"]["path"]), v)
    task["reference"] = ref(Path(task["reference"]["path"]))
    atomic_json(path, config)
    work = e.inspect(path, tmp_path / "science")
    s = work["summaries"]["twelve_benchmark_mycelium_summary"]
    assert s["benchmark_count"] == 12 and s["total_sealed_test_items"] == 3500
    assert read(s["measurements"])["pooled_random_effects_summary"]["point"] == -0.01
    assert not s["scientific_success_inferred"]


def test_replay_and_rehashed_tamper(work, checks, coverage, publication, tmp_path):
    """SCENARIO-REPORT-9992-REPLAY: checksum repair cannot authenticate invented claims."""
    p = tmp_path / "value.json"
    value = build(work, checks, coverage, publication)
    atomic_json(p, value)
    assert c.replay(p)["replay_passed"]
    value["g1"] = not value["g1"]
    atomic_json(p, value)
    with pytest.raises(ValueError, match="checksum_drift"):
        c.replay(p)
    value["reproducibility_checksum"] = checksum(value)
    atomic_json(p, value)
    with pytest.raises(ValueError, match="reduction_drift"):
        c.replay(p)


def test_replay_receipts_and_coverage(work, checks, coverage, publication, tmp_path, monkeypatch):
    """SCENARIO-REPORT-9992-REPLAY: receipts and measured coverage are authenticated."""
    p = tmp_path / "value.json"
    stdout = tmp_path / "publication.json"
    atomic_json(stdout, publication)
    publication["measurement_receipt"] = dict(stdout_reference=ref(stdout))
    coverage_path = tmp_path / ".coverage"
    coverage_path.write_bytes(b"data")
    coverage["data_reference"] = ref(coverage_path)
    monkeypatch.setattr(c, "coverage_result", lambda _: coverage)
    value = build(work, checks, coverage, publication)
    atomic_json(p, value)
    assert c.replay(p)["replay_passed"]
    monkeypatch.setattr(c, "coverage_result", lambda _: {})
    with pytest.raises(ValueError, match="coverage_drift"):
        c.replay(p)
    monkeypatch.setattr(c, "coverage_result", lambda _: coverage)
    value["publication_gate_snapshot"]["paper_ready"] = True
    value = build(work, checks, coverage, value["publication_gate_snapshot"])
    atomic_json(p, value)
    with pytest.raises(ValueError, match="publication_drift"):
        c.replay(p)


def test_clock_receipt_drift(work, checks, coverage, publication, tmp_path):
    """REQ-REPORT-9992-PROFILE: runner clock receipts cannot be silently rewritten."""
    clock = tmp_path / "clock.json"
    atomic_json(clock, {"start": 1})
    identity = dict(task_clock_reference=ref(clock), task_timestamps={"start": 2})
    value = build(work, checks, coverage, publication, identity=identity)
    path = tmp_path / "value.json"
    atomic_json(path, value)
    with pytest.raises(ValueError, match="task_clock_drift"):
        c.replay(path)


def test_qualification_accounting(tmp_path, monkeypatch):
    """REQ-REPORT-9992-GATES: inventory AST consumers; account for all owned statements."""

    class Tracer:
        def __init__(self, **kwargs):
            pass

        def set_option(self, *args):
            pass

        def load(self):
            pass

        def analysis2(self, name):
            return name, [1], [], [], ""

    monkeypatch.setattr(c, "Coverage", Tracer)
    (tmp_path / ".coverage").write_bytes(b"data")
    monkeypatch.setattr(c, "code_importers", lambda *a: ["tests/python/test_extra.py"])
    monkeypatch.setattr(
        c, "run", lambda name, *a, **kw: dict(name=name, passed=True, exit_code=0, timed_out=False)
    )
    checks, cov = c.qualify(tmp_path)
    assert cov["complete"] and cov["percent"] == 100.0
    assert checks[1]["importers"] == ["tests/python/test_extra.py"]


def test_cli_entrypoint(monkeypatch):
    """REQ-REPORT-9992-PROFILE: execute actual CLI dispatch under statement tracing."""
    monkeypatch.setattr(c, "main", lambda **kwargs: 0)
    with pytest.raises(SystemExit) as result:
        runpy.run_path(str(e.ROOT / e.CLI), run_name="__main__")
    assert result.value.code == 0


def test_main_ordering_clocks_and_health(
    work, checks, coverage, publication, tmp_path, monkeypatch
):
    """REQ-REPORT-9992-PROFILE/GATES: gate first, bounded health second, atomic publish last."""
    monkeypatch.setattr(c, "inspect", lambda *a, **k: deepcopy(work))
    monkeypatch.setattr(c, "qualify", lambda _: (deepcopy(checks[:-3]), coverage))
    calls = []
    fail_final = [False]

    def run(name, argv, logs, **kwargs):
        calls.append((name, kwargs))
        p = logs / (name + ".stdout")
        atomic_json(
            p,
            publication
            if name == "publication_gates"
            else dict(reports=[dict(loaded=True, max_severity=-1, flags=[])]),
        )
        return dict(
            name=name,
            passed=not (fail_final[0] and name == "publication_strict_rows"),
            exit_code=0,
            timed_out=False,
            stdout_reference=ref(p),
        )

    monkeypatch.setattr(c, "run", run)
    output = tmp_path / "deliverable.json"
    start = time.monotonic()
    assert c.main(["--output", str(output)], runner_start=start) == 0
    v = json.loads(output.read_bytes())
    assert v["milestone"] == "2026.12.842" and v["task_id"] == "exp9992-capstone"
    assert type(v["experiment_id"]) is int and v["experiment_id"] == 9992
    names = [name for name, _ in calls]
    assert (
        names.index("strict_rows")
        < names.index("historical_e2e")
        < names.index("repository_health")
    )
    assert (
        sum(kw["deadline"] for name, kw in calls if name in ("historical_e2e", "repository_health"))
        <= 180
    )
    assert list(v["phase_timings_s"]) == sorted(c.PHASES)
    assert set(v["task_timestamps"]) >= {"started_at_utc", "ended_at_utc", "wall_time_s"}
    assert read(v["task_clock_reference"]) == v["task_timestamps"]
    spans = v["phase_monotonic_spans"]
    assert [s["phase"] for s in spans] == list(c.PHASES)
    log = Path(v["phase_log_reference"]["path"]).read_text().splitlines()
    assert [json.loads(line)["phase"] for line in log] == list(c.PHASES)
    assert spans[0]["start_monotonic"] == start
    assert all(a["end_monotonic"] == b["start_monotonic"] for a, b in zip(spans, spans[1:]))
    monkeypatch.setattr(c, "replay", lambda _: {})
    assert c.main(["--replay", str(output)]) == 0
    with pytest.raises(ValueError, match="run_date"):
        c.main(["--date", "wrong"])
    fail_final[0] = True
    assert c.main(["--output", str(tmp_path / "rejected.json")]) == 1
    assert not (tmp_path / "rejected.json").exists()


def test_disqualified_producer_remains_honest(work, checks, coverage, publication):
    """REQ-REPORT-9992-OUTCOMES: reconciling a disqualification does not undo it."""
    work["outcomes"][11].update(disposition="disqualified", verdict_class="disqualified")
    value = build(work, checks, coverage, publication)
    assert value["rows"][11]["verdict_class"] == "disqualified"
    assert value["verdict_class"] == "positive"
    assert value["current_science_paper_ready"] is False


@pytest.mark.parametrize("bounds", [[0], [0] * 8 + [-1], [float("nan")] * 9])
def test_phase_boundary_validation(bounds):
    """REQ-REPORT-9992-PROFILE: reject malformed clocks, never assert latency."""
    with pytest.raises(ValueError, match="phase_boundaries"):
        c.phase_timings(bounds)


def test_phase_measurements():
    """REQ-REPORT-9992-PROFILE: preserve eight disjoint measured phases."""
    assert c.phase_timings(list(range(9))) == dict.fromkeys(c.PHASES, 1)


def test_upstream_invocation_provenance_stays_separate(authority, tmp_path):
    """REQ-REPORT-9992-PROFILE: upstream GPU work is never current invocation evidence."""
    path, config = authority
    task = config["tasks"][2]
    value = read(task["reference"])
    value.update(
        target_model=dict(hf_id="pinned/model", sha256="sha256:model", inference_invoked=True),
        model_invocation_counts=dict(forward_calls_completed=532),
        qualified_runtime_config_pad1024=dict(pad_length=1024),
    )
    atomic_json(Path(task["reference"]["path"]), value)
    task["reference"] = ref(Path(task["reference"]["path"]))
    atomic_json(path, config)
    work = e.inspect(path, tmp_path / "upstream")
    summary = work["summaries"]["pad1024_runtime_summary"]
    assert summary["target_model"] == dict(hf_id="pinned/model", sha256="sha256:model")
    assert "inference_invoked" not in json.dumps(work)
    assert read(summary["producer_invocation_counts_reference"])["forward_calls_completed"] == 532
    assert read(summary["qualified_runtime_config_pad1024_reference"])["pad_length"] == 1024
    assert read(summary["measurements"])["target_model"]["inference_invoked"] is True
