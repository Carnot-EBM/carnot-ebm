"""V836: REQ-REPORT-9912-AUTHORITY/OUTCOMES/GATES/PROFILE/CONTINUATION.

Private fixtures exercise the existing thirteen-task reporting contract for V836.
"""

from copy import deepcopy
import json
from pathlib import Path
import runpy
import subprocess
import sys

from coverage import Coverage
import pytest

from carnot.reporting import v836_capstone as c


@pytest.fixture
def authority(tmp_path, monkeypatch):
    """Use tiny local files so no historical Python is imported for test setup."""

    def save(name, value):
        path = tmp_path / name
        c.atomic_json(path, value)
        return c.ref(path)

    monkeypatch.setattr(c, "PINNED", {})
    tasks = []
    for number in range(9900, 9913):
        reference = dict(path=str(tmp_path / f"{number}.json"), sha256=None)
        if number < 9912:
            value = dict(
                experiment_id=number,
                task_id=c.TASK_IDS[number - 9900],
                milestone="2026.12.836",
                verdict_class="positive",
                honest_verdict="complete_positive_fixture",
                fixture_ready_score=1,
            )
            if number == 9901:
                value.update(
                    verdict_class="null",
                    honest_verdict="complete_null_fixture",
                    pad512_runtime_ready_score=0,
                )
            if number == 9902:
                value.update(verdict_class="null", victris_v37_ready_score=1)
            if number == 9904:
                value = dict(
                    experiment_id=number,
                    task_id=c.TASK_IDS[number - 9900],
                    milestone="2026.12.836",
                    status="blocked",
                    honest_verdict="blocked_gate_check_failed",
                )
            if number == 9905:
                value.update(verdict_class="disqualified")
            reference = save(f"{number}.json", value)
        tasks.append(
            dict(experiment_id=number, task_id=c.TASK_IDS[number - 9900], reference=reference)
        )
    historical = save("historical.json", {"original": True})
    contract = save(
        "contract.json",
        dict(
            history=[dict(generation=n, sources={"immutable": historical}) for n in range(789, 836)]
        ),
    )
    config = dict(
        history=[dict(generation=n, sources={"immutable": historical}) for n in range(789, 836)],
        gate_policy=c.POLICY,
        milestone="2026.12.836",
        seed=9912,
        tasks=tasks,
        prior=save(
            "prior.json", dict(outcome_rows=[{"retained": "null"}], compact_table_references={})
        ),
        contract=contract,
        prior_manifest=historical,
        retro=historical,
        historical_module=historical,
        contracts={"queue": historical, "design": historical},
        continuation_conditions={name: ["exact fixture condition"] for name in c.BRANCHES},
    )
    path = tmp_path / "config.json"
    c.atomic_json(path, config)
    return path, config


@pytest.fixture
def work(authority, tmp_path):
    return c.inspect(authority[0], tmp_path / "raw")


@pytest.fixture
def checks():
    return [dict(name=name, passed=True, exit_code=0, timed_out=False) for name in c.REQUIRED]


@pytest.fixture
def coverage():
    return dict(
        percent=100.0,
        complete=True,
        files=[dict(path=name, statements=1, missing=[], excluded=[]) for name in c.OWNED],
    )


def build(work, checks, coverage, **kwargs):
    return c.build(
        work,
        checks,
        coverage,
        kwargs.get("health", {}),
        kwargs.get(
            "publication",
            {
                "paper_ready": True,
                "gates": {f"G{i}": {"pass": True} for i in range(1, 5)},
                "unmet_gates": [],
                "reports": [{"loaded": True, "max_severity": 0, "flags": []}],
            },
        ),
        "20261207",
        0.0,
        kwargs.get("timings", {}),
        {"fixture": True},
    )


def test_honest_outcomes_and_health_independence(work, checks, coverage):
    """SCENARIO-REPORT-9912-AUTHORITY: null and blocked producers never become wins."""
    value = build(work, checks, coverage, health=dict(failed=["old"], timeouts=["old"]))
    assert value["reconciliation_ready_score"] == 1
    assert len(value["outcome_rows"]) == 13
    assert [r["disposition"] for r in value["outcome_rows"][:8]] == [
        "passed",
        "null",
        "null",
        "passed",
        "blocked",
        "disqualified",
        "passed",
        "passed",
    ]
    assert value["outcome_rows"][4]["verdict_class"] is None
    assert value["outcome_rows"][2]["readiness"]["victris_v37_ready_score"] == 1
    assert value["current_science_paper_ready"] is False
    assert value["health_run"]["affects_gate"] is False
    assert list(value["continuation_decisions"]) == list(c.BRANCHES)
    assert value["milestone"] == "2026.12.836"
    assert value["target_model"] == "not_applicable_no_model_load"
    assert value["MODEL_SPECS"] == []
    assert value["generated_tokens"] == 0
    assert value["preconditions_checked"]
    assert "publication_blocker_count" not in value
    assert (
        c.inspect(authority_path := Path(work["config_reference"]["path"]), Path(work["raw"]))
        == work
    )
    assert authority_path.exists()


@pytest.mark.parametrize("field", ["checks", "coverage", "timeout", "unrun", "missing_lines"])
def test_current_checks_must_run(work, checks, coverage, field):
    """SCENARIO-REPORT-9912-GATES: no absent or failed check can establish readiness."""
    if field == "checks":
        checks = []
    elif field == "coverage":
        coverage["percent"] = 99.0
    elif field == "timeout":
        checks[0]["timed_out"] = True
    elif field == "unrun":
        checks[0]["not_run"] = True
    else:
        coverage["files"][0]["missing"] = [1]
    assert (
        build(work, checks, coverage)["honest_verdict"]
        == "complete_disqualified_v836_reconciliation"
    )


def test_science_requires_exact_integer_scores(work, checks, coverage):
    """SCENARIO-REPORT-9912-SCIENCE: paper gates and science have independent operands."""
    for generalization, cost, expected in [
        (1, 1, True),
        (0, 1, False),
        (True, 1, False),
        (1, "1", False),
    ]:
        work["science_operands"] = dict(
            independent_generalization_score=generalization, service_cost_ready_score=cost
        )
        assert build(work, checks, coverage)["current_science_paper_ready"] is expected


def test_resolve_relocation_and_drift(authority, tmp_path):
    """SCENARIO-REPORT-9912-AUTHORITY: rollover may move paths but never change bytes."""
    path, config = authority
    active = Path(config["contracts"]["queue"]["path"])
    preserved = tmp_path / "preserved.json"
    preserved.write_bytes(active.read_bytes())
    reference = dict(c.ref(active), relocations=[str(preserved)])
    assert c.resolve(reference) == active
    active.write_text("changed")
    assert c.resolve(reference) == preserved
    preserved.unlink()
    with pytest.raises(ValueError, match="input_drift"):
        c.resolve(reference)
    with pytest.raises(ValueError, match="input_drift"):
        c.inspect(path, tmp_path / "bad")


def test_missing_and_identity_drift(authority, tmp_path):
    """SCENARIO-REPORT-9912-AUTHORITY: new or mislabeled inputs require new pins."""
    path, config = authority
    config["tasks"][7]["reference"]["sha256"] = None
    c.atomic_json(path, config)
    c.atomic_json(Path(config["tasks"][7]["reference"]["path"]), {})
    with pytest.raises(ValueError, match="missing_input_appeared"):
        c.inspect(path, tmp_path / "raw")
    Path(config["tasks"][7]["reference"]["path"]).unlink()
    producer = Path(config["tasks"][0]["reference"]["path"])
    c.atomic_json(producer, dict(experiment_id=1))
    config["tasks"][0]["reference"] = c.ref(producer)
    c.atomic_json(path, config)
    assert c.inspect(path, tmp_path / "raw")["outcomes"][0]["disposition"] == "disqualified"


@pytest.mark.parametrize("mutation", ["tasks", "history", "policy"])
def test_contract_rejection(authority, tmp_path, mutation):
    """REQ-REPORT-9912-AUTHORITY: all eleven slots and historical generations are required."""
    path, config = authority
    if mutation == "tasks":
        config["tasks"].pop()
    elif mutation == "policy":
        config["gate_policy"] = "old"
    else:
        contract = Path(config["contract"]["path"])
        config["history"] = []
    c.atomic_json(path, config)
    with pytest.raises(ValueError, match="contract_drift"):
        c.inspect(path, tmp_path / "bad")


def test_compactness_monotonicity_and_summary_sidecar(tmp_path, monkeypatch):
    """SCENARIO-REPORT-9912-GATES: size and ordering checks are independent of speed."""
    c.atomic_json(tmp_path / "ok.json", {"small": True})
    assert c.compact(tmp_path, "small", {"x": 1}) == {"x": 1}
    assert c.compact(tmp_path, "large", {"x": "a" * 9000})["sha256"]
    assert list(c.phase_timings([0, 1, 2, 3, 4, 5]).values()) == [1, 1, 1, 1, 1]
    for boundaries in [[0], [0, 1, 2, 3, 4, float("nan")], [0, 1, 3, 2, 4, 5]]:
        with pytest.raises(ValueError, match="phase_boundaries"):
            c.phase_timings(boundaries)
    monkeypatch.setattr(c, "MAX_BYTES", 30)
    with pytest.raises(ValueError, match="primary_size"):
        c.guard({"x": "x" * 40})


def test_subprocess_receipts_heartbeat_and_timeout(tmp_path, monkeypatch):
    """REQ-REPORT-9912-GATES: failures and process safety stops retain exact receipts."""
    assert c.run("success", [sys.executable, "-c", "print('ok')"], tmp_path)["passed"]
    assert not c.run("failure", [sys.executable, "-c", "raise SystemExit(2)"], tmp_path)["passed"]
    assert c.run(
        "timeout", [sys.executable, "-c", "import time; time.sleep(10)"], tmp_path, deadline=0
    )["timed_out"]
    original = subprocess.Popen.wait
    calls = []

    def wait_once(child, timeout=None):
        if not calls:
            calls.append(True)
            raise subprocess.TimeoutExpired("fixture", 60)
        return original(child, timeout=timeout)

    monkeypatch.setattr(subprocess.Popen, "wait", wait_once)
    assert c.run("heartbeat", [sys.executable, "-c", "pass"], tmp_path)["passed"]


def test_coverage_from_real_statement_data(tmp_path):
    """REQ-REPORT-9912-GATES: derive coverage from executed lines without exclusions."""
    tracer = Coverage(data_file=str(tmp_path / ".coverage"), config_file=False)
    tracer.start()
    c.progress("coverage_probe")
    tracer.stop()
    tracer.save()
    result = c.coverage_result(tmp_path)
    assert result["percent"] < 100
    assert not result["complete"]
    assert all(not row["excluded"] for row in result["files"])


def test_qualify_and_consumer_discovery(tmp_path, monkeypatch, coverage):
    """REQ-REPORT-9912-GATES: discover AST consumers and include every test importer."""
    assert c.consumers(c.ROOT) == []
    (tmp_path / "tests").mkdir()
    consumer = tmp_path / "tests/test_consumer.py"
    consumer.write_text("from carnot.reporting import v836_capstone\n")
    assert c.consumers(tmp_path) == ["tests/test_consumer.py"]
    monkeypatch.setattr(c, "consumers", lambda root: ["tests/test_consumer.py"])
    calls = []

    def run(name, argv, logs, **kwargs):
        calls.append((name, argv))
        return dict(name=name, passed=True, exit_code=0, timed_out=False)

    monkeypatch.setattr(c, "run", run)
    monkeypatch.setattr(c, "coverage_result", lambda raw: coverage)
    checks, _ = c.qualify(tmp_path / "validation")
    assert "tests/test_consumer.py" in calls[0][1]
    assert checks[1]["passed"]
    assert [r["name"] for r in checks] == list(c.REQUIRED[:7])


def test_replay_rejects_rehashed_claims(work, checks, coverage, tmp_path):
    """SCENARIO-REPORT-9912-AUTHORITY: rehashing cannot bless edited claims or code."""
    path = tmp_path / "candidate.json"
    value = build(work, checks, coverage)
    c.atomic_json(path, value)
    assert c.replay(path)["replay_passed"]
    for field, replacement in [
        ("current_science_paper_ready", True),
        ("reconciliation_ready_score", 0),
        ("outcome_rows", []),
        ("milestone", "2026.12.828"),
    ]:
        changed = deepcopy(value)
        changed[field] = replacement
        changed["reproducibility_checksum"] = c.checksum(changed)
        c.atomic_json(path, changed)
        with pytest.raises((ValueError, AssertionError), match="reduction_drift|milestone_drift"):
            c.replay(path)
    c.atomic_json(path, value)
    source = Path(work["config_reference"]["path"])
    source.write_text("{}")
    with pytest.raises(ValueError, match="input_drift"):
        c.replay(path)


def test_main_orchestration_and_private_output(work, checks, coverage, tmp_path, monkeypatch):
    """SCENARIO-REPORT-9912-GATES: private output owns scratch; health cannot veto gates."""
    output = tmp_path / "private/result.json"
    calls = []
    monkeypatch.setattr(c, "inspect", lambda *args, **kwargs: work)
    monkeypatch.setattr(c, "qualify", lambda raw: (deepcopy(checks[:7]), coverage))

    def run(name, argv, logs, **kwargs):
        calls.append((name, argv, logs, kwargs))
        logs.mkdir(parents=True, exist_ok=True)
        stdout = logs / (name + ".stdout")
        c.atomic_json(
            stdout,
            {
                "paper_ready": True,
                "gates": {},
                "reports": [{"loaded": True, "max_severity": 0, "flags": []}],
            },
        )
        passed = name != "repository_health"
        return dict(
            name=name,
            argv=argv,
            passed=passed,
            exit_code=0 if passed else 1,
            timed_out=False,
            wall_time_s=0,
            stdout_reference=c.ref(stdout),
        )

    monkeypatch.setattr(c, "run", run)
    assert c.main(["--date", "20261207", "--output", str(output)]) == 0
    value = json.loads(output.read_text())
    assert value["reconciliation_ready_score"] == 1
    assert value["health_run"]["failed"]
    e2e_argv = next(argv for name, argv, _, _ in calls if name == "historical_e2e")
    assert "tests/python/test_v835_capstone_9899.py" in e2e_argv
    assert all((c.ROOT / arg).is_file() for arg in e2e_argv if arg.startswith("tests/"))
    assert all(logs.is_relative_to(output.parent) for _, _, logs, _ in calls)
    assert dict((n, k) for n, _, _, k in calls)["repository_health"]["deadline"] == 180
    assert c.main(["--replay", str(output)]) == 0
    with pytest.raises(ValueError, match="run_date"):
        c.main(["--date", "bad"])

    def failed_run(name, argv, logs, **kwargs):
        return dict(name=name, passed=False, exit_code=1, timed_out=False)

    monkeypatch.setattr(c, "run", failed_run)
    with pytest.raises(ValueError, match="publication_gate_unrun"):
        c.main(["--output", str(output)])


def test_cli_entrypoint(monkeypatch):
    """REQ-REPORT-9912-GATES: execute both import and direct command entry paths."""
    runpy.run_path(str(c.ROOT / c.CLI), run_name="fixture")
    monkeypatch.setattr(c, "main", lambda: 0)
    with pytest.raises(SystemExit) as stopped:
        runpy.run_path(str(c.ROOT / c.CLI), run_name="__main__")
    assert stopped.value.code == 0


def test_replay_authenticates_publication_logs_and_coverage(work, checks, coverage, tmp_path):
    """SCENARIO-REPORT-9912-GATES: receipts and statement counts remain replay inputs."""
    stdout, stderr = tmp_path / "pub.stdout", tmp_path / "pub.stderr"
    c.atomic_json(stdout, {"paper_ready": True})
    stderr.write_text("")
    receipt = dict(stdout_reference=c.ref(stdout), stderr_reference=c.ref(stderr))
    checks[0].update(receipt)
    publication = dict(paper_ready=True, measurement_receipt=receipt)
    path = tmp_path / "replay.json"
    c.atomic_json(path, build(work, checks, coverage, publication=publication))
    assert c.replay(path)["replay_passed"]
    publication["paper_ready"] = False
    c.atomic_json(path, build(work, checks, coverage, publication=publication))
    with pytest.raises(ValueError, match="publication_drift"):
        c.replay(path)
    tracer = Coverage(data_file=str(tmp_path / ".coverage"), config_file=False)
    tracer.start()
    c.progress("probe")
    tracer.stop()
    tracer.save()
    measured = c.coverage_result(tmp_path)
    measured["percent"] = 100.0
    c.atomic_json(path, build(work, checks, measured))
    with pytest.raises(ValueError, match="coverage_drift"):
        c.replay(path)


def test_final_validation_failure_disqualifies(work, checks, coverage, tmp_path, monkeypatch):
    """SCENARIO-REPORT-9912-GATES: final positive candidate must pass validation too."""
    monkeypatch.setattr(c, "inspect", lambda *args, **kwargs: work)
    monkeypatch.setattr(c, "qualify", lambda raw: (deepcopy(checks[:7]), coverage))

    def run(name, argv, logs, **kwargs):
        logs.mkdir(parents=True, exist_ok=True)
        stdout = logs / (name + ".stdout")
        c.atomic_json(
            stdout,
            {
                "paper_ready": True,
                "gates": {f"G{i}": {"pass": True} for i in range(1, 5)},
                "unmet_gates": [],
                "reports": [{"loaded": True, "max_severity": 0, "flags": []}],
            },
        )
        passed = name != "publication_strict_rows"
        return dict(
            name=name,
            passed=passed,
            exit_code=0 if passed else 1,
            timed_out=False,
            wall_time_s=0,
            stdout_reference=c.ref(stdout),
        )

    monkeypatch.setattr(c, "run", run)
    output = tmp_path / "failed.json"
    assert c.main(["--output", str(output)]) == 1
    assert json.loads(output.read_text())["reconciliation_ready_score"] == 0


@pytest.mark.parametrize("kind", ["design", "queue"])
def test_preserved_checkout_contract_fallback(tmp_path, monkeypatch, kind):
    """SCENARIO-REPORT-9912-AUTHORITY: stale relocations retain original pins."""
    original, archive_name = {
        "design": (
            "openspec/change-proposals/research-roadmap-vNEXT.md",
            "openspec/change-proposals/research-roadmap-v835-preserved-20261207.md",
        ),
        "queue": (
            "research-roadmap.yaml",
            "openspec/change-proposals/research-roadmap-v835-queue-preserved-20261207.yaml",
        ),
    }[kind]
    archive = tmp_path / archive_name
    archive.parent.mkdir(parents=True, exist_ok=True)
    archive.write_text("original V835")
    reference = dict(
        path=str(tmp_path / original),
        sha256=c.digest(archive),
        relocations=[str(tmp_path / "old-preservation-name")],
    )
    Path(reference["path"]).write_text("successor V836")
    monkeypatch.setattr(c, "ROOT", tmp_path)
    c.atomic_json(tmp_path / c.CONFIG, {"preserved_paths": {reference["path"]: [str(archive)]}})
    assert c.resolve(reference) == archive
    private = tmp_path / "private"
    private.write_text("changed private bytes")
    with pytest.raises(ValueError, match="input_drift"):
        c.resolve(dict(reference, path=str(private), relocations=[]))
    archive.write_text("changed archive")
    with pytest.raises(ValueError, match="input_drift"):
        c.resolve(reference)
    archive.unlink()
    with pytest.raises(ValueError, match="input_drift"):
        c.resolve(reference)


@pytest.mark.parametrize("gate", ["G1", "G2", "G3", "G4"])
def test_publication_gate_snapshot_are_required(work, checks, coverage, gate):
    """SCENARIO-REPORT-9912-SCIENCE: exact gates constrain the two science scores."""
    work["science_operands"] = dict(independent_generalization_score=1, service_cost_ready_score=1)
    publication = dict(
        paper_ready=True, gates={f"G{i}": {"pass": True} for i in range(1, 5)}, unmet_gates=[]
    )
    assert build(work, checks, coverage, publication=publication)["current_science_paper_ready"]
    publication["gates"][gate]["pass"] = False
    publication["unmet_gates"] = [gate]
    value = build(work, checks, coverage, publication=publication)
    assert value["current_science_paper_ready"] is False
    assert value["publication_gate_snapshot"] == publication
    assert value["unmet_gates"] == [gate]


def test_manifest_history_and_continuation_are_preserved(authority, tmp_path):
    """SCENARIO-REPORT-9912-CONTINUATION: original lineage and boundaries stay exact."""
    path, config = authority
    before = path.read_bytes()
    work = c.inspect(path, tmp_path / "raw")
    assert path.read_bytes() == before
    assert c.read(work["sidecars"]["lineage"]) == config["history"]
    assert [h["generation"] for h in config["history"]] == list(range(789, 836))
    assert set(work["continuation_conditions"]) == {
        "readme_rust_parity",
        "readme_cohort_and_shards",
        "readme_science_outcome",
        "shifted_learning",
        "readme_cost",
        "victris_v37",
        "next_independent_corpus",
    }


def test_gate_blocked_overrides_positive_claim(authority, tmp_path):
    """REQ-REPORT-9912-AUTHORITY: failed producer gates cannot supply paper operands."""
    path, config = authority
    for number, score in [
        (9909, "independent_generalization_score"),
        (9910, "service_cost_ready_score"),
    ]:
        task = config["tasks"][number - 9900]
        producer = Path(task["reference"]["path"])
        c.atomic_json(
            producer,
            dict(
                experiment_id=number,
                task_id=task["task_id"],
                milestone="2026.12.836",
                verdict_class="positive",
                honest_verdict="complete_positive_fixture",
                gate_check_summary=[dict(passed=False)],
                **{score: 1},
            ),
        )
        task["reference"] = c.ref(producer)
    c.atomic_json(path, config)
    work = c.inspect(path, tmp_path / "raw")
    assert all(work["science_operands"][key] is None for key in work["science_operands"])
    assert all(
        row["disposition"] == "blocked" for row in [work["outcomes"][9], work["outcomes"][10]]
    )


def test_null_primary_is_not_scientific_success(authority, tmp_path):
    """SCENARIO-REPORT-9912-AUTHORITY: authenticated JSON null stays a null outcome."""
    path, config = authority
    task = config["tasks"][5]
    source = Path(task["reference"]["path"])
    c.atomic_json(source, None)
    task["reference"] = c.ref(source)
    c.atomic_json(path, config)
    work = c.inspect(path, tmp_path / "null")
    assert work["outcomes"][5]["disposition"] == "disqualified"
    assert work["outcomes"][5]["verdict_class"] == "null"
    assert work["outcomes"][5]["identity_issues"] == ["experiment_id", "task_id", "milestone"]
    assert work["science_operands"]["independent_generalization_score"] is None


@pytest.mark.parametrize(
    "severity", ["info", "warning", "critical", "empty", "malformed", "timeout"]
)
def test_verifier_severity_is_semantic(tmp_path, severity):
    """SCENARIO-REPORT-9912-GATES: information alone passes even with exit one."""
    path = tmp_path / "verifier.json"
    row = dict(loaded=True, max_severity=0, flags=[dict(severity=severity)])
    if severity == "empty":
        row.update(max_severity=-1, flags=[])
    c.atomic_json(path, dict(reports=[row]))
    if severity == "malformed":
        path.write_text("{")
    result = c.verifier_check(
        dict(
            name="adversarial",
            passed=False,
            exit_code=1,
            timed_out=severity == "timeout",
            stdout_reference=c.ref(path),
        )
    )
    assert result["passed"] is (severity in ("info", "empty"))


def test_dialogue_and_science_boundaries(work, checks, coverage):
    """SCENARIO-REPORT-9912-SCIENCE: every dialogue shard remains an upstream receipt."""
    value = build(work, checks, coverage)
    summary = value["readme_cohort_and_shards_summary"]
    assert summary["source_experiments"] == [9901, 9903, 9904, 9905]
    assert [row["source_experiment"] for row in summary["shards"]] == [9903, 9904, 9905]
    assert all(not row["scientific_success_inferred"] for row in value["outcome_rows"])
    work["science_operands"] = dict(independent_generalization_score=1, service_cost_ready_score=1)
    checks[0]["passed"] = False
    assert build(work, checks, coverage)["current_science_paper_ready"] is False


@pytest.mark.parametrize(
    ("reported", "honest", "expected"),
    [
        ("positive", "complete_null_fixture", "null"),
        ("positive", "complete_disqualified_fixture", "disqualified"),
        ("partial", "complete_partial_fixture", "disqualified"),
        ("blocked", "complete_positive_fixture", "blocked"),
    ],
)
def test_negative_verdict_cannot_be_upgraded(authority, tmp_path, reported, honest, expected):
    """SCENARIO-REPORT-9912-AUTHORITY: contradictory positive claims fail conservatively."""
    path, config = authority
    task = config["tasks"][0]
    producer = Path(task["reference"]["path"])
    c.atomic_json(
        producer,
        dict(
            experiment_id=9900,
            task_id=task["task_id"],
            milestone="2026.12.836",
            verdict_class=reported,
            honest_verdict=honest,
        ),
    )
    task["reference"] = c.ref(producer)
    c.atomic_json(path, config)
    assert c.inspect(path, tmp_path / "negative")["outcomes"][0]["disposition"] == expected


def test_explicit_producer_alias(authority, tmp_path):
    """SCENARIO-REPORT-9912-AUTHORITY: pin known aliases without rewriting producer claims."""
    path, config = authority
    task = config["tasks"][2]
    producer = Path(task["reference"]["path"])
    original = json.loads(producer.read_text())
    original["task_id"] = "exp9902-historical-producer-name"
    c.atomic_json(producer, original)
    task["reference"] = c.ref(producer)
    task["producer_task_id"] = original["task_id"]
    c.atomic_json(path, config)
    row = c.inspect(path, tmp_path / "alias")["outcomes"][2]
    assert row["task_id"] == c.TASK_IDS[2]
    assert row["reported_task_id"] == original["task_id"]
    assert row["disposition"] == "disqualified"
    assert row["identity_issues"] == ["task_id"]


def test_stale_manifest_milestone(authority, tmp_path):
    """SCENARIO-REPORT-9912-AUTHORITY: stale milestone strings fail before reading producers."""
    path, config = authority
    config["milestone"] = "2026.12.835"
    c.atomic_json(path, config)
    with pytest.raises(ValueError, match="contract_drift"):
        c.inspect(path, tmp_path / "stale")


def test_archive_discovery_without_rewriting_manifest(tmp_path, monkeypatch):
    """SCENARIO-REPORT-9912-AUTHORITY: future rollover discovers exact preserved bytes."""
    monkeypatch.setattr(c, "ROOT", tmp_path)
    archive = tmp_path / "openspec/change-proposals/research-roadmap-v836-preserved-20261207.md"
    archive.parent.mkdir(parents=True)
    archive.write_text("original")
    active = tmp_path / "openspec/change-proposals/research-roadmap-vNEXT.md"
    active.write_text("successor")
    reference = dict(path=str(active), sha256=c.digest(archive))
    assert c.resolve(reference) == archive
    archive.write_text("tampered")
    with pytest.raises(ValueError, match="input_drift"):
        c.resolve(reference)


def test_fever_retention_requires_all_assets(authority, tmp_path, checks, coverage):
    """SCENARIO-REPORT-9912-CONTINUATION: exact assets allow zero-GPU V836 auditing."""
    path, config = authority
    asset = tmp_path / "asset.json"
    c.atomic_json(asset, {"frozen": True})
    for task in [config["tasks"][i] for i in (1, 3, 4, 5)]:
        number = task["experiment_id"]
        value = dict(
            experiment_id=number,
            task_id=task["task_id"],
            milestone="2026.12.836",
            verdict_class="positive",
            honest_verdict="complete_positive_fixture",
        )
        if number == 9901:
            value.update(readme_cohort_authority_ready_score=1)
            value.update({key: c.ref(asset) for key in c.README_COHORT_ASSETS})
        else:
            value.update({f"readme_logits_{'abc'[number - 9903]}_ready_score": 1})
            value.update({key: c.ref(asset) for key in c.README_SHARD_ASSETS})
        c.atomic_json(Path(task["reference"]["path"]), value)
        task["reference"] = c.ref(Path(task["reference"]["path"]))
    c.atomic_json(path, config)
    work = c.inspect(path, tmp_path / "fever")
    value = build(work, checks, coverage)
    decision = value["continuation_decisions"]["readme_cohort_and_shards"]
    assert decision["direct_retention_ready"] is True
    assert decision["zero_gpu_audit_ready"] is True
    assert decision["target_milestone"] == "2026.12.837"
    assert all(
        d["retry_honest_null_as_win"] is False for d in value["continuation_decisions"].values()
    )
    assert (
        build(c.inspect(authority[0], tmp_path / "again"), checks, coverage)[
            "reconciliation_ready_score"
        ]
        == 1
    )
    asset.write_text("tampered")
    with pytest.raises(ValueError, match="input_drift"):
        c.inspect(path, tmp_path / "tampered")


def test_missing_fever_does_not_block_reconciliation(work, checks, coverage):
    """SCENARIO-REPORT-9912-CONTINUATION: upstream missing slots do not make capstone partial."""
    value = build(work, checks, coverage)
    assert value["verdict_class"] == "positive"
    assert (
        value["continuation_decisions"]["readme_cohort_and_shards"]["direct_retention_ready"]
        is False
    )
    assert (
        value["continuation_decisions"]["readme_cohort_and_shards"]["zero_gpu_audit_ready"] is False
    )


def test_upstream_stale_milestone_and_sidecar_tamper(authority, tmp_path, checks, coverage):
    """SCENARIO-REPORT-9912-AUTHORITY: producers and compact tables keep exact provenance."""
    path, config = authority
    task = config["tasks"][0]
    producer = Path(task["reference"]["path"])
    value = json.loads(producer.read_bytes())
    value["milestone"] = "2026.12.835"
    c.atomic_json(producer, value)
    task["reference"] = c.ref(producer)
    c.atomic_json(path, config)
    assert c.inspect(path, tmp_path / "stale_producer")["outcomes"][0]["identity_issues"]
    value["milestone"] = "2026.12.836"
    c.atomic_json(producer, value)
    task["reference"] = c.ref(producer)
    c.atomic_json(path, config)
    work = c.inspect(path, tmp_path / "compact")
    output = tmp_path / "candidate.json"
    c.atomic_json(output, build(work, checks, coverage))
    table = Path(work["sidecars"]["upstream_9900"]["path"])
    table.write_text("tampered")
    with pytest.raises(ValueError, match="input_drift"):
        c.replay(output)


def test_required_v836_metadata_and_readme_boundary(work, checks, coverage):
    """REQ-REPORT-9912-GATES: V836 metadata and honest V837 boundaries are explicit."""
    value = build(work, checks, coverage)
    assert value["inference_substrate"] == "no_model_load_v836_capstone"
    assert value["gate_policy"] == "current_milestone_only_v1"
    assert value["methodology"]
    assert value["phase_timing_basis"]
    assert value["experiment_id"] == 9912
    assert value["historical_lineage_count"] == 47
    assert all(
        d["target_milestone"] == "2026.12.837" for d in value["continuation_decisions"].values()
    )
    assert not value["readme_cohort_and_shards_summary"]["direct_retention_ready"]
    assert [r["experiment_id"] for r in value["outcome_rows"]] == list(range(9900, 9913))


def test_real_lineage_and_scientific_boundaries(tmp_path):
    """REQ-REPORT-9912-AUTHORITY: real sealed bytes and null operands stay honest."""
    work = c.inspect(c.ROOT / c.CONFIG, tmp_path / "real-inputs")
    assert [r["disposition"] for r in work["outcomes"]] == [
        "passed",
        "passed",
        "null",
        "passed",
        "passed",
        "passed",
        "passed",
        "passed",
        "null",
        "null",
        "passed",
        "passed",
    ]
    assert work["preserved_v835_reference"]["sha256"] == (
        "sha256:8f7dbd0384b84f929b9af5429184946361e5043940972ceb70cb56c66437c857"
    )
    assert work["science_operands"] == dict(
        independent_generalization_score=0, service_cost_ready_score=1
    )
    assert work["summaries"]["readme_cohort_and_shards_summary"]["direct_retention_ready"]
    assert work["outcomes"][1]["identity_issues"] == []
    assert work["outcomes"][4]["identity_issues"] == []


def test_content_hash_cache_profile_and_mutation(tmp_path):
    """REQ-REPORT-9912-PROFILE: warm parsing never bypasses byte validation."""
    path = tmp_path / "manifest.json"
    c.atomic_json(path, {"immutable": [1, 2, 3]})
    reference = c.ref(path)
    cache = c.ManifestCache()
    first = cache.read(reference)
    first["immutable"].append(4)
    assert cache.read(reference) == {"immutable": [1, 2, 3]}
    profile = cache.profile()
    assert profile["requests"] == 2
    assert profile["hits"] == profile["misses"] == 1
    assert profile["hash_validations"] == 2
    assert profile["timing_is_gate"] is False
    path.write_text('{"immutable": [9]}')
    with pytest.raises(ValueError, match="input_drift"):
        cache.read(reference)


def test_pinned_authority_cannot_be_replaced(authority, tmp_path, monkeypatch):
    """REQ-REPORT-9912-AUTHORITY: known anchor hashes are checked, not self-reported."""
    path, config = authority
    monkeypatch.setattr(c, "PINNED", {"prior": "sha256:expected"})
    with pytest.raises(ValueError, match="anchor_drift"):
        c.inspect(path, tmp_path / "changed-pin")


def test_measured_disjoint_phase_spans():
    """REQ-REPORT-9912-PROFILE: adjacent spans are differences, never cumulative."""
    assert c.phase_timings([10, 12, 15, 20, 27, 38]) == dict(
        launch=2, input_load=3, validation=5, compute=7, publication=11
    )


def test_cache_detects_change_between_resolution_and_read(tmp_path, monkeypatch):
    """SCENARIO-REPORT-9912-DRIFT: exact decoded bytes must match even after resolution."""
    path = tmp_path / "raced.json"
    c.atomic_json(path, {"original": True})
    reference = c.ref(path)
    monkeypatch.setattr(c, "resolve", lambda reference: path)
    path.write_text('{"replaced": true}')
    with pytest.raises(ValueError, match="input_drift"):
        c.ManifestCache().read(reference)


def test_owned_check_policy_is_not_science_success(work, checks, coverage):
    """REQ-REPORT-9912-GATES: historical outcomes and G1-G4 never veto own gates."""
    publication = dict(gates={}, unmet_gates=["G1", "G2", "G3", "G4"], paper_ready=False)
    value = build(work, checks, coverage, publication=publication)
    assert value["milestone"] == "2026.12.836"
    assert value["continuation_decisions"]["victris_v37"]["source_experiment"] == 9902
    assert value["honest_verdict"] == "complete_positive_v836_reconciliation"
    assert value["verdict_class"] == "positive"
    assert not value["current_science_paper_ready"]
    assert value["unmet_gates"] == ["G1", "G2", "G3", "G4"]
    assert len(value["outcome_rows"]) == len(value["rows"]) == len(value["per_unit_rows"]) == 13


@pytest.mark.parametrize(
    "field,bad",
    [
        ("experiment_id", 9900.0),
        ("experiment_id", True),
        ("task_id", "stale"),
        ("milestone", "2026.12.835"),
        ("experiment_id", None),
        ("task_id", None),
        ("milestone", None),
    ],
)
def test_exact_identity_required(authority, tmp_path, field, bad):
    """SCENARIO-REPORT-9912-IDENTITY: identity cannot be defaulted or coerced."""
    path, config = authority
    task = config["tasks"][0]
    producer = Path(task["reference"]["path"])
    value = json.loads(producer.read_bytes())
    if bad is None:
        del value[field]
    else:
        value[field] = bad
    c.atomic_json(producer, value)
    task["reference"] = c.ref(producer)
    c.atomic_json(path, config)
    row = c.inspect(path, tmp_path / "identity")["outcomes"][0]
    assert row["disposition"] == "disqualified"
    assert field in row["identity_issues"]
    assert row["milestone"] == "2026.12.836"


def test_owned_artifact_exact_identity(work, checks, coverage):
    """REQ-REPORT-9912-OUTCOMES: assert exact owned identity before publication."""
    artifact = build(work, checks, coverage)
    assert artifact["milestone"] == "2026.12.836"
    assert artifact["task_id"] == "exp9912-capstone"
    assert type(artifact["experiment_id"]) is int
    assert artifact["experiment_id"] == 9912
    assert artifact["random_seed"] == 9912
    row = artifact["outcome_rows"][-1]
    assert row["milestone"] == artifact["milestone"]
    assert row["task_id"] == artifact["task_id"]
    assert type(row["experiment_id"]) is int and row["experiment_id"] == 9912


def test_missing_external_inputs_reconcile_without_partial(authority, tmp_path, checks, coverage):
    """REQ-REPORT-9912-OUTCOMES: missing inputs are observed outcomes; never partial."""
    path, config = authority
    task = config["tasks"][7]
    Path(task["reference"]["path"]).unlink()
    task["reference"]["sha256"] = None
    c.atomic_json(path, config)
    value = build(c.inspect(path, tmp_path / "missing"), checks, coverage)
    assert value["verdict_class"] == "positive"
    assert value["reconciliation_ready_score"] == 1
    assert value["preconditions_checked"]["missing_upstream_slots"] == [9907]


def test_manifest_cannot_relabel_task(authority, tmp_path):
    """REQ-REPORT-9912-AUTHORITY: the manifest cannot redefine expected task IDs."""
    path, config = authority
    config["tasks"][0]["task_id"] = "exp9900-counterfeit"
    c.atomic_json(path, config)
    with pytest.raises(ValueError, match="contract_drift"):
        c.inspect(path, tmp_path / "bad-task")


def test_durable_task_clock_authenticated(work, checks, coverage, tmp_path):
    """REQ-REPORT-9912-PROFILE: task endpoints survive replay without using mtime."""
    clock = tmp_path / "clock.json"
    c.atomic_json(clock, {"started_at": "2026-12-06T00:00:00+00:00"})
    value = build(work, checks, coverage)
    value["task_timestamps"] = {"changed": True}
    value["task_clock_reference"] = c.ref(clock)
    output = tmp_path / "clock-candidate.json"
    c.atomic_json(output, value)
    with pytest.raises(ValueError, match="task_clock_drift"):
        c.replay(output)


def test_separate_readme_science_and_cost_summaries(tmp_path):
    """REQ-REPORT-9912-SCIENCE: certification never upgrades item/span nulls."""
    work = c.inspect(c.ROOT / c.CONFIG, tmp_path / "science")
    science = work["summaries"]["readme_science_summary"]
    item = science["item_level_gap_oracle_distinct_replication"]
    assert item["independent_generalization_score"] == 0
    assert item["prospective_energy_increment_score"] == 0
    assert item["gap_oracle_distinct"]["cheap_executable_oracle_count"] == 0
    assert item["disposition"] == "null"
    span = science["token_span_localization_audit"]
    assert span["span_localization_signal_score"] == 0
    assert span["disposition"] == "null"
    assert c.read(span["measurements"])["family_item_count"] == 300
    pure = science["pure_cal240_alpha010_fst_cp"]
    assert pure["alpha"] == 0.10
    assert pure["pure_cal_primary_fst_certified_alpha01_score"] == 1
    assert pure["upgrades_item_or_span_null"] is False
    assert pure["sampling_assumptions_established"] is False
    cost = work["summaries"]["readme_cost_summary"]["prep_reuse_ab_summary"]
    assert cost["affects_gate"] is False
    assert cost["prep_reuse_max_abs_diff"] == 0.0
    assert cost["process_arms"] == ["uncached", "reused", "uncached"]
    shards = work["summaries"]["readme_cohort_and_shards_summary"]
    assert len(shards["authenticated_assets"]) == 14


def test_missing_science_never_gets_default_certification(authority, tmp_path):
    """REQ-REPORT-9912-SCIENCE: missing scores remain absent, never zero-to-one."""
    work = c.inspect(authority[0], tmp_path / "missing-science")
    science = work["summaries"]["readme_science_summary"]
    assert (
        science["item_level_gap_oracle_distinct_replication"]["independent_generalization_score"]
        is None
    )
    assert science["token_span_localization_audit"]["span_localization_signal_score"] is None
    assert (
        science["pure_cal240_alpha010_fst_cp"]["pure_cal_primary_fst_certified_alpha01_score"]
        is None
    )


@pytest.mark.parametrize("bad", [9900.0, True])
def test_manifest_experiment_ids_are_exact_integers(authority, tmp_path, bad):
    """REQ-REPORT-9912-OUTCOMES: the manifest cannot weaken integer row identity."""
    path, config = authority
    config["tasks"][0]["experiment_id"] = bad
    c.atomic_json(path, config)
    with pytest.raises(ValueError, match="contract_drift"):
        c.inspect(path, tmp_path / "noninteger")


def test_missing_row_retains_identity_issues(authority, tmp_path):
    """REQ-REPORT-9912-OUTCOMES: absent producer identity stays explicitly absent."""
    path, config = authority
    task = config["tasks"][7]
    Path(task["reference"]["path"]).unlink()
    task["reference"]["sha256"] = None
    c.atomic_json(path, config)
    row = c.inspect(path, tmp_path / "absent")["outcomes"][7]
    assert row["disposition"] == "missing"
    assert row["identity_issues"] == ["experiment_id", "task_id", "milestone"]
