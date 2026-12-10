"""REQ-REPORT-10033-AUTHORITY/RETENTION/GATES: contract qualification and tamper controls."""

from copy import deepcopy
import json
import os
from pathlib import Path
import runpy
import subprocess

import pytest

from carnot.reporting import v846_contract as c
from carnot.reporting import v846_contract_evidence as e


def config():
    return json.loads((e.ROOT / e.CONFIG).read_bytes())


@pytest.fixture
def metadata_only_retention(monkeypatch):
    """Keep metadata mutations cheap; separate retention and replay tests copy real bytes."""
    monkeypatch.setattr(e, "retain", lambda pin, target: e.ref(e.authenticated(pin)))


@pytest.fixture(scope="module")
def inspected(tmp_path_factory):
    return e.inspect(e.ROOT, tmp_path_factory.mktemp("v846"))


@pytest.fixture
def checks(tmp_path):
    result = []
    for name in c.REQUIRED:
        path = tmp_path / name
        path.write_text("{}")
        result.append(
            dict(
                name=name,
                passed=True,
                timed_out=False,
                exit_code=0,
                stdout_reference=e.ref(path),
                stderr_reference=e.ref(path),
            )
        )
    return result


@pytest.fixture
def covered(tmp_path):
    return dict(
        raw=str(tmp_path),
        percent=100.0,
        complete=True,
        importer_tests=c.importers(e.ROOT),
        files=[dict(path=p, statements=1, missing=[], excluded=[]) for p in e.OWNED],
    )


@pytest.mark.parametrize(
    "mutation", ["none", "bytes", "milestone", "count", "order", "field", "gate"]
)
def test_contract_mutations(mutation):
    """SCENARIO-REPORT-10033-AUTHORITY: whole bytes and declared gate fields bind."""
    cfg = config()
    text = e.authenticated(e.resolve_pin(e.ROOT, e.DESIGN, cfg["pins"][e.DESIGN])).read_bytes()
    queue = e.authenticated(e.resolve_pin(e.ROOT, e.ACTIVE, cfg["pins"][e.ACTIVE])).read_bytes()
    obj = e.yaml.safe_load(queue)
    if mutation == "bytes":
        queue += b"\n"
    elif mutation == "milestone":
        obj["milestone"] = "2026.12.847"
    elif mutation == "count":
        obj["tasks"].pop()
    elif mutation == "order":
        obj["tasks"].reverse()
    elif mutation == "field":
        obj["tasks"][0]["max_turns"] = 1
    elif mutation == "gate":
        obj["tasks"][3]["gated_on"][0]["artifact_field"] = "invented_ready_score"
    if mutation not in {"none", "bytes"}:
        queue = e.yaml.safe_dump(obj).encode()
    rows = e.authority(text, queue, cfg)
    assert all(r["passed"] for r in rows) is (mutation == "none")


def test_rollover_and_missing_archive(tmp_path):
    """SCENARIO-REPORT-10033-AUTHORITY: archives replace names but never authority bytes."""
    for name, pattern in [
        (e.DESIGN, "research-roadmap-v846-preserved-20261210.md"),
        (e.ACTIVE, "research-roadmap-v846-queue-preserved-20261210.yaml"),
    ]:
        path = tmp_path / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("original")
        pin = e.ref(path)["sha256"]
        assert e.resolve_pin(tmp_path, name, pin) == e.ref(path)
        archive = tmp_path / "openspec/change-proposals" / pattern
        archive.parent.mkdir(parents=True, exist_ok=True)
        archive.write_bytes(path.read_bytes())
        path.write_text("V834")
        assert e.resolve_pin(tmp_path, name, pin) == e.ref(archive)
        archive.write_text("tampered")
        with pytest.raises(ValueError, match="input_drift"):
            e.resolve_pin(tmp_path, name, pin)
    with pytest.raises(ValueError):
        e.resolve_pin(tmp_path, "missing.json", "sha256:bad")


def test_unopened_labels_and_sidecar_tamper(tmp_path, monkeypatch):
    """SCENARIO-REPORT-10033-RETENTION: even hash readers may not open evaluator labels."""
    original = Path.open

    def guarded(path, *args, **kwargs):
        assert path.name != "evaluator_labels.json"
        return original(path, *args, **kwargs)

    monkeypatch.setattr(Path, "open", guarded)
    assert all(e.inspect(e.ROOT, tmp_path)["authority_scores"].values())
    with pytest.raises(ValueError, match="sealed_labels"):
        e.authenticate_operand(dict(path="evaluator_labels.json", sha256="unused"))


@pytest.mark.parametrize(
    "number",
    [
        10026,
        10012,
        9981,
        9987,
        9958,
        9774,
        9799,
        9812,
        9825,
        9838,
        9868,
        9881,
        9894,
        9907,
        9920,
        9933,
    ],
)
@pytest.mark.parametrize("mutation", ["readiness", "binding", "identity"])
def test_retained_operand_mutations(
    tmp_path, monkeypatch, metadata_only_retention, number, mutation
):
    """SCENARIO-REPORT-10033-RETENTION: every asset rejects substituted metadata or sidecars."""
    original = e.read
    producer = next(p for p in config()["authorities"] if p["experiment_id"] == number)

    def changed(pin):
        value = original(pin)
        if pin == producer["reference"]:
            if mutation == "readiness":
                key = next(k for k in producer["expected"] if k.endswith("_score"))
                value[key] = "changed"
            elif mutation == "identity":
                value["experiment_id"] = str(number)
            else:
                value[producer["references"][0]["field"]] = {}
        return value

    monkeypatch.setattr(e, "read", changed)
    assert not all(e.inspect(e.ROOT, tmp_path)["authority_scores"].values())


@pytest.mark.parametrize(
    "bad",
    [
        "none",
        "empty",
        "missing",
        "failed",
        "duplicate",
        "coverage",
        "excluded",
        "paths",
        "authority",
    ],
)
def test_gate_reduction(inspected, checks, covered, bad):
    """SCENARIO-REPORT-10033-GATES: historical failures and measured duration never gate."""
    work = deepcopy(inspected)
    if bad == "empty":
        checks = []
    elif bad == "missing":
        checks.pop()
    elif bad == "failed":
        checks[0]["passed"] = False
    elif bad == "duplicate":
        checks.append(checks[0])
    elif bad == "coverage":
        covered["files"][0]["missing"] = [1]
    elif bad == "excluded":
        covered["files"][0]["excluded"] = [1]
    elif bad == "paths":
        covered["files"].pop()
    elif bad == "authority":
        work["checks"][0]["passed"] = False
    value = c.build(
        work, checks, covered, dict(failed=["historical"], timeouts=["old"]), "20261210", 999999, {}
    )
    assert value["contract_ready_score"] == int(bad == "none")
    assert all(v == int(bad == "none") for k, v in value.items() if k.endswith("_score"))
    assert value["health_run"]["affects_gate"] is False
    assert value["inference_substrate"] == "no_model_load_v846_contract"
    assert value["MODEL_SPECS"] == [] and value["generated_tokens"] == 0


def test_ast_importers_and_git(tmp_path):
    """SCENARIO-REPORT-10033-AUTHORITY: imports are executable AST nodes, not filenames."""
    folder = tmp_path / "tests/python"
    folder.mkdir(parents=True)
    for name, source in {
        "static": "from carnot.reporting import v846_contract",
        "dynamic": "__import__('carnot.reporting.v846_contract_evidence')",
        "data": "path='v846_contract'",
    }.items():
        (folder / f"test_{name}.py").write_text(source)
    assert c.importers(tmp_path) == sorted(
        [e.TEST, "tests/python/test_static.py", "tests/python/test_dynamic.py"]
    )
    assert e.modified_modules(e.ROOT) == []


def test_coverage_and_qualification(tmp_path, monkeypatch):
    """REQ-REPORT-10033-GATES: measure SQLite statements, not a supplied percentage."""
    tracer = c.Coverage(data_file=str(tmp_path / ".coverage"), config_file=False)
    tracer.get_data().add_lines({str(e.ROOT / e.OWNED[0]): {1}})
    tracer.save()
    measured = c.coverage_result(tmp_path)
    assert not measured["complete"] and measured["percent"] < 100
    monkeypatch.setattr(c, "run", lambda name, *a, **kw: dict(name=name, passed=True))
    rows, observed = c.qualify(tmp_path)
    assert [r["name"] for r in rows] == list(c.REQUIRED[:7])
    assert observed == measured


def test_health_run(tmp_path, monkeypatch):
    """SCENARIO-REPORT-10033-GATES: health always records failures/timeouts separately."""
    monkeypatch.setattr(c, "run", lambda *a, **kw: dict(name=a[0], passed=False, timed_out=True))
    value = c.health_run(tmp_path, 1)
    assert value["timeouts"] and value["affects_gate"] is False
    monkeypatch.setattr(c, "run", lambda *a, **kw: dict(name=a[0], passed=False, timed_out=False))
    assert c.health_run(tmp_path, 1)["failed"]
    monkeypatch.setattr(c, "run", lambda *a, **kw: dict(name=a[0], passed=True, timed_out=False))
    assert c.health_run(tmp_path, 1)["passed"]


def test_replay_tampering(inspected, checks, covered, tmp_path, monkeypatch):
    """SCENARIO-REPORT-10033-GATES: rehashing an aggregate cannot change its reduction."""
    work = deepcopy(inspected)
    c.atomic_json(tmp_path / "work.json", work)
    value = c.build(work, checks, covered, {}, "20261210", 0, {})
    value["work_reference"] = e.ref(tmp_path / "work.json")
    path = tmp_path / "candidate.json"
    c.atomic_json(path, value)
    monkeypatch.setattr(c, "coverage_result", lambda _: covered)
    assert c.replay(path)["passed"]
    value["contract_ready_score"] = 0
    c.atomic_json(path, value)
    assert not c.replay(path)["passed"]
    monkeypatch.setattr(e, "inspect", lambda *a: {})
    assert not c.replay(path)["passed"]
    path.write_text("invalid")
    assert not c.replay(path)["passed"]


def test_cli_routes_and_orchestration(inspected, checks, covered, monkeypatch, tmp_path):
    """REQ-REPORT-10033-GATES: exercise real orchestration with isolated publication."""
    monkeypatch.setattr(e, "ROOT", tmp_path)
    monkeypatch.setattr(e, "inspect", lambda *a: inspected)
    monkeypatch.setattr(c, "qualify", lambda _: (checks[:7], covered))
    monkeypatch.setattr(c, "health_run", lambda _: dict(failed=["old"]))
    log_paths = []

    def recorded_run(name, argv, logs, **kwargs):
        log_paths.append((name, str(logs)))
        return dict(checks[-1], name=name)

    monkeypatch.setattr(c, "run", recorded_run)
    monkeypatch.setattr(c, "verifier_check", lambda x: x)
    monkeypatch.setattr(c, "replay", lambda _: dict(passed=True))
    monkeypatch.setattr(c, "publish_primary", lambda path, value, validator: validator(path))
    assert c.main([]) == 0
    assert len(log_paths) == len(set(log_paths)), "Publication must retain original gate log bytes"
    assert c.main(["--date", "invalid"]) == 1
    assert c.main(["--replay", "anything"]) == 0
    monkeypatch.setattr(c, "replay", lambda _: dict(passed=False))
    assert c.main(["--replay", "anything"]) == 1
    monkeypatch.setattr(c, "run", lambda name, *a, **kw: dict(checks[-1], name=name, passed=False))
    assert c.main([]) == 1
    monkeypatch.setattr(c, "main", lambda **kwargs: 0)
    with pytest.raises(SystemExit) as exc:
        runpy.run_path(str(Path(__file__).resolve().parents[2] / e.CLI), run_name="__main__")
    assert exc.value.code == 0


def test_outside_checkout_replay(inspected, checks, tmp_path):
    """SCENARIO-REPORT-10033-GATES: E2E-018/021 use a fresh process outside the checkout."""
    raw = Path(inspected["inspection_raw"])
    tracer = c.Coverage(data_file=str(raw / ".coverage"), config_file=False)
    tracer.get_data().add_lines({str(e.ROOT / e.OWNED[0]): {1}})
    tracer.save()
    value = c.build(inspected, checks, c.coverage_result(raw), {}, "20261210", 0, {})
    c.atomic_json(tmp_path / "work.json", inspected)
    value["work_reference"] = e.ref(tmp_path / "work.json")
    path = tmp_path / "candidate.json"
    env = {
        k: v for k, v in os.environ.items() if k != "PYTHONPATH" and not k.startswith("COVERAGE_")
    }
    for tampered in [False, True]:
        value["contract_ready_score"] = int(tampered)
        c.atomic_json(path, value)
        result = subprocess.run(
            [str(e.ROOT / ".venv/bin/python"), str(e.ROOT / e.CLI), "--replay", str(path)],
            cwd=tmp_path,
            env=env,
            capture_output=True,
            text=True,
            timeout=120,
        )
        assert result.returncode == int(tampered), result.stdout + result.stderr


@pytest.mark.parametrize(
    "mutation", ["missing_declaration", "forward_gate", "absent_upstream", "undeclared_field"]
)
def test_gate_declarations_are_independently_checked(mutation):
    """SCENARIO-REPORT-10033-AUTHORITY: matching hashes cannot legitimize bad gate wiring."""
    cfg = config()
    queue = e.authenticated(e.resolve_pin(e.ROOT, e.ACTIVE, cfg["pins"][e.ACTIVE])).read_bytes()
    obj = e.yaml.safe_load(queue)
    gate = obj["tasks"][3]["gated_on"][0]
    if mutation == "missing_declaration":
        obj["tasks"][0]["prompt"] = obj["tasks"][0]["prompt"].replace(
            "REQUIRED ARTIFACT FIELDS:", "NO DECLARATION:"
        )
    elif mutation == "forward_gate":
        gate["upstream"] = obj["tasks"][3]["id"]
    elif mutation == "absent_upstream":
        gate["upstream"] = "exp9999-absent"
    else:
        gate["artifact_field"] = "invented_ready_score"
    queue = e.yaml.safe_dump(obj).encode()
    text = b"## Full machine-readable contract\n```yaml\n" + queue + b"```\n"
    cfg["task_hash"] = c.canonical_hash(obj["tasks"])
    rows = e.authority(text, queue, cfg)
    assert rows[0]["passed"]
    assert not all(row["passed"] for row in rows)


def test_shared_edit_inspection(tmp_path, monkeypatch):
    """SCENARIO-REPORT-10033-AUTHORITY: tracked shared edits are found through git, including staged edits."""
    monkeypatch.setattr(
        e.subprocess,
        "run",
        lambda *a, **kw: subprocess.CompletedProcess(
            a,
            0,
            "python/carnot/reporting/historical_contract_inputs.py\n" + e.OWNED[0] + "\nnotes.md\n",
            "",
        ),
    )
    assert e.modified_modules(tmp_path) == ["python/carnot/reporting/historical_contract_inputs.py"]


@pytest.mark.parametrize(
    "mutation",
    ["brace", "placeholder", "missing_prior", "extra_prior", "empty_prior", "typed_prior"],
)
def test_prompt_and_failure_schema(mutation):
    """SCENARIO-REPORT-10033-AUTHORITY: matching digests cannot hide invalid prompts or failure records."""
    cfg = config()
    obj = e.yaml.safe_load((e.ROOT / e.ACTIVE).read_bytes())
    task = obj["tasks"][0]
    if mutation == "brace":
        task["prompt"] += " {"
    elif mutation == "placeholder":
        task["prompt"] += " {unknown}"
    elif mutation == "missing_prior":
        del task["prior_failures"][0]["verdict"]
    elif mutation == "extra_prior":
        task["prior_failures"][0]["extra"] = True
    elif mutation == "empty_prior":
        task["prior_failures"] = []
    else:
        task["prior_failures"][0]["retire_if_same_verdict"] = 1
    queue = e.yaml.safe_dump(obj).encode()
    text = b"## Full machine-readable contract\n```yaml\n" + queue + b"```\n"
    cfg["task_hash"] = c.canonical_hash(obj["tasks"])
    assert not all(r["passed"] for r in e.authority(text, queue, cfg))


def test_manifest_cache_and_profile(tmp_path):
    """SCENARIO-REPORT-10033-MEASUREMENTS: caches rehash content and return independent copies."""
    path = tmp_path / "manifest.json"
    path.write_text('{"items": [1]}')
    pin = e.ref(path)
    cache = {}
    a = e.load_manifest(pin, cache)
    a["items"].append(2)
    assert e.load_manifest(pin, cache) == {"items": [1]}
    assert e.load_manifest(pin) == {"items": [1]}
    profile = e.profile_manifest(pin, repetitions=2)
    assert profile["affects_gate"] is False
    assert profile["parsed_values_equal"] is True
    assert profile["manifest_reference"] == pin
    assert profile["repetitions"] == 2
    assert set(profile["measurements_s"]) == {"cached", "uncached"}
    path.write_text('{"items": [9]}')
    with pytest.raises(ValueError, match="input_drift"):
        e.load_manifest(pin, cache)
    assert e.load_manifest(e.ref(path), cache) == {"items": [9]}


@pytest.mark.parametrize("boundaries", [[0, 1], [0, 1, 2, 3, 4, float("nan")], [0, 1, 2, 1, 4, 5]])
def test_invalid_phase_boundaries(boundaries):
    """SCENARIO-REPORT-10033-MEASUREMENTS: malformed boundaries cannot fabricate phase metadata."""
    with pytest.raises(ValueError, match="phase_boundaries"):
        c.phase_timings(boundaries)


def test_disjoint_phase_intervals():
    """REQ-REPORT-10033-MEASUREMENTS: measure all eight adjacent disjoint spans."""
    assert c.phase_timings(list(range(10, 19))) == dict.fromkeys(c.PHASES, 1)


@pytest.mark.parametrize("field,bad", [("op", ">="), ("value", True), ("extra", 1)])
def test_structured_gate_shape(field, bad):
    """SCENARIO-REPORT-10033-AUTHORITY: all structured gate fields are checked explicitly."""
    cfg = config()
    obj = e.yaml.safe_load((e.ROOT / e.ACTIVE).read_bytes())
    obj["tasks"][3]["gated_on"][0][field] = bad
    queue = e.yaml.safe_dump(obj).encode()
    text = b"## Full machine-readable contract\n```yaml\n" + queue + b"```\n"
    cfg["task_hash"] = c.canonical_hash(obj["tasks"])
    assert not all(r["passed"] for r in e.authority(text, queue, cfg))


def test_append_only_phase_log(tmp_path):
    """REQ-REPORT-10033-MEASUREMENTS: clocks are append-only, ordered and finite."""
    path = tmp_path / "phases.jsonl"
    for i, phase in enumerate(c.PHASES):
        prior = path.read_bytes() if path.exists() else b""
        c.append_phase(path, phase, 10.0 + i, 11.0 + i)
        assert path.read_bytes().startswith(prior)
        for bad_phase, start, end in [
            (phase, 11.0 + i, 12.0 + i),
            ("missing", 11.0 + i, 12.0 + i),
            (c.PHASES[min(i + 1, 7)], 11.0 + i, float("nan")),
            (c.PHASES[min(i + 1, 7)], 11.0 + i, 10.0 + i),
        ]:
            with pytest.raises(ValueError, match="phase_log"):
                c.append_phase(path, bad_phase, start, end)
    assert [json.loads(line)["phase"] for line in path.read_text().splitlines()] == list(c.PHASES)


@pytest.mark.parametrize(
    "severity,exit_code,flags,passed",
    [
        (-1, 0, [], True),
        (0, 1, [{"severity": "info"}], True),
        (1, 1, [{"severity": "warning"}], False),
        (2, 1, [{"severity": "critical"}], False),
        (0, 1, [{"severity": "warning"}], False),
        (-1, 2, [], False),
    ],
)
def test_unified_verifier_severity_branches(tmp_path, severity, exit_code, flags, passed):
    """REQ-REPORT-10033-GATES: clean/info pass, warning/critical/crash fail closed."""
    path = tmp_path / "verifier.json"
    report = dict(
        reports=[
            dict(
                loaded=True,
                max_severity=severity,
                flags=flags,
                warning_count=sum(f["severity"] == "warning" for f in flags),
                critical_count=sum(f["severity"] == "critical" for f in flags),
            )
        ]
    )
    path.write_text(json.dumps(report))
    receipt = dict(exit_code=exit_code, timed_out=False, stdout_reference=e.ref(path))
    result = c.verifier_check(receipt)
    assert result["passed"] is passed
    assert result["verifier_report"] == report
    assert json.loads(path.read_text()) == report
    assert not c.verifier_check(dict(receipt, timed_out=True))["passed"]


@pytest.mark.parametrize(
    "report",
    [
        "invalid",
        "{}",
        '{"reports":[]}',
        '{"reports":[{"loaded":false,"max_severity":-1}]}',
        '{"reports":[{"loaded":true}]}',
        '{"reports":[{"loaded":true,"max_severity":null}]}',
        '{"reports":[{"loaded":true,"max_severity":0,"flags":[{}]}]}',
        '{"reports":[null]}',
    ],
)
def test_adversarial_missing_report(tmp_path, report):
    """REQ-REPORT-10033-GATES: malformed or unloaded reports fail closed."""
    path = tmp_path / "verifier.json"
    path.write_text(report)
    assert not c.verifier_check(dict(exit_code=0, timed_out=False, stdout_reference=e.ref(path)))[
        "passed"
    ]


@pytest.mark.parametrize("field", ["warning_count", "critical_count"])
def test_verifier_count_disagreement(tmp_path, field):
    """REQ-REPORT-10033-GATES: count fields independently reject suppressed flags."""
    path = tmp_path / "report.json"
    row = dict(loaded=True, max_severity=-1, flags=[], warning_count=0, critical_count=0)
    row[field] = 1
    path.write_text(json.dumps(dict(reports=[row])))
    assert not c.verifier_check(dict(exit_code=0, timed_out=False, stdout_reference=e.ref(path)))[
        "passed"
    ]


def test_pad1024_geometry_is_bound(tmp_path, monkeypatch, metadata_only_retention):
    """SCENARIO-REPORT-10033-RETENTION: new runtime must remain GPU1 with pad 1024."""
    original = e.read

    def changed(pin):
        value = original(pin)
        if Path(pin["path"]).name.startswith("experiment_9981_"):
            value["qualified_runtime_config_pad1024"]["pad_length"] = 512
        return value

    monkeypatch.setattr(e, "read", changed)
    assert (
        e.inspect(e.ROOT, tmp_path)["authority_scores"]["v842_pad1024_runtime_retained_score"] == 0
    )


@pytest.mark.parametrize(
    "mutation", ["none", "table", "table_phase", "shard_rule", "shard_nested", "top_level"]
)
def test_table_and_shard_rules(mutation):
    """SCENARIO-REPORT-10033-AUTHORITY: independent checks reject rewritten pins."""
    cfg = config()
    text = (e.ROOT / e.DESIGN).read_bytes()
    obj = e.yaml.safe_load((e.ROOT / e.ACTIVE).read_bytes())
    if mutation == "table":
        text = text.replace(b"| 1 | 1 | exp10033-contract |", b"| 1 | 1 | exp00000-contract |", 1)
    elif mutation == "table_phase":
        text = text.replace(b"| 1 | 1 | exp10033-contract |", b"| 1 | 2 | exp10033-contract |", 1)
    elif mutation == "shard_rule":
        obj["tasks"][3]["prompt"] = obj["tasks"][3]["prompt"].replace(
            "FORBID top-level", "Allow top-level"
        )
    elif mutation == "shard_nested":
        obj["tasks"][3]["prompt"] = obj["tasks"][3]["prompt"].replace(
            "inside top-level dict shard_spec",
            "Store shard bounds anywhere",
        )
    elif mutation == "top_level":
        obj["tasks"][3]["slice_start"] = 0
    queue = e.yaml.safe_dump(obj).encode()
    text = text.split(b"```yaml\n", 1)[0] + b"```yaml\n" + queue + b"```\n"
    cfg["task_hash"] = c.canonical_hash(obj["tasks"])
    assert all(r["passed"] for r in e.authority(text, queue, cfg)) is (mutation == "none")


def test_sixteen_assets_fourteen_audits_and_lineage(inspected, checks, covered):
    """REQ-REPORT-10033-RETENTION/GATES: exact identity and complete retained inventory."""
    cfg = config()
    assert all(r["passed"] for r in inspected["checks"])
    assert len(inspected["retained_assets"]) == 16
    assert len(inspected["sealed_fourteen_audit_references"]) == 18
    assert [a["experiment_id"] for a in inspected["retained_assets"]] == [
        9981,
        9774,
        10026,
        10012,
        9987,
        9958,
        9933,
        9920,
        9907,
        9894,
        9881,
        9868,
        9838,
        9825,
        9812,
        9799,
    ]
    assert [a["experiment_id"] for a in inspected["sealed_fourteen_audit_references"]] == [
        9801,
        9814,
        9827,
        9840,
        9870,
        9883,
        9896,
        9909,
        9922,
        9935,
        9960,
        9989,
        10014,
        10028,
        10020,
        10029,
        10031,
        10032,
    ]
    assert [r["generation"] for r in cfg["history"]] == list(range(780, 846))
    assert e.inspect(e.ROOT, Path(inspected["inspection_raw"])) == inspected
    assert len(inspected["tasks"]) == 14
    assert [r["experiment_id"] for r in inspected["diagnostic_only"]] == [
        9961,
        9966,
        9990,
        9996,
        9997,
        9998,
    ]
    assert all(r["readiness_authority"] is False for r in inspected["diagnostic_only"])
    value = c.build(inspected, checks, covered, {}, "20261210", 0, {})
    assert value["milestone"] == "2026.12.846"
    assert value["task_id"] == "exp10033-contract"
    assert type(value["experiment_id"]) is int and value["experiment_id"] == 10033
    assert type(value["random_seed"]) is int and value["random_seed"] == 10033
    assert value["reproducibility_checksum"].startswith("sha256:")
    assert len(value["reproducibility_checksum"]) == 71
    assert all(value[k] == 1 for k in cfg["score_assets"])
    assert len(value["per_unit_rows"]) == 14
    assert len(json.dumps(value).encode()) < 10_000_000


@pytest.mark.parametrize(
    "number",
    [
        10012,
        10014,
        10028,
        10020,
        10029,
        10031,
        10032,
        9994,
        9801,
        9814,
        9827,
        9840,
        9870,
        9883,
        9896,
        9909,
        9922,
        9935,
        9960,
        9989,
    ],
)
def test_cohort_and_audit_metadata_rejected(tmp_path, monkeypatch, metadata_only_retention, number):
    """SCENARIO-REPORT-10033-RETENTION: cohort and each sealed audit reject changed identity."""
    original = e.read

    def changed(pin):
        value = original(pin)
        if Path(pin["path"]).name.startswith(f"experiment_{number}_"):
            value["experiment_id"] = str(number)
        return value

    monkeypatch.setattr(e, "read", changed)
    assert not all(r["passed"] for r in e.inspect(e.ROOT, tmp_path)["checks"])


@pytest.mark.parametrize(
    "key,value", [("evaluator_vault_unopened", False), ("selected_item_count", 815)]
)
def test_unopened_official_holdout_binding(
    tmp_path, monkeypatch, metadata_only_retention, key, value
):
    """SCENARIO-REPORT-10033-RETENTION: both official cohort conditions bind readiness."""
    original = e.read

    def changed(pin):
        obj = original(pin)
        if Path(pin["path"]).name.startswith("experiment_10020_"):
            obj[key] = value
        return obj

    monkeypatch.setattr(e, "read", changed)
    assert (
        e.inspect(e.ROOT, tmp_path)["authority_scores"]["v845_truthfulqa_cohort_retained_score"]
        == 0
    )


def test_publication_preserves_historical_experiment_id(inspected, checks, covered, tmp_path):
    """SCENARIO-REPORT-10033-PUBLICATION: task identity scopes publication without deleting history."""
    output = tmp_path / (e.NAME + ".json")
    sibling = tmp_path / "experiment_10033_jev_tetris_semif_comparison_corrected.json"
    sibling.write_text('{"experiment_id":10033,"historical":true}')
    original = sibling.read_bytes()
    value = c.build(inspected, checks, covered, {}, "20261210", 0, {})

    def validator(path):
        assert json.loads(path.read_bytes()) == value
        return dict(passed=True)

    result = c.publish_primary(output, value, validator)
    assert result["primary_sha256"] == e.ref(output)["sha256"]
    assert result["primary_path"] == str(output)
    assert sibling.read_bytes() == original
    canonical = output.read_bytes()
    with pytest.raises(ValueError, match="candidate_rejected"):
        c.publish_primary(output, value, lambda _: dict(passed=False))
    assert output.read_bytes() == canonical

    def drift(path):
        path.write_text("{}")
        return dict(passed=True)

    with pytest.raises(ValueError, match="candidate_changed"):
        c.publish_primary(output, value, drift)
    assert output.read_bytes() == canonical
    output.write_text('{"task_id":"different"}')
    with pytest.raises(ValueError, match="conflicting_identity"):
        c.publish_primary(output, value, validator)


def test_next_queue_fallback(tmp_path):
    """SCENARIO-REPORT-10033-AUTHORITY: pre-activation queue bytes remain authoritative."""
    active = tmp_path / e.ACTIVE
    active.write_text("milestone: 2026.12.845\n")
    next_queue = tmp_path / "research-roadmap-next.yaml"
    next_queue.write_text("milestone: 2026.12.846\n")
    assert e.resolve_pin(tmp_path, e.ACTIVE, e.ref(next_queue)["sha256"]) == e.ref(next_queue)


def test_pinned_prompt_literals():
    """SCENARIO-REPORT-10033-AUTHORITY: conductor fallback preserves scientific literals."""
    cfg = config()
    assert cfg["prompt_literals"] == ["{q}", "{a}", "{0.10, 0.20, 0.40}"]
    rows = e.authority((e.ROOT / e.DESIGN).read_bytes(), (e.ROOT / e.ACTIVE).read_bytes(), cfg)
    assert all(r["passed"] for r in rows if r["name"].endswith(":prompt_format"))


def test_v845_preserved_lineage_and_truthfulqa_binding(inspected):
    """REQ-REPORT-10033-RETENTION: preserve prior inputs and bind the newest fitted heads."""
    cfg = config()
    prior = e.read(cfg["previous_config_reference"])
    assert cfg["history"][:-1] == prior["history"]
    assert cfg["history"][-1]["generation"] == 845
    heads = next(p for p in cfg["authorities"] if p["experiment_id"] == 10026)
    fitted = next(p for p in heads["references"] if p["field"] == "fitted_heads_reference")
    assert (
        fitted["sha256"]
        == "sha256:be03510e2436dc4a4517fb72088d1d62e5def52875a54582ffeba268c5340f83"
    )
    assert inspected["authority_scores"]["v845_truthfulqa_heads_retained_score"] == 1
