"""REQ-V855-CONTRACT-1: qualify the V855 contract and its owned checks."""

import ast
from copy import deepcopy
import inspect
import json
import math
import os
from pathlib import Path
import runpy
import subprocess

from coverage import Coverage
import pytest
import yaml

from carnot.reporting import v855_contract as c
from carnot.reporting import v855_contract_evidence as e
from carnot.reporting.current_work_receipt import atomic_json, canonical_hash
from carnot.reporting.v830_contract_evidence import read, ref
from carnot.reporting.v852_contract import verifier_check


def config():
    return read(ref(e.ROOT / e.CONFIG))


@pytest.fixture(scope="module")
def work(tmp_path_factory):
    return e.inspect(e.ROOT, tmp_path_factory.mktemp("v855"))


@pytest.fixture
def checks(tmp_path):
    path = tmp_path / "receipt.json"
    atomic_json(path, {})
    return [
        dict(
            name=n,
            passed=True,
            timed_out=False,
            exit_code=0,
            stdout_reference=ref(path),
            stderr_reference=ref(path),
        )
        for n in c.REQUIRED
    ]


@pytest.fixture
def covered():
    return dict(
        percent=100.0,
        complete=True,
        importer_tests=c.importers(e.ROOT),
        files=[dict(path=p, statements=1, missing=[], excluded=[]) for p in e.OWNED],
    )


@pytest.mark.parametrize(
    "mutation", ["none", "bytes", "milestone", "count", "order", "field", "gate", "prompt", "prior"]
)
def test_authority(mutation):
    """SCENARIO-V855-CONTRACT-1: check exact bytes and independent declarations."""
    cfg = config()
    text = (e.ROOT / e.DESIGN).read_bytes()
    queue = (e.ROOT / e.ACTIVE).read_bytes()
    obj = yaml.safe_load(queue)
    if mutation == "bytes":
        queue += b"\n"
    elif mutation == "milestone":
        obj["milestone"] = "wrong"
    elif mutation == "count":
        obj["tasks"].pop()
    elif mutation == "order":
        obj["tasks"].reverse()
    elif mutation == "field":
        obj["tasks"][0]["max_turns"] = 0
    elif mutation == "gate":
        obj["tasks"][2]["gated_on"][0]["artifact_field"] = "invented"
    elif mutation == "prompt":
        obj["tasks"][0]["prompt"] += " {unknown}"
    elif mutation == "prior":
        obj["tasks"][0]["prior_failures"] = []
    if mutation not in {"none", "bytes"}:
        queue = yaml.safe_dump(obj).encode()
    assert all(r["passed"] for r in e.authority(text, queue, cfg)) is (mutation == "none")


def test_retained_inventory(work):
    """REQ-V855-CONTRACT-2: keep every retained asset and blocked slot."""
    cfg = config()
    assert all(r["passed"] for r in work["checks"])
    assert [h["generation"] for h in cfg["history"]] == list(range(780, 855))
    assert cfg["history"][:-1] == read(cfg["previous_config_reference"])["history"]
    assert len(work["retained_assets"]) == 34
    assert set(cfg["retained_asset_ids"]) == {
        9774,
        9981,
        10078,
        10106,
        10138,
        10093,
        10120,
        10121,
        10139,
        10141,
        10145,
        10146,
        10148,
        10153,
        10135,
        10112,
        10098,
        10084,
        10069,
        10040,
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
    }
    assert [p["experiment_id"] for p in work["retained_assets"]] == cfg["retained_asset_ids"]
    assert len(work["sealed_twenty_audit_references"]) == 20
    assert all(d["readiness_authority"] is False for d in work["diagnostic_only"])
    assert work["diagnostic_only"][-1]["experiment_id"] == 10147
    assert [d["experiment_id"] for d in work["blocked_only"]] == [
        *range(10125, 10130),
        *range(10149, 10153),
    ]
    assert all(d["readiness_authority"] is False for d in work["blocked_only"])
    assert {10132, 10140, 10142, 10143, 10144, 10154} <= {
        p["experiment_id"] for p in cfg["lineage_authorities"]
    }
    assert e.inspect(e.ROOT, Path(work["inspection_raw"])) == work
    for name in ("evaluator_labels.json", "evaluator_vault.json"):
        with pytest.raises(ValueError, match="sealed_labels"):
            e.authenticate_operand(dict(path=name, sha256="unused"))


@pytest.mark.parametrize(
    "number",
    [
        10106,
        10093,
        10135,
        10137,
        10138,
        10139,
        10140,
        10141,
        10142,
        10144,
        10145,
        10146,
        10148,
        10153,
        10154,
    ],
)
def test_producer_mutation(work, monkeypatch, tmp_path, number):
    """SCENARIO-V855-CONTRACT-2: reject changed producer identity and bound fields."""
    original = e.read
    # These cases change metadata. Authenticate sources without copying the same archives for each case.
    monkeypatch.setattr(e, "retain", lambda pin, target: ref(e.authenticate_operand(pin)))

    def changed(pin):
        value = original(pin)
        if Path(pin["path"]).name.startswith(f"experiment_{number}_"):
            value["experiment_id"] = str(number)
        return value

    monkeypatch.setattr(e, "read", changed)
    assert not all(r["passed"] for r in e.inspect(e.ROOT, tmp_path)["checks"])


def test_sealed_reader(work, monkeypatch, tmp_path):
    """REQ-V855-CONTRACT-2: no reader opens evaluator labels."""
    original = Path.open

    def guarded(path, *args, **kwargs):
        assert path.name not in {"evaluator_labels.json", "evaluator_vault.json"}
        return original(path, *args, **kwargs)

    monkeypatch.setattr(Path, "open", guarded)
    assert all(e.inspect(e.ROOT, tmp_path)["authority_scores"].values())


@pytest.mark.parametrize("bad", ["none", "missing", "failed", "coverage", "excluded", "authority"])
def test_reduction(work, checks, covered, bad):
    """SCENARIO-V855-CONTRACT-3: gate only current work and real complete coverage."""
    work = deepcopy(work)
    if bad == "missing":
        checks.pop()
    elif bad == "failed":
        checks[0]["passed"] = False
    elif bad == "coverage":
        covered["files"][0]["missing"] = [1]
    elif bad == "excluded":
        covered["files"][0]["excluded"] = [1]
    elif bad == "authority":
        work["checks"][0]["passed"] = False
    value = c.build(
        work,
        checks,
        covered,
        dict(failed=["old"], timeouts=["old"]),
        "20261212",
        dict(launch=1.0),
        {},
    )
    assert value["contract_ready_score"] == int(bad == "none")
    assert all(v == int(bad == "none") for k, v in value.items() if k.endswith("_score"))
    assert value["health_run"]["affects_gate"] is False


@pytest.mark.parametrize(
    "severity,code,kind,passed",
    [
        (-1, 0, None, True),
        (0, 1, "info", True),
        (1, 1, "warning", False),
        (2, 1, "critical", False),
    ],
)
def test_verifier(tmp_path, severity, code, kind, passed):
    """REQ-V855-CONTRACT-3: accept info-only flags with exit one."""
    path = tmp_path / "report.json"
    flags = [] if kind is None else [dict(severity=kind)]
    report = dict(
        reports=[
            dict(
                loaded=True,
                max_severity=severity,
                flag_count=len(flags),
                warning_count=int(severity == 1),
                critical_count=int(severity == 2),
                flags=flags,
            )
        ]
    )
    atomic_json(path, report)
    result = verifier_check(dict(exit_code=code, timed_out=False, stdout_reference=ref(path)))
    assert result["passed"] is passed
    if severity == 0:
        assert report["reports"][0]["warning_count"] == 0
        assert report["reports"][0]["critical_count"] == 0
        assert result["exit_code"] == 1
        assert result["verifier_report"]["reports"][0]["flag_count"] == 1


def test_final_schema_and_strict_rows(work, checks, covered, tmp_path):
    """REQ-V855-CONTRACT-5: assert identity, required fields, and strict row output."""
    value = c.build(work, checks, covered, {}, "20261212", dict(launch=1.0), {})
    assert type(value["duration_s"]) is float
    assert math.isfinite(value["duration_s"]) and value["duration_s"] > 0
    assert isinstance(value["phase_timings_s"], dict)
    assert all(
        isinstance(value[k], dict)
        for k in ("task_clock_reference", "task_timestamps", "runner_identity")
    )
    assert value["target_model"] == "not_applicable_no_model_load"
    assert value["milestone"] == "2026.12.855"
    assert value["task_id"] == "exp10155-contract"
    assert type(value["experiment_id"]) is int and value["experiment_id"] == 10155
    assert type(value["random_seed"]) is int and value["random_seed"] == 10155
    assert value["reproducibility_checksum"].startswith("sha256:")
    assert len(value["reproducibility_checksum"]) == 71
    assert value["owned_statement_coverage"]["percent"] == 100.0
    assert value["owned_statement_coverage"]["complete"] is True
    assert value["gate_policy"] == "current_milestone_only_v1"
    assert value["inference_substrate_class"] == "no_model_load"
    assert value["MODEL_SPECS"] == [] and value["verifier_is_oracle"] is False
    assert len(value["full_task_objects"]) == len(value["per_unit_rows"]) == 14
    assert all(value[k] == 1 for k in config()["score_assets"])
    path = tmp_path / "final.json"
    atomic_json(path, value)
    assert path.stat().st_size < 10_000_000
    e.progress("strict_rows_test_before")
    result = subprocess.run(
        [
            str(e.ROOT / ".venv/bin/python"),
            "scripts/verdict_row_consistency_lint.py",
            "--strict",
            str(path),
        ],
        capture_output=True,
        text=True,
        timeout=60,
    )
    e.progress("strict_rows_test_after")
    assert result.returncode == 0, result.stdout + result.stderr


def test_importers_and_definitions(tmp_path):
    """REQ-V855-CONTRACT-5: use executable imports and defining modules."""
    folder = tmp_path / "tests/python"
    folder.mkdir(parents=True)
    (folder / "test_direct.py").write_text("from carnot.reporting.v855_contract import build")
    (folder / "test_data.py").write_text("name='v855_contract'")
    assert c.importers(tmp_path) == sorted([e.TEST, "tests/python/test_direct.py"])
    for module in (c, e):
        for node in ast.parse(inspect.getsource(module)).body:
            if (
                isinstance(node, ast.ImportFrom)
                and node.module
                and node.module.startswith("carnot.")
            ):
                imported = __import__(node.module, fromlist=["*"])
                definitions = {
                    n.name
                    for n in ast.parse(inspect.getsource(imported)).body
                    if isinstance(n, ast.FunctionDef)
                }
                for alias in node.names:
                    if inspect.isfunction(getattr(imported, alias.name)):
                        assert alias.name in definitions


def test_coverage_qualify(tmp_path, monkeypatch):
    """REQ-V855-CONTRACT-3: read measured statements from Coverage.py data."""
    tracer = Coverage(data_file=str(tmp_path / ".coverage"), config_file=False)
    tracer.get_data().add_lines({str(e.ROOT / e.OWNED[0]): {1}})
    tracer.save()
    value = c.coverage_result(tmp_path)
    assert not value["complete"] and value["percent"] < 100
    monkeypatch.setattr(c, "run", lambda name, *a, **kw: dict(name=name, passed=True))
    checks, measured = c.qualify(tmp_path)
    assert [r["name"] for r in checks] == list(c.REQUIRED[:-3])
    assert measured == value


@pytest.mark.parametrize("passed,timed_out", [(True, False), (False, False), (False, True)])
def test_health(tmp_path, monkeypatch, passed, timed_out):
    """REQ-V855-CONTRACT-6: preserve every health failure and timeout."""
    monkeypatch.setattr(
        c, "run", lambda name, *a, **kw: dict(name=name, passed=passed, timed_out=timed_out)
    )
    result = c.health_run(tmp_path, 1)
    assert result["affects_gate"] is False and len(result["receipts"]) == 2
    assert bool(result["failed"]) is (not passed and not timed_out)
    assert bool(result["timeouts"]) is timed_out


def test_replay(work, checks, covered, tmp_path, monkeypatch):
    """SCENARIO-V855-CONTRACT-5: reauthenticate sources and reject changed claims."""
    atomic_json(tmp_path / "work.json", work)
    value = c.build(work, checks, covered, {}, "20261212", dict(launch=1.0), {})
    value["work_reference"] = ref(tmp_path / "work.json")
    path = tmp_path / "candidate.json"
    atomic_json(path, value)
    monkeypatch.setattr(c, "coverage_result", lambda _: covered)
    assert c.replay(path)["passed"]
    value["contract_ready_score"] = 0
    atomic_json(path, value)
    assert not c.replay(path)["passed"]
    monkeypatch.setattr(e, "inspect", lambda *a: {})
    assert not c.replay(path)["passed"]
    path.write_text("invalid")
    assert not c.replay(path)["passed"]


def test_cold_replay(work, checks, tmp_path):
    """SCENARIO-V855-CONTRACT-5: run a real child outside the checkout."""
    raw = Path(work["inspection_raw"])
    tracer = Coverage(data_file=str(raw / ".coverage"), config_file=False)
    tracer.get_data().add_lines({str(e.ROOT / e.OWNED[0]): {1}})
    tracer.save()
    covered = c.coverage_result(raw)
    atomic_json(tmp_path / "work.json", work)
    value = c.build(work, checks, covered, {}, "20261212", dict(launch=1.0), {})
    value["work_reference"] = ref(tmp_path / "work.json")
    path = tmp_path / "candidate.json"
    env = {
        k: v for k, v in os.environ.items() if k != "PYTHONPATH" and not k.startswith("COVERAGE_")
    }
    for tampered in (False, True):
        value["contract_ready_score"] = int(tampered)
        atomic_json(path, value)
        e.progress("cold_replay_test_before")
        result = subprocess.run(
            [str(e.ROOT / ".venv/bin/python"), str(e.ROOT / e.CLI), "--replay", str(path)],
            cwd=tmp_path,
            env=env,
            capture_output=True,
            text=True,
            timeout=120,
        )
        e.progress("cold_replay_test_after")
        assert result.returncode == int(tampered), result.stdout + result.stderr


def test_cli(work, checks, covered, monkeypatch, tmp_path):
    """REQ-V855-CONTRACT-4: exercise orchestration and all CLI exit paths."""
    monkeypatch.setattr(e, "ROOT", tmp_path)
    monkeypatch.setattr(e, "inspect", lambda *a: work)
    monkeypatch.setattr(c, "qualify", lambda _: (checks[:-3], covered))
    monkeypatch.setattr(c, "health_run", lambda _: dict(failed=["old"]))
    monkeypatch.setattr(c, "run", lambda name, *a, **kw: dict(checks[-1], name=name))
    monkeypatch.setattr(c, "verifier_check", lambda value: value)
    monkeypatch.setattr(c, "replay", lambda _: dict(passed=True))
    monkeypatch.setattr(c, "publish_primary", lambda path, value, validator: validator(path))
    assert c.main([]) == 0
    assert c.main(["--date", "invalid"]) == 1
    assert c.main(["--replay", "unused"]) == 0
    monkeypatch.setattr(c, "replay", lambda _: dict(passed=False))
    assert c.main(["--replay", "unused"]) == 1
    monkeypatch.setattr(c, "run", lambda name, *a, **kw: dict(checks[-1], name=name, passed=False))
    assert c.main([]) == 1
    monkeypatch.setattr(c, "main", lambda **kw: 0)
    with pytest.raises(SystemExit) as exc:
        runpy.run_path(str(Path(__file__).resolve().parents[2] / e.CLI), run_name="__main__")
    assert exc.value.code == 0


def test_prompt_fields():
    """SCENARIO-V855-CONTRACT-1: allow only the two conductor prompt fields."""
    cfg = config()
    assert cfg["prompt_fields"] == ["project_root", "date"]
    rows = e.authority((e.ROOT / e.DESIGN).read_bytes(), (e.ROOT / e.ACTIVE).read_bytes(), cfg)
    assert all(r["passed"] for r in rows if r["name"].endswith(":prompt"))


def test_measurement_limit(tmp_path, monkeypatch):
    """SCENARIO-V855-CONTRACT-4: enforce the process safety stop before later phases."""
    monkeypatch.setattr(e, "ROOT", tmp_path)
    monkeypatch.setattr(c.time, "monotonic", lambda: 3300)
    with pytest.raises(TimeoutError, match="measurement_budget"):
        c.main([], entry_clock=(0.0, "start"), phase_timings=dict.fromkeys(c.PHASES, 0.0))


@pytest.mark.parametrize("field", ["operator", "project_root.__class__"])
def test_prompt_rehashed_field(field):
    """SCENARIO-V855-CONTRACT-1: reject unknown fields even with matching task and YAML pins."""
    cfg = config()
    original = (e.ROOT / e.ACTIVE).read_bytes()
    queue = yaml.safe_load(original)
    queue["tasks"][0]["prompt"] += " {" + field + "}"
    candidate = yaml.safe_dump(queue).encode()
    cfg["task_hash"] = canonical_hash(queue["tasks"])
    text = (e.ROOT / e.DESIGN).read_bytes().replace(original, candidate)
    rows = e.authority(text, candidate, cfg)
    assert next(r for r in rows if r["name"] == "embedded_yaml_byte_parity")["passed"]
    assert next(r for r in rows if r["name"] == "full_task_digest")["passed"]
    assert not next(r for r in rows if r["name"] == "exp10155-contract:prompt")["passed"]


def test_missing_duration_rejected(work, checks, covered, tmp_path):
    """SCENARIO-V855-CONTRACT-4: missing duration must fail the external verifier."""
    value = c.build(work, checks, covered, {}, "20261212", dict(launch=1.0), {})
    # The verifier exempts no-model work. A synthetic model claim exercises its duration guard.
    value.update(
        inference_substrate="live_llm_inference",
        inference_substrate_class="model_load_no_generation",
        target_model="synthetic_duration_fixture",
        preconditions_checked=dict(synthetic_fixture=True),
    )
    del value["duration_s"]
    path = tmp_path / "missing_duration.json"
    atomic_json(path, value)
    e.progress("missing_duration_test_before")
    result = subprocess.run(
        [str(e.ROOT / ".venv/bin/python"), "scripts/adversarial_verify.py", str(path), "--json"],
        capture_output=True,
        text=True,
        timeout=60,
    )
    e.progress("missing_duration_test_after")
    report = json.loads(result.stdout)["reports"][0]
    assert result.returncode == 1 and report["max_severity"] >= 1
    assert any(
        flag["kind"] == "METHODOLOGY_MISSING" and "duration_s" in flag["detail"]
        for flag in report["flags"]
    )


def test_invalid_duration(work, checks, covered):
    """REQ-V855-CONTRACT-4: reject invalid measured duration before publication."""
    for duration in (0.0, -1.0, float("nan"), float("inf")):
        with pytest.raises(ValueError, match="duration_s"):
            c.build(work, checks, covered, {}, "20261212", dict(launch=duration), {})
