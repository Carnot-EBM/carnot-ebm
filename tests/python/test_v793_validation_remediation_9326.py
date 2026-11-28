"""REQ-REPORT-9326-V793 tests for V793 validation shard remediation.

Spec refs:
  REQ-REPORT-9326-V793
  SCENARIO-REPORT-9326-V793
  SCENARIO-REPORT-9326-V793-CONTROLS
"""

from __future__ import annotations

from copy import deepcopy
import json
from pathlib import Path
import subprocess
import sys
from typing import Any

import pytest

import scripts.adversarial_verify as av
from carnot.reporting import (
    arc_mechanic_routing_9178,
    forward_qualification_9140,
    historical_contract_inputs,
    primary_publication,
    v780_capstone,
    v780_contract_evidence,
    v781_capstone,
    v781_contract_evidence,
    v783_contract,
    v789_forward_qualification,
    v793_validation_remediation as m,
    validation_schedule_9139,
    validation_schedule_runner_9139,
)
from carnot.reporting.current_work_receipt import atomic_json, sha256_file

Json = dict[str, Any]


def test_defect_1_outside_checkout_primary_publication_import_control(tmp_path: Path) -> None:
    """SCENARIO-REPORT-9326-V793-CONTROLS: Defect 1 outside-checkout import control and fix."""
    # Negative control: without repo ROOT on sys.path, importing scripts.conductor_gates fails
    neg = subprocess.run(
        [
            "env",
            f"--chdir={tmp_path}",
            "--unset=PYTHONPATH",
            str(m.ROOT / ".venv/bin/python"),
            "-c",
            "import sys; sys.path = [p for p in sys.path if not p.endswith('carnot')]; "
            "import scripts.conductor_gates",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert neg.returncode != 0
    assert "No module named 'scripts.conductor_gates'" in neg.stderr

    # Remediated path: importing carnot.reporting.primary_publication outside checkout succeeds
    pos = subprocess.run(
        [
            "env",
            f"--chdir={tmp_path}",
            "--unset=PYTHONPATH",
            str(m.ROOT / ".venv/bin/python"),
            "-c",
            "import carnot.reporting.primary_publication as pp; "
            "assert hasattr(pp, 'evaluate_gates')",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert pos.returncode == 0, pos.stderr
    assert str(m.ROOT) in sys.path
    assert hasattr(primary_publication, "evaluate_gates")


def test_defect_2_isolated_historical_roots_v780_v781_v789_through_v792(
    tmp_path: Path,
) -> None:
    """SCENARIO-REPORT-9326-V793-CONTROLS: Defect 2 historical root isolation control and fix."""
    # Negative control: live checkout ROOT has moved past V780/V781
    live_v780 = v780_contract_evidence.authority(m.ROOT)
    assert not all(c["passed"] for c in live_v780["checks"])
    live_v781 = v781_contract_evidence.authority(m.ROOT)
    assert not all(c["passed"] for c in live_v781["checks"])

    # Remediated isolated roots for V780 and V781 contract and capstone suites
    iso_780_contract = historical_contract_inputs.original_root(
        tmp_path / "v780_contract", 780, suite="contract"
    )
    assert all(c["passed"] for c in v780_contract_evidence.inspect(iso_780_contract)["checks"])

    iso_780_capstone = historical_contract_inputs.original_root(
        tmp_path / "v780_capstone", 780, suite="capstone"
    )
    assert all(
        c["passed"]
        for c in v780_capstone.evidence.authenticate(iso_780_capstone, tmp_path / "raw780")[
            "checks"
        ]
    )

    iso_781_contract = historical_contract_inputs.original_root(
        tmp_path / "v781_contract", 781, suite="contract"
    )
    assert all(c["passed"] for c in v781_contract_evidence.inspect(iso_781_contract)["checks"])

    iso_781_capstone = historical_contract_inputs.original_root(
        tmp_path / "v781_capstone", 781, suite="capstone"
    )
    assert all(
        c["passed"]
        for c in v781_capstone.evidence.authenticate(iso_781_capstone, tmp_path / "raw781")[
            "checks"
        ]
    )

    for gen in (789, 790, 791, 792):
        iso = historical_contract_inputs.original_root(
            tmp_path / f"v{gen}_contract", gen, suite="contract"
        )
        assert (iso / "research-roadmap.yaml").is_file()


def test_defect_3_historical_baseline_pins_and_redirect_resolution(tmp_path: Path) -> None:
    """SCENARIO-REPORT-9326-V793-CONTROLS: Defect 3 historical byte-pin drift control and fix."""
    pins = m.ensure_historical_baselines(m.ROOT)
    assert len(pins) == len(m.HISTORICAL_BASELINE_SPECS)
    for spec in m.HISTORICAL_BASELINE_SPECS:
        live_sha = sha256_file(m.ROOT / spec["live_relpath"])
        # Negative control: live checkout file has drifted from historical pin
        assert live_sha != spec["expected_sha256"]
        baseline_path = m.ROOT / spec["baseline_relpath"]
        assert baseline_path.is_file()
        assert sha256_file(baseline_path) == spec["expected_sha256"]

    historical = json.loads(
        (m.ROOT / "results/experiment_9139_v779_validation_schedule.json").read_bytes()
    )
    coverage_reference = historical["replay_input"]["work"]["coverage"]["data_reference"]
    assert sha256_file(Path(coverage_reference["path"])) == coverage_reference["sha256"]
    auth_9139 = validation_schedule_9139.authenticate(m.ROOT, tmp_path / "raw9139")
    assert all(c["passed"] for c in auth_9139["checks"]), [
        c for c in auth_9139["checks"] if not c["passed"]
    ]
    assert validation_schedule_runner_9139.replay(
        m.ROOT / "results/experiment_9139_v779_validation_schedule.json"
    )["replay_passed"]
    auth_9140 = forward_qualification_9140.authenticate(m.ROOT, tmp_path / "raw9140")
    assert all(c["passed"] for c in auth_9140["checks"][:-1])
    assert auth_9140["checks"][-1]["check"] == "complete_schedule_projection"
    assert auth_9140["checks"][-1]["passed"] is False
    assert auth_9140["checks"][-1]["observed"] == 27880.142389201996
    assert auth_9140["checks"][-1]["expected"] == 3300
    assert sha256_file(Path(coverage_reference["path"])) == coverage_reference["sha256"]


def test_defect_4_substrate_precedence_7158_and_v784_cold_replay_headroom() -> None:
    """SCENARIO-REPORT-9326-V793-CONTROLS: Defect 4 substrate precedence and cold_replay deadline."""
    artifact_7158 = {
        "experiment": 7158,
        "honest_verdict": "complete: true_positive",
        "inference_substrate": "exact_source_fixture_construction",
        "inference_substrate_class": "cpu_exact_solver_or_simulator",
        "model_invoked": False,
        "duration_s": 0.42,
        "MODEL_SPECS": [],
        "source_text": "paper reference mentioning Qwen3.5-35B-A3B-GGUF and llama.cpp",
    }
    assert av.duration_floor_for_artifact(artifact_7158) == {
        "substrate": "exact_source_fixture_construction",
        "min_duration_s": av.DETERMINISTIC_VERIFIER_MIN_DURATION_S,
        "reason": "deterministic_verifier",
    }
    # Negative control: non-deterministic verifier with cpu_exact_solver_or_simulator class
    other_solver = {
        "experiment": 7159,
        "honest_verdict": "complete: true_positive",
        "inference_substrate": "custom_exact_solver_run",
        "inference_substrate_class": "cpu_exact_solver_or_simulator",
        "model_invoked": False,
        "duration_s": 0.42,
    }
    assert av.duration_floor_for_artifact(other_solver) == {
        "substrate": "cpu_exact_solver_or_simulator",
        "min_duration_s": av.NO_LLM_DECLARED_MIN_DURATION_S,
        "reason": "substrate_class",
    }
    assert "max(kwargs.get" in Path(v783_contract.__file__).read_text(encoding="utf-8")


def test_defect_5_arc_mechanic_routing_9178_and_solver_kit_coverage_scope(
    tmp_path: Path,
) -> None:
    """SCENARIO-REPORT-9326-V793-CONTROLS: Defect 5 ARC 124-row matrix and solver kit coverage."""
    inspected = arc_mechanic_routing_9178.inspect(m.ROOT)
    assert all(c["passed"] for c in inspected["checks"])
    baseline = inspected["baseline_rows"]
    # Negative control: pre-promotion empty-game `before` differs from specialist-promoted output
    stale_refs = [
        r
        for r in baseline
        if r["recognized"]
        and not r["game_name"]
        and r["mechanic"] == "two_phase_cast_grid_then_tank_exit"
    ]
    assert stale_refs
    rows = arc_mechanic_routing_9178.routing_rows(baseline)
    assert len(rows) == 124
    assert all(r["passed"] for r in rows)

    cov_args = v789_forward_qualification.write_shard_coverage_config(tmp_path, m.ROOT)
    assert any("arc_solver_kit.py" in a or "agentic" in a for a in cov_args)
    ini_text = (tmp_path / "coverage_shards.ini").read_text(encoding="utf-8")
    assert "arc_solver_kit.py" in ini_text


def test_reproduce_and_verify_five_defects_and_compact_lifecycle(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """SCENARIO-REPORT-9326-V793: Full 5-defect verification, compact build, replay, and tamper."""
    raw = tmp_path / "raw9326"
    work = m.prepare(m.ROOT, raw, "20261122", execute_shards=False)
    assert all(c["passed"] for c in work["checks"])
    assert len(work["defect_remediation_rows"]) == 5
    assert all(
        r["remediated_passed"] and r["negative_control_observed"]
        for r in work["defect_remediation_rows"]
    )

    # Simulate passing shard receipts and owned coverage for unit-level build/replay test
    validation = fixture_validation(work)
    atomic_json(raw / "validation.json", validation)
    value = m.build(work, validation)
    assert value["honest_verdict"] == "complete_null_v793_validation_remediation"
    assert value["verdict_class"] == "null"
    assert value["shard_remediation_ready_score"] == 1
    assert value["required_checks_passed"] is True
    assert value["sample_size_budget"]["intended"] == 5 + len(m.REMEDIATED_SHARD_SPECS)
    assert value["sample_size_budget"]["completed"] == value["sample_size_budget"]["intended"]

    candidate = tmp_path / "experiment_9326_v793_validation_remediation.json"
    atomic_json(candidate, value)
    assert candidate.stat().st_size < m.MAX_PRIMARY_BYTES
    assert m.replay(candidate) == {"passed": True, "replay_passed": True}

    terminal_calls = []

    def terminal_child(name: str, argv: list[str], logs: Path, **kwargs: Any) -> Json:
        terminal_calls.append((name, argv))
        assert 0 < kwargs["deadline"] <= 300
        assert kwargs["heartbeat"] == 60
        return dict(name=name, passed=True)

    monkeypatch.setattr(m, "child", terminal_child)
    assert m.validate(candidate, tmp_path / "terminal", m.time.monotonic() + 30)["passed"]
    assert [r[0] for r in terminal_calls] == ["cold_replay", "adversarial", "strict_rows"]
    assert "--strict" in terminal_calls[-1][1]
    monkeypatch.undo()

    for reference, error in (
        (dict(path=validation["checks"][0]["stdout_path"]), "validation_log_hash"),
        (validation["shard_receipts"][0]["coverage_reference"], "shard_evidence_hash"),
    ):
        evidence = Path(reference["path"])
        original_bytes = evidence.read_bytes()
        evidence.write_bytes(original_bytes + b"altered")
        with pytest.raises(ValueError, match=error):
            m.replay(candidate)
        evidence.write_bytes(original_bytes)
    oversized = tmp_path / "oversized.json"
    oversized.write_bytes(b" " * m.MAX_PRIMARY_BYTES)
    with pytest.raises(ValueError, match="primary_json_exceeds_10mb"):
        m.replay(oversized)

    # Tamper controls
    for field, bad in [
        ("shard_remediation_ready_score", 0),
        ("honest_verdict", "complete_disqualified_v793_validation_remediation"),
        ("reproducibility_checksum", "sha256:" + "0" * 64),
    ]:
        tampered = deepcopy(value)
        tampered[field] = bad
        if field != "reproducibility_checksum":
            tampered["reproducibility_checksum"] = m.checksum(tampered)
        bad_path = tmp_path / f"tampered_{field}.json"
        atomic_json(bad_path, tampered)
        with pytest.raises(ValueError):
            m.replay(bad_path)

    # Sidecar hash tamper control
    tampered_sc = deepcopy(value)
    tampered_sc["remediated_shard_rows"]["sidecar_reference"]["sha256"] = "sha256:" + "f" * 64
    tampered_sc["reproducibility_checksum"] = m.checksum(tampered_sc)
    sc_path = tmp_path / "tampered_sidecar.json"
    atomic_json(sc_path, tampered_sc)
    with pytest.raises(ValueError, match="operand_hash"):
        m.replay(sc_path)


def test_missing_upstream_blocks_and_private_cli_outside_checkout(tmp_path: Path) -> None:
    """SCENARIO-REPORT-9326-V793-CONTROLS: Missing upstream blocks and private CLI outside cwd."""
    empty_root = tmp_path / "empty_root"
    empty_root.mkdir()
    raw = tmp_path / "blocked_raw"
    work = m.prepare(empty_root, raw, "20261122", execute_shards=False)
    assert not all(c["passed"] for c in work["checks"])
    blocked = m.build(work, {})
    assert blocked["verdict_class"] == "blocked"
    assert blocked["honest_verdict"] == "complete_blocked_v793_validation_remediation"
    assert blocked["shard_remediation_ready_score"] == 0
    assert blocked["inference_substrate_class"] == "blocked_no_run"
    assert all(r["status"] == "censored" for r in blocked["rows"])

    # Disqualified branch when a shard fails
    raw_ok = tmp_path / "disq_raw"
    work_ok = m.prepare(m.ROOT, raw_ok, "20261122", execute_shards=False)
    bad_val = fixture_validation(work_ok)
    bad_val["checks"][0]["passed"] = False
    disq = m.build(work_ok, bad_val)
    assert disq["verdict_class"] == "disqualified"
    assert disq["shard_remediation_ready_score"] == 0

    # Refusal controls on main()
    assert m.main(["--date", "19990101"]) == 1
    assert m.main(["--checks-only", "--output", str(m.ROOT / "results" / "forbidden.json")]) == 1

    # Outside-checkout private CLI execution and cold replay without PYTHONPATH
    out_file = tmp_path / "private_out" / "experiment_9326_v793_validation_remediation.json"
    foreign_cwd = tmp_path / "foreign_cwd"
    foreign_cwd.mkdir()
    cli_res = subprocess.run(
        [
            "env",
            f"--chdir={foreign_cwd}",
            "--unset=PYTHONPATH",
            "JAX_PLATFORMS=cpu",
            str(m.ROOT / ".venv/bin/python"),
            str(m.ROOT / m.CLI),
            "--date",
            "20261122",
            "--checks-only",
            "--output",
            str(out_file),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert cli_res.returncode == 0, cli_res.stdout + "\n" + cli_res.stderr
    assert out_file.is_file()
    diagnostic = json.loads(out_file.read_bytes())
    assert diagnostic["shard_remediation_ready_score"] == 0
    assert diagnostic["required_checks_passed"] is False
    assert diagnostic["validation_receipts"]["passed_count"] == 0

    replay_res = subprocess.run(
        [
            "env",
            f"--chdir={foreign_cwd}",
            "--unset=PYTHONPATH",
            "JAX_PLATFORMS=cpu",
            str(m.ROOT / ".venv/bin/python"),
            str(m.ROOT / m.CLI),
            "--date",
            "20261122",
            "--cold-replay",
            str(out_file),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert replay_res.returncode == 0, replay_res.stdout + "\n" + replay_res.stderr


def test_baseline_tamper_is_refused_without_repair(tmp_path: Path) -> None:
    """SCENARIO-REPORT-9326-V793-RECEIPT-AUTHENTICITY: preserve altered evidence."""
    spec = m.HISTORICAL_BASELINE_SPECS[0]
    target = tmp_path / spec["baseline_relpath"]
    target.parent.mkdir(parents=True)
    target.write_bytes(b"altered historical bytes")
    pins = m.ensure_historical_baselines(tmp_path)
    assert pins[0]["matched"] is False
    assert target.read_bytes() == b"altered historical bytes"
    assert pins[0]["relative_path"] == spec["live_relpath"]
    assert len(pins[0]["git_commit"]) == 40


def test_shards_preserve_original_rosters_and_frozen_nodes(tmp_path: Path) -> None:
    """SCENARIO-REPORT-9326-V793-RECEIPT-AUTHENTICITY: no missing node credit."""
    upstream = json.loads((m.ROOT / m.UPSTREAM_SPECS[2]["relpath"]).read_bytes())
    previous = {
        r["name"]: r for r in upstream["validation_receipts"]["commands"] if not r["passed"]
    }
    commands = m.shard_commands(tmp_path)
    assert set(previous) <= {r["name"] for r in commands}
    for command in commands:
        if command["name"] in previous:
            old_files = [
                str(Path(p).relative_to(m.ROOT))
                for p in previous[command["name"]]["argv"]
                if p.endswith(".py")
            ]
            assert command["test_files"] == old_files
            assert command["expected_nodes"]
    e2e = next(r for r in commands if r["name"] == "e2e018_021")
    assert len(e2e["frozen_nodes"]) == 19
    assert len(e2e["expected_nodes"]) == 25
    events = tmp_path / "incomplete_events.jsonl"
    events.write_text(
        "\n".join(
            json.dumps(dict(nodeid="a", when=p, outcome="passed"))
            for p in ("setup", "call", "teardown")
        )
    )
    counts = m._parse_shard_events(events, ["a", "b"])
    assert counts["completed_nodes"] == 1
    assert counts["missing_nodes"] == 1
    assert counts["censored_nodes"] == 1


def test_modified_coverage_requires_each_added_statement(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """REQ-REPORT-9326-V793: a modified statement cannot hide behind the owned average."""

    class Tracer:
        def analysis2(self, path: str) -> tuple[str, list[int], list[int], list[int], str]:
            return path, [10, 11, 20], [], [11, 20], "11,20"

    monkeypatch.setattr(m, "MODIFIED_TARGETS", ["python/carnot/reporting/primary_publication.py"])
    monkeypatch.setattr(
        m.subprocess, "check_output", lambda *a, **k: "@@ -1 +10,2 @@\n+first\n+second\n"
    )
    report = m.modified_coverage(Tracer())
    assert report["statement_percent"] == 50.0
    assert report["missing_statements"] == 1
    assert report["files"][0]["missing"] == [11]


def fixture_validation(work: Json) -> Json:
    """Build deterministic passing validation metadata for fast unit tests and --checks-only."""
    shards = [
        dict(
            name=s["name"],
            defect_bucket=s["defect_bucket"],
            test_files=s["test_files"],
            coverage_file=s["coverage_file"],
            coverage_exists=True,
            event_log=s["event_log"],
            argv=s["argv"],
            exit_code=0,
            expected_exit=0,
            passed=True,
            normal_exit=True,
            timed_out=False,
            duration_s=0.1,
            total_nodes=len(s["test_files"]),
            completed_nodes=len(s["test_files"]),
            failed_nodes=0,
            error_nodes=0,
        )
        for s in work["shard_commands"]
    ]
    tails = [
        dict(
            name=t["name"],
            argv=t["argv"],
            exit_code=0,
            expected_exit=0,
            passed=True,
            normal_exit=True,
            timed_out=False,
            duration_s=0.1,
        )
        for t in work["tail_commands"]
    ]
    for receipt in [*shards, *tails]:
        for stream in ("stdout", "stderr"):
            path = Path(work["raw"]) / (receipt["name"] + "." + stream)
            path.write_text("unit fixture; never current subprocess evidence\n")
            receipt[stream + "_path"] = str(path)
            receipt[stream + "_sha256"] = sha256_file(path)
    for receipt in shards:
        for key, path_key in (
            ("event_reference", "event_log"),
            ("coverage_reference", "coverage_file"),
        ):
            path = Path(receipt[path_key])
            path.write_text("unit fixture; never current subprocess evidence\n")
            receipt[key] = dict(path=str(path), sha256=sha256_file(path))
    return dict(
        checks=[*shards, *tails],
        shard_receipts=shards,
        tail_receipts=tails,
        modified_statement_coverage=dict(
            statement_percent=100.0, missing_statements=0, excluded_statements=0
        ),
        owned_statement_coverage=dict(
            files=[dict(path=p, statements=[1], missing=[], excluded=[]) for p in m.OWNED],
            statement_percent=100.0,
            missing_statements=0,
            excluded_statements=0,
        ),
    )


def test_execution_qualification_and_normal_main(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """SCENARIO-REPORT-9326-V793: propagate real phase outcomes and shared deadlines."""
    raw = tmp_path / "execution"
    raw.mkdir()
    spec = dict(
        name="unit_control",
        argv=["fixture"],
        test_files=["control.py"],
        defect_bucket="unit_control",
        coverage_file=str(raw / ".coverage.control"),
        event_log=str(raw / "events.jsonl"),
        expected_nodes=["control.py::test_control"],
    )
    monkeypatch.setattr(
        m,
        "authenticate",
        lambda *_: dict(
            checks=[dict(passed=True)], references=[], resources=[], historical_baseline_pins=[]
        ),
    )
    monkeypatch.setattr(m, "reproduce_and_verify_five_defects", lambda *_: [])
    monkeypatch.setattr(m, "shard_commands", lambda *_: [spec])
    monkeypatch.setattr(m, "tail_commands", lambda *_: [dict(name="owned_tests", argv=["fixture"])])

    def run_child(name: str, argv: list[str], logs: Path, **kwargs: Any) -> Json:
        Path(spec["event_log"]).write_text(
            "\n".join(
                json.dumps(dict(nodeid=spec["expected_nodes"][0], when=p, outcome="passed"))
                for p in ("setup", "call", "teardown")
            )
        )
        Path(spec["coverage_file"]).write_bytes(b"fixture coverage")
        assert 0 < kwargs["deadline"] <= 1800
        return dict(name=name, passed=True, normal_exit=True, timed_out=False, exit_code=0)

    monkeypatch.setattr(m, "child", run_child)
    work = m.prepare(m.ROOT, raw, "20261122", measurement_stop=m.time.monotonic() + 20)
    receipt = work["shard_receipts"][0]
    assert receipt["completed_nodes"] == 1
    assert receipt["missing_nodes"] == receipt["failed_nodes"] == 0
    assert receipt["passed"] is True

    class Tracer:
        def __init__(self, **kwargs: Any) -> None:
            pass

        def combine(self, **kwargs: Any) -> None:
            assert kwargs["strict"] is True

        def save(self) -> None:
            pass

        def analysis2(self, path: str) -> tuple[str, list[int], list[int], list[int], str]:
            return path, [1, 2], [], [], ""

    monkeypatch.setattr(m, "Coverage", Tracer)
    qualification = m.qualify(work, verification_stop=m.time.monotonic() + 20)
    assert qualification["owned_statement_coverage"]["statement_percent"] == 100
    assert all(r["passed"] for r in qualification["checks"])

    value = dict(experiment_id=9326)
    monkeypatch.setattr(m, "build", lambda *_: value)
    monkeypatch.setattr(
        m, "publish_primary", lambda output, artifact, validator: dict(passed=artifact is value)
    )
    assert m.main(["--output", str(tmp_path / (m.NAME + ".json"))]) == 0


def test_parse_missing_failed_duplicate_nodes_and_gate_types(tmp_path: Path) -> None:
    """SCENARIO-REPORT-9326-V793-RECEIPT-AUTHENTICITY: absent evidence stays censored."""
    events = tmp_path / "events.jsonl"
    missing = m._parse_shard_events(events, ["a"])
    assert missing["missing_nodes"] == missing["censored_nodes"] == 1
    events.write_text(
        "\n".join(
            [
                "",
                json.dumps(dict(nodeid="a", when="start", outcome="pending")),
                json.dumps(dict(nodeid="a", when="setup", outcome="failed")),
                json.dumps(dict(nodeid="foreign", when="setup", outcome="passed")),
            ]
        )
    )
    result = m._parse_shard_events(events, ["a"])
    assert result["failed_nodes"] == 1
    assert result["error_nodes"] == 1
    assert result["foreign_nodes"] == ["foreign"]
    assert not m.check_gate(events, "ready", 1, True, "gate", "unit")["passed"]


def test_missing_coverage_cannot_prevent_terminal_accounting(tmp_path: Path) -> None:
    """SCENARIO-REPORT-9326-V793-RECEIPT-AUTHENTICITY: absent coverage gives zero credit."""
    m.tail_commands(tmp_path)
    qualification = m.qualify(dict(raw=str(tmp_path), tail_commands=[], shard_receipts=[]))
    assert qualification["owned_statement_coverage"]["statement_percent"] == 0
    assert qualification["owned_statement_coverage"]["missing_statements"] > 0


def test_missing_external_inputs_do_not_plan_dependent_shards(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """REQ-REPORT-9326-V793: authenticate before touching dependent manifests."""
    monkeypatch.setattr(
        m,
        "shard_commands",
        lambda *_: pytest.fail("dependent shards planned before authentication"),
    )
    work = m.prepare(tmp_path / "absent", tmp_path / "raw", "20261122")
    assert not work["shard_commands"]
    value = m.build(work, {})
    assert value["verdict_class"] == "blocked"
    assert any(r["observed"] == "missing_file" for r in value["gate_check_summary"])


def test_bad_git_blob_and_manifest_are_rejected(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """SCENARIO-REPORT-9326-V793-RECEIPT-AUTHENTICITY: reject mismatched authority bytes."""
    real_output = m.subprocess.check_output
    monkeypatch.setattr(
        m.subprocess,
        "check_output",
        lambda argv, **kwargs: b"wrong blob" if argv[1] == "show" else real_output(argv, **kwargs),
    )
    with pytest.raises(ValueError, match="git_baseline_pin"):
        m.ensure_historical_baselines(tmp_path)
    monkeypatch.undo()
    real_hash = m.sha256_file
    monkeypatch.setattr(
        m,
        "sha256_file",
        lambda p: "sha256:wrong" if p.name == "node_completion_rows.json" else real_hash(p),
    )
    with pytest.raises(ValueError, match="original_node_manifest_hash"):
        m.shard_commands(tmp_path)


def test_parent_heartbeat_has_no_duration_padding(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """REQ-REPORT-9326-V793: heartbeat reports work without delaying task completion."""

    class Event:
        def __init__(self) -> None:
            self.calls = 0

        def wait(self, timeout: float) -> bool:
            assert timeout == 60
            self.calls += 1
            return self.calls > 1

        def set(self) -> None:
            pass

    class Thread:
        def __init__(self, target: Any, daemon: bool) -> None:
            self.target = target

        def start(self) -> None:
            self.target()

        def join(self) -> None:
            pass

    monkeypatch.setattr(m.threading, "Event", Event)
    monkeypatch.setattr(m.threading, "Thread", Thread)
    assert m.main(["--date", "invalid"]) == 1
    assert "phase=parent_heartbeat" in capsys.readouterr().out


def test_authentication_distinguishes_missing_field_and_zero(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """REQ-REPORT-9326-V793: missing fields and observed zero remain different gate operands."""
    original = m.UPSTREAM_SPECS[0]
    path = tmp_path / original["relpath"]
    atomic_json(path, dict(contract_ready_score=0))
    spec = dict(original, sha256=sha256_file(path))
    monkeypatch.setattr(m, "UPSTREAM_SPECS", (spec,))
    result = m.authenticate(tmp_path, tmp_path / "raw")
    assert result["checks"][1]["observed"] == 0
    assert result["checks"][2]["observed"] == "missing_field"


def test_frozen_parameter_groups_require_every_variant(tmp_path: Path) -> None:
    """REQ-REPORT-9326-V793: preserve frozen groups and require all parameter variants."""
    path = tmp_path / "parameter_control.py"
    path.write_text(
        '@pytest.mark.parametrize("field", ["first", "second"])\ndef test_case(field):\n    pass\ndef test_plain():\n    pass\n'
    )
    group = str(path) + "::test_case"
    plain = str(path) + "::test_plain"
    assert m.expand_parameter_nodes([group, plain, group + "[first]"]) == [
        group + "[first]",
        group + "[second]",
        plain,
    ]
    events = tmp_path / "events.jsonl"
    events.write_text(
        "\n".join(
            json.dumps(dict(nodeid=group + "[first]", when=p, outcome="passed"))
            for p in ("setup", "call", "teardown")
        )
    )
    counts = m._parse_shard_events(events, m.expand_parameter_nodes([group]))
    assert counts["completed_nodes"] == 1
    assert counts["missing_nodes"] == counts["censored_nodes"] == 1


def test_parameter_ids_match_pytest_for_structured_values(tmp_path: Path) -> None:
    """REQ-REPORT-9326-V793: structured values use pytest's argument/index identifiers."""
    path = tmp_path / "structured_parameters.py"
    path.write_text(
        '@pytest.mark.parametrize(("mutation", "reason"), [({"ready": False}, "unsafe"), ({"id": 0}, "identity")])\ndef test_case(mutation, reason):\n    pass\n'
    )
    group = str(path) + "::test_case"
    nodes = [group + "[mutation0-unsafe]", group + "[mutation1-identity]", group]
    assert m.expand_parameter_nodes(nodes) == nodes[:2]


def test_publication_import_fix_preserves_original_count_control_pin() -> None:
    """REQ-REPORT-9326-V793: retain the publisher pin used by all seven original controls."""
    from carnot.reporting import count_validator_8567 as study

    m.ensure_historical_baselines()
    upstream, work, corpus = study.authenticate()
    original = next(
        r for r in upstream["code_config_hashes"] if r["path"].endswith("/primary_publication.py")
    )
    assert (
        original["sha256"]
        == "sha256:7fe8c6caa2725d68eeae612d2f4a17146b08afc29ff5a8003a4f1ad5f21d1310"
    )
    assert work["evidence"]["sources"]
    assert corpus == study.sealed.corpus()


def test_successor_contracts_have_separate_subprocess_budgets(tmp_path: Path) -> None:
    """REQ-REPORT-9326-V793: successor fixtures keep independent process lifetimes."""
    commands = m.shard_commands(tmp_path)
    for generation in (790, 791, 792):
        rows = [
            r
            for r in commands
            if any(f"test_v{generation}_contract_" in p for p in r["test_files"])
        ]
        assert len(rows) == 1
        assert len(rows[0]["test_files"]) == 1
