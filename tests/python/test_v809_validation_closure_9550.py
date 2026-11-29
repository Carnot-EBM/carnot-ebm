"""REQ-REPORT-9508-V809 tests for V809 four-item residual Exp9326 validation closure.

Spec refs:
  REQ-REPORT-9508-V809
  REQ-REPORT-9550-V809
  SCENARIO-REPORT-9508-V809
  SCENARIO-REPORT-9508-V809-CONTROLS
  SCENARIO-REPORT-9550-V809
  SCENARIO-REPORT-9550-V809-CONTROLS
"""

from __future__ import annotations

from copy import deepcopy
import importlib
import json
import os
from pathlib import Path
import resource
import runpy
import subprocess
import sys
from typing import Any

import pytest

import scripts.adversarial_verify as av
from carnot.reporting import (
    arc_mechanic_routing_9178,
    count_validator_8567,
    forward_qualification_9140,
    historical_contract_inputs,
    primary_publication,
    v780_capstone,
    v780_contract_evidence,
    v781_capstone,
    v781_contract_evidence,
    v782_contract_evidence,
    v783_contract,
    v788_corpus_prefilter,
    v789_forward_qualification,
    v809_validation_closure as m,
    validation_schedule_9139,
    validation_schedule_runner_9139,
)
from carnot.reporting.current_work_receipt import atomic_json, sha256_file

Json = dict[str, Any]


def _rss_mb() -> float:
    """Return current resident set size in MiB from /proc/self/statm."""
    pages = int(Path("/proc/self/statm").read_text(encoding="utf-8").split()[1])
    return (pages * os.sysconf("SC_PAGE_SIZE")) / (1024 * 1024)


def test_residual_defect_a_prefilter_streaming_and_memory_ceiling(tmp_path: Path) -> None:
    """SCENARIO-REPORT-9508-V809-CONTROLS: Defect A streaming upstream JSON and RSS ceiling."""
    exp9326 = json.loads(
        (m.ROOT / "results/experiment_9326_v793_validation_remediation.json").read_bytes()
    )
    row_a = next(
        r
        for r in exp9326["remediated_shard_rows"]["summary_rows"]
        if r["name"] == "exp9270_corpus_prefilter_parity"
    )
    # Negative control: Exp9326 failed exp9270_corpus_prefilter_parity on teardown memory leak
    assert row_a["passed"] is False
    assert row_a["failed"] == 1

    v788_corpus_prefilter._UPSTREAM_CACHE.clear()
    rss_before = _rss_mb()
    live = v788_corpus_prefilter.inspect(
        m.ROOT, tmp_path / "live_prefilter", authenticate_only=True
    )
    rss_delta = _rss_mb() - rss_before
    assert all(row["passed"] for row in live["gate_checks"])
    assert live["exp9181_timeout_diagnostics"]["direct_consumers_exit_code"] == -15
    assert rss_delta < 150.0, f"RSS grew by {rss_delta:.1f} MB during authenticate_only=True"

    # Also exercise _load_slim_json directly for backwards compatibility
    slim = v788_corpus_prefilter._load_slim_json(
        b'{"honest_verdict": "complete_null", "extra_ignored": [1, 2, 3]}',
        "sha256:unit_test_slim",
    )
    assert slim == {"honest_verdict": "complete_null"}
    assert v788_corpus_prefilter._load_slim_json(b"{}", "sha256:unit_test_slim") == {
        "honest_verdict": "complete_null"
    }


def test_residual_defect_b_successor_shards_bounded_pool_and_deadlines(tmp_path: Path) -> None:
    """SCENARIO-REPORT-9508-V809-CONTROLS: Defect B successor shards max_workers=2 and deadline=1800."""
    exp9326 = json.loads(
        (m.ROOT / "results/experiment_9326_v793_validation_remediation.json").read_bytes()
    )
    by_name = {r["name"]: r for r in exp9326["remediated_shard_rows"]["summary_rows"]}
    for sname in (
        "historical_successor_v790",
        "historical_successor_v791",
        "historical_successor_v792",
    ):
        assert by_name[sname]["passed"] is False
        assert by_name[sname]["failed"] == 0
        assert by_name[sname]["censored"] > 0
        assert by_name[sname]["exit_code"] == 2

    commands = m.shard_commands(tmp_path)
    cmd_by_name = {c["name"]: c for c in commands}
    for sname, expected_test in (
        ("historical_successor_v790", "tests/python/test_v790_contract_9283.py"),
        ("historical_successor_v791", "tests/python/test_v791_contract_9297.py"),
        ("historical_successor_v792", "tests/python/test_v792_contract_9311.py"),
        ("historical_successor_v793", "tests/python/test_v793_contract_9325.py"),
    ):
        assert sname in m.HEAVY_SUCCESSOR_SHARDS
        assert cmd_by_name[sname]["test_files"] == [expected_test]
        assert cmd_by_name[sname]["deadline_s"] == 1800
        assert cmd_by_name[sname]["max_workers"] == 2
        assert "COVERAGE_CORE=sysmon" in cmd_by_name[sname]["argv"]
    assert m.SUCCESSOR_MAX_WORKERS == 2
    assert m.SUCCESSOR_DEADLINE_S == 1800.0


def test_residual_defect_c_v784_clean_checkout_guard_and_scope(tmp_path: Path) -> None:
    """SCENARIO-REPORT-9508-V809-CONTROLS: Defect C clean checkout verification and v784 shard config."""
    exp9326 = json.loads(
        (m.ROOT / "results/experiment_9326_v793_validation_remediation.json").read_bytes()
    )
    row_c = next(
        r
        for r in exp9326["remediated_shard_rows"]["summary_rows"]
        if r["name"] == "shard_consumers_v784"
    )
    assert row_c["passed"] is False
    assert row_c["completed"] == 23
    assert row_c["failed"] == 1

    snap_before = m.tracked_source_snapshot(m.ROOT)
    snap_after = m.tracked_source_snapshot(m.ROOT)
    assert m.verify_clean_tracked_snapshot(snap_before, snap_after) == {
        "clean": True,
        "mutated_files": [],
    }
    mutated = dict(snap_after, **{"python/carnot/reporting/count_validator_8567.py": "sha256:bad"})
    check = m.verify_clean_tracked_snapshot(snap_before, mutated)
    assert check["clean"] is False
    assert check["mutated_files"] == ["python/carnot/reporting/count_validator_8567.py"]

    commands = m.shard_commands(tmp_path)
    v784_cmd = next(c for c in commands if c["name"] == "shard_consumers_v784")
    assert len(v784_cmd["expected_nodes"]) == 24
    assert "patch = subprocess" not in (tmp_path / "coverage_shards.ini").read_text(
        encoding="utf-8"
    )


def test_residual_defect_d_modified_statement_coverage_and_no_full_suite(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """SCENARIO-REPORT-9508-V809-CONTROLS: Defect D 21 uncovered statements and no full_python_suite."""
    exp9326 = json.loads(
        (m.ROOT / "results/experiment_9326_v793_validation_remediation.json").read_bytes()
    )
    mod_9326 = exp9326["validation_receipts"]["modified_statement_coverage"]
    assert mod_9326["missing_statements"] == 21
    assert mod_9326["statement_percent"] < 100.0

    # 1. Cover primary_publication.py line 19 (_REPO_ROOT not in sys.path -> sys.path.insert)
    repo_root_str = primary_publication._REPO_ROOT
    saved_path = list(sys.path)
    try:
        sys.path[:] = [p for p in sys.path if p != repo_root_str]
        importlib.reload(primary_publication)
        assert sys.path[0] == repo_root_str
    finally:
        sys.path[:] = saved_path

    # 2. Cover v789_forward_qualification.py lines 472, 474, 475, 483, 503
    cov_flags = v789_forward_qualification.write_shard_coverage_config(tmp_path, m.ROOT)
    assert any("arc_solver_kit.py" in f or "agentic" in f for f in cov_flags)
    scope_9271 = v789_forward_qualification.build_scope(
        m.ROOT,
        tmp_path / "scope_9271",
        {
            "original_node_ids": [],
            "v779_addition_ids": [],
            "affected_v780_v789_node_ids": [],
            "all_expected_node_ids": [],
        },
    )
    assert (tmp_path / "scope_9271" / "coverage_shards.ini").is_file()
    assert scope_9271["shards"]

    # 3. Cover historical_contract_inputs.py cached_v788_inspect cache save, _bounded_vo_hit,
    #    all generations (780-808), and post-run drift rejection (line 1511)
    from carnot.reporting import v789_contract_evidence as v789_e

    monkeypatch.setitem(historical_contract_inputs._LOADED_CACHES, "saved", False)
    monkeypatch.setattr(historical_contract_inputs, "_CACHE_FILE", tmp_path / "hci_cache_9550.pkl")
    cached_insp = historical_contract_inputs.cached_v788_inspect(
        v789_e.prior, tmp_path / "v788_hb_9550"
    )
    assert (tmp_path / "hci_cache_9550.pkl").is_file()
    assert historical_contract_inputs._LOADED_CACHES["saved"] is True
    assert cached_insp["checks"]

    big_vo = tmp_path / "big_vo_cache.pkl"
    big_vo.write_bytes(b"x" * 1_000_050)
    with monkeypatch.context() as patcher:
        patcher.setattr(historical_contract_inputs._reporting, "_VO_CACHE", {})
        patcher.setattr(historical_contract_inputs._reporting, "_VO_FILE", big_vo)
        assert historical_contract_inputs._bounded_vo_hit({"x": 1}) is None
        patcher.setattr(
            historical_contract_inputs._reporting, "_VO_FILE", tmp_path / "absent_vo.pkl"
        )
        patcher.setattr(
            historical_contract_inputs, "_original_vo_hit", lambda _: ("hit", b"1", "sha256:1")
        )
        assert historical_contract_inputs._bounded_vo_hit({"x": 1}) == ("hit", b"1", "sha256:1")

    big_yaml = b"key: " + (b"a" * 1_000_050) + b"\n"
    assert historical_contract_inputs._cached_safe_load(big_yaml)["key"].startswith("a")
    assert historical_contract_inputs._cached_safe_load(big_yaml)["key"].startswith("a")
    assert arc_mechanic_routing_9178.routing_rows(
        arc_mechanic_routing_9178.inspect(m.ROOT)["baseline_rows"][:2]
    )
    assert av.duration_floor_for_artifact(
        {
            "experiment": 7158,
            "honest_verdict": "complete: true_positive",
            "inference_substrate": "exact_source_fixture_construction",
            "inference_substrate_class": "cpu_exact_solver_or_simulator",
            "model_invoked": False,
            "duration_s": 0.42,
            "MODEL_SPECS": [],
        }
    ) == {
        "substrate": "exact_source_fixture_construction",
        "min_duration_s": av.DETERMINISTIC_VERIFIER_MIN_DURATION_S,
        "reason": "deterministic_verifier",
    }

    for gen in (
        780,
        781,
        789,
        790,
        791,
        792,
        793,
        805,
        806,
        807,
        808,
    ):
        historical_contract_inputs._ROOT_SOURCES.pop(
            (
                str(m.ROOT.resolve()),
                gen,
                "contract",
                str(historical_contract_inputs._COLD_TERMINAL),
            ),
            None,
        )
        iso = historical_contract_inputs.original_root(
            tmp_path / f"iso_v{gen}", gen, suite="contract"
        )
        assert (iso / "historical_inputs.json").is_file()

    polluted = tmp_path / "iso_v792"
    (polluted / "results/experiment_9311_v792_contract.json").write_text("{}\n", encoding="utf-8")
    with pytest.raises(ValueError, match="historical_input_drift"):
        historical_contract_inputs.original_root(polluted, 792, suite="contract")

    # 4. Also exercise modified lines in v782_contract_evidence, v783_contract,
    #    forward_qualification_9140, and validation_schedule_runner_9139
    insp_782 = v782_contract_evidence.inspect(
        historical_contract_inputs.original_root(tmp_path / "iso_v782_check", 782)
    )
    assert all(r["passed"] for r in insp_782["checks"])

    with monkeypatch.context() as patcher:
        seen_deadlines: list[float] = []
        patcher.setattr(
            v783_contract.legacy.lifecycle,
            "child",
            lambda name, *a, **kw: seen_deadlines.append(kw["deadline"]) or {},
        )

        def _fake_measure(*_: Any) -> Json:
            v783_contract.legacy.lifecycle.child("cold_replay", [], tmp_path, deadline=120)
            raise ValueError("unit_done")

        patcher.setattr(v783_contract, "measure", _fake_measure)
        assert v783_contract.main(["--date", "20261117"]) == 1
        assert seen_deadlines and seen_deadlines[0] >= 300

    auth_9140 = forward_qualification_9140.authenticate(m.ROOT, tmp_path / "raw_9140")
    assert auth_9140["checks"][-1]["check"] == "complete_schedule_projection"
    with pytest.raises(ValueError, match="reference_drift"):
        forward_qualification_9140.replay(
            m.ROOT / "results/experiment_9140_v779_forward_qualification.json"
        )
    assert validation_schedule_runner_9139.replay(
        m.ROOT / "results/experiment_9139_v779_validation_schedule.json"
    )["replay_passed"]

    with monkeypatch.context() as patcher:

        class _DummyCov:
            def __init__(self, **_: Any) -> None:
                pass

            def start(self) -> None:
                pass

            def stop(self) -> None:
                pass

            def save(self) -> None:
                pass

        patcher.setattr(validation_schedule_runner_9139, "Coverage", _DummyCov)
        patcher.setattr(
            validation_schedule_runner_9139.s,
            "authenticate",
            lambda *_: {"checks": [], "references": [], "resources": []},
        )
        patcher.setattr(validation_schedule_runner_9139, "commands", lambda *_: [])
        patcher.setattr(validation_schedule_runner_9139, "measure", lambda *_: None)
        patcher.setattr(
            validation_schedule_runner_9139.s.prior,
            "run_check",
            lambda *_: {"passed": True, "exit_code": 0, "duration_s": 0.01},
        )
        patcher.setattr(validation_schedule_runner_9139, "verification", lambda *_: None)
        patcher.setattr(
            validation_schedule_runner_9139,
            "build",
            lambda *_: {
                "honest_verdict": "complete_null",
                "reproducibility_checksum": "sha256:0",
                "schedule_ready_score": 0,
            },
        )
        patcher.setattr(
            validation_schedule_runner_9139,
            "publish_primary",
            lambda out, val, validator: atomic_json(out, val),
        )
        out_9139 = tmp_path / "out_9139.json"
        assert validation_schedule_runner_9139.main(["--output", str(out_9139)]) == 0

    # 5. Verify full_python_suite is excluded from tail_commands and shard_commands
    tails = m.tail_commands(tmp_path)
    tail_names = [t["name"] for t in tails]
    assert "full_python_suite" not in tail_names
    assert tail_names == [
        "owned_tests",
        "outside_checkout_private_cli",
        "ruff_check",
        "ruff_format",
        "strict_mypy",
        "spec_coverage",
    ] + [f"serial_no_trace_victris_{Path(rel).stem}" for rel in m.SERIAL_NO_TRACE_VICTRIS_FILES]
    assert all(
        str(m.ROOT / p) in (tmp_path / "coverage_owned.ini").read_text(encoding="utf-8")
        for p in (*m.OWNED, *m.MODIFIED_TARGETS)
    )


def test_v809_disjoint_reporting_and_serial_victris_inventory(tmp_path: Path) -> None:
    """REQ-REPORT-9508-V809: V805-V807 reporting files and 9 serial no-trace Victris files."""
    inv = m.disjoint_shard_inventory()
    assert inv["disjoint"] is True
    assert inv["zero_victris_in_reporting"] is True
    required_v805_v807 = {
        "tests/python/test_v805_contract_9493.py",
        "tests/python/test_v805_capstone_9506.py",
        "tests/python/test_v806_contract_9507.py",
        "tests/python/test_v806_capstone_9520.py",
        "tests/python/test_v807_contract_9521.py",
        "tests/python/test_v807_capstone_9534.py",
    }
    assert required_v805_v807 <= set(inv["reporting_files"])
    expected_victris = [
        "tests/python/test_victris_energy_bot_9258.py",
        "tests/python/test_victris_epo_trainer_9272.py",
        "tests/python/test_victris_ensemble_selfplay_9286.py",
        "tests/python/test_victris_conformal_belief_9300.py",
        "tests/python/test_victris_td_calibration_9314.py",
        "tests/python/test_victris_cfr_opponent_search_9496.py",
        "tests/python/test_victris_consistent_exploitation_9510.py",
        "tests/python/test_victris_depth_limited_counter_9524.py",
        "tests/python/test_victris_imperfect_recall_rm_9538.py",
    ]
    assert inv["serial_no_trace_victris_files"] == expected_victris
    assert set(inv["reporting_files"]).isdisjoint(inv["serial_no_trace_victris_files"])
    serial = [r for r in m.tail_commands(tmp_path) if r["name"].startswith("serial_no_trace_")]
    assert len(serial) == 9
    for command, rel in zip(serial, expected_victris, strict=True):
        assert command["argv"][-1] == str(m.ROOT / rel)
        assert "--no-cov" in command["argv"]
        assert "--unset=COVERAGE_PROCESS_START" in command["argv"]
        assert command["deadline_s"] == 1800


def test_serial_validation_honors_suite_deadline(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """REQ-REPORT-9508-V809: serial suites retain their deadline within the shared stop."""
    deadlines: list[float] = []

    def child(name: str, argv: list[str], logs: Path, **kwargs: Any) -> Json:
        deadlines.append(kwargs["deadline"])
        return dict(name=name, passed=True)

    monkeypatch.setattr(m, "child", child)
    m.tail_commands(tmp_path)
    work = dict(
        raw=str(tmp_path),
        tail_commands=[dict(name="serial_no_trace_control", argv=[], deadline_s=1800)],
    )
    m.qualify(work, verification_stop=m.time.monotonic() + 1200)
    assert len(deadlines) == 1
    assert 1100 < deadlines[0] <= 1200


def fixture_validation(work: Json) -> Json:
    """Build deterministic passing validation metadata for fast unit tests."""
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
            total_nodes=len(s["expected_nodes"]),
            completed_nodes=len(s["expected_nodes"]),
            failed_nodes=0,
            error_nodes=0,
            missing_nodes=0,
            censored_nodes=0,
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
            path.write_text("unit fixture; never current subprocess evidence\n", encoding="utf-8")
            receipt[stream + "_path"] = str(path)
            receipt[stream + "_sha256"] = sha256_file(path)
    for receipt in shards:
        for key, path_key in (
            ("event_reference", "event_log"),
            ("coverage_reference", "coverage_file"),
        ):
            path = Path(receipt[path_key])
            path.write_text("unit fixture; never current subprocess evidence\n", encoding="utf-8")
            receipt[key] = dict(path=str(path), sha256=sha256_file(path))
    return dict(
        checks=[*shards, *tails],
        shard_receipts=shards,
        tail_receipts=tails,
        modified_statement_coverage=dict(
            files=[
                dict(path=p, statements=[1], missing=[], excluded=[], older_missing=[])
                for p in m.MODIFIED_TARGETS
            ],
            statement_percent=100.0,
            missing_statements=0,
            excluded_statements=0,
        ),
        owned_statement_coverage=dict(
            files=[dict(path=p, statements=[1], missing=[], excluded=[]) for p in m.OWNED],
            statement_percent=100.0,
            missing_statements=0,
            excluded_statements=0,
        ),
    )


def test_reproduce_four_residual_defects_and_compact_lifecycle(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """SCENARIO-REPORT-9508-V809: Full 4-residual defect verification, compact build, replay, and tamper."""
    raw = tmp_path / "raw9550"
    work = m.prepare(m.ROOT, raw, "20261129", execute_shards=False)
    assert all(c["passed"] for c in work["checks"]), [c for c in work["checks"] if not c["passed"]]
    assert len(work["defect_remediation_rows"]) == 4
    assert all(
        r["remediated_passed"] and r["negative_control_observed"]
        for r in work["defect_remediation_rows"]
    )
    assert len(work["shard_commands"]) == 18

    validation = fixture_validation(work)
    atomic_json(raw / "validation.json", validation)
    value = m.build(work, validation)
    assert value["honest_verdict"] == "complete_null_v809_validation_closure"
    assert value["verdict_class"] == "null"
    assert value["shard_remediation_ready_score"] == 1
    assert value["required_checks_passed"] is True
    assert value["sample_size_budget"]["intended"] == 4 + len(m.REMEDIATED_SHARD_SPECS)
    assert value["sample_size_budget"]["completed"] == value["sample_size_budget"]["intended"]

    candidate = tmp_path / "experiment_9550_v809_validation_closure.json"
    atomic_json(candidate, value)
    assert candidate.stat().st_size < m.MAX_PRIMARY_BYTES
    assert m.replay(candidate) == {"passed": True, "replay_passed": True}
    assert m.main(["--date", "20261129", "--cold-replay", str(candidate)]) == 0

    terminal_calls: list[tuple[str, list[str]]] = []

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

    for field, bad in [
        ("shard_remediation_ready_score", 0),
        ("honest_verdict", "complete_disqualified_v809_validation_closure"),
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

    tampered_sc = deepcopy(value)
    tampered_sc["remediated_shard_rows"]["sidecar_reference"]["sha256"] = "sha256:" + "f" * 64
    tampered_sc["reproducibility_checksum"] = m.checksum(tampered_sc)
    sc_path = tmp_path / "tampered_sidecar.json"
    atomic_json(sc_path, tampered_sc)
    with pytest.raises(ValueError, match="operand_hash"):
        m.replay(sc_path)


def test_missing_upstream_blocks_and_private_cli_outside_checkout(tmp_path: Path) -> None:
    """SCENARIO-REPORT-9508-V809-CONTROLS: Missing upstream blocks and private CLI outside cwd."""
    empty_root = tmp_path / "empty_root"
    empty_root.mkdir()
    raw = tmp_path / "blocked_raw"
    work = m.prepare(empty_root, raw, "20261129", execute_shards=False)
    assert not all(c["passed"] for c in work["checks"])
    blocked = m.build(work, {})
    assert blocked["verdict_class"] == "blocked"
    assert blocked["honest_verdict"] == "complete_blocked_v809_validation_closure"
    assert blocked["shard_remediation_ready_score"] == 0
    assert blocked["inference_substrate_class"] == "blocked_no_run"
    assert all(r["status"] == "censored" for r in blocked["rows"])

    raw_ok = tmp_path / "disq_raw"
    work_ok = m.prepare(m.ROOT, raw_ok, "20261129", execute_shards=False)
    bad_val = fixture_validation(work_ok)
    bad_val["checks"][0]["passed"] = False
    disq = m.build(work_ok, bad_val)
    assert disq["verdict_class"] == "disqualified"
    assert disq["shard_remediation_ready_score"] == 0

    assert m.main(["--date", "19990101"]) == 1
    assert m.main(["--checks-only", "--output", str(m.ROOT / "results" / "forbidden.json")]) == 1

    # Cover scripts/experiments/experiment_9550_v809_validation_closure.py in-process as well
    cli_path = m.ROOT / m.CLI
    ns = runpy.run_path(str(cli_path), run_name="preflight")
    assert ns["MODEL_SPECS"] == []
    saved_argv = list(sys.argv)
    try:
        sys.argv = [str(cli_path), "--date", "19990101"]
        with pytest.raises(SystemExit) as exc_info:
            runpy.run_path(str(cli_path), run_name="__main__")
        assert exc_info.value.code == 1
    finally:
        sys.argv = saved_argv

    out_file = tmp_path / "private_out" / "experiment_9550_v809_validation_closure.json"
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
            "20261129",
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
            "20261129",
            "--cold-replay",
            str(out_file),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert replay_res.returncode == 0, replay_res.stdout + "\n" + replay_res.stderr


def test_baseline_tamper_and_shard_rosters_and_parameter_expansion(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """SCENARIO-REPORT-9508-V809-CONTROLS: baseline tamper, frozen rosters, parameter expansion."""
    spec = m.HISTORICAL_BASELINE_SPECS[0]
    target = tmp_path / spec["baseline_relpath"]
    target.parent.mkdir(parents=True)
    target.write_bytes(b"altered historical bytes")
    pins = m.ensure_historical_baselines(tmp_path)
    assert pins[0]["matched"] is False
    assert target.read_bytes() == b"altered historical bytes"

    upstream = json.loads((m.ROOT / m.UPSTREAM_SPECS[3]["relpath"]).read_bytes())
    previous = {
        r["name"]: r for r in upstream["validation_receipts"]["commands"] if not r["passed"]
    }
    commands = m.shard_commands(tmp_path)
    assert len(commands) == 18
    assert set(previous) <= {r["name"] for r in commands}
    e2e = next(r for r in commands if r["name"] == "e2e018_021")
    assert len(e2e["frozen_nodes"]) == 19
    assert len(e2e["expected_nodes"]) == 25

    path = tmp_path / "parameter_control.py"
    path.write_text(
        '@pytest.mark.parametrize("field", ["first", "second"])\ndef test_case(field):\n    pass\ndef test_plain():\n    pass\n',
        encoding="utf-8",
    )
    group = str(path) + "::test_case"
    plain = str(path) + "::test_plain"
    assert m.expand_parameter_nodes([group, plain, group + "[first]"]) == [
        group + "[first]",
        group + "[second]",
        plain,
    ]
    struct_path = tmp_path / "structured_parameters.py"
    struct_path.write_text(
        '@pytest.mark.parametrize(("mutation", "reason"), [({"ready": False}, "unsafe"), ({"id": 0}, "identity")])\ndef test_case(mutation, reason):\n    pass\n',
        encoding="utf-8",
    )
    sgroup = str(struct_path) + "::test_case"
    snodes = [sgroup + "[mutation0-unsafe]", sgroup + "[mutation1-identity]", sgroup]
    assert m.expand_parameter_nodes(snodes) == snodes[:2]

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
        ),
        encoding="utf-8",
    )
    result = m._parse_shard_events(events, ["a"])
    assert result["failed_nodes"] == 1
    assert result["error_nodes"] == 1
    assert result["foreign_nodes"] == ["foreign"]
    assert not m.check_gate(events, "ready", 1, True, "gate", "unit")["passed"]


def test_modified_coverage_requires_each_added_statement(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """REQ-REPORT-9508-V809: a modified statement cannot hide behind the owned average."""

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


def test_execution_qualification_and_normal_main(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """SCENARIO-REPORT-9508-V809: propagate real phase outcomes across general and successor pools."""
    raw = tmp_path / "execution"
    raw.mkdir()
    spec_gen = dict(
        name="unit_control",
        argv=["fixture"],
        test_files=["control.py"],
        defect_bucket="unit_control",
        coverage_file=str(raw / ".coverage.control"),
        event_log=str(raw / "events.jsonl"),
        expected_nodes=["control.py::test_control"],
        deadline_s=1800,
        max_workers=4,
    )
    spec_succ = dict(
        name="historical_successor_v793",
        argv=["fixture_succ"],
        test_files=["tests/python/test_v793_contract_9325.py"],
        defect_bucket="defect_b_successor_shard_contention_timeout",
        coverage_file=str(raw / ".coverage.succ"),
        event_log=str(raw / "events_succ.jsonl"),
        expected_nodes=["tests/python/test_v793_contract_9325.py::test_cli_declares_no_model_work"],
        deadline_s=1800,
        max_workers=2,
    )
    monkeypatch.setattr(
        m,
        "authenticate",
        lambda *_: dict(
            checks=[dict(passed=True)], references=[], resources=[], historical_baseline_pins=[]
        ),
    )
    monkeypatch.setattr(m, "reproduce_and_verify_four_residuals", lambda *_: [])
    monkeypatch.setattr(m, "shard_commands", lambda *_: [spec_gen, spec_succ])
    monkeypatch.setattr(m, "tail_commands", lambda *_: [dict(name="owned_tests", argv=["fixture"])])

    def run_child(name: str, argv: list[str], logs: Path, **kwargs: Any) -> Json:
        target = spec_succ if name == "historical_successor_v793" else spec_gen
        Path(target["event_log"]).write_text(
            "\n".join(
                json.dumps(dict(nodeid=target["expected_nodes"][0], when=p, outcome="passed"))
                for p in ("setup", "call", "teardown")
            ),
            encoding="utf-8",
        )
        Path(target["coverage_file"]).write_bytes(b"fixture coverage")
        assert 0 < kwargs["deadline"] <= 1800
        return dict(name=name, passed=True, normal_exit=True, timed_out=False, exit_code=0)

    monkeypatch.setattr(m, "child", run_child)
    work = m.prepare(m.ROOT, raw, "20261129", measurement_stop=m.time.monotonic() + 20)
    assert len(work["shard_receipts"]) == 2
    assert all(r["passed"] for r in work["shard_receipts"])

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
    assert qualification["owned_statement_coverage"]["statement_percent"] == 100.0
    assert all(r["passed"] for r in qualification["checks"])

    value = dict(experiment_id=9550)
    monkeypatch.setattr(m, "build", lambda *_: value)
    monkeypatch.setattr(
        m, "publish_primary", lambda output, artifact, validator: dict(passed=artifact is value)
    )
    assert m.main(["--output", str(tmp_path / (m.NAME + ".json"))]) == 0


def test_missing_coverage_bad_git_blob_heartbeat_and_count_pin(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """SCENARIO-REPORT-9508-V809-CONTROLS: absent coverage, bad git blob, heartbeat, and 8567 pin."""
    m.tail_commands(tmp_path)
    qualification = m.qualify(dict(raw=str(tmp_path), tail_commands=[], shard_receipts=[]))
    assert qualification["owned_statement_coverage"]["statement_percent"] == 0.0
    assert qualification["owned_statement_coverage"]["missing_statements"] > 0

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
    monkeypatch.undo()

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
    monkeypatch.undo()

    m.ensure_historical_baselines()
    upstream, work_8567, corpus = count_validator_8567.authenticate()
    original = next(
        r for r in upstream["code_config_hashes"] if r["path"].endswith("/primary_publication.py")
    )
    assert (
        original["sha256"]
        == "sha256:7fe8c6caa2725d68eeae612d2f4a17146b08afc29ff5a8003a4f1ad5f21d1310"
    )
    assert work_8567["evidence"]["sources"]
    assert corpus == count_validator_8567.sealed.corpus()
