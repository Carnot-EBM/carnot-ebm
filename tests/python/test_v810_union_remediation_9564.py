"""REQ-REPORT-9564-V810 tests for V810 four-defect Exp9551 forward-union remediation.

Spec refs:
  REQ-REPORT-9564-V810
  SCENARIO-REPORT-9564-V810
  SCENARIO-REPORT-9564-V810-CONTROLS
"""

from __future__ import annotations

from copy import deepcopy
import json
import inspect
import os
from pathlib import Path
import runpy
import subprocess
import sys
import time
from typing import Any

import pytest

from carnot.reporting import (
    v788_corpus_prefilter as prefilter,
    v810_union_remediation as m,
)
from carnot.reporting.current_work_receipt import atomic_json, sha256_file

Json = dict[str, Any]


def test_shared_scheduler_executes_lpt_then_serial() -> None:
    """REQ-REPORT-9564-V810: drain the eight-worker pool before serial Victris work."""
    import threading

    completed: list[str] = []
    barrier = threading.Barrier(8, timeout=10)
    specs = [dict(name=f"parallel_{i}", execution_pool="unified_parallel") for i in range(8)]
    specs += [dict(name=f"victris_{i}", execution_pool="serial_victris") for i in range(10)]

    def run_one(spec: Json) -> Json:
        if spec["execution_pool"] == "unified_parallel":
            barrier.wait()
        else:
            assert len(completed) == 8 + int(spec["name"].split("_")[-1])
        completed.append(spec["name"])
        return dict(name=spec["name"], passed=True)

    receipts = m.execute_union_shards(specs, run_one)
    assert [row["name"] for row in receipts] == [spec["name"] for spec in specs]
    assert completed[8:] == [f"victris_{i}" for i in range(10)]


def test_cli_full_statement_coverage_preflight(tmp_path: Path) -> None:
    """REQ-REPORT-9564-V810 / SCENARIO-REPORT-9564-V810-CONTROLS: fast (<15s) CLI coverage preflight."""
    started = time.monotonic()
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

    rc = tmp_path / "cli_coverage.ini"
    rc.write_text(
        "[run]\nbranch = False\nparallel = True\ninclude =\n    "
        + str(cli_path)
        + "\n[report]\nexclude_lines =\nomit =\n",
        encoding="utf-8",
    )
    cov_file = tmp_path / ".coverage.cli_preflight"
    env = dict(
        os.environ,
        PYTHONUNBUFFERED="1",
        COVERAGE_FILE=str(cov_file),
        COVERAGE_RCFILE=str(rc),
    )
    env.pop("PYTHONPATH", None)
    res = subprocess.run(
        [
            "env",
            "--unset=PYTHONPATH",
            sys.executable,
            "-m",
            "coverage",
            "run",
            f"--rcfile={rc}",
            str(cli_path),
            "--date",
            "19990101",
        ],
        cwd=tmp_path,
        env=env,
        capture_output=True,
        text=True,
        timeout=15,
        check=False,
    )
    assert res.returncode == 1
    assert time.monotonic() - started < 15.0


def test_defect_1_non_owning_no_cov_and_clean_rcfile_env(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """SCENARIO-REPORT-9564-V810-CONTROLS: Defect 1 non-owning --no-cov and unset COVERAGE_RCFILE."""
    exp9551 = json.loads(
        (m.ROOT / "results/experiment_9551_v809_forward_qualification.json").read_bytes()
    )
    cmds_9551 = {c["name"]: c for c in exp9551["validation_receipts"]["commands"]}
    # Negative control: Exp9551 passed --cov to non-owning historical_module_2 and v788_capstone
    assert "--cov" in cmds_9551["historical_module_2"]["argv"]
    assert cmds_9551["historical_module_2"]["passed"] is False
    assert "--cov" in cmds_9551["shard_consumers_v788_capstone_and_prefilter"]["argv"]
    assert cmds_9551["shard_consumers_v788_capstone_and_prefilter"]["passed"] is False

    manifest = {
        "original_node_ids": [
            "tests/python/test_adversarial_verify_arc_no_llm_floor_2026_07_30.py::test_a_zero_duration_is_also_caught",
            "tests/python/test_primary_publication_7928.py::test_atomic_primary_publication",
        ],
        "v779_addition_ids": [],
        "affected_v780_v809_node_ids": [
            "tests/python/test_v781_capstone_9179.py::test_private_real_cli",
            "tests/python/test_v788_capstone_9268.py::test_private_real_cli",
        ],
        "all_expected_node_ids": [
            "tests/python/test_adversarial_verify_arc_no_llm_floor_2026_07_30.py::test_a_zero_duration_is_also_caught",
            "tests/python/test_primary_publication_7928.py::test_atomic_primary_publication",
            "tests/python/test_v781_capstone_9179.py::test_private_real_cli",
            "tests/python/test_v788_capstone_9268.py::test_private_real_cli",
        ],
    }
    scope = m.build_remediated_union_scope(m.ROOT, tmp_path / "union_scope", manifest)
    shards_by_name = {s["name"]: s for s in scope["shards"]}
    owned_cmd = shards_by_name["owned_tests"]["cmd"]
    assert "--cov" in owned_cmd
    for sname, shard in shards_by_name.items():
        if sname == "owned_tests":
            continue
        cmd = shard["cmd"]
        assert "--no-cov" in cmd, f"Non-owning shard {sname} must pass --no-cov"
        assert "--cov" not in cmd, f"Non-owning shard {sname} must not pass --cov"
        assert "--unset=COVERAGE_RCFILE" in cmd
        assert "--unset=COVERAGE_FILE" in cmd
        assert "--unset=COVERAGE_CORE" in cmd
        assert "--unset=COVERAGE_PROCESS_START" in cmd
    for key in ("COVERAGE_RCFILE", "COVERAGE_FILE", "COVERAGE_CORE", "COVERAGE_PROCESS_START"):
        monkeypatch.setenv(key, "deliberate_negative_control")
    cmd = shards_by_name["shard_target_corpus"]["cmd"]
    prefix = cmd[: cmd.index(sys.executable)]
    probe = subprocess.run(
        [
            *prefix,
            sys.executable,
            "-c",
            "import os; assert not any(k in os.environ for k in ('COVERAGE_RCFILE','COVERAGE_FILE','COVERAGE_CORE','COVERAGE_PROCESS_START'))",
        ],
        capture_output=True,
        text=True,
        check=False,
        timeout=10,
    )
    assert probe.returncode == 0, probe.stderr


def test_defect_2_unified_eight_worker_lpt_pool_and_serial_victris(tmp_path: Path) -> None:
    """SCENARIO-REPORT-9564-V810-CONTROLS: Defect 2 unified 8-worker LPT pool and serial Victris after drain."""
    exp9551 = json.loads(
        (m.ROOT / "results/experiment_9551_v809_forward_qualification.json").read_bytes()
    )
    cmds_9551 = {c["name"]: c for c in exp9551["validation_receipts"]["commands"]}
    starved = [
        "historical_module_1",
        "historical_module_3",
        "historical_module_6",
        "historical_module_8",
        "historical_module_10",
        "historical_module_12",
        "shard_victris_serial",
    ]
    for sname in starved:
        assert cmds_9551[sname]["passed"] is False
        assert cmds_9551[sname]["duration_s"] < 1.0

    assert m.UNIFIED_MAX_WORKERS == 8
    assert len(m.SERIAL_NO_TRACE_VICTRIS_FILES) == 10
    assert m.UNIFIED_LPT_ORDER[0] == "shard_target_corpus"
    assert "owned_tests" in m.UNIFIED_LPT_ORDER[:3]

    manifest = {
        "original_node_ids": [],
        "v779_addition_ids": [],
        "affected_v780_v809_node_ids": [],
        "all_expected_node_ids": [],
    }
    scope = m.build_remediated_union_scope(m.ROOT, tmp_path / "lpt_scope", manifest)
    parallel_shards = [s for s in scope["shards"] if s["execution_pool"] == "unified_parallel"]
    victris_shards = [s for s in scope["shards"] if s["execution_pool"] == "serial_victris"]
    assert parallel_shards
    assert len(victris_shards) == 10
    for s in parallel_shards:
        assert s["max_workers"] == 8
        assert not any("victris" in tf.split("::", 1)[0].lower() for tf in s["test_files"])
    for s in victris_shards:
        assert s["max_workers"] == 1
        assert "--no-cov" in s["cmd"]


def test_defect_3_heavy_contract_disjoint_node_partitions(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """SCENARIO-REPORT-9564-V810-CONTROLS: Defect 3 balanced disjoint _a/_b splits for v793, v808, v809, v810."""
    exp9551 = json.loads(
        (m.ROOT / "results/experiment_9551_v809_forward_qualification.json").read_bytes()
    )
    cmds_9551 = {c["name"]: c for c in exp9551["validation_receipts"]["commands"]}
    for sname in ("historical_successor_v793", "shard_consumers_v809_contract"):
        assert cmds_9551[sname]["passed"] is False
        assert cmds_9551[sname]["timed_out"] is True
        assert cmds_9551[sname]["duration_s"] >= 1800.0

    report = m.verify_heavy_contract_partitions()
    assert report["all_disjoint_and_complete"] is True
    assert report["v793"]["fn_count_a"] == 10
    assert report["v793"]["fn_count_b"] == 10
    assert report["v793"]["fn_union_count"] == 20
    assert report["v793"]["expanded_union_count"] == 30
    assert report["v808"]["fn_count_a"] == 15
    assert report["v808"]["fn_count_b"] == 15
    assert report["v809"]["fn_count_a"] == 16
    assert report["v809"]["fn_count_b"] == 17
    assert report["v810"]["fn_count_a"] == 17
    assert report["v810"]["fn_count_b"] == 17

    for attr_a, attr_b, verify_fn, err_match in (
        (
            "V793_CONTRACT_A_NODES",
            "V793_CONTRACT_B_NODES",
            m.verify_v793_contract_partition,
            "v793_contract_shard_partition_drift",
        ),
        (
            "V808_CONTRACT_A_NODES",
            "V808_CONTRACT_B_NODES",
            m.verify_v808_contract_partition,
            "v808_contract_shard_partition_drift",
        ),
        (
            "V809_CONTRACT_A_NODES",
            "V809_CONTRACT_B_NODES",
            m.verify_v809_contract_partition,
            "v809_contract_shard_partition_drift",
        ),
        (
            "V810_CONTRACT_A_NODES",
            "V810_CONTRACT_B_NODES",
            m.verify_v810_contract_partition,
            "v810_contract_shard_partition_drift",
        ),
    ):
        orig_a = list(getattr(m, attr_a))
        orig_b = list(getattr(m, attr_b))
        with monkeypatch.context() as patcher:
            patcher.setattr(m, attr_a, orig_a[:-1])
            with pytest.raises(ValueError, match=err_match):
                verify_fn()
        with monkeypatch.context() as patcher:
            patcher.setattr(m, attr_b, [*orig_b, orig_a[0]])
            with pytest.raises(ValueError, match=err_match):
                verify_fn()


def test_defect_4_lossless_scan_corpus_speedup_and_parity(tmp_path: Path) -> None:
    """SCENARIO-REPORT-9564-V810-CONTROLS: Defect 4 lossless scan_corpus scandir + optional sha256 parity."""
    exp9551 = json.loads(
        (m.ROOT / "results/experiment_9551_v809_forward_qualification.json").read_bytes()
    )
    cmds_9551 = {c["name"]: c for c in exp9551["validation_receipts"]["commands"]}
    assert cmds_9551["shard_target_corpus"]["passed"] is False
    assert cmds_9551["shard_target_corpus"]["timed_out"] is True
    assert cmds_9551["shard_target_corpus"]["duration_s"] >= 1800.0

    av = prefilter.load_av()
    sentinels = prefilter.derive_sentinels(av)["sentinels"]
    results_dir = tmp_path / "results"
    nested = results_dir / "raw" / "sub"
    nested.mkdir(parents=True)
    pos_payload = json.dumps(
        {"inference_substrate": av.ARC_LIVE_AGENT_NO_LLM_SUBSTRATE, "duration_s": 0.05}
    ).encode("utf-8")
    off_payload = json.dumps(
        {"inference_substrate": av.ARC_LIVE_AGENT_ENV_INTERACTION_SUBSTRATE, "duration_s": 0.001}
    ).encode("utf-8")
    neg_payload = json.dumps(
        {"pad": "n" * 512, "inference_substrate": "no_model_load", "duration_s": 0.2}
    ).encode("utf-8")

    (results_dir / "pos.json").write_bytes(pos_payload)
    (results_dir / "off.json").write_bytes(off_payload)
    (nested / "neg.json").write_bytes(neg_payload)
    (nested / "sym_neg.json").symlink_to(nested / "neg.json")

    s_true = prefilter.stream_prefilter_path(
        results_dir / "pos.json", sentinels, compute_sha256=True
    )
    s_false = prefilter.stream_prefilter_path(
        results_dir / "pos.json", sentinels, compute_sha256=False
    )
    assert s_true["bytes_read"] == s_false["bytes_read"] == len(pos_payload)
    assert s_true["should_decode"] == s_false["should_decode"] is True
    assert s_true["matched_sentinel"] == s_false["matched_sentinel"]
    assert s_true["sha256"] == prefilter.digest_bytes(pos_payload)

    scan_with_hash = prefilter.scan_corpus(results_dir, av, compute_sha256=True)
    scan_fast = prefilter.scan_corpus(results_dir, av, compute_sha256=False)
    for key in (
        "total_files",
        "visited_files",
        "unfinished_files",
        "changed_files",
        "candidate_bytes_stable",
        "total_size_bytes",
        "total_bytes_read",
        "population_sha256",
        "decoded_count",
        "safely_negative_eof_count",
        "malformed_count",
        "nondict_count",
        "checked",
        "offenders",
        "parity_discrepancies",
        "semantic_parity_exact",
    ):
        assert scan_with_hash[key] == scan_fast[key], f"Mismatch on {key}"
    assert scan_fast["total_files"] == 4
    assert scan_fast["checked"] == 2
    assert scan_fast["offenders"] == [("off.json", 0.001)]
    assert scan_fast["semantic_parity_exact"] is True

    assert prefilter._enumerate_json_files(tmp_path / "nonexistent") == {}
    (nested / "malformed.json").write_bytes(b'{"a":"\\u005f",\xff\xfe}')
    (nested / "nondict.json").write_text(
        json.dumps([{"inference_substrate": av.ARC_LIVE_AGENT_NO_LLM_SUBSTRATE}]),
        encoding="utf-8",
    )
    for idx in range(32):
        (results_dir / f"extra_{idx:02d}.json").write_bytes(neg_payload)
    (results_dir / "sym_extra_00.json").symlink_to(results_dir / "extra_00.json")
    pool_scan = prefilter.scan_corpus(results_dir, av, progress_every=10)
    assert pool_scan["total_files"] >= 37
    assert pool_scan["checked"] == 2
    assert pool_scan["offenders"] == [("off.json", 0.001)]
    assert pool_scan["malformed_count"] == 1
    assert pool_scan["nondict_count"] == 1
    assert pool_scan["semantic_parity_exact"] is True
    assert inspect.signature(prefilter.scan_corpus).parameters["compute_sha256"].default is True
    assert all(row["sha256"] for row in pool_scan["manifest_rows"])
    audit = prefilter.scan_corpus(
        results_dir, av, compute_sha256=False, scan_output=tmp_path / "audit.json"
    )
    assert all(row["sha256"] for row in audit["manifest_rows"])
    with pytest.raises(TimeoutError, match="scan_deadline"):
        prefilter._ACTIVE_STOP_MONOTONIC = 0.0
        prefilter._eval_batch([results_dir / "pos.json"])
    prefilter._ACTIVE_STOP_MONOTONIC = float("inf")
    prefilter._UPSTREAM_CACHE.clear()
    live_pref = prefilter.inspect(m.ROOT, tmp_path / "pref_auth", authenticate_only=True)
    assert all(row["passed"] for row in live_pref["gate_checks"])


def fixture_validation(work: Json) -> Json:
    """Build deterministic passing validation metadata for fast unit tests."""
    shards = [
        dict(
            name=s["name"],
            defect_bucket=s["defect_bucket"],
            test_files=s["test_files"],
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
        receipt["budget_passed"] = True
        path = Path(receipt["event_log"])
        path.write_text("unit fixture; never current subprocess evidence\n", encoding="utf-8")
        receipt["event_reference"] = dict(path=str(path), sha256=sha256_file(path))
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


def test_shard_budget_controls() -> None:
    """REQ-REPORT-9564-V810: a green subprocess cannot bypass measured time bounds."""
    assert m.shard_budget_passed("shard_target_corpus", 500, [])
    assert not m.shard_budget_passed("shard_target_corpus", 1200, [])
    assert m.shard_budget_passed("historical_successor_v793_a", 600, [])
    assert not m.shard_budget_passed("shard_consumers_v809_contract_b", 900, [])
    cli = dict(nodeid="file::test_private_real_cli", when="call", duration=60)
    assert m.shard_budget_passed("historical_module_2", 250, [cli])
    assert not m.shard_budget_passed("historical_module_2", 250, [])
    assert not m.shard_budget_passed("historical_module_2", 250, [dict(cli, duration=180)])
    assert m.shard_budget_passed("other", 1, [])


def test_reproduce_four_exp9551_defects_and_compact_lifecycle(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """SCENARIO-REPORT-9564-V810: Full 4-defect verification, compact build, replay, and tamper."""
    raw = tmp_path / "raw9564"
    work = m.prepare(m.ROOT, raw, "20261129", execute_shards=False)
    assert all(c["passed"] for c in work["checks"]), [c for c in work["checks"] if not c["passed"]]
    assert len(work["defect_remediation_rows"]) == 4
    assert all(
        r["remediated_passed"] and r["negative_control_observed"]
        for r in work["defect_remediation_rows"]
    )
    assert len(work["shard_commands"]) == len(m.REMEDIATED_SHARD_SPECS)

    validation = fixture_validation(work)
    atomic_json(raw / "validation.json", validation)
    value = m.build(work, validation)
    assert value["honest_verdict"] == "complete_null_v810_union_remediation"
    assert value["verdict_class"] == "null"
    assert value["union_remediation_ready_score"] == 1
    assert value["required_checks_passed"] is True
    assert value["per_unit_rows"] == value["rows"]
    assert value["sample_size_budget"]["intended"] == 4 + len(m.REMEDIATED_SHARD_SPECS)
    assert value["sample_size_budget"]["completed"] == value["sample_size_budget"]["intended"]
    for drow in value["defect_remediation_rows"]:
        assert drow["before_duration_s"] is not None
        assert drow["after_duration_s"] is not None

    candidate = tmp_path / "experiment_9564_v810_union_remediation.json"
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
        (validation["shard_receipts"][0]["event_reference"], "shard_evidence_hash"),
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
        ("union_remediation_ready_score", 0),
        ("honest_verdict", "complete_disqualified_v810_union_remediation"),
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
    """SCENARIO-REPORT-9564-V810-CONTROLS: Missing upstream blocks and private CLI outside cwd."""
    empty_root = tmp_path / "empty_root"
    empty_root.mkdir()
    raw = tmp_path / "blocked_raw"
    work = m.prepare(empty_root, raw, "20261129", execute_shards=False)
    assert not all(c["passed"] for c in work["checks"])
    blocked = m.build(work, {})
    assert blocked["verdict_class"] == "blocked"
    assert blocked["honest_verdict"] == "complete_blocked_declared_gate"
    assert blocked["union_remediation_ready_score"] == 0
    assert blocked["inference_substrate_class"] == "blocked_no_run"
    assert all(r["status"] == "censored" for r in blocked["rows"])

    raw_ok = tmp_path / "disq_raw"
    work_ok = m.prepare(m.ROOT, raw_ok, "20261129", execute_shards=False)
    bad_val = fixture_validation(work_ok)
    bad_val["checks"][0]["passed"] = False
    disq = m.build(work_ok, bad_val)
    assert disq["verdict_class"] == "disqualified"
    assert disq["honest_verdict"] == "complete_disqualified_v810_union_remediation"
    assert disq["union_remediation_ready_score"] == 0

    assert m.main(["--date", "19990101"]) == 1
    assert m.main(["--checks-only", "--output", str(m.ROOT / "results" / "forbidden.json")]) == 1

    out_file = tmp_path / "private_out" / "experiment_9564_v810_union_remediation.json"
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
    assert diagnostic["union_remediation_ready_score"] == 0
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


def test_modified_coverage_events_and_execution_orchestration(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """REQ-REPORT-9564-V810: verify modified coverage, event parsing, and unified pool execution."""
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

    snap_before = m.tracked_source_snapshot(m.ROOT)
    snap_after = dict(
        snap_before, **{"python/carnot/reporting/v788_corpus_prefilter.py": "sha256:bad"}
    )
    assert m.verify_clean_tracked_snapshot(snap_before, snap_after) == {
        "clean": False,
        "mutated_files": ["python/carnot/reporting/v788_corpus_prefilter.py"],
    }

    class Tracer:
        def analysis2(self, path: str) -> tuple[str, list[int], list[int], list[int], str]:
            return path, [10, 11, 20], [], [11, 20], "11,20"

    monkeypatch.setattr(m, "MODIFIED_TARGETS", ["python/carnot/reporting/v788_corpus_prefilter.py"])
    monkeypatch.setattr(
        m.subprocess, "check_output", lambda *a, **k: "@@ -1 +10,2 @@\n+first\n+second\n"
    )
    report = m.modified_coverage(Tracer())  # type: ignore[arg-type]
    assert report["statement_percent"] == 50.0
    assert report["missing_statements"] == 1
    assert report["files"][0]["missing"] == [11]

    raw = tmp_path / "execution"
    raw.mkdir()
    spec_one = dict(
        name="shard_target_corpus",
        argv=["fixture"],
        test_files=["tests/python/test_adversarial_verify_arc_no_llm_floor_2026_07_30.py"],
        defect_bucket="defect_4_target_corpus_scan_throughput",
        event_log=str(raw / "events_target.jsonl"),
        expected_nodes=[
            "tests/python/test_adversarial_verify_arc_no_llm_floor_2026_07_30.py::test_a_zero_duration_is_also_caught"
        ],
        deadline_s=2400,
        max_workers=8,
    )
    monkeypatch.setattr(
        m,
        "authenticate",
        lambda *_: dict(checks=[dict(passed=True)], references=[], resources=[]),
    )
    monkeypatch.setattr(m, "reproduce_and_verify_four_defects", lambda *_: [])
    monkeypatch.setattr(m, "shard_commands", lambda *_: [spec_one])
    monkeypatch.setattr(m, "tail_commands", lambda *_: [dict(name="owned_tests", argv=["fixture"])])

    def run_child(name: str, argv: list[str], logs: Path, **kwargs: Any) -> Json:
        if name == "shard_target_corpus":
            Path(spec_one["event_log"]).write_text(
                "\n".join(
                    json.dumps(dict(nodeid=spec_one["expected_nodes"][0], when=p, outcome="passed"))
                    for p in ("setup", "call", "teardown")
                ),
                encoding="utf-8",
            )
        out = logs / f"{name}.stdout"
        err = logs / f"{name}.stderr"
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(
            '[exp9564] corpus_scan_result {"checked": 1, "offenders": [], "unfinished_files": 0, "semantic_parity_exact": true}\n',
            encoding="utf-8",
        )
        err.write_text("", encoding="utf-8")
        return dict(
            name=name,
            argv=argv,
            passed=True,
            normal_exit=True,
            timed_out=False,
            exit_code=0,
            expected_exit=0,
            duration_s=0.1,
            stdout_path=str(out),
            stderr_path=str(err),
            stdout_sha256=sha256_file(out),
            stderr_sha256=sha256_file(err),
        )

    class FakeCov:
        def __init__(self, *_: Any, **__: Any) -> None:
            pass

        def combine(self, *_: Any, **__: Any) -> None:
            raise m.NoDataError("no data")

        def save(self) -> None:
            (raw / ".coverage.owned").write_text("cov", encoding="utf-8")

        def analysis2(self, path: str) -> tuple[str, list[int], list[int], list[int], str]:
            return path, [1], [], [], ""

    monkeypatch.setattr(m, "child", run_child)
    monkeypatch.setattr(m, "Coverage", FakeCov)
    monkeypatch.setattr(
        m,
        "modified_coverage",
        lambda *_: dict(
            files=[],
            statement_percent=100.0,
            missing_statements=0,
            excluded_statements=0,
        ),
    )
    monkeypatch.setattr(m, "publish_primary", lambda out, val, validator: atomic_json(out, val))
    out_main = tmp_path / "main_out.json"
    assert m.main(["--date", "20261129", "--output", str(out_main)]) == 0
    assert out_main.is_file()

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
