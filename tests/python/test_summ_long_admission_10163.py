"""REQ-V855-SUMMLONG-ADMIT-1 through REQ-V855-SUMMLONG-ADMIT-5: public admission controls."""

from copy import deepcopy
import json
import math
from pathlib import Path
import runpy
import sys
from unittest.mock import Mock

import numpy as np
import pytest

from carnot.reporting import summ_long_admission_10163 as c
from carnot.reporting.current_work_receipt import atomic_json, canonical_hash
from carnot.reporting.halueval_admission_9788 import ref
from carnot.reporting.summ_long_logits_a_10161 import features as retained_features
from carnot.reporting.summ_long_logits_a_10161 import trace as retained_trace
from carnot.reporting.summ_cohort_authority_9888 import document_hash


@pytest.fixture
def evidence(tmp_path, monkeypatch):
    """Use small real tensors so all 600 identities and 60 reductions run cheaply."""
    z = np.asarray(
        [[1, 3, 2, 0, -1, -2], [2, 1, 3, 0, -1, -2], [0, 1, 2, 3, 4, 5]], dtype=np.float32
    )
    a, b = tmp_path / "c.npy", tmp_path / "u.npy"
    np.save(a, z)
    np.save(b, z + np.float32(0.25))
    value = retained_features(z, z + np.float32(0.25), [1, 2])
    public, table, traces, pairs = [], [], [], []
    for i in range(600):
        document = f"document {i}"
        identity = dict(
            item_id="halueval/summarization-long:" + document_hash(document),
            document=document,
            document_sha256=document_hash(document),
            candidate="ab",
            answer_start=512,
            answer_start_uncond=1,
            answer_token_count=2,
            tokens_cond=[0] * 512 + [1, 2],
            tokens_uncond=[0, 1, 2],
            total_tokens_cond=514,
            answer_end=514,
            answer_end_uncond=3,
            total_tokens_uncond=3,
            selection_order=i,
            static_role="TRAIN240" if i < 240 else "CAL180" if i < 420 else "TEST180",
            shard="a" if i < 300 else "b",
            source_row_id=f"fixture:{i}",
        )
        public.append(identity)
        table.append(
            dict(
                item_id=identity["item_id"],
                selection_order=i,
                status="completed",
                token_ids=[1, 2],
                features=deepcopy(value),
            )
        )
        traces.append(retained_trace(identity, [1, 2], [[0, 1], [1, 2]], value))
        if i % 10 == 0:
            pairs.append(
                dict(
                    item_id=identity["item_id"],
                    selection_order=i,
                    conditional=ref(a),
                    unconditional=ref(b),
                )
            )

    def save(name, data):
        path = tmp_path / (name + ".json")
        atomic_json(path, data)
        return ref(path)

    pr = save("public", dict(rows=public))
    shards = {
        k: save("shard_" + k, dict(rows=public[a:b]))
        for k, (a, b) in dict(a=(0, 300), b=(300, 600)).items()
    }
    seal = save(
        "seal",
        dict(
            public_roster_reference=pr, shard_roster_reference=shards, roles_sealed_timestamp_ns=1
        ),
    )
    authority = dict(
        experiment_id=10153,
        task_id="exp10153-summ-long-cohort-authority",
        milestone="2026.12.854",
        evaluator_vault_unopened=True,
        target_model=c.MODEL,
        prior_exposure_overlap_count=0,
        public_roster_reference=pr,
        shard_roster_reference=shards,
        role_seal_reference=seal,
        roles_sealed_timestamp_ns=1,
        label_materialization_timestamp_ns=2,
    )
    ar = save("authority", authority)
    pins = {10153: (ar["path"], ar["sha256"])}
    for j, letter in enumerate("ab"):
        a, b = 300 * j, 300 * (j + 1)
        work = dict(
            roster=public[a:b],
            source_references=[ar, pr, shards[letter]],
            config=dict(
                pad_length=1024,
                reset_method="memory_clear",
                execution_mode="dual_pass",
                cuda_device_index=1,
            ),
        )
        runtime = dict(
            rows=table[a:b],
            token_traces=traces[a:b],
            raw_pairs=pairs[30 * j : 30 * (j + 1)],
            error=None,
            label_access_count=0,
            evaluator_vault_unopened=True,
            total_live_forwards=602,
        )
        number = 10161 + j
        collector = dict(
            experiment_id=number,
            task_id=f"exp{number}-summ-long-logits-{letter}",
            milestone="2026.12.855",
            target_model=c.MODEL,
            evaluator_vault_unopened=True,
            label_access_count=0,
            generated_tokens=0,
            total_live_forwards=602,
            blocker=None,
            shard_spec=dict(start=a, end=b, item_count=300, raw_pair_count=30),
            work_reference=save("work_" + letter, work),
            runtime_reference=save("runtime_" + letter, runtime),
            shard_output_reference=save("features_" + letter, dict(rows=table[a:b])),
            token_trace_reference=save("traces_" + letter, dict(rows=traces[a:b])),
            raw_npy_manifest_reference=save(
                "manifest_" + letter, dict(rows=pairs[30 * j : 30 * (j + 1)])
            ),
        )
        br = save("collector_" + letter, collector)
        pins[number] = (br["path"], br["sha256"])
    monkeypatch.setattr(c, "PINS", pins)
    return c.source(tmp_path)


def test_source_and_private_boundary(evidence, tmp_path):
    """SCENARIO-V855-SUMMLONG-ADMIT-1: Hash pins and public-only reads enforce custody."""
    assert len(evidence["public"]) == 600
    bad = tmp_path / "vault.json"
    atomic_json(bad, {})
    with pytest.raises(ValueError, match="private"):
        c.read(ref(bad))
    receipt = evidence["source_references"][0]
    Path(receipt["path"]).write_text("{}")
    with pytest.raises(ValueError, match="hash"):
        c.source(tmp_path)


def test_full_admission_and_proxy_formulas(evidence):
    """SCENARIO-V855-SUMMLONG-ADMIT-2 and SCENARIO-V855-SUMMLONG-ADMIT-3: Every pair and split passes."""
    data = c.admit(evidence, c.clock_state())
    assert len(data["views"]["full"]["rows"]) == 600
    assert [len(data["views"][r]["rows"]) for r in c.ROLES] == [240, 180, 180]
    assert len(data["raw_rows"]) == 60
    assert data["max_error"] <= 1e-12
    head = data["views"]["full"]["rows"][0]["features"]
    assert head["conditional_tecp_entropy"][0] == pytest.approx(
        np.mean(evidence["features"][0]["features"]["tecp"]["conditional"]["entropy_t"])
    )
    assert head["shift_jev_top1_consistency"][0] == 1.0
    assert data["summaries"]["fes_proxy_feature_summary"]["attention_spectra_used"] is False
    assert data["summaries"]["shift_jev_feature_summary"]["certification_performed"] is False


@pytest.mark.parametrize(
    "mutation",
    [
        "duplicate",
        "role",
        "token",
        "offset",
        "trace",
        "rank",
        "hallu",
        "tecp",
        "shift",
        "pair",
        "missing",
        "raw_value",
    ],
)
def test_admission_rejects_changes(evidence, mutation):
    """SCENARIO-V855-SUMMLONG-ADMIT-2: False identities and numerical evidence fail closed."""
    if mutation == "duplicate":
        evidence["public"][1] = evidence["public"][0]
    elif mutation == "role":
        evidence["public"][0]["static_role"] = "TEST180"
    elif mutation == "token":
        evidence["features"][0]["token_ids"] = [2, 1]
    elif mutation == "offset":
        evidence["traces"][0]["answer_byte_offsets"] = [[0, 1], [0, 2]]
    elif mutation == "trace":
        evidence["traces"][0]["nll_cond_t"][0] += 1
    elif mutation == "rank":
        evidence["features"][0]["features"]["conditional_rank_gaps_t"][0][0] += 1
    elif mutation == "hallu":
        evidence["features"][0]["features"]["hallufield"]["conditional"]["energy_range_t"][0] += 1
    elif mutation == "tecp":
        evidence["features"][0]["features"]["tecp"]["conditional"]["mean_entropy"] += 1
    elif mutation == "shift":
        evidence["features"][0]["features"]["shift_jev"]["mean_top1_consistency"] = 0
    elif mutation == "pair":
        evidence["raw"][0]["item_id"] = "wrong"
    elif mutation == "missing":
        evidence["raw"].pop()
    else:
        evidence["features"][0]["features"]["fes_logit_partition"]["conditional"][0][
            "heat_capacity_t"
        ][0] += 1
    with pytest.raises(ValueError):
        c.admit(evidence, c.clock_state())


@pytest.mark.parametrize(
    "severity,flags,code,expected",
    [
        (-1, [], 0, True),
        (0, [dict(severity="info")], 1, True),
        (1, [dict(severity="warning")], 1, False),
        (2, [dict(severity="critical")], 2, False),
    ],
)
def test_unified_verifier(severity, flags, code, expected):
    """REQ-V855-SUMMLONG-ADMIT-5: Info-only reports pass with flags and exit code one."""
    report = dict(
        loaded=True,
        max_severity=severity,
        flag_count=len(flags),
        flags=flags,
        warning_count=int(severity == 1),
        critical_count=int(severity == 2),
    )
    assert c.verifier_check(report, False, code) is expected
    if severity == 0:
        assert report["flag_count"] >= 1 and code == 1
    assert c.verifier_check(report, True, code) is False


def test_clock_and_heartbeat():
    """REQ-V855-SUMMLONG-ADMIT-5: Clocks report phases without latency gates."""
    clock = c.clock_state()
    c.mark(clock, "fixture")
    assert "fixture" in clock["phases"]
    assert "duration_s" in c.envelope(clock)
    stop = Mock()
    stop.wait.side_effect = [False, True]
    c.heartbeat(stop)
    assert stop.wait.call_count == 2


def passed_checks():
    return [dict(name=name, passed=True) for name in sorted(c.REQUIRED)]


def test_large_sidecar_keeps_primary_size_rule_separate(tmp_path):
    """REQ-V855-SUMMLONG-ADMIT-4: Large trace sidecars retain hashes without a primary size limit."""
    data = dict(views=dict(token_traces=dict(rows=[dict(text="x" * 10_000_001)])), raw_rows=[])
    c.serialize_views(dict(source_references=[]), data, tmp_path, c.clock_state())
    receipt = data["view_references"]["token_traces"]
    assert Path(receipt["path"]).stat().st_size > 10_000_000
    assert c.read(receipt)["rows"] == data["views"]["token_traces"]["rows"]


def test_schema_views_and_semantic_replay(evidence, tmp_path):
    """SCENARIO-V855-SUMMLONG-ADMIT-4: Replay rejects false claims despite fresh outer hashes."""
    clock = c.clock_state()
    data = c.admit(evidence, clock)
    c.serialize_views(evidence, data, tmp_path / "views", clock)
    checks = passed_checks()
    coverage = dict(percent_covered=100.0, excluded=0)
    health = dict(ran=[], failed=["historical"], timeouts=["historical"], affects_gate=False)
    value = c.build(evidence, data, checks, coverage, health, "20261213", clock)
    path = tmp_path / "final.json"
    c.publish(path, value)
    final = json.loads(path.read_bytes())
    assert final["milestone"] == "2026.12.855"
    assert final["task_id"] == "exp10163-summ-long-admission"
    assert final["experiment_id"] == 10163
    assert type(final["random_seed"]) is int and final["random_seed"] == 10163
    assert final["reproducibility_checksum"].startswith("sha256:")
    assert final["reproducibility_checksum"] == canonical_hash(
        {k: v for k, v in final.items() if k != "reproducibility_checksum"}
    )
    assert type(final["duration_s"]) is float
    assert math.isfinite(final["duration_s"]) and final["duration_s"] > 0
    assert final["owned_statement_coverage"]["percent_covered"] == 100.0
    assert final["gate_policy"] == "current_milestone_only_v1"
    assert final["summ_long_admission_ready_score"] == 1
    assert final["label_access_count"] == 0 and final["evaluator_vault_unopened"] is True
    assert final["verifier_is_oracle"] is False and final["MODEL_SPECS"] == []
    assert final["rows"] == final["per_unit_rows"] and len(final["rows"]) == 600
    assert path.stat().st_size < 10_000_000
    assert c.replay(path)["passed"] is True
    receipt = c.run(
        "schema_row_lint",
        [sys.executable, "scripts/verdict_row_consistency_lint.py", "--strict", str(path)],
        tmp_path / "lint",
        30,
    )
    assert receipt["exit_code"] == 0
    assert c.replay(tmp_path / "absent")["passed"] is False
    final["admitted_item_count"] = 599
    c.publish(path, final)
    assert c.replay(path)["passed"] is False
    final["admitted_item_count"] = 600
    side = final["admitted_features_reference"]
    payload = c.read(side)
    payload["rows"][0]["features"]["shift_jev_top1_consistency"][0] = 0.5
    c.publish(Path(side["path"]), payload)
    final["admitted_features_reference"] = ref(Path(side["path"]))
    final["view_references"]["full"] = final["admitted_features_reference"]
    c.publish(path, final)
    assert c.replay(path)["passed"] is False
    assert c.ready(data, checks[:-1], coverage) == 0
    assert c.ready(data, checks, dict(percent_covered=99.0, excluded=0)) == 0


def test_owned_gate_commands(tmp_path, monkeypatch):
    """REQ-V855-SUMMLONG-ADMIT-5: Gates inspect direct AST consumers and exact owned statement counts."""
    monkeypatch.setattr(c, "code_importers", lambda *_: ["tests/python/test_consumer.py"])
    calls = []

    def run(name, argv, raw, timeout):
        calls.append((name, argv))
        return dict(name=name, passed=True)

    monkeypatch.setattr(c, "run", run)
    cov = Mock()
    cov.analysis2.return_value = ("owned", [1, 2], [], [], "")
    monkeypatch.setattr(c, "Coverage", lambda **_: cov)
    checks, coverage = c.qualify(tmp_path)
    assert coverage["percent_covered"] == 100.0 and coverage["excluded"] == 0
    assert all(r["passed"] for r in checks)
    assert "tests/python/test_consumer.py" in calls[0][1]
    assert "--strict" in dict(calls)["mypy"]
    cov.analysis2.return_value = ("owned", [1, 2], [], [2], "")
    assert c.qualify(tmp_path)[1]["percent_covered"] == 50.0


@pytest.mark.parametrize("report_mode", ["info", "invalid"])
def test_artifact_gates(tmp_path, monkeypatch, report_mode):
    """REQ-V855-SUMMLONG-ADMIT-5: QA uses one severity rule and retains parser failures."""
    report = tmp_path / "report.json"
    atomic_json(
        report,
        dict(
            reports=[dict(loaded=True, max_severity=0, flags=[dict(severity="info")], flag_count=1)]
        ),
    )
    if report_mode == "invalid":
        report.write_text("invalid")

    def run(name, argv, raw, timeout):
        return dict(
            name=name,
            passed=name != "verifier_check",
            timed_out=False,
            exit_code=1 if name == "verifier_check" else 0,
            stdout_reference=ref(report),
        )

    monkeypatch.setattr(c, "run", run)
    checks = c.qa(tmp_path / "candidate.json", tmp_path)
    assert len(checks) == 3
    assert checks[1]["passed"] is (report_mode == "info")


def test_health_failure_is_separate(tmp_path, monkeypatch):
    """REQ-V855-SUMMLONG-ADMIT-5: Health records every reported failure and timeout."""
    log = tmp_path / "health.stdout"
    log.write_text("FAILED old_test\nERROR old_collection\nE old_error\n")
    monkeypatch.setattr(
        c,
        "run",
        lambda name, argv, raw, timeout: dict(
            name=name,
            argv=argv,
            passed=False,
            timed_out=True,
            stdout_reference=ref(log),
            stderr_reference=ref(log),
            wall_time_s=1.0,
        ),
    )
    health = c.health_run(tmp_path)
    assert health["affects_gate"] is False
    assert health["timeouts"] and health["failed"]
    assert health["cap_s"] == 120
    assert any("old_test" in line for line in health["failure_details"])


def test_runner_and_verify_modes(evidence, tmp_path, monkeypatch):
    """SCENARIO-V855-SUMMLONG-ADMIT-5: Runner publishes only after complete owned gates."""
    monkeypatch.setattr(c, "source", lambda _: evidence)
    monkeypatch.setattr(
        c, "qualify", lambda _: (passed_checks(), dict(percent_covered=100.0, excluded=0))
    )
    monkeypatch.setattr(c, "qa", lambda *_: [dict(name=n, passed=True) for n in c.QA_NAMES])
    monkeypatch.setattr(
        c, "health_run", lambda _: dict(ran=[], failed=[], timeouts=[], affects_gate=False)
    )
    path = tmp_path / "primary.json"
    assert c.main(["--date", "20261213", "--output", str(path)]) == 0
    assert c.main(["--verify", str(path)]) == 0
    assert c.main(["--verify", str(tmp_path / "missing")]) == 1
    monkeypatch.setattr(c, "qualify", lambda _: ([], dict(percent_covered=100.0, excluded=0)))
    with pytest.raises(ValueError, match="owned_gate"):
        c.main(["--output", str(path)])


def test_cli_entry(monkeypatch):
    """REQ-V855-SUMMLONG-ADMIT-5: CLI starts phase clocks before the admission module runs."""
    seen = []
    monkeypatch.setattr(c, "main", lambda **kw: seen.append(kw) or 0)
    with pytest.raises(SystemExit) as exit_info:
        runpy.run_path(str(c.ROOT / c.CLI), run_name="__main__")
    assert exit_info.value.code == 0 and isinstance(seen[0]["clock"]["phases"], dict)


def test_missing_duration_fails_closed(tmp_path):
    """SCENARIO-V855-SUMMLONG-ADMIT-5: Missing duration cannot support a candidate claim."""
    path = tmp_path / "synthetic.json"
    clock = c.clock_state()
    c.mark(clock, "fixture")
    value = dict(
        c.envelope(clock),
        honest_verdict="disqualified_synthetic",
        verdict_class="disqualified",
        methodology="Synthetic schema control for missing duration_s.",
        inference_substrate_control="model_load",
        preconditions_checked=True,
    )
    assert type(value["duration_s"]) is float and value["duration_s"] > 0
    value.update(
        inference_substrate="live_gpu1_frozen_gguf_chunked1024_dual_teacher_forcing",
        inference_substrate_class="model_load_no_generation",
        target_model=c.MODEL,
        MODEL_SPECS=[c.MODEL["hf_id"]],
    )
    del value["duration_s"]
    c.publish(path, value)
    receipt = c.run(
        "missing_duration",
        [sys.executable, "scripts/adversarial_verify.py", str(path), "--json"],
        tmp_path / "logs",
        30,
    )
    report = json.loads(Path(receipt["stdout_reference"]["path"]).read_bytes())["reports"][0]
    for severity in ("warning", "critical"):
        report[severity + "_count"] = sum(f["severity"] == severity for f in report["flags"])
    assert not c.verifier_check(report, receipt["timed_out"], receipt["exit_code"])
    assert any(
        f["kind"] == "METHODOLOGY_MISSING" and "duration_s" in f["detail"] for f in report["flags"]
    )


def test_decoupling_values_and_drift(evidence):
    """SCENARIO-V855-SUMMLONG-ADMIT-3: Check entropy and energy gaps against retained traces."""
    row, trace = evidence["features"][0]["features"], evidence["traces"][0]
    result = c.features(row, trace, [1, 2])
    assert result["thermodynamic_entropy_gap"][0] == pytest.approx(0, abs=1e-12)
    assert result["thermodynamic_energy_gap"][0] == pytest.approx(0.25)
    assert result["conditional_thermodynamic_free_energy"][0] < 0
    bad = deepcopy(row)
    bad["thermodynamic_decoupling"]["energy_delta_t"][0] += 1
    with pytest.raises(ValueError, match="decoupling"):
        c.features(bad, trace, [1, 2])


def test_private_symlink_and_short_input(evidence, tmp_path):
    """SCENARIO-V855-SUMMLONG-ADMIT-1: Resolved private aliases and short inputs fail closed."""
    private = tmp_path / "evaluator_vault.json"
    private.write_text("{}")
    alias = tmp_path / "public-alias.json"
    alias.symlink_to(private)
    with pytest.raises(ValueError, match="private"):
        c.read(dict(path=str(alias), sha256="sha256:unused"))
    evidence["public"][0]["total_tokens_cond"] = 512
    with pytest.raises(ValueError, match="token"):
        c.admit(evidence, c.clock_state())
