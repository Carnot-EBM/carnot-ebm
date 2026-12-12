"""REQ-V853-MMLU-ADM-1..6: public admission and adversarial controls."""

import ast
from copy import deepcopy
import importlib
import json
from pathlib import Path
import runpy
import sys

import numpy as np
import pytest
from coverage import Coverage

from carnot.reporting import mmlu_admission_10134 as c
from carnot.reporting.current_work_receipt import atomic_json, canonical_hash
from carnot.reporting.halueval_admission_9788 import ref
from carnot.reporting.mmlu_logits_a_10122 import features as features_a
from carnot.reporting.mmlu_logits_b_10133 import features as features_b
from carnot.reporting.summ_cohort_authority_9888 import document_hash


@pytest.fixture
def evidence(tmp_path, monkeypatch):
    """Build real small tensors with the full public population and shard receipts."""
    raw = np.asarray(
        [[1, 3, 2, 0, -1, -2], [2, 1, 3, 0, -1, -2], [0, 1, 2, 3, 4, 5]], dtype=np.float32
    )
    cond, uncond = tmp_path / "c.npy", tmp_path / "u.npy"
    np.save(cond, raw)
    np.save(uncond, raw + np.float32(0.25))
    values = [
        features_a(raw, raw + np.float32(0.25), [1, 2]),
        features_b(raw, raw + np.float32(0.25), [1, 2]),
    ]
    public, tables, traces, pairs = [], [[], [], []], [[], [], []], [[], [], []]
    for i in range(900):
        question = f"question {i}"
        identity = dict(
            item_id="cais/mmlu:" + document_hash(question),
            question=question,
            question_sha256=document_hash(question),
            answer="ab",
            answer_start=1,
            answer_start_uncond=1,
            answer_token_count=2,
            tokens_cond=[0, 1, 2],
            tokens_uncond=[0, 1, 2],
            total_tokens_cond=3,
            total_tokens_uncond=3,
            selection_order=i,
            static_role="TRAIN360" if i < 360 else "CAL240" if i < 600 else "TEST300",
            shard="abc"[i // 300],
            source_row_id=f"test:{i}",
            source_split="test",
            subject="algebra",
            macro_discipline="STEM",
        )
        public.append(identity)
        v = values[int(i >= 300)]
        tables[i // 300].append(
            dict(
                item_id=identity["item_id"],
                selection_order=i,
                status="completed",
                token_ids=[1, 2],
                features=v,
            )
        )
        traces[i // 300].append(
            dict(
                item_id=identity["item_id"],
                selection_order=i,
                answer_token_ids=[1, 2],
                answer_byte_offsets=[[0, 1], [1, 2]],
                **c.trace_values(v),
                **{
                    k: v[k]
                    for k in (
                        "conditional_rank_gaps_t",
                        "unconditional_rank_gaps_t",
                        "conditional_top5_log_probs_t",
                        "unconditional_top5_log_probs_t",
                        "fes_logit_partition",
                    )
                },
                **{
                    "hallu_field" if i < 300 else "hallufield": v[
                        "hallu_field" if i < 300 else "hallufield"
                    ]
                },
            )
        )
        if i % 10 == 0:
            pairs[i // 300].append(
                dict(
                    item_id=identity["item_id"],
                    selection_order=i,
                    conditional=ref(cond),
                    unconditional=ref(uncond),
                )
            )

    def save(name, data):
        path = tmp_path / (name + ".json")
        atomic_json(path, data)
        return ref(path)

    public_ref = save("public", dict(rows=public))
    shard_refs = {
        letter: save("shard_" + letter, dict(rows=public[j * 300 : (j + 1) * 300]))
        for j, letter in enumerate("abc")
    }
    seal_ref = save(
        "seal",
        dict(
            public_roster_reference=public_ref,
            shard_roster_references=shard_refs,
            roles_sealed_timestamp_ns=1,
        ),
    )
    authority = dict(
        experiment_id=10118,
        task_id="exp10118-mmlu-cohort-authority",
        milestone="2026.12.852",
        evaluator_vault_unopened=True,
        prior_exposure_overlap_count=0,
        cross_split_overlap_count=0,
        roles_sealed_timestamp_ns=1,
        label_materialization_timestamp_ns=2,
        public_roster_reference=public_ref,
        shard_roster_references=shard_refs,
        role_seal_reference=seal_ref,
        target_model=c.MODEL,
    )
    pins = {10118: save("authority", authority)}
    for j, n in enumerate((10122, 10133, 10124)):
        letter = "abc"[j]
        config = dict(pad_length=1024, reset_method="memory_clear", generated_tokens=0)
        work_ref = save(
            "work_" + letter,
            dict(
                roster=public[j * 300 : (j + 1) * 300],
                config=config,
                source_references=[public_ref, shard_refs[letter]],
            ),
        )
        runtime = dict(
            rows=tables[j],
            token_traces=traces[j],
            raw_pairs=pairs[j],
            error=None,
            label_access_count=0,
            evaluator_vault_unopened=True,
        )
        artifact = dict(
            experiment_id=n,
            task_id=f"exp{n}-mmlu-logits-{letter}",
            milestone="2026.12.853" if j == 1 else "2026.12.852",
            target_model=c.MODEL,
            label_access_count=0,
            generated_tokens=0,
            evaluator_vault_unopened=True,
            blocker=None,
            shard_spec=dict(
                slice_start=j * 300, slice_end=(j + 1) * 300, item_count=300, raw_pair_count=30
            ),
            work_reference=work_ref,
            shard_output_reference=save("features_" + letter, dict(rows=tables[j])),
            raw_npy_manifest_reference=save("raw_" + letter, dict(rows=pairs[j])),
            token_trace_reference=save("traces_" + letter, dict(rows=traces[j])),
            runtime_reference=save("runtime_" + letter, runtime),
        )
        pins[n] = save("artifact_" + letter, artifact)
    monkeypatch.setattr(c, "PINS", {n: (r["path"], r["sha256"]) for n, r in pins.items()})
    return tmp_path, raw


def test_source_admission_views(evidence, tmp_path):
    """SCENARIO-V853-MMLU-ADM-1..4: real reductions bind all sealed identities."""
    work = c.source(evidence[0])
    data = c.admit(work, c.clock_state())
    assert len(data["full"]["rows"]) == 900
    assert len(data["rows"]) == 90
    assert data["max_abs_recompute_diff"] <= 1e-12
    assert {k: len(v["rows"]) for k, v in data["static"]["splits"].items()} == dict(
        TRAIN360=360, CAL240=240, TEST300=300
    )
    online = data["online"]
    assert len({r["item_id"] for b in online["blocks"] for r in b["rows"]}) == 360
    assert all(b["fit_blocks"] == list(range(b["block_id"])) for b in online["blocks"])
    c.serialize_views(work, data, tmp_path / "views", c.clock_state())
    assert all(c.read(r)["label_access_count"] == 0 for r in data["view_references"].values())
    assert data["fes_proxy_summary"]["attention_matrix_probe_count"] == 0
    assert data["tecp_entropy_summary"]["conformal_calibration_run"] is False


@pytest.mark.parametrize(
    "severity,flags,exit_code,expected",
    [
        (-1, [], 0, True),
        (0, [{"severity": "info"}], 1, True),
        (1, [{"severity": "warning"}], 1, False),
        (2, [{"severity": "critical"}], 1, False),
    ],
)
def test_verifier(severity, flags, exit_code, expected):
    """SCENARIO-V853-MMLU-ADM-5: info flags pass without a zero-flag override."""
    report = dict(
        loaded=True,
        max_severity=severity,
        flags=flags,
        flag_count=len(flags),
        warning_count=int(severity == 1),
        critical_count=int(severity == 2),
    )
    assert c.verifier_check(report, False, exit_code) is expected
    if severity == 0:
        assert report["flag_count"] >= 1 and exit_code == 1 and expected
    assert not c.verifier_check(report, True, exit_code)
    assert not c.verifier_check(report, False, 2)
    assert not c.verifier_check(dict(report, loaded=False), False, exit_code)
    assert not c.verifier_check(
        dict(report, flags=[{"severity": "info", "code": "TAUTOLOGY"}]), False, exit_code
    )


def test_tamper_and_private(evidence, tmp_path):
    """SCENARIO-V853-MMLU-ADM-1..3: reject corruption at each public boundary."""
    work = c.source(evidence[0])
    changed = deepcopy(work)
    changed["public"][1]["item_id"] = changed["public"][0]["item_id"]
    with pytest.raises(ValueError):
        c.admit(changed, c.clock_state())
    for field in ("selection_order", "answer_token_ids", "answer_byte_offsets"):
        changed = deepcopy(work)
        changed["shards"][0]["traces"]["rows"][0][field] = -1
        with pytest.raises((ValueError, TypeError)):
            c.admit(changed, c.clock_state())
    pair = work["shards"][0]["raw"]["rows"][0]
    value = work["shards"][0]["features"]["rows"][0]["features"]
    wrong = deepcopy(value)
    wrong["conditional_rank_gaps_t"][0][0] += 1
    with pytest.raises(ValueError):
        c.raw_check(pair, wrong, [1, 2])
    np.save(tmp_path / "double.npy", evidence[1].astype(np.float64))
    with pytest.raises(ValueError):
        c.raw_check(dict(pair, conditional=ref(tmp_path / "double.npy")), value, [1, 2])
    for name in ("vault.json", "label.json", "evaluator.json"):
        with pytest.raises(ValueError):
            c.read(dict(path=str(tmp_path / name), sha256="bad"))
    (tmp_path / "link.json").symlink_to(tmp_path / "vault.json")
    with pytest.raises(ValueError):
        c.read(dict(path=str(tmp_path / "link.json"), sha256="bad"))
    with pytest.raises(ValueError):
        c.read(dict(pair["conditional"], sha256="bad"))


def qualified():
    return [dict(name=n, passed=True) for n in c.REQUIRED], dict(percent_covered=100.0, excluded=0)


def test_publication_replay(evidence, tmp_path, monkeypatch):
    """SCENARIO-V853-MMLU-ADM-6: validate the complete schema and rehashed tamper rejection."""
    work = c.source(evidence[0])
    data = c.admit(work, c.clock_state())
    clock = c.clock_state(0.0, "2026-12-12T00:00:00+00:00")
    c.mark(clock, "test")
    with pytest.raises(ValueError):
        c.mark(clock, "test")
    c.serialize_views(work, data, tmp_path / "views", clock)
    checks, coverage = qualified()
    value = c.build(
        work, data, checks, coverage, dict(affects_gate=False, failed=["old"]), "20261212", clock
    )
    path = tmp_path / "primary.json"
    c.publish(path, value)
    assert value["milestone"] == "2026.12.853"
    assert value["task_id"] == "exp10134-mmlu-admission"
    assert value["experiment_id"] == 10134
    assert type(value["random_seed"]) is int and value["random_seed"] == 10134
    assert (
        value["reproducibility_checksum"].startswith("sha256:")
        and len(value["reproducibility_checksum"]) == 71
    )
    assert value["owned_statement_coverage"]["percent_covered"] == 100.0
    assert value["mmlu_admission_ready_score"] == 1
    assert value["rows"] == value["per_unit_rows"]
    assert path.stat().st_size < 10_000_000
    assert c.replay(path)["passed"]
    result = c.command(
        "row_lint",
        [
            str(c.ROOT / ".venv/bin/python"),
            "scripts/verdict_row_consistency_lint.py",
            "--strict",
            str(path),
        ],
        tmp_path / "lint",
        30,
    )
    assert result["exit_code"] == 0
    assert not c.ready(data, checks[:-1], coverage)
    assert not c.ready(data, [dict(r, passed=False) for r in checks], coverage)
    assert not c.ready(data, checks, dict(coverage, percent_covered=99.0))
    assert not c.ready(data, checks, dict(coverage, excluded=1))
    assert c.claims(data, [], coverage)["verdict_class"] == "disqualified"
    saved = deepcopy(value)
    for field, wrong in [
        ("admitted_item_count", 899),
        ("random_seed", True),
        ("milestone", "wrong"),
        ("label_access_count", 1),
        ("evaluator_vault_unopened", False),
    ]:
        c.publish(path, dict(saved, **{field: wrong}))
        assert not c.replay(path)["passed"]
    c.publish(path, saved)
    edited = json.loads(path.read_bytes())
    edited["admitted_item_count"] = 1
    atomic_json(path, edited)
    assert not c.replay(path)["passed"]
    assert not c.replay(tmp_path / "absent")["passed"]
    monkeypatch.setattr(c, "admit", lambda *a: data)
    first = next(iter(data["view_references"].values()))
    side = c.read(first)
    side["rows"][0]["features"]["raw_energy"][0] += 1
    c.publish(tmp_path / "changed.json", dict(rows=[]))
    atomic_json(Path(first["path"]), side)
    c.publish(path, saved)
    assert not c.replay(path)["passed"]


def test_qualification(tmp_path, monkeypatch):
    """SCENARIO-V853-MMLU-ADM-5: inspect actual gate commands and statement accounting."""
    calls = []
    monkeypatch.setattr(
        c, "code_importers", lambda *a: ["tests/python/consumer.py", "scripts/tool.py"]
    )
    monkeypatch.setattr(
        c,
        "command",
        lambda name, argv, *a: calls.append((name, argv)) or dict(name=name, passed=True),
    )

    class FakeCoverage:
        def __init__(self, **kwargs):
            pass

        def set_option(self, *args):
            pass

        def load(self):
            pass

        def analysis2(self, path):
            return path, [1, 2], [], [], ""

    monkeypatch.setattr(c, "Coverage", FakeCoverage)
    checks, coverage = c.qualify(tmp_path)
    assert coverage["percent_covered"] == 100.0 and coverage["excluded"] == 0
    assert set(r["name"] for r in checks) == set(c.REQUIRED) - set(c.QA_NAMES)
    assert "tests/python/consumer.py" in calls[0][1]
    assert "scripts/tool.py" not in calls[0][1]
    assert "--strict" in next(argv for name, argv in calls if name == "mypy")


def test_qa_health(tmp_path, monkeypatch):
    """SCENARIO-V853-MMLU-ADM-5: reject missing reports and retain health failures."""
    out, err = tmp_path / "out.json", tmp_path / "err.log"
    atomic_json(
        out,
        dict(
            reports=[dict(loaded=True, max_severity=0, flags=[dict(severity="info")], flag_count=1)]
        ),
    )
    err.write_text("")
    receipt = dict(
        argv=["fixture"],
        passed=True,
        timed_out=False,
        exit_code=1,
        wall_time_s=0.0,
        stdout_reference=c.ref(out),
        stderr_reference=c.ref(err),
    )
    monkeypatch.setattr(c, "command", lambda name, *a: dict(receipt, name=name))
    assert c.qa(tmp_path / "candidate", tmp_path)[1]["passed"]
    atomic_json(out, dict(reports=[]))
    assert not c.qa(tmp_path / "candidate", tmp_path)[1]["passed"]
    out.write_text("FAILED case\nERROR other\nE detail\n")
    receipt.update(passed=False, timed_out=True)
    assert not c.qa(tmp_path / "candidate", tmp_path)[1]["passed"]
    health = c.health_run(tmp_path)
    assert health["affects_gate"] is False and health["timeouts"] == ["repository_health"]
    assert len(health["failure_details"]) == 3
    receipt.update(passed=True, timed_out=False)
    assert c.health_run(tmp_path)["failed"] == []


def test_main_entry(evidence, tmp_path, monkeypatch, capsys):
    """SCENARIO-V853-MMLU-ADM-6: exercise the runner, both replay outcomes, and heartbeat."""
    work = c.source(evidence[0])
    data = c.admit(work, c.clock_state())
    monkeypatch.setattr(c, "source", lambda *a: work)
    monkeypatch.setattr(c, "admit", lambda *a: data)
    monkeypatch.setattr(c, "qualify", lambda *a: (qualified()[0][:-3], qualified()[1]))
    monkeypatch.setattr(c, "qa", lambda *a: [dict(name=n, passed=True) for n in c.QA_NAMES])
    monkeypatch.setattr(c, "health_run", lambda *a: dict(affects_gate=False, failed=["historical"]))
    out = tmp_path / "output.json"
    assert c.main(["--output", str(out), "--raw", str(tmp_path / "run")]) == 0
    assert c.main(["--verify", str(out)]) == 0
    value = json.loads(out.read_bytes())
    c.publish(out, dict(value, experiment_id=1))
    assert c.main(["--verify", str(out)], clock=c.clock_state()) == 1
    monkeypatch.setattr(c, "main", lambda *a, **kw: 0)
    monkeypatch.setattr(sys, "argv", [c.CLI])
    with pytest.raises(SystemExit) as exc:
        runpy.run_path(str(c.ROOT / c.CLI), run_name="__main__")
    assert exc.value.code == 0

    class Stop:
        calls = 0

        def wait(self, seconds):
            self.calls += 1
            return self.calls > 1

    c.heartbeat(Stop())
    assert "heartbeat" in capsys.readouterr().out


def test_direct_imports():
    """REQ-V853-MMLU-ADM-5: require each imported function's defining module."""
    for relative in c.OWNED:
        for node in ast.walk(ast.parse((c.ROOT / relative).read_text())):
            if isinstance(node, ast.ImportFrom) and (node.module or "").startswith("carnot."):
                module = importlib.import_module(node.module)
                definitions = ast.parse(Path(module.__file__).read_text())
                names = {
                    n.name
                    for n in definitions.body
                    if isinstance(n, (ast.FunctionDef, ast.ClassDef))
                }
                names.update(
                    n.id
                    for n in ast.walk(definitions)
                    if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Store)
                )
                assert {alias.name for alias in node.names} <= names


def test_owned_statement_coverage():
    """REQ-V853-MMLU-ADM-5: require 100.0% owned statements with zero exclusions."""
    cov = Coverage.current()
    if cov is not None:
        cov.set_option("report:exclude_lines", [])
        cov.save()
        for path in c.OWNED:
            _, statements, excluded, missing, _ = cov.analysis2(str(c.ROOT / path))
            assert statements and not excluded and not missing, (path, missing)
