"""REQ-V851-QA-COHORT-1 through REQ-V851-QA-COHORT-6."""

from __future__ import annotations

from copy import deepcopy
import importlib.util
import json
from pathlib import Path
import runpy
import sys
from typing import Any

import pytest

from carnot.reporting import ragtruth_qa_cohort_authority_10104 as c
from carnot.reporting.halueval_general_cohort_9763 import read_reference, reference, write_json

ROOT = Path(__file__).resolve().parents[2]
SCRIPT = ROOT / "scripts/experiments/experiment_10104_v851_ragtruth_qa_cohort_authority.py"
spec = importlib.util.spec_from_file_location("runner10104", SCRIPT)
assert spec and spec.loader
runner = importlib.util.module_from_spec(spec)
spec.loader.exec_module(runner)


class Tokenizer:
    def __init__(self, **kw: Any) -> None:
        assert kw == dict(
            model_path=kw["model_path"], vocab_only=True, n_gpu_layers=0, verbose=False
        )

    def tokenize(self, text: bytes, **kw: Any) -> list[int]:
        assert kw == dict(add_bos=False, special=False)
        return list(text)

    def close(self) -> None:
        pass


def records(n: int = 10) -> tuple[list[Any], list[Any]]:
    sources, responses = [], []
    for i in range(n + 620):
        sid = str(i)
        sources.append(
            dict(
                source_id=sid,
                task_type="QA",
                source_info=dict(question=f"Question {sid}?", passages=f"Source {sid}: fact."),
                prompt=f"Source {sid}: fact.",
            )
        )
        for label in (0, 1):
            text = "false" if label else "truth"
            spans = (
                [
                    dict(
                        start=0,
                        end=5,
                        text=text,
                        label_type="Subtle Conflict",
                        meta="",
                        implicit_true=False,
                        due_to_null=False,
                    )
                ]
                if label
                else []
            )
            responses.append(
                dict(
                    id=f"{i}-{label}",
                    source_id=sid,
                    response=text,
                    labels=spans,
                    split="test" if i < n else "train",
                    quality="good",
                    model="fixture",
                )
            )
    return sources, responses


@pytest.fixture
def authority(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Any:
    sources, responses = records()
    paths = {k: tmp_path / (k + ".jsonl") for k in ("source_info", "response")}
    for key, rows in zip(paths, (sources, responses), strict=True):
        paths[key].write_text("".join(json.dumps(r) + "\n" for r in rows))
    model = tmp_path / "vocab.gguf"
    model.write_bytes(b"fixture vocabulary")
    monkeypatch.setattr(c, "SOURCE_SHA256", {k: reference(v)["sha256"] for k, v in paths.items()})
    monkeypatch.setattr(c, "MODEL_SHA256", reference(model)["sha256"])
    for number in c.PRIOR:
        write_json(
            tmp_path / f"results/raw/experiment_{number}_fixture/public_roster.json",
            dict(rows=[{"answer": "unrelated"}]),
        )
    for i in range(20):
        write_json(
            tmp_path / f"results/raw/experiment_{c.PRIOR[-1]}_fixture/copy{i}/public_roster.json",
            dict(rows=[{"answer": "unrelated"}]),
        )
    return tmp_path, paths, model


def test_identity() -> None:
    """SCENARIO-V851-QA-COHORT-6: freeze task and source contracts."""
    assert c.identity() == dict(
        experiment_id=10104,
        task_id="exp10104-ragtruth-qa-cohort-authority",
        milestone="2026.12.851",
        random_seed=10104,
        gate_policy="current_milestone_only_v1",
    )
    assert type(c.SEED) is int
    assert c.SOURCE_SHA256 == dict(
        source_info="sha256:0dffc26ea9f3c1c3d7c7e8336b56ef1646e3cec876edffcca3c9c624d12d578b",
        response="sha256:e4c2e4ac24fff676d8984cc61c35d791612fadc58015335d97dd632375e18073",
    )
    assert (
        c.MODEL_SHA256 == "sha256:7e78da5d7e3ae28d178121f58646953305f3e5bd3cb46f4a75584e8b6c6fe169"
    )
    assert len(c.PRIOR) == 33 and {9750, 10076, 10090} <= set(c.PRIOR)
    assert c.protocol()["official_range"] == [5, 25]
    runner.assert_identity(c.stamp(c.identity()))
    with pytest.raises(AssertionError):
        runner.assert_identity(c.stamp(c.identity() | {"random_seed": True}))


def test_authentication(authority: Any, monkeypatch: pytest.MonkeyPatch) -> None:
    """SCENARIO-V851-QA-COHORT-1: reject mismatched bytes first."""
    root, paths, model = authority
    for attr, value in [("SOURCE_SHA256", {}), ("MODEL_SHA256", "bad")]:
        with monkeypatch.context() as m:
            m.setattr(c, attr, value)
            with pytest.raises(c.InputAuthenticationError, match="authentication"):
                c.build(root, root / "bad", paths, model, Tokenizer)
    assert not (root / "bad").exists()


def test_projection_and_tokens() -> None:
    """SCENARIO-V851-QA-COHORT-2: exact span and severity integrity."""
    sources, responses = records(1)
    assert len(c.project(sources, responses)) == len(responses)
    for value in (None, "bad", {}, {"question": "q", "passages": ""}):
        assert c.project([sources[0] | {"source_info": value}], responses[:2]) == []
    assert c.lexical_coverage("Ｑ red red", "q blue", "BLUE green") == dict(
        question_word_recall=0.5, answer_word_recall=0.5
    )
    assert c.lexical_coverage("", "", "!!!") == dict(
        question_word_recall=0.0, answer_word_recall=0.0
    )
    for tag in c.SEVERITIES:
        row = deepcopy(responses[1])
        row["labels"][0]["label_type"] = tag
        assert c.project(sources, [row])[0]["_severity_tags"] == [tag.split()[0]]
    for change in [
        dict(quality="bad"),
        dict(split="bad"),
        dict(response=""),
        dict(labels=None),
        dict(labels=[{}]),
        dict(labels=[dict(start=0, end=999, text="false", label_type="Subtle Conflict")]),
        dict(labels=[dict(start=0, end=5, text="wrong", label_type="Subtle Conflict")]),
        dict(labels=[dict(start=0, end=5, text="false", label_type="unknown")]),
    ]:
        assert c.project(sources, [responses[1] | change]) == []
    assert c.project([sources[0] | {"task_type": "Data2txt"}], responses[:2]) == []
    row = c.project(sources, responses[:2])[0]
    assert row["prompt"] == "Context:\n" + row["context"]
    assert row["context"] == "Question:\nQuestion 0?\n\nPassages:\nSource 0: fact."
    model = Tokenizer(model_path="fixture", vocab_only=True, n_gpu_layers=0, verbose=False)
    measured = c.measure(model, row)
    assert (
        measured["tokens_cond"][measured["answer_start"] :]
        == measured["tokens_uncond"][measured["answer_start_uncond"] :]
    )
    with pytest.raises(ValueError):
        c.measure(model, row | {"answer": "x" * 1100})


def test_partition(authority: Any) -> None:
    """SCENARIO-V851-QA-COHORT-4: inclusive holdout range and balance."""
    root, paths, model = authority
    pool, inv, excluded = c.admission(root, paths, model, Tokenizer)
    assert len(pool) == 630 and not any(excluded.values())
    assert inv["files_checked"] == 53
    assert c.partition(pool) == c.partition(list(reversed(pool)))
    for n in (4, 5, 10, 25, 26):
        source, response = records(n)
        candidates = c.group(
            [
                r
                | c.measure(
                    Tokenizer(model_path="", vocab_only=True, n_gpu_layers=0, verbose=False), r
                )
                for r in c.project(source, response)
            ]
        )
        if n in (4, 26):
            with pytest.raises(ValueError, match="official"):
                c.partition(candidates)
            continue
        selected = c.partition(candidates)
        assert len(selected) == len({r["context_sha256"] for r in selected}) == 600
        assert (
            sum(r["source_split"] == "test" and r["static_role"] == "TEST180" for r in selected)
            == n
        )
        for role, count in c.ROLES.items():
            rows = [r for r in selected if r["static_role"] == role]
            assert len(rows) == count and sum(r["_label"] for r in rows) == count // 2
    for bad in (pool + [pool[0]], pool[:40]):
        with pytest.raises(ValueError):
            c.partition(bad)


def test_exposure(authority: Any) -> None:
    """SCENARIO-V851-QA-COHORT-3: exclude exact shingles and require all authorities."""
    root, _, _ = authority
    phrase = " ".join(f"unique{i}" for i in range(14))
    row = dict(
        context=phrase,
        prompt="prompt",
        answer="answer",
        context_sha256="source",
        item_id="response",
    )
    write_json(
        root / f"results/raw/experiment_{c.PRIOR[0]}_fixture/public_roster.json",
        dict(rows=[dict(context=phrase)]),
        immutable=False,
    )
    assert c.inventory(root, [row])["overlap_response_ids"] == ["response"]
    (root / f"results/raw/experiment_{c.PRIOR[0]}_fixture/public_roster.json").unlink()
    with pytest.raises(ValueError, match="authorit"):
        c.inventory(root, [row])


def test_build_and_replay(authority: Any, monkeypatch: pytest.MonkeyPatch) -> None:
    """SCENARIO-V851-QA-COHORT-5: replay must never read the private vault."""
    root, paths, model = authority
    work = c.build(root, root / "seal", paths, model, Tokenizer)
    vault = Path(work["evaluator_vault_reference"]["path"])
    assert not vault.stat().st_mode & 0o222
    original = Path.open

    def guarded(path: Path, *args: Any, **kw: Any) -> Any:
        assert path != vault, "private vault must stay unopened"
        return original(path, *args, **kw)

    monkeypatch.setattr(Path, "open", guarded)
    assert c.verify_work(work, Tokenizer)
    assert work["evaluator_vault_unopened"] is True
    assert work["prior_exposure_overlap_count"] == 0
    assert work["official_test_admitted_count"] == 10
    assert work["role_counts"] == c.ROLES
    annotations = read_reference(work["train_cal_annotations_reference"])["rows"]
    assert len(annotations) == 420
    assert all(r["static_role"] in ("TRAIN240", "CAL180") for r in annotations)
    assert work["lexical_retrieval_coverage_summary"]["label_free"] is True
    assert work["severity_pool_summary"]["eligible_unique_sources"] == 630
    rows = read_reference(work["public_roster_reference"])["rows"]
    for row in rows:
        if row["static_role"] == "TEST180":
            assert not c.ANNOTATION_FIELDS.intersection(row)
        else:
            assert row["label"] == int(bool(row["hallucination_spans"]))
            assert row["severity_tags"] == (["Subtle"] if row["label"] else [])
            for span in row["hallucination_spans"]:
                assert span["text"] == row["answer"][span["start"] : span["end"]]
    assert work["roles_sealed_timestamp_ns"] < work["label_materialization_timestamp_ns"]
    assert "L_pad" not in work
    assert c.protocol()["token_budget"] == 1024
    assert len(work["rows"]) == len(work["per_unit_rows"]) == 600
    assert len(json.dumps(work).encode()) < 10_000_000
    runner.assert_identity(work)
    assert work["milestone"] == "2026.12.851"
    assert work["task_id"] == "exp10104-ragtruth-qa-cohort-authority"
    assert work["experiment_id"] == 10104
    assert type(work["random_seed"]) is int and work["random_seed"] == 10104
    assert __import__("re").fullmatch(r"sha256:[0-9a-f]{64}", work["reproducibility_checksum"])
    for key, value in [
        ("total_item_count", 1),
        ("evaluator_vault_unopened", False),
        ("vault_metadata", {}),
        ("severity_pool_summary", {}),
        ("train_cal_annotations_reference", work["public_roster_reference"]),
    ]:
        with pytest.raises(ValueError):
            c.verify_work(c.stamp(work | {key: value}), Tokenizer)
    with pytest.raises(ValueError, match="checksum"):
        c.verify_work(work | {"random_seed": 1}, Tokenizer)
    public = read_reference(work["public_roster_reference"])["rows"]
    for change in (
        {"private_label": 1},
        {"selection_order": -1},
        {"tokens_cond": []},
        {"label": 4},
    ):
        bad = deepcopy(public)
        bad[0].update(change)
        with pytest.raises(ValueError):
            c.validate_public(bad)
    with pytest.raises(ValueError):
        c.validate_public(public[:-1])
    shard = Path(work["shard_roster_references"]["a"]["path"])
    shard.write_text("{}")
    with pytest.raises(ValueError):
        c.verify_work(work, Tokenizer)


@pytest.mark.parametrize(
    "severity,flags,passed",
    [
        (-1, [], True),
        (0, [dict(severity="info")], True),
        (1, [dict(severity="warn")], False),
        (2, [dict(severity="critical")], False),
    ],
)
def test_verifier(tmp_path: Path, severity: int, flags: list[Any], passed: bool) -> None:
    """SCENARIO-V851-QA-COHORT-6: all four severity branches."""
    path = tmp_path / "report.json"
    path.write_text(
        json.dumps(dict(reports=[dict(loaded=True, max_severity=severity, flags=flags)]))
    )
    receipt = dict(stdout_path=str(path), timed_out=False, exit_code=0)
    assert runner.verifier_check(receipt)["passed"] is passed
    assert not runner.verifier_check(receipt | {"timed_out": True})["passed"]
    path.write_text("{}")
    assert not runner.verifier_check(receipt)["passed"]
    path.write_text(json.dumps(dict(reports=[dict(loaded=True, max_severity="bad", flags=[])])))
    assert not runner.verifier_check(receipt)["passed"]


def test_runner(authority: Any, monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """REQ-V851-QA-COHORT-6: exercise gates, bounded health and publication."""
    root, paths, model = authority
    actual_build = c.build
    monkeypatch.setattr(c, "build", lambda *a: actual_build(root, a[1], paths, model, Tokenizer))
    calls = []

    def check(name: str, argv: list[str], raw: Path, seconds: float = 180) -> Any:
        calls.append((name, argv))
        stdout = tmp_path / (name + ".out")
        stdout.write_text(json.dumps(dict(reports=[dict(loaded=True, max_severity=-1, flags=[])])))
        return dict(
            name=name,
            passed=name not in ("historical_e2e", "repository_health"),
            timed_out=name == "historical_e2e",
            stdout_path=str(stdout),
            stderr_path=str(stdout),
            exit_code=0,
        )

    monkeypatch.setattr(runner, "check", check)
    monkeypatch.setattr(runner, "code_importers", lambda *a: ["tests/python/test_direct.py"])
    monkeypatch.setattr(
        runner,
        "owned_coverage",
        lambda raw: dict(percent_covered=100.0, excluded=0, missing=0, per_file=[]),
    )
    output = tmp_path / "result.json"
    assert (
        runner.main(["--date", "20261211", "--raw", str(tmp_path / "run"), "--output", str(output)])
        == 0
    )
    artifact = json.loads(output.read_text())
    runner.assert_identity(artifact)
    assert artifact["owned_statement_coverage"]["percent_covered"] == 100.0
    assert artifact["ragtruth_qa_cohort_authority_ready_score"] == 1
    assert any(
        row["name"] == "mypy" and "--strict" in row["argv"]
        for row in artifact["gate_check_summary"]
        if "argv" in row
    ) or any(name == "mypy" and "--strict" in argv for name, argv in calls)
    assert len(output.read_bytes()) < 10_000_000
    assert artifact["health_run"]["affects_gate"] is False
    assert artifact["health_run"]["failed"] == ["repository_health"]
    assert artifact["health_run"]["timeouts"] == ["historical_e2e"]
    assert isinstance(artifact["phase_timings_s"], dict)
    monkeypatch.setattr(c, "verify_work", lambda *a: True)
    assert runner.main(["--replay-work", str(tmp_path / "run/work.json")]) == 0
    monkeypatch.setattr(
        sys, "argv", [str(SCRIPT), "--replay-work", str(tmp_path / "run/work.json")]
    )
    with pytest.raises(SystemExit) as exit_info:
        runpy.run_path(str(SCRIPT), run_name="__main__")
    assert exit_info.value.code == 0
    with pytest.raises(SystemExit):
        runner.main(["--date", "bad"])


def test_check_and_coverage(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """REQ-V851-QA-COHORT-6: report real receipts and count all owned statements."""
    receipt = runner.check("tiny", [sys.executable, "-c", 'print("done")'], tmp_path)
    assert receipt["passed"]

    class FakeCoverage:
        def __init__(self, **kw: Any) -> None:
            pass

        def load(self) -> None:
            pass

        def analysis2(self, path: str) -> Any:
            return path, [1, 2], [], [], ""

    monkeypatch.setattr(runner, "Coverage", FakeCoverage)
    assert runner.owned_coverage(tmp_path)["percent_covered"] == 100.0


def test_fail_closed_paths(authority: Any, monkeypatch: pytest.MonkeyPatch) -> None:
    """SCENARIO-V851-QA-COHORT-2: reject bad slices and infeasible class pools."""
    from itertools import count
    from types import SimpleNamespace

    root, paths, model = authority
    source, response = records(1)
    projected = c.project(source, response[:2])
    measured = [r | {"answer_token_count": 5} for r in projected]
    alternate = measured[1] | {
        "source_row_id": "alternate",
        "answer_token_count": 10,
        "_severity_tags": ["Evident"],
    }
    assert c.group([*measured, alternate])[0]["_pool_severity_tags"] == ["Evident", "Subtle"]
    assert len(c.group(measured[:1])[0]["_variants"]) == 1
    assert c.group([measured[0], measured[1] | {"source_id": "other"}]) == []
    assert c.group([measured[0], measured[1] | {"source_split": "train"}]) == []
    with pytest.raises(ValueError, match="capacity"):
        c.assign(c.group(measured[:1]), {0: 0, 1: 0}, True)
    with pytest.raises(ValueError, match="insufficient"):
        c.assign([], {0: 1, 1: 0})

    class BadTail(Tokenizer):
        def tokenize(self, text: bytes, **kw: Any) -> list[int]:
            result = super().tokenize(text, **kw)
            if text.startswith(b"Answer:") and text.endswith(b"truth"):
                result[-1] += 1
            return result

    with pytest.raises(ValueError, match="slice"):
        c.measure(
            BadTail(model_path="", vocab_only=True, n_gpu_layers=0, verbose=False), projected[0]
        )
    ticks = count(0, 61)
    monkeypatch.setattr(c, "time", SimpleNamespace(monotonic=lambda: next(ticks)))
    original_measure = c.measure

    def reject_first(model: Any, row: Any) -> Any:
        if row["source_row_id"] == "0-0":
            raise ValueError("overflow")
        return original_measure(model, row)

    monkeypatch.setattr(c, "measure", reject_first)
    _, _, excluded = c.admission(root, paths, model, Tokenizer)
    assert excluded["tokens"] == 1


def test_shard_tamper_and_outside_replay(authority: Any, monkeypatch: pytest.MonkeyPatch) -> None:
    """SCENARIO-V851-QA-COHORT-5: real isolated child and authenticated shard drift."""
    import subprocess

    root, paths, model = authority
    work = c.build(root, root / "isolated", paths, model, Tokenizer)
    work_path = root / "work.json"
    write_json(work_path, work)
    program = """import sys, json, runpy
from pathlib import Path
sys.path.insert(0, sys.argv[1])
from carnot.reporting import ragtruth_qa_cohort_authority_10104 as c
work=json.loads(Path(sys.argv[3]).read_text())
c.SOURCE_SHA256={k:v['sha256'] for k,v in work['source_references'].items()}
c.MODEL_SHA256=work['model_reference']['sha256']
factory=runpy.run_path(sys.argv[2])['Tokenizer']
vault=Path(work['evaluator_vault_reference']['path'])
original=Path.open
def guard(path, *a, **kw):
    assert path != vault, 'vault must remain unopened'
    return original(path,*a,**kw)
Path.open=guard
assert c.verify_work(work,factory)
"""
    result = subprocess.run(
        [
            sys.executable,
            "-I",
            "-c",
            program,
            str(ROOT / "python"),
            str(Path(__file__).resolve()),
            str(work_path),
        ],
        cwd="/tmp",
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert result.returncode == 0, result.stderr
    original_read = c.read_reference

    def bad_annotations(ref: Any) -> Any:
        if ref == work["train_cal_annotations_reference"]:
            return c.stamp(c.envelope(work["model_reference"]) | {"rows": []})
        return original_read(ref)

    monkeypatch.setattr(c, "read_reference", bad_annotations)
    with pytest.raises(ValueError, match="annotation"):
        c.verify_work(work, Tokenizer)

    def bad_shard(ref: Any) -> Any:
        if ref == work["shard_roster_references"]["a"]:
            return c.stamp(c.envelope(work["model_reference"]) | {"rows": []})
        return original_read(ref)

    monkeypatch.setattr(c, "read_reference", bad_shard)
    with pytest.raises(ValueError, match="shard"):
        c.verify_work(work, Tokenizer)
