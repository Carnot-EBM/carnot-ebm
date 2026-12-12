"""REQ-V852-MMLU-AUTH-1 through REQ-V852-MMLU-AUTH-6."""

from __future__ import annotations

from copy import deepcopy
import importlib.util
import json
from pathlib import Path
import re
import runpy
import subprocess
import sys
from typing import Any

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from carnot.reporting import mmlu_cohort_authority_10118 as c
from carnot.reporting.halueval_general_cohort_9763 import read_reference, reference, write_json

ROOT = Path(__file__).resolve().parents[2]
SCRIPT = ROOT / "scripts/experiments/experiment_10118_v852_mmlu_cohort_authority.py"
spec = importlib.util.spec_from_file_location("runner10118", SCRIPT)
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


def record(i: int, split: str = "validation") -> dict[str, Any]:
    return dict(
        question=f"{split} question {i}?",
        subject="abstract_algebra",
        choices=["true", "nope", "far longer wrong", "other"],
        answer=0,
    )


@pytest.fixture
def authority(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Any:
    paths = {k: tmp_path / f"{k}-00000-of-00001.parquet" for k in ("validation", "test")}
    for split, path in paths.items():
        rows = [record(i, split) for i in range(620 if split == "validation" else 310)]
        pq.write_table(pa.Table.from_pylist(rows), path)
    model = tmp_path / "vocab.gguf"
    model.write_bytes(b"fixture vocabulary")
    monkeypatch.setattr(c, "SOURCE_SHA256", {k: reference(v)["sha256"] for k, v in paths.items()})
    monkeypatch.setattr(c, "MODEL_SHA256", reference(model)["sha256"])
    monkeypatch.setattr(c, "BOUNDS", dict(validation=(600, 650), test=(300, 350)))
    for number in c.PRIOR:
        write_json(
            tmp_path / f"results/raw/experiment_{number}_fixture/public_roster.json",
            dict(rows=[dict(question="unrelated")]),
        )
    for i in range(20):
        write_json(
            tmp_path
            / f"results/raw/experiment_{c.PRIOR[-1]}_fixture/copy{i:02}/public_roster.json",
            dict(rows=[dict(question="unrelated")]),
        )
    return tmp_path, paths, model


def test_identity() -> None:
    """SCENARIO-V852-MMLU-AUTH-6: require exact task and source pins."""
    assert c.identity() == dict(
        experiment_id=10118,
        task_id="exp10118-mmlu-cohort-authority",
        milestone="2026.12.852",
        random_seed=10118,
        gate_policy="current_milestone_only_v1",
    )
    assert type(c.SEED) is int
    assert c.SOURCE_SHA256 == dict(
        validation="sha256:66cdf0b090ccb657d18d13cd81e31fdc55c3467da9642ffb178653268a97c8ef",
        test="sha256:74a41822ce7d3def56e1682f958469c04642a5336a5ce912fa375fdb90fb25d7",
    )
    assert len(c.PRIOR) == 34
    assert c.protocol()["token_budget"] == 1024
    assert c.BOUNDS == dict(validation=(1400, 1531), test=(11000, 14042))
    assert set(c.DISCIPLINES.values()) == {"STEM", "Humanities", "Social Sciences", "Other"}
    assert len(c.DISCIPLINES) == 57
    runner.assert_identity(c.stamp(c.identity()))
    for key, value in [
        ("random_seed", True),
        ("milestone", "bad"),
        ("task_id", "bad"),
        ("experiment_id", True),
        ("reproducibility_checksum", "bad"),
    ]:
        with pytest.raises(AssertionError):
            runner.assert_identity(c.stamp(c.identity()) | {key: value})


def test_authentication(authority: Any, monkeypatch: pytest.MonkeyPatch) -> None:
    """SCENARIO-V852-MMLU-AUTH-1: authenticate before writing evidence."""
    root, paths, model = authority
    for attr, value in [("SOURCE_SHA256", {}), ("MODEL_SHA256", "bad")]:
        with monkeypatch.context() as m:
            m.setattr(c, attr, value)
            with pytest.raises(c.InputAuthenticationError, match="authentication"):
                c.build(root, root / "bad", paths, model, Tokenizer)
    assert not (root / "bad").exists()


def test_projection_pairing_and_tokens() -> None:
    """SCENARIO-V852-MMLU-AUTH-3: reject malformed rows and freeze distractor ties."""
    row = record(0)
    for change in [
        dict(question=""),
        dict(question=None),
        dict(subject="unknown"),
        dict(choices=None),
        dict(choices=["a"]),
        dict(choices=["a", "", "c", "d"]),
        dict(answer=True),
        dict(answer=4),
        dict(choices=["true"] * 4),
    ]:
        assert c.project([row | change], "validation") == []
    projected = c.project([row], "validation")[0]
    model = Tokenizer(model_path="", vocab_only=True, n_gpu_layers=0, verbose=False)
    paired = c.pair(model, projected)
    assert paired["_variants"][1]["answer"] == "nope"
    assert paired["macro_discipline"] == "STEM"
    for subject, discipline in c.DISCIPLINES.items():
        assert (
            c.project([row | {"subject": subject}], "validation")[0]["macro_discipline"]
            == discipline
        )
    measured = c.measure(model, "q", "true")
    assert (
        measured["tokens_cond"][measured["answer_start"] :]
        == measured["tokens_uncond"][measured["answer_start_uncond"] :]
    )
    with pytest.raises(ValueError, match="token"):
        c.measure(model, "q" * 1024, "true")

    class BadTail(Tokenizer):
        def tokenize(self, text: bytes, **kw: Any) -> list[int]:
            result = super().tokenize(text, **kw)
            if text.startswith(b"Answer:") and text.endswith(b"true"):
                result[-1] += 1
            return result

    with pytest.raises(ValueError, match="slice"):
        c.measure(
            BadTail(model_path="", vocab_only=True, n_gpu_layers=0, verbose=False), "q", "true"
        )


def test_deduplication() -> None:
    """SCENARIO-V852-MMLU-AUTH-2: prefer validation and remove shared twelve-word shingles."""
    phrase = " ".join(f"word{i}" for i in range(14))
    rows = c.project([record(0) | {"question": phrase}], "validation")
    rows += c.project(
        [
            record(0) | {"question": phrase.upper()},
            record(1) | {"question": phrase + " extra"},
            record(2),
        ],
        "test",
    )
    rows.append(rows[0])
    clean, excluded = c.deduplicate(rows)
    assert len(clean) == 2
    assert excluded == dict(duplicate_question=1, cross_split=2)


def test_exposure(authority: Any) -> None:
    """SCENARIO-V852-MMLU-AUTH-2: scan all retained files and reject missing authorities."""
    root, _, _ = authority
    phrase = " ".join(f"unique{i}" for i in range(14))
    rows = c.project([record(0) | {"question": phrase}], "validation")
    path = root / f"results/raw/experiment_{c.PRIOR[0]}_fixture/public_roster.json"
    write_json(
        path,
        dict(rows=[dict(question=phrase.upper(), tokens_cond=[1, 2], empty=[])]),
        immutable=False,
    )
    inv = c.inventory(root, rows)
    assert inv["overlap_question_ids"] == [rows[0]["question_sha256"]]
    assert inv["files_checked"] == 54
    extra = root / f"results/raw/experiment_{c.PRIOR[-1]}_fixture/zz/public_roster.json"
    write_json(extra, dict(rows=[dict(question="unrelated")]))
    assert c.inventory(root, rows)["additional_identical_roster_copies_checked"] == 1
    extra.write_text('{"rows": []}')
    with pytest.raises(ValueError, match="retained"):
        c.inventory(root, rows)
    extra.unlink()
    path.unlink()
    with pytest.raises(ValueError, match="authorit"):
        c.inventory(root, rows)


def test_partition(authority: Any, monkeypatch: pytest.MonkeyPatch) -> None:
    """SCENARIO-V852-MMLU-AUTH-4: enforce unique roles, inclusive bounds, and balance."""
    root, paths, model = authority
    pool, _, excluded = c.admission(root, paths, model, Tokenizer)
    assert len(pool) == 930 and not any(excluded.values())
    assert c.partition(pool) == c.partition(list(reversed(pool)))
    selected = c.partition(pool)
    for role, count in c.ROLES.items():
        rows = [r for r in selected if r["static_role"] == role]
        assert len(rows) == count and sum(r["_label"] for r in rows) == count // 2
        assert {r["source_split"] for r in rows} == {"test" if role == "TEST300" else "validation"}
    assert len({r["question_sha256"] for r in selected}) == 900
    assert {s: sum(r["shard"] == s for r in selected) for s in "abc"} == dict(a=300, b=300, c=300)
    for bad in (pool + [pool[0]], [pool[0] | {"source_split": "train"}]):
        with pytest.raises(ValueError):
            c.partition(bad)
    monkeypatch.setattr(c, "BOUNDS", dict(validation=(1400, 1531), test=(11000, 14042)))
    for split, (lower, upper) in c.BOUNDS.items():
        for n in (lower - 1, lower, upper, upper + 1):
            counts = dict(validation=1400, test=11000) | {split: n}
            candidates = [
                pool[0] | dict(question_sha256=f"{s}-{i}", source_split=s)
                for s, size in counts.items()
                for i in range(size)
            ]
            if n in (lower - 1, upper + 1):
                with pytest.raises(ValueError, match="range"):
                    c.partition(candidates)
            else:
                assert len(c.partition(candidates)) == 900


def test_build_and_replay(authority: Any, monkeypatch: pytest.MonkeyPatch) -> None:
    """SCENARIO-V852-MMLU-AUTH-5: replay without reading TEST labels."""
    root, paths, model = authority
    work = c.build(root, root / "seal", paths, model, Tokenizer)
    vault = Path(work["evaluator_vault_reference"]["path"])
    original = Path.open

    def guard(path: Path, *args: Any, **kw: Any) -> Any:
        assert path != vault, "vault must stay unopened"
        return original(path, *args, **kw)

    monkeypatch.setattr(Path, "open", guard)
    assert c.verify_work(work, Tokenizer)
    assert work["milestone"] == "2026.12.852"
    assert work["task_id"] == "exp10118-mmlu-cohort-authority"
    assert work["experiment_id"] == 10118
    assert type(work["random_seed"]) is int and work["random_seed"] == 10118
    assert re.fullmatch(r"sha256:[0-9a-f]{64}", work["reproducibility_checksum"])
    assert work["total_item_count"] == work["unique_question_count"] == 900
    assert work["official_test_admitted_count"] == 300
    assert work["prior_rosters_checked"] == 54
    assert work["prior_exposure_overlap_count"] == work["cross_split_overlap_count"] == 0
    assert work["evaluator_vault_unopened"] is True
    assert work["roles_sealed_timestamp_ns"] < work["label_materialization_timestamp_ns"]
    assert work["role_class_counts"] == {
        r: dict(faith=n // 2, hallu=n // 2) for r, n in c.ROLES.items()
    }
    assert len(json.dumps(work).encode()) < 10_000_000
    public = read_reference(work["public_roster_reference"])["rows"]
    assert not any("label" in r or "_faithful" in r for r in public)
    for key, value in [
        ("total_item_count", 1),
        ("evaluator_vault_unopened", False),
        ("vault_metadata", {}),
        ("target_model", {}),
        ("roles_sealed_before_label_access", False),
    ]:
        with pytest.raises(ValueError):
            c.verify_work(c.stamp(work | {key: value}), Tokenizer)
    with pytest.raises(ValueError, match="checksum"):
        c.verify_work(work | {"random_seed": 1}, Tokenizer)
    for change in ({"private_label": 1}, {"selection_order": -1}, {"tokens_cond": []}):
        bad = deepcopy(public)
        bad[0].update(change)
        with pytest.raises(ValueError):
            c.validate_public(bad)
    with pytest.raises(ValueError):
        c.validate_public(public[:-1])
    read = c.read_reference

    def bad_shard(ref: Any) -> Any:
        if ref == work["shard_roster_references"]["a"]:
            return c.stamp(c.envelope(work["model_reference"]) | {"rows": []})
        return read(ref)

    monkeypatch.setattr(c, "read_reference", bad_shard)
    with pytest.raises(ValueError, match="shard"):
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
    """SCENARIO-V852-MMLU-AUTH-6: use one check for all four severity branches."""
    path = tmp_path / "report.json"
    path.write_text(
        json.dumps(dict(reports=[dict(loaded=True, max_severity=severity, flags=flags)]))
    )
    receipt = dict(stdout_path=str(path), timed_out=False, exit_code=0)
    assert runner.verifier_check(receipt)["passed"] is passed
    assert not runner.verifier_check(receipt | {"timed_out": True})["passed"]
    for text in ("{}", '{"reports": [{"loaded": true, "max_severity": "bad", "flags": []}]}'):
        path.write_text(text)
        assert not runner.verifier_check(receipt)["passed"]


def test_runner(authority: Any, monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """SCENARIO-V852-MMLU-AUTH-6: health failures never change successful owned gates."""
    root, paths, model = authority
    build = c.build
    monkeypatch.setattr(c, "build", lambda *a: build(root, a[1], paths, model, Tokenizer))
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
        runner.main(["--date", "20261212", "--raw", str(tmp_path / "run"), "--output", str(output)])
        == 0
    )
    artifact = json.loads(output.read_text())
    runner.assert_identity(artifact)
    assert artifact["owned_statement_coverage"]["percent_covered"] == 100.0
    assert artifact["mmlu_cohort_authority_ready_score"] == 1
    assert artifact["health_run"]["affects_gate"] is False
    assert artifact["health_run"]["failed"] == ["repository_health"]
    assert artifact["health_run"]["timeouts"] == ["historical_e2e"]
    assert isinstance(artifact["phase_timings_s"], dict)
    assert any(name == "mypy" and "--strict" in argv for name, argv in calls)
    assert len(output.read_bytes()) < 10_000_000
    lint = subprocess.run(
        [
            sys.executable,
            str(ROOT / "scripts/verdict_row_consistency_lint.py"),
            "--strict",
            str(output),
        ],
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert lint.returncode == 0, lint.stdout + lint.stderr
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
    """SCENARIO-V852-MMLU-AUTH-6: retain real subprocess receipts and all statement counts."""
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


def test_exclusions_and_heartbeats(authority: Any, monkeypatch: pytest.MonkeyPatch) -> None:
    """SCENARIO-V852-MMLU-AUTH-1: count exclusions and emit loop progress."""
    from itertools import count
    from types import SimpleNamespace

    root, paths, model = authority
    ticks = count(0, 61)
    monkeypatch.setattr(c, "time", SimpleNamespace(monotonic=lambda: next(ticks)))
    pair = c.pair

    def reject(model: Any, row: Any) -> Any:
        if row["source_row_id"] == "validation:0":
            raise ValueError("overflow")
        return pair(model, row)

    monkeypatch.setattr(c, "pair", reject)
    _, _, excluded = c.admission(root, paths, model, Tokenizer)
    assert excluded["tokens"] == 1
    phrase = " ".join(f"unique{i}" for i in range(14))
    rows = [record(i) | {"question": phrase if i == 0 else f"question {i}"} for i in range(620)]
    pq.write_table(pa.Table.from_pylist(rows), paths["validation"])
    monkeypatch.setattr(c, "SOURCE_SHA256", {k: reference(v)["sha256"] for k, v in paths.items()})
    write_json(
        root / f"results/raw/experiment_{c.PRIOR[0]}_fixture/public_roster.json",
        dict(rows=[dict(question=phrase)]),
        immutable=False,
    )
    _, _, excluded = c.admission(root, paths, model, Tokenizer)
    assert excluded["shingle_overlap"] == 1


def test_outside_replay(authority: Any, monkeypatch: pytest.MonkeyPatch) -> None:
    """SCENARIO-V852-MMLU-AUTH-5: run a real isolated child and reject vault metadata drift."""
    root, paths, model = authority
    work = c.build(root, root / "isolated", paths, model, Tokenizer)
    work_path = root / "work.json"
    write_json(work_path, work)
    program = """import sys, json, runpy
from pathlib import Path
sys.path.insert(0, sys.argv[1])
from carnot.reporting import mmlu_cohort_authority_10118 as c
work=json.loads(Path(sys.argv[3]).read_text())
c.SOURCE_SHA256={k:v['sha256'] for k,v in work['source_references'].items()}
c.MODEL_SHA256=work['model_reference']['sha256']
c.BOUNDS=dict(validation=(600,650),test=(300,350))
factory=runpy.run_path(sys.argv[2])['Tokenizer']
vault=Path(work['evaluator_vault_reference']['path'])
original=Path.open
def guard(path,*a,**kw):
    assert path != vault, 'vault must remain unopened'
    return original(path,*a,**kw)
Path.open=guard
assert c.verify_work(work,factory)
"""
    c.progress("test_cold_child_before")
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
    c.progress("test_cold_child_after")
    assert result.returncode == 0, result.stderr
    Path(work["evaluator_vault_reference"]["path"]).chmod(0o600)
    with pytest.raises(ValueError, match="vault"):
        c.verify_work(work, Tokenizer)
