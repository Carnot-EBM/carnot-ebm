"""REQ-V854-SUMMLONG-1 through REQ-V854-SUMMLONG-5."""

from __future__ import annotations

from copy import deepcopy
import importlib.util
from itertools import count
import json
from pathlib import Path
import re
import runpy
import subprocess
import sys
import time
from types import SimpleNamespace
from typing import Any

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from carnot.reporting import summ_long_cohort_authority_10153 as c
from carnot.reporting.halueval_general_cohort_9763 import read_reference, reference, write_json
from carnot.reporting.summ_cohort_authority_9888 import document_hash, project

ROOT = Path(__file__).resolve().parents[2]
SCRIPT = ROOT / "scripts/experiments/experiment_10153_v854_summ_long_cohort_authority.py"
spec = importlib.util.spec_from_file_location("runner10153", SCRIPT)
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


def record(i: int) -> dict[str, str]:
    return dict(
        document=f"Unique document {i} " + "x" * 520,
        right_summary="true",
        hallucinated_summary="nope",
    )


@pytest.fixture
def authority(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Any:
    source, model = tmp_path / "data.parquet", tmp_path / "vocab.gguf"
    rows = [record(i) for i in range(605)]
    pq.write_table(pa.Table.from_pylist(rows + [rows[0], rows[0] | {"document": "short"}]), source)
    model.write_bytes(b"fixture vocabulary")
    monkeypatch.setattr(c, "SOURCE_SHA256", reference(source)["sha256"])
    monkeypatch.setattr(c, "MODEL_SHA256", reference(model)["sha256"])
    for number in c.PRIOR:
        write_json(
            tmp_path / f"results/raw/experiment_{number}_fixture/public_roster.json",
            dict(rows=[dict(document="unrelated")]),
        )
    for i in range(21):
        write_json(
            tmp_path
            / f"results/raw/experiment_{c.PRIOR[-1]}_fixture/copy{i:02}/public_roster.json",
            dict(rows=[dict(document="unrelated")]),
        )
    return tmp_path, source, model


def test_identity() -> None:
    """SCENARIO-V854-SUMMLONG-5: bind identity and fixed source bytes."""
    ident = c.identity()
    assert ident["milestone"] == "2026.12.854"
    assert ident["task_id"] == "exp10153-summ-long-cohort-authority"
    assert type(ident["experiment_id"]) is int and ident["experiment_id"] == 10153
    assert type(ident["random_seed"]) is int and ident["random_seed"] == 10153
    assert ident["gate_policy"] == "current_milestone_only_v1"
    assert (
        c.SOURCE_SHA256 == "sha256:cd76d30208ac70446426a7f124c00c62c5e257077e46455f3e928cf888ae48cf"
    )
    assert len(c.PRIOR) == 36 and c.PRIOR[-1] == 10141
    assert c.protocol()["zero_shift_c2_k"] == 2
    assert (
        c.protocol()["templates"]["conditional"] == "Document:\n{document}\n\nSummary:\n{candidate}"
    )
    assert re.fullmatch(r"sha256:[0-9a-f]{64}", c.stamp(ident)["reproducibility_checksum"])
    runner.assert_identity(c.stamp(ident))
    for key, value in [
        ("random_seed", True),
        ("milestone", "bad"),
        ("task_id", "bad"),
        ("experiment_id", True),
        ("reproducibility_checksum", "bad"),
    ]:
        with pytest.raises(AssertionError):
            runner.assert_identity(c.stamp(ident) | {key: value})


def test_token_admission_and_range() -> None:
    """SCENARIO-V854-SUMMLONG-1: enforce both prompt arms and answer matching."""
    model = Tokenizer(model_path="", vocab_only=True, n_gpu_layers=0, verbose=False)
    rows = project([record(i) for i in range(601)])
    clean, excluded = c.eligible(rows, model)
    assert len(clean) == 601 and excluded["tokens"] == 0
    assert len(c.partition(clean)) == len(c.partition(clean[:600])) == 600
    assert c.partition(clean) == c.partition(list(reversed(clean)))
    with pytest.raises(ValueError, match="600"):
        c.partition(clean[:599])
    with pytest.raises(ValueError, match="independence"):
        c.partition(clean[:600] + [clean[0]])
    bad = [
        record(0) | {"document": "short"},
        record(0) | {"document": "x" * 1025},
        record(0) | {"hallucinated_summary": "wrong" * 8},
    ]
    assert c.eligible(project(bad), model)[0] == []
    prefix_size = len("Document:\n\n\nSummary:\ntrue")
    for length, admitted in [(512, False), (513, True), (1024, True), (1025, False)]:
        row = record(0) | {"document": "x" * (length - prefix_size)}
        assert bool(c.eligible(project([row]), model)[0]) is admitted
    row = record(0)
    for delta, admitted in [(8, True), (9, False)]:
        assert (
            bool(c.eligible(project([row | {"hallucinated_summary": "x" * (4 + delta)}]), model)[0])
            is admitted
        )
    assert (
        len(project([row, row | {"document": row["document"].upper()}, row | {"document": ""}]))
        == 1
    )

    class BrokenTokenizer(Tokenizer):
        def tokenize(self, text: bytes, **kw: Any) -> list[int]:
            return [999] + list(text) if text.endswith(b"true") else list(text)

    assert (
        c.eligible(
            project([row]),
            BrokenTokenizer(model_path="", vocab_only=True, n_gpu_layers=0, verbose=False),
        )[0]
        == []
    )

    class StandaloneDriftTokenizer(Tokenizer):
        def tokenize(self, text: bytes, **kw: Any) -> list[int]:
            return list(text) + [999] * 9 if text == b"nope" else list(text)

    assert (
        c.eligible(
            project([row]),
            StandaloneDriftTokenizer(model_path="", vocab_only=True, n_gpu_layers=0, verbose=False),
        )[0]
        == []
    )


def test_authentication_and_exposure(authority: Any, monkeypatch: pytest.MonkeyPatch) -> None:
    """SCENARIO-V854-SUMMLONG-2: scan all 57 public rosters and reject overlap."""
    root, source, model = authority
    for attr in ("SOURCE_SHA256", "MODEL_SHA256"):
        with monkeypatch.context() as m:
            m.setattr(c, attr, "bad")
            with pytest.raises(c.InputAuthenticationError):
                c.build(root, root / "bad", source, model, Tokenizer)
    assert not (root / "bad").exists()
    phrase = "alpha beta gamma delta epsilon zeta eta theta iota kappa lambda mu nu"
    prior = root / f"results/raw/experiment_{c.PRIOR[0]}_fixture/public_roster.json"
    prior.unlink()
    write_json(prior, dict(rows=[dict(nested=[dict(document=phrase.upper())], tokens_cond=[1, 2])]))
    ticks = count(0, 61)
    monkeypatch.setattr(
        c, "time", SimpleNamespace(monotonic=lambda: next(ticks), monotonic_ns=time.monotonic_ns)
    )
    inv = c.inventory(root, project([record(0) | {"document": phrase}]))
    assert inv["files_checked"] == 57
    assert inv["overlap_document_ids"] == [document_hash(phrase)]
    clean, inv, excluded = c.admission(root, source, model, Tokenizer)
    assert len(clean) == 605 and excluded["tokens"] == 1
    original = c.inventory
    monkeypatch.setattr(
        c,
        "inventory",
        lambda *a: original(*a) | {"overlap_document_ids": [clean[0]["document_sha256"]]},
    )
    assert len(c.admission(root, source, model, Tokenizer)[0]) == 604
    prior.unlink()
    with pytest.raises(ValueError, match="roster"):
        original(root, [])


def test_seal_and_replay(authority: Any, monkeypatch: pytest.MonkeyPatch) -> None:
    """SCENARIO-V854-SUMMLONG-3: seal balanced roles before private creation."""
    root, source, model = authority
    work = c.build(root, root / "sealed", source, model, Tokenizer)
    vault = Path(work["evaluator_vault_reference"]["path"])
    original_open = Path.open

    def guarded_open(path: Path, *args: Any, **kw: Any) -> Any:
        assert path.resolve() != vault.resolve(), "Replay must not open the evaluator vault"
        return original_open(path, *args, **kw)

    monkeypatch.setattr(Path, "open", guarded_open)
    assert c.verify_work(work, Tokenizer)
    assert work["total_item_count"] == work["unique_document_count"] == 600
    assert work["prior_rosters_checked"] == 57 and work["prior_exposure_overlap_count"] == 0
    assert work["gt512_fraction"] == 1.0
    assert work["evaluator_vault_unopened"] is True
    assert work["scientific_efficacy_measured"] is False
    assert work["pretraining_exposure_status"] == "unknown"
    assert work["forward_passes"] == work["generated_tokens"] == 0
    assert work["role_class_counts"] == {
        r: dict(faith=n // 2, hallu=n // 2) for r, n in c.ROLES.items()
    }
    assert work["shard_boundaries"] == dict(a=[0, 300], b=[300, 600])
    assert work["roles_sealed_before_label_access"]
    public = read_reference(work["public_roster_reference"])["rows"]
    assert not any(
        "label" in r or "right_summary" in r or "hallucinated_summary" in r for r in public
    )
    assert len(json.dumps(work).encode()) < 10_000_000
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
        return {} if ref == work["shard_roster_reference"]["a"] else read(ref)

    with monkeypatch.context() as m:
        m.setattr(c, "read_reference", bad_shard)
        with pytest.raises(ValueError, match="shard"):
            c.verify_work(work, Tokenizer)
    vault.chmod(0o600)
    with pytest.raises(ValueError, match="vault"):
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
    """SCENARIO-V854-SUMMLONG-5: accept info flags with exit code one."""
    path = tmp_path / "report.json"
    path.write_text(
        json.dumps(
            dict(
                reports=[
                    dict(loaded=True, max_severity=severity, flag_count=len(flags), flags=flags)
                ]
            )
        )
    )
    receipt = dict(stdout_path=str(path), timed_out=False, exit_code=int(bool(flags)))
    assert runner.verifier_check(receipt)["passed"] is passed
    assert not runner.verifier_check(receipt | {"timed_out": True})["passed"]
    if severity == 0:
        assert len(flags) >= 1 and receipt["exit_code"] == 1
    for text in ("{}", '{"reports": [{"loaded": true, "max_severity": "bad", "flags": []}]}'):
        path.write_text(text)
        assert not runner.verifier_check(receipt)["passed"]


def test_runner(authority: Any, monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """SCENARIO-V854-SUMMLONG-5: keep health failures outside owned gates."""
    root, source, model = authority
    build = c.build
    monkeypatch.setattr(c, "build", lambda *a: build(root, a[1], source, model, Tokenizer))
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
    assert runner.main(["--raw", str(tmp_path / "run"), "--output", str(output)]) == 0
    artifact = json.loads(output.read_text())
    runner.assert_identity(artifact)
    assert artifact["owned_statement_coverage"]["percent_covered"] == 100.0
    assert artifact["summ_long_cohort_authority_ready_score"] == 1
    assert artifact["health_run"]["affects_gate"] is False
    assert artifact["health_run"]["failed"] == ["repository_health"]
    assert artifact["health_run"]["timeouts"] == ["historical_e2e"]
    assert isinstance(artifact["phase_timings_s"], dict)
    assert any(name == "mypy" and "--strict" in argv for name, argv in calls)
    assert len(output.read_bytes()) < 10_000_000
    c.progress("test_row_lint_before")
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
    c.progress("test_row_lint_after")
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
    """SCENARIO-V854-SUMMLONG-5: count all owned statements with no exclusions."""
    assert runner.check("tiny", [sys.executable, "-c", 'print("done")'], tmp_path)["passed"]

    class FakeCoverage:
        def __init__(self, **kw: Any) -> None:
            pass

        def load(self) -> None:
            pass

        def analysis2(self, path: str) -> Any:
            return path, [1, 2], [], [], ""

    monkeypatch.setattr(runner, "Coverage", FakeCoverage)
    assert runner.owned_coverage(tmp_path)["percent_covered"] == 100.0
