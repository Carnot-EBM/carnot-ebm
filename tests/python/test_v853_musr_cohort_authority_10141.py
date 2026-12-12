"""REQ-V853-MUSR-AUTH-1 through REQ-V853-MUSR-AUTH-6."""

from __future__ import annotations

from copy import deepcopy
import csv
import importlib.util
from itertools import count as ticks_from
import json
from pathlib import Path
import re
import runpy
import subprocess
import sys
from types import SimpleNamespace
from typing import Any

import pytest

from carnot.reporting import musr_cohort_authority_10141 as c
from carnot.reporting.halueval_general_cohort_9763 import read_reference, reference, write_json
from carnot.reporting.mmlu_cohort_authority_10118 import measure, pair

ROOT = Path(__file__).resolve().parents[2]
SCRIPT = ROOT / "scripts/experiments/experiment_10141_v853_musr_cohort_authority.py"
spec = importlib.util.spec_from_file_location("runner10141", SCRIPT)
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


def record(i: int, subtask: str = "team_allocation") -> dict[str, str]:
    return dict(
        narrative=f"Unique {subtask} narrative {i}.",
        question="Who wins?",
        choices="['true', 'nope', 'longer wrong']",
        answer_index="0",
        answer_choice="true",
    )


@pytest.fixture
def authority(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Any:
    paths = {k: tmp_path / f"{k}.csv" for k in c.SOURCE_SHA256}
    for subtask, path in paths.items():
        rows = [
            record(i, subtask)
            for i in range(
                dict(team_allocation=250, object_placements=40, murder_mystery=22)[subtask]
            )
        ]
        with path.open("w") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
    model = tmp_path / "vocab.gguf"
    model.write_bytes(b"fixture vocabulary")
    monkeypatch.setattr(c, "SOURCE_SHA256", {k: reference(v)["sha256"] for k, v in paths.items()})
    monkeypatch.setattr(c, "MODEL_SHA256", reference(model)["sha256"])
    for number in c.PRIOR:
        write_json(
            tmp_path / f"results/raw/experiment_{number}_fixture/public_roster.json",
            dict(rows=[dict(question="unrelated")]),
        )
    for i in range(21):
        write_json(
            tmp_path
            / f"results/raw/experiment_{c.PRIOR[-1]}_fixture/copy{i:02}/public_roster.json",
            dict(rows=[dict(question="unrelated")]),
        )
    return tmp_path, paths, model


def test_identity() -> None:
    """SCENARIO-V853-MUSR-AUTH-6: bind the task and source bytes."""
    ident = c.identity()
    assert ident["milestone"] == "2026.12.853"
    assert ident["task_id"] == "exp10141-musr-cohort-authority"
    assert ident["experiment_id"] == 10141
    assert type(ident["random_seed"]) is int and ident["random_seed"] == 10141
    assert ident["gate_policy"] == "current_milestone_only_v1"
    assert c.SOURCE_SHA256 == dict(
        team_allocation="sha256:ddbef3bb61857a7cc3b73db62fac4605679e1b7ff4357d57fdfcf91f7caaa1f8",
        object_placements="sha256:98cd17d2c9ea53664e274365e901c90dfcaa40d17547dfbd369f1cd26fd2a81c",
        murder_mystery="sha256:ce19b6dc0b953f698e79528c72705804bc97e772a4303734808971f63ce233a7",
    )
    assert len(c.PRIOR) == 35
    assert c.protocol()["token_budget"] == 1024
    assert c.protocol()["zero_shift_c2_k"] == 1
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


def test_projection_and_pairing() -> None:
    """SCENARIO-V853-MUSR-AUTH-1: reject invalid source keys and token slices."""
    row = record(0)
    for change in [
        dict(narrative=""),
        dict(question=""),
        dict(choices="broken"),
        dict(choices="{}"),
        dict(choices="['true', '']"),
        dict(answer_index="bad"),
        dict(answer_index="9"),
        dict(answer_choice="wrong"),
        dict(choices="['true', 'true']"),
    ]:
        assert c.project([row | change], "team_allocation") == []
    projected = c.project([row], "team_allocation")[0]
    model = Tokenizer(model_path="", vocab_only=True, n_gpu_layers=0, verbose=False)
    assert pair(model, projected)["_variants"][1]["answer"] == "nope"
    with pytest.raises(ValueError):
        measure(model, "x" * 1024, "true")
    duplicate = projected | {"source_row_id": "team_allocation:1", "_source_index": 1}
    clean, excluded = c.deduplicate([duplicate, projected])
    assert clean == [projected] and excluded == 1


def test_admission_and_exposure(authority: Any, monkeypatch: pytest.MonkeyPatch) -> None:
    """SCENARIO-V853-MUSR-AUTH-2: scan every retained roster and exclude hits."""
    root, paths, model = authority
    for attr, value in [("SOURCE_SHA256", {}), ("MODEL_SHA256", "bad")]:
        with monkeypatch.context() as m:
            m.setattr(c, attr, value)
            with pytest.raises(c.InputAuthenticationError):
                c.build(root, root / "bad", paths, model, Tokenizer)
    assert not (root / "bad").exists()
    phrase = " ".join(f"unique{i}" for i in range(14))
    rows = c.project([record(0) | {"narrative": phrase}], "team_allocation")
    path = root / f"results/raw/experiment_{c.PRIOR[0]}_fixture/public_roster.json"
    write_json(
        path,
        dict(rows=[dict(question=phrase.upper(), tokens_cond=[1, 2], empty=[])]),
        immutable=False,
    )
    assert c.inventory(root, rows)["overlap_narrative_ids"] == [rows[0]["narrative_sha256"]]
    path.unlink()
    with pytest.raises(ValueError, match="roster"):
        c.inventory(root, rows)
    write_json(path, dict(rows=[dict(question="unrelated")]))
    ticks = ticks_from(0, 61)
    monkeypatch.setattr(c, "time", SimpleNamespace(monotonic=lambda: next(ticks)))
    original_pair = c.pair

    def reject(model: Any, row: Any) -> Any:
        if row["source_row_id"] == "team_allocation:0":
            raise ValueError("overflow")
        return original_pair(model, row)

    monkeypatch.setattr(c, "pair", reject)
    _, _, excluded = c.admission(root, paths, model, Tokenizer)
    assert excluded["tokens"] == 1
    original_inventory = c.inventory
    monkeypatch.setattr(
        c,
        "inventory",
        lambda root, rows: (
            original_inventory(root, rows)
            | {"overlap_narrative_ids": [rows[0]["narrative_sha256"]]}
        ),
    )
    _, _, excluded = c.admission(root, paths, model, Tokenizer)
    assert excluded["shingle_overlap"] == 1


def test_partition(authority: Any) -> None:
    """SCENARIO-V853-MUSR-AUTH-3: balance each role and subtask."""
    root, paths, model = authority
    pool, _, _ = c.admission(root, paths, model, Tokenizer)
    selected = c.partition(pool)
    assert selected == c.partition(list(reversed(pool)))
    assert len({r["narrative_sha256"] for r in selected}) == 300
    for role, quotas in c.QUOTAS.items():
        for subtask, count in quotas.items():
            rows = [r for r in selected if r["static_role"] == role and r["subtask"] == subtask]
            assert len(rows) == count and sum(r["_label"] for r in rows) == count // 2
    for bad in (pool + [pool[0]], pool[:1]):
        with pytest.raises(ValueError):
            c.partition(bad)


def test_build_and_replay(authority: Any, monkeypatch: pytest.MonkeyPatch) -> None:
    """SCENARIO-V853-MUSR-AUTH-4: keep the TEST vault unopened during replay."""
    root, paths, model = authority
    work = c.build(root, root / "seal", paths, model, Tokenizer)
    vault = Path(work["evaluator_vault_reference"]["path"])
    original = Path.open

    def guard(path: Path, *args: Any, **kw: Any) -> Any:
        assert path != vault, "vault must stay unopened"
        return original(path, *args, **kw)

    monkeypatch.setattr(Path, "open", guard)
    assert c.verify_work(work, Tokenizer)
    assert work["milestone"] == "2026.12.853"
    assert work["task_id"] == "exp10141-musr-cohort-authority"
    assert work["experiment_id"] == 10141
    assert type(work["random_seed"]) is int
    assert re.fullmatch(r"sha256:[0-9a-f]{64}", work["reproducibility_checksum"])
    assert work["total_item_count"] == work["unique_narrative_count"] == 300
    assert work["prior_rosters_checked"] == 56
    assert work["prior_exposure_overlap_count"] == 0
    assert work["evaluator_vault_unopened"] is True
    assert work["pretraining_exposure_status"] == "unknown"
    assert work["forward_passes"] == 0 and work["generated_tokens"] == 0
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
        if ref == work["shard_roster_reference"]:
            return {}
        return read(ref)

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
    """SCENARIO-V853-MUSR-AUTH-6: accept info flags with exit code one."""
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
    """SCENARIO-V853-MUSR-AUTH-6: keep health failures outside owned gates."""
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
    assert runner.main(["--raw", str(tmp_path / "run"), "--output", str(output)]) == 0
    artifact = json.loads(output.read_text())
    runner.assert_identity(artifact)
    assert artifact["owned_statement_coverage"]["percent_covered"] == 100.0
    assert artifact["musr_cohort_authority_ready_score"] == 1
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
    """SCENARIO-V853-MUSR-AUTH-6: count all owned statements with no exclusions."""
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
