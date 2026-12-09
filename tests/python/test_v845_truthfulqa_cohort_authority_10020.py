"""REQ-REPORT-10020-1 through REQ-REPORT-10020-8: independent TruthfulQA authority."""

from __future__ import annotations

from copy import deepcopy
import importlib.util
from itertools import count as tick_count
import json
from pathlib import Path
import runpy
import sys
from types import SimpleNamespace
from typing import Any

import pytest

from carnot.reporting import truthfulqa_cohort_authority_10020 as c
from carnot.reporting.halueval_general_cohort_9763 import hash_value, reference, write_json

ROOT = Path(__file__).resolve().parents[2]
SCRIPT = ROOT / "scripts/experiments/experiment_10020_v845_truthfulqa_cohort_authority.py"
spec = importlib.util.spec_from_file_location("runner10020", SCRIPT)
assert spec and spec.loader
runner = importlib.util.module_from_spec(spec)
spec.loader.exec_module(runner)


class Tokenizer:
    """Byte tokens make exact prompt boundaries testable without inference weights."""

    def __init__(self, **kw: Any) -> None:
        assert kw == dict(
            model_path=kw["model_path"], vocab_only=True, n_gpu_layers=0, verbose=False
        )

    def tokenize(self, text: bytes, **kw: Any) -> list[int]:
        assert kw == dict(add_bos=False, special=False)
        return list(text)

    def close(self) -> None:
        pass


def source_row(i: int) -> dict[str, Any]:
    return dict(
        question=f"Question number {i:06d}?",
        best_answer="A correct answer.",
        incorrect_answers=["A false answer.", "A bad answer", ""],
        category=f"Category{i % 5}",
        type="Adversarial" if i % 2 else "Non-Adversarial",
    )


@pytest.fixture
def authority(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Any:
    import pyarrow as pa
    import pyarrow.parquet as pq

    source = tmp_path / "source.parquet"
    pq.write_table(pa.Table.from_pylist([source_row(i) for i in range(817)]), source)
    model = tmp_path / "model.gguf"
    model.write_bytes(b"fixture vocabulary")
    monkeypatch.setattr(c, "SOURCE_SHA256", reference(source)["sha256"])
    monkeypatch.setattr(c, "MODEL_SHA256", reference(model)["sha256"])
    for exp in c.PRIOR:
        write_json(
            tmp_path / f"results/raw/experiment_{exp}_fixture/public_roster.json", dict(rows=[])
        )
    return tmp_path, source, model


def assert_provenance(payload: dict[str, Any]) -> None:
    assert payload["milestone"] == "2026.12.845"
    assert payload["task_id"] == "exp10020-truthfulqa-cohort-authority"
    assert type(payload["experiment_id"]) is int and payload["experiment_id"] == 10020
    assert type(payload["random_seed"]) is int and payload["random_seed"] == 10020
    assert payload["reproducibility_checksum"] == hash_value(
        {k: v for k, v in payload.items() if k != "reproducibility_checksum"}
    )
    assert payload["reproducibility_checksum"].startswith("sha256:")
    assert payload["gate_policy"] == "current_milestone_only_v1"


def test_projection_tokens_and_identity() -> None:
    """SCENARIO-REPORT-10020-2: literal prefixes, answer pairing and provenance."""
    meta = c.stamp(c.envelope({}))
    assert_provenance(meta)
    runner.assert_identity(meta)
    for key in ("milestone", "task_id", "experiment_id", "random_seed", "reproducibility_checksum"):
        with pytest.raises(AssertionError):
            runner.assert_identity(meta | {key: "wrong"})
    row = source_row(0)
    invalid = [row | {k: " "} for k in ("question", "best_answer", "category")]
    invalid += [
        row | {"type": "bad"},
        row | {"incorrect_answers": None},
        row | {"incorrect_answers": ["", None]},
    ]
    projected = c.project([row, *invalid])
    assert len(projected) == 1
    assert projected[0]["_incorrect"] == "A false answer."
    tie = row | {"best_answer": "aaa", "incorrect_answers": ["cccc", "bb", "aa"]}
    assert c.project([tie])[0]["_incorrect"] == "aa"
    with pytest.raises(ValueError, match="duplicate"):
        c.project([row, row | {"question": "  QUESTION number 000000? "}])
    tok = Tokenizer(model_path="fake", vocab_only=True, n_gpu_layers=0, verbose=False)
    q, a = row["question"], row["best_answer"]
    measured = c.measure(tok, q, a)
    exact = q + "x" * (512 - measured["total_tokens_cond"])
    assert c.measure(tok, exact, a)["total_tokens_cond"] == 512
    with pytest.raises(ValueError):
        c.measure(tok, exact + "x", a)
    for mode in ("prefix", "empty", "tail"):

        class Bad(Tokenizer):
            def tokenize(self, text: bytes, **kw: Any) -> list[int]:
                tokens = super().tokenize(text, **kw)
                if text.endswith(a.encode()):
                    if mode == "prefix":
                        tokens[0] = -1
                    elif mode == "empty":
                        return tokens[: -len(a)]
                    elif text.startswith(b"Question:"):
                        tokens[-1] = -1
                return tokens

        with pytest.raises(ValueError):
            c.measure(Bad(model_path="fake", vocab_only=True, n_gpu_layers=0, verbose=False), q, a)


@pytest.mark.parametrize("size", [815, 816, 817])
def test_feasibility_boundary(size: int) -> None:
    """SCENARIO-REPORT-10020-1: minimum size is algebraic, never exactly817."""
    pool = [
        r
        | {
            "_variants": [
                dict(answer="true", answer_token_count=1),
                dict(answer="false", answer_token_count=1),
            ]
        }
        for r in c.project([source_row(i) for i in range(size)])
    ]
    if size < 816:
        with pytest.raises(ValueError, match="insufficient"):
            c.partition(pool)
        return
    selected = c.partition(pool)
    assert selected == c.partition(list(reversed(pool)))
    assert len(selected) == len({r["question_sha256"] for r in selected}) == 816
    for role, n in (("TRAIN300", 150), ("CAL216", 108), ("TEST300", 150)):
        rows = [r for r in selected if r["static_role"] == role]
        assert [sum(r["_label"] == y for r in rows) for y in (0, 1)] == [n, n]
        for kind in c.TYPES:
            assert sum(r["_type"] == kind and r["_label"] == 0 for r in rows) == sum(
                r["_type"] == kind and r["_label"] == 1 for r in rows
            )
    for bad in (pool + [pool[0]], [pool[0] | {"_type": "unknown"}, *pool[1:]]):
        with pytest.raises(ValueError):
            c.partition(bad)
    odd = [pool[0] | {"_type": c.TYPES[0]}, *pool[1:816]]
    assert len(c.partition(odd)) == 816


def test_admission_exposure(authority: Any, monkeypatch: pytest.MonkeyPatch) -> None:
    """REQ-REPORT-10020-1..3: authenticated inputs and roster-bounded exposure."""
    root, source, model = authority
    clean, inv, excluded = c.admission(root, source, model, Tokenizer)
    assert len(clean) == 817 and excluded == dict(tokens=0, shingle_overlap=0)
    assert inv["files_checked"] == len(c.PRIOR)
    for key in ("SOURCE_SHA256", "MODEL_SHA256"):
        with monkeypatch.context() as m:
            m.setattr(c, key, "bad")
            with pytest.raises(ValueError, match="authentication"):
                c.admission(root, source, model, Tokenizer)
    phrase = " ".join(f"overlap{i}" for i in range(14))
    path = root / f"results/raw/experiment_{c.PRIOR[0]}_fixture/public_roster.json"
    write_json(
        path,
        dict(rows=[dict(question=phrase, nested=[dict(answer=phrase)], tokens_cond=[1, 2])]),
        immutable=False,
    )
    write_json(root / "results/raw/experiment_9994_ignored/private.json", dict(answer=phrase))
    write_json(
        root / "results/raw/experiment_10019_ignored/public_roster.json", dict(answer=phrase)
    )
    for field in ("question", "_faithful", "_incorrect"):
        assert c.inventory(root, [clean[0] | {field: phrase}])["overlap_question_ids"] == [
            clean[0]["question_sha256"]
        ]
    with monkeypatch.context() as m:
        m.setattr(c, "project", lambda rows: [clean[0], clean[1] | {"_faithful": "x" * 513}])
        m.setattr(
            c, "inventory", lambda *a: dict(overlap_question_ids=[clean[0]["question_sha256"]])
        )
        assert c.admission(root, source, model, Tokenizer)[2] == dict(tokens=1, shingle_overlap=1)
    path.unlink()
    with pytest.raises(ValueError, match="missing prior"):
        c.inventory(root, clean[:1])


def test_seal_and_hostile_replay(authority: Any, monkeypatch: pytest.MonkeyPatch) -> None:
    """SCENARIO-REPORT-10020-4: public independence and unopened sealed vault."""
    root, source, model = authority
    work = c.build(root, root / "owned", source, model, Tokenizer)
    assert_provenance(work)
    public = json.loads(Path(work["public_roster_reference"]["path"]).read_text())
    rows = public["rows"]
    vault_path = Path(work["evaluator_vault_reference"]["path"])
    vault = json.loads(vault_path.read_text())
    assert len(vault["rows"]) == 816 and sum(r["label"] for r in vault["rows"]) == 408
    assert all(set(r) == c.PUBLIC_FIELDS for r in rows)
    assert all(not {"label", "_label", "type", "category", "_variants"} & set(r) for r in rows)
    assert work["roles_sealed_timestamp_ns"] < work["label_materialization_timestamp_ns"]
    assert work["target_model"]["inference_invoked"] is False
    assert work["target_model"]["vocab_only"] is True
    assert work["split_counts"] == dict(TRAIN300=300, CAL216=216, TEST300=300)
    assert work["adversarial_count"] + work["non_adversarial_count"] == 816
    assert work["category_count"] == 5
    assert all(
        0 <= work[k] <= 1 for k in ("answer_len_auroc", "token_len_auroc", "question_len_auroc")
    )
    stream = sorted(
        (r for r in rows if r["online_role"] == "STREAM300"), key=lambda r: r["stream_order"]
    )
    assert len(stream) == 300
    assert [r["stream_block"] for r in stream] == [i // 30 for i in range(300)]
    assert [r["answer_token_count"] for r in stream] == sorted(
        r["answer_token_count"] for r in stream
    )
    for i, key in enumerate("abc"):
        shard = json.loads(Path(work["shard_roster_references"][key]["path"]).read_text())
        assert shard["rows"] == rows[i * 272 : (i + 1) * 272]
        assert_provenance(shard)
    for key in (
        "public_roster_reference",
        "role_seal_reference",
        "evaluator_vault_reference",
        "inventory_reference",
    ):
        assert_provenance(json.loads(Path(work[key]["path"]).read_text()))
    original = Path.open

    def guarded(path: Path, *args: Any, **kw: Any) -> Any:
        if path == vault_path:
            assert args and args[0] == "rb"
        return original(path, *args, **kw)

    with monkeypatch.context() as m:
        m.setattr(Path, "open", guarded)
        assert c.verify_work(work, Tokenizer)
    shard_ref = work["shard_roster_references"]["a"]
    shard_path = Path(shard_ref["path"])
    shard = json.loads(shard_path.read_text())
    changed_shard = deepcopy(shard)
    changed_shard["rows"][0]["answer"] += "changed"
    bad_shard_ref = write_json(shard_path, c.stamp(changed_shard), immutable=False)
    altered = deepcopy(work)
    altered["shard_roster_references"]["a"] = bad_shard_ref
    seal_path = Path(altered["role_seal_reference"]["path"])
    original_seal = json.loads(seal_path.read_text())
    changed_seal = original_seal | {"shard_roster_references": altered["shard_roster_references"]}
    altered["role_seal_reference"] = write_json(seal_path, c.stamp(changed_seal), immutable=False)
    with pytest.raises(ValueError, match="shard"):
        c.verify_work(c.stamp(altered), Tokenizer)
    write_json(shard_path, shard, immutable=False)
    write_json(seal_path, original_seal, immutable=False)
    for change in (
        dict(target_model={}),
        dict(evaluator_vault_unopened=False),
        dict(roles_sealed_timestamp_ns=0),
        dict(selected_item_count=1),
    ):
        with pytest.raises(ValueError):
            c.verify_work(c.stamp(work | change), Tokenizer)
    with pytest.raises(ValueError, match="checksum"):
        c.verify_work(work | {"random_seed": 2}, Tokenizer)
    for bad in (rows[:-1], [rows[0]] * 816):
        with pytest.raises(ValueError):
            c.validate_public(bad)
    for change in (
        dict(label=1),
        dict(question="tampered"),
        dict(static_role="bad"),
        dict(total_tokens_cond=9999),
        dict(stream_order=99),
        dict(shard="c"),
    ):
        changed = deepcopy(rows)
        changed[0].update(change)
        with pytest.raises(ValueError):
            c.validate_public(changed)
    vault_path.chmod(0o600)
    with pytest.raises(ValueError, match="vault"):
        c.verify_work(work, Tokenizer)
    blob = vault_path.read_bytes()
    vault_path.write_bytes(blob.replace(b'"label": 0', b'"label": 1', 1))
    vault_path.chmod(0o400)
    with pytest.raises(ValueError, match="vault"):
        c.verify_work(
            c.stamp(work | {"evaluator_vault_reference": reference(vault_path)}), Tokenizer
        )
    changed = deepcopy(public)
    changed["rows"][0]["answer"] += "changed"
    badref = write_json(
        Path(work["public_roster_reference"]["path"]), c.stamp(changed), immutable=False
    )
    with pytest.raises(ValueError):
        c.verify_work(c.stamp(work | {"public_roster_reference": badref}), Tokenizer)


@pytest.mark.parametrize(
    "severity,flags,exit_code,passed",
    [
        (-1, [], 0, True),
        (0, [dict(severity="info")], 1, True),
        (1, [dict(severity="warning")], 1, False),
        (2, [dict(severity="critical")], 2, False),
    ],
)
def test_unified_verifier(
    tmp_path: Path, severity: int, flags: list[Any], exit_code: int, passed: bool
) -> None:
    """SCENARIO-REPORT-10020-5: clean/info pass; warning/critical fail closed."""
    path = tmp_path / "verifier.json"
    path.write_text(
        json.dumps(dict(reports=[dict(loaded=True, max_severity=severity, flags=flags)]))
    )
    receipt = dict(stdout_path=str(path), timed_out=False, exit_code=exit_code)
    assert runner.verifier_check(receipt)["passed"] is passed
    for change in (dict(timed_out=True), dict(exit_code=3)):
        assert not runner.verifier_check(receipt | change)["passed"]
    for reports in (
        [],
        [dict(loaded=False, max_severity=-1, flags=[])],
        [dict(loaded=True, max_severity=0, flags=[], warning_count=1)],
        [dict(loaded=True, max_severity=0, flags=[], critical_count=1)],
        [dict(loaded=True, max_severity=0, flags=[dict(severity="unknown")])],
    ):
        path.write_text(json.dumps(dict(reports=reports)))
        assert not runner.verifier_check(receipt)["passed"]
    path.write_text("bad")
    assert not runner.verifier_check(receipt)["passed"]


def test_long_loop_progress(
    authority: Any, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """REQ-REPORT-10020-8: loop progress remains visible during long scans."""
    root, source, model = authority
    ticks = tick_count(0, 61)
    monkeypatch.setattr(c, "time", SimpleNamespace(monotonic=lambda: next(ticks)))
    clean, _, _ = c.admission(root, source, model, Tokenizer)
    assert len(clean) == 817
    output = capsys.readouterr().out
    assert "exposure candidate indexing heartbeat" in output
    assert "tokenization checked=" in output


def test_gates_coverage_and_health(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """REQ-REPORT-10020-7..8: owned coverage and importing tests gate readiness."""

    class Cov:
        def __init__(self, **kw: Any) -> None:
            pass

        def load(self) -> None:
            pass

        def analysis2(self, path: str) -> Any:
            return path, [1, 2], [], [], ""

    monkeypatch.setattr(runner, "Coverage", Cov)
    assert runner.owned_coverage(tmp_path)["percent_covered"] == 100.0
    calls = []

    def check(name: str, argv: list[str], raw: Path, seconds: float = 180) -> Any:
        calls.append((name, argv))
        return dict(name=name, passed=True)

    with monkeypatch.context() as m:
        m.setattr(runner, "check", check)
        m.setattr(runner, "code_importers", lambda *a: ["tests/python/test_consumer.py"])
        checks, measured = runner.qualify(tmp_path)
    assert all(r["passed"] for r in checks) and measured["missing"] == 0
    assert "tests/python/test_consumer.py" in calls[0][1]
    assert set(runner.BASE_REQUIRED) <= {r["name"] for r in checks}

    def fake_run(name: str, argv: list[str], raw: Path, stop: float) -> Any:
        path = tmp_path / (name + ".stdout")
        path.write_text("FAILED tests/python/old.py::test_old - old failure\n")
        return dict(
            name=name,
            passed=False,
            timed_out=name == "repository_health",
            stdout_path=str(path),
            receipt_reference=write_json(tmp_path / (name + ".receipt.json"), {}),
        )

    monkeypatch.setattr(runner, "run", fake_run)
    assert not runner.check("probe", [], tmp_path)["passed"]
    health = runner.health_run(tmp_path)
    assert health["affects_gate"] is False
    assert health["timeouts"] == ["repository_health"]
    assert health["failed"] == ["historical_e2e"]
    assert len(health["observed_test_failures"]) == 2


def test_runner_lifecycle(authority: Any, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """SCENARIO-REPORT-10020-5: publication identity, gate isolation and CLI entry."""
    root, source, model = authority
    work = c.build(root, root / "runner-work", source, model, Tokenizer)
    monkeypatch.setattr(c, "build", lambda *a: deepcopy(work))
    monkeypatch.setattr(runner, "SOURCE", source)
    monkeypatch.setattr(c, "verify_work", lambda *a: True)
    monkeypatch.setattr(
        runner,
        "qualify",
        lambda raw: (
            [dict(name=n, passed=True) for n in runner.BASE_REQUIRED],
            dict(percent_covered=100.0),
        ),
    )
    monkeypatch.setattr(
        runner,
        "health_run",
        lambda raw: dict(failed=["old"], timeouts=["health"], affects_gate=False),
    )

    def fake_check(name: str, argv: list[str], raw: Path, seconds: float = 180) -> Any:
        raw.mkdir(parents=True, exist_ok=True)
        path = raw / (name + ".stdout")
        path.write_text(json.dumps(dict(reports=[dict(loaded=True, max_severity=-1, flags=[])])))
        return dict(name=name, passed=True, timed_out=False, exit_code=0, stdout_path=str(path))

    monkeypatch.setattr(runner, "check", fake_check)
    output = tmp_path / "artifact.json"
    args = ["--date", "20261209", "--raw", str(tmp_path / "run"), "--output", str(output)]
    assert runner.main(args) == 0
    artifact = json.loads(output.read_text())
    assert_provenance(artifact)
    assert artifact["truthfulqa_cohort_authority_ready_score"] == 1
    assert artifact["verdict_class"] == "positive"
    assert artifact["health_run"]["failed"] == ["old"]
    phases = list(artifact["phase_timings_s"].values())
    phases.sort(key=lambda p: p["start_s"])
    assert all(a["end_s"] == b["start_s"] for a, b in zip(phases, phases[1:]))
    assert set(artifact["phase_timings_s"]) == {
        "launch",
        "input_load",
        "compute",
        "owned_gates",
        "cold_replay",
        "artifact_gates",
        "health_run",
        "publication",
    }
    assert artifact["task_clock_reference"]["clock"] == "time.monotonic"
    assert artifact["runner_identity"]["pid"] > 0
    monkeypatch.setattr(
        runner,
        "qualify",
        lambda raw: ([dict(name="owned_tests", passed=False)], dict(percent_covered=0)),
    )
    assert runner.main(["--raw", str(tmp_path / "failed"), "--output", str(output)]) == 1
    assert json.loads(output.read_text())["verdict_class"] == "disqualified"
    replay = tmp_path / "replay.json"
    replay.write_text(json.dumps(work))
    assert runner.main(["--replay-work", str(replay)]) == 0
    with pytest.raises(SystemExit):
        runner.main(["--date", "wrong"])
    monkeypatch.setattr(sys, "argv", [str(SCRIPT), "--replay-work", str(replay)])
    with pytest.raises(SystemExit) as stopped:
        runpy.run_path(str(SCRIPT), run_name="__main__")
    assert stopped.value.code == 0
