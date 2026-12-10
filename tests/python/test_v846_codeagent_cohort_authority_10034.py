"""REQ-REPORT-10034-1 through REQ-REPORT-10034-8: frozen code-agent authority."""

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

from carnot.reporting import codeagent_cohort_authority_10034 as c
from carnot.reporting.halueval_general_cohort_9763 import hash_value, reference, write_json

ROOT = Path(__file__).resolve().parents[2]
SCRIPT = ROOT / "scripts/experiments/experiment_10034_v846_codeagent_cohort_authority.py"
spec = importlib.util.spec_from_file_location("runner10034", SCRIPT)
assert spec and spec.loader
runner = importlib.util.module_from_spec(spec)
spec.loader.exec_module(runner)


class Tokenizer:
    """Byte vocabulary exposes exact boundaries without model weights."""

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
        dataset="lettucedetect-code-agent",
        context=f"Agent context {i:06d}",
        question="What follows?",
        answer="An answer about code-agent.",
        labels=[
            dict(start=0, end=3, category="intrinsic", subcategory="contradiction", label="hallu")
        ]
        if i % 2
        else [],
        category="intrinsic" if i % 2 else None,
        subcategory="contradiction" if i % 2 else None,
        metadata=json.dumps(dict(is_hallucinated=bool(i % 2))),
        _row_index=i,
    )


@pytest.fixture
def authority(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Any:
    import pyarrow as pa
    import pyarrow.parquet as pq

    sources = {}
    for split, indexes in (
        ("test", range(54)),
        ("train2", range(54, 586)),
    ):
        path = tmp_path / (split + ".parquet")
        pq.write_table(pa.Table.from_pylist([source_row(i) for i in indexes]), path)
        sources[split] = path
    model = tmp_path / "tokenizer.gguf"
    model.write_bytes(b"fixture vocabulary")
    monkeypatch.setattr(c, "SOURCE_SHA256", {k: reference(v)["sha256"] for k, v in sources.items()})
    monkeypatch.setattr(c, "MODEL_SHA256", reference(model)["sha256"])
    for exp in c.PRIOR:
        write_json(
            tmp_path / f"results/raw/experiment_{exp}_fixture/public_roster.json",
            dict(rows=[dict(context="Prior prose", tokens_cond=[1, 2])]),
        )
    return tmp_path, sources, model


def candidates(official: int = 54, train: int = 270) -> list[dict[str, Any]]:
    return [
        dict(context_sha256=f"{split}-{label}-{i}", source_split=split, _label=label)
        for split in ("test", "train2")
        for label in (0, 1)
        for i in range(((official + 1 - label) // 2) if split == "test" else train)
    ]


def assert_provenance(payload: dict[str, Any]) -> None:
    assert payload["milestone"] == "2026.12.846"
    assert payload["task_id"] == "exp10034-codeagent-cohort-authority"
    assert type(payload["experiment_id"]) is int and payload["experiment_id"] == 10034
    assert type(payload["random_seed"]) is int and payload["random_seed"] == 10034
    assert payload["reproducibility_checksum"].startswith("sha256:")
    assert payload["reproducibility_checksum"] == hash_value(
        {k: v for k, v in payload.items() if k != "reproducibility_checksum"}
    )
    assert payload["gate_policy"] == "current_milestone_only_v1"


def test_identity_projection_and_tokens() -> None:
    """REQ-REPORT-10034-1, REQ-REPORT-10034-6: exact source, spans and provenance."""
    meta = c.envelope({})
    assert_provenance(c.stamp(meta))
    runner.assert_identity(c.stamp(meta))
    for key in ("milestone", "task_id", "experiment_id", "random_seed", "reproducibility_checksum"):
        with pytest.raises(AssertionError):
            runner.assert_identity(c.stamp(meta) | {key: "wrong"})
    r = source_row(1)
    invalid = [
        dict(r, dataset="other"),
        dict(r, answer=" "),
        dict(r, labels=None),
        dict(r, labels=["bad"]),
        dict(r, labels=[dict(start=True, end=3)]),
        dict(r, labels=[dict(start=-1, end=2)]),
        dict(r, labels=[dict(start=0, end=999)]),
        dict(r, metadata="bad"),
        dict(r, metadata="{}"),
        dict(r, metadata='{"is_hallucinated":1}'),
        dict(r, labels=[]),
    ]
    projected = c.project([r, r, *invalid], "test")
    assert len(projected) == 2  # Global deduplication belongs to admission.
    assert projected[0]["_spans"] == r["labels"]
    tok = Tokenizer(model_path="fake", vocab_only=True, n_gpu_layers=0, verbose=False)
    row = c.project([source_row(0)], "test")[0]
    measured = c.measure(tok, row)
    exact = row | {"context": row["context"] + "x" * (1024 - measured["total_tokens_cond"])}
    assert c.measure(tok, exact)["total_tokens_cond"] == 1024
    with pytest.raises(ValueError):
        c.measure(tok, exact | {"answer": row["answer"] + "x"})
    for mode in ("boundary", "empty", "tail"):

        class Bad(Tokenizer):
            def tokenize(self, text: bytes, **kw: Any) -> list[int]:
                tokens = super().tokenize(text, **kw)
                if text.endswith(row["answer"].encode()):
                    if mode == "boundary":
                        tokens[0] = -1
                    elif mode == "empty":
                        return tokens[: text.index(b"Answer:\n") + 8]
                    elif text.startswith(b"Question:"):
                        tokens[-1] = -1
                return tokens

        with pytest.raises(ValueError):
            c.measure(Bad(model_path="fake", vocab_only=True, n_gpu_layers=0, verbose=False), row)


@pytest.mark.parametrize("official", [40, 45, 54, 80, 90])
def test_range_and_official_retention(official: int) -> None:
    """SCENARIO-REPORT-10034-1: range checks retain every clean official row."""
    pool = candidates(official)
    selected = c.partition(pool)
    assert selected == c.partition(list(reversed(pool)))
    assert len(selected) == len({r["context_sha256"] for r in selected}) == 510
    for role, count in (("TRAIN180", 90), ("CAL150", 75), ("TEST180", 90)):
        assert [
            sum(r["static_role"] == role and r["_label"] == y for r in selected) for y in (0, 1)
        ] == [count, count]
    assert {r["context_sha256"] for r in selected if r["source_split"] == "test"} == {
        r["context_sha256"] for r in pool if r["source_split"] == "test"
    }
    assert all(r["static_role"] == "TEST180" for r in selected if r["source_split"] == "test")
    assert [r["shard"] for r in selected] == ["abc"[i // 170] for i in range(510)]
    for bad in (
        candidates(39),
        candidates(91),
        candidates(54, 200),
        pool + [pool[0]],
        [pool[0] | {"source_split": "unknown"}, *pool[1:]],
        [pool[0] | {"_label": 2}, *pool[1:]],
    ):
        with pytest.raises(ValueError):
            c.partition(bad)
    # Sufficient total rows cannot compensate for one class with fewer than255.
    bad = [r for r in candidates(54, 228) if r["context_sha256"] != "train2-0-0"]
    with pytest.raises(ValueError, match="class pool"):
        c.partition(bad)


def test_admission_and_exposure(authority: Any, monkeypatch: pytest.MonkeyPatch) -> None:
    """REQ-REPORT-10034-1, REQ-REPORT-10034-2: pinned bytes and roster-only scope."""
    root, sources, model = authority
    clean, inv, excluded = c.admission(root, sources, model, Tokenizer)
    assert len(clean) == 586 and excluded["shingle_overlap"] == 0
    assert inv["files_checked"] == len(c.PRIOR)
    with monkeypatch.context() as m:
        m.setattr(c, "MODEL_SHA256", "bad")
        with pytest.raises(ValueError, match="authentication"):
            c.admission(root, sources, model, Tokenizer)
    phrase = " ".join(f"wiki{i}" for i in range(14))
    path = root / f"results/raw/experiment_{c.PRIOR[0]}_fixture/public_roster.json"
    write_json(
        path, dict(rows=[dict(context=phrase, nested=[dict(answer=phrase)])]), immutable=False
    )
    write_json(
        root / "results/raw/experiment_9990_diagnostic/private.json", dict(context="ignored")
    )
    for field in ("context", "question", "answer"):
        assert c.inventory(root, [clean[0] | {field: phrase}])["overlap_context_ids"] == [
            clean[0]["context_sha256"]
        ]
    crossing = [clean[0] | {"answer": phrase}, clean[54] | {"context": phrase.upper()}]
    assert c.inventory(root, crossing)["cross_source_context_ids"] == sorted(
        r["context_sha256"] for r in crossing
    )
    for key in ("SOURCE_SHA256", "MODEL_SHA256"):
        with monkeypatch.context() as m:
            m.setattr(c, key, {} if key == "SOURCE_SHA256" else "bad")
            with pytest.raises(ValueError, match="authentication"):
                c.admission(root, sources, model, Tokenizer)
    with monkeypatch.context() as m:
        m.setattr(
            c,
            "project",
            lambda rows, split: [
                clean[0] | {"source_split": split},
                clean[1] | {"answer": "x" * 1025},
                clean[2] | {"source_split": split, "context": phrase},
            ],
        )
        # Both copies of a context crossing sources are excluded, never prioritized.
        admitted, _, excluded = c.admission(root, sources, model, Tokenizer)
        assert not admitted
        assert excluded["cross_source_overlap"] > 0
    with monkeypatch.context() as m:
        m.setattr(
            c,
            "project",
            lambda rows, split: [clean[0], clean[0], clean[1] | {"answer": "x" * 1025}],
        )
        m.setattr(
            c,
            "inventory",
            lambda *a: dict(
                overlap_context_ids=[clean[0]["context_sha256"]], cross_source_context_ids=[]
            ),
        )
        assert c.admission(root, sources, model, Tokenizer)[2] == dict(
            tokens=1, shingle_overlap=1, duplicate_context=4, cross_source_overlap=0
        )
    path.unlink()
    with pytest.raises(ValueError, match="missing prior"):
        c.inventory(root, clean[:1])


def test_public_build_and_replay(authority: Any, monkeypatch: pytest.MonkeyPatch) -> None:
    """REQ-REPORT-10034-3..6: sealed annotations, checksums and hostile replay."""
    root, sources, model = authority
    work = c.build(root, root / "owned", sources, model, Tokenizer)
    assert_provenance(work)
    public = json.loads(Path(work["public_roster_reference"]["path"]).read_text())
    vault_path = Path(work["evaluator_vault_reference"]["path"])
    vault = json.loads(vault_path.read_text())
    for ref in (
        "public_roster_reference",
        "evaluator_vault_reference",
        "role_seal_reference",
        "inventory_reference",
    ):
        assert_provenance(json.loads(Path(work[ref]["path"]).read_text()))
    assert len(vault["rows"]) == 510 and sum(r["label"] for r in vault["rows"]) == 255
    assert all(set(r) == c.PUBLIC_FIELDS for r in public["rows"])
    assert all(
        not {"label", "labels", "spans", "category", "subcategory", "_label", "_spans"} & set(r)
        for r in public["rows"]
    )
    assert any(r["character_spans"] and r["category"] == "intrinsic" for r in vault["rows"])
    assert work["roles_sealed_timestamp_ns"] < work["label_materialization_timestamp_ns"]
    assert work["target_model"]["inference_invoked"] is False
    assert work["target_model"]["weights_loaded_for_inference"] is False
    assert work["item_count"] == 510 and work["official_test_rows_admitted"] == 54
    assert work["train_test_rows_admitted"] == 126
    assert work["split_counts"] == dict(TRAIN180=180, CAL150=150, TEST180=180)
    assert work["shard_boundaries"] == {"a": [0, 170], "b": [170, 340], "c": [340, 510]}
    for i, key in enumerate("abc"):
        shard = json.loads(Path(work["shard_roster_references"][key]["path"]).read_text())
        assert shard["rows"] == public["rows"][i * 170 : (i + 1) * 170]
        assert_provenance(shard)
    original = Path.open

    def guarded(path: Path, *args: Any, **kwargs: Any) -> Any:
        if path == vault_path:
            assert args and args[0] == "rb"  # Opaque hashing only.
        return original(path, *args, **kwargs)

    with monkeypatch.context() as m:
        m.setattr(Path, "open", guarded)
        assert c.verify_work(work, Tokenizer)
    shard_ref = work["shard_roster_references"]["a"]
    shard_path = Path(shard_ref["path"])
    original_shard = json.loads(shard_path.read_text())
    altered = deepcopy(work)
    changed = deepcopy(original_shard)
    changed["rows"][0]["answer"] += "changed"
    altered["shard_roster_references"]["a"] = write_json(
        shard_path, c.stamp(changed), immutable=False
    )
    seal_path = Path(work["role_seal_reference"]["path"])
    original_seal = json.loads(seal_path.read_text())
    changed_seal = original_seal | {"shard_roster_references": altered["shard_roster_references"]}
    altered["role_seal_reference"] = write_json(seal_path, c.stamp(changed_seal), immutable=False)
    with pytest.raises(ValueError, match="shard"):
        c.verify_work(c.stamp(altered), Tokenizer)
    write_json(shard_path, original_shard, immutable=False)
    write_json(seal_path, original_seal, immutable=False)
    for change in (
        dict(target_model={}),
        dict(roles_sealed_before_label_access=False),
        dict(roles_sealed_timestamp_ns=0),
        dict(item_count=1),
    ):
        with pytest.raises(ValueError):
            c.verify_work(c.stamp(work | change), Tokenizer)
    with pytest.raises(ValueError, match="checksum"):
        c.verify_work(work | {"random_seed": 1}, Tokenizer)
    rows = public["rows"]
    for bad in (rows[:-1], [rows[0]] * 510):
        with pytest.raises(ValueError):
            c.validate_public(bad)
    for change in (
        dict(label=1),
        dict(static_role="bad"),
        dict(total_tokens_cond=9999),
        dict(source_split="test"),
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
    altered = c.stamp(work | {"evaluator_vault_reference": reference(vault_path)})
    with pytest.raises(ValueError, match="vault"):
        c.verify_work(altered, Tokenizer)
    public_path = Path(work["public_roster_reference"]["path"])
    changed = deepcopy(public)
    changed["rows"][0]["question"] += "changed"
    badref = write_json(public_path, c.stamp(changed), immutable=False)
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
    """SCENARIO-REPORT-10034-5: clean/info pass; warning/critical fail closed."""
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
        [dict(loaded=True, max_severity="0", flags=[])],
        [dict(loaded=True, max_severity=0, flags=[None])],
    ):
        path.write_text(json.dumps(dict(reports=reports)))
        assert not runner.verifier_check(receipt)["passed"]
    path.write_text("bad")
    assert not runner.verifier_check(receipt)["passed"]


def test_long_loop_progress(
    authority: Any, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """REQ-REPORT-10034-8: loop progress remains visible during long scans."""
    root, sources, model = authority
    ticks = tick_count(0, 61)
    monkeypatch.setattr(c, "time", SimpleNamespace(monotonic=lambda: next(ticks)))
    clean, _, _ = c.admission(root, sources, model, Tokenizer)
    assert len(clean) == 586
    output = capsys.readouterr().out
    assert "exposure candidate indexing heartbeat" in output
    assert "tokenization checked=" in output


def test_gates_coverage_and_health(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """REQ-REPORT-10034-7..8: owned coverage and importing tests gate readiness."""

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
    """SCENARIO-REPORT-10034-5: publication identity, gate isolation and CLI entry."""
    root, sources, model = authority
    work = c.build(root, root / "runner-work", sources, model, Tokenizer)
    monkeypatch.setattr(c, "build", lambda *a: deepcopy(work))
    monkeypatch.setattr(runner, "SOURCES", sources)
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
    args = ["--date", "20261210", "--raw", str(tmp_path / "run"), "--output", str(output)]
    assert runner.main(args) == 0
    artifact = json.loads(output.read_text())
    assert_provenance(artifact)
    assert artifact["codeagent_cohort_authority_ready_score"] == 1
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
