"""REQ-ACL-9980-1 through REQ-ACL-9980-6: tokenizer-only scientific cohort custody."""

from __future__ import annotations

from copy import deepcopy
import importlib.util
import json
from pathlib import Path
import runpy
import sys
from typing import Any

import pytest

from carnot.reporting import acl_cohort_authority_9980 as c
from carnot.reporting import acl_cohort_authority_9966 as legacy
from carnot.reporting.halueval_general_cohort_9763 import reference, write_json

ROOT = Path(__file__).resolve().parents[2]
SCRIPT = ROOT / "scripts/experiments/experiment_9980_v842_acl_cohort_authority.py"
spec = importlib.util.spec_from_file_location("runner9980", SCRIPT)
assert spec and spec.loader
runner = importlib.util.module_from_spec(spec)
spec.loader.exec_module(runner)


class Tokenizer:
    """Byte tokens make prompt boundaries observable without inference weights."""

    def __init__(self, **kw: Any) -> None:
        assert kw == dict(
            model_path=kw["model_path"], vocab_only=True, n_gpu_layers=0, verbose=False
        )
        self.closed = False

    def tokenize(self, text: bytes, **kw: Any) -> list[int]:
        assert kw == dict(add_bos=False, special=False)
        return list(text)

    def close(self) -> None:
        self.closed = True


def source_row(i: int) -> dict[str, Any]:
    return dict(
        dataset="lettucedetect-acl",
        context=f"Scientific context {i:06d}",
        question="What follows?",
        answer="A scientific answer.",
        labels=[dict(start=0, end=3)] if i % 2 else [],
        metadata=json.dumps(dict(is_hallucinated=bool(i % 2))),
        _row_index=i,
    )


@pytest.fixture
def authority(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Any:
    import pyarrow as pa
    import pyarrow.parquet as pq

    sources = {}
    for split, indexes in (("test", range(79)), ("train", range(79, 979))):
        path = tmp_path / (split + ".parquet")
        pq.write_table(pa.Table.from_pylist([source_row(i) for i in indexes]), path)
        sources[split] = path
    model = tmp_path / "tokenizer.gguf"
    model.write_bytes(b"fixture vocabulary metadata")
    monkeypatch.setattr(
        legacy, "SOURCE_SHA256", {k: reference(v)["sha256"] for k, v in sources.items()}
    )
    monkeypatch.setattr(legacy, "MODEL_SHA256", reference(model)["sha256"])
    for exp in legacy.PRIOR:
        write_json(
            tmp_path / f"results/raw/experiment_{exp}_fixture/public_roster.json",
            dict(rows=[dict(context="Prior prose", tokens_cond=[1, 2])]),
        )
    return tmp_path, sources, model


def test_identity_and_projection() -> None:
    """REQ-ACL-9980-1, REQ-ACL-9980-5: strict source annotation and identity checks."""
    identity = c.identity()
    assert identity["milestone"] == "2026.12.842"
    assert identity["task_id"] == "exp9980-acl-cohort-authority"
    assert type(identity["experiment_id"]) is int and identity["experiment_id"] == 9980
    runner.assert_identity(identity)
    for key in identity:
        with pytest.raises(AssertionError):
            runner.assert_identity(identity | {key: "wrong"})
    r = source_row(1)
    invalid = [
        dict(r, dataset="other"),
        dict(r, context=" "),
        dict(r, labels=None),
        dict(r, labels=[dict(start=-1, end=3)]),
        dict(r, labels=[dict(start=0, end=999)]),
        dict(r, labels=[dict(start=True, end=3)]),
        dict(r, labels=["bad"]),
        dict(r, metadata="bad"),
        dict(r, metadata="{}"),
        dict(r, metadata='{"is_hallucinated": 1}'),
        dict(r, labels=[]),
    ]
    assert len(legacy.project([r, r, *invalid], "test")) == 1
    assert legacy.project([source_row(0)], "train")[0]["_label"] == 0


def test_tokens() -> None:
    """REQ-ACL-9980-1: exact templates, budget, prefixes and equal answer slices."""
    tokenizer = Tokenizer(model_path="fixture", vocab_only=True, n_gpu_layers=0, verbose=False)
    row = legacy.project([source_row(1)], "test")[0]
    measured = legacy.measure(tokenizer, row)
    assert (
        bytes(measured["tokens_cond"]).decode()
        == f"Context:\n{row['context']}\n\nQuestion:\n{row['question']}\n\nAnswer:\n{row['answer']}"
    )
    with pytest.raises(ValueError):
        legacy.measure(tokenizer, row | {"answer": "x" * 1025})
    for mode in ("boundary", "empty", "different"):

        class Bad(Tokenizer):
            def tokenize(self, text: bytes, **kw: Any) -> list[int]:
                tokens = super().tokenize(text, **kw)
                if not text.endswith(b"Answer:\n"):
                    if mode == "boundary":
                        tokens[0] = -1
                    elif mode == "empty":
                        return tokens[: text.index(b"Answer:\n") + 8]
                    elif text.startswith(b"Question:"):
                        tokens[-1] = -1
                return tokens

        with pytest.raises(ValueError):
            legacy.measure(
                Bad(model_path="fixture", vocab_only=True, n_gpu_layers=0, verbose=False), row
            )


def test_admission_and_exposure(authority: Any, monkeypatch: pytest.MonkeyPatch) -> None:
    """REQ-ACL-9980-1: pins, bounded corpus inventory and exclusions."""
    root, sources, model = authority
    clean, inv, excluded = c.admission(root, sources, model, Tokenizer)
    assert len(clean) == 979 and excluded["shingle_overlap"] == 0
    assert inv["files_checked"] == len(legacy.PRIOR)
    with monkeypatch.context() as m:
        m.setattr(legacy, "MODEL_SHA256", "bad")
        with pytest.raises(ValueError, match="authentication"):
            c.admission(root, sources, model, Tokenizer)
    path = root / f"results/raw/experiment_{legacy.PRIOR[0]}_fixture/public_roster.json"
    phrase = " ".join(f"science{i}" for i in range(14))
    write_json(
        path, dict(rows=[dict(context=phrase, nested=[dict(answer=phrase)])]), immutable=False
    )
    hit = legacy.inventory(root, [clean[0] | {"context": phrase}])
    assert hit["overlap_context_ids"] == [clean[0]["context_sha256"]]
    for field in ("question", "answer"):
        hit = legacy.inventory(root, [clean[0] | {field: phrase}])
        assert hit["overlap_context_ids"] == [clean[0]["context_sha256"]]
    with monkeypatch.context() as m:
        m.setattr(
            legacy,
            "project",
            lambda rows, split: [
                clean[0] | {"source_split": split, "answer": "x" * 1025},
                clean[1] | {"source_split": split},
            ],
        )
        m.setattr(
            legacy, "inventory", lambda *a: dict(overlap_context_ids=[clean[1]["context_sha256"]])
        )
        assert c.admission(root, sources, model, Tokenizer)[2] == dict(
            tokens=2, shingle_overlap=1, duplicate_context=1
        )
    path.unlink()
    with pytest.raises(ValueError, match="missing prior"):
        legacy.inventory(root, clean[:1])


def test_partition_and_public(authority: Any) -> None:
    """REQ-ACL-9980-2, REQ-ACL-9980-3: complete official holdout and exact balance."""
    root, sources, model = authority
    clean, _, _ = c.admission(root, sources, model, Tokenizer)
    selected = c.partition(clean)
    assert selected == c.partition(list(reversed(clean)))
    assert len(selected) == len({r["context_sha256"] for r in selected}) == 840
    for role, count in (("TRAIN300", 150), ("CAL240", 120), ("TEST300", 150)):
        assert [
            sum(r["static_role"] == role and r["_label"] == y for r in selected) for y in (0, 1)
        ] == [count, count]
    assert sum(r["source_split"] == "test" for r in selected) == 79
    assert all(r["static_role"] == "TEST300" for r in selected if r["source_split"] == "test")
    rows = c.public_rows(selected)
    c.validate_public(rows)
    for bad in (rows[:-1], [rows[0]] * 840):
        with pytest.raises(ValueError):
            c.validate_public(bad)
    for change in (dict(label=1), dict(static_role="bad"), dict(total_tokens_cond=9999)):
        altered = deepcopy(rows)
        altered[0].update(change)
        with pytest.raises(ValueError):
            c.validate_public(altered)
    with pytest.raises(ValueError):
        c.partition(clean[:78])
    with pytest.raises(ValueError):
        c.partition([r for r in clean if r["source_split"] == "train"])


def test_build_replay_and_vault(authority: Any, monkeypatch: pytest.MonkeyPatch) -> None:
    """REQ-ACL-9980-3, REQ-ACL-9980-4: seals precede vault; replay never reads it."""
    root, sources, model = authority
    work = c.build(root, root / "owned", sources, model, Tokenizer)
    public = json.loads(Path(work["public_roster_reference"]["path"]).read_text())
    vault_path = Path(work["evaluator_vault_reference"]["path"])
    vault = json.loads(vault_path.read_text())
    assert len(vault["rows"]) == 300
    assert sum(r["label"] for r in vault["rows"]) == 150
    assert all(set(r) == legacy.PUBLIC_FIELDS for r in public["rows"])
    assert work["roles_sealed_before_label_access"] is True
    assert work["roles_sealed_timestamp_ns"] < work["label_materialization_timestamp_ns"]
    assert work["target_model"]["inference_invoked"] is False
    assert work["target_model"]["weights_loaded_for_inference"] is False
    assert work["cohort_size"] == 840 and len(work["rows"]) == len(work["per_unit_rows"]) == 840
    original = Path.open

    def guarded(path: Path, *args: Any, **kwargs: Any) -> Any:
        assert path != vault_path
        return original(path, *args, **kwargs)

    with monkeypatch.context() as m:
        m.setattr(Path, "open", guarded)
        assert c.verify_work(work, Tokenizer)
    for change in (
        dict(target_model={}),
        dict(roles_sealed_before_label_access=False),
        dict(roles_sealed_timestamp_ns=0),
        dict(cohort_size=1),
    ):
        with pytest.raises(ValueError):
            c.verify_work(work | change, Tokenizer)
    vault_path.chmod(0o600)
    with pytest.raises(ValueError, match="vault"):
        c.verify_work(work, Tokenizer)
    assert legacy.span_fraction([dict(start=0, end=4), dict(start=2, end=6)], 10) == 0.6


@pytest.mark.parametrize("official", [75, 78, 79, 80, 150])
def test_official_range(authority: Any, official: int) -> None:
    """SCENARIO-ACL-9980-1: retain all eligible official rows throughout the range."""
    root, sources, model = authority
    clean, _, _ = c.admission(root, sources, model, Tokenizer)
    candidates = [
        dict(r, source_split="test" if i < official else "train") for i, r in enumerate(clean)
    ]
    selected = c.partition(candidates)
    assert sum(r["source_split"] == "test" for r in selected) == official
    assert all(r["static_role"] == "TEST300" for r in selected if r["source_split"] == "test")
    for bad in (74, 151):
        changed = [
            dict(r, source_split="test" if i < bad else "train") for i, r in enumerate(clean)
        ]
        with pytest.raises(ValueError, match="official"):
            c.partition(changed)
    with pytest.raises(ValueError, match="independence"):
        c.partition(candidates + [candidates[0]])
    with pytest.raises(ValueError, match="class pool"):
        c.partition([r for r in candidates if r["source_split"] == "test"])
    too_many = [
        dict(r, source_split="test" if i < 150 else "train", _label=0) for i, r in enumerate(clean)
    ]
    with pytest.raises(ValueError, match="class pool"):
        c.partition(too_many)


@pytest.mark.parametrize(
    "severity,flags,passed",
    [
        (-1, [], True),
        (0, [dict(severity="info")], True),
        (1, [dict(severity="warning")], False),
        (2, [dict(severity="critical")], False),
    ],
)
def test_verifier_branches(tmp_path: Path, severity: int, flags: list[Any], passed: bool) -> None:
    """REQ-ACL-9980-5: unified predicate covers all four severity branches."""
    path = tmp_path / "verifier.json"
    path.write_text(
        json.dumps(dict(reports=[dict(loaded=True, max_severity=severity, flags=flags)]))
    )
    receipt = dict(stdout_path=str(path), timed_out=False, exit_code=1)
    assert runner.verifier_check(receipt)["passed"] is passed
    for change in (dict(timed_out=True), dict(exit_code=2)):
        assert runner.verifier_check(receipt | change)["passed"] is False
    path.write_text('{"reports": [{"loaded": false, "max_severity": -1, "flags": []}]}')
    assert not runner.verifier_check(receipt)["passed"]
    path.write_text("bad")
    assert not runner.verifier_check(receipt)["passed"]


def test_qualify_and_coverage(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """REQ-ACL-9980-5: every owned/importer gate executes; exclusions cannot be hidden."""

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

    monkeypatch.setattr(runner, "check", check)
    monkeypatch.setattr(runner, "code_importers", lambda *a: ["tests/python/test_consumer.py"])
    checks, measured = runner.qualify(tmp_path)
    assert all(r["passed"] for r in checks) and measured["missing"] == 0
    assert "tests/python/test_consumer.py" in calls[0][1]
    assert set(runner.BASE_REQUIRED) <= {r["name"] for r in checks}


def test_check_and_health(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """REQ-ACL-9980-6: bounded health records failures and timeouts separately."""
    seen = []

    def fake_run(name: str, argv: list[str], raw: Path, stop: float) -> Any:
        seen.append(stop)
        path = tmp_path / (name + ".stdout")
        path.write_text("FAILED tests/python/old.py::test_old - pre-existing failure\n")
        return dict(
            name=name, passed=False, timed_out=name == "repository_health", stdout_path=str(path)
        )

    monkeypatch.setattr(runner, "run", fake_run)
    assert runner.check("probe", [], tmp_path)["passed"] is False
    report = runner.health_run(tmp_path)
    assert report["affects_gate"] is False
    assert report["timeouts"] == ["repository_health"]
    assert report["failed"] == ["historical_e2e"]
    assert len(report["observed_test_failures"]) == 2


def test_runner_lifecycle(authority: Any, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """REQ-ACL-9980-5, REQ-ACL-9980-6: gate verdict ignores health; clocks append."""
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
    raw = tmp_path / "run"
    args = ["--date", "20261208", "--raw", str(raw), "--output", str(output)]
    assert runner.main(args) == 0
    artifact = json.loads(output.read_text())
    assert artifact["acl_cohort_authority_ready_score"] == 1
    assert artifact["verdict_class"] == "positive"
    assert artifact["health_run"]["failed"] == ["old"]
    phases = sorted(artifact["phase_timings_s"].values(), key=lambda p: p["start_s"])
    assert all(a["end_s"] == b["start_s"] for a, b in zip(phases, phases[1:]))
    monkeypatch.setattr(
        runner,
        "qualify",
        lambda raw: ([dict(name="owned_tests", passed=False)], dict(percent_covered=0)),
    )
    assert (
        runner.main(args[:-4] + ["--raw", str(tmp_path / "failed"), "--output", str(output)]) == 1
    )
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
