"""REQ-README-9901 through REQ-README-9907: independent, private cohort custody."""

from __future__ import annotations

from copy import deepcopy
import importlib.util
import json
from pathlib import Path
import runpy
import sys
from collections import Counter
from typing import Any

import pytest

from carnot.reporting import readme_cohort_authority_9901 as c

ROOT = Path(__file__).resolve().parents[2]
SCRIPT = ROOT / "scripts/experiments/experiment_9901_v836_readme_cohort_authority.py"
spec = importlib.util.spec_from_file_location("runner9901", SCRIPT)
assert spec and spec.loader
runner = importlib.util.module_from_spec(spec)
spec.loader.exec_module(runner)


class Tokenizer:
    """Byte tokens make prompt boundaries and length failures independently observable."""

    def __init__(self, **kwargs: Any) -> None:
        assert kwargs == dict(
            model_path=kwargs["model_path"], vocab_only=True, n_gpu_layers=0, verbose=False
        )
        self.closed = False

    def tokenize(self, text: bytes, **kwargs: Any) -> list[int]:
        assert kwargs == dict(add_bos=False, special=False)
        return list(text)

    def close(self) -> None:
        self.closed = True


def source_row(i: int, split: str = "train", label: int = 0) -> dict[str, Any]:
    return dict(
        dataset="lettucedetect-readme",
        context=f"{split}{i} " * 13,
        question="why?",
        answer="x" * (10 + (i % 3) * 10),
        labels=[dict(start=0, end=5)] if label else [],
        metadata=json.dumps(dict(is_hallucinated=bool(label))),
    )


@pytest.fixture
def authority(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> tuple[Path, dict[str, Path], Path]:
    """REQ-README-9901: fixtures use authenticated bytes with explicit test-only pins."""
    sources = {k: tmp_path / f"{k}.parquet" for k in ("train", "test")}
    data = {
        k: [source_row(i, k, i % 2) for i in range(n)] for k, n in [("train", 1200), ("test", 600)]
    }
    for k, p in sources.items():
        p.write_text(json.dumps(data[k]))
    model = tmp_path / "tokenizer.gguf"
    model.write_bytes(b"fixture vocab")
    monkeypatch.setattr(
        c, "SOURCE_SHA256", {k: c.g.reference(p)["sha256"] for k, p in sources.items()}
    )
    monkeypatch.setattr(c, "MODEL_SHA256", c.g.reference(model)["sha256"])
    monkeypatch.setattr(c, "cached_rows", lambda p: json.loads(p.read_text()))
    for exp in c.PRIOR:
        c.g.write_json(
            tmp_path / f"results/raw/experiment_{exp}_fixture/public_roster.json",
            dict(rows=[dict(context="unrelated historical prose")]),
        )
    return tmp_path, sources, model


def test_projection_and_prompt_boundaries() -> None:
    """REQ-README-9901: malformed spans and merged answer suffixes cannot be admitted."""
    row = source_row(1, label=1)
    rejected = [
        dict(row, dataset="other"),
        dict(row, context=""),
        dict(row, labels=[dict(start=-1, end=5)]),
        dict(row, labels=[dict(start=0, end=1000)]),
        dict(row, labels=[dict(start=True, end=5)]),
        dict(row, labels=[dict(start=4, end=4)]),
        dict(row, labels=None),
        dict(row, metadata="bad"),
        dict(row, metadata=json.dumps(dict(is_hallucinated=False))),
    ]
    clean = c.project([row, row, *rejected], "test")
    assert len(clean) == 1
    assert clean[0]["_spans"] == [dict(start=0, end=5)]
    model = Tokenizer(model_path="fake", vocab_only=True, n_gpu_layers=0, verbose=False)
    measured = c.measure(model, clean[0])
    assert measured["tokens_cond"][measured["answer_start"] :] == list(row["answer"].encode())
    assert measured["tokens_uncond"][measured["answer_start_uncond"] :] == list(
        row["answer"].encode()
    )
    bad = type("Merged", (), {"tokenize": lambda self, text, **kw: [len(text)]})()
    with pytest.raises(ValueError, match="boundary"):
        c.measure(bad, clean[0])
    with pytest.raises(ValueError, match="budget"):
        c.measure(model, dict(clean[0], answer="z" * 513))


def test_authentication_and_actual_parquet(authority: Any, monkeypatch: pytest.MonkeyPatch) -> None:
    """REQ-README-9901: both source pins and tokenizer pin are fail-closed."""
    root, sources, model = authority
    import pyarrow as pa
    import pyarrow.parquet as pq

    monkeypatch.undo()
    p = root / "real.parquet"
    pq.write_table(pa.Table.from_pylist([source_row(1)]), p)
    assert c.cached_rows(p)[0]["dataset"] == "lettucedetect-readme"
    with pytest.raises(ValueError, match="authentication"):
        c.admission(root, sources, model, Tokenizer)


def test_selection_balances_every_role_and_shard(authority: Any) -> None:
    """REQ-README-9902 REQ-README-9903: balance, exposure rejection and fresh ranks."""
    root, sources, model = authority
    clean, inventory, excluded = c.admission(root, sources, model, Tokenizer)
    selected = c.partition(clean)
    assert len(selected) == len({r["context_sha256"] for r in selected}) == 900
    for role, n in [("TRAIN360", 360), ("CAL240", 240), ("TEST300", 300)]:
        rows = [r for r in selected if r["static_role"] == role]
        assert Counter(r["_label"] for r in rows) == {0: n // 2, 1: n // 2}
        assert set(Counter((r["_label"], r["answer_length_tertile"]) for r in rows).values()) == {
            n // 6
        }
        assert {r["source_split"] for r in rows} == {"test" if role == "TEST300" else "train"}
    for shard in "ABC":
        assert Counter(r["_label"] for r in selected if r["shard"] == shard) == {0: 150, 1: 150}
    for block in range(12):
        assert Counter(r["_label"] for r in selected if r["stream_block"] == block) == {
            0: 15,
            1: 15,
        }
    assert c.partition(list(reversed(clean))) == selected
    assert inventory["overlap_context_ids"] == inventory["cross_split_context_ids"] == []
    assert excluded["tokens"] == 0
    with pytest.raises(ValueError, match="insufficient"):
        c.partition(clean[:12])


def test_exposure_and_overflow(authority: Any, monkeypatch: pytest.MonkeyPatch) -> None:
    """REQ-README-9902: normalized old prose and every official test context block train."""
    root, sources, model = authority
    rows = json.loads(sources["train"].read_text())
    rows[0]["context"] = "shared train prose " * 13
    rows[1]["context"] = "shared test prose " * 13
    rows[2]["context"] = "unique3 " * 600
    sources["train"].write_text(json.dumps(rows))
    monkeypatch.setitem(c.SOURCE_SHA256, "train", c.g.reference(sources["train"])["sha256"])
    path = root / f"results/raw/experiment_{c.PRIOR[0]}_fixture/public_roster.json"
    path.unlink()
    c.g.write_json(
        path, dict(rows=[dict(evidence="SHARED TRAIN prose " * 13), dict(tokens_cond=[1, 2, 3])])
    )
    original = c.cached_rows
    monkeypatch.setattr(
        c,
        "cached_rows",
        lambda p: (
            original(p)
            + (
                [source_row(9999, "test") | dict(context="shared test prose " * 13)]
                if p == sources["test"]
                else []
            )
        ),
    )
    clean, inv, excluded = c.admission(root, sources, model, Tokenizer)
    assert excluded["tokens"] >= 1 and excluded["exposure"] >= 1 and excluded["cross_split"] >= 1
    assert not {"shared train prose " * 13, "shared test prose " * 13} & {
        r["context"] for r in clean if r["source_split"] == "train"
    }
    assert inv["overlap_context_ids"] and inv["cross_split_context_ids"]
    path.unlink()
    with pytest.raises(ValueError, match="missing prior"):
        c.inventory(root, clean, [])


def test_seal_and_replay_without_vault_read(
    authority: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    """REQ-README-9904 REQ-README-9906: replay reconstructs all three hashes privately."""
    root, sources, model = authority
    work = c.build(root, root / "work", sources, model, Tokenizer)
    real_open = Path.open

    def guarded(path: Path, *args: Any, **kwargs: Any) -> Any:
        assert path.name != "evaluator_labels.json", "private vault opened"
        return real_open(path, *args, **kwargs)

    monkeypatch.setattr(Path, "open", guarded)
    assert c.verify_work(work, Tokenizer)
    assert work["roles_sealed_before_label_access"] is True
    assert work["source_annotations_accessed_for_stratification"] is True
    assert work["public_roster_has_zero_labels_and_spans"] is True
    public = c.g.read_reference(work["public_roster_reference"])["rows"]
    assert all(set(r) == c.PUBLIC_FIELDS for r in public)
    assert all(r["stream_order"] is None for r in public[360:])
    assert work["train_count"] == 360 and work["cal_count"] == 240 and work["test_count"] == 300
    assert work["prose_shingle_overlap_count"] == work["train_test_shingle_overlap_count"] == 0
    assert c.protocol()["pure_cal240"]["fst_cp"]["q_start"] == 0.15
    assert c.protocol()["citeguard"]["null_cal_items"] == 120
    for key, value in [
        ("item_count", 899),
        ("target_model", {}),
        ("source_annotations_accessed_for_stratification", False),
    ]:
        bad = deepcopy(work)
        bad[key] = value
        with pytest.raises(ValueError, match="drift"):
            c.verify_work(bad, Tokenizer)
    bad = deepcopy(work)
    bad["evaluator_labels_reference"]["sha256"] = "sha256:bad"
    with pytest.raises(ValueError, match="vault"):
        c.verify_work(bad, Tokenizer)
    bad = deepcopy(work)
    bad["roles_sealed_timestamp_ns"] = bad["label_materialization_timestamp_ns"]
    with pytest.raises(ValueError, match="chronology"):
        c.verify_work(bad, Tokenizer)
    bad = deepcopy(public)
    bad[0]["label"] = 1
    with pytest.raises(ValueError, match="public"):
        c.validate_public(bad)
    bad = deepcopy(public)
    bad[0]["total_tokens_cond"] = 513
    with pytest.raises(ValueError, match="token"):
        c.validate_public(bad)
    bad = deepcopy(public)
    bad[0]["static_role"] = "TEST300"
    with pytest.raises(ValueError, match="role"):
        c.validate_public(bad)
    with pytest.raises(ValueError, match="independence"):
        c.validate_public(public[:-1])
    for field, changed in [
        ("public_roster_reference", dict(rows=public[::-1])),
        ("protocol_reference", dict(bad=True)),
        ("shard_A_reference", dict(rows=[])),
    ]:
        bad = deepcopy(work)
        bad[field] = c.g.write_json(root / f"{field}.json", changed)
        with pytest.raises(ValueError, match="drift"):
            c.verify_work(bad, Tokenizer)


def test_admission_closes_on_failure(authority: Any, monkeypatch: pytest.MonkeyPatch) -> None:
    """REQ-README-9901: the metadata tokenizer closes even when prompt checks fail."""
    root, sources, model = authority
    tok = Tokenizer(model_path="x", vocab_only=True, n_gpu_layers=0, verbose=False)
    monkeypatch.setattr(c.g, "load_tokenizer", lambda *a: tok)
    monkeypatch.setattr(
        c, "measure", lambda *a: (_ for _ in ()).throw(RuntimeError("token failure"))
    )
    with pytest.raises(RuntimeError, match="token failure"):
        c.admission(root, sources, model, Tokenizer)
    assert tok.closed


def check(name: str, passed: bool = True) -> dict[str, Any]:
    return dict(
        name=name, passed=passed, timed_out=False, returncode=0 if passed else 1, wall_time_s=0.01
    )


def test_exact_artifact_identity_before_publication() -> None:
    """REQ-README-9907: exact V836 identity and integer ID are an owned gate."""
    artifact = dict(
        milestone="2026.12.836", task_id="exp9901-readme-cohort-authority", experiment_id=9901
    )
    runner.assert_identity(artifact)
    assert artifact["milestone"] == "2026.12.836"
    assert artifact["task_id"] == "exp9901-readme-cohort-authority"
    assert type(artifact["experiment_id"]) is int and artifact["experiment_id"] == 9901
    for field, value in [
        ("milestone", "2026.12.835"),
        ("task_id", "old"),
        ("experiment_id", 9901.0),
    ]:
        with pytest.raises(AssertionError):
            runner.assert_identity(artifact | {field: value})


def test_runner_qualification_and_health(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """REQ-README-9907: all importer tests execute and failed health stays diagnostic."""
    log = tmp_path / "log"
    log.write_text("FAILED tests/python/old.py::test_old - known\n")
    calls = []

    def command(name: str, argv: list[str], raw: Path, timeout: float) -> dict[str, Any]:
        calls.append((name, argv))
        return check(name) | dict(stdout=c.g.reference(log))

    monkeypatch.setattr(runner, "command", command)
    monkeypatch.setattr(runner, "code_importers", lambda *a: ["tests/python/consumer.py"])
    monkeypatch.setattr(
        runner, "owned_coverage", lambda *a: dict(percent_covered=100.0, excluded=0)
    )
    checks, measured = runner.qualify(tmp_path)
    assert measured["percent_covered"] == 100.0 and all(r["passed"] for r in checks)
    assert "tests/python/consumer.py" in calls[0][1]
    assert set(r["name"] for r in checks) == set(runner.BASE_REQUIRED)
    healthy = runner.health_run(tmp_path)
    assert healthy["affects_gate"] is False and healthy["observed_test_failures"]
    monkeypatch.setattr(
        runner,
        "command",
        lambda name, *a: (
            check(name, False) | dict(timed_out=name == "health", stdout=c.g.reference(log))
        ),
    )
    health = runner.health_run(tmp_path)
    assert health["failed"] == ["older_cohorts"] and health["timeouts"] == ["health"]


def test_owned_coverage_counts_zero_exclusions(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """REQ-README-9907: count statements in BOTH owned production files only."""
    (tmp_path / "coverage").write_bytes(b"fixture")

    class Coverage:
        def __init__(self, **kw: Any) -> None:
            assert kw["config_file"] is False

        def load(self) -> None:
            pass

        def analysis2(self, path: str) -> tuple[Any, ...]:
            return path, [1, 2], [], [2], ""

    monkeypatch.setattr(runner.coverage, "Coverage", Coverage)
    measured = runner.owned_coverage(tmp_path)
    assert measured["percent_covered"] == 50.0 and measured["missing"] == 2
    assert measured["excluded"] == 0 and len(measured["per_file"]) == 2


@pytest.mark.parametrize("failed_gate", [False, True])
def test_main_publication_and_gate_scope(
    authority: Any, monkeypatch: pytest.MonkeyPatch, failed_gate: bool
) -> None:
    """REQ-README-9907: health cannot change readiness; missing gates fail closed."""
    root, sources, model = authority
    work = c.build(root, root / "initial", sources, model, Tokenizer)
    monkeypatch.setattr(c, "build", lambda *a: work)
    monkeypatch.setattr(
        runner,
        "qualify",
        lambda *a: (
            [check(n, not (failed_gate and n == "ruff")) for n in runner.BASE_REQUIRED],
            dict(percent_covered=100.0, excluded=0),
        ),
    )
    monkeypatch.setattr(runner, "command", lambda name, *a: check(name))
    monkeypatch.setattr(
        runner, "verifier_check", lambda v: v | dict(name="verifier_check", max_severity=0)
    )
    monkeypatch.setattr(
        runner,
        "health_run",
        lambda *a: dict(
            ran=["full"],
            passed=[],
            failed=["old"],
            timeouts=[],
            wall_time_s=0.1,
            affects_gate=False,
        ),
    )
    out = root / "deliverable.json"
    argv = ["--date", "20261207", "--raw", str(root / "run"), "--output", str(out)]
    assert runner.main(argv) == int(failed_gate)
    artifact = json.loads(out.read_text())
    runner.assert_identity(artifact)
    assert artifact["gate_policy"] == "current_milestone_only_v1"
    assert artifact["readme_cohort_authority_ready_score"] == int(not failed_gate)
    assert artifact["health_run"]["failed"] == ["old"]
    phases = sorted(artifact["phase_timings_s"].values(), key=lambda p: p["start_s"])
    assert all(a["end_s"] <= b["start_s"] for a, b in zip(phases, phases[1:]))
    assert artifact["task_timestamps"]["ended_at"]
    assert artifact["target_model"]["inference_invoked"] is False
    monkeypatch.setattr(c, "verify_work", lambda *a: True)
    assert runner.main(["--replay-work", str(root / "run/work.json")]) == 0
    with pytest.raises(SystemExit):
        runner.main(["--date", "19990101"])
    monkeypatch.setattr(sys, "argv", [str(SCRIPT), "--replay-work", str(root / "run/work.json")])
    with pytest.raises(SystemExit) as exc:
        runpy.run_path(str(SCRIPT), run_name="__main__")
    assert exc.value.code == 0


def test_heartbeat_and_answer_mismatch(authority: Any, monkeypatch: pytest.MonkeyPatch) -> None:
    """REQ-README-9901 REQ-README-9907: differing suffixes fail; slow loops emit progress."""
    root, sources, model = authority
    raw = c.project([source_row(1)], "train")[0]

    class Mismatch(Tokenizer):
        def tokenize(self, text: bytes, **kwargs: Any) -> list[int]:
            tokens = super().tokenize(text, **kwargs)
            if text.startswith(b"Context:") and not text.endswith(b"Answer:\n"):
                tokens[-1] = 999
            return tokens

    with pytest.raises(ValueError, match="mismatch"):
        c.measure(Mismatch(model_path="x", vocab_only=True, n_gpu_layers=0, verbose=False), raw)
    monkeypatch.setattr(c, "cached_rows", lambda p: [source_row(1, p.stem)])
    ticks = iter(range(0, 1000000, 31))
    monkeypatch.setattr(c.time, "monotonic", lambda: next(ticks))
    clean, inv, excluded = c.admission(root, sources, model, Tokenizer)
    assert len(clean) == 2 and inv["files_checked"] == len(c.PRIOR)
    assert not any(excluded.values())


def test_length_tertiles_do_not_encode_labels(authority: Any) -> None:
    """REQ-README-9903 REQ-README-9904: public length bins must be label independent."""
    root, sources, model = authority
    clean, _, _ = c.admission(root, sources, model, Tokenizer)
    skewed = [
        dict(r, answer_token_count=i % 100 + 10 * r["_label"] + 1) for i, r in enumerate(clean)
    ]
    expected = {}
    for split in ("train", "test"):
        ordered = sorted(
            [r for r in skewed if r["source_split"] == split],
            key=lambda r: (r["answer_token_count"], c.rank(r)),
        )
        for j, tertile in enumerate(c.TERTILES):
            for r in ordered[j * len(ordered) // 3 : (j + 1) * len(ordered) // 3]:
                expected[r["item_id"]] = tertile
    selected = c.partition(skewed)
    assert all(r["answer_length_tertile"] == expected[r["item_id"]] for r in selected)
