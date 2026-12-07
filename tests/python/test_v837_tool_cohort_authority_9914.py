"""REQ-TOOL-9914-1 through REQ-TOOL-9914-8: private tool cohort authority."""

from __future__ import annotations

from collections import Counter
from copy import deepcopy
import importlib.util
import json
from pathlib import Path
import runpy
import sys
from typing import Any

import pytest

from carnot.reporting import tool_cohort_authority_9914 as c

ROOT = Path(__file__).resolve().parents[2]
SCRIPT = ROOT / "scripts/experiments/experiment_9914_v837_tool_cohort_authority.py"
spec = importlib.util.spec_from_file_location("runner9914", SCRIPT)
assert spec and spec.loader
runner = importlib.util.module_from_spec(spec)
spec.loader.exec_module(runner)


class Tokenizer:
    """Byte tokens expose Unicode and literal prompt boundaries without loading weights."""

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


def source_row(i: int, label: int | None = None) -> dict[str, Any]:
    label = i % 2 if label is None else label
    category, subcategory = "fabricated_reference", "identifier"
    return dict(
        dataset="lettucedetect-tool-output",
        _row_index=i,
        context=f"instance{i} " * 13,
        question="why?",
        answer="é" + "x" * (10 + (i % 3) * 10),
        labels=[dict(start=0, end=2, category=category, subcategory=subcategory, label=category)]
        if label
        else [],
        category=category if label else None,
        subcategory=subcategory if label else None,
        metadata=json.dumps(
            dict(instance_id=f"swe-{i}", tool_type="python", is_hallucinated=bool(label))
        ),
    )


@pytest.fixture
def authority(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> tuple[Path, dict[str, Path], Path]:
    """REQ-TOOL-9914-1: test-only pins authenticate real fixture bytes."""
    sources = dict(train=tmp_path / "train.parquet")
    sources["train"].write_text(json.dumps([source_row(i) for i in range(1800)]))
    model = tmp_path / "tokenizer.gguf"
    model.write_bytes(b"fixture vocabulary")
    monkeypatch.setattr(c, "SOURCE_SHA256", c.g.reference(sources["train"])["sha256"])
    monkeypatch.setattr(c, "MODEL_SHA256", c.g.reference(model)["sha256"])
    monkeypatch.setattr(c, "cached_rows", lambda p: json.loads(p.read_text()))
    for exp in c.PRIOR:
        c.g.write_json(
            tmp_path / f"results/raw/experiment_{exp}_fixture/public_roster.json",
            dict(rows=[dict(context="unrelated historical prose")]),
        )
    return tmp_path, sources, model


def test_projection_and_unicode() -> None:
    """REQ-TOOL-9914-2: retain full taxonomy and reject malformed annotations."""
    row = source_row(1)
    rejected = [
        dict(row, dataset="other"),
        dict(row, context=""),
        dict(row, answer="\ud800"),
        dict(row, labels=None),
        dict(row, labels=[dict(start=True, end=2)]),
        dict(row, labels=[dict(start=-1, end=2)]),
        dict(row, labels=[dict(start=0, end=999)]),
        dict(row, metadata="bad"),
        dict(row, metadata="{}"),
        dict(row, metadata=json.dumps(dict(is_hallucinated=False))),
        dict(row, category="other"),
        dict(row, subcategory="other"),
    ]
    clean = c.project([row, *rejected], "train")
    assert len(clean) == 1
    private = c.labels(clean)[0]
    assert private["label"] == 1 and private["tool_type"] == "python"
    assert private["category"] == private["character_spans"][0]["category"]
    assert private["subcategory"] == "identifier"
    assert private["character_spans"][0]["start"] == 0
    assert private["character_spans"][0]["end"] == 2
    assert len(row["answer"][:2].encode()) == 3
    assert c.labels(c.project([source_row(0)], "train"))[0]["category"] is None


def test_authentication_and_real_parquet(authority: Any, monkeypatch: pytest.MonkeyPatch) -> None:
    """REQ-TOOL-9914-1: source and tokenizer authentication fail before parsing."""
    root, sources, model = authority
    import pyarrow as pa
    import pyarrow.parquet as pq

    monkeypatch.undo()
    p = root / "real.parquet"
    pq.write_table(pa.Table.from_pylist([source_row(0), dict(source_row(1), dataset="other")]), p)
    assert len(c.cached_rows(p)) == 1
    with pytest.raises(ValueError, match="authentication"):
        c.admission(root, sources, model, Tokenizer)


def test_balanced_unique_selection(authority: Any) -> None:
    """REQ-TOOL-9914-3: all roles, stream blocks and length strata stay balanced."""
    root, sources, model = authority
    clean, inv, excluded = c.admission(root, sources, model, Tokenizer)
    selected = c.partition(clean + [dict(clean[0], item_id="alternative")])
    assert len(selected) == len({r["instance_id"] for r in selected}) == 900
    assert len({r["context_sha256"] for r in selected}) == 900
    assert c.partition(list(reversed(clean))) == c.partition(clean)
    for role, n in [("TRAIN360", 360), ("CAL240", 240), ("TEST300", 300)]:
        rows = [r for r in selected if r["static_role"] == role]
        assert Counter(r["_label"] for r in rows) == {0: n // 2, 1: n // 2}
        assert set(Counter((r["_label"], r["answer_length_tertile"]) for r in rows).values()) == {
            n // 6
        }
    for block in range(12):
        assert Counter(r["_label"] for r in selected if r["stream_block"] == block) == {
            0: 15,
            1: 15,
        }
    assert not inv["overlap_context_ids"] and not any(excluded.values())
    with pytest.raises(ValueError, match="insufficient"):
        c.partition(clean[:12])
    with pytest.raises(ValueError, match="independence"):
        c.validate_public(c.public_rows(selected[:-1]))


def test_exposure_overflow_and_missing_history(
    authority: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    """REQ-TOOL-9914-4: check answer prose too; historical gaps cannot pass."""
    root, sources, model = authority
    rows = json.loads(sources["train"].read_text())
    rows[0]["answer"] = "unique0 " * 13
    rows[1]["context"] = "x " * 600
    sources["train"].write_text(json.dumps(rows))
    monkeypatch.setattr(c, "SOURCE_SHA256", c.g.reference(sources["train"])["sha256"])
    path = root / f"results/raw/experiment_{c.PRIOR[0]}_fixture/public_roster.json"
    path.unlink()
    c.g.write_json(path, dict(rows=[dict(evidence="UNIQUE0 " * 13), dict(tokens_cond=[1, 2])]))
    clean, inv, excluded = c.admission(root, sources, model, Tokenizer)
    assert excluded["tokens"] == 1 and excluded["exposure"] == 1
    assert inv["overlap_context_ids"] and len(clean) == 1798
    path.unlink()
    with pytest.raises(ValueError, match="missing prior"):
        c.inventory(root, clean)


def test_tokenizer_closes_on_error(authority: Any, monkeypatch: pytest.MonkeyPatch) -> None:
    """REQ-TOOL-9914-1: tokenizer handles close even on unexpected parsing failures."""
    root, sources, model = authority
    tok = Tokenizer(model_path="x", vocab_only=True, n_gpu_layers=0, verbose=False)
    monkeypatch.setattr(c.g, "load_tokenizer", lambda *a: tok)
    monkeypatch.setattr(c, "measure", lambda *a: (_ for _ in ()).throw(RuntimeError("failure")))
    with pytest.raises(RuntimeError):
        c.admission(root, sources, model, Tokenizer)
    assert tok.closed


def test_seal_replay_and_mutations(authority: Any, monkeypatch: pytest.MonkeyPatch) -> None:
    """REQ-TOOL-9914-5 SCENARIO-TOOL-9914-REPLAY: never open retained vault on replay."""
    root, sources, model = authority
    work = c.build(root, root / "work", sources, model, Tokenizer)
    vault = Path(work["evaluator_labels_reference"]["path"])
    data = json.loads(vault.read_text())
    assert {r["label"] for r in data["rows"]} == {0, 1}
    assert all("category" in r and "subcategory" in r and "tool_type" in r for r in data["rows"])
    assert vault.stat().st_mode & 0o777 == 0o400
    assert (
        c.g.read_reference(work["vault_sidecar_reference"])["sha256"]
        == work["evaluator_labels_reference"]["sha256"]
    )
    real_open = Path.open

    def guarded(path: Path, *args: Any, **kwargs: Any) -> Any:
        assert path.name != "evaluator_labels.json", "retained private vault opened"
        return real_open(path, *args, **kwargs)

    monkeypatch.setattr(Path, "open", guarded)
    assert c.verify_work(work, Tokenizer)
    public = c.g.read_reference(work["public_roster_reference"])["rows"]
    assert all(set(r) == c.PUBLIC_FIELDS for r in public)
    assert work["unique_instance_id_count"] == 900
    assert work["vault_preserves_taxonomy_and_spans"] is True
    assert work["roles_sealed_before_label_access"] is True
    for field, value in [
        ("item_count", 899),
        ("target_model", {}),
        ("roles_sealed_timestamp_ns", work["label_materialization_timestamp_ns"]),
    ]:
        with pytest.raises(ValueError, match="drift"):
            c.verify_work(work | {field: value}, Tokenizer)
    bad = deepcopy(work)
    bad["evaluator_labels_reference"]["sha256"] = "sha256:bad"
    with pytest.raises(ValueError, match="vault"):
        c.verify_work(bad, Tokenizer)
    for field, payload in [
        ("protocol_reference", {}),
        ("shard_A_reference", dict(rows=[])),
        ("public_roster_reference", dict(rows=public[::-1])),
    ]:
        bad = work | {field: c.g.write_json(root / f"{field}.json", payload)}
        with pytest.raises(ValueError, match="drift"):
            c.verify_work(bad, Tokenizer)
    for field, value, message in [
        ("label", 1, "public"),
        ("category", "claim", "public"),
        ("total_tokens_cond", 513, "token"),
        ("static_role", "TEST300", "role"),
    ]:
        rows = deepcopy(public)
        rows[0][field] = value
        with pytest.raises(ValueError, match=message):
            c.validate_public(rows)
    manifest = c.protocol()
    assert len(manifest["item_arms"]) == 17
    assert manifest["localization"]["feature_count"] == 6
    assert manifest["ds_cp"]["citation"] == "2510.05566"
    assert manifest["pure_cal240"]["fst_cp"]["n_min"] == 29


def test_heartbeat(authority: Any, monkeypatch: pytest.MonkeyPatch) -> None:
    """REQ-TOOL-9914-8: long loops emit flushed progress without timing gates."""
    root, sources, model = authority
    ticks = iter(range(0, 1000000, 31))
    monkeypatch.setattr(c.time, "monotonic", lambda: next(ticks))
    clean, inv, excluded = c.admission(root, sources, model, Tokenizer)
    assert len(clean) == 1800 and inv["files_checked"] == len(c.PRIOR)
    assert not any(excluded.values())


def check(name: str, passed: bool = True) -> dict[str, Any]:
    return dict(
        name=name, passed=passed, timed_out=False, returncode=0 if passed else 1, wall_time_s=0.01
    )


def test_exact_artifact_identity_before_publication() -> None:
    """REQ-TOOL-9907: exact V837 identity and integer ID are an owned gate."""
    artifact = dict(
        milestone="2026.12.837", task_id="exp9914-tool-cohort-authority", experiment_id=9914
    )
    runner.assert_identity(artifact)
    assert artifact["milestone"] == "2026.12.837"
    assert artifact["task_id"] == "exp9914-tool-cohort-authority"
    assert type(artifact["experiment_id"]) is int and artifact["experiment_id"] == 9914
    for field, value in [
        ("milestone", "2026.12.836"),
        ("task_id", "old"),
        ("experiment_id", 9914.0),
    ]:
        with pytest.raises(AssertionError):
            runner.assert_identity(artifact | {field: value})


def test_runner_qualification_and_health(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """REQ-TOOL-9907: all importer tests execute and failed health stays diagnostic."""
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
    """REQ-TOOL-9907: count statements in BOTH owned production files only."""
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
    """REQ-TOOL-9907: health cannot change readiness; missing gates fail closed."""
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
    assert artifact["tool_cohort_authority_ready_score"] == int(not failed_gate)
    assert artifact["health_run"]["failed"] == ["old"]
    phases = sorted(artifact["phase_timings_s"].values(), key=lambda p: p["start_s"])
    assert all(a["end_s"] <= b["start_s"] for a, b in zip(phases, phases[1:]))
    assert artifact["task_timestamps"]["ended_at"]
    assert artifact["target_model"]["inference_invoked"] is False
    monkeypatch.setattr(c, "verify_work", lambda *a: True)
    assert runner.main(["--replay-work", str(root / "run/work.json")]) == 0
    with pytest.raises(SystemExit):
        runner.main(["--date", "19991401"])
    monkeypatch.setattr(sys, "argv", [str(SCRIPT), "--replay-work", str(root / "run/work.json")])
    with pytest.raises(SystemExit) as exc:
        runpy.run_path(str(SCRIPT), run_name="__main__")
    assert exc.value.code == 0


def test_measurement_deadline(authority: Any, monkeypatch: pytest.MonkeyPatch) -> None:
    """REQ-TOOL-9914-8: the process safety deadline reserves verification time."""
    root, sources, model = authority
    work = c.build(root, root / "initial-deadline", sources, model, Tokenizer)
    monkeypatch.setattr(runner.time, "monotonic", lambda: 0.0)

    def delayed(*args: Any) -> dict[str, Any]:
        monkeypatch.setattr(runner.time, "monotonic", lambda: 3301.0)
        return work

    monkeypatch.setattr(c, "build", delayed)
    with pytest.raises(RuntimeError, match="deadline"):
        runner.main(
            ["--raw", str(root / "deadline"), "--output", str(root / "no-publication.json")]
        )
    assert not (root / "no-publication.json").exists()


def test_frozen_upstream_analysis_definitions() -> None:
    """REQ-TOOL-9914-6: preregistration matches the V837 contract design exactly."""
    plan = c.protocol()
    assert plan["item_arms"][:8] == [
        "localized_contrastive_energy",
        "probability_length_rich",
        "combined_rich",
        "legacy_raw_energy",
        "energy_donor",
        "length_only",
        "kan_tsl_energy",
        "svgp_kan_energy",
    ]
    assert len(plan["transfer_authorities"]) == 8
    assert len(plan["localization"]["energy_features"]) == 6
    assert len(plan["localization"]["probability_features"]) == 6
    assert "delta_D_ctx_t" in plan["localization"]["energy_features"]
    assert plan["localization"]["temporal_window_size"] == 5
    assert len(plan["localization"]["heads"]) == 4


def test_exposure_includes_retained_contract_copies(authority: Any) -> None:
    """REQ-TOOL-9914-4: contract-retained public rosters also count as exposure."""
    root, sources, _ = authority
    row = c.project(json.loads(sources["train"].read_text())[:1], "train")[0]
    path = root / "results/raw/experiment_9747_contract/retained/public_roster.json"
    c.g.write_json(path, dict(rows=[dict(context=row["context"])]))
    inv = c.inventory(root, [row])
    assert inv["files_checked"] == len(c.PRIOR) + 1
    assert inv["overlap_context_ids"] == [row["context_sha256"]]
