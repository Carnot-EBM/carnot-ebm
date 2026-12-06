"""REQ-SUMM-SOURCE-9888 / TOKENS / EXPOSURE / SEAL / PROTOCOL / GATES.

Invented corpora exercise sealing and replay while denying evaluator reads.
"""

from __future__ import annotations

from collections import Counter
import copy
import json
from pathlib import Path
import runpy
import sys
from typing import Any

import pytest

from carnot.reporting import summ_cohort_authority_9888 as c
import experiment_9888_v835_summ_cohort_authority as r


class Tokenizer:
    def __init__(self, **kwargs: Any) -> None:
        assert kwargs == dict(
            model_path=kwargs["model_path"], vocab_only=True, n_gpu_layers=0, verbose=False
        )

    def tokenize(self, text: bytes, **kwargs: Any) -> list[int]:
        assert kwargs == dict(add_bos=False, special=False)
        return list(text)

    def close(self) -> None:
        pass


def source_rows() -> list[c.Json]:
    return [
        dict(
            document=f"Document {i}.",
            right_summary=f"Fact {i}" + "x" * (i % 30),
            hallucinated_summary=f"False {i}" + "x" * (i % 30),
        )
        for i in range(1000)
    ]


def fixture(root: Path, monkeypatch: pytest.MonkeyPatch) -> tuple[Path, Path]:
    source, model = root / "source.arrow", root / "model.gguf"
    source.write_bytes(b"pinned fixture")
    model.write_bytes(b"vocabulary fixture")
    monkeypatch.setattr(c, "SOURCE_SHA256", c.g.reference(source)["sha256"])
    monkeypatch.setattr(c, "MODEL_SHA256", c.g.reference(model)["sha256"])
    monkeypatch.setattr(c, "cached_rows", lambda path: source_rows())
    for exp in c.PRIOR:
        c.g.write_json(
            root / f"results/raw/experiment_{exp}_fixture/public_roster.json",
            dict(rows=[dict(question="unrelated old corpus", tokens_cond=[1, 2])]),
        )
    return source, model


def test_source_projection(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """REQ-SUMM-SOURCE-9888: offline exact cache and normalized deduplication."""
    source = tmp_path / "source.arrow"
    source.write_bytes(b"cache")
    import datasets

    class Dataset:
        cache_files = [dict(filename=str(source))]

        def __iter__(self) -> Any:
            return iter(source_rows()[:1])

    calls = []

    def load(*args: Any, **kwargs: Any) -> Any:
        import os

        assert os.environ["HF_DATASETS_OFFLINE"] == "1"
        calls.append((args, kwargs))
        return Dataset()

    monkeypatch.setattr(datasets, "load_dataset", load)
    assert len(c.cached_rows(source)) == 1
    assert calls[0] == (
        ("pminervini/HaluEval", "summarization"),
        dict(split="data", download_mode="reuse_cache_if_exists"),
    )
    with pytest.raises(ValueError, match="cache"):
        c.cached_rows(tmp_path / "wrong.arrow")
    rows = source_rows()[:1]
    rows += [
        dict(rows[0], **change)
        for change in [
            dict(document=""),
            dict(right_summary=None),
            dict(hallucinated_summary=rows[0]["right_summary"]),
            dict(document="DOCUMENT 0."),
        ]
    ]
    assert len(c.project(rows)) == 1
    assert c.document_hash(" Ａ  B\n") == c.document_hash("a b")
    padded = {k: "\n " + v + " \n" for k, v in source_rows()[0].items()}
    projected = c.project([padded])[0]
    assert all(projected[k] == v for k, v in padded.items())


def test_blind_build_and_replay(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """REQ-SUMM-SEAL-9888: seal first and balance independent documents."""
    source, model = fixture(tmp_path, monkeypatch)
    original = Path.open

    def guard(path: Path, mode: str = "r", *args: Any, **kwargs: Any) -> Any:
        assert path.name != "evaluator_labels.json" or mode == "xb"
        return original(path, mode, *args, **kwargs)

    monkeypatch.setattr(Path, "open", guard)
    work = c.build(tmp_path, tmp_path / "raw", source, model, Tokenizer)
    assert work["item_count"] == work["unique_document_count"] == 900
    assert work["split_counts"] == dict(TRAIN450=450, CAL150=150, TEST300=300)
    assert work["tertile_counts"] == dict.fromkeys(c.TERTILES, 300)
    assert work["roles_sealed_before_label_access"] and work["evaluator_labels_unopened"]
    assert work["target_model"] == c.target_model(work["model_reference"])
    assert c.verify_work(work, Tokenizer)
    seal = c.g.read_reference(work["seal_reference"])
    rows = c.verify_seal(work["seal_reference"])["rows"]
    assert all("label" not in row and "right_summary" not in row for row in rows)
    labels = c.labels(rows)
    for key in ("static_role", "summary_length_tertile", "shard"):
        for group in {v[key] for v in rows}:
            counts = Counter(
                y["label"] for x, y in zip(rows, labels, strict=True) if x[key] == group
            )
            assert counts[0] == counts[1]
    for role in ("TRAIN450", "CAL150", "TEST300"):
        for tertile in c.TERTILES:
            counts = Counter(
                y["label"]
                for x, y in zip(rows, labels, strict=True)
                if x["static_role"] == role and x["summary_length_tertile"] == tertile
            )
            assert counts[0] == counts[1]
    assert seal["roles_sealed_monotonic_ns"] < work["label_assignment_monotonic_ns"]
    assert (
        c.rank(rows[0])
        == c.hashlib.sha256(("9888:rank:" + rows[0]["document_sha256"]).encode()).hexdigest()
    )


def test_protocol_and_tokens() -> None:
    """REQ-SUMM-PROTOCOL-9888 / REQ-SUMM-TOKENS-9888."""
    p = c.protocol()
    fst = p["zero_leakage_pure_cal150"]["fst_cp"]
    assert fst["delta_primary"] == 0.05 and fst["primary_alpha"] == 0.1
    assert [fst["support_plans"][str(a)]["n_min"] for a in (0.1, 0.2, 0.4)] == [29, 14, 6]
    assert fst["cal150_access_for_sequence"] is False
    assert p["zero_leakage_pure_cal150"]["temperature"]["folds"] == 5
    assert len(p["transfer_matrix"]["sources"]) == 6
    assert p["lane_b2"]["cfc_pac"]["citation"] == "2603.27403"
    row = c.project(source_rows()[:1])[0]
    tok = Tokenizer(model_path="fixture", vocab_only=True, n_gpu_layers=0, verbose=False)
    arms = c.measure(tok, row, row["right_summary"])
    assert (
        bytes(arms["tokens_cond"]).decode()
        == f"Document:\n{row['document']}\n\nSummary:\n{row['right_summary']}"
    )
    assert (
        arms["tokens_cond"][arms["answer_start"] :]
        == arms["tokens_uncond"][arms["answer_start_uncond"] :]
    )

    class Merged(Tokenizer):
        def tokenize(self, text: bytes, **kwargs: Any) -> list[int]:
            return [1] if text.endswith(b"\n") else [2]

    with pytest.raises(ValueError, match="boundary"):
        c.measure(
            Merged(model_path="fixture", vocab_only=True, n_gpu_layers=0, verbose=False),
            row,
            "answer",
        )
    clean, rejected = c.eligible(
        [row, dict(row, right_summary="x" * 600), dict(row, document="x" * 600)], tok
    )
    assert len(clean) == 1 and rejected["tokens"] == 2
    assert (
        c.eligible(
            [row], Merged(model_path="fixture", vocab_only=True, n_gpu_layers=0, verbose=False)
        )[1]["tokens"]
        == 1
    )
    with pytest.raises(ValueError, match="300"):
        c.partition(clean)


def test_exposure(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """REQ-SUMM-EXPOSURE-9888: every prior roster, body-only, fail closed."""
    source, _ = fixture(tmp_path, monkeypatch)
    row = c.project(source_rows()[:1])[0]
    row["document"] = " ".join(f"word{i}" for i in range(15))
    path = tmp_path / f"results/raw/experiment_{c.PRIOR[0]}_fixture/public_roster.json"
    c.g.write_json(
        path,
        dict(
            rows=[
                dict(
                    question=row["document"].upper(),
                    tokens_cond=[123, 456],
                    candidate=["irrelevant"],
                    nested=dict(unknown="ignored"),
                )
            ]
        ),
        immutable=False,
    )
    inv = c.inventory(tmp_path, [row])
    assert inv["overlap_document_ids"] == [row["document_sha256"]]
    assert inv["files_checked"] == 10
    path.unlink()
    with pytest.raises(ValueError, match="missing prior"):
        c.inventory(tmp_path, [row])
    monkeypatch.setattr(c, "SOURCE_SHA256", "wrong")
    with pytest.raises(ValueError, match="authentication"):
        c.build(tmp_path, tmp_path / "raw", source, source, Tokenizer)


def test_rehashed_tamper(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """SCENARIO-SUMM-REPLAY-9888: reject public and private metadata drift."""
    source, model = fixture(tmp_path, monkeypatch)
    work = c.build(tmp_path, tmp_path / "raw", source, model, Tokenizer)
    seal = c.g.read_reference(work["seal_reference"])
    rows = c.g.read_reference(seal["public_roster_reference"])["rows"]
    for key, value in [
        ("source_reference", dict(path=str(source), sha256="wrong")),
        ("item_count", 899),
        ("public_roster_reference", {}),
        ("label_assignment_monotonic_ns", 0),
        ("target_model", dict(work["target_model"], inference_weights_loaded=True)),
    ]:
        changed = dict(work, **{key: value})
        with pytest.raises(ValueError):
            c.verify_work(changed, Tokenizer)
    vault = Path(work["evaluator_labels_reference"]["path"])
    vault.chmod(0o600)
    with pytest.raises(ValueError, match="vault"):
        c.verify_work(work, Tokenizer)
    vault.chmod(0o400)
    for kind in ["size", "role", "tokens", "protocol", "shard", "roles"]:
        bad, altered = copy.deepcopy(seal), copy.deepcopy(rows)
        if kind == "size":
            altered.pop()
        elif kind == "role":
            altered[0]["static_role"] = "TEST300"
        elif kind == "tokens":
            altered[0]["answer_start"] = 999
        elif kind == "protocol":
            bad["protocol_reference"] = c.g.write_json(tmp_path / "bad-protocol.json", {})
        elif kind == "shard":
            bad["shard_A_reference"] = c.g.write_json(tmp_path / "bad-shard.json", dict(rows=[]))
        else:
            bad["role_roster_reference"] = c.g.write_json(
                tmp_path / "bad-roles.json", dict(rows=[])
            )
        if kind == "role":
            bad["role_roster_reference"] = c.g.write_json(
                tmp_path / "altered-roles.json",
                dict(rows=[{k: row[k] for k in c.ROLE_FIELDS} for row in altered]),
            )
        bad["public_roster_reference"] = c.g.write_json(
            tmp_path / f"{kind}-rows.json", dict(rows=altered)
        )
        ref = c.g.write_json(tmp_path / f"{kind}-seal.json", bad)
        with pytest.raises(ValueError):
            c.verify_seal(ref)
    path = tmp_path / f"results/raw/experiment_{c.PRIOR[0]}_fixture/public_roster.json"
    c.g.write_json(path, dict(rows=[dict(document="changed")]), immutable=False)
    with pytest.raises(ValueError, match="inventory"):
        c.verify_work(work, Tokenizer)


def receipt(name: str, passed: bool = True) -> c.Json:
    return dict(
        name=name, passed=passed, returncode=0 if passed else 1, timed_out=False, wall_time_s=0.0
    )


def test_qualification(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """REQ-SUMM-GATES-9888: real importer tests and owned coverage required."""
    monkeypatch.setattr(r, "code_importers", lambda *args: ["tests/test_consumer.py"])
    commands = []

    def command(name: str, argv: list[str], raw: Path, timeout: float) -> c.Json:
        commands.append(argv)
        return receipt(name)

    monkeypatch.setattr(r, "command", command)
    monkeypatch.setattr(r, "owned_coverage", lambda raw: dict(percent_covered=100.0, excluded=0))
    assert all(x["passed"] for x in r.qualify(tmp_path)[0])
    assert "tests/test_consumer.py" in commands[0]
    monkeypatch.setattr(r, "owned_coverage", lambda raw: dict(percent_covered=99.0, excluded=0))
    assert not r.qualify(tmp_path)[0][-1]["passed"]


def test_coverage_measurement(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """REQ-SUMM-GATES-9888: missing and excluded statements stay visible."""

    class Coverage:
        def __init__(self, **kwargs: Any) -> None:
            pass

        def load(self) -> None:
            pass

        def analysis2(self, path: str) -> Any:
            return path, [1, 2], [], [2], ""

    monkeypatch.setattr(r.coverage, "Coverage", Coverage)
    (tmp_path / "coverage").write_bytes(b"fixture")
    result = r.owned_coverage(tmp_path)
    assert result["percent_covered"] == 50.0 and result["missing"] == 2


@pytest.mark.parametrize("failed", [False, True])
def test_runner_identity_and_gate_isolation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, failed: bool
) -> None:
    """REQ-SUMM-GATES-9888: exact V835 identity precedes publication."""
    source, model = fixture(tmp_path, monkeypatch)
    work = c.build(tmp_path, tmp_path / "raw", source, model, Tokenizer)
    monkeypatch.setattr(c, "build", lambda *args: copy.deepcopy(work))
    monkeypatch.setattr(
        r,
        "qualify",
        lambda raw: (
            [receipt(n, not failed) for n in r.BASE_REQUIRED],
            dict(percent_covered=100.0, excluded=0),
        ),
    )
    monkeypatch.setattr(r, "command", lambda name, *args: receipt(name))
    monkeypatch.setattr(
        r, "verifier_check", lambda check: dict(check, name="verifier_check", max_severity=0)
    )
    health = dict(
        ran=["full"], passed=[], failed=["full"], timeouts=[], wall_time_s=1.0, affects_gate=False
    )
    monkeypatch.setattr(r, "health_run", lambda raw: health)
    output = tmp_path / "artifact.json"
    assert r.main(["--output", str(output), "--raw", str(tmp_path / "invocation")]) == int(failed)
    artifact = json.loads(output.read_text())
    assert artifact["milestone"] == "2026.12.835"
    assert artifact["task_id"] == "exp9888-summ-cohort-authority"
    assert type(artifact["experiment_id"]) is int and artifact["experiment_id"] == 9888
    assert artifact["summ_cohort_authority_ready_score"] == int(not failed)
    assert artifact["health_run"]["affects_gate"] is False
    assert artifact["outside_checkout_cold_replay"]["returncode"] == 0
    original_verify = c.verify_work
    monkeypatch.setattr(c, "verify_work", lambda value: original_verify(value, Tokenizer))
    assert r.main(["--replay-work", str(tmp_path / "invocation/work.json")]) == 0
    with pytest.raises(SystemExit):
        r.main(["--date", "wrong"])
    with pytest.raises(AssertionError):
        r.assert_identity(dict(artifact, milestone="2026.12.832"))
    monkeypatch.setattr(r, "command", lambda name, *args: receipt(name, False))
    with pytest.raises(AssertionError, match="cold replay"):
        r.main(["--raw", str(tmp_path / "failed-replay")])


def test_health(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """REQ-SUMM-GATES-9888: failures/timeouts never alter owned gates."""

    def command(name: str, *args: Any) -> c.Json:
        path = tmp_path / (name + ".stdout")
        path.write_text("FAILED test_old.py::test_old\n")
        return dict(receipt(name, False), timed_out=name == "health", stdout=dict(path=str(path)))

    monkeypatch.setattr(r, "command", command)
    health = r.health_run(tmp_path)
    assert health["failed"] == ["older_cohorts"] and health["timeouts"] == ["health"]
    assert health["observed_test_failures"] and health["affects_gate"] is False


def test_cli_entry(monkeypatch: pytest.MonkeyPatch) -> None:
    """REQ-SUMM-GATES-9888: direct script entry and isolated replay route."""
    monkeypatch.setattr(sys, "argv", [r.__file__, "--date", "invalid"])
    with pytest.raises(SystemExit):
        runpy.run_path(r.__file__, run_name="__main__")


def test_boundary_and_heartbeats(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """REQ-SUMM-TOKENS-9888 / EXPOSURE: fail closed; keep long loops observable."""
    from itertools import count

    source, _ = fixture(tmp_path, monkeypatch)
    ticks = count(0, 61)
    monkeypatch.setattr(c.time, "monotonic", lambda: next(ticks))
    row = c.project(source_rows()[:1])[0]
    c.inventory(tmp_path, [row])
    c.eligible(
        [row],
        Tokenizer(model_path=str(source), vocab_only=True, n_gpu_layers=0, verbose=False),
    )

    class NoSuffix(Tokenizer):
        def tokenize(self, text: bytes, **kwargs: Any) -> list[int]:
            return [1]

    with pytest.raises(ValueError, match="boundary mismatch"):
        c.measure(
            NoSuffix(model_path="fixture", vocab_only=True, n_gpu_layers=0, verbose=False),
            row,
            "answer",
        )
