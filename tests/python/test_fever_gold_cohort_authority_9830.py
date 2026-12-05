"""REQ-REPORT-9830-BLIND/EXPOSURE/TOKENS/PROTOCOL/GATES: synthetic corpora only."""

from __future__ import annotations

from collections import Counter
import copy
import json
from pathlib import Path
import runpy
import sys
from typing import Any

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from carnot.reporting import fever_gold_cohort_authority_9830 as c
import experiment_9830_v830_fever_gold_cohort_authority as r


class Tokenizer:
    """Byte tokens make boundary mistakes visible without any model access."""

    def __init__(self, **kwargs: Any) -> None:
        assert kwargs == dict(
            model_path=kwargs["model_path"], vocab_only=True, n_gpu_layers=0, verbose=False
        )

    def tokenize(self, text: bytes, **kwargs: Any) -> list[int]:
        assert kwargs == dict(add_bos=False, special=False)
        return list(text)

    def close(self) -> None:
        pass


def fixture(root: Path, monkeypatch: pytest.MonkeyPatch) -> tuple[Path, Path]:
    """A local Arrow stream preserves the real schema but invents every claim."""
    source, model = root / "source.arrow", root / "model.gguf"
    rows = [
        dict(
            id=f"id{i}",
            original_id=i,
            claim=f"Claim unique {i}.",
            evidence=[[f"Title_{i}", "0", f"Evidence unique {i}."]],
            label="SUPPORTS" if i % 2 == 0 else "REFUTES",
        )
        for i in range(1000)
    ]
    rows += [
        dict(rows[0], id="nei", label="NOT ENOUGH INFO"),
        dict(rows[0], id="empty", claim=""),
        dict(rows[0], id="long", claim="x" * 1601),
    ]
    table = pa.Table.from_pylist(rows)
    with pa.OSFile(str(source), "wb") as stream, pa.ipc.new_stream(stream, table.schema) as writer:
        writer.write_table(table)
    model.write_bytes(b"fake vocabulary")
    monkeypatch.setattr(c, "SOURCE_SHA256", c.g.reference(source)["sha256"])
    monkeypatch.setattr(c, "MODEL_SHA256", c.g.reference(model)["sha256"])
    return source, model


def build(root: Path, monkeypatch: pytest.MonkeyPatch) -> c.Json:
    source, model = fixture(root, monkeypatch)
    return c.build(root, root / "raw", source, model, Tokenizer)


def test_blind_build(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """SCENARIO-REPORT-9830-BLIND: source strata precede seal, outcomes follow it."""
    original = c.evaluator_rows
    calls = []

    def guarded(source: Path, seal: c.Json) -> list[c.Json]:
        assert len(c.verify_seal(seal)["rows"]) == 900
        calls.append("authenticated")
        outcomes = original(source, seal)
        assert Counter(row["label"] for row in outcomes) == {0: 450, 1: 450}
        assert all(row["label"] == int(row["item_id"].split("id")[-1]) % 2 for row in outcomes)
        return outcomes

    monkeypatch.setattr(c, "evaluator_rows", guarded)
    original_open = Path.open

    def unopened(path: Path, mode: str = "r", *args: Any, **kwargs: Any) -> Any:
        assert path.name != "evaluator_labels.json" or mode == "xb"
        return original_open(path, mode, *args, **kwargs)

    monkeypatch.setattr(Path, "open", unopened)
    work = build(tmp_path, monkeypatch)
    roster = c.g.read_reference(work["public_roster_reference"])["rows"]
    assert calls == ["authenticated"]
    assert len(roster) == len({row["item_id"] for row in roster}) == 900
    assert Counter(row["static_role"] for row in roster) == {
        "TRAIN450": 450,
        "CAL150": 150,
        "TEST300": 300,
    }
    for role in ["TRAIN450", "CAL150", "TEST300"]:
        balance = Counter(
            int(row["original_id"]) % 2 for row in roster if row["static_role"] == role
        )
        assert balance[0] == balance[1]
    for shard in "abc":
        rows = c.g.read_reference(work[f"shard_{shard}_reference"])["rows"]
        assert len(rows) == 300 and Counter(int(row["original_id"]) % 2 for row in rows) == {
            0: 150,
            1: 150,
        }
    assert not any(k in row for row in roster for k in ["label", "stratum"])
    assert work["roles_sealed_before_label_access"] and work["evaluator_labels_unopened"]
    assert c.verify_work(work, Tokenizer)
    assert work["phase_timings_s"]["exposure_scan_files_checked"] == 0
    assert work["target_model"]["inference_weights_loaded"] is False
    assert (
        c.clean_evidence([["T", "1", "A -LRB- fact -RRB- ."], ["T", "1", "A -LRB- fact -RRB- ."]])
        == "A (fact)."
    )
    with pytest.raises(ValueError, match="evidence"):
        c.clean_evidence([["bad"]])
    with pytest.raises(FileExistsError):
        c.write_vault(Path(work["evaluator_labels_reference"]["path"]), {})


def test_tokens_and_filters() -> None:
    """SCENARIO-REPORT-9830-TOKENS: exact templates and merged boundaries."""
    model = Tokenizer(model_path="fixture", vocab_only=True, n_gpu_layers=0, verbose=False)
    row = dict(id="x", original_id=1, claim="abc", evidence="e", stratum="SUPPORTS")
    value = c.token_lengths(model, row)
    assert bytes(value["tokens_cond"]) == b"Evidence: e\nClaim: abc\n"
    assert bytes(value["tokens_uncond"]) == b"Claim: abc\n"
    assert bytes(value["tokens_cond"][value["answer_start"] : value["answer_end"]]) == b" abc"
    row["evidence"] += "x" * (512 - value["total_tokens_cond"])
    empty = dict(id_overlap_ids=[], prose_overlap_ids=[])
    assert c.eligible([row], empty, model)[0][0]["total_tokens_cond"] == 512
    assert c.eligible([dict(row, evidence=row["evidence"] + "x")], empty, model)[1]["tokens"] == 1
    assert c.eligible([dict(row, claim="")], empty, model)[1]["tokens"] == 1

    class Broken(Tokenizer):
        def tokenize(self, text: bytes, **kwargs: Any) -> list[int]:
            return [len(text)]

    bad = Broken(model_path="fixture", vocab_only=True, n_gpu_layers=0, verbose=False)
    assert c.eligible([row], empty, bad)[1]["tokens"] == 1

    class Contextual(Tokenizer):
        def tokenize(self, text: bytes, **kwargs: Any) -> list[int]:
            result = list(text)
            if text.startswith(b"Evidence:") and text.endswith(b"\n"):
                result[-2] += 1
            return result

    with pytest.raises(ValueError, match="mismatch"):
        c.token_lengths(
            Contextual(model_path="x", vocab_only=True, n_gpu_layers=0, verbose=False), row
        )
    row.update(evidence="short", claim="a short claim")
    clean, rejected = c.eligible(
        [row, dict(row, id="y"), dict(row, id="z")], dict(empty, id_overlap_ids=["z"]), model
    )
    assert len(clean) == 1 and rejected == dict(exposure=1, duplicate=1, tokens=0)
    with pytest.raises(ValueError, match="450"):
        c.partition(clean)


def test_exposure_bounded(tmp_path: Path) -> None:
    """SCENARIO-REPORT-9830-EXPOSURE: canonical IDs, prose, formats and skips."""
    prose = " ".join(f"word{i}" for i in range(14))
    rows = [
        dict(id="x", original_id=1, claim="claim", evidence=prose),
        dict(id="y", original_id=2, claim="claim", evidence="unseen"),
    ]
    put = c.g.write_json
    put(tmp_path / "results/experiment_1_fever_pilot.json", dict(example_id="fever-2"))
    put(
        tmp_path / "results/raw/prior_cohort_authority/public_roster.json", dict(body=prose.upper())
    )
    put(
        tmp_path / "results/raw/experiment_9830_cohort_authority/public_roster.json",
        dict(body="own"),
    )
    put(tmp_path / "results/experiment_9830_fever.json", dict(body="own"))
    put(tmp_path / "results/experiment_2_halueval.json", dict(source_row_id="halueval/qa:y"))
    (tmp_path / "data/fever.jsonl").parent.mkdir(parents=True, exist_ok=True)
    (tmp_path / "data/fever.jsonl").write_text(
        json.dumps(dict(dataset="FEVER", source_id="x")) + "\n"
    )
    (tmp_path / "data/fever.csv").write_text("original_id,claim\n2,old\n")
    (tmp_path / "data/fever.tsv").write_text("original_id\tclaim\n1\told\n")
    pq.write_table(
        pa.Table.from_pylist([dict(item_id="fever/gold:y")]), tmp_path / "data/fever.parquet"
    )
    (tmp_path / "data/fever.txt").write_text(prose)
    (tmp_path / "data/fever.npy").write_bytes(b"not a corpus")
    (tmp_path / "results/experiment_3_halueval_metrics.json").write_text("x" * 5_000_001)
    (tmp_path / "results/unrelated.json").write_text(prose)
    inv = c.inventory(tmp_path, rows)
    assert inv["id_overlap_ids"] == ["x", "y"] and inv["prose_overlap_ids"] == ["x"]
    assert inv["files_checked"] == 8
    assert c.historical_files(tmp_path) == sorted(Path(x["path"]) for x in inv["files"])
    assert c.identity("x") == "fever/gold:x"


def test_protocol() -> None:
    """SCENARIO-REPORT-9830-PROTOCOL: exact future statistical plans are sealed."""
    p = c.protocol()
    assert p["bootstrap"]["sample_size"] == 300
    assert p["bootstrap"]["draws"] == 10000 and p["bootstrap"]["seed"] == 9830
    assert p["bootstrap"]["tail"] == 0.025 and p["bootstrap"]["quantile_method"] == "linear"
    assert p["selective_certification"]["alpha"] == [0.1, 0.2, 0.4]
    assert p["selective_certification"]["delta"] == 0.05
    assert p["selective_certification"]["grid"] == [j / 100 for j in range(101)]
    assert "Exp9825" in p["cross_dataset_transfer"]["source"]
    assert p["cross_dataset_transfer"]["target"] == "V831 FEVER Gold Evidence"
    assert len(p["localized_contrastive_energy"]) == 16
    assert len(p["probability_length_rich"]) == 14


def test_tamper_and_authentication(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """SCENARIO-REPORT-9830-GATES: rehashing a changed roster cannot rescue it."""
    source, model = fixture(tmp_path, monkeypatch)
    pin = c.SOURCE_SHA256
    monkeypatch.setattr(c, "SOURCE_SHA256", "wrong")
    with pytest.raises(ValueError, match="authentication"):
        c.build(tmp_path, tmp_path / "raw", source, model, Tokenizer)
    monkeypatch.setattr(c, "SOURCE_SHA256", pin)
    work = c.build(tmp_path, tmp_path / "raw", source, model, Tokenizer)
    seal = c.g.read_reference(work["seal_reference"])
    for key, value in [
        ("max_total_tokens", 999),
        ("label_access_monotonic_ns", 0),
        ("public_roster_reference", {}),
        ("eligible_candidate_count", 1),
    ]:
        with pytest.raises(ValueError):
            c.verify_work(dict(work, **{key: value}), Tokenizer)
    bad = copy.deepcopy(work)
    bad["model_reference"]["sha256"] = "wrong"
    with pytest.raises(ValueError, match="authentication"):
        c.verify_work(bad, Tokenizer)
    for key, update in [
        ("protocol_reference", dict(changed=True)),
        ("shard_a_reference", dict(rows=[])),
    ]:
        altered = dict(seal, **{key: c.g.write_json(tmp_path / (key + ".json"), update)})
        with pytest.raises(ValueError):
            c.verify_seal(c.g.write_json(tmp_path / "bad_seal.json", altered, immutable=False))
    empty_ref = c.g.write_json(tmp_path / "empty_roster.json", dict(rows=[]))
    with pytest.raises(ValueError, match="size"):
        c.verify_seal(
            c.g.write_json(
                tmp_path / "empty_seal.json", dict(seal, public_roster_reference=empty_ref)
            )
        )
    for field, value in [("static_role", "wrong"), ("answer_token_count", 0), ("label", 0)]:
        roster = c.g.read_reference(work["public_roster_reference"])
        roster["rows"][0][field] = value
        altered = dict(
            seal,
            public_roster_reference=c.g.write_json(
                tmp_path / "bad_roster.json", roster, immutable=False
            ),
        )
        with pytest.raises(ValueError):
            c.verify_seal(c.g.write_json(tmp_path / "bad_seal.json", altered, immutable=False))
    c.g.write_json(tmp_path / "data/fever_new.json", dict(body="new historical input"))
    with pytest.raises(ValueError, match="inventory"):
        c.verify_work(work, Tokenizer)


def test_importers_coverage_and_gates(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """SCENARIO-REPORT-9830-GATES: AST catches real imports and ignores prose."""
    base = tmp_path / "tests/python"
    base.mkdir(parents=True)
    (base / "skip.txt").write_text("not Python")
    stem = Path(r.OWNED[0]).stem
    for name, source in {
        "direct": f"from carnot.reporting import {stem}",
        "dynamic": f'importlib.import_module("carnot.reporting.{stem}")',
        "builtin": f'__import__("{stem}")',
        "mention": f'x="{stem}"',
        "bad": f"{stem} !!!",
        "other": "x=1",
    }.items():
        (base / f"test_{name}.py").write_text(source)
    assert r.importers(tmp_path) == [
        f"tests/python/test_{n}.py" for n in ["bad", "builtin", "direct", "dynamic"]
    ]

    class Cov:
        def __init__(self, **kwargs: Any) -> None:
            pass

        def load(self) -> None:
            pass

        def analysis2(self, path: str) -> Any:
            return path, [1, 2], [], [], ""

    monkeypatch.setattr(r.coverage, "Coverage", Cov)
    (tmp_path / "coverage").touch()
    assert r.owned_coverage(tmp_path)["percent_covered"] == 100.0
    commands = []

    def command(name: str, argv: list[str], *args: Any) -> c.Json:
        commands.append(argv)
        return dict(name=name, passed=True)

    monkeypatch.setattr(r, "command", command)
    monkeypatch.setattr(r, "importers", lambda root: ["tests/python/test_existing.py"])
    checks, measured = r.qualify(tmp_path)
    assert all(
        check["passed"] for check in checks if check["name"] != "ast_zero_preexisting_importers"
    )
    assert any("tests/python/test_existing.py" in argv for argv in commands)
    assert measured["excluded"] == 0


def test_runner_main(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """SCENARIO-REPORT-9830-GATES: old suite failures cannot change readiness."""
    work = build(tmp_path, monkeypatch)
    monkeypatch.setattr(c, "build", lambda *args: work)
    monkeypatch.setattr(c, "verify_work", lambda *args: True)
    monkeypatch.setattr(
        r,
        "qualify",
        lambda raw: (
            [
                dict(name=name, passed=True)
                for name in [
                    "owned_tests",
                    "ast_zero_preexisting_importers",
                    "ruff",
                    "format",
                    "mypy",
                    "spec_coverage",
                    "owned_statement_coverage",
                ]
            ],
            dict(percent_covered=100.0),
        ),
    )
    log = tmp_path / "health.log"
    log.write_text("FAILED tests/python/test_old.py::test_old - historical\n")
    report = tmp_path / "verifier.json"
    report.write_text(json.dumps(dict(reports=[dict(max_severity=0, flags=[])])))

    def command(name: str, *args: Any) -> c.Json:
        return dict(
            name=name,
            returncode=0,
            passed=name != "health",
            timed_out=name == "health",
            wall_time_s=0.0,
            stdout=c.g.reference(report if name == "adversarial" else log),
            stderr=c.g.reference(log),
        )

    monkeypatch.setattr(r, "command", command)
    raw, out = tmp_path / "run", tmp_path / "result.json"
    args = ["--raw", str(raw), "--output", str(out), "--date", "20261205"]
    assert r.main(args) == 0
    result = json.loads(out.read_text())
    assert result["fever_cohort_authority_ready_score"] == 1
    assert result["health_run"]["affects_gate"] is False and result["health_run"]["timeouts"]
    assert result["MODEL_SPECS"] == [] and result["gate_policy"] == "current_milestone_only_v1"
    assert result["health_run"]["observed_test_failures"]
    assert r.main(args) == 0
    assert r.main(["--replay-work", str(raw / "work.json")]) == 0
    assert r.main(["--verify-seal", work["seal_reference"]["path"]]) == 0
    monkeypatch.setattr(r, "qualify", lambda raw: ([dict(name="owned", passed=False)], {}))
    assert r.main(args) == 1 and json.loads(out.read_text())["verdict_class"] == "null"
    monkeypatch.setattr(r, "qualify", lambda raw: ([], {}))
    assert r.main(args) == 1
    with pytest.raises(SystemExit):
        r.main(["--date", "wrong"])
    monkeypatch.setattr(sys, "argv", ["authority", "--verify-seal", work["seal_reference"]["path"]])
    with pytest.raises(SystemExit) as exitcode:
        runpy.run_path(str(c.ROOT / r.OWNED[1]), run_name="__main__")
    assert exitcode.value.code == 0


def test_scan_formats_and_progress(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """SCENARIO-REPORT-9830-EXPOSURE: heartbeat paths use clocks without latency gates."""
    from itertools import count

    source, model = fixture(tmp_path, monkeypatch)
    data = tmp_path / "data"
    data.mkdir()
    (data / "fever.arrow").write_bytes(source.read_bytes())
    c.g.write_json(
        tmp_path / "results/raw/prior_cohort_authority/manifest.json",
        dict(rows=[dict(source_ids=[1, 2], tokens=[1, 2, 3])]),
    )
    tick = count(0, 61)
    monkeypatch.setattr(c.time, "monotonic", lambda: float(next(tick)))
    row = dict(
        id="id1", original_id=1, claim="some claim", evidence="some evidence", stratum="SUPPORTS"
    )
    assert c.inventory(tmp_path, [row])["id_overlap_ids"] == ["id1"]
    assert c.eligible(
        [row],
        dict(id_overlap_ids=[], prose_overlap_ids=[]),
        Tokenizer(model_path=str(model), vocab_only=True, n_gpu_layers=0, verbose=False),
    )[0]
