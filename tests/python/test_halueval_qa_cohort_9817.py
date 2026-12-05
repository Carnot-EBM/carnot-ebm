"""REQ-REPORT-9817-BLIND/EXPOSURE/TOKENS/PROTOCOL/GATES: local fixtures only."""

from __future__ import annotations

from collections import Counter
import ast
import copy
import hashlib
import json
from pathlib import Path
from typing import Any

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from carnot.reporting import halueval_qa_cohort_9817 as c


class Tokenizer:
    """Byte tokens expose exact boundaries without touching a real model."""

    def __init__(self, **kwargs: Any) -> None:
        self.kwargs = kwargs

    def tokenize(self, text: bytes, **kwargs: Any) -> list[int]:
        assert kwargs == dict(add_bos=False, special=False)
        return list(text)

    def close(self) -> None:
        pass


def fixture(root: Path, monkeypatch: pytest.MonkeyPatch) -> tuple[Path, Path]:
    """Invented responses cannot expose any evaluation corpus."""
    source, model = root / "source.parquet", root / "model.gguf"
    pq.write_table(
        pa.Table.from_pylist(
            [
                dict(
                    knowledge=f"Knowledge unique {i}",
                    question=f"User question unique {i}",
                    right_answer=f"Correct response unique {i} has several words.",
                    hallucinated_answer=f"Invented response unique {i} has several words.",
                )
                for i in range(1100)
            ]
        ),
        source,
    )
    model.write_bytes(b"fixture vocabulary")
    monkeypatch.setattr(c, "SOURCE_SHA256", c.g.reference(source)["sha256"])
    monkeypatch.setattr(c, "MODEL_SHA256", c.g.reference(model)["sha256"])
    general = root / "general.json"
    general.write_text("{}")
    monkeypatch.setattr(c, "DIALOGUE", general)
    monkeypatch.setattr(c, "DIALOGUE_SHA256", c.g.reference(general)["sha256"])
    return source, model


def build(root: Path, monkeypatch: pytest.MonkeyPatch) -> c.Json:
    source, model = fixture(root, monkeypatch)
    return c.build(root, root / "raw", source, model, Tokenizer)


def test_blind_build_replay(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """SCENARIO-REPORT-9817-BLIND: no vault inspection, including cold replay."""
    original = c.evaluator_rows
    calls = []

    def guarded(rows: list[c.Json], seal: c.Json) -> list[c.Json]:
        assert c.verify_seal(seal)["item_count"] == 900
        calls.append("post_seal")
        return original(rows, seal)

    monkeypatch.setattr(c, "evaluator_rows", guarded)
    work = build(tmp_path, monkeypatch)
    assert calls == ["post_seal"]
    roster = c.g.read_reference(work["public_roster_reference"])["rows"]
    assert len({r["source_row_id"] for r in roster}) == 900
    assert Counter(r["static_role"] for r in roster) == {
        "TRAIN450": 450,
        "CAL150": 150,
        "TEST300": 300,
    }
    for role in ["TRAIN450", "CAL150", "TEST300"]:
        counts = Counter(c.polarity(r["source_row_id"]) for r in roster if r["static_role"] == role)
        assert counts[0] == counts[1]
    for shard in "abc":
        rows = c.g.read_reference(work[f"shard_{shard}_reference"])["rows"]
        assert len(rows) == 300
        assert Counter(c.polarity(r["source_row_id"]) for r in rows) == {0: 150, 1: 150}
    assert all(set(r) == c.ROW_FIELDS for r in roster)
    assert not any(
        k in r for r in roster for k in ["label", "polarity", "right_answer", "hallucinated_answer"]
    )
    read = c.g.read_reference

    def unopened(ref: c.Json) -> c.Json:
        assert Path(ref["path"]).name != "evaluator_labels.json"
        return read(ref)

    monkeypatch.setattr(c.g, "read_reference", unopened)
    assert c.verify_work(work, Tokenizer)
    assert work["max_total_tokens"] <= 512
    assert work["roles_sealed_before_label_access"] is True


def test_token_boundaries() -> None:
    """SCENARIO-REPORT-9817-TOKENS: literal prompts and 512/513 are exact."""
    row = dict(ID="0", knowledge="k", question="d", response="abcd")
    value = c.token_lengths(Tokenizer(), row)
    assert bytes(value["tokens_cond"]) == b"Knowledge: k\nQuestion: d\nAssistant: abcd\n"
    assert bytes(value["tokens_uncond"]) == b"Assistant: abcd\n"
    assert value["answer_token_count"] == 5
    assert bytes(value["tokens_cond"][value["answer_start"] : value["answer_end"]]) == b" abcd"
    empty = dict(id_overlap_ids=[], prose_overlap_ids=[])
    n = 512 - value["total_tokens_cond"]
    rows = [dict(row, knowledge="k" + "x" * n)]
    assert c.eligible(rows, empty, Tokenizer())[0][0]["total_tokens_cond"] == 512
    assert not c.eligible(
        [dict(rows[0], knowledge=rows[0]["knowledge"] + "x")], empty, Tokenizer()
    )[0]
    assert not c.eligible([dict(row, response="")], empty, Tokenizer())[0]

    class Broken(Tokenizer):
        def tokenize(self, text: bytes, **kwargs: Any) -> list[int]:
            return [len(text)]

    with pytest.raises(ValueError, match="boundary"):
        c.token_lengths(Broken(), row)
    assert not c.eligible([row], empty, Broken())[0]


def test_sampling_and_exclusions() -> None:
    """SCENARIO-REPORT-9817-BLIND: IDs fix one response and balanced roles."""
    assert c.polarity("0") == hashlib.sha256(b"9817:0").digest()[0] % 2
    rows = [dict(item_id=c.identity(str(i)), source_row_id=str(i)) for i in range(1100)]
    assert c.partition(rows) == c.partition(rows[::-1])
    with pytest.raises(ValueError, match="450"):
        c.partition(rows[:100])
    base = dict(ID="0", knowledge="knowledge", question="question", response="response words")
    clean, rejected = c.eligible(
        [base, dict(base, ID="1"), dict(base, ID="2")],
        dict(id_overlap_ids=["2"], prose_overlap_ids=[]),
        Tokenizer(),
    )
    assert len(clean) == 1 and rejected == dict(exposure=1, duplicate=1, tokens=0)
    prose = " ".join(f"word{i}" for i in range(15))
    clean, rejected = c.eligible(
        [dict(base, response=prose), dict(base, ID="1", question="other", response=prose)],
        dict(id_overlap_ids=[], prose_overlap_ids=[]),
        Tokenizer(),
    )
    assert len(clean) == 1 and rejected["duplicate"] == 1


def test_inventory(tmp_path: Path) -> None:
    """SCENARIO-REPORT-9817-EXPOSURE: general authority, raw shards and encoded prose."""
    prose = " ".join(f"word{i}" for i in range(15))
    rows = [
        dict(ID="0", knowledge="k", question="q", response=prose),
        dict(ID="1", knowledge="k", question="q", response="a"),
    ]
    c.g.write_json(
        tmp_path / "data/old.json", dict(dataset="HaluEval", config="qa", source_ids=[1])
    )
    c.g.write_json(
        tmp_path / "results/experiment_9763_general_cohort.json", dict(body=prose.upper())
    )
    c.g.write_json(tmp_path / "results/raw/other/shard_a.json", dict(body="unrelated"))
    c.g.write_json(
        tmp_path / "results/raw/experiment_9817_own/public_roster.json", dict(body=prose)
    )
    c.g.write_json(
        tmp_path / "results/experiment_9794_v827_halueval_dialogue_cohort_authority.json",
        dict(rows=[dict(item_id=c.identity("1"))]),
    )
    c.g.write_json(tmp_path / "results/experiment_12_metrics.json", dict(body="unrelated"))
    inv = c.inventory(tmp_path, rows)
    assert inv["id_overlap_ids"] == ["1"] and inv["prose_overlap_ids"] == ["0"]
    assert len(inv["files"]) == 5
    c.g.write_json(
        tmp_path / "data/old.json", dict(source_id="halueval/general:1"), immutable=False
    )
    assert c.inventory(tmp_path, rows)["id_overlap_ids"] == ["1"]
    c.g.write_json(
        tmp_path / "data/old.json",
        dict(source_bytes=json.dumps(dict(source_id=c.identity("1"), body=prose)).encode().hex()),
        immutable=False,
    )
    assert c.inventory(tmp_path, rows)["id_overlap_ids"] == ["1"]
    ref = c.g.reference(tmp_path / "data/old.json")
    c.g.write_json(tmp_path / "data/inventory.json", dict(files=[ref]))
    assert c.inventory(tmp_path, rows)["prose_overlap_ids"] == ["0"]
    (tmp_path / "data/old.json").write_text("changed")
    with pytest.raises(ValueError, match="reference"):
        c.inventory(tmp_path, rows)


def test_protocol() -> None:
    """SCENARIO-REPORT-9817-PROTOCOL: formulas stay identical across datasets."""
    p = c.protocol()
    baseline = c.g.protocol()
    assert p["localized_contrastive_energy"] == baseline["localized_contrastive_energy"]
    assert p["probability_length_rich"] == baseline["probability_length_rich"]
    assert len(p["localized_contrastive_energy"]) == 16
    assert len(p["probability_length_rich"]) == 14
    assert p["bootstrap"]["seed"] == 9817
    assert p["bootstrap"]["draws"] == 10000 and p["bootstrap"]["tail"] == 0.025
    assert "2606.29054v2" in p["cross_dataset_transfer"]["paper"]
    assert p["cross_dataset_transfer"]["target_certificate_claimed"] is False


def test_authentication_and_rehashed_tamper(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """SCENARIO-REPORT-9817-GATES: rehashing altered evidence cannot certify it."""
    source, model = fixture(tmp_path, monkeypatch)
    monkeypatch.setattr(c, "SOURCE_SHA256", "bad")
    with pytest.raises(ValueError, match="authentication"):
        c.build(tmp_path, tmp_path / "raw", source, model, Tokenizer)
    monkeypatch.setattr(c, "SOURCE_SHA256", c.g.reference(source)["sha256"])
    monkeypatch.setattr(c, "MODEL_SHA256", "bad")
    with pytest.raises(ValueError, match="authentication"):
        c.build(tmp_path, tmp_path / "raw", source, model, Tokenizer)
    monkeypatch.setattr(c, "MODEL_SHA256", c.g.reference(model)["sha256"])
    work = c.build(tmp_path, tmp_path / "raw", source, model, Tokenizer)
    seal_ref = work["seal_reference"]
    seal = c.g.read_reference(seal_ref)
    roster = c.g.read_reference(work["public_roster_reference"])
    roster["rows"][0]["static_role"] = "TEST300"
    altered = c.g.write_json(tmp_path / "altered.json", roster)
    changed = dict(seal, public_roster_reference=altered)
    with pytest.raises(ValueError, match="roster"):
        c.verify_seal(c.g.write_json(tmp_path / "bad_seal.json", changed))
    for key in ["protocol_reference", "shard_a_reference"]:
        original = c.g.read_reference(seal[key])
        changed = dict(seal)
        changed[key] = c.g.write_json(tmp_path / (key + ".json"), dict(original, rows=[]))
        with pytest.raises(ValueError, match="drift"):
            c.verify_seal(c.g.write_json(tmp_path / "bad_seal.json", changed, immutable=False))
    for key, val in [("max_total_tokens", 999), ("source_id_overlap_count", 1)]:
        bad = dict(work, **{key: val})
        with pytest.raises(ValueError, match="work"):
            c.verify_work(bad, Tokenizer)
    bad = copy.deepcopy(work)
    bad["source_reference"]["sha256"] = "bad"
    with pytest.raises(ValueError, match="authentication"):
        c.verify_work(bad, Tokenizer)
    c.g.write_json(tmp_path / "data/new.json", dict(body="new historical evidence"))
    with pytest.raises(ValueError, match="inventory"):
        c.verify_work(work, Tokenizer)


def test_runner_importers_coverage(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """SCENARIO-REPORT-9817-GATES: AST imports and owned statements are real checks."""
    import experiment_9817_v829_halueval_qa_cohort_authority as r

    p = tmp_path / "tests/python"
    p.mkdir(parents=True)
    (p / "test_consumer.py").write_text("from carnot.reporting import halueval_qa_cohort_9817")
    (p / "test_dynamic.py").write_text(
        "importlib.import_module('carnot.reporting.halueval_qa_cohort_9817')"
    )
    (p / "test_mention.py").write_text("x = 'halueval_qa_cohort_9817'")
    (p / "test_bad.py").write_text("halueval_qa_cohort_9817 !!!")
    assert r.importers(tmp_path) == [
        "tests/python/test_bad.py",
        "tests/python/test_consumer.py",
        "tests/python/test_dynamic.py",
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
    monkeypatch.setattr(r, "command", lambda name, *args: dict(name=name, passed=True))
    monkeypatch.setattr(r, "importers", lambda root: [])
    checks, measured = r.qualify(tmp_path)
    assert all(x["passed"] for x in checks) and measured["excluded"] == 0


def test_runner_main(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """SCENARIO-REPORT-9817-GATES: health failures never change owned readiness."""
    import experiment_9817_v829_halueval_qa_cohort_authority as r

    work = build(tmp_path, monkeypatch)
    monkeypatch.setattr(c, "build", lambda *args: work)
    monkeypatch.setattr(c, "verify_work", lambda *args: True)
    monkeypatch.setattr(
        r, "qualify", lambda raw: ([dict(name="owned", passed=True)], dict(percent_covered=100.0))
    )
    log = tmp_path / "health.log"
    log.write_text("FAILED tests/python/old.py::test_old - historical\n")

    verification = tmp_path / "verification.json"
    verification.write_text(json.dumps(dict(reports=[dict(max_severity=0, flags=[])])))

    def command(name: str, *args: Any) -> c.Json:
        return dict(
            name=name,
            returncode=0,
            passed=name != "health",
            timed_out=name == "health",
            wall_time_s=0.0,
            stdout=c.g.reference(verification if name == "adversarial" else log),
            stderr=c.g.reference(log),
        )

    monkeypatch.setattr(r, "command", command)
    raw, out = tmp_path / "run", tmp_path / "result.json"
    args = ["--date", "20261205", "--raw", str(raw), "--output", str(out)]
    assert r.main(args) == 0
    result = json.loads(out.read_text())
    assert result["qa_cohort_authority_ready_score"] == 1
    assert result["health_run"]["affects_gate"] is False
    assert result["health_run"]["observed_test_failures"]
    assert result["health_run"]["timeouts"] == ["repository_python"]
    assert result["MODEL_SPECS"] == [] and result["inference_substrate_class"] == "no_model_load"
    assert result["target_model"]["role"] == "gguf_tokenizer_metadata_only"
    assert result["target_model"]["inference_invoked"] is False
    assert result["target_model"]["inference_weights_loaded"] is False
    assert r.main(["--replay-work", str(raw / "work.json")]) == 0
    assert r.main(["--verify-seal", work["seal_reference"]["path"]]) == 0
    assert r.main(args) == 0
    monkeypatch.setattr(r, "qualify", lambda raw: ([dict(name="owned", passed=False)], {}))
    assert r.main(args) == 1
    assert json.loads(out.read_text())["verdict_class"] == "null"
    with pytest.raises(SystemExit):
        r.main(["--date", "wrong"])


def test_no_existing_mutations() -> None:
    """SCENARIO-REPORT-9817-GATES: production imports use the proven read-only utilities."""
    tree = ast.parse(Path(c.__file__).read_text())
    assert not any(
        isinstance(n, ast.Assign)
        and any(
            isinstance(t, ast.Attribute) and isinstance(t.value, ast.Name) and t.value.id == "g"
            for t in n.targets
        )
        for n in ast.walk(tree)
    )


def test_heartbeat_and_legacy_inventory(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """SCENARIO-REPORT-9817-EXPOSURE: long scans remain visible and skip bookkeeping."""
    tick = iter(range(0, 1000000, 61))
    monkeypatch.setattr(c.time, "monotonic", lambda: float(next(tick)))
    prose = " ".join(f"legacy{i}" for i in range(15))
    c.g.write_json(
        tmp_path / "data/a.json",
        dict(
            normalized_contents=prose,
            pixels=[1, 2, 3],
            coverage=[dict(line=1, path="x", executed=True, excluded=False)],
        ),
    )
    row = dict(ID="0", knowledge="knowledge", question="dialogue", response=prose)
    assert c.inventory(tmp_path, [row])["prose_overlap_ids"] == ["0"]
    assert c.eligible([row], dict(id_overlap_ids=[], prose_overlap_ids=[]), Tokenizer())[0]


def test_context_mismatch() -> None:
    """SCENARIO-REPORT-9817-TOKENS: same response must have the same token suffix."""

    class Contextual(Tokenizer):
        def tokenize(self, text: bytes, **kwargs: Any) -> list[int]:
            result = list(text)
            if text.startswith(b"Knowledge") and text.endswith(b"\n"):
                result[-2] += 1
            return result

    with pytest.raises(ValueError, match="mismatch"):
        c.token_lengths(Contextual(), dict(knowledge="k", question="d", response="abcd"))


def test_more_seal_tampering(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """SCENARIO-REPORT-9817-GATES: token, reference and vault order tampering fail."""
    work = build(tmp_path, monkeypatch)
    seal = c.g.read_reference(work["seal_reference"])
    roster = c.g.read_reference(work["public_roster_reference"])
    roster["rows"][0]["answer_token_count"] = 0
    bad = dict(seal, public_roster_reference=c.g.write_json(tmp_path / "token_roster.json", roster))
    with pytest.raises(ValueError, match="token"):
        c.verify_seal(c.g.write_json(tmp_path / "token_seal.json", bad))
    bad = dict(work, public_roster_reference={})
    with pytest.raises(ValueError, match="authority"):
        c.verify_work(bad, Tokenizer)
    with pytest.raises(ValueError, match="evaluator"):
        c.verify_work(dict(work, label_access_monotonic_ns=0), Tokenizer)


def test_runner_process_safety_and_entrypoint(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """SCENARIO-REPORT-9817-GATES: real subprocesses retain exits and enforce safety."""
    import runpy
    import sys

    import experiment_9817_v829_halueval_qa_cohort_authority as r

    assert r.command("ok", [r.PY, "-c", 'print("ok")'], tmp_path, 10)["passed"]
    assert not r.command("fail", [r.PY, "-c", "raise SystemExit(2)"], tmp_path, 10)["passed"]
    assert r.command("timeout", [r.PY, "-c", "import time;time.sleep(5)"], tmp_path, 0.01)[
        "timed_out"
    ]
    p = tmp_path / "tests"
    p.mkdir()
    (p / "skip.txt").write_text("unused")
    (p / "unrelated.py").write_text("x=1")
    assert r.importers(tmp_path) == []
    with pytest.raises(ValueError, match="10 MB"):
        r.publish(tmp_path / "large.json", dict(payload="x" * 10_000_000))
    work = build(tmp_path, monkeypatch)
    monkeypatch.setattr(sys, "argv", ["authority", "--verify-seal", work["seal_reference"]["path"]])
    with pytest.raises(SystemExit) as result:
        runpy.run_path(str(r.ROOT / r.OWNED[1]), run_name="__main__")
    assert result.value.code == 0


def test_general_authentication(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """SCENARIO-REPORT-9817-BLIND: authenticate general authority before selection."""
    source, model = fixture(tmp_path, monkeypatch)
    monkeypatch.setattr(c, "DIALOGUE_SHA256", "bad")
    with pytest.raises(ValueError, match="dialogue"):
        c.build(tmp_path, tmp_path / "raw", source, model, Tokenizer)


def test_historical_code_receipts_are_not_corpora(tmp_path: Path) -> None:
    """SCENARIO-REPORT-9817-EXPOSURE: stale code receipts do not declare prose exposure."""
    code = tmp_path / "code.py"
    code.write_text("changed implementation")
    c.g.write_json(
        tmp_path / "results/experiment_1.json",
        dict(
            files=[
                dict(path="code.py", sha256="old-code-hash"),
                dict(path="outside.json", sha256="old-external-hash"),
            ]
        ),
    )
    prose = " ".join(f"word{i}" for i in range(15))
    corpus = tmp_path / "data/corpus.json"
    c.g.write_json(corpus, dict(body="0 " * 10000 + prose))
    inv = c.inventory(tmp_path, [dict(ID="1", knowledge="k", question="d", response=prose)])
    assert inv["prose_overlap_ids"] == ["1"]
    assert len(inv["files"]) == 2


@pytest.mark.parametrize(
    "reports,expected",
    [
        ([dict(max_severity=-1, flags=[])], True),
        ([dict(max_severity=0, flags=[])], True),
        ([dict(max_severity=0, flags=[dict(severity="info")])], True),
        ([dict(max_severity=1, flags=[dict(severity="warn")])], False),
        ([dict(max_severity=0, flags=[dict(severity="critical")])], False),
        ([], False),
    ],
)
def test_verifier_json(tmp_path: Path, reports: list[c.Json], expected: bool) -> None:
    """SCENARIO-REPORT-9817-GATES: INFO alone passes; warnings and criticals fail."""
    import experiment_9817_v829_halueval_qa_cohort_authority as r

    log = tmp_path / "verifier.json"
    log.write_text(json.dumps(dict(reports=reports)))
    check = dict(returncode=0 if expected else 1, timed_out=False, stdout=c.g.reference(log))
    assert r.verifier_check(check)["passed"] is expected
    assert r.verifier_check(dict(check, timed_out=True))["passed"] is False
    log.write_text("malformed JSON")
    assert r.verifier_check(check)["passed"] is False


def test_mapped_stream_and_structured_formats(tmp_path: Path) -> None:
    """SCENARIO-REPORT-9817-EXPOSURE: mapped values preserve prose and ID semantics."""
    prose = ",".join(f"word{i}" for i in range(15))
    row = dict(ID="7", knowledge="k", question="q", response=prose)
    data = tmp_path / "data"
    data.mkdir()
    empty = data / "empty.json"
    empty.touch()
    assert list(c.json_values(empty)) == []
    (data / "old.jsonl").write_text(
        json.dumps(dict(dataset="HaluEval/qa", source_row_id="7", body=prose, tensors=[1, 2]))
        + "\n"
        + json.dumps(dict(body='escaped " punctuation'))
        + "\n"
    )
    inv = c.inventory(tmp_path, [row])
    assert inv["id_overlap_ids"] == ["7"]
    assert inv["prose_overlap_ids"] == ["7"]
    (data / "old.jsonl").unlink()
    (data / "old.csv").write_text('source_name,source_id,body\nHaluEval/qa,7,"' + prose + '"\n')
    assert c.inventory(tmp_path, [row])["prose_overlap_ids"] == ["7"]
    (data / "old.csv").unlink()
    (data / "old.json").write_text(prose)
    assert c.inventory(tmp_path, [row])["prose_overlap_ids"] == ["7"]


def test_projection_and_preregistered_qa_protocol(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """SCENARIO-REPORT-9817-PROTOCOL: explicit QA columns and frozen transfer direction."""
    source, _ = fixture(tmp_path, monkeypatch)
    projected = c.public_rows(source)
    assert set(projected[0]) == {"ID", "knowledge", "question", "response"}
    original = c.g.read_columns(source, c.PUBLIC_COLUMNS)
    for row in projected[:10]:
        sid = row["ID"]
        assert row["response"] == original[int(sid)][c.PUBLIC_COLUMNS[2 + c.polarity(sid)]]
    p = c.protocol()
    assert p["calibration"]["accept_lte"] == 0.1
    assert p["calibration"]["reject_gte"] == 0.9
    assert "2512.12844" in p["scrc"]["paper"]
    assert p["cross_dataset_transfer"]["source"] == "V829 HaluEval/dialogue"
    assert p["cross_dataset_transfer"]["target"] == "V830 HaluEval/qa"
    assert "predict entire block" in p["online"]["release"]


def test_sidecars_carry_execution_provenance(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """REQ-REPORT-9817-GATES: every sealed JSON artifact records its execution context."""
    work = build(tmp_path, monkeypatch)
    seal = c.g.read_reference(work["seal_reference"])
    refs = [
        work[k]
        for k in [
            "public_roster_reference",
            "shard_a_reference",
            "shard_b_reference",
            "shard_c_reference",
            "seal_reference",
            "evaluator_labels_reference",
            "inventory_reference",
        ]
    ]
    refs.append(seal["protocol_reference"])
    for ref in refs:
        artifact = c.g.read_reference(ref)
        assert artifact["gate_policy"] == "current_milestone_only_v1"
        assert artifact["runner_identity"] == work["runner_identity"]
        assert artifact["phase_timings_s"]
    assert c.verify_work(work, Tokenizer)


def test_legacy_decoder_and_reference_array_end(tmp_path: Path) -> None:
    """SCENARIO-REPORT-9817-EXPOSURE: malformed strings and bookkeeping stay harmless."""
    path = tmp_path / "legacy.json"
    path.write_bytes(b'{"files": [{"path": "code.py", "sha256": "old"}], "body": "bad\\q"}')
    values = list(c.json_values(path))
    assert ("body", "bad\\q") in values
    assert ("files_reference", dict(path="code.py", sha256="old")) in values
    c.g.write_json(
        tmp_path / "data/old.json",
        dict(
            source_bytes=json.dumps(dict(line=1, path="x", executed=True, excluded=False))
            .encode()
            .hex()
        ),
    )
    assert (
        c.inventory(tmp_path, [dict(ID="1", knowledge="k", question="q", response="a")])[
            "id_overlap_ids"
        ]
        == []
    )


def test_encoded_numeric_arrays_preserve_identity_fields(tmp_path: Path) -> None:
    """REQ-REPORT-9817-EXPOSURE: legacy numeric tensors carry no prose exposure."""
    snapshot = dict(
        dataset="HaluEval/qa", pixels=[[0.5] * 2000] * 3, source_ids=[7], body="unrelated"
    )
    c.g.write_json(
        tmp_path / "data/old.json", dict(source_bytes=json.dumps(snapshot).encode().hex())
    )
    row = dict(ID="7", knowledge="k", question="q", response="a")
    inv = c.inventory(tmp_path, [row])
    assert inv["id_overlap_ids"] == ["7"] and inv["prose_overlap_ids"] == []


def test_serialized_trajectory_scans_values_not_keys(tmp_path: Path) -> None:
    """SCENARIO-REPORT-9817-EXPOSURE: nested JSON strings retain prose but omit syntax."""
    prose = " ".join(f"word{i}" for i in range(15))
    snapshot = dict(trajectory=json.dumps({prose: [0] * 10000, "reasoning": "other"}))
    c.g.write_json(tmp_path / "data/old.json", snapshot)
    row = dict(ID="7", knowledge="k", question="q", response=prose)
    assert c.inventory(tmp_path, [row])["prose_overlap_ids"] == []
    c.g.write_json(
        tmp_path / "data/old.json",
        dict(trajectory=json.dumps(dict(reasoning=prose, frame=[1] * 10000))),
        immutable=False,
    )
    assert c.inventory(tmp_path, [row])["prose_overlap_ids"] == ["7"]


def test_embedded_sidecar_reference_is_authenticated(tmp_path: Path) -> None:
    """REQ-REPORT-9817-EXPOSURE: encoded historical manifests retain reference checks."""
    target = tmp_path / "data/corpus.json"
    ref = c.g.write_json(target, dict(body="original"))
    c.g.write_json(
        tmp_path / "data/manifest.json",
        dict(source_bytes=json.dumps(dict(files=[ref])).encode().hex()),
    )
    target.write_text('{"body":"changed"}')
    with pytest.raises(ValueError, match="historical reference"):
        c.inventory(tmp_path, [dict(ID="0", knowledge="k", question="q", response="a")])


def test_remote_metadata_is_not_a_local_reference(tmp_path: Path) -> None:
    """SCENARIO-REPORT-9817-EXPOSURE: only exact two-field local receipts are followed."""
    c.g.write_json(
        tmp_path / "data/manifest.json",
        dict(
            files=[
                dict(
                    cache_path="remote", path="data/missing.parquet", sha256="remote", size_bytes=1
                ),
                dict(path="data/other.parquet", sha256="remote", url="https://example.com"),
            ]
        ),
    )
    row = dict(ID="0", knowledge="k", question="q", response="a")
    assert c.inventory(tmp_path, [row])["id_overlap_ids"] == []
    path = tmp_path / "reversed.json"
    path.write_text('{"files":[{"sha256":"old","path":"code.py"}]}')
    assert ("files_reference", dict(path="code.py", sha256="old")) in list(c.json_values(path))


def test_legacy_files_object_does_not_extend_reference_scope(tmp_path: Path) -> None:
    """SCENARIO-REPORT-9817-EXPOSURE: non-array legacy metadata cannot forge receipts."""
    path = tmp_path / "legacy.json"
    path.write_text('{"files":{"path":"code.py","sha256":"old"},"path":"other"}')
    values = list(c.json_values(path))
    assert ("path", "other") in values
    assert values.count(("files_reference", dict(path="code.py", sha256="old"))) == 1


def test_file_reference_scope_ends_with_container(tmp_path: Path) -> None:
    """REQ-REPORT-9817-EXPOSURE: unrelated later receipts are not historical files."""
    path = tmp_path / "scope.json"
    path.write_text(
        '{"files":{"path":"code.py","sha256":"old"},"other":{"path":"data/missing.json","sha256":"remote"}}'
    )
    refs = [value for field, value in c.json_values(path) if field == "files_reference"]
    assert refs == [dict(path="code.py", sha256="old")]
    path.write_bytes(b'{"files":[{"path":"bad\\q","sha256":"old"}]}')
    assert not any(field == "files_reference" for field, _ in c.json_values(path))
