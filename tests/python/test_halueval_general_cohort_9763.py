"""REQ-REPORT-9763-BLIND/TOKENS/ROLES/PROTOCOL/GATES: local-only authority tests."""

from __future__ import annotations

from collections import Counter
import hashlib
import json
from pathlib import Path
from typing import Any

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from carnot.reporting import halueval_general_cohort_9763 as c


class Tokenizer:
    """Stable byte tokens make prefix and answer alignment independently inspectable."""

    def __init__(self, **kwargs: Any) -> None:
        self.kwargs = kwargs
        self.closed = False

    def tokenize(self, text: bytes, **kwargs: Any) -> list[int]:
        assert kwargs == dict(add_bos=False, special=False)
        return list(text)

    def close(self) -> None:
        self.closed = True


def fixture(root: Path, count: int = 910) -> tuple[Path, Path]:
    """Use invented queries and outcomes so tests cannot expose historical corpora."""
    rows = [
        dict(
            ID=f"id{i}",
            user_query=f"Unique question number {i}?",
            chatgpt_response=f"Unique answer number {i} has enough tokens.",
            hallucination="yes" if i % 3 == 0 else "no",
            hallucination_spans=["invented"] if i % 3 == 0 else [],
        )
        for i in range(count)
    ]
    source, model = root / "source.parquet", root / "model.gguf"
    pq.write_table(pa.Table.from_pylist(rows), source)
    model.write_bytes(b"fixture vocabulary")
    return source, model


def build(root: Path, monkeypatch: pytest.MonkeyPatch) -> c.Json:
    source, model = fixture(root)
    monkeypatch.setattr(c, "SOURCE_SHA256", c.reference(source)["sha256"])
    monkeypatch.setattr(c, "MODEL_SHA256", c.reference(model)["sha256"])
    return c.build(root, root / "raw", source, model, Tokenizer)


def test_blind_sealing_and_exact_tokens(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """SCENARIO-REPORT-9763-BLIND: labels can open only after authenticated seals."""
    original = c.read_columns
    accesses = []

    def guarded(path: Path, columns: list[str]) -> list[c.Json]:
        accesses.append(columns)
        if "hallucination" in columns:
            seal = c.reference(tmp_path / "raw/seal.json")
            assert c.verify_seal(seal)["question_count"] == 900
        return original(path, columns)

    monkeypatch.setattr(c, "read_columns", guarded)
    work = build(tmp_path, monkeypatch)
    assert accesses == [c.PUBLIC_COLUMNS, c.LABEL_COLUMNS]
    assert work["roles_sealed_before_label_access"] is True
    assert work["question_count"] == work["response_count"] == 900
    roster = c.read_reference(work["public_roster_reference"])["rows"]
    assert Counter(r["static_role"] for r in roster) == {
        "TRAIN450": 450,
        "CAL150": 150,
        "TEST300": 300,
    }
    assert Counter(r["shard"] for r in roster) == {"a": 300, "b": 300, "c": 300}
    stream = sorted(
        (r for r in roster if r["online_role"] == "STREAM450"), key=lambda r: r["stream_order"]
    )
    assert Counter(r["stream_block"] for r in stream) == dict.fromkeys(range(15), 30)
    assert [r["answer_tokens"] for r in stream] == sorted(r["answer_tokens"] for r in stream)
    for r in roster:
        assert set(r) == c.ROW_FIELDS
        assert len(r["tokens_cond"]) == r["total_tokens_cond"] <= 512
        assert len(r["tokens_uncond"]) == r["total_tokens_uncond"] <= 512
        assert r["tokens_cond"][r["answer_start_token_idx"] :] == list(
            r["chatgpt_response"].encode()
        )
        assert r["tokens_uncond"][r["answer_start_token_idx_uncond"] :] == list(
            r["chatgpt_response"].encode()
        )
    labels = c.read_reference(work["evaluator_label_reference"])
    assert labels["public_seal_sha256"] == work["seal_reference"]["sha256"]
    assert set(r["label"] for r in labels["rows"]) == {0, 1}
    assert (
        labels["label_access_monotonic_ns"]
        > c.read_reference(work["seal_reference"])["sealed_monotonic_ns"]
    )
    assert c.verify_work(work, Tokenizer) is True


def test_inventory_and_exclusions(tmp_path: Path) -> None:
    """SCENARIO-REPORT-9763-BLIND: prose strings exclude, JSON boilerplate does not."""
    prose = " ".join(f"word{i}" for i in range(15))
    candidates = [
        dict(
            ID="blocked-id",
            user_query="question long enough",
            chatgpt_response="answer long enough",
        ),
        dict(ID="blocked-text", user_query="different question", chatgpt_response=prose),
        dict(ID="clean", user_query="clean question", chatgpt_response="clean response words"),
    ]
    data = tmp_path / "data/eval_manifests"
    data.mkdir(parents=True)
    c.write_json(
        data / "history.json",
        dict(
            source_name="pminervini/HaluEval:general",
            source_ids=["blocked-id"],
            nested={"response": prose.upper()},
        ),
    )
    (data / "history.jsonl").write_text(
        json.dumps({"ID": 123, "source_bytes": prose.encode().hex()}) + "\n"
    )
    (data / "history.csv").write_text("id,response\n123,unrelated text\n")
    pq.write_table(
        pa.Table.from_pylist([dict(id="prior", response="old body")]), data / "history.parquet"
    )
    (data / "ignored.txt").write_text("unused")
    ignored = tmp_path / "results/raw/exp/invocations"
    ignored.mkdir(parents=True)
    c.write_json(ignored / "roster.json", dict(ID="clean"))
    inv = c.inventory(tmp_path, candidates)
    assert inv["id_overlap_ids"] == ["blocked-id"]
    assert inv["prose_overlap_ids"] == ["blocked-text"]
    assert len(inv["files"]) == 4
    clean, rejected = c.eligible(candidates, inv, Tokenizer())
    assert [r["item_id"] for r in clean] == ["halueval/general:clean"]
    assert rejected["exposure"] == 2
    assert c.shingles("one two") == set()
    assert c.shingles(prose.replace(" ", ", ")) == c.shingles(prose)


def test_rejection_and_ranking(tmp_path: Path) -> None:
    """SCENARIO-REPORT-9763-TOKENS/ROLES: filters never consult labels."""
    base = dict(
        ID="good", user_query="question long enough", chatgpt_response="response long enough"
    )
    rows = [
        base,
        dict(base, ID="duplicate"),
        dict(base, ID="short", user_query="x"),
        dict(base, ID="long", user_query="x" * 600),
        dict(base, ID="answer", user_query="another question", chatgpt_response=" " * 12),
    ]
    clean, rejected = c.eligible(rows, dict(id_overlap_ids=[], prose_overlap_ids=[]), Tokenizer())
    assert len(clean) == 1
    assert sum(rejected.values()) == 4
    with pytest.raises(ValueError, match="900"):
        c.partition(clean)
    rows = [dict(clean[0], item_id=str(i), user_query=f"question {i}") for i in range(900)]
    assert c.partition(rows) == c.partition(list(reversed(rows)))
    assert c.rank("x") == hashlib.sha256((str(c.SEED) + "x").encode()).hexdigest()


def test_protocol_and_integrity(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """SCENARIO-REPORT-9763-PROTOCOL/GATES: both feature vectors and tamper controls."""
    protocol = c.protocol()
    assert len(protocol["localized_contrastive_energy"]) == 16
    assert len(protocol["probability_length_rich"]) == 14
    assert protocol["bootstrap"]["draws"] == 10000
    assert protocol["bootstrap"]["tail"] == 0.025
    work = build(tmp_path, monkeypatch)
    path = Path(work["public_roster_reference"]["path"])
    old = path.read_bytes()
    path.write_text("{}")
    with pytest.raises(ValueError, match="hash"):
        c.verify_work(work)
    path.write_bytes(old)
    assert (
        c.write_json(path, c.read_reference(work["public_roster_reference"]))
        == work["public_roster_reference"]
    )
    with pytest.raises(ValueError, match="immutable"):
        c.write_json(path, {})
    seal = c.read_reference(work["seal_reference"])
    roster = c.read_reference(work["public_roster_reference"])
    roster["rows"][0]["static_role"] = "TEST300"
    path.unlink()
    seal["public_roster_reference"] = c.write_json(path, roster)
    seal_path = Path(work["seal_reference"]["path"])
    seal_path.unlink()
    ref = c.write_json(seal_path, seal)
    with pytest.raises(ValueError, match="roster"):
        c.verify_seal(ref)


def test_bad_inputs_and_boundaries(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """SCENARIO-REPORT-9763-TOKENS/GATES: authentication precedes all column reads."""
    source, model = fixture(tmp_path)
    with pytest.raises(ValueError, match="source"):
        c.build(tmp_path, tmp_path / "raw", source, model, Tokenizer)
    monkeypatch.setattr(c, "SOURCE_SHA256", c.reference(source)["sha256"])
    with pytest.raises(ValueError, match="model"):
        c.build(tmp_path, tmp_path / "raw", source, model, Tokenizer)

    class Merging(Tokenizer):
        def tokenize(self, text: bytes, **kwargs: Any) -> list[int]:
            return [len(text)]

    with pytest.raises(ValueError, match="prefix"):
        c.token_lengths(Merging(), "question here", "answer here")
    row = dict(ID="x", user_query="question here", chatgpt_response="answer here")
    clean, rejected = c.eligible([row], dict(id_overlap_ids=[], prose_overlap_ids=[]), Merging())
    assert clean == [] and rejected["tokens"] == 1
    assert c.public_rows([dict(ID="x", user_query="hello", chatgpt_response="world")])
    with pytest.raises(ValueError, match="public"):
        c.public_rows([dict(row, hallucination="yes")])
    with pytest.raises(ValueError, match="label"):
        c.label_rows([dict(ID="x", hallucination="maybe", hallucination_spans=[])], ["x"])


def test_ast_and_subprocesses(tmp_path: Path) -> None:
    """SCENARIO-REPORT-9763-GATES: discover static/dynamic consumers and timeouts."""
    import experiment_9763_v825_halueval_general_cohort_authority as r

    tests = tmp_path / "tests"
    tests.mkdir()
    (tests / "consumer.py").write_text(
        "from carnot.reporting import halueval_general_cohort_9763\n"
    )
    (tests / "dynamic.py").write_text(
        'importlib.import_module("carnot.reporting.halueval_general_cohort_9763")\n'
    )
    (tests / "mention.py").write_text('path="halueval_general_cohort_9763.json"\n')
    (tests / "unrelated.py").write_text("x = 1\n")
    (tests / "skip.txt").write_text("unused")
    (tests / "broken.py").write_text("import halueval_general_cohort_9763\ndef broken(\n")
    assert len(r.importers(tmp_path)) == 3
    assert r.command("ok", [r.PY, "-c", 'print("ok")'], tmp_path, 10)["passed"]
    assert not r.command("fail", [r.PY, "-c", "raise SystemExit(2)"], tmp_path, 10)["passed"]
    assert r.command("timeout", [r.PY, "-c", "import time;time.sleep(5)"], tmp_path, 0.01)[
        "timed_out"
    ]


def test_runner_gates_and_cli(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """SCENARIO-REPORT-9763-GATES: failed owned checks change scores; health does not."""
    import runpy
    import sys

    import experiment_9763_v825_halueval_general_cohort_authority as r

    work = build(tmp_path, monkeypatch)
    builds = []

    def sealed_build(*args: Any, **kwargs: Any) -> c.Json:
        builds.append(True)
        return work

    monkeypatch.setattr(r.c, "build", sealed_build)
    monkeypatch.setattr(r, "importers", lambda root: [])
    monkeypatch.setattr(
        r, "owned_coverage", lambda raw: dict(percent_covered=100.0, missing=0, excluded=0)
    )

    def command(name: str, argv: list[str], raw: Path, timeout: float) -> c.Json:
        out = raw / (name + ".stdout")
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text("FAILED tests/python/test_old.py::test_old\n" if name == "health" else "")
        return dict(
            name=name,
            argv=argv,
            passed=name != "health",
            timed_out=False,
            returncode=1 if name == "health" else 0,
            wall_time_s=0.0,
            stdout=c.reference(out),
        )

    monkeypatch.setattr(r, "command", command)
    out = tmp_path / "artifact.json"
    args = ["--date", "20261203", "--raw", str(tmp_path / "runner"), "--output", str(out)]
    assert r.main(args) == 0
    d = json.loads(out.read_text())
    assert d["cohort_authority_ready_score"] == 1
    assert d["health_run"]["affects_gate"] is False
    assert d["health_run"]["failed"]
    checks, measured = r.qualify(tmp_path / "gates")
    assert all(check["passed"] for check in checks)
    assert measured["percent_covered"] == 100.0
    monkeypatch.setattr(
        r, "owned_coverage", lambda raw: dict(percent_covered=99.0, missing=1, excluded=0)
    )
    assert r.main(args) == 1
    assert builds == [True]
    assert json.loads(out.read_text())["honest_verdict"] == "complete_null_v825_halueval_cohort"
    assert r.main(["--verify-seal", work["seal_reference"]["path"]]) == 0
    with pytest.raises(SystemExit):
        r.main(["--date", "20261204"])
    monkeypatch.setattr(sys, "argv", ["authority", "--verify-seal", work["seal_reference"]["path"]])
    with pytest.raises(SystemExit) as result:
        runpy.run_path(str(r.ROOT / r.OWNED[1]), run_name="__main__")
    assert result.value.code == 0


def test_coverage_receipt(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """SCENARIO-REPORT-9763-GATES: count every owned statement, including exclusions."""
    import experiment_9763_v825_halueval_general_cohort_authority as r

    class Coverage:
        def __init__(self, **kwargs: Any) -> None:
            pass

        def load(self) -> None:
            pass

        def analysis2(self, path: str) -> tuple[Any, ...]:
            return path, [1, 2], [], [], ""

    (tmp_path / "coverage").write_bytes(b"fixture coverage")
    monkeypatch.setattr(r.coverage, "Coverage", Coverage)
    assert r.owned_coverage(tmp_path)["percent_covered"] == 100.0


@pytest.mark.parametrize(
    "mutation",
    [
        "protocol",
        "fields",
        "shard",
        "tokens",
        "work_ref",
        "pins",
        "historical",
        "inventory",
        "reductions",
        "label_order",
        "labels",
    ],
)
def test_rehashed_tampering(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, mutation: str) -> None:
    """SCENARIO-REPORT-9763-ROLES/GATES: rehashed files cannot invent valid authority."""
    history = tmp_path / "data/history.json"
    c.write_json(history, dict(response="unrelated historical response"))
    work = build(tmp_path, monkeypatch)
    seal_path = Path(work["seal_reference"]["path"])
    seal = c.read_reference(work["seal_reference"])

    def replace(key: str, value: c.Json) -> None:
        ref = c.write_json(Path(seal[key]["path"]), value, immutable=False)
        seal[key] = ref
        work[key] = ref
        work["seal_reference"] = c.write_json(seal_path, seal, immutable=False)

    if mutation == "protocol":
        replace("protocol_reference", {})
    elif mutation == "fields":
        roster = c.read_reference(work["public_roster_reference"])
        roster["rows"][0]["label"] = 0
        replace("public_roster_reference", roster)
    elif mutation == "shard":
        replace("shard_a_roster_reference", dict(rows=[]))
    elif mutation == "tokens":
        roster = c.read_reference(work["public_roster_reference"])
        roster["rows"][0]["tokens_cond"][0] = -1
        roster["rows"][0]["total_tokens_cond"] += 1
        replace("public_roster_reference", roster)
        for shard in "abc":
            replace(
                f"shard_{shard}_roster_reference",
                dict(rows=[r for r in roster["rows"] if r["shard"] == shard]),
            )
    elif mutation == "work_ref":
        work["source_reference"] = {}
    elif mutation == "pins":
        monkeypatch.setattr(c, "SOURCE_SHA256", "invalid")
    elif mutation == "historical":
        history.write_text("{}")
    elif mutation == "inventory":
        c.write_json(tmp_path / "data/new.json", {})
    elif mutation == "reductions":
        work["rows"][0]["answer_tokens"] += 1
    else:
        labels = c.read_reference(work["evaluator_label_reference"])
        if mutation == "label_order":
            labels["label_access_monotonic_ns"] = 0
        else:
            labels["rows"][0]["label"] = 1 - labels["rows"][0]["label"]
        work["evaluator_label_reference"] = c.write_json(
            Path(work["evaluator_label_reference"]["path"]), labels, immutable=False
        )
    with pytest.raises(ValueError):
        c.verify_work(work, Tokenizer)


def test_heartbeat_and_historical_authentication(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """SCENARIO-REPORT-9763-GATES: exercise heartbeats with a synthetic clock."""
    ticks = iter(range(0, 100000, 61))
    monkeypatch.setattr(c.time, "monotonic", lambda: next(ticks))
    data = tmp_path / "data"
    data.mkdir()
    old = c.write_json(data / "old.json", dict(response="old prose"))
    c.write_json(data / "inventory.json", dict(files=[old], shingles=["ignored"]))
    rows = [
        dict(ID="x", user_query="question long enough", chatgpt_response="response long enough")
    ]
    assert len(c.inventory(tmp_path, rows)["files"]) == 2
    c.eligible(rows, dict(id_overlap_ids=[], prose_overlap_ids=[]), Tokenizer())
    (data / "old.json").write_text("{}")
    with pytest.raises(ValueError, match="historical"):
        c.inventory(tmp_path, rows)


def test_short_token_suffix_and_default_loader(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """SCENARIO-REPORT-9763-TOKENS: reject short/misaligned suffixes without inference."""
    import sys
    from types import SimpleNamespace

    monkeypatch.setitem(sys.modules, "llama_cpp", SimpleNamespace(Llama=Tokenizer))
    model = c.load_tokenizer(tmp_path / "unused")
    assert model.kwargs["vocab_only"] is True and model.kwargs["n_gpu_layers"] == 0

    class Short(Tokenizer):
        def tokenize(self, text: bytes, **kwargs: Any) -> list[int]:
            return list(range(len(text.split())))

    row = dict(ID="x", user_query="question long enough", chatgpt_response="longenoughanswer")
    assert c.eligible([row], dict(id_overlap_ids=[], prose_overlap_ids=[]), Short())[0] == []

    class Contextual(Tokenizer):
        def tokenize(self, text: bytes, **kwargs: Any) -> list[int]:
            result = list(text)
            if text.startswith(b"User") and text.endswith(b"answer"):
                result[-1] += 1
            return result

    with pytest.raises(ValueError, match="mismatch"):
        c.token_lengths(Contextual(), "question long enough", "longenoughanswer")


def test_runner_replay_and_size_limit(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """SCENARIO-REPORT-9763-GATES: replay CLI and publication size fail closed."""
    import experiment_9763_v825_halueval_general_cohort_authority as r

    work = build(tmp_path, monkeypatch)
    path = tmp_path / "work.json"
    c.write_json(path, work)
    monkeypatch.setattr(c, "verify_work", lambda w: True)
    assert r.main(["--replay-work", str(path)]) == 0
    with pytest.raises(ValueError, match="10 MB"):
        r.publish(tmp_path / "large.json", dict(payload="x" * 10_000_000))


def test_unstructured_historical_bytes(tmp_path: Path) -> None:
    """SCENARIO-REPORT-9763-BLIND: malformed legacy JSON must still exclude prose."""
    text = " ".join(f"legacy{i}" for i in range(15))
    data = tmp_path / "data"
    data.mkdir()
    (data / "old.json").write_text(text)
    (data / "empty.json").write_text("")
    row = dict(ID="x", user_query="question long enough", chatgpt_response=text)
    inv = c.inventory(tmp_path, [row])
    assert inv["prose_overlap_ids"] == ["x"]
    assert len(inv["files"]) == 2


def test_invalid_utf8_history_preserves_prose(tmp_path: Path) -> None:
    """SCENARIO-REPORT-9763-BLIND: invalid legacy bytes cannot hide valid prose."""
    text = " ".join(f"utfword{i}" for i in range(15))
    data = tmp_path / "data"
    data.mkdir()
    (data / "binary.json").write_bytes(b"\x82 " + text.encode())
    row = dict(ID="x", user_query="question long enough", chatgpt_response=text)
    assert c.inventory(tmp_path, [row])["prose_overlap_ids"] == ["x"]


def test_canonical_primary_exposures(tmp_path: Path) -> None:
    """SCENARIO-REPORT-9763-BLIND: canonical primary corpus files also count."""
    text = " ".join(f"primary{i}" for i in range(15))
    c.write_json(
        tmp_path / "results/experiment_1_corpus.json",
        dict(source_name="pminervini/HaluEval:general", response=text, question_id="qid"),
    )
    c.write_json(tmp_path / "results/experiment_9763_cohort.json", dict(ID="clean"))
    row = dict(ID="qid", user_query="question long enough", chatgpt_response=text)
    inv = c.inventory(tmp_path, [row])
    assert inv["id_overlap_ids"] == inv["prose_overlap_ids"] == ["qid"]
    assert len(inv["files"]) == 1


def test_legacy_contents_can_be_literal_or_hex(tmp_path: Path) -> None:
    """SCENARIO-REPORT-9763-BLIND: legacy fields use both text and byte encodings."""
    text = " ".join(f"literal{i}" for i in range(15))
    c.write_json(
        tmp_path / "data/history.json",
        dict(normalized_contents=text, source_bytes=(b"\x82 " + text.encode()).hex()),
    )
    row = dict(ID="x", user_query="question long enough", chatgpt_response=text)
    assert c.inventory(tmp_path, [row])["prose_overlap_ids"] == ["x"]


def test_duplicate_history_bytes_are_parsed_once(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """SCENARIO-REPORT-9763-BLIND: authenticate copies but parse identical bytes once."""
    text = " ".join(f"duplicate{i}" for i in range(15))
    c.write_json(tmp_path / "data/a.json", dict(response=text))
    c.write_json(tmp_path / "data/b.json", dict(response=text))
    original = c.documents
    parsed = []

    def documents(path: Path) -> Any:
        parsed.append(path)
        yield from original(path)

    monkeypatch.setattr(c, "documents", documents)
    row = dict(ID="x", user_query="question long enough", chatgpt_response=text)
    inv = c.inventory(tmp_path, [row])
    assert len(inv["files"]) == 2 and len(parsed) == 1
    assert inv["prose_overlap_ids"] == ["x"]


def test_repeated_prose_across_distinct_files(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """SCENARIO-REPORT-9763-BLIND: metadata changes must not repeat prose reduction."""
    text = " ".join(f"repeated{i}" for i in range(15))
    c.write_json(tmp_path / "data/a.json", dict(response=text, id="a"))
    c.write_json(tmp_path / "data/b.json", dict(response=text, id="b"))
    original = c.shingles
    seen = []

    def shingles(value: str) -> set[str]:
        if value == text:
            seen.append(True)
        return original(value)

    monkeypatch.setattr(c, "shingles", shingles)
    row = dict(ID="x", user_query="question long enough", chatgpt_response=text)
    assert c.inventory(tmp_path, [row])["prose_overlap_ids"] == ["x"]
    assert len(seen) == 2


def test_nested_encoded_prose(tmp_path: Path) -> None:
    """SCENARIO-REPORT-9763-BLIND: nested byte inventories retain decoded prose bodies."""
    text = " ".join(f"nested{i}" for i in range(15))
    encoded = json.dumps(dict(body=text.replace(" ", "\n"))).encode().hex()
    c.write_json(tmp_path / "data/history.json", dict(normalized_contents={"document": encoded}))
    row = dict(ID="x", user_query="question long enough", chatgpt_response=text)
    assert c.inventory(tmp_path, [row])["prose_overlap_ids"] == ["x"]


def test_coverage_bookkeeping_is_not_prose(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """SCENARIO-REPORT-9763-BLIND: coverage positions are metadata, not corpus prose."""
    text = " ".join(f"coverage{i}" for i in range(15))
    rows = [dict(line=i, path="python/old.py", executed=True, excluded=False) for i in range(20)]
    c.write_json(tmp_path / "data/history.json", dict(coverage=rows, body=text))
    original = c.shingles
    visited = []

    def shingles(value: str) -> set[str]:
        visited.append(value)
        return original(value)

    monkeypatch.setattr(c, "shingles", shingles)
    row = dict(ID="x", user_query="question long enough", chatgpt_response=text)
    inv = c.inventory(tmp_path, [row])
    assert inv["prose_overlap_ids"] == ["x"]
    assert len(inv["files"]) == 1 and "python/old.py" not in visited


def test_dataset_qualified_identity(tmp_path: Path) -> None:
    """SCENARIO-REPORT-9763-IDENTITY: unrelated local counters are not global IDs."""
    row = dict(ID="1", user_query="question long enough", chatgpt_response="response long enough")
    history = tmp_path / "data/history.json"
    c.write_json(history, dict(source_name="other-corpus", ID="1"))
    inv = c.inventory(tmp_path, [row])
    assert inv["id_overlap_ids"] == []
    clean, _ = c.eligible([row], inv, Tokenizer())
    assert clean[0]["item_id"] == "halueval/general:1"
    assert clean[0]["source_row_id"] == "1"
    for record in [
        dict(source_name="pminervini/HaluEval:general", ID="1"),
        dict(item_id="halueval/general:1"),
        dict(dataset="HaluEval", config="general", ID="1"),
    ]:
        c.write_json(history, record, immutable=False)
        assert c.inventory(tmp_path, [row])["id_overlap_ids"] == ["1"]
    rows = [dict(row, ID=""), dict(row, ID="ID")]
    assert c.eligible(rows, dict(id_overlap_ids=[], prose_overlap_ids=[]), Tokenizer())[0] == []


def test_numeric_arrays_preserve_id_lists(tmp_path: Path) -> None:
    """SCENARIO-REPORT-9763-BLIND: pixels are not prose; numeric ID lists still count."""
    text = " ".join(f"array{i}" for i in range(15))
    c.write_json(
        tmp_path / "data/history.json",
        dict(
            source_name="pminervini/HaluEval:general",
            source_ids=[1],
            pixels=[list(range(64)) for _ in range(64)],
            body=text,
        ),
    )
    rows = [
        dict(ID="1", user_query="first long question", chatgpt_response="first long response"),
        dict(ID="2", user_query="second long question", chatgpt_response=text),
    ]
    inv = c.inventory(tmp_path, rows)
    assert inv["id_overlap_ids"] == ["1"]
    assert inv["prose_overlap_ids"] == ["2"]
    assert inv["literal_numeric_id_collision_count"] == 1


def test_parquet_projection_retains_prose_and_ids(tmp_path: Path) -> None:
    """SCENARIO-REPORT-9763-BLIND: do not materialize pixel arrays for prose inventory."""
    path = tmp_path / "history.parquet"
    pq.write_table(
        pa.Table.from_pylist(
            [dict(source_ids=[1, 2], response="human response text", pixels=[[0, 1], [2, 3]])]
        ),
        path,
    )
    rows = list(c.documents(path))
    assert rows == [dict(source_ids=[1, 2], response="human response text")]
