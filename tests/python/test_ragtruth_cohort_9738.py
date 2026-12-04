"""REQ-REPORT-9738-BLIND/TOKENS/PROTOCOL/GATES: private authority fixtures."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import pytest

from carnot.reporting import ragtruth_cohort_v823 as c


class Tokenizer:
    def __init__(self, **kwargs: Any) -> None:
        self.kwargs = kwargs
        self.calls: list[bytes] = []

    def tokenize(self, text: bytes, **kwargs: Any) -> list[int]:
        assert kwargs == dict(add_bos=False, special=False)
        self.calls.append(text)
        return list(range(len(text.split())))

    def close(self) -> None:
        pass


def fixture(root: Path, count: int = 300) -> None:
    data = root / "data/ragtruth"
    data.mkdir(parents=True)
    (root / "model.gguf").write_bytes(b"private fixture vocabulary")
    sources, responses = [], []
    for i in range(count):
        sid = str(i)
        sources.append(
            dict(
                source_id=sid,
                task_type="QA",
                source_info=dict(
                    question=f"q{i}", passages=" ".join(f"p{i}_{j}" for j in range(8))
                ),
                prompt=f"q{i}",
            )
        )
        for j, model in enumerate(c.SIBLINGS):
            responses.append(
                dict(
                    id=f"{i}-{j}",
                    source_id=sid,
                    model=model,
                    quality="good",
                    response="two words",
                    labels=[{}] if i % 2 else [],
                )
            )
    (data / "source_info.jsonl").write_text("".join(json.dumps(x) + "\n" for x in sources))
    (data / "response.jsonl").write_text("".join(json.dumps(x) + "\n" for x in responses))
    roster = root / c.HISTORY[0]
    roster.parent.mkdir(parents=True)
    roster.write_text('{"rows":[]}')
    for n in (3669, 8084, 9097):
        (root / f"results/experiment_{n}_fixture.json").write_text("{}")
    (root / "data/realistic_factual_corpus_fixture.jsonl").write_text("{}\n")


def test_public_projection_and_normalization(tmp_path: Path) -> None:
    """REQ-REPORT-9738-BLIND: annotations are never passed to a JSON decoder."""
    p = tmp_path / "responses.jsonl"
    p.write_text(
        '{"id":"1","source_id":"2","model":"m","quality":"good",'
        '"response":"quoted \\"labels\\": []","labels":[DO NOT DECODE]}\n'
    )
    assert c.public_responses(p)[0]["source_id"] == "2"
    assert "labels" not in c.public_responses(p)[0]
    assert c.shingles("Ａ B  C d E f") == c.shingles("a b c D e f")
    assert c.shingles("short") == {("short",)}
    assert c.shingles("") == set()


def test_exposure_inventory(tmp_path: Path) -> None:
    """REQ-REPORT-9738-BLIND: IDs, hashes, source bytes and text all exclude."""
    fixture(tmp_path, 4)
    sources = c.sources(tmp_path / "data/ragtruth/source_info.jsonl")
    (tmp_path / c.HISTORY[0]).write_text(json.dumps(dict(rows=[dict(source_id="0")])))
    (tmp_path / "results/experiment_3669_fixture.json").write_text(
        json.dumps(
            dict(
                evidence_passage="p1_0 p1_1 p1_2 p1_3 p1_4",
                normalized_source_hash=c.hash_value(sources[2]["source_info"]),
            )
        )
    )
    (tmp_path / "results/experiment_8084_fixture.json").write_text(
        json.dumps(
            dict(
                source_bytes=b"p3_0 p3_1 p3_2 p3_3 p3_4".hex(),
                known_source_ids=["0"],
                normalized_contents={"x": "not-hex"},
            )
        )
    )
    inv = c.inventory(tmp_path, sources)
    assert {"0", "2"} <= set(inv["source_ids"])
    assert c.shingles("p1_0 p1_1 p1_2 p1_3 p1_4") <= set(map(tuple, inv["shingles"]))
    assert inv["issues"]
    assert c.inventory(tmp_path / "absent", [])["issues"]


def test_token_filter_and_sibling_rejection(tmp_path: Path) -> None:
    """REQ-REPORT-9738-TOKENS: exact full strings, boundaries and sibling integrity."""
    fixture(tmp_path, 5)
    src = c.sources(tmp_path / "data/ragtruth/source_info.jsonl")
    rows = c.public_responses(tmp_path / "data/ragtruth/response.jsonl")
    rows[0]["response"] = "one"
    rows[3]["response"] = "word " * 1024
    rows[6]["quality"] = "bad"
    rows.append(dict(rows[9]))
    model = Tokenizer()
    eligible, rejected = c.eligible(src, rows, dict(source_ids=["4"], shingles=[]), model)
    assert not eligible
    assert rejected == dict(exposure=1, siblings=2, tokens=2)
    assert b"Question:\nq0\nAnswer:\none" in model.calls
    rows = c.public_responses(tmp_path / "data/ragtruth/response.jsonl")
    src[0]["task_type"] = "Summary"
    inv = dict(
        source_ids=[], shingles=[list(x) for x in c.shingles(src[1]["source_info"]["passages"])]
    )
    eligible, rejected = c.eligible(src, rows, inv, model)
    assert len(eligible) == 3 and rejected["exposure"] == 1
    assert c.lengths(model, "q", "a b")["answer_tokens"] == 2
    assert c.lengths(model, "q", "a " * 1021)["total_tokens"] == 1024


def test_sha_partition_and_disjointness(tmp_path: Path) -> None:
    """REQ-REPORT-9738-TOKENS: independent role hashes and no passage replacement."""
    fixture(tmp_path)
    src = c.sources(tmp_path / "data/ragtruth/source_info.jsonl")
    rows = c.public_responses(tmp_path / "data/ragtruth/response.jsonl")
    eligible, _ = c.eligible(src, rows, dict(source_ids=[], shingles=[]), Tokenizer())
    public = c.partition(list(reversed(eligible)))
    ids = sorted(
        (str(i) for i in range(300)),
        key=lambda s: hashlib.sha256(("v823-ragtruth-qa|" + s).encode()).hexdigest(),
    )
    assert [x["source_id"] for x in public["questions"]] == ids
    assert public == c.partition(eligible)
    assert [x["static_role"] for x in public["questions"][:150]] == ["TRAIN150"] * 150
    online = sorted(
        ids, key=lambda s: hashlib.sha256(("v823-ragtruth-online|" + s).encode()).hexdigest()
    )
    by_id = {x["source_id"]: x for x in public["questions"]}
    assert all(by_id[s]["online_role"] == "TRAIN100" for s in online[:100])
    assert [by_id[online[100 + i * 5]]["online_role"] for i in range(10)] == [
        f"STREAM{i + 1:02d}" for i in range(10)
    ]
    assert len(public["rows"]) == 900
    assert c.disjoint(public["questions"])
    public["questions"][1]["passages"] = public["questions"][0]["passages"]
    assert not c.disjoint(public["questions"])


def test_seal_before_labels_and_replay(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """REQ-REPORT-9738-BLIND/PROTOCOL: disk seal precedes evaluator decoding."""
    fixture(tmp_path)
    raw = tmp_path / "authority"
    original = c.evaluator
    seen: list[bool] = []

    def guarded(path: Path, public: c.Json, seal: c.Json) -> c.Json:
        seen.append((raw / "seal.json").exists())
        assert c.reference(raw / "public_roster.json") == seal["public_roster_reference"]
        return original(path, public, seal)

    monkeypatch.setattr(c, "evaluator", guarded)
    work = c.build(tmp_path, raw, tmp_path / "model.gguf", Tokenizer)
    assert seen == [True] and work["cohort_ok"]
    assert work["question_count"] == 300 and work["response_count"] == 900
    assert work["max_total_tokens"] <= 1024 and work["independent_cohort_verified"]
    assert c.replay(work)
    assert c.protocol()["static"]["primary"]["features"] == [0, 4, 5, 6]
    assert c.protocol()["static"]["acceptance"]["bootstrap_draws"] == 10000
    assert "labels" not in (raw / "public_roster.json").read_text()
    label_path = Path(work["evaluator_label_reference"]["path"])
    label_path.write_text("{}")
    assert not c.replay(work)
    with pytest.raises(ValueError, match="immutable"):
        c.seal_file(raw / "public_roster.json", {})


def test_null_never_reads_labels(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """REQ-REPORT-9738-GATES: insufficient or duplicated sources cannot qualify."""
    fixture(tmp_path, 2)

    def forbidden(*args: Any) -> None:
        pytest.fail("null cohort accessed labels")

    monkeypatch.setattr(c, "evaluator", forbidden)
    work = c.build(tmp_path, tmp_path / "out", tmp_path / "model.gguf", Tokenizer)
    assert not work["cohort_ok"] and not work["independent_cohort_verified"]
    assert work["question_count"] == 2 and c.replay(work)
    work["question_count"] = 300
    assert not c.replay(work)


def test_imbalanced_labels(tmp_path: Path) -> None:
    """REQ-REPORT-9738-TOKENS: class balance is checked only after freezing roles."""
    fixture(tmp_path)
    p = tmp_path / "data/ragtruth/response.jsonl"
    p.write_text(p.read_text().replace("[{}]", "[]"))
    work = c.build(tmp_path, tmp_path / "out", tmp_path / "model.gguf", Tokenizer)
    assert not work["cohort_ok"] and work["independent_cohort_verified"]
    assert c.replay(work)


def test_runner_commands_and_gates(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """REQ-REPORT-9738-GATES: real receipts, timeouts, and owned statement accounting."""
    from carnot.reporting import ragtruth_cohort_runner_v823 as r
    import subprocess
    import sys

    ok = r.command("ok", [sys.executable, "-c", 'print("receipt")'], tmp_path, 30)
    assert ok["passed"] and Path(ok["stdout"]["path"]).read_text().strip() == "receipt"
    bad = r.command("bad", [sys.executable, "-c", "raise SystemExit(3)"], tmp_path, 30)
    assert not bad["passed"] and bad["returncode"] == 3

    class Process:
        pid = 1
        returncode = -9

        def __init__(self, *args: Any, **kwargs: Any) -> None:
            self.calls = 0

        def wait(self, **kwargs: Any) -> int:
            self.calls += 1
            if self.calls == 1:
                raise subprocess.TimeoutExpired("fixture", 60)
            return self.returncode

    monkeypatch.setattr(r.subprocess, "Popen", Process)
    monkeypatch.setattr(r.os, "killpg", lambda *args: None)
    receipt = r.command("timeout", ["fixture"], tmp_path, 0)
    assert receipt["timed_out"] and not receipt["passed"]

    class Cov:
        def __init__(self, **kwargs: Any) -> None:
            pass

        def load(self) -> None:
            pass

        def analysis2(self, path: str) -> Any:
            return path, [1, 2], [], [], ""

    monkeypatch.setattr(r.coverage, "Coverage", Cov)
    (tmp_path / "coverage").write_bytes(b"fixture")
    assert r.owned_coverage(tmp_path)["percent_covered"] == 100.0
    monkeypatch.setattr(r, "command", lambda name, argv, raw, timeout: dict(name=name, passed=True))
    monkeypatch.setattr(r, "importers", lambda: [])
    checks, measured = r.qualify(tmp_path)
    assert all(x["passed"] for x in checks) and measured["missing"] == 0
    assert not r.importers()


def test_runner_publication_cli(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """REQ-REPORT-9738-GATES: local publication, CLI replay and health isolation."""
    from carnot.reporting import ragtruth_cohort_runner_v823 as r

    fixture(tmp_path, 2)
    real_build = c.build
    monkeypatch.setattr(
        c, "build", lambda root, raw, model: real_build(root, raw, model, Tokenizer)
    )
    monkeypatch.setattr(
        r,
        "qualify",
        lambda raw: (
            [dict(name="owned_tests", passed=True)],
            dict(percent_covered=100.0, missing=0, excluded=0),
        ),
    )
    monkeypatch.setattr(
        r,
        "command",
        lambda name, argv, raw, timeout: dict(
            name=name, passed=True, timed_out=False, wall_time_s=0.0, returncode=0, argv=argv
        ),
    )
    output = tmp_path / "result.json"
    argv = [
        "--date",
        "20261203",
        "--root",
        str(tmp_path),
        "--raw",
        str(tmp_path / "out"),
        "--model",
        str(tmp_path / "model.gguf"),
        "--output",
        str(output),
    ]
    assert r.main(argv) == 0
    artifact = json.loads(output.read_text())
    assert artifact["honest_verdict"] == "complete_null_v823_ragtruth_cohort"
    assert not artifact["health_run"]["affects_gate"]
    assert r.main(["--cold-replay", str(output)]) == 0
    artifact["question_count"] = 300
    artifact.pop("reproducibility_checksum")
    artifact["reproducibility_checksum"] = c.hash_value(artifact)
    output.write_text(json.dumps(artifact))
    assert r.main(["--cold-replay", str(output)]) == 1
    with pytest.raises(SystemExit):
        r.main(["--date", "bad"])


def test_other_task_source_shapes() -> None:
    """REQ-REPORT-9738-BLIND: non-QA historical sources still contribute exclusions."""
    assert "table" in c.passage(dict(source_info=dict(table="historical facts")))
    assert c.passage(dict(source_info="plain historical passage")) == "plain historical passage"


def test_heartbeat_loader_and_cli(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """REQ-REPORT-9738-GATES: exercise liveness branches and standalone replay."""
    from carnot.reporting import ragtruth_cohort_runner_v823 as r
    import itertools
    import runpy
    import sys
    from types import SimpleNamespace

    fixture(tmp_path, 2)
    ticks = itertools.count(0, 61)
    monkeypatch.setattr(c.time, "monotonic", lambda: float(next(ticks)))
    assert c.reference(tmp_path / "model.gguf")["sha256"]
    base = tmp_path / "results/raw/experiment_8084_fixture"
    base.mkdir()
    (base / "public.json").write_text("{}")
    catalog = c.sources(tmp_path / "data/ragtruth/source_info.jsonl")
    inv = c.inventory(tmp_path, catalog)
    candidates, _ = c.eligible(
        catalog, c.public_responses(tmp_path / "data/ragtruth/response.jsonl"), inv, Tokenizer()
    )
    assert candidates
    monkeypatch.setitem(sys.modules, "llama_cpp", SimpleNamespace(Llama=Tokenizer))
    assert isinstance(c.load_tokenizer(vocab_only=True, n_gpu_layers=0), Tokenizer)
    assert not c.replay({})
    assert not r.cold(tmp_path / "missing.json")
    assert r.importers() == []
    work = c.build(tmp_path, tmp_path / "out", tmp_path / "model.gguf", Tokenizer)
    c.seal_file(tmp_path / "work.json", work)
    assert r.cold(tmp_path / "work.json")
    monkeypatch.setattr(
        sys, "argv", ["experiment_9738", "--cold-replay", str(tmp_path / "work.json")]
    )
    with pytest.raises(SystemExit) as result:
        runpy.run_path(str(c.ROOT / r.OWNED[2]), run_name="__main__")
    assert result.value.code == 0


def test_rehashed_authority_mutations(tmp_path: Path) -> None:
    """REQ-REPORT-9738-PROTOCOL: altering semantic operands cannot pass cold replay."""
    fixture(tmp_path, 2)
    work = c.build(tmp_path, tmp_path / "out", tmp_path / "model.gguf", Tokenizer)
    public_path = Path(work["public_roster_reference"]["path"])
    public = json.loads(public_path.read_text())
    public["rows"][0]["static_role"] = "TEST100"
    public_path.write_text(json.dumps(public))
    work["public_roster_reference"] = c.reference(public_path)
    assert not c.replay(work)


def test_seal_binding_rejects_rehashed_consistent_mutation(tmp_path: Path) -> None:
    """SCENARIO-REPORT-9738-PROTOCOL: public edits cannot replace the original seal."""
    fixture(tmp_path, 2)
    work = c.build(tmp_path, tmp_path / "out", tmp_path / "model.gguf", Tokenizer)
    public_path = Path(work["public_roster_reference"]["path"])
    public = json.loads(public_path.read_text())
    public["candidates"][0]["responses"][0]["response"] = "changed two words"
    public = c.partition(public["candidates"])
    public_path.write_text(json.dumps(public))
    work["public_roster_reference"] = c.reference(public_path)
    work["rows"] = public["rows"]
    work["per_unit_rows"] = public["rows"]
    assert not c.replay(work)


def test_cold_authenticates_work_reference(tmp_path: Path) -> None:
    """REQ-REPORT-9738-GATES: a changed work sidecar cannot keep a positive seal."""
    from carnot.reporting import ragtruth_cohort_runner_v823 as r

    fixture(tmp_path, 2)
    work = c.build(tmp_path, tmp_path / "out", tmp_path / "model.gguf", Tokenizer)
    work_ref = c.seal_file(tmp_path / "work.json", work)
    artifact = dict(
        work_reference=work_ref,
        question_count=work["question_count"],
        cohort_authority_ready_score=0,
        gate_check_summary=[],
    )
    artifact["reproducibility_checksum"] = c.hash_value(artifact)
    p = tmp_path / "artifact.json"
    p.write_text(json.dumps(artifact))
    assert r.cold(p)
    (tmp_path / "work.json").write_text("{}")
    assert not r.cold(p)


@pytest.mark.parametrize(
    "source",
    [
        "import carnot.reporting.ragtruth_cohort_v823 as cohort",
        "from carnot.reporting import ragtruth_cohort_v823 as cohort",
        "from carnot.reporting.ragtruth_cohort_runner_v823 import main",
        "from . import ragtruth_cohort_v823",
        "from .ragtruth_cohort_v823 import build",
        "def deferred():\n    import carnot.reporting.ragtruth_cohort_v823",
        "import experiment_9738_v823_ragtruth_cohort_authority",
        'importlib.import_module("carnot.reporting.ragtruth_cohort_v823")',
        '__import__("carnot.reporting.ragtruth_cohort_v823")',
        "from carnot.reporting import ragtruth_cohort_v823\ninvalid (",
    ],
)
def test_real_imports_remain_gating(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, source: str
) -> None:
    """SCENARIO-REPORT-9738-IMPORTERS: retain actual and unparseable consumers."""
    from carnot.reporting import ragtruth_cohort_runner_v823 as runner

    consumer = tmp_path / "python/consumer.py"
    consumer.parent.mkdir()
    consumer.write_text(source + "\n")
    monkeypatch.setattr(runner.c, "ROOT", tmp_path)
    assert runner.importers() == ["python/consumer.py"]


def test_evidence_mentions_are_not_imports(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """SCENARIO-REPORT-9738-IMPORTERS: V824's exposure path is historical data."""
    from carnot.reporting import ragtruth_cohort_runner_v823 as runner

    consumer = tmp_path / "python/consumer.py"
    consumer.parent.mkdir()
    consumer.write_text(
        '"""Read ragtruth_cohort_v823 evidence without loading its code."""\n'
        "# ragtruth_cohort_runner_v823 is not imported here.\n"
        'HISTORY = "results/raw/experiment_9738_v823_ragtruth_cohort_authority/'
        'exposure_inventory.json"\n'
        "import json\n"
        "from pathlib import Path\n"
    )
    (consumer.parent / "unrelated.py").write_text("import json\n")
    for relative in [*runner.OWNED, runner.TEST]:
        owned = tmp_path / relative
        owned.parent.mkdir(parents=True, exist_ok=True)
        owned.write_text("from carnot.reporting import ragtruth_cohort_v823\n")
    monkeypatch.setattr(runner.c, "ROOT", tmp_path)
    assert runner.importers() == []
