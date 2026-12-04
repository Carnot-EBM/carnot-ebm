"""REQ-REPORT-9750-EXPOSURE/BLIND/PROTOCOL: private, annotation-blind fixtures."""

from __future__ import annotations

from collections import Counter
import json
from pathlib import Path
from typing import Any

import pytest

from carnot.reporting import ragtruth_cohort_v824 as c


class Tokenizer:
    """Count fixture words so boundary checks do not require a model download."""

    def __init__(self, **kwargs: Any) -> None:
        self.kwargs = kwargs
        self.calls: list[bytes] = []
        self.closed = False

    def tokenize(self, text: bytes, **kwargs: Any) -> list[int]:
        assert kwargs == dict(add_bos=False, special=False)
        self.calls.append(text)
        return list(range(len(text.split())))

    def close(self) -> None:
        self.closed = True


def fixture(root: Path) -> tuple[list[c.Json], list[c.Json]]:
    """Supply 307 clean candidates and one exposed train source, never real labels."""
    data = root / "data/ragtruth"
    data.mkdir(parents=True)
    (root / "model.gguf").write_bytes(b"fixture vocabulary")
    sources, responses = [], []
    for task, count in zip(c.TASKS, (143, 84, 80), strict=True):
        for i in range(count):
            sid = f"{task}-{i}"
            body = " ".join(f"{sid}_{j}" for j in range(15))
            sources.append(
                dict(source_id=sid, task_type=task, source_info=dict(review=body), prompt=sid)
            )
            for j, model in enumerate(c.SIBLINGS):
                responses.append(
                    dict(
                        id=f"{sid}-{j}",
                        source_id=sid,
                        model=model,
                        quality="good",
                        split="test",
                        response="two words",
                        labels=[{}] if i % 2 else [],
                    )
                )
    sources.append(dict(source_id="old", task_type="QA", source_info="old prose", prompt="old"))
    responses.append(
        dict(
            id="old",
            source_id="old",
            model=c.SIBLINGS[0],
            quality="good",
            split="train",
            response="old",
            labels=[],
        )
    )
    for name, rows in (("source_info", sources), ("response", responses)):
        (data / f"{name}.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    exposed = root / "exposed.json"
    exposed.write_text(json.dumps(dict(source_id="old", evidence_passage="old prose")))
    c.seal_file(root / c.HISTORY, dict(files=[c.reference(exposed)], source_ids=["old"]))
    return sources, c.public_responses(data / "response.jsonl")


def test_projection_and_exact_prose(tmp_path: Path) -> None:
    """REQ-REPORT-9750-EXPOSURE: no labels decoded, keys excluded, exact 12 words."""
    p = tmp_path / "r.jsonl"
    p.write_text(
        '{"id":"a","source_id":"x","split":"test","response":"\\"labels\\": []","labels":[INVALID]}\n'
    )
    assert c.public_responses(p) == [
        dict(id="a", source_id="x", split="test", response='"labels": []')
    ]
    text = "a b c d e f g h i j k l"
    assert c.shingles("Ａ B  c d e f g h i j k l") == {tuple(text.split())}
    assert c.shingles("a b c d e") == set()
    assert c.prose(dict(schema_key=[text, dict(other="tail")], flag=True)) == text + "\ntail\n"
    assert c.shingles(dict(shared_schema_key=text)) == c.shingles(text)
    assert not c.shingles(text) & c.shingles(
        "a b c d e entirely different long prose words now here"
    )


def test_inventory_and_filter(tmp_path: Path) -> None:
    """REQ-REPORT-9750-EXPOSURE: exposed IDs/prose, split, quality and token bounds."""
    src, rows = fixture(tmp_path)
    body = src[0]["source_info"]
    exposed = tmp_path / "exposed.json"
    exposed.write_text(
        json.dumps(
            dict(
                source_id="old",
                source_info=body,
                question="some prose",
                source_bytes=b"other prose".hex(),
                normalized_contents={"x": b"more prose".hex()},
            )
        )
    )
    (tmp_path / c.HISTORY).unlink()
    c.seal_file(tmp_path / c.HISTORY, dict(files=[c.reference(exposed)], source_ids=["old"]))
    inv = c.inventory(tmp_path, src, rows)
    assert inv["source_ids"] == ["old"]
    assert c.shingles(body) <= set(map(tuple, inv["shingles"]))
    model = Tokenizer()
    rows[4]["quality"] = "bad"
    rows[5]["quality"] = "bad"
    rows[8]["response"] = "w " * 1024
    candidates, rejected = c.eligible(src, rows, inv, model)
    assert rejected == dict(exposure=1, siblings=1, tokens=1)
    assert len(candidates) == 304
    assert b"QA-2\n\ntwo words" in model.calls
    assert all(len(x["responses"]) == 3 for x in candidates)
    assert candidates[0]["responses"][0]["model"] == c.SIBLINGS[0]
    assert c.lengths(model, "q", "a " * 1023)["total_tokens"] == 1024
    exposed.write_text("{}")
    with pytest.raises(AssertionError, match="historical"):
        c.inventory(tmp_path, src, rows)


def test_selection_roles_and_shards(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """REQ-REPORT-9750-BLIND: 300/900, balanced roles, 100/100/100 union, no labels."""
    src, rows = fixture(tmp_path)
    candidates, _ = c.eligible(src, rows, dict(source_ids=["old"], shingles=[]), Tokenizer())
    public = c.partition(candidates)
    assert public == c.partition(list(reversed(candidates)))
    assert len(public["questions"]) == 300 and len(public["rows"]) == 900
    assert Counter(q["task_type"] for q in public["questions"]) == dict(
        zip(c.TASKS, (140, 80, 80), strict=True)
    )
    assert Counter(q["static_role"] for q in public["questions"]) == dict(
        TRAIN150=150, CAL50=50, TEST100=100
    )
    online = Counter(q["online_role"] for q in public["questions"])
    assert online["TRAIN100"] == 100 and all(online[f"STREAM{i:02d}"] == 5 for i in range(1, 11))
    assert all(
        q["online_role"] == q["static_role"]
        for q in public["questions"]
        if q["static_role"] in ("CAL50", "TEST100")
    )
    sets = []
    for start in (0, 100, 200):
        qs = public["questions"][start : start + 100]
        counts = Counter(q["task_type"] for q in qs)
        assert (
            counts["QA"] in (46, 47)
            and counts["Data2txt"] in (26, 27)
            and counts["Summary"] in (26, 27)
        )
        sets.append({q["source_id"] for q in qs})
    assert len(set.union(*sets)) == 300 and not any(
        sets[i] & sets[j] for i in range(3) for j in range(i)
    )
    assert all("labels" not in row and "is_hallucination" not in row for row in public["rows"])
    original = c.evaluator

    def guarded(path: Path, public: c.Json, seal: c.Json) -> c.Json:
        assert (tmp_path / "out/seal.json").exists()
        return original(path, public, seal)

    monkeypatch.setattr(c, "evaluator", guarded)
    work = c.build(tmp_path, tmp_path / "out", tmp_path / "model.gguf", Tokenizer)
    assert work["independent_cohort_verified"] and work["cohort_ok"]
    assert work["eligible_candidate_count"] == 307 and work["task_type_counts"] == dict(
        QA=140, Data2txt=80, Summary=80
    )
    for key in ["public_roster_reference", *[f"shard_{s}_roster_reference" for s in "abc"]]:
        value = json.loads(Path(work[key]["path"]).read_text())
        assert '"labels"' not in json.dumps(value)
    assert c.verify_seal(work["seal_reference"])
    assert c.protocol()["static"]["primary"] == dict(arm="raw_energy", features=[0, 4, 5, 6])
    assert c.partition(candidates[:2])["questions"] == []


def test_null_and_seal_tampering(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """SCENARIO-REPORT-9750-BLIND: shortages never read outcomes; drift fails closed."""
    fixture(tmp_path)
    path = tmp_path / "data/ragtruth/response.jsonl"
    path.write_text(path.read_text().splitlines()[0] + "\n")
    monkeypatch.setattr(c, "evaluator", lambda *a: pytest.fail("labels read on null"))
    work = c.build(tmp_path, tmp_path / "out", tmp_path / "model.gguf", Tokenizer)
    assert not work["cohort_ok"] and work["question_count"] == 0
    assert json.loads(Path(work["evaluator_label_reference"]["path"]).read_text())["labels"] == {}
    p = tmp_path / "sealed.json"
    ref = c.seal_file(p, dict(a=1))
    assert c.seal_file(p, dict(a=1)) == ref
    with pytest.raises(ValueError, match="seal drift"):
        c.seal_file(p, dict(a=2))
    public = Path(work["public_roster_reference"]["path"])
    public.write_text("{}")
    with pytest.raises(AssertionError, match="seal"):
        c.verify_seal(work["seal_reference"])


def test_tokenizer_and_heartbeat(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """REQ-REPORT-9750-PROTOCOL: CPU vocabulary invocation and observable hashing."""
    import sys
    from types import SimpleNamespace

    monkeypatch.setitem(sys.modules, "llama_cpp", SimpleNamespace(Llama=Tokenizer))
    model = c.load_tokenizer(vocab_only=True, n_gpu_layers=0)
    assert model.kwargs == dict(vocab_only=True, n_gpu_layers=0)
    p = tmp_path / "bytes"
    p.write_bytes(b"data")
    ticks = iter(range(0, 10000, 61))
    monkeypatch.setattr(c.time, "monotonic", lambda: next(ticks))
    assert c.reference(p)["sha256"].startswith("sha256:")
    fixture(tmp_path)
    src = c.records(tmp_path / "data/ragtruth/source_info.jsonl")
    rows = c.public_responses(tmp_path / "data/ragtruth/response.jsonl")
    c.inventory(tmp_path, src, rows)
    c.eligible(src[:1], rows, dict(source_ids=[], shingles=[]), Tokenizer())


def test_commands_coverage_and_importers(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """REQ-REPORT-9750-PROTOCOL: real subprocess logs, timeout, and owned receipt math."""
    import coverage
    import sys
    from carnot.reporting import ragtruth_cohort_runner_v824 as r

    receipt = r.command("ok", [sys.executable, "-c", "print('ok')"], tmp_path, 5)
    assert receipt["passed"] and not receipt["timed_out"]
    receipt = r.command(
        "timeout", [sys.executable, "-c", "import time; time.sleep(10)"], tmp_path, 0.01
    )
    assert receipt["timed_out"] and not receipt["passed"]
    root = tmp_path / "repo"
    for base in ("python", "tests", "scripts"):
        (root / base).mkdir(parents=True)
    (root / "tests/consumer.py").write_text("import ragtruth_cohort_v824")
    monkeypatch.setattr(c, "ROOT", root)
    assert r.importers() == ["tests/consumer.py"]
    p = root / "tiny.py"
    p.write_text("x = 1\n")
    monkeypatch.setattr(r, "OWNED", ["tiny.py"])
    cov = coverage.Coverage(data_file=str(tmp_path / "coverage"), config_file=False)
    cov.start()
    exec(compile(p.read_text(), str(p), "exec"), {})
    cov.stop()
    cov.save()
    measured = r.owned_coverage(tmp_path)
    assert measured["percent_covered"] == 100.0 and measured["excluded"] == 0
    monkeypatch.setattr(r, "command", lambda name, *a: dict(name=name, passed=True))
    monkeypatch.setattr(r, "importers", lambda: [])
    checks, measured = r.qualify(tmp_path)
    assert all(x["passed"] for x in checks)


@pytest.mark.parametrize("ready", [True, False])
def test_cli_publication(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, ready: bool) -> None:
    """REQ-REPORT-9750-PROTOCOL: health cannot flip gates; CLI and atomic output work."""
    import runpy
    import sys
    from carnot.reporting import ragtruth_cohort_runner_v824 as r

    fixture(tmp_path)
    work = c.build(tmp_path, tmp_path / "work", tmp_path / "model.gguf", Tokenizer)
    monkeypatch.setattr(c, "build", lambda *a: work)
    monkeypatch.setattr(
        r, "qualify", lambda raw: ([dict(name="owned", passed=ready)], dict(percent_covered=100.0))
    )
    health_out = tmp_path / "health.stdout"
    health_out.write_text("FAILED tests/python/old.py::test_old\nERROR tests/python/older.py\n")

    def command(name: str, *args: Any) -> c.Json:
        return dict(
            name=name,
            passed=name != "health_run",
            timed_out=ready,
            wall_time_s=0.1,
            stdout=c.reference(health_out),
        )

    monkeypatch.setattr(r, "command", command)
    output = tmp_path / "artifact.json"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "exp9750",
            "--root",
            str(tmp_path),
            "--raw",
            str(tmp_path / "out"),
            "--model",
            str(tmp_path / "model.gguf"),
            "--output",
            str(output),
        ],
    )
    with pytest.raises(SystemExit) as result:
        runpy.run_path(str(c.ROOT / r.OWNED[2]), run_name="__main__")
    assert result.value.code == 0
    value = json.loads(output.read_text())
    assert value["cohort_authority_ready_score"] == int(ready)
    assert value["health_run"]["affects_gate"] is False
    assert len(value["health_run"]["observed_test_failures"]) == 2
    assert value["generated_tokens"] == 0 and value["question_count"] == 300
    checksum = value.pop("reproducibility_checksum")
    assert c.hash_value(value) == checksum
    assert r.main(["--verify-seal", work["seal_reference"]["path"]]) == 0
    with pytest.raises(SystemExit):
        r.main(["--date", "19990101"])
