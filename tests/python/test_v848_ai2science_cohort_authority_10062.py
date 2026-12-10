"""REQ-V848-AI2SCIENCE-COHORT-1 through REQ-V848-AI2SCIENCE-COHORT-6: sealed ARC authority."""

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

from carnot.reporting import ai2science_cohort_authority_10062 as c
from carnot.reporting.halueval_general_cohort_9763 import hash_value, reference, write_json
from carnot.reporting.truthfulqa_cohort_authority_10020 import measure

ROOT = Path(__file__).resolve().parents[2]
SCRIPT = ROOT / "scripts/experiments/experiment_10062_v848_ai2science_cohort_authority.py"
spec = importlib.util.spec_from_file_location("runner10062", SCRIPT)
assert spec and spec.loader
runner = importlib.util.module_from_spec(spec)
spec.loader.exec_module(runner)


def test_corrected_input_contract() -> None:
    """REQ-V848-AI2SCIENCE-COHORT-1: pin the approved source digests."""
    assert c.SOURCE_SHA256 == dict(
        train="sha256:e488c1587ffdcfc8443f916c53488a95cd471c5790e0746c6bfe4cecf20962cb",
        validation="sha256:395a5c88d1580d69855fbaee9450270578df1ad5af6259771cd0a42c20e99f05",
        test="sha256:62f03257e737aed263f55c6abf87c7bb0028a44a6bdd2a26eb1279eb42c1d1e9",
    )
    assert (
        c.MODEL_SHA256 == "sha256:7e78da5d7e3ae28d178121f58646953305f3e5bd3cb46f4a75584e8b6c6fe169"
    )
    assert c.protocol()["padding_budgets"] == [512]
    assert c.protocol()["expert_science_mcqa_k"] == 2


def test_changed_source_fails_before_parsing(
    authority: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    """SCENARIO-V848-AI2SCIENCE-COHORT-1: reject changed bytes before source access."""
    import pyarrow.parquet as pq

    root, sources, model = authority
    sources["train"].write_bytes(b"changed source bytes")

    def forbidden(*args: Any, **kw: Any) -> Any:
        pytest.fail("Authentication must precede parsing and tokenizer creation")

    monkeypatch.setattr(pq, "read_table", forbidden)
    with pytest.raises(c.InputAuthenticationError, match="authentication"):
        c.build(root, root / "rejected", sources, model, forbidden)
    assert not (root / "rejected").exists()


class Tokenizer:
    """Use bytes to expose exact token boundaries."""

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
        id=str(i),
        question=f"Science question {i:06d}?",
        answerKey="A",
        choices=dict(label=["A", "B", "C"], text=["true", "nope", "longer wrong"]),
    )


@pytest.fixture
def authority(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Any:
    import pyarrow as pa
    import pyarrow.parquet as pq

    sources = {}
    for split, indexes in (
        ("test", range(1000)),
        ("validation", range(1000, 1250)),
        ("train", range(1250, 2250)),
    ):
        path = tmp_path / (split + ".parquet")
        pq.write_table(pa.Table.from_pylist([source_row(i) for i in indexes]), path)
        sources[split] = path
    model = tmp_path / "tokenizer.gguf"
    model.write_bytes(b"fixture vocabulary")
    monkeypatch.setattr(c, "SOURCE_SHA256", {k: reference(v)["sha256"] for k, v in sources.items()})
    monkeypatch.setattr(c, "MODEL_SHA256", reference(model)["sha256"])
    for i in range(51):
        exp = c.PRIOR[i % len(c.PRIOR)]
        write_json(
            tmp_path / f"results/raw/experiment_{exp}_fixture/run{i}/public_roster.json",
            dict(rows=[dict(question="Prior prose", tokens_cond=[1, 2])]),
        )
    return tmp_path, sources, model


def assert_provenance(payload: dict[str, Any]) -> None:
    assert payload["milestone"] == "2026.12.848"
    assert payload["task_id"] == "exp10062-ai2science-cohort-authority"
    assert type(payload["experiment_id"]) is int and payload["experiment_id"] == 10062
    assert type(payload["random_seed"]) is int and payload["random_seed"] == 10062
    assert payload["reproducibility_checksum"] == hash_value(
        {k: v for k, v in payload.items() if k != "reproducibility_checksum"}
    )
    assert payload["reproducibility_checksum"].startswith("sha256:")
    assert len(payload["reproducibility_checksum"]) == 71
    assert payload["gate_policy"] == "current_milestone_only_v1"


def test_projection_pairing_and_tokens() -> None:
    """SCENARIO-V848-AI2SCIENCE-COHORT-1: validate choices and token boundaries."""
    meta = c.envelope({})
    assert_provenance(c.stamp(meta))
    runner.assert_identity(c.stamp(meta))
    for key in ("milestone", "task_id", "experiment_id", "random_seed", "reproducibility_checksum"):
        with pytest.raises(AssertionError):
            runner.assert_identity(c.stamp(meta) | {key: "wrong"})
    raw = source_row(0)
    invalid = [
        dict(raw, question=" "),
        dict(raw, choices=None),
        dict(raw, answerKey="Z"),
        dict(raw, choices=dict(label=["A"], text=["true"])),
        dict(raw, choices=dict(label=["A", "A"], text=["true", "wrong"])),
        dict(raw, choices=dict(label=["A", "B"], text=["true", "true"])),
        dict(raw, choices=dict(label=["A", "B"], text=["true", " "])),
        dict(raw, choices=dict(label=["A"], text=[])),
    ]
    projected = c.project([raw, *invalid], "test")
    assert len(projected) == 1
    tok = Tokenizer(model_path="fake", vocab_only=True, n_gpu_layers=0, verbose=False)
    paired = c.pair(tok, projected[0])
    assert paired["_variants"][1]["answer"] == "nope"
    tied = deepcopy(projected[0])
    tied["_wrong"] = [("Z", "zzzz"), ("B", "aaaa")]
    assert c.pair(tok, tied)["_variants"][1]["answer"] == "aaaa"
    measured = measure(tok, "Q", "A")
    exact = "Q" + "x" * (512 - measured["total_tokens_cond"])
    assert measure(tok, exact, "A")["total_tokens_cond"] == 512
    with pytest.raises(ValueError):
        measure(tok, exact, "AA")
    for mode in ("prefix", "empty", "tail"):

        class Bad(Tokenizer):
            def tokenize(self, text: bytes, **kw: Any) -> list[int]:
                tokens = super().tokenize(text, **kw)
                if text.endswith(b"response"):
                    if mode == "prefix":
                        tokens[0] = -1
                    elif mode == "empty":
                        return tokens[:-8]
                    elif text.startswith(b"Answer:"):
                        tokens[-1] = -1
                return tokens

        with pytest.raises(ValueError):
            measure(
                Bad(model_path="fake", vocab_only=True, n_gpu_layers=0, verbose=False),
                "Q",
                "response",
            )


def test_partition_ranges(authority: Any) -> None:
    """SCENARIO-V848-AI2SCIENCE-COHORT-3: ranges preserve balance and source purity."""
    root, sources, model = authority
    pool, _, _ = c.admission(root, sources, model, Tokenizer)
    selected = c.partition(pool)
    assert selected == c.partition(list(reversed(pool)))
    assert len(selected) == len({r["question_sha256"] for r in selected}) == 900
    for role, (split, count) in c.ROLE_SOURCES.items():
        rows = [r for r in selected if r["static_role"] == role]
        assert len(rows) == count
        assert {r["source_split"] for r in rows} == {split}
        assert sum(r["_label"] for r in rows) == count // 2
    for split, (lower, upper) in c.BOUNDS.items():
        other = [r for r in pool if r["source_split"] != split]
        base = [r for r in pool if r["source_split"] == split]
        for size in (lower, upper):
            expanded = [
                base[i % len(base)] | {"question_sha256": f"{split}-{i}"} for i in range(size)
            ]
            assert len(c.partition(other + expanded)) == 900
        for size in (lower - 1, upper + 1):
            expanded = [
                base[i % len(base)] | {"question_sha256": f"{split}-{i}"} for i in range(size)
            ]
            with pytest.raises(ValueError, match="range"):
                c.partition(other + expanded)
    for bad in (pool + [pool[0]], [pool[0] | {"source_split": "unknown"}, *pool[1:]]):
        with pytest.raises(ValueError):
            c.partition(bad)


def test_admission_and_exposure(authority: Any, monkeypatch: pytest.MonkeyPatch) -> None:
    """SCENARIO-V848-AI2SCIENCE-COHORT-2: reject reused prose and authenticate first."""
    root, sources, model = authority
    clean, inv, excluded = c.admission(root, sources, model, Tokenizer)
    assert len(clean) == 2250 and not any(excluded.values())
    assert inv["files_checked"] == 51
    for key, value in (("MODEL_SHA256", "bad"), ("SOURCE_SHA256", {})):
        with monkeypatch.context() as m:
            m.setattr(c, key, value)
            with pytest.raises(ValueError, match="authentication"):
                c.admission(root, sources, model, Tokenizer)
    phrase = " ".join(f"science{i}" for i in range(14))
    path = Path(inv["files"][0]["path"])
    write_json(path, dict(rows=[dict(nested=[dict(answer=phrase)])]), immutable=False)
    for field in ("question", "_faithful"):
        assert c.inventory(root, [clean[0] | {field: phrase}])["overlap_question_ids"] == [
            clean[0]["question_sha256"]
        ]
    wrong = clean[0] | {"_wrong": [("B", phrase)]}
    assert c.inventory(root, [wrong])["overlap_question_ids"] == [clean[0]["question_sha256"]]
    with monkeypatch.context() as m:
        m.setattr(
            c,
            "project",
            lambda rows, split: [
                clean[0],
                clean[0],
                clean[1] | {"question": "x" * 513},
                clean[2] | {"_faithful": phrase},
            ],
        )
        _, _, exclusions = c.admission(root, sources, model, Tokenizer)
        assert exclusions == dict(duplicate_question=9, tokens=1, shingle_overlap=1)
    path.unlink()
    with pytest.raises(ValueError, match="prior"):
        c.inventory(root, clean[:1])


def test_public_build_and_replay(authority: Any, monkeypatch: pytest.MonkeyPatch) -> None:
    """SCENARIO-V848-AI2SCIENCE-COHORT-4: replay rejects forged seals and opaque vault drift."""
    root, sources, model = authority
    work = c.build(root, root / "owned", sources, model, Tokenizer)
    assert_provenance(work)
    public = json.loads(Path(work["public_roster_reference"]["path"]).read_text())
    rows = public["rows"]
    vault_path = Path(work["evaluator_vault_reference"]["path"])
    assert work["evaluator_item_count"] == 300
    assert work["split_counts"] == dict(TRAIN360=360, CAL240=240, TEST300=300)
    assert work["shard_boundaries"] == dict(a=[0, 450], b=[450, 900])
    assert work["prior_exposure_overlap_count"] == 0
    assert work["max_token_length"] <= 512
    assert work["roles_sealed_timestamp_ns"] < work["label_materialization_timestamp_ns"]
    assert all(set(r) == c.PUBLIC_FIELDS for r in rows)
    original = Path.open

    def guarded(path: Path, *args: Any, **kw: Any) -> Any:
        if path == vault_path:
            assert args and args[0] == "rb"
        return original(path, *args, **kw)

    with monkeypatch.context() as m:
        m.setattr(Path, "open", guarded)
        assert c.verify_work(work, Tokenizer)
    for bad in (rows[:-1], [rows[0]] * 900):
        with pytest.raises(ValueError):
            c.validate_public(bad)
    for change in (
        dict(label=1),
        dict(static_role="bad"),
        dict(total_tokens_cond=9999),
        dict(source_split="test"),
        dict(shard="b"),
    ):
        altered = deepcopy(rows)
        altered[0].update(change)
        with pytest.raises(ValueError):
            c.validate_public(altered)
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
    shard_path = Path(work["shard_roster_references"]["a"]["path"])
    shard = json.loads(shard_path.read_text())
    altered = deepcopy(work)
    changed = deepcopy(shard)
    changed["rows"][0]["answer"] += "changed"
    altered["shard_roster_references"]["a"] = write_json(
        shard_path, c.stamp(changed), immutable=False
    )
    seal_path = Path(work["role_seal_reference"]["path"])
    seal = json.loads(seal_path.read_text())
    altered["role_seal_reference"] = write_json(
        seal_path,
        c.stamp(seal | {"shard_roster_references": altered["shard_roster_references"]}),
        immutable=False,
    )
    with pytest.raises(ValueError, match="shard"):
        c.verify_work(c.stamp(altered), Tokenizer)
    write_json(shard_path, shard, immutable=False)
    write_json(seal_path, seal, immutable=False)
    vault_path.chmod(0o600)
    with pytest.raises(ValueError, match="vault"):
        c.verify_work(work, Tokenizer)
    vault_path.write_bytes(b"altered opaque bytes")
    vault_path.chmod(0o400)
    with pytest.raises(ValueError, match="vault"):
        c.verify_work(
            c.stamp(work | {"evaluator_vault_reference": reference(vault_path)}), Tokenizer
        )


def test_long_loop_progress(
    authority: Any, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """REQ-V848-AI2SCIENCE-COHORT-5: emit loop heartbeats without timing gates."""
    root, sources, model = authority
    ticks = tick_count(0, 61)
    monkeypatch.setattr(c, "time", SimpleNamespace(monotonic=lambda: next(ticks)))
    assert len(c.admission(root, sources, model, Tokenizer)[0]) == 2250
    output = capsys.readouterr().out
    assert "exposure candidate indexing heartbeat" in output
    assert "tokenization checked=" in output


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
    """SCENARIO-V848-AI2SCIENCE-COHORT-5: clean/info pass; warning/critical fail closed."""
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


def test_gates_coverage_and_health(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """REQ-V848-AI2SCIENCE-COHORT-5: owned coverage and importing tests gate readiness."""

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
    """SCENARIO-V848-AI2SCIENCE-COHORT-5: publication identity, gate isolation and CLI entry."""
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
    assert artifact["ai2science_cohort_authority_ready_score"] == 1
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


def test_defining_imports_and_real_cold_replay(authority: Any, tmp_path: Path) -> None:
    """REQ-V848-AI2SCIENCE-COHORT-5: use direct imports and replay outside the checkout."""
    import ast
    import importlib
    import subprocess

    for relative in runner.OWNED:
        tree = ast.parse((ROOT / relative).read_text())
        for node in ast.walk(tree):
            if (
                isinstance(node, ast.ImportFrom)
                and node.module
                and node.module.startswith("carnot.")
            ):
                module = importlib.import_module(node.module)
                for alias in node.names:
                    value = getattr(module, alias.name)
                    if callable(value):
                        assert value.__module__ == node.module
    root, sources, model = authority
    work = c.build(root, root / "cold", sources, model, Tokenizer)
    work_path = tmp_path / "cold_work.json"
    work_path.write_text(json.dumps(work))
    code = (
        "import sys,runpy,json; "
        f"sys.path.insert(0, {str(ROOT / 'python')!r}); "
        f"ns=runpy.run_path({str(Path(__file__).resolve())!r}); "
        f"work=json.load(open({str(work_path)!r})); "
        "c=ns['c']; c.SOURCE_SHA256={k:v['sha256'] for k,v in work['source_references'].items()}; "
        "c.MODEL_SHA256=work['model_reference']['sha256']; "
        "assert c.verify_work(work,ns['Tokenizer'])"
    )
    c.progress("owned cold subprocess before")
    result = subprocess.run(
        [sys.executable, "-I", "-c", code], cwd="/tmp", capture_output=True, text=True, timeout=60
    )
    c.progress("owned cold subprocess after")
    assert result.returncode == 0, result.stdout + result.stderr
    assert "vault_unopened=true" in result.stdout


def test_upstream_hash_block_is_published(
    authority: Any, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """REQ-V848-AI2SCIENCE-COHORT-5: report upstream authentication blocks without sealing."""
    _, sources, _ = authority

    def blocked(*args: Any) -> Any:
        raise c.InputAuthenticationError("source/tokenizer authentication failed")

    monkeypatch.setattr(c, "build", blocked)
    monkeypatch.setattr(runner, "SOURCES", sources)
    monkeypatch.setattr(
        runner,
        "qualify",
        lambda raw: (
            [dict(name=n, passed=True) for n in runner.BASE_REQUIRED],
            dict(percent_covered=100.0),
        ),
    )
    monkeypatch.setattr(runner, "health_run", lambda raw: dict(ran=[], affects_gate=False))

    def fake_check(name: str, argv: list[str], raw: Path, seconds: float = 180) -> Any:
        path = tmp_path / (name + ".json")
        path.write_text(json.dumps(dict(reports=[dict(loaded=True, max_severity=-1, flags=[])])))
        return dict(name=name, passed=True, timed_out=False, exit_code=0, stdout_path=str(path))

    monkeypatch.setattr(runner, "check", fake_check)
    output = tmp_path / "blocked.json"
    assert runner.main(["--raw", str(tmp_path / "blocked"), "--output", str(output)]) == 1
    artifact = json.loads(output.read_text())
    assert_provenance(artifact)
    assert artifact["verdict_class"] == "blocked"
    assert artifact["ai2science_cohort_authority_ready_score"] == 0
    assert artifact["item_count"] == 0
    assert artifact["requested_item_count"] == 900
    assert artifact["public_roster_reference"] is None
    assert artifact["evaluator_vault_reference"] is None
    assert artifact["per_unit_rows"]
