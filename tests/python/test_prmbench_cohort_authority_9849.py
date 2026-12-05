"""REQ-PRMBENCH-9849-SOURCE/ELIGIBILITY/EXPOSURE/SEAL/PROTOCOL/GATES.

Only invented JSONL and byte-token fixtures are used; evaluator reads are forbidden.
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

from carnot.reporting import prmbench_cohort_authority_9849 as c
import experiment_9849_v832_prmbench_cohort_authority as r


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


def source_fixture(root: Path, monkeypatch: pytest.MonkeyPatch) -> tuple[Path, Path]:
    source, model = root / "source.jsonl", root / "model.gguf"
    rows = [
        dict(
            idx=f"case-{i}",
            question=f"Question {i}?",
            original_process=["Prior.", f"Correct {i}."],
            modified_process=["Prior.", f"Error {i}."],
            error_steps=[2],
            classification=c.CATEGORIES[i % 8],
        )
        for i in range(610)
    ]
    source.write_text("\n".join(json.dumps(row) for row in rows))
    model.write_bytes(b"tokenizer fixture")
    monkeypatch.setattr(c, "SOURCE_SHA256", c.g.reference(source)["sha256"])
    monkeypatch.setattr(c, "MODEL_SHA256", c.g.reference(model)["sha256"])
    return source, model


def build(root: Path, monkeypatch: pytest.MonkeyPatch) -> c.Json:
    source, model = source_fixture(root, monkeypatch)
    return c.build(root, root / "raw", source, model, Tokenizer)


def test_blind_balanced_build(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """REQ-PRMBENCH-9849-SEAL: authenticate roles before evaluator derivation."""
    original_open = Path.open

    def unopened(path: Path, mode: str = "r", *args: Any, **kwargs: Any) -> Any:
        assert path.name != "evaluator_labels.json" or mode == "xb"
        return original_open(path, mode, *args, **kwargs)

    monkeypatch.setattr(Path, "open", unopened)
    original_labels = c.evaluator_rows
    calls = []

    def guarded(seal: c.Json) -> list[c.Json]:
        rows = c.verify_seal(seal)["rows"]
        assert len(rows) == 600
        result = original_labels(seal)
        assert Counter(v["label"] for v in result) == {0: 300, 1: 300}
        calls.append("after seal")
        return result

    monkeypatch.setattr(c, "evaluator_rows", guarded)
    work = build(tmp_path, monkeypatch)
    rows = c.g.read_reference(work["public_roster_reference"])["rows"]
    assert len({v["question_sha256"] for v in rows}) == 600
    assert Counter(v["static_role"] for v in rows) == {
        "TRAIN300": 300,
        "CAL100": 100,
        "TEST200": 200,
    }
    assert all("label" not in row and "correct" not in row and "error" not in row for row in rows)
    for role in ["TRAIN300", "CAL100", "TEST200"]:
        counts = Counter(v["selection_order"] % 2 for v in rows if v["static_role"] == role)
        assert counts[0] == counts[1]
    for shard in "abc":
        shard_rows = c.g.read_reference(work[f"shard_{shard}_reference"])["rows"]
        assert len(shard_rows) == 200
        assert Counter(v["selection_order"] % 2 for v in shard_rows) == {0: 100, 1: 100}
    assert all(
        v["step"].startswith("Correct" if i % 2 == 0 else "Error") for i, v in enumerate(rows)
    )
    assert work["eligible_candidate_count"] == 610
    assert set(work["category_counts"]) == set(c.CATEGORIES)
    assert work["roles_sealed_before_label_access"] and work["evaluator_labels_unopened"]
    assert work["target_model"]["inference_weights_loaded"] is False
    assert c.verify_work(work, Tokenizer)
    assert calls == ["after seal", "after seal"]


def test_candidates(tmp_path: Path) -> None:
    """REQ-PRMBENCH-9849-ELIGIBILITY: reject malformed and divergent pairs."""
    base = dict(
        idx="a",
        question=" A question ",
        original_process=["prior", "correct"],
        modified_process=["prior", "error"],
        error_steps=[2],
        classification=c.CATEGORIES[0],
    )
    mutations = [
        dict(error_steps=[]),
        dict(error_steps=[0]),
        dict(error_steps=[True]),
        dict(error_steps=[9]),
        dict(error_steps=["2"]),
        dict(question=""),
        dict(original_process=["wrong", "correct"]),
        dict(modified_process=["prior", "correct"]),
        dict(classification="unknown"),
        dict(original_process=["prior", 3]),
        dict(original_process="bad"),
    ]
    rows = [
        base,
        dict(
            base,
            idx="zero",
            error_steps=[1],
            original_process=["correct"],
            modified_process=["error"],
        ),
        *[dict(base, **v) for v in mutations],
    ]
    source = tmp_path / "rows.jsonl"
    source.write_text("\n".join(json.dumps(v) for v in rows))
    candidates = c.source_candidates(source)
    assert len(candidates) == 2 and candidates[0]["prior_steps"] == "prior"
    assert candidates[1]["prior_steps"] == ""
    assert c.question_hash("  Ａ QUESTION\n") == c.question_hash("a question")


def test_tokens_and_eligibility() -> None:
    """REQ-PRMBENCH-9849-ELIGIBILITY: both arms pass before rank chooses one."""
    row = dict(
        source_row_id="x",
        question="Q?",
        question_sha256=c.question_hash("Q?"),
        prior_steps="before",
        correct="good",
        error="bad",
        step_index=1,
        category=c.CATEGORIES[0],
    )
    model = Tokenizer(model_path="fake", vocab_only=True, n_gpu_layers=0, verbose=False)
    measured = c.token_lengths(model, row, "good")
    assert (
        bytes(measured["tokens_cond"]) == b"Question: Q?\nPrior steps:\nbefore\nNext step: good\n"
    )
    assert bytes(measured["tokens_uncond"]) == b"Next step: good\n"
    assert (
        bytes(measured["tokens_cond"][measured["answer_start"] : measured["answer_end"]])
        == b" good"
    )
    assert (
        bytes(c.token_lengths(model, dict(row, prior_steps=""), "good")["tokens_cond"])
        == b"Question: Q?\nNext step: good\n"
    )
    empty = dict(id_overlap_ids=[], prose_overlap_ids=[])
    assert c.eligible([row], empty, model)[0]
    long = dict(row, error="x" * 513)
    assert not c.eligible([long], empty, model)[0]
    exact = dict(row, prior_steps="x" * (512 - measured["total_tokens_cond"] + len("before")))
    assert c.eligible([exact], empty, model)[0][0]["arms"][0]["total_tokens_cond"] == 512
    assert (
        c.eligible([dict(exact, prior_steps=exact["prior_steps"] + "x")], empty, model)[1]["tokens"]
        == 1
    )
    assert (
        c.eligible([row], dict(empty, id_overlap_ids=[row["question_sha256"]]), model)[1][
            "exposure"
        ]
        == 1
    )
    duplicates = [row, dict(row, source_row_id="y")]
    clean, rejected = c.eligible(duplicates, empty, model)
    assert len(clean) == 1 and rejected["duplicate"] == 1
    assert clean[0]["source_row_id"] == min(duplicates, key=c.candidate_rank)["source_row_id"]
    with pytest.raises(ValueError, match="600"):
        c.partition(clean)

    class Merged(Tokenizer):
        def tokenize(self, text: bytes, **kwargs: Any) -> list[int]:
            return [len(text)]

    assert (
        c.eligible(
            [row], empty, Merged(model_path="fake", vocab_only=True, n_gpu_layers=0, verbose=False)
        )[1]["tokens"]
        == 1
    )

    class Contextual(Tokenizer):
        def tokenize(self, text: bytes, **kwargs: Any) -> list[int]:
            tokens = list(text)
            if text.startswith(b"Question:") and text.endswith(b"\n"):
                tokens[-2] += 1
            return tokens

    with pytest.raises(ValueError, match="mismatch"):
        c.token_lengths(
            Contextual(model_path="fake", vocab_only=True, n_gpu_layers=0, verbose=False),
            row,
            "good",
        )
    with pytest.raises(ValueError, match="two"):
        c.token_lengths(model, row, "")


def test_bounded_exposure(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """REQ-PRMBENCH-9849-EXPOSURE: ignore numeric sidecars, match prose and IDs."""
    prose = " ".join(f"word{i}" for i in range(15))
    rows = [
        dict(
            source_row_id="x",
            question_sha256="qx",
            question=prose,
            prior_steps="",
            correct="fine",
            error="bad",
        ),
        dict(
            source_row_id="y",
            question_sha256="qy",
            question="other",
            prior_steps="",
            correct="fine",
            error="bad",
        ),
    ]
    put = c.g.write_json
    put(
        tmp_path / "results/raw/old_cohort_authority/public_roster.json",
        dict(body=[prose.upper()], tokens=[1, 2]),
    )
    put(
        tmp_path / "results/raw/old_cohort_authority/manifest.json",
        dict(dataset="PRMBench", source_row_id="y"),
    )
    put(tmp_path / "results/raw/another_cohort/roster.json", dict(item_id="prmbench/preview:x"))
    put(
        tmp_path / "results/raw/experiment_9849_cohort_authority/public_roster.json",
        dict(body=prose),
    )
    put(tmp_path / "results/raw/old_cohort_authority/features.json", dict(body=prose))
    put(tmp_path / "results/unrelated.json", dict(body=prose))
    (tmp_path / "results/experiment_124_cohort.json").write_text("x" * 5_000_001)
    inv = c.inventory(tmp_path, rows)
    assert inv["files_checked"] == 3
    assert inv["id_overlap_ids"] == ["qx", "qy"] and inv["prose_overlap_ids"] == ["qx"]
    ticks = iter([0.0, 61.0, 61.0, 61.0, 61.0])
    monkeypatch.setattr(c.time, "monotonic", lambda: next(ticks, 61.0))
    assert c.inventory(tmp_path, rows)["files_checked"] == 3


def test_protocol() -> None:
    """REQ-PRMBENCH-9849-PROTOCOL: both future protocols are explicit."""
    p = c.protocol()
    assert p["bootstrap"]["draws"] == 10000 and p["bootstrap"]["seed"] == 9849
    assert p["bootstrap"]["sample_size"] == 200
    assert len(p["localized_contrastive_energy"]) == 16
    pure = p["zero_leakage_pure_cal100"]
    assert pure["temperature"]["folds"] == 5 and pure["temperature"]["role"] == "TRAIN300 only"
    assert pure["calibration_role"] == "CAL100 only"
    assert "2609.37493" in pure["fst_cp"]["citation"]
    assert "stop" in pure["fst_cp"]["rule"]
    assert p["tail_crc_diagnostics"]["certificate_claimed"] is False
    assert p["selective_certification"]["calibration_role"] == "CAL100 only"


def test_replay_tampering(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """REQ-PRMBENCH-9849-SEAL/GATES: authenticated replay rejects altered authority."""
    source, model = source_fixture(tmp_path, monkeypatch)
    pin = c.SOURCE_SHA256
    monkeypatch.setattr(c, "SOURCE_SHA256", "wrong")
    with pytest.raises(ValueError, match="authentication"):
        c.build(tmp_path, tmp_path / "raw", source, model, Tokenizer)
    monkeypatch.setattr(c, "SOURCE_SHA256", pin)
    work = c.build(tmp_path, tmp_path / "raw", source, model, Tokenizer)
    for key, value in [
        ("max_total_tokens", 999),
        ("label_access_monotonic_ns", 0),
        ("public_roster_reference", {}),
        ("eligible_candidate_count", 1),
        ("source_reference", dict(work["source_reference"], sha256="wrong")),
        ("evaluator_labels_reference", dict(work["evaluator_labels_reference"], sha256="wrong")),
    ]:
        with pytest.raises(ValueError):
            c.verify_work(dict(work, **{key: value}), Tokenizer)
    vault = Path(work["evaluator_labels_reference"]["path"])
    vault.chmod(0o600)
    with pytest.raises(ValueError, match="evaluator"):
        c.verify_work(work, Tokenizer)
    vault.chmod(0o400)
    c.g.write_json(
        tmp_path / "results/raw/new_cohort/roster.json", dict(body="new exposure inventory")
    )
    with pytest.raises(ValueError, match="inventory"):
        c.verify_work(work, Tokenizer)
    seal = c.g.read_reference(work["seal_reference"])
    rows = c.g.read_reference(seal["public_roster_reference"])["rows"]
    for kind in ["size", "role", "tokens", "question", "shard", "protocol"]:
        bad = copy.deepcopy(seal)
        altered = copy.deepcopy(rows)
        if kind == "size":
            altered.pop()
        elif kind == "role":
            altered[0]["static_role"] = "TEST200"
        elif kind == "tokens":
            altered[0]["answer_end"] = 999
        elif kind == "question":
            altered[1]["question_sha256"] = altered[0]["question_sha256"]
        elif kind == "shard":
            bad["shard_a_reference"] = c.g.write_json(tmp_path / "bad-shard.json", dict(rows=[]))
        else:
            bad["protocol_reference"] = c.g.write_json(tmp_path / "bad-protocol.json", {})
        bad["public_roster_reference"] = c.g.write_json(
            tmp_path / f"{kind}-roster.json", dict(rows=altered)
        )
        ref = c.g.write_json(tmp_path / f"{kind}-seal.json", bad)
        with pytest.raises(ValueError):
            c.verify_seal(ref)


def test_importer_ast(tmp_path: Path) -> None:
    """REQ-PRMBENCH-9849-GATES: recognize actual imports, never filename mentions."""
    base = tmp_path / "tests"
    base.mkdir()
    stem = Path(r.OWNED[0]).stem
    for name, text in {
        "test_static.py": f"from carnot.reporting import {stem}",
        "test_dynamic.py": f'__import__("carnot.reporting.{stem}")',
        "test_importlib.py": f'importlib.import_module("carnot.reporting.{stem}")',
        "test_attribute.py": f"import carnot.reporting.{stem}",
        "test_mention.py": f'x = "{stem}.py"',
        "test_invalid.py": f"import {stem}\ninvalid syntax!",
        "skip.txt": stem,
        "test_unrelated.py": "import json",
    }.items():
        (base / name).write_text(text)
    assert r.importers(tmp_path) == [
        "tests/test_attribute.py",
        "tests/test_dynamic.py",
        "tests/test_importlib.py",
        "tests/test_invalid.py",
        "tests/test_static.py",
    ]


def receipt(name: str, passed: bool = True) -> c.Json:
    return dict(
        name=name, passed=passed, returncode=0 if passed else 1, timed_out=False, wall_time_s=0.0
    )


def test_qualify(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """REQ-PRMBENCH-9849-GATES: importer tests join owned checks and coverage."""
    monkeypatch.setattr(r, "importers", lambda root: ["tests/test_existing.py"])
    commands = []

    def command(name: str, argv: list[str], raw: Path, timeout: float) -> c.Json:
        commands.append(argv)
        return receipt(name)

    monkeypatch.setattr(r, "command", command)
    monkeypatch.setattr(r, "owned_coverage", lambda raw: dict(percent_covered=100.0, excluded=0))
    checks, _ = r.qualify(tmp_path)
    assert all(v["passed"] for v in checks)
    assert "tests/test_existing.py" in commands[0]
    monkeypatch.setattr(r, "owned_coverage", lambda raw: dict(percent_covered=99.0, excluded=0))
    assert not r.qualify(tmp_path)[0][-1]["passed"]


def test_owned_coverage(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """REQ-PRMBENCH-9849-GATES: measure real statements, missing and exclusions."""

    class Coverage:
        def __init__(self, **kwargs: Any) -> None:
            pass

        def load(self) -> None:
            pass

        def analysis2(self, path: str) -> tuple[Any, ...]:
            return path, [1, 2], [], [2], ""

    (tmp_path / "coverage").write_bytes(b"coverage fixture")
    monkeypatch.setattr(r.coverage, "Coverage", Coverage)
    assert r.owned_coverage(tmp_path)["percent_covered"] == 50.0


def test_health(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """REQ-PRMBENCH-9849-GATES: failures and timeouts stay outside readiness."""

    def command(name: str, argv: list[str], raw: Path, timeout: float) -> c.Json:
        raw.mkdir(parents=True, exist_ok=True)
        log = raw / f"{name}.log"
        log.write_text("FAILED tests/old.py::test_old - historical issue\n")
        return dict(receipt(name, False), timed_out=name == "health", stdout=c.g.reference(log))

    monkeypatch.setattr(r, "command", command)
    health = r.health_run(tmp_path)
    assert health["failed"] == ["older_cohorts"] and health["timeouts"] == ["health"]
    assert not health["affects_gate"] and health["observed_test_failures"]


def test_cli(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """REQ-PRMBENCH-9849-GATES: exercise positive, disqualified and replay CLI paths."""
    work = build(tmp_path, monkeypatch)
    monkeypatch.setattr(
        r.c, "authenticate_contract", lambda root: dict(path="fixture", sha256="fixture")
    )
    monkeypatch.setattr(r.c, "build", lambda *args: work)
    monkeypatch.setattr(
        r,
        "qualify",
        lambda raw: (
            [receipt(n) for n in r.BASE_REQUIRED],
            dict(percent_covered=100.0, excluded=0),
        ),
    )
    monkeypatch.setattr(r, "command", lambda name, *args: receipt(name))
    monkeypatch.setattr(r, "verifier_check", lambda value: receipt("verifier_check"))
    monkeypatch.setattr(
        r,
        "health_run",
        lambda raw: dict(
            ran=["fixture health"],
            failed=["old"],
            passed=[],
            timeouts=[],
            wall_time_s=0.0,
            affects_gate=False,
        ),
    )
    raw, output = tmp_path / "cli", tmp_path / "out.json"
    argv = ["--raw", str(raw), "--output", str(output)]
    assert r.main(argv) == 0
    artifact = json.loads(output.read_text())
    assert artifact["prmbench_cohort_authority_ready_score"] == 1
    assert artifact["verdict_class"] == "positive" and artifact["health_run"]["failed"] == ["old"]
    assert artifact["MODEL_SPECS"] == [] and artifact["generated_tokens"] == 0
    assert artifact["gate_policy"] == c.GATE_POLICY
    assert r.main(argv) == 0
    monkeypatch.setattr(r, "qualify", lambda raw: ([], {}))
    assert r.main(argv) == 1
    assert json.loads(output.read_text())["verdict_class"] == "disqualified"
    monkeypatch.setattr(r.c, "verify_work", lambda value: True)
    assert r.main(["--replay-work", str(raw / "work.json")]) == 0
    assert r.main(["--verify-seal", work["seal_reference"]["path"]]) == 0
    with pytest.raises(SystemExit):
        r.main(["--date", "bad"])
    monkeypatch.setattr(r, "main", lambda: 0)
    monkeypatch.setattr(sys, "argv", ["runner", "--replay-work", str(raw / "work.json")])
    with pytest.raises(SystemExit) as exit_info:
        runpy.run_path(str(r.ROOT / r.OWNED[1]), run_name="__main__")
    assert exit_info.value.code == 0


def test_eligibility_heartbeat(monkeypatch: pytest.MonkeyPatch) -> None:
    """REQ-PRMBENCH-9849-GATES: progress depends on elapsed work, never a timing gate."""
    row = dict(
        source_row_id="heartbeat",
        question="Q",
        prior_steps="",
        question_sha256="heartbeat",
        correct="yes",
        error="no",
    )
    ticks = iter([0.0, 61.0, 61.0])
    monkeypatch.setattr(c.time, "monotonic", lambda: next(ticks, 61.0))
    model = Tokenizer(model_path="fake", vocab_only=True, n_gpu_layers=0, verbose=False)
    assert len(c.eligible([row], dict(id_overlap_ids=[], prose_overlap_ids=[]), model)[0]) == 1


def test_outside_checkout_entrypoint(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """REQ-PRMBENCH-9849-GATES: runpy must resolve sibling audit helpers outside checkout."""
    import subprocess

    work = build(tmp_path, monkeypatch)
    script = str(r.ROOT / r.OWNED[1])
    code = f'import runpy; runpy.run_path({script!r}, run_name="__main__")'
    replay = subprocess.run(
        [sys.executable, "-c", code, "--verify-seal", work["seal_reference"]["path"]],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert replay.returncode == 0, replay.stderr


def test_v832_protocol_and_contract(tmp_path: Path) -> None:
    """REQ-PRMBENCH-9849-PROTOCOL/SOURCE: freeze quantiles without CAL selection."""
    p = c.protocol()
    pure = p["zero_leakage_pure_cal100"]
    fst = pure["fst_cp"]
    assert fst["quantiles"] == [
        0.10,
        0.15,
        0.20,
        0.25,
        0.30,
        0.35,
        0.40,
        0.45,
        0.50,
        0.60,
        0.70,
        0.80,
        0.90,
    ]
    assert fst["sequence_source"] == "TRAIN300 OOF scores only"
    assert fst["cal100_access_for_sequence"] is False
    assert fst["nonempty_cal_support_guaranteed"] is False
    assert pure["e_closure_recertification"]["certificate_claimed"] is False
    assert len(p["cross_dataset_transfer"]["sources"]) == 4
    assert "2602.01034" in p["stepwise_marginal_information_gain"]["citation"]
    path = tmp_path / "results/experiment_9848_v832_contract.json"
    c.g.write_json(path, dict(contract_ready_score=1, gate_policy=c.GATE_POLICY))
    assert c.authenticate_contract(tmp_path) == c.g.reference(path)
    c.g.write_json(path, dict(contract_ready_score=0), immutable=False)
    with pytest.raises(ValueError, match="contract"):
        c.authenticate_contract(tmp_path)


def test_prior_diagnostic_is_exposure(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """SCENARIO-PRMBENCH-9849-3: public diagnostic rosters cannot be relabelled fresh."""
    source, model = source_fixture(tmp_path, monkeypatch)
    clean, _ = c.eligible(
        c.source_candidates(source),
        dict(id_overlap_ids=[], prose_overlap_ids=[]),
        Tokenizer(model_path="fake", vocab_only=True, n_gpu_layers=0, verbose=False),
    )
    prior = c.partition(clean)
    c.g.write_json(tmp_path / c.DIAGNOSTIC_ROSTER, dict(rows=prior))
    work = c.build(tmp_path, tmp_path / "raw", source, model, Tokenizer)
    assert work["admission_complete"] is False
    assert work["eligible_candidate_count"] == 10
    assert not (tmp_path / "raw/evaluator_labels.json").exists()
    assert work["evaluator_labels_reference"] is None
    assert work["diagnostic_exp9843_roster_comparison"]["prior_question_count"] == 600
    assert work["source_id_overlap_count"] == 0  # no exposed item is selected
    assert work["exposure_rejected_question_count"] == 600
    assert c.verify_work(work, Tokenizer)
    bad = dict(work, eligible_candidate_count=11)
    with pytest.raises(ValueError, match="replayed"):
        c.verify_work(bad, Tokenizer)


def test_diagnostic_comparison(tmp_path: Path) -> None:
    """REQ-PRMBENCH-9849-EXPOSURE: report roster parity without reading old verdicts."""
    rows = [dict(question_sha256="q1", source_row_id="s1")]
    assert c.diagnostic_comparison(tmp_path, rows)["available"] is False
    c.g.write_json(tmp_path / c.DIAGNOSTIC_ROSTER, dict(rows=rows))
    parity = c.diagnostic_comparison(tmp_path, rows)
    assert parity["question_overlap_count"] == 1 and parity["exact_roster_parity"] is True


def test_cli_cold_replay_failure(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """REQ-PRMBENCH-9849-GATES: failed replay cannot publish a positive authority."""
    work = build(tmp_path, monkeypatch)
    monkeypatch.setattr(r.c, "build", lambda *args: work)
    monkeypatch.setattr(
        r.c, "authenticate_contract", lambda root: dict(path="fixture", sha256="fixture")
    )
    monkeypatch.setattr(r, "qualify", lambda raw: ([receipt(n) for n in r.BASE_REQUIRED], {}))
    monkeypatch.setattr(r, "command", lambda name, *args: dict(receipt(name, False), returncode=1))
    with pytest.raises(AssertionError, match="cold replay"):
        r.main(["--raw", str(tmp_path / "cli"), "--output", str(tmp_path / "out.json")])
    assert not (tmp_path / "out.json").exists()
