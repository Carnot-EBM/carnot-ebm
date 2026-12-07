"""REQ-MMLUPRO-9940-1 through REQ-MMLUPRO-9940-6: cohort and publication controls."""

from __future__ import annotations

from copy import deepcopy
import importlib.util
import json
from pathlib import Path
import runpy
import sys
from typing import Any

import pytest

from carnot.reporting import mmlupro_cohort_authority_9940 as c

ROOT = Path(__file__).resolve().parents[2]
SCRIPT = ROOT / "scripts/experiments/experiment_9940_v839_mmlupro_cohort_authority.py"
spec = importlib.util.spec_from_file_location("runner9940", SCRIPT)
assert spec and spec.loader
runner = importlib.util.module_from_spec(spec)
spec.loader.exec_module(runner)


class Tokenizer:
    """Byte tokens expose literal template and answer boundary mistakes."""

    def __init__(self, **kw: Any) -> None:
        assert kw == dict(
            model_path=kw["model_path"], vocab_only=True, n_gpu_layers=0, verbose=False
        )
        self.closed = False

    def tokenize(self, text: bytes, **kw: Any) -> list[int]:
        assert kw == dict(add_bos=False, special=False)
        return list(text)

    def close(self) -> None:
        self.closed = True


def source_row(i: int, domain: str = "law") -> dict[str, Any]:
    return dict(
        question_id=i,
        question=f"Which expert answer describes question {i:06d}?",
        options=[
            "Correct expert answer",
            "Wrongxx expert answer",
            "A much longer incorrect option",
        ],
        answer_index=0,
        answer="A",
        category=domain,
        src="expert_fixture",
    )


@pytest.fixture
def authority(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Any:
    """REQ-MMLUPRO-9940-1: real parquet fixture pins stay separate from production."""
    import pyarrow as pa
    import pyarrow.parquet as pq

    source = tmp_path / "source.parquet"
    rows = [source_row(j * 1000 + i, d) for j, d in enumerate(c.DOMAINS) for i in range(150)]
    pq.write_table(pa.Table.from_pylist(rows), source)
    model = tmp_path / "metadata.gguf"
    model.write_bytes(b"fixture tokenizer metadata")
    contract = c.g.write_json(
        tmp_path / "contract.json", dict(experiment_id=9939, contract_ready_score=1)
    )
    monkeypatch.setattr(c, "SOURCE_SHA256", c.g.reference(source)["sha256"])
    monkeypatch.setattr(c, "MODEL_SHA256", c.g.reference(model)["sha256"])
    monkeypatch.setattr(c, "CONTRACT", Path(contract["path"]))
    monkeypatch.setattr(c, "CONTRACT_SHA256", contract["sha256"])
    for e in c.PRIOR:
        c.g.write_json(
            tmp_path / f"results/raw/experiment_{e}_fixture/public_roster.json",
            dict(rows=[dict(text="Old public expert prose", tokens=[1, 2])]),
        )
    for i in range(4):
        c.g.write_json(
            tmp_path / f"results/raw/experiment_9888_fixture/copy{i}/public_roster.json",
            dict(rows=[dict(text="Older retained public prose")]),
        )
    return tmp_path, source, model


def test_exact_artifact_identity_before_publication() -> None:
    """REQ-MMLUPRO-9940-6: identity is explicitly tested before canonical publication."""
    artifact = dict(
        milestone="2026.12.839", task_id="exp9940-mmlupro-cohort-authority", experiment_id=9940
    )
    runner.assert_identity(artifact)
    assert artifact["milestone"] == "2026.12.839"
    assert artifact["task_id"] == "exp9940-mmlupro-cohort-authority"
    assert type(artifact["experiment_id"]) is int and artifact["experiment_id"] == 9940
    for key, value in (("milestone", "old"), ("task_id", "old"), ("experiment_id", 9940.0)):
        with pytest.raises(AssertionError):
            runner.assert_identity(artifact | {key: value})


def test_projection_exact_distractor() -> None:
    """REQ-MMLUPRO-9940-1, REQ-MMLUPRO-9940-2: exact closest length precedes token checks."""
    r = source_row(1)
    p = c.project(
        [
            r,
            r,
            dict(r, question_id=2, category="math"),
            dict(r, question_id=3, options=["gold", "tiny"]),
            dict(
                r,
                question_id=4,
                options=["Correct expert answer", "Far longer than any allowed bound"],
                answer_index=0,
            ),
        ]
    )
    assert len(p) == 1 and p[0]["_distractor_index"] == 1
    assert len(c.project([r, dict(r, question_id=9, question=r["question"].upper())])) == 1
    assert not c.project([dict(r, options=["gold", "tiny"])])
    assert p[0]["_answers"] == r["options"][:2]
    tie = dict(
        r, options=["Correct expert answer", "Wrongxx expert answer", "Another expert answer"]
    )
    assert c.project([tie])[0]["_distractor_index"] == 1
    assert not c.project(
        [
            dict(r, category=d)
            for d in ("math", "computer science", "physics", "chemistry", "engineering", "other")
        ]
    )


def test_authentication(authority: Any, monkeypatch: pytest.MonkeyPatch) -> None:
    """REQ-MMLUPRO-9940-1: pins fail before parsing or tokenization."""
    root, source, model = authority
    for field in ("SOURCE_SHA256", "MODEL_SHA256", "CONTRACT_SHA256"):
        with monkeypatch.context() as m:
            m.setattr(c, field, "bad")
            with pytest.raises(ValueError, match="authentication"):
                c.admission(root, source, model, Tokenizer)
    ref = c.g.write_json(
        root / "bad-contract.json", dict(experiment_id=9939, contract_ready_score=0)
    )
    monkeypatch.setattr(c, "CONTRACT", Path(ref["path"]))
    monkeypatch.setattr(c, "CONTRACT_SHA256", ref["sha256"])
    with pytest.raises(ValueError, match="contract"):
        c.admission(root, source, model, Tokenizer)


def test_balanced_selection_and_tokens(authority: Any) -> None:
    """REQ-MMLUPRO-9940-2, REQ-MMLUPRO-9940-4: every role/domain balances unique questions."""
    root, source, model = authority
    clean, inv, excluded = c.admission(root, source, model, Tokenizer)
    selected, balance, lengths = c.partition(clean)
    assert len(selected) == len({r["question_id"] for r in selected}) == 900
    assert c.partition(list(reversed(clean))) == (selected, balance, lengths)
    for role, per_class in c.QUOTAS.items():
        for domain, n in zip(c.DOMAINS, per_class, strict=True):
            assert balance[role][domain] == {"0": n, "1": n}
            for y in (0, 1):
                assert (
                    sum(
                        r["role"] == role and r["domain"] == domain and r["_label"] == y
                        for r in selected
                    )
                    == n
                )
    assert all(0.45 <= lengths[k] <= 0.55 for k in ("answer_len_auroc", "question_len_auroc"))
    assert selected == [
        r
        for role in c.QUOTAS
        for r in sorted(
            (r for r in selected if r["role"] == role), key=lambda r: c.rank(r, "public")
        )
    ]
    public = c.public_rows(selected)
    c.validate_public(public)
    assert all(set(r) == c.PUBLIC_FIELDS for r in public)
    assert inv["files_checked"] == 18 and not any(excluded.values())
    with pytest.raises(ValueError, match="insufficient"):
        c.partition(clean[:1])
    assert c.auc([0, 1], [2, 2]) == 0.5


def test_exposure_copies(authority: Any) -> None:
    """REQ-MMLUPRO-9940-3: all prior copies participate; no authority can be missing."""
    root, _, _ = authority
    r = dict(source_row(1), question=" ".join(f"word{i}" for i in range(15)))
    candidates = c.project([r])
    c.g.write_json(
        root / "results/raw/experiment_9747_copy/public_roster.json",
        dict(rows=[dict(prose=r["question"].upper())]),
    )
    inv = c.inventory(root, candidates)
    assert inv["overlap_question_ids"] == [1] and inv["files_checked"] == 19
    next(root.glob("results/raw/experiment_9738_*/public_roster.json")).unlink()
    with pytest.raises(ValueError, match="missing prior"):
        c.inventory(root, candidates)


def test_token_rejections() -> None:
    """REQ-MMLUPRO-9940-2: token overflow, short answer and changed slices fail closed."""
    model = Tokenizer(model_path="fixture", vocab_only=True, n_gpu_layers=0, verbose=False)
    row = c.project([source_row(1)])[0]
    for question, answer in (("q" * 501, "answer long enough"), ("q", "tiny")):
        with pytest.raises(ValueError, match="token"):
            c.measure(model, dict(row, question=question), answer)

    class Mismatch(Tokenizer):
        def tokenize(self, text: bytes, **kw: Any) -> list[int]:
            tokens = super().tokenize(text, **kw)
            if text.startswith(b"Domain:") and b"Correct" in text:
                tokens[-1] += 1
            return tokens

    with pytest.raises(ValueError, match="slice"):
        c.measure(
            Mismatch(model_path="fixture", vocab_only=True, n_gpu_layers=0, verbose=False),
            row,
            row["_answers"][0],
        )


def test_admission_exclusions(authority: Any, monkeypatch: pytest.MonkeyPatch) -> None:
    """SCENARIO-MMLUPRO-9940-1: filtered questions never substitute another answer."""
    root, source, model = authority
    rows = c.project([source_row(i) for i in range(4)])
    rows[1]["_answers"][1] = "tiny"
    rows[2]["question"] = "q" * 501
    monkeypatch.setattr(c, "project", lambda *a: rows)
    monkeypatch.setattr(c, "inventory", lambda *a: dict(overlap_question_ids=[0]))
    tick = iter(range(0, 10000, 61))
    monkeypatch.setattr(c.time, "monotonic", lambda: float(next(tick)))
    clean, _, excluded = c.admission(root, source, model, Tokenizer)
    assert len(clean) == 1 and excluded == dict(exposure=1, tokens=2)


def test_build_replay_and_tamper(authority: Any, monkeypatch: pytest.MonkeyPatch) -> None:
    """REQ-MMLUPRO-9940-5: replay reconstructs expected labels without opening vault."""
    root, source, model = authority
    work = c.build(root, root / "sealed", source, model, Tokenizer)
    original = Path.open

    def guarded(path: Path, *a: Any, **kw: Any) -> Any:
        assert path.name != "evaluator_labels.json", "vault opened"
        return original(path, *a, **kw)

    monkeypatch.setattr(Path, "open", guarded)
    assert c.verify_work(work, Tokenizer)
    assert work["item_count"] == work["unique_question_count"] == 900
    assert work["prior_exposure_overlap_count"] == 0
    assert work["roles_sealed_timestamp_ns"] < work["label_materialization_timestamp_ns"]
    for key, value in (
        ("unique_question_count", 899),
        ("target_model", {}),
        ("roles_sealed_timestamp_ns", 0),
        ("vault_metadata", {}),
    ):
        with pytest.raises(ValueError):
            c.verify_work(work | {key: value}, Tokenizer)
    vault = Path(work["evaluator_labels_reference"]["path"])
    vault.chmod(0o600)
    with pytest.raises(ValueError, match="vault"):
        c.verify_work(work, Tokenizer)
    vault.chmod(0o400)
    public = c.g.read_reference(work["public_roster_reference"])["rows"]
    for mutate in (
        lambda r: r[0].update(y=0),
        lambda r: r.pop(),
        lambda r: r[0].update(role="TEST300"),
        lambda r: r[0]["token_counts"].update(conditional=501),
        lambda r: r[0].update(unconditional_prompt="bad"),
    ):
        damaged = deepcopy(public)
        mutate(damaged)
        with pytest.raises(ValueError):
            c.validate_public(damaged)
    changed = deepcopy(work)
    changed["role_seal_reference"] = c.g.write_json(
        root / "bad-seal.json", dict(public_roster_sha256="bad")
    )
    with pytest.raises(ValueError):
        c.verify_work(changed, Tokenizer)


def test_shortcut_rejection(authority: Any, monkeypatch: pytest.MonkeyPatch) -> None:
    """REQ-MMLUPRO-9940-4: no retries based on shortcut AUROC."""
    root, source, model = authority
    clean, _, _ = c.admission(root, source, model, Tokenizer)
    monkeypatch.setattr(c, "auc", lambda *a: 0.56)
    with pytest.raises(ValueError, match="shortcut"):
        c.partition(clean)


def check(name: str, passed: bool = True) -> dict[str, Any]:
    return dict(
        name=name, passed=passed, timed_out=False, returncode=int(not passed), wall_time_s=0.01
    )


def test_owned_checks_health_and_coverage(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """REQ-MMLUPRO-9940-6: importers run, exclusions reject, and health remains separate."""
    log = tmp_path / "log"
    log.write_text("FAILED tests/python/old.py::test_old - observed\n")
    calls = []

    def command(name: str, argv: list[str], *a: Any) -> dict[str, Any]:
        calls.append((name, argv))
        return check(name) | dict(stdout=c.g.reference(log), stderr=c.g.reference(log))

    monkeypatch.setattr(runner, "command", command)
    monkeypatch.setattr(runner, "code_importers", lambda *a: ["tests/python/consumer.py"])
    monkeypatch.setattr(
        runner, "owned_coverage", lambda *a: dict(percent_covered=100.0, excluded=0)
    )
    checks, measured = runner.qualify(tmp_path)
    assert {r["name"] for r in checks} == set(runner.BASE_REQUIRED)
    assert "tests/python/consumer.py" in calls[0][1]
    assert measured["percent_covered"] == 100.0
    assert runner.health_run(tmp_path)["affects_gate"] is False
    monkeypatch.setattr(
        runner,
        "command",
        lambda name, *a: (
            check(name, False)
            | dict(timed_out=name == "health", stdout=c.g.reference(log), stderr=c.g.reference(log))
        ),
    )
    health = runner.health_run(tmp_path)
    assert health["failed"] == ["older_e2e"] and health["timeouts"] == ["health"]
    assert health["observed_test_failures"]


def test_owned_coverage(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """REQ-MMLUPRO-9940-6: both production files count with zero exclusions."""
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


def test_adversarial_parser(tmp_path: Path) -> None:
    """REQ-MMLUPRO-9940-6: negative clean severity passes; even advisory flags fail."""
    log = tmp_path / "verifier.json"
    for flags, severity, code, expected in (
        (0, -1, 0, True),
        (1, 0, 0, False),
        (0, 1, 0, False),
        (0, -1, 1, False),
    ):
        log.write_text(json.dumps(dict(flagged_count=flags, reports=[dict(max_severity=severity)])))
        observed = runner.verifier_check(
            check("adversarial") | dict(returncode=code, stdout=c.g.reference(log))
        )
        assert observed["passed"] is expected
    log.write_text("invalid")
    assert not runner.verifier_check(check("adversarial") | dict(stdout=c.g.reference(log)))[
        "passed"
    ]


@pytest.mark.parametrize("failure", [None, "ruff", "absent"])
def test_main_and_entrypoint(
    authority: Any, monkeypatch: pytest.MonkeyPatch, failure: str | None
) -> None:
    """REQ-MMLUPRO-9940-6: owned failures or missing checks disqualify, health cannot."""
    root, source, model = authority
    work = c.build(root, root / "initial", source, model, Tokenizer)
    monkeypatch.setattr(c, "build", lambda *a: work)
    monkeypatch.setattr(
        runner,
        "qualify",
        lambda *a: (
            [
                check(n, n != failure)
                for n in runner.BASE_REQUIRED
                if not (failure == "absent" and n == "ruff")
            ],
            dict(percent_covered=100.0, excluded=0),
        ),
    )
    monkeypatch.setattr(runner, "command", lambda name, *a: check(name))
    monkeypatch.setattr(
        runner, "verifier_check", lambda v: v | dict(name="verifier_check", max_severity=-1)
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
    assert runner.main(["--raw", str(root / "run"), "--output", str(out)]) == int(
        failure is not None
    )
    artifact = json.loads(out.read_text())
    runner.assert_identity(artifact)
    assert artifact["mmlupro_cohort_authority_ready_score"] == int(failure is None)
    assert artifact["health_run"]["failed"] == ["old"]
    phases = sorted(artifact["phase_timings_s"].values(), key=lambda span: span["start_s"])
    assert all(a["end_s"] <= b["start_s"] for a, b in zip(phases, phases[1:]))
    assert artifact["inference_substrate"] == "no_model_load_v839_mmlupro_cohort"
    monkeypatch.setattr(c, "verify_work", lambda *a: True)
    replay = str(root / "run/work.json")
    assert runner.main(["--replay-work", replay]) == 0
    with pytest.raises(SystemExit):
        runner.main(["--date", "wrong"])
    monkeypatch.setattr(sys, "argv", [str(SCRIPT), "--replay-work", replay])
    with pytest.raises(SystemExit) as exc:
        runpy.run_path(str(SCRIPT), run_name="__main__")
    assert exc.value.code == 0


@pytest.mark.parametrize("stage", ["measurement", "verification", "publication"])
def test_safety_deadlines(authority: Any, monkeypatch: pytest.MonkeyPatch, stage: str) -> None:
    """REQ-MMLUPRO-9940-6: safety deadlines reserve verification and publication time."""
    root, source, model = authority
    work = c.build(root, root / "initial-deadline", source, model, Tokenizer)
    monkeypatch.setattr(runner.time, "monotonic", lambda: 0.0)

    def build(*a: Any) -> Any:
        if stage == "measurement":
            monkeypatch.setattr(runner.time, "monotonic", lambda: 3301.0)
        return work

    def qualify(*a: Any) -> Any:
        if stage == "verification":
            monkeypatch.setattr(runner.time, "monotonic", lambda: 4501.0)
        return [check(n) for n in runner.BASE_REQUIRED], dict(percent_covered=100.0, excluded=0)

    def health(*a: Any) -> Any:
        if stage == "publication":
            monkeypatch.setattr(runner.time, "monotonic", lambda: 4801.0)
        return dict(affects_gate=False)

    monkeypatch.setattr(c, "build", build)
    monkeypatch.setattr(runner, "qualify", qualify)
    monkeypatch.setattr(runner, "command", lambda name, *a: check(name))
    monkeypatch.setattr(runner, "verifier_check", lambda v: v | dict(name="verifier_check"))
    monkeypatch.setattr(runner, "health_run", health)
    out = root / "absent.json"
    with pytest.raises(RuntimeError, match="deadline"):
        runner.main(["--raw", str(root / "run-deadline"), "--output", str(out)])
    assert not out.exists()


def test_repeated_question_text_rejected(authority: Any) -> None:
    """REQ-MMLUPRO-9940-4: a different source ID cannot disguise a reused question."""
    root, source, model = authority
    work = c.build(root, root / "text-independence", source, model, Tokenizer)
    assert work["unique_question_text_count"] == 900
    rows = c.g.read_reference(work["public_roster_reference"])["rows"]
    question = c.question_text(rows[0])
    rows[1]["conditional_prompt"] = (
        f"Domain: {rows[1]['domain']}\nQuestion:\n"
        + question
        + "\n"
        + rows[1]["unconditional_prompt"]
    )
    rows[1]["question_char_len"] = len(question)
    with pytest.raises(ValueError, match="repeated question"):
        c.validate_public(rows)
