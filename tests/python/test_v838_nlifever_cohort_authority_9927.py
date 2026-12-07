"""REQ-NLIFEVER-9927-1 through REQ-NLIFEVER-9927-8: source and seal controls."""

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

from carnot.reporting import nlifever_cohort_authority_9927 as c

ROOT = Path(__file__).resolve().parents[2]
SCRIPT = ROOT / "scripts/experiments/experiment_9927_v838_nlifever_cohort_authority.py"
spec = importlib.util.spec_from_file_location("runner9927", SCRIPT)
assert spec and spec.loader
runner = importlib.util.module_from_spec(spec)
spec.loader.exec_module(runner)


class Tokenizer:
    """Byte tokens make literal prompt errors visible without inference."""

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


def source_row(i: int) -> dict[str, Any]:
    return dict(
        cid=i,
        premise=f"unique claim number {i:06d} is recorded",
        hypothesis=(f"evidence{i:06d} " * (12 + (i % 6) // 2 * 3)).strip(),
        fever_gold_label="SUPPORTS" if i % 2 == 0 else "NOT ENOUGH INFO",
    )


@pytest.fixture
def authority(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Any:
    """REQ-NLIFEVER-9927-1: pin real fixture bytes, never production pins."""
    import pyarrow as pa

    sources = {s: tmp_path / f"{s}.arrow" for s in ("dev", "train")}
    for s, start in (("dev", 0), ("train", 10000)):
        tab = pa.Table.from_pylist([source_row(i) for i in range(start, start + 1800)])
        with pa.OSFile(str(sources[s]), "wb") as out, pa.ipc.new_stream(out, tab.schema) as writer:
            writer.write_table(tab)
    model = tmp_path / "metadata.gguf"
    model.write_bytes(b"test vocabulary")
    monkeypatch.setattr(
        c, "SOURCE_SHA256", {s: c.g.reference(p)["sha256"] for s, p in sources.items()}
    )
    monkeypatch.setattr(c, "MODEL_SHA256", c.g.reference(model)["sha256"])
    for e in c.PRIOR:
        c.g.write_json(
            tmp_path / f"results/raw/experiment_{e}_fixture/public_roster.json",
            dict(rows=[dict(context="old prose", tokens_cond=[1, 2, 3])]),
        )
    contract = c.g.write_json(
        tmp_path / "contract.json", dict(contract_ready_score=1, experiment_id=9926)
    )
    excluded = c.g.write_json(
        tmp_path / "excluded.json",
        dict(
            experiment_id=9843,
            verdict_class="disqualified",
            generated_tokens=0,
            target_model=dict(inference_invoked=False, inference_weights_loaded=False),
        ),
    )
    monkeypatch.setattr(c, "CONTRACT", Path(contract["path"]))
    monkeypatch.setattr(c, "CONTRACT_SHA256", contract["sha256"])
    monkeypatch.setattr(c, "EXCLUDED", Path(excluded["path"]))
    monkeypatch.setattr(c, "EXCLUDED_SHA256", excluded["sha256"])
    return tmp_path, sources, model


def test_authentication_and_projection(authority: Any, monkeypatch: pytest.MonkeyPatch) -> None:
    """REQ-NLIFEVER-9927-1, REQ-NLIFEVER-9927-2: authenticate before parsing."""
    root, sources, model = authority
    assert len(c.cached_rows(sources["dev"], "dev")) == 1800
    assert len(c.cached_rows(sources["train"], "train")) == 1800
    row = source_row(1)
    bad = [
        dict(row, fever_gold_label="REFUTES"),
        dict(row, premise="tiny"),
        dict(row, premise=None),
        dict(row, hypothesis="x"),
        dict(row, cid=None),
    ]
    projected = c.project([row, *bad], "dev")
    assert len(projected) == 1 and projected[0]["claim"] == row["premise"]
    assert projected[0]["evidence"] == row["hypothesis"]
    for field, value in (
        ("SOURCE_SHA256", {}),
        ("MODEL_SHA256", "bad"),
        ("CONTRACT_SHA256", "bad"),
        ("EXCLUDED_SHA256", "bad"),
    ):
        with monkeypatch.context() as m:
            m.setattr(c, field, value)
            with pytest.raises(ValueError, match="authentication"):
                c.admission(root, sources, model, Tokenizer)


def test_selection_and_literal_tokens(authority: Any) -> None:
    """REQ-NLIFEVER-9927-2, REQ-NLIFEVER-9927-4: roles balance every stratum."""
    root, sources, model = authority
    clean, inv, excluded = c.admission(root, sources, model, Tokenizer)
    selected, balance = c.partition(clean)
    assert len(selected) == len({r["cid"] for r in selected}) == 900
    assert c.partition(list(reversed(clean))) == (selected, balance)
    for role, n in (("TRAIN360", 60), ("CAL240", 40), ("TEST300", 50)):
        assert Counter(
            (r["_label"], r["evidence_length_tertile"])
            for r in selected
            if r["static_role"] == role
        ) == {(label, t): n for label in (0, 1) for t in c.TERTILES}
    assert 0.42 < balance["claim_len_auroc"] < 0.58
    assert 0.42 < balance["evidence_len_auroc"] < 0.58
    public = c.public_rows(selected)
    c.validate_public(public)
    assert "fever_gold_label" not in json.dumps(public) and "_label" not in json.dumps(public)
    assert (
        public[0]["conditional_prompt"]
        == "Evidence:\n" + public[0]["evidence"] + "\n\nClaim:\n" + public[0]["claim"]
    )
    assert not any(excluded.values()) and inv["files_checked"] == len(c.PRIOR)
    with pytest.raises(ValueError, match="strata"):
        c.partition(clean[:1])
    with pytest.raises(ValueError, match="token"):
        c.measure(c.g.load_tokenizer(model, Tokenizer), dict(claim="x" * 501, evidence="y" * 120))
    assert c.auc([0, 1], [1, 1]) == 0.5


def test_exposure_and_dev_boundary(authority: Any) -> None:
    """REQ-NLIFEVER-9927-3: retained copies count; all dev candidates block train."""
    root, sources, _ = authority
    dev = c.project([source_row(1)], "dev")
    train = c.project(
        [
            dict(source_row(3), hypothesis=dev[0]["evidence"]),
            dict(source_row(5), cid=1),
            dict(source_row(7), premise=dev[0]["claim"]),
        ],
        "train",
    )
    c.g.write_json(
        root / "results/raw/experiment_9747_copy/public_roster.json",
        dict(rows=[dict(answer=dev[0]["evidence"])]),
    )
    inv = c.inventory(root, dev + train, dev)
    assert dev[0]["item_id"] in inv["overlap_item_ids"]
    assert set(inv["cross_split_item_ids"]) == {r["item_id"] for r in train}
    assert inv["files_checked"] == len(c.PRIOR) + 1
    path = next(root.glob("results/raw/experiment_9738_*/public_roster.json"))
    path.unlink()
    with pytest.raises(ValueError, match="missing prior"):
        c.inventory(root, dev, dev)


def test_build_replay_and_mutations(authority: Any, monkeypatch: pytest.MonkeyPatch) -> None:
    """REQ-NLIFEVER-9927-5, REQ-NLIFEVER-9927-7: replay cannot open the vault."""
    root, sources, model = authority
    work = c.build(root, root / "sealed", sources, model, Tokenizer)
    original = Path.open

    def guarded(path: Path, *a: Any, **kw: Any) -> Any:
        assert path.name != "evaluator_labels.json", "vault was opened"
        return original(path, *a, **kw)

    monkeypatch.setattr(Path, "open", guarded)
    assert c.verify_work(work, Tokenizer)
    assert work["roles_sealed_before_label_access"] is True
    assert work["unique_cid_count"] == 900
    for key, value in (
        ("unique_cid_count", 899),
        ("target_model", {}),
        ("roles_sealed_timestamp_ns", 0),
        ("vault_metadata", {}),
    ):
        with pytest.raises(ValueError):
            c.verify_work(work | {key: value}, Tokenizer)
    for refkey in ("shard_A_reference", "protocol_reference", "role_seal_reference"):
        mutated = deepcopy(work)
        mutated[refkey] = c.g.write_json(root / (refkey + ".json"), dict(rows=[]))
        with pytest.raises((ValueError, KeyError)):
            c.verify_work(mutated, Tokenizer)
    public = c.g.read_reference(work["public_roster_reference"])["rows"]
    for mutate in (
        lambda r: r[0].update(label=0),
        lambda r: r.pop(),
        lambda r: r[0].update(static_role="TEST300"),
        lambda r: r[0].update(total_tokens_cond=501),
    ):
        rows = deepcopy(public)
        mutate(rows)
        with pytest.raises(ValueError):
            c.validate_public(rows)


def check(name: str, passed: bool = True) -> dict[str, Any]:
    return dict(
        name=name, passed=passed, timed_out=False, returncode=int(not passed), wall_time_s=0.01
    )


def test_exact_artifact_identity_before_publication() -> None:
    """REQ-NLIFEVER-9927-8: exact identity must be asserted by owned tests."""
    artifact = dict(
        milestone="2026.12.838", task_id="exp9927-nlifever-cohort-authority", experiment_id=9927
    )
    runner.assert_identity(artifact)
    assert artifact["milestone"] == "2026.12.838"
    assert artifact["task_id"] == "exp9927-nlifever-cohort-authority"
    assert type(artifact["experiment_id"]) is int and artifact["experiment_id"] == 9927
    for key, value in (("milestone", "old"), ("task_id", "old"), ("experiment_id", 9927.0)):
        with pytest.raises(AssertionError):
            runner.assert_identity(artifact | {key: value})


def test_protocol() -> None:
    """REQ-NLIFEVER-9927-6: exact arms and calibration settings are preregistered."""
    p = c.protocol()
    assert p["primary"] == "localized_contrastive_energy"
    assert p["comparator"] == "probability_length_rich"
    assert p["temporal_arms"] == ["temporal_bipartite_energy", "temporal_bipartite_prob_control"]
    assert p["pure_cal240"]["fst_cp"]["q_start"] == 0.15
    assert p["pure_cal240"]["fst_cp"]["n_min"] == 29
    assert p["pure_cal240"]["fst_cp"]["alpha"] == 0.10
    assert all(k in p for k in ("hg_crc", "ds_cp", "csa", "e_closure", "cross_regime_transfer"))


def test_runner_checks_and_health(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """REQ-NLIFEVER-9927-8: importer execution and health classification are explicit."""
    log = tmp_path / "log"
    log.write_text("FAILED tests/python/old.py::test_old - known\n")
    calls = []

    def command(name: str, argv: list[str], *a: Any) -> dict[str, Any]:
        calls.append((name, argv))
        return check(name) | dict(stdout=c.g.reference(log))

    monkeypatch.setattr(runner, "command", command)
    monkeypatch.setattr(runner, "code_importers", lambda *a: ["tests/python/consumer.py"])
    monkeypatch.setattr(
        runner, "owned_coverage", lambda *a: dict(percent_covered=100.0, excluded=0)
    )
    checks, measured = runner.qualify(tmp_path)
    assert set(r["name"] for r in checks) == set(runner.BASE_REQUIRED)
    assert "tests/python/consumer.py" in calls[0][1]
    assert measured["percent_covered"] == 100.0
    assert runner.health_run(tmp_path)["affects_gate"] is False
    monkeypatch.setattr(
        runner,
        "command",
        lambda name, *a: (
            check(name, False) | dict(timed_out=name == "health", stdout=c.g.reference(log))
        ),
    )
    health = runner.health_run(tmp_path)
    assert health["failed"] == ["older_cohorts"] and health["timeouts"] == ["health"]


def test_owned_coverage(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """REQ-NLIFEVER-9927-8: both owned files count, including entrypoints."""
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


@pytest.mark.parametrize("failed_gate", [False, True])
def test_main_and_entrypoint(
    authority: Any, monkeypatch: pytest.MonkeyPatch, failed_gate: bool
) -> None:
    """REQ-NLIFEVER-9927-8: failed health cannot change the owned verdict."""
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
    assert runner.main(["--raw", str(root / "run"), "--output", str(out)]) == int(failed_gate)
    artifact = json.loads(out.read_text())
    runner.assert_identity(artifact)
    assert artifact["nlifever_cohort_authority_ready_score"] == int(not failed_gate)
    assert artifact["health_run"]["failed"] == ["old"]
    phases = list(artifact["phase_timings_s"].values())
    phases.sort(key=lambda p: p["start_s"])
    assert all(a["end_s"] <= b["start_s"] for a, b in zip(phases, phases[1:]))
    monkeypatch.setattr(c, "verify_work", lambda *a: True)
    replay = str(root / "run/work.json")
    assert runner.main(["--replay-work", replay]) == 0
    with pytest.raises(SystemExit):
        runner.main(["--date", "wrong"])
    monkeypatch.setattr(sys, "argv", [str(SCRIPT), "--replay-work", replay])
    with pytest.raises(SystemExit) as exc:
        runpy.run_path(str(SCRIPT), run_name="__main__")
    assert exc.value.code == 0


def test_measurement_deadline(authority: Any, monkeypatch: pytest.MonkeyPatch) -> None:
    """REQ-NLIFEVER-9927-8: process safety reserves verification/publication time."""
    root, sources, model = authority
    work = c.build(root, root / "deadline-initial", sources, model, Tokenizer)
    monkeypatch.setattr(runner.time, "monotonic", lambda: 0.0)

    def delayed(*a: Any) -> Any:
        monkeypatch.setattr(runner.time, "monotonic", lambda: 3301.0)
        return work

    monkeypatch.setattr(c, "build", delayed)
    with pytest.raises(RuntimeError, match="deadline"):
        runner.main(["--raw", str(root / "deadline"), "--output", str(root / "absent.json")])
    assert not (root / "absent.json").exists()


def test_rejection_paths_and_tokenizer_cleanup(
    authority: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    """SCENARIO-NLIFEVER-9927-2: every admission rejection stays fail-closed."""
    root, sources, model = authority
    dev = c.project([source_row(i) for i in range(10)], "dev")
    train = c.project([source_row(i) for i in range(100, 104)], "train")
    duplicate = dict(dev[4], item_id="duplicate", cid=999)
    overflow = dict(dev[5], item_id="overflow", cid=998, claim="x" * 501)
    projected = dict(dev=dev + [duplicate, overflow], train=train)
    monkeypatch.setattr(c, "project", lambda rows, split: projected[split])
    monkeypatch.setattr(
        c,
        "inventory",
        lambda *a: dict(
            overlap_item_ids=[dev[0]["item_id"]], cross_split_item_ids=[train[0]["item_id"]]
        ),
    )
    tick = iter(range(0, 10000, 31))
    monkeypatch.setattr(c.time, "monotonic", lambda: float(next(tick)))
    clean, _, excluded = c.admission(root, sources, model, Tokenizer)
    assert all(excluded[k] >= 1 for k in ("exposure", "cross_split", "duplicate", "tokens"))
    assert clean

    class Mismatch(Tokenizer):
        def tokenize(self, text: bytes, **kw: Any) -> list[int]:
            result = super().tokenize(text, **kw)
            if text.startswith(b"Claim:") and text != b"Claim:\n":
                result[-1] += 1
            return result

    with pytest.raises(ValueError, match="mismatch"):
        c.measure(c.g.load_tokenizer(model, Mismatch), dev[1])
    contract = c.g.write_json(
        root / "bad-contract.json", dict(contract_ready_score=0, experiment_id=9926)
    )
    monkeypatch.setattr(c, "CONTRACT", Path(contract["path"]))
    monkeypatch.setattr(c, "CONTRACT_SHA256", contract["sha256"])
    with pytest.raises(ValueError, match="authentication"):
        c.admission(root, sources, model, Tokenizer)


def test_balance_and_replay_failure_branches(
    authority: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    """SCENARIO-NLIFEVER-9927-2, SCENARIO-NLIFEVER-9927-3: no shortcut resampling."""
    root, sources, model = authority
    clean, _, _ = c.admission(root, sources, model, Tokenizer)
    with pytest.raises(ValueError, match="strata"):
        c.partition([r for r in clean if r["_label"] == 0])
    with monkeypatch.context() as m:
        m.setattr(c, "auc", lambda *a: 0.6)
        with pytest.raises(ValueError, match="shortcut"):
            c.partition(clean)
    work = c.build(root, root / "replay-branches", sources, model, Tokenizer)
    original = c.g.read_reference

    def damaged(ref: dict[str, Any]) -> dict[str, Any]:
        if ref == work["shard_A_reference"]:
            return dict(rows=[])
        return original(ref)

    monkeypatch.setattr(c.g, "read_reference", damaged)
    with pytest.raises(ValueError, match="shard"):
        c.verify_work(work, Tokenizer)


def test_publication_safety_deadline(authority: Any, monkeypatch: pytest.MonkeyPatch) -> None:
    """REQ-NLIFEVER-9927-8: a health overrun cannot publish beyond the hard cap."""
    root, sources, model = authority
    work = c.build(root, root / "publication-initial", sources, model, Tokenizer)
    monkeypatch.setattr(c, "build", lambda *a: work)
    monkeypatch.setattr(
        runner,
        "qualify",
        lambda *a: (
            [check(n) for n in runner.BASE_REQUIRED],
            dict(percent_covered=100.0, excluded=0),
        ),
    )
    monkeypatch.setattr(runner, "command", lambda name, *a: check(name))
    monkeypatch.setattr(runner, "verifier_check", lambda v: v | dict(name="verifier_check"))
    monkeypatch.setattr(runner.time, "monotonic", lambda: 0.0)

    def health(*a: Any) -> Any:
        monkeypatch.setattr(runner.time, "monotonic", lambda: 4801.0)
        return dict(affects_gate=False)

    monkeypatch.setattr(runner, "health_run", health)
    with pytest.raises(RuntimeError, match="deadline"):
        runner.main(["--raw", str(root / "publication-run"), "--output", str(root / "absent.json")])
