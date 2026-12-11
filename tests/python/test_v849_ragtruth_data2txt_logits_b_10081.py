"""REQ-V849-RAG-SHARDB-1/2/3/4/5/6: sealed inputs, exact collection and owned gates."""

from copy import deepcopy
from datetime import UTC, datetime
import json
import os
from pathlib import Path
import runpy
import subprocess
import sys
import time
from types import SimpleNamespace

import numpy as np
import pytest

from carnot.reporting import ragtruth_data2txt_logits_b_10081 as d
from carnot.reporting.current_work_receipt import canonical_hash, sha256_file


@pytest.fixture
def fixture(tmp_path, monkeypatch):
    """Use split UTF-8 bytes and deterministic native calls without loading weights."""
    model = tmp_path / "model.gguf"
    model.write_bytes(b"weights")
    monkeypatch.setattr(d, "MODEL_HASH", sha256_file(model))
    rows = [
        dict(
            item_id=f"ragtruth:{i}",
            source_id=str(i),
            source_row_id=str(i),
            source_split="train",
            source_model="source",
            context_sha256="ctx",
            context="ctx",
            prompt="Context:\nctx",
            answer="é",
            tokens_cond=[9, 1, 2],
            tokens_uncond=[8, 1, 2],
            total_tokens_cond=3,
            total_tokens_uncond=3,
            answer_start=1,
            answer_start_uncond=1,
            answer_token_count=2,
            static_role="TRAIN240" if i < 240 else ("CAL180" if i < 420 else "TEST180"),
            selection_order=i,
            shard="abc"[i // 200],
        )
        for i in range(600)
    ]
    cfg = dict(
        pad_length=1024,
        reset_method="memory_clear",
        env_vars={"CUDA_VISIBLE_DEVICES": "1"},
        llama_kwargs=dict(
            model_path=str(model),
            n_ctx=2048,
            n_batch=512,
            n_ubatch=512,
            flash_attn=True,
            logits_all=True,
            n_gpu_layers=-1,
            seed=8199687,
        ),
    )
    d.write_json(tmp_path / "public.json", dict(rows=rows))
    d.write_json(tmp_path / "shard.json", dict(rows=rows[200:400]))
    authority = dict(
        ragtruth_data2txt_cohort_authority_ready_score=1,
        evaluator_vault_unopened=True,
        public_roster_reference=d.ref(tmp_path / "public.json"),
        shard_roster_references={"b": d.ref(tmp_path / "shard.json")},
    )
    d.write_json(tmp_path / "upstream.json", dict(pad_token_id=0, native_references=[d.ref(model)]))
    runtime = dict(
        zero_shift_chunked1024_runtime_ready_score=1,
        qualified_runtime_config=cfg,
        work_reference=d.ref(tmp_path / "upstream.json"),
    )
    pins = {}
    for name, value in zip(d.PINS, [authority, runtime], strict=True):
        d.write_json(tmp_path / name, value)
        pins[name] = sha256_file(tmp_path / name)
    monkeypatch.setattr(d, "PINS", pins)
    work = d.source(tmp_path)
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "1")
    calls, models = [], []

    class Model:
        metadata = {"general.architecture": "qwen35"}
        _ctx = SimpleNamespace(ctx=1)

        def __init__(self, **kwargs):
            self.closed = False
            self.scores = np.tile(np.arange(12, dtype=np.float32), (1024, 1))
            models.append(self)

        def reset(self):
            calls.append("reset")

        def eval(self, tokens):
            assert len(tokens) == 1024
            calls.append("eval")

        def n_vocab(self):
            return 12

        def token_eos(self):
            return 0

        def close(self):
            self.closed = True

        def tokenize(self, text, **kwargs):
            if text in (b"Context:\nctx\n\nAnswer:\n", b"Answer:\n"):
                return [9] if text.startswith(b"Context") else [8]
            return ([9] if text.startswith(b"Context") else [8]) + [1, 2]

        def detokenize(self, ids):
            return {1: b"\xc3", 2: b"\xa9"}[ids[0]]

    class Lease:
        def __init__(self):
            self.document = {"phase": "loading"}

        @classmethod
        def acquire(cls, **kwargs):
            return cls()

        def transition(self, phase, **kwargs):
            self.document["phase"] = phase

        def heartbeat(self):
            pass

        def release(self):
            return {"released": True}

        def close(self):
            pass

    native = SimpleNamespace(
        Llama=Model,
        llama_supports_gpu_offload=lambda: True,
        llama_get_memory=lambda ctx: ctx,
        llama_memory_clear=lambda *args: calls.append("clear"),
    )
    monkeypatch.setitem(sys.modules, "llama_cpp", native)
    monkeypatch.setattr(d, "GpuLease", Lease)
    monkeypatch.setattr(
        d, "gpu_sample", lambda _: dict(status="measured", index=1, uuid="gpu1", used_mb=4)
    )
    return work, native, calls, models


def checks():
    return [dict(name=n, passed=True) for n in d.REQUIRED]


def clock():
    return dict(start=time.monotonic(), utc=datetime.now(UTC).isoformat(), phases={})


def test_source_and_boundaries(fixture, tmp_path, monkeypatch):
    """SCENARIO-V849-RAG-SHARDB-1: public inputs and exact C2 settings are required."""
    work, _, _, _ = fixture
    assert work["shard_spec"] == dict(
        slice_start=200,
        slice_end=400,
        shard_item_count=200,
        requested_live_forwards=402,
        collection_forwards=400,
        spot_check_forwards=2,
        raw_archive_pair_count=20,
    )
    assert work["config"]["llama_kwargs"]["n_batch"] == 512
    assert work["config"]["llama_kwargs"]["logits_all"] is True
    assert work["config"]["llama_kwargs"]["n_ubatch"] == 512
    assert work["config"]["llama_kwargs"]["n_ctx"] == 2048
    assert work["config"]["llama_kwargs"]["flash_attn"] is True
    bad = deepcopy(work["roster"])
    bad[0]["label"] = 1
    with pytest.raises(ValueError):
        d.validate_roster(bad)
    bad = deepcopy(work["roster"])
    bad[0]["tokens_cond"] = [9, 2, 1]
    with pytest.raises(ValueError):
        d.validate_roster(bad)
    with pytest.raises(ValueError, match="private"):
        d.read(dict(path=str(tmp_path / "TEST180_evaluator_vault.json"), sha256="x"))
    monkeypatch.setitem(d.PINS, next(iter(d.PINS)), "sha256:" + "0" * 64)
    with pytest.raises(ValueError):
        d.source(tmp_path)


def test_collect_resume_and_publication(fixture, tmp_path):
    """SCENARIO-V849-RAG-SHARDB-2/3/4: 402 forwards, exact byte spans and atomic resume."""
    work, _, calls, models = fixture
    raw = tmp_path / "run"
    runtime = d.collect(work, raw, time.monotonic() + 3300)
    assert runtime["error"] is None
    assert calls.count("eval") == calls.count("clear") == 402
    assert models[-1].closed
    assert len(runtime["raw_pairs"]) == 20
    assert runtime["spot_check_max_abs_logit_error"] == 0.0
    assert runtime["checkpoint_resume_max_abs_diff"] == 0.0
    assert runtime["token_traces"][0]["answer_byte_offsets"] == [[0, 1], [1, 2]]
    assert all(t["milestone"] == "2026.12.849" for t in runtime["gpu_telemetry"])
    coverage = dict(percent_covered=100.0, excluded=0)
    assert d.ready(work, runtime, checks(), coverage) == 1
    assert d.ready(work, runtime, [], coverage) == 0
    assert d.ready(work, runtime, checks(), dict(percent_covered=99.0, excluded=0)) == 0
    assert all(not r["missing"] and not r["excluded"] for r in coverage.get("per_file", []))
    health = dict(affects_gate=False, failed=["old"], timeouts=["old"])
    value = d.build(work, runtime, checks(), coverage, health, clock(), raw)
    path = tmp_path / "artifact.json"
    d.publish(path, value)
    assert path.stat().st_size < 10_000_000
    assert value["milestone"] == "2026.12.849"
    assert value["task_id"] == "exp10081-ragtruth-data2txt-logits-b"
    assert value["experiment_id"] == 10081
    assert value["random_seed"] == 10081
    assert value["gate_policy"] == "current_milestone_only_v1"
    assert value["verifier_is_oracle"] is False
    assert value["rows"][0]["selection_order"] == 200
    assert value["rows"][-1]["selection_order"] == 399
    assert [p["selection_order"] for p in runtime["raw_pairs"]] == list(range(200, 400, 10))
    assert len(value["reproducibility_checksum"]) == 71
    assert type(value["random_seed"]) is int
    assert value["reproducibility_checksum"].startswith("sha256:")
    assert value["owned_statement_coverage"]["percent_covered"] == 100.0
    assert d.replay(path)["passed"]
    for pair in runtime["raw_pairs"]:
        assert d.read(pair["conditional"]).dtype == np.float32
    recovered = d.collect(work, raw, time.monotonic() + 3300)
    assert recovered["rows"] == runtime["rows"]
    assert recovered["resumed_item_count"] == 200
    assert recovered["checkpoint_resume_max_abs_diff"] == 0.0
    assert recovered["total_live_forwards"] == 0
    saved = raw / "checkpoints/000.json"
    item = json.loads(saved.read_bytes())
    item["row"]["selection_order"] = 201
    saved.write_text(json.dumps(item))
    with pytest.raises(ValueError):
        d.load_checkpoint(saved, work, 0)
    d.checkpoint(saved, work, 0, item)
    with pytest.raises(ValueError):
        d.load_checkpoint(saved, work, 0)
    (raw / "checkpoints/001.json").unlink()
    assert "checkpoint_gap" in d.collect(work, raw, time.monotonic() + 3300)["error"]
    value["rows"][0]["item_id"] = "tampered"
    d.publish(path, value)
    assert not d.replay(path)["passed"]


def test_failures_and_interrupted_resume(fixture, tmp_path, monkeypatch):
    """REQ-V849-RAG-SHARDB-2/4: failures release resources and preserve completed items."""
    work, native, _, models = fixture
    real_forward = d.forward
    count = []

    def interrupt(*args):
        count.append(1)
        if len(count) == 25:
            raise RuntimeError("interrupted")
        return real_forward(*args)

    monkeypatch.setattr(d, "forward", interrupt)
    raw = tmp_path / "interrupted"
    partial = d.collect(work, raw, time.monotonic() + 3300)
    assert partial["error"] and models[-1].closed
    monkeypatch.setattr(d, "forward", real_forward)
    resumed = d.collect(work, raw, time.monotonic() + 3300)
    assert resumed["error"] is None and resumed["resumed_item_count"] > 0
    assert d.collect(work, tmp_path / "deadline", 0)["error"]
    monkeypatch.setattr(native, "llama_supports_gpu_offload", lambda: False)
    assert d.collect(work, tmp_path / "no-cuda", time.monotonic() + 3300)["error"]
    monkeypatch.setattr(native, "llama_supports_gpu_offload", lambda: True)
    monkeypatch.setattr(native.Llama, "token_eos", lambda self: -1)
    assert d.collect(work, tmp_path / "bad-model", time.monotonic() + 3300)["error"]
    monkeypatch.setattr(native.Llama, "token_eos", lambda self: 0)
    monkeypatch.setattr(native.Llama, "tokenize", lambda *args, **kwargs: [3])
    assert d.collect(work, tmp_path / "bad-tokens", time.monotonic() + 3300)["error"]
    monkeypatch.setattr(d, "prepare", lambda model, row: [1, 2])
    monkeypatch.setattr(d, "forward", lambda *args: np.full((3, 12), len(count), np.float32))
    real_features = d.features
    monkeypatch.setattr(d, "features", lambda *args: real_features(*args))

    def changing(*args):
        count.append(1)
        return np.tile(np.arange(12, dtype=np.float32), (3, 1)) + len(count)

    monkeypatch.setattr(d, "forward", changing)
    assert (
        "spot_check_drift" in d.collect(work, tmp_path / "drift", time.monotonic() + 3300)["error"]
    )
    monkeypatch.setattr(d, "forward", real_forward)
    model = native.Llama()
    model.scores[:] = np.nan
    with pytest.raises(ValueError):
        d.forward(model, work["roster"][0], "cond", work, native)


@pytest.mark.parametrize(
    "severity,code,expected", [(-1, 0, True), (0, 1, True), (1, 1, False), (2, 2, False)]
)
def test_verifier_check(severity, code, expected):
    """REQ-V849-RAG-SHARDB-5: exercise clean, info, warning and critical reports."""
    report = dict(
        loaded=True,
        max_severity=severity,
        flags=[]
        if severity == -1
        else [dict(severity={0: "info", 1: "warn", 2: "critical"}[severity])],
    )
    assert d.verifier_check(report, False, code) is expected
    assert not d.verifier_check(report, True, code)
    assert not d.verifier_check(report, False, 73)


@pytest.mark.parametrize("start", [0, 200, 400, None])
def test_adversarial_schema(fixture, tmp_path, start):
    """SCENARIO-V849-RAG-SHARDB-5: all shard bounds and blocked schema have zero flags."""
    work, _, _, _ = fixture
    runtime = d.empty_runtime()
    value = d.build(
        work,
        runtime,
        [],
        dict(percent_covered=0, excluded=0),
        dict(ran=[], failed=[], timeouts=[], affects_gate=False),
        clock(),
        tmp_path / "schema",
    )
    if start is not None:
        value["shard_spec"].update(slice_start=start, slice_end=start + 200)
        value.update(
            inference_substrate=d.SUBSTRATE,
            inference_substrate_class="model_load_no_generation",
            total_live_forwards=402,
            duration_s=123.456,
            spot_check_max_abs_logit_error=0.125,
            verdict_class="disqualified",
            honest_verdict="complete_disqualified_v849_ragtruth_data2txt_logits_b",
            methodology="Synthetic completed collection with an observed failed exactness check.",
        )
    for key in ("slice_start", "slice_end", "shard_item_count", "requested_live_forwards"):
        assert key not in value
    path = tmp_path / f"schema-{start}.json"
    d.publish(path, value)
    result = subprocess.run(
        [sys.executable, str(d.ROOT / "scripts/adversarial_verify.py"), "--json", str(path)],
        capture_output=True,
        text=True,
        timeout=60,
    )
    report = json.loads(result.stdout)["reports"][0]
    assert report["flag_count"] == 0, report


def test_source_rehashed_controls(fixture, tmp_path, monkeypatch):
    """REQ-V849-RAG-SHARDB-1: hashes alone cannot admit an invalid runtime or roster."""
    work, _, _, _ = fixture
    names = list(d.PINS)
    path = tmp_path / names[1]
    runtime = json.loads(path.read_bytes())
    original = deepcopy(runtime)
    runtime["qualified_runtime_config"]["llama_kwargs"]["n_batch"] = 1024
    d.write_json(path, runtime)
    monkeypatch.setitem(d.PINS, names[1], sha256_file(path))
    with pytest.raises(ValueError):
        d.source(tmp_path)
    d.write_json(path, original)
    monkeypatch.setitem(d.PINS, names[1], sha256_file(path))
    authority_path = tmp_path / names[0]
    authority = json.loads(authority_path.read_bytes())
    shard_path = Path(authority["shard_roster_references"]["b"]["path"])
    changed = deepcopy(work["roster"])
    changed[0]["prompt"] = "changed"
    d.write_json(shard_path, dict(rows=changed))
    authority["shard_roster_references"]["b"] = d.ref(shard_path)
    d.write_json(authority_path, authority)
    monkeypatch.setitem(d.PINS, names[0], sha256_file(authority_path))
    with pytest.raises(ValueError):
        d.source(tmp_path)


def test_main_and_qualify(fixture, tmp_path, monkeypatch):
    """REQ-V849-RAG-SHARDB-5/6: gates precede bounded health; CLI replay is CPU-only."""
    work, _, _, _ = fixture
    runtime = d.collect(work, tmp_path / "runtime", time.monotonic() + 3300)
    monkeypatch.setattr(d, "source", lambda root: work)
    monkeypatch.setattr(d, "measure", lambda *args: runtime)
    monkeypatch.setattr(
        d, "qualify", lambda *args: (checks(), dict(percent_covered=100.0, excluded=0))
    )
    calls = []

    def command(name, argv, raw, timeout):
        calls.append(name)
        out = raw / (name + ".stdout")
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(dict(reports=[dict(loaded=True, max_severity=-1, flags=[])])))
        return dict(
            name=name,
            passed=True,
            timed_out=False,
            exit_code=0,
            stdout_reference=d.ref(out),
            stderr_reference=d.ref(out),
        )

    monkeypatch.setattr(d, "command", command)
    monkeypatch.setattr(
        d, "health_run", lambda *args: dict(affects_gate=False, failed=[], timeouts=[])
    )
    output = tmp_path / "main.json"
    assert d.main(["--output", str(output)]) == 0
    assert calls == ["cold_replay", "verifier_check", "row_lint"]
    assert d.main(["--cold-replay", str(output)]) == 0
    assert d.main(["--worker", str(tmp_path / "runtime")]) == 0
    monkeypatch.setattr(d, "source", lambda root: (_ for _ in ()).throw(ValueError("missing")))
    assert d.main(["--output", str(tmp_path / "blocked.json")]) == 1
    monkeypatch.setattr(d, "main", lambda *args, **kwargs: 0)
    monkeypatch.setattr(sys, "argv", [d.CLI])
    with pytest.raises(SystemExit) as outcome:
        runpy.run_path(str(d.ROOT / d.CLI), run_name="__main__")
    assert outcome.value.code == 0


def test_process_and_gate_boundaries(fixture, tmp_path, monkeypatch):
    """REQ-V849-RAG-SHARDB-5/6: strict scoped commands and bounded children retain receipts."""
    work, _, _, _ = fixture
    seen = []

    def run(name, argv, raw, timeout):
        seen.append((name, argv, timeout))
        return dict(passed=True, name=name)

    monkeypatch.setattr(d, "run_command", run)
    assert d.command("mypy", [], tmp_path, 1)["passed"]
    assert "--strict" in seen[-1][1]
    assert "--no-implicit-reexport" in seen[-1][1]
    assert all(p in seen[-1][1] for p in d.OWNED)
    assert d.command("other", ["true"], tmp_path, 1)["passed"]

    def scoped(raw, deadline):
        assert d.gates.OWNED == d.OWNED
        assert d.gates.TEST == d.TEST
        return checks(), dict(percent_covered=100.0, excluded=0)

    monkeypatch.setattr(d, "scoped_qualify", scoped)
    assert d.qualify(tmp_path, time.monotonic())[1]["percent_covered"] == 100.0
    raw = tmp_path / "child"
    result = d.measure(work, raw, time.monotonic() + 10)
    assert result["total_live_forwards"] == 0
    d.write_json(raw / "runtime.json", d.empty_runtime())
    monkeypatch.setattr(d, "run_command", lambda *args: dict(passed=False))
    assert d.measure(work, raw, time.monotonic() + 10)["error"] == "worker_failed_or_timed_out"
    waits = iter([False, True])
    d.heartbeat(SimpleNamespace(wait=lambda seconds: next(waits)))
    with pytest.raises(ValueError, match="primary_size_limit"):
        d.publish(tmp_path / "oversize.json", dict(data="x" * 10_000_000))
    assert not d.replay(tmp_path / "missing.json")["passed"]


def test_strict_types():
    """REQ-V849-RAG-SHARDB-5: both owned production files must pass strict mypy."""
    result = subprocess.run(
        [
            sys.executable,
            "-m",
            "mypy",
            "--config-file=/dev/null",
            "--strict",
            "--no-implicit-reexport",
            "--follow-imports=silent",
            "--ignore-missing-imports",
            *d.OWNED,
        ],
        cwd=d.ROOT,
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert result.returncode == 0, result.stdout + result.stderr


def test_shard_b_roles_and_order(fixture):
    """SCENARIO-V849-RAG-SHARDB-1: public roles cannot change at the shard boundary."""
    work, _, _, _ = fixture
    assert work["roster"][39]["static_role"] == "TRAIN240"
    assert work["roster"][40]["static_role"] == "CAL180"
    for index, key, value in [
        (0, "selection_order", 0),
        (0, "shard", "a"),
        (40, "static_role", "TRAIN240"),
    ]:
        bad = deepcopy(work["roster"])
        bad[index][key] = value
        with pytest.raises(ValueError, match="public_alignment"):
            d.validate_roster(bad)
