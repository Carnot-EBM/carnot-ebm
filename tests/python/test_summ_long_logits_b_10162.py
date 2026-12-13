"""REQ-V855-SUMMLONG-B-1/2/3/4/5/6: sealed inputs, exact collection and owned gates."""

from copy import deepcopy
from datetime import UTC, datetime
import json
import math
import os
from pathlib import Path
import runpy
import subprocess
import sys
import time
from types import SimpleNamespace

import numpy as np
import pytest

from carnot.reporting import summ_long_logits_b_10162 as d
from carnot.reporting.current_work_receipt import canonical_hash, sha256_file


@pytest.fixture
def fixture(tmp_path, monkeypatch):
    """Use split UTF-8 bytes and deterministic native calls without loading weights."""
    model = tmp_path / "model.gguf"
    model.write_bytes(b"weights")
    monkeypatch.setattr(d, "MODEL_HASH", sha256_file(model))
    rows = [
        dict(
            item_id="halueval/summarization-long:" + d.document_hash(f"doc{i}"),
            source_row_id=str(i),
            document=f"doc{i}",
            document_sha256=d.document_hash(f"doc{i}"),
            candidate="é",
            tokens_cond=[9] * 512 + [1, 2],
            tokens_uncond=[8, 1, 2],
            total_tokens_cond=514,
            total_tokens_uncond=3,
            answer_start=512,
            answer_end=514,
            answer_end_uncond=3,
            answer_start_uncond=1,
            answer_token_count=2,
            static_role="TRAIN240" if i < 240 else ("CAL180" if i < 420 else "TEST180"),
            selection_order=i,
            shard="a" if i < 300 else "b",
        )
        for i in range(600)
    ]
    cfg = dict(
        pad_length=1024,
        reset_method="memory_clear",
        env_vars=dict(
            CUDA_VISIBLE_DEVICES="1",
            GGML_CUDA_DISABLE_GRAPHS="1",
            GGML_CUDA_FORCE_CUBLAS_COMPUTE_32F="1",
            CUBLAS_WORKSPACE_CONFIG=":4096:8",
        ),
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
    d.write_json(
        tmp_path / "public.json",
        dict(rows=rows),
    )
    d.write_json(tmp_path / "shard.json", dict(rows=rows[300:600]))
    authority = dict(
        summ_long_cohort_authority_ready_score=1,
        evaluator_vault_unopened=True,
        public_roster_reference=d.ref(tmp_path / "public.json"),
        shard_roster_reference=dict(b=d.ref(tmp_path / "shard.json")),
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
    monkeypatch.setattr(d, "SHARD_HASH", sha256_file(tmp_path / "shard.json"))
    work = d.source(tmp_path)
    for key, value in cfg["env_vars"].items():
        monkeypatch.setenv(key, value)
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
            calls.append("retention:" + os.environ.get("CARNOT_LOGITS_RETENTION", "unset"))

        def n_vocab(self):
            return 12

        def token_eos(self):
            return 0

        def close(self):
            self.closed = True

        def tokenize(self, text, **kwargs):
            before = [9] * 512 if text.startswith(b"Document") else [8]
            return before if text.endswith(b"Summary:\n") else before + [1, 2]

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
    """SCENARIO-V855-SUMMLONG-B-1: public inputs and exact C2 settings are required."""
    work, _, _, _ = fixture
    assert work["shard_spec"] == dict(
        start=300,
        end=600,
        item_count=300,
        planned_forwards=602,
        collection_forwards=600,
        spot_check_forwards=2,
        raw_pair_count=30,
    )
    assert work["config"]["llama_kwargs"]["n_batch"] == 512
    assert set(work["roster"][0]) == d.PUBLIC_FIELDS
    bad = deepcopy(work["roster"])
    bad[0]["label"] = 1
    with pytest.raises(ValueError):
        d.validate_roster(bad)
    bad = deepcopy(work["roster"])
    bad[0]["tokens_cond"][-2:] = [2, 1]
    with pytest.raises(ValueError):
        d.validate_roster(bad)
    with pytest.raises(ValueError, match="private"):
        d.read(dict(path=str(tmp_path / "TEST300_evaluator_vault.json"), sha256="x"))
    monkeypatch.setitem(d.PINS, next(iter(d.PINS)), "sha256:" + "0" * 64)
    with pytest.raises(ValueError):
        d.source(tmp_path)


def test_collect_resume_and_publication(fixture, tmp_path):
    """SCENARIO-V855-SUMMLONG-B-2/3/4: 602 forwards, exact byte spans and atomic resume."""
    work, _, calls, models = fixture
    raw = tmp_path / "run"
    runtime = d.collect(work, raw, time.monotonic() + 3300)
    assert runtime["error"] is None
    assert calls.count("eval") == calls.count("clear") == 602
    assert calls.count("retention:full") == 62
    assert calls.count("retention:hash_only") == 540
    assert models[-1].closed
    assert len(runtime["raw_pairs"]) == 30
    assert [p["selection_order"] for p in runtime["raw_pairs"]] == list(range(300, 600, 10))
    assert [r["selection_order"] for r in runtime["rows"]] == list(range(300, 600))
    check_trace_rank_vectors(work, runtime)
    assert runtime["spot_check_max_abs_logit_error"] == 0.0
    assert runtime["checkpoint_resume_max_abs_diff"] == 0.0
    assert runtime["token_traces"][0]["answer_byte_offsets"] == [[0, 1], [1, 2]]
    assert all(
        t["milestone"] == "2026.12.855"
        and t["task_id"] == "exp10162-summ-long-logits-b"
        and t["experiment_id"] == 10162
        for t in runtime["gpu_telemetry"]
    )
    coverage = dict(percent_covered=100.0, excluded=0)
    assert d.ready(work, runtime, checks(), coverage) == 1
    assert d.ready(work, runtime, [], coverage) == 0
    health = dict(affects_gate=False, failed=["old"], timeouts=["old"])
    failed_checks = [dict(c, passed=c["name"] != "verifier_check") for c in checks()]
    failed_value = d.build(
        work, runtime, failed_checks, coverage, health, clock(), tmp_path / "gate-control"
    )
    assert failed_value["blocker"] == "gate_failed:verifier_check"
    assert failed_value["summ_long_logits_b_ready_score"] == 0.0
    assert failed_value["verdict_class"] == "disqualified"
    value = d.build(work, runtime, checks(), coverage, health, clock(), raw)
    path = tmp_path / "artifact.json"
    d.publish(path, value)
    assert path.stat().st_size < 10_000_000
    assert "slice_start" not in value and "slice_end" not in value
    assert value["milestone"] == "2026.12.855"
    assert value["task_id"] == "exp10162-summ-long-logits-b"
    assert value["experiment_id"] == 10162
    assert type(value["random_seed"]) is int
    assert value["random_seed"] == 10162
    assert value["reproducibility_checksum"] == canonical_hash(
        {k: v for k, v in value.items() if k != "reproducibility_checksum"}
    )
    assert value["evaluator_vault_opened"] is False
    assert value["generated_tokens"] == value["label_access_count"] == 0
    assert value["owned_statement_coverage"]["percent_covered"] == 100.0
    assert value["spot_check_max_abs_logit_error"]["measured"] == 0.0
    assert value["checkpoint_resume_max_abs_diff"] == 0.0
    assert value["total_live_forwards"] == 602
    assert value["raw_pair_count"] == 30
    assert value["logits_retention_mode"] == "hash_only_outside_30_raw_pairs"
    assert value["shard_records_reference"] == value["shard_output_reference"]
    assert type(value["duration_s"]) is float and math.isfinite(value["duration_s"])
    assert value["duration_s"] > 0
    assert value["verifier_is_oracle"] is False
    assert "measured_forwards" not in value
    assert value["spot_check_max_abs_logit_error"]["comparison"]
    assert d.read(value["spot_check_max_abs_logit_error"]["evidence_reference"])
    assert value["reproducibility_checksum"].startswith("sha256:")
    assert len(value["reproducibility_checksum"]) == 71
    assert value["shard_spec"]["start"] == 300
    assert value["shard_spec"]["end"] == 600
    assert not d.ready(work, runtime, checks(), dict(percent_covered=99.9, excluded=0))
    assert not d.ready(work, runtime, checks(), dict(percent_covered=100.0, excluded=1))
    assert value["evaluator_vault_unopened"] is True
    assert all(r["milestone"] == "2026.12.855" for r in value["gpu_telemetry"])
    assert value["rows"] == value["per_unit_rows"]
    for compact, full in zip(value["rows"], runtime["rows"], strict=True):
        assert compact["conditional_rank_gap_mean"] == float(
            np.mean(full["features"]["conditional_rank_gaps_t"])
        )
    assert value["gate_policy"] == "current_milestone_only_v1"
    assert d.replay(path)["passed"], d.replay(path)
    for script, args in [
        ("scripts/adversarial_verify.py", ["--json"]),
        ("scripts/verdict_row_consistency_lint.py", ["--strict"]),
    ]:
        control_path = path
        if "adversarial" in script:
            control_path = tmp_path / "zero-exactness-control.json"
            control = deepcopy(value)
            control.update(
                duration_s=123.456,
                methodology="Synthetic schema control with exact replay. No GPU measurement is claimed by this test.",
            )
            d.publish(control_path, control)
        clean = subprocess.run(
            [sys.executable, str(d.ROOT / script), *args, str(control_path)],
            capture_output=True,
            text=True,
            timeout=60,
        )
        if "adversarial" in script:
            report = json.loads(clean.stdout)["reports"][0]
            assert d.verifier_check(report, False, clean.returncode), report
        else:
            assert clean.returncode == 0, clean.stdout + clean.stderr
    trace = runtime["token_traces"][0]
    for mode in ("conditional", "unconditional"):
        expected = runtime["rows"][0]["features"]["token_potentials"][mode]
        assert trace[mode + "_log_probs_t"] == [-v for v in expected["nll_t"]]
        assert trace[mode + "_entropy_t"] == expected["entropy_t"]
        assert len(trace[mode + "_top1_top2_margin_t"]) == 2
    assert trace["input_side_predictability"]["diagnostic_only"] is True
    assert len(trace["token_contrastive_energy_t"]) == 2
    assert not any(
        {"label", "hallucination_spans", "severity_tags"} & set(r) for r in work["roster"]
    )
    child = subprocess.run(
        [sys.executable, "-I", str(d.ROOT / d.CLI), "--cold-replay", str(path)],
        cwd=tmp_path,
        env={k: v for k, v in os.environ.items() if k != "PYTHONPATH"},
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert child.returncode == 0, child.stdout + child.stderr
    assert '"model_load_count": 0' in child.stdout
    for pair in runtime["raw_pairs"]:
        assert d.read(pair["conditional"]).dtype == np.float32
    recovered = d.collect(work, raw, time.monotonic() + 3300)
    assert recovered["rows"] == runtime["rows"]
    assert recovered["resumed_item_count"] == 300
    assert recovered["checkpoint_resume_max_abs_diff"] == 0.0
    assert recovered["total_live_forwards"] == 0
    saved = raw / "checkpoints/000.json"
    item = json.loads(saved.read_bytes())
    item["row"]["selection_order"] = 1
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
    """REQ-V855-SUMMLONG-B-2/4: failures release resources and preserve completed items."""
    work, native, _, models = fixture
    monkeypatch.setenv("CARNOT_LOGITS_RETENTION", "hash_only")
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
    """REQ-V855-SUMMLONG-B-5: exercise clean, info, warning and critical reports."""
    report = dict(
        loaded=True,
        max_severity=severity,
        flag_count=0 if severity == -1 else 1,
        flags=[]
        if severity == -1
        else [dict(severity={0: "info", 1: "warn", 2: "critical"}[severity])],
    )
    assert d.verifier_check(report, False, code) is expected
    assert not d.verifier_check(report, True, code)
    assert not d.verifier_check(report, False, 73)


@pytest.mark.parametrize("start", [300, None])
def test_adversarial_schema(fixture, tmp_path, start):
    """SCENARIO-V855-SUMMLONG-B-5: all shard bounds and blocked schema have zero flags."""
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
        value["shard_spec"].update(start=start, end=start + 300)
        value.update(
            inference_substrate=d.SUBSTRATE,
            inference_substrate_class="model_load_no_generation",
            total_live_forwards=602,
            duration_s=123.456,
            spot_check_max_abs_logit_error=dict(measured=0.0),
            verdict_class="disqualified",
            honest_verdict="complete_disqualified_v855_summ_long_logits_b",
            methodology="Synthetic completed schema control. This fixture does not measure a GPU.",
        )
    for key in (
        "slice_start",
        "slice_end",
        "item_count",
        "planned_forwards",
        "collection_forwards",
        "spot_check_forwards",
    ):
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
    assert d.verifier_check(report, False, result.returncode), report
    lint = subprocess.run(
        [
            sys.executable,
            str(d.ROOT / "scripts/verdict_row_consistency_lint.py"),
            "--strict",
            str(path),
        ],
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert lint.returncode == 0, lint.stdout + lint.stderr
    assert value["evaluator_vault_unopened"] is True
    assert len(value["reproducibility_checksum"].removeprefix("sha256:")) == 64
    assert value["inference_substrate_class"] == (
        "blocked_no_run" if start is None else "model_load_no_generation"
    )
    assert not any(f["kind"] == "SUBSTRATE_CLASS_MISMATCH" for f in report["flags"])


def test_source_rehashed_controls(fixture, tmp_path, monkeypatch):
    """REQ-V855-SUMMLONG-B-1: hashes alone cannot admit an invalid runtime or roster."""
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
    shard_path = Path(authority["shard_roster_reference"]["b"]["path"])
    changed = deepcopy(work["roster"])
    changed[0]["document"] = "changed"
    d.write_json(shard_path, dict(rows=changed))
    authority["shard_roster_reference"]["b"] = d.ref(shard_path)
    d.write_json(authority_path, authority)
    monkeypatch.setitem(d.PINS, names[0], sha256_file(authority_path))
    with pytest.raises(ValueError):
        d.source(tmp_path)


def test_main_and_qualify(fixture, tmp_path, monkeypatch):
    """REQ-V855-SUMMLONG-B-5/6: gates precede bounded health; CLI replay is CPU-only."""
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
        out.write_text(
            json.dumps(
                dict(
                    reports=[
                        dict(
                            loaded=True, max_severity=0, flags=[dict(severity="info")], flag_count=1
                        )
                    ]
                )
            )
        )
        return dict(
            name=name,
            passed=True,
            timed_out=False,
            exit_code=1 if name == "verifier_check" else 0,
            stdout_reference=d.ref(out),
            stderr_reference=d.ref(out),
        )

    monkeypatch.setattr(d, "command", command)
    monkeypatch.setattr(
        d, "health_run", lambda *args: dict(affects_gate=False, failed=[], timeouts=[])
    )
    output = tmp_path / "main.json"
    assert (
        d.main(
            ["--output", str(output)],
            started=time.monotonic(),
            utc_origin=datetime.now(UTC).isoformat(),
            phase_timings=dict(measurement=0.0),
        )
        == 0
    )
    assert calls == ["cold_replay", "verifier_check", "row_lint"]
    result = json.loads(output.read_bytes())
    assert result["summ_long_logits_b_ready_score"] == 1.0
    verifier = next(
        c
        for c in result["gate_check_summary"]
        if c["name"] == "verifier_check" and "exit_code" in c
    )
    assert verifier["passed"] and verifier["exit_code"] == 1
    assert verifier["verifier_report"]["flag_count"] == 1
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
    """REQ-V855-SUMMLONG-B-5/6: strict scoped commands and bounded children retain receipts."""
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
        assert d.gates.command("owned_pytest", ["true"], raw, 1)["passed"]
        assert d.gates.command("other", ["true"], raw, 1)["passed"]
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
    """REQ-V855-SUMMLONG-B-5: both owned production files must pass strict mypy."""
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


def test_rank_gaps_from_existing_logits():
    """SCENARIO-V855-SUMMLONG-B-3: gaps match vocabulary ranks without another forward."""
    c = np.array([[0, 3, 9, 1, -2, 5], [4, 4, 1, -2, 0, 2], [0] * 6], np.float32)
    u = np.array([[0, 1, 2, 4, 8, -3], [1, 1, 1, 1, 1, 1], [0] * 6], np.float32)
    values = d.features(c, u, [1, 2])
    assert values["rank_gap_top_k"] == 5
    assert values["rank_gap_reference"] == "https://arxiv.org/abs/2612.12950"
    shifted = d.features(c + 32, u - 16, [1, 2])
    for mode, z in [("conditional", c), ("unconditional", u)]:
        z = z[:-1].astype(np.float64)
        logp = z - np.log(np.exp(z).sum(axis=1, keepdims=True))
        top = np.sort(logp, axis=1)[:, -5:][:, ::-1]
        expected = top[:, :-1] - top[:, 1:]
        assert np.allclose(values[mode + "_top5_log_probs_t"], top)
        assert np.allclose(values[mode + "_rank_gaps_t"], expected)
        assert values[mode + "_rank_gaps_t"] == shifted[mode + "_rank_gaps_t"]
        assert np.shape(values[mode + "_rank_gaps_t"]) == (2, 4)
    assert values["conditional_rank_gaps_t"][0] != values["unconditional_rank_gaps_t"][0]
    with pytest.raises(ValueError, match="rank_gap_shape"):
        d.features(c[:, :4], u[:, :4], [1, 2])


def check_trace_rank_vectors(work, runtime):
    """REQ-V855-SUMMLONG-B-3/4: trace gaps survive checkpoint and hashed sidecar replay."""
    for row, trace in zip(runtime["rows"], runtime["token_traces"], strict=True):
        assert trace["rank_gap_top_k"] == 5
        assert trace["rank_gap_reference"] == "https://arxiv.org/abs/2612.12950"
        for mode in ("conditional", "unconditional"):
            assert trace[mode + "_rank_gaps_t"] == row["features"][mode + "_rank_gaps_t"]
            assert trace[mode + "_top5_log_probs_t"] == row["features"][mode + "_top5_log_probs_t"]
    row = work["roster"][0]
    with pytest.raises(ValueError, match="trace_byte_alignment"):
        d.trace(row, [1, 2], [[0, 2], [2, 3]], runtime["rows"][0]["features"])


def test_temperature_partition_proxies():
    """SCENARIO-V855-SUMMLONG-B-3: logits yield exact temperature partition proxies."""
    z = np.array([[0, 1, 2, 3, 4, 5], [2, 1, 0, 3, 5, 4], [0] * 6], np.float32)
    values = d.features(z, z + 8, [1, 2])
    hallu, fes = values["hallufield"], values["fes_logit_partition"]
    assert hallu["temperatures"] == [0.5, 1.0, 2.0]
    assert hallu["extra_forward_calls"] == 0
    assert fes["attention_spectra_used"] is False
    assert fes["diagnostic_only"] is True
    for i, temperature in enumerate(hallu["temperatures"]):
        raw = z[:-1].astype(np.float64)
        logz = np.log(np.exp(raw / temperature).sum(axis=1))
        p = np.exp(raw / temperature - logz[:, None])
        energy = -(p * raw).sum(axis=1)
        variance = (p * (-raw - energy[:, None]) ** 2).sum(axis=1)
        entropy = -(p * np.log(p)).sum(axis=1)
        row = fes["conditional"][i]
        assert np.allclose(row["log_partition_t"], logz)
        assert np.allclose(row["free_energy_t"], -temperature * logz)
        assert np.allclose(row["internal_energy_t"], energy)
        assert np.allclose(row["heat_capacity_t"], variance / temperature**2)
        assert np.allclose(row["entropy_t"], entropy)
        shifted = fes["unconditional"][i]
        assert np.allclose(shifted["entropy_t"], entropy)
        assert np.allclose(shifted["heat_capacity_t"], row["heat_capacity_t"])
        assert np.allclose(np.array(shifted["free_energy_t"]) + 8, row["free_energy_t"])
    assert np.all(np.array(hallu["conditional"]["entropy_range_t"]) > 0)
    with pytest.raises(ValueError, match="rank_gap_shape"):
        d.features(z * np.nan, z, [1, 2])


def test_rehashed_environment_and_private_fields(fixture, tmp_path, monkeypatch):
    """REQ-V855-SUMMLONG-B-1: reject rehashed environment drift and public labels."""
    work, _, _, _ = fixture
    names = list(d.PINS)
    runtime_path = tmp_path / names[1]
    runtime = json.loads(runtime_path.read_bytes())
    original = deepcopy(runtime)
    runtime["qualified_runtime_config"]["env_vars"]["GGML_CUDA_DISABLE_GRAPHS"] = "0"
    d.write_json(runtime_path, runtime)
    monkeypatch.setitem(d.PINS, names[1], sha256_file(runtime_path))
    with pytest.raises(ValueError, match="qualified_cuda_environment"):
        d.source(tmp_path)
    d.write_json(runtime_path, original)
    monkeypatch.setitem(d.PINS, names[1], sha256_file(runtime_path))
    authority_path = tmp_path / names[0]
    authority = json.loads(authority_path.read_bytes())
    public_path = Path(authority["public_roster_reference"]["path"])
    public = json.loads(public_path.read_bytes())
    public["rows"][300]["label"] = 1
    d.write_json(public_path, public)
    authority["public_roster_reference"] = d.ref(public_path)
    d.write_json(authority_path, authority)
    monkeypatch.setitem(d.PINS, names[0], sha256_file(authority_path))
    with pytest.raises(ValueError):
        d.source(tmp_path)
    assert work["roster"][0]["static_role"] == "CAL180"


def test_input_pin_names():
    """REQ-V855-SUMMLONG-B-1: keep source names and forbid a verifier override."""
    assert "results/experiment_10153_v854_summ_long_cohort_authority.json" in d.PINS
    text = (d.ROOT / d.OWNED[0]).read_text()
    assert 'report["flag_count"] == 0' not in text


def test_entropy_and_margin_statistics():
    """REQ-V855-SUMMLONG-B-3: retain honest entropy and margin ingredients."""
    c = np.array([[0, 3, 9, 1, -2, 5], [4, 4, 1, -2, 0, 2], [0] * 6], np.float32)
    u = c[:, ::-1].copy()
    values = d.features(c, u, [1, 2])
    assert values["tecp"]["diagnostic_only"] is True
    assert values["tecp"]["calibration_performed"] is False
    assert values["shift_jev"]["certification_performed"] is False
    for mode, raw in [("conditional", c), ("unconditional", u)]:
        z = raw[:-1].astype(np.float64)
        logp = z - np.log(np.exp(z).sum(axis=1, keepdims=True))
        entropy = -(np.exp(logp) * logp).sum(axis=1)
        stats = values["tecp"][mode]
        assert np.allclose(stats["entropy_t"], entropy)
        assert stats["mean_entropy"] == pytest.approx(entropy.mean())
        assert stats["std_entropy"] == pytest.approx(entropy.std())
        top = np.sort(z, axis=1)[:, ::-1]
        assert np.allclose(values["shift_jev"][mode]["logit_margin_t"], top[:, 0] - top[:, 1])
    assert values["shift_jev"]["top1_consistency_t"] == [False, False]
    assert values["shift_jev"]["margin_abs_delta_t"] == [0.0, 0.0]


def test_missing_duration_fails_closed(fixture, tmp_path):
    """REQ-V855-SUMMLONG-B-5: reject missing duration in a completed schema control."""
    work, _, _, _ = fixture
    value = d.build(
        work,
        d.empty_runtime(),
        [],
        dict(percent_covered=0, excluded=0),
        dict(ran=[], failed=[], timeouts=[]),
        clock(),
        tmp_path / "duration",
    )
    value.update(
        inference_substrate=d.SUBSTRATE,
        inference_substrate_class="model_load_no_generation",
        honest_verdict="complete_disqualified_v855_summ_long_logits_b",
        verdict_class="disqualified",
    )
    value.pop("duration_s")
    path = tmp_path / "missing-duration.json"
    d.publish(path, value)
    run = subprocess.run(
        [sys.executable, str(d.ROOT / "scripts/adversarial_verify.py"), "--json", str(path)],
        capture_output=True,
        text=True,
        timeout=60,
    )
    report = json.loads(run.stdout)["reports"][0]
    assert not d.verifier_check(report, False, run.returncode), report
    assert any(
        flag["kind"] == "METHODOLOGY_MISSING" and "duration_s" in flag["detail"]
        for flag in report["flags"]
    )


def test_entropy_energy_decoupling():
    """SCENARIO-V855-SUMMLONG-B-3: entropy stays fixed under a constant logit energy shift."""
    z = np.array([[0, 1, 2, 3, 4, 5], [2, 1, 0, 3, 5, 4], [0] * 6], np.float32)
    base = d.features(z, z + 8, [1, 2])["thermodynamic_decoupling"]
    assert base["paper"] == "https://arxiv.org/abs/2605.18909"
    assert base["physical_energy_measured"] is False
    assert base["regulatory_coupling_measured"] is False
    assert base["diagnostic_only"] is True
    cond, uncond = base["conditional"], base["unconditional"]
    assert np.allclose(cond["entropy_t"], uncond["entropy_t"])
    assert np.allclose(np.array(uncond["internal_energy_t"]) + 8, cond["internal_energy_t"])
    assert np.allclose(base["entropy_delta_t"], 0)
    assert np.allclose(base["energy_delta_t"], 8)
