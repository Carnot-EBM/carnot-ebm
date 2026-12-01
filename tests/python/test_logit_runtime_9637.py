"""REQ-REPORT-9637: frozen forwards, honest budgets and private CLI controls."""

from copy import deepcopy
import json
import os
from pathlib import Path
import subprocess
from types import SimpleNamespace

import numpy as np
import pytest

from carnot.reporting import logit_runtime_9637 as d
from carnot.reporting import logit_runtime_runner_9637 as runner
from carnot.inference import logit_runtime_9637 as runtime
from carnot.reporting.current_work_receipt import build_current_work_receipt


class Model:
    """A deterministic full-vocabulary fixture exposes alignment and reset errors."""

    def __init__(self):
        self._ctx = SimpleNamespace(kv_cache_clear=lambda: None)
        self.reset()

    def reset(self):
        self.n_tokens = 0
        self.scores = []

    def tokenize(self, value, **kw):
        assert kw == dict(add_bos=False, special=False)
        return list(value)

    def detokenize(self, value):
        return bytes(value)

    def n_vocab(self):
        return 256

    def eval(self, tokens):
        for token in tokens:
            self.scores.append(np.arange(256, dtype=float) / 256 + token / 1000)
            self.n_tokens += 1


def test_authority_and_label_blind_freeze(tmp_path):
    """SCENARIO-REPORT-9637-RUNTIME: missing fields differ from observed zero."""
    work = d.inspect(d.ROOT)
    assert all(r["passed"] for r in work["checks"])
    assert len(work["roster"]) == 900 and len(work["pilot"]) == 6
    assert all(
        set(r) == {"unit_id", "qid", "sibling", "question", "answer_text"} for r in work["roster"]
    )
    assert d.freeze(list(reversed(work["roster"]))) == work["pilot"]
    missing = d.inspect(tmp_path)
    assert not all(r["passed"] for r in missing["checks"])
    assert missing["checks"][0]["observed"] == "missing_file"


@pytest.mark.parametrize("length", [1, 127, 128, 129, 257])
def test_full_vocabulary_serial_chunk_reset(length, tmp_path):
    """SCENARIO-REPORT-9637-RUNTIME: preceding-prefix logits cross chunk boundaries."""
    model = Model()
    row = dict(unit_id="fixture", qid="q", sibling="s", question="Q", answer_text="x" * length)
    prepared = d.prepare(model, row)
    assert prepared["prefix_bytes_hex"] == b"Question:\nQ\nAnswer:\n".hex()
    assert prepared["answer_tokens"] == [120] * length
    a = d.forward(model, prepared, 1)
    b = d.forward(model, prepared, 128)
    assert np.array_equal(a["logits"], b["logits"])
    assert (
        a["statistics"]["token_statistics"][0]["prediction_position"]
        == len(prepared["prefix_tokens"]) - 1
    )
    assert len(a["statistics"]["spill"]) == length - 1
    assert np.array_equal(d.forward(model, prepared, 128)["logits"], b["logits"])
    rows = d.exercise(model, [row], tmp_path)
    assert rows[0]["passed"] and rows[0]["token_ids_identical"]
    assert rows[0]["full_vocabulary"] == 256


def test_caps_empty_and_nonfinite(tmp_path):
    """REQ-REPORT-9637-RUNTIME: right caps and refusal protect numerical support."""
    model = Model()
    row = dict(unit_id="long", qid="q", sibling="s", question="q" * 300, answer_text="x" * 900)
    value = d.prepare(model, row)
    assert len(value["answer_tokens"]) == 768
    assert len(value["question_tokens"]) == 256
    row["answer_text"] = ""
    with pytest.raises(ValueError, match="empty_answer"):
        d.prepare(model, row)
    original = model.eval

    def corrupt(tokens):
        original(tokens)
        model.scores[-1][0] = np.nan

    model.eval = corrupt
    with pytest.raises(ValueError, match="nonfinite"):
        d.forward(model, value, 128)


def test_shard_timing_is_only_measurement():
    """SCENARIO-REPORT-9637-BUDGET: all 900 answers count once; time never gates."""
    lengths = [
        dict(qid=f"q{i:03}", sibling=str(s), total_tokens=100, answer_tokens=80)
        for i in range(300)
        for s in range(3)
    ]
    cost = dict(
        load_s=10,
        worst_token_s=1e9,
        checkpoint_s=2,
        serialization_s=3,
        bytes_per_answer=100,
        memory_headroom_bytes=1,
        free_disk_bytes=4 * 1024**3,
    )
    rows = d.budgets(lengths, cost)
    assert len(rows) == 3
    assert all(
        r["answer_count"] == 300 and r["projected_shard_s"] > 3300 and r["passed"] for r in rows
    )
    cost["free_disk_bytes"] = 2 * 1024**3
    assert not any(r["passed"] for r in d.budgets(lengths, cost))
    assert not any(r["passed"] for r in d.budgets(lengths[:-1], cost))


def test_private_e2e_018_021(tmp_path):
    """SCENARIO-REPORT-9637-BUDGET: cold CLI accepts sealed bytes and rejects drift."""
    work = d.inspect(d.ROOT)
    path = tmp_path / "work.json"
    d.atomic_json(path, work)
    env = {k: v for k, v in os.environ.items() if k != "PYTHONPATH"}
    command = [str(d.ROOT / ".venv/bin/python"), str(d.ROOT / d.CLI), "--replay", str(path)]
    child = subprocess.run(
        command, cwd=tmp_path, env=env, capture_output=True, text=True, timeout=60
    )
    assert child.returncode == 0, child.stdout + child.stderr
    work["pilot"][0]["question"] += "tamper"
    d.atomic_json(path, work)
    assert (
        subprocess.run(command, cwd=tmp_path, env=env, capture_output=True, timeout=60).returncode
        == 1
    )


@pytest.fixture
def runtime_environment(tmp_path, monkeypatch):
    """The CPU fixture drives native orchestration without claiming GPU evidence."""
    import llama_cpp

    model = Model()
    model.close = lambda: None
    monkeypatch.setattr(llama_cpp, "Llama", lambda **kw: model)
    monkeypatch.setattr(
        runtime,
        "preflight",
        lambda raw: dict(
            model=dict(
                model_path="fixture.gguf", hf_id=d.MODEL_SPECS[0]["hf_id"], sha256="fixture"
            ),
            gpu=dict(uuid="gpu0", used_mb=0),
        ),
    )
    admission = dict(
        admitted=True,
        content_metadata=dict(quantization="Q4_K_M", tokenizer_metadata=dict(token_count=256)),
    )
    monkeypatch.setattr(runtime, "build_gguf_admission_record", lambda *a, **kw: admission)
    calls = []

    def gpu():
        calls.append(1)
        return dict(index=0, uuid="gpu0", used_mb=0 if len(calls) == 1 else 2000, free_mb=24000)

    monkeypatch.setattr(runtime, "gpu_state", gpu)
    log = tmp_path / "native.log"
    log.write_text("offloaded 66/66 layers")
    monkeypatch.setattr(runtime.os, "readlink", lambda _: str(log))
    lease = SimpleNamespace(
        document=dict(phase="loading"),
        owner_receipt=lambda: dict(fixture=True),
        release=lambda: dict(released=True),
        close=lambda: None,
    )
    lease.transition = lambda phase, **kw: lease.document.update(phase=phase)
    monkeypatch.setattr(runtime.GpuLease, "acquire", lambda **kw: lease)
    rows = [
        dict(unit_id=f"q{i:03}__{s}", qid=f"q{i:03}", sibling=str(s), question="Q", answer_text="x")
        for i in range(300)
        for s in range(3)
    ]
    work = dict(roster=rows, pilot=d.freeze(rows), protocol=d.methods.protocol())
    return work, model, admission, log


@pytest.mark.parametrize(
    "failure",
    ["none", "disk", "preflight", "admission", "tokenizer", "memory", "load", "offload", "forward"],
)
def test_worker_receipts_and_refusals(runtime_environment, tmp_path, monkeypatch, failure):
    """REQ-REPORT-9637-RUNTIME: failed loads remain attempted; absent resources stay absent."""
    import llama_cpp

    work, model, admission, log = runtime_environment

    def fail(*a, **kw):
        raise RuntimeError("fixture_missing")

    if failure == "disk":
        monkeypatch.setattr(runtime.shutil, "disk_usage", lambda _: SimpleNamespace(free=0))
    elif failure == "preflight":
        monkeypatch.setattr(runtime, "preflight", fail)
    elif failure == "admission":
        admission["admitted"] = False
    elif failure == "tokenizer":
        admission["content_metadata"]["tokenizer_metadata"]["token_count"] = 0
    elif failure == "memory":
        monkeypatch.setattr(
            runtime, "gpu_state", lambda: dict(index=0, uuid="gpu0", used_mb=0, free_mb=0)
        )
    elif failure == "load":
        monkeypatch.setattr(llama_cpp, "Llama", fail)
    elif failure == "offload":
        log.write_text("no offload")
    elif failure == "forward":
        monkeypatch.setattr(d, "exercise", fail)
    result = runtime.worker(work, tmp_path)
    assert bool(result["blocker"]) == (failure != "none")
    receipt = result["current_work_receipt"]
    assert receipt["invocation_counts"]["generation_calls_attempted"] == 0
    if failure == "none":
        assert result["runtime_ok"] and len(result["shard_budget_rows"]) == 3
        assert receipt["invocation_counts"]["forward_calls_completed"] == 24
    else:
        assert result["gate_check_summary"][-1]["passed"] is False
    if failure == "load":
        assert receipt["invocation_counts"]["model_loads_failed"] == 1


@pytest.fixture
def operands():
    """Frozen fixture operands exercise gates without adding independent samples."""
    work = d.inspect(d.ROOT)
    events = [
        dict(
            call_id="load",
            operation="model_load",
            state=state,
            monotonic_ns=stamp,
            scope="current",
            transport="owned_runtime",
            run_id="fixture",
            owner_pid=os.getpid(),
        )
        for state, stamp in [("attempted", 0), ("completed", 2_000_000_000)]
    ]
    receipt = build_current_work_receipt(
        run_id="fixture",
        owner_pid=os.getpid(),
        events=events,
        inference_substrate="fixture",
        inference_substrate_details={},
        inference_substrate_class="model_load_no_generation",
        execution_venue="fixture",
        started_monotonic_ns=0,
        ended_monotonic_ns=2_000_000_000,
    )
    rows = [dict(r, passed=True, status="completed") for r in work["pilot"]]
    measured = dict(
        current_work_receipt=receipt,
        rows=rows,
        runtime_ok=True,
        shard_budget_rows=[dict(passed=True) for _ in range(3)],
    )
    checks = [dict(name=name, passed=True, exit_code=0) for name in runner.REQUIRED]
    coverage = dict(
        complete=True, files=[dict(path=p, statements=1, missing=[], excluded=[]) for p in d.OWNED]
    )
    return work, measured, checks, coverage


def test_build_gate_controls(operands):
    """SCENARIO-REPORT-9637-BUDGET: missing current checks block; health cannot gate."""
    work, measured, checks, coverage = operands
    for health in [{}, dict(failed=["old"], timeouts=["old"])]:
        value = runner.build(work, measured, checks, coverage, health, 0)
        assert value["logit_runtime_ready_score"] == value["shard_feasible_score"] == 1
    for broken in [
        [],
        checks[:-1],
        checks + [checks[0]],
        [dict(r, timed_out=True) for r in checks],
    ]:
        assert (
            runner.build(work, measured, broken, coverage, {}, 0)["logit_runtime_ready_score"] == 0
        )
    measured["shard_budget_rows"][0]["passed"] = False
    value = runner.build(work, measured, checks, coverage, {}, 0)
    assert value["logit_runtime_ready_score"] == 1 and value["shard_feasible_score"] == 0
    measured["rows"] = []
    value = runner.build(work, measured, checks, coverage, {}, 0)
    assert value["sample_size_budget"]["censored"] == 6 and value["verdict_class"] == "blocked"


def test_negative_measurements_name_failed_operands(operands, tmp_path):
    """REQ-REPORT-9637-RUNTIME: a completed parity failure is not a failed measurement."""
    work, measured, checks, coverage = operands
    measured["reference"] = dict(path=str(tmp_path / "runtime.json"), sha256="fixture")
    measured["runtime_ok"] = False
    for row in measured["rows"]:
        row.update(passed=False, parity=False)
    value = runner.build(work, measured, checks, coverage, {}, 0)
    failures = [r for r in value["gate_check_summary"] if not r["passed"]]
    assert len(failures) == 6
    assert all(r["artifact_field"].endswith(".parity") and r["observed"] is False for r in failures)
    assert value["sample_size_budget"]["failed"] == 0


def test_measured_block_retains_actual_model_substrate(operands):
    """REQ-REPORT-9637-RUNTIME: a measured gate failure is distinct from preflight refusal."""
    from scripts.adversarial_verify import check_substrate_class

    work, measured, checks, coverage = operands
    measured["runtime_ok"] = False
    value = runner.build(work, measured, checks, coverage, {}, 3)
    flags = []
    check_substrate_class(value, flags)
    assert not flags
    assert value["verdict_class"] == "blocked"
    assert value["inference_substrate_class"] == "model_load_no_generation"


def test_qualify_commands(tmp_path, monkeypatch):
    """REQ-REPORT-9637-BUDGET: exact owned commands include child coverage and strict checks."""
    calls = []
    monkeypatch.setattr(
        runner,
        "run",
        lambda name, argv, logs: (
            calls.append((name, argv)) or dict(name=name, passed=True, exit_code=0)
        ),
    )
    monkeypatch.setattr(runner.previous, "coverage_result", lambda raw: dict(complete=True))
    checks, coverage = runner.qualify(tmp_path)
    assert [r["name"] for r in checks] == runner.REQUIRED
    assert coverage["complete"]
    assert "patch = subprocess" in (tmp_path / "coverage.ini").read_text()


def test_replay_primitive_and_aggregate_drift(operands, tmp_path):
    """SCENARIO-REPORT-9637-BUDGET: sealed runtime receipts cannot be rehashed into a win."""
    work, measured, checks, coverage = operands
    evidence = tmp_path / "runtime.json"
    d.atomic_json(evidence, measured)
    measured["reference"] = d.methods.ref(evidence)
    log = tmp_path / "log"
    log.write_text("real fixture bytes")
    for check in checks:
        check.update(stdout_reference=d.methods.ref(log), stderr_reference=d.methods.ref(log))
    work["code_references"] = [d.methods.ref(Path(__file__))]
    value = runner.build(work, measured, checks, coverage, {}, 0)
    path = tmp_path / "artifact.json"
    d.atomic_json(path, value)
    assert runner.replay(path)["passed"]
    value["shard_feasible_score"] = 0
    d.atomic_json(path, value)
    assert runner.replay(path)["error"] == "reduction_drift"
    value["work"]["code_references"][0]["sha256"] = "wrong"
    d.atomic_json(path, value)
    assert runner.replay(path)["error"] == "code_drift"
    path.write_text("invalid JSON")
    assert not runner.replay(path)["passed"]


def test_main_routes_and_publication(operands, tmp_path, monkeypatch):
    """REQ-REPORT-9637-BUDGET: actual orchestration keeps health after current checks."""
    work, measured, checks, coverage = operands
    monkeypatch.setattr(runner.d, "inspect", lambda root: deepcopy(work))
    monkeypatch.setattr(runner, "qualify", lambda raw: (checks, coverage))
    monkeypatch.setattr(runner, "replay", lambda path: dict(passed=path.name != "bad"))
    monkeypatch.setattr(runtime, "worker", lambda work, raw: None)
    calls = []

    def run(name, argv, logs, **kw):
        calls.append(name)
        if name == "measurement":
            d.atomic_json(Path(argv[-1]) / "runtime.json", measured)
        return dict(name=name, argv=argv, passed=True, timed_out=False, exit_code=0)

    monkeypatch.setattr(runner, "run", run)
    published = []

    def publish(output, value, validate):
        d.atomic_json(output, value)
        assert validate(output)["passed"]
        published.append(value)
        return dict(passed=True)

    monkeypatch.setattr(runner, "publish_primary", publish)
    assert runner.main(["--date", "wrong"]) == 1
    assert runner.main(["--replay", str(tmp_path / "good")]) == 0
    assert runner.main(["--replay", str(tmp_path / "bad")]) == 1
    target = tmp_path / "worker"
    target.mkdir()
    d.atomic_json(target / "work.json", work)
    assert runner.main(["--worker", str(target)]) == 0
    assert runner.main(["--output", str(tmp_path / "primary.json")]) == 0
    assert calls == ["measurement", "repository_health", "adversarial", "strict_rows"]
    assert published[-1]["health_run"]["affects_gate"] is False
    work["checks"][0]["passed"] = False
    assert runner.main(["--output", str(tmp_path / "blocked.json")]) == 0
    assert published[-1]["inference_substrate_class"] == "blocked_no_run"


def test_strict_fields_do_not_accept_boolean_one(tmp_path, monkeypatch):
    """REQ-REPORT-9637-RUNTIME: exact source hashes do not excuse missing gate operands."""
    path = tmp_path / "input.json"
    d.atomic_json(path, dict(ready=True))
    monkeypatch.setattr(d, "INPUTS", [(str(path), d.sha256_file(path), "ready")])
    result = d.inspect(tmp_path)
    assert result["checks"][1]["observed"] is True and not result["checks"][1]["passed"]
    d.atomic_json(path, {})
    monkeypatch.setattr(d, "INPUTS", [(str(path), d.sha256_file(path), "ready")])
    assert d.inspect(tmp_path)["checks"][1]["observed"] == "missing_field"
