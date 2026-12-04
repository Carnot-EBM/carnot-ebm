"""REQ-REPORT-9661: authenticate, measure and fail closed on unsupported numerics."""

from copy import deepcopy
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from carnot.reporting import qwen35_parity_diagnosis_9661 as d
from carnot.inference import qwen35_parity_diagnosis_9661 as runtime


def test_authority():
    """SCENARIO-REPORT-9661-AUTHORITY: producer bytes and label-blind pilot are frozen."""
    work = d.inspect(d.ROOT)
    assert len(work["pilot"]) == 6
    assert work["pilot"][0]["unit_id"] == "triviaqa_s00694__llama3-8b"
    assert all(
        set(r) == {"unit_id", "qid", "sibling", "question", "answer_text"} for r in work["pilot"]
    )
    assert work["expected_tokens"][:2] == [20, 77]
    assert all(r["passed"] for r in work["checks"])


def test_metrics():
    """SCENARIO-REPORT-9661-ABLATIONS: full-vocabulary and all frozen statistics agree."""
    z = np.array([[1.0, 2.0, -30.0], [3.0, 1.0, -40.0]])
    row = d.metrics(z, z.copy(), [1, 0])
    assert row["raw_parity"] and row["top1_token_agreement_rate"] == 1
    assert all(row[k] == 0 for k in d.DELTAS)
    shifted = d.metrics(z, z + 0.1, [1, 0])
    assert shifted["max_abs_delta_nll"] < 1e-12
    assert shifted["max_abs_delta_entropy"] < 1e-12
    assert shifted["max_abs_delta_marginal_energy"] == pytest.approx(0.1)
    assert shifted["max_abs_delta_spill"] < 1e-12
    assert not d.tight(shifted)
    with pytest.raises(ValueError):
        d.metrics(z, z[:1], [1, 0])
    with pytest.raises(ValueError):
        d.metrics(z, z * np.nan, [1, 0])


def evidence(drift=0.0):
    zero = d.metrics(np.zeros((2, 3)), np.zeros((2, 3)), [0, 1])
    records = []
    comparisons = []
    for chunk in [1, 64, 128]:
        key = f"c{chunk}"
        records.append(
            dict(
                id=key,
                unit_index=0,
                chunk_size=chunk,
                reset_method="memory_clear",
                env_vars={},
                llama_kwargs={"flash_attn": False, "n_ubatch": 128},
            )
        )
        comparisons.append(dict(zero, kind="cpu_reference", left=key, right="cpu1"))
        comparisons.append(dict(zero, kind="cpu_reference", left=key, right="cpu128"))
        comparisons.append(dict(zero, kind="cross_prompt", left=key, right=key + "cross"))
    comparisons.extend(
        [
            dict(zero, kind="chunk_parity", left="c1", right="c128"),
            dict(zero, kind="chunk_parity", left="c64", right="c128"),
        ]
    )
    if drift:
        comparisons[-2].update(raw_parity=False, max_abs_logit_error=drift)
    return records, comparisons


def test_recommendation_modes():
    """SCENARIO-REPORT-9661-VERDICT: each recommendation follows primitive deltas."""
    records, rows = evidence()
    assert d.choose(records, rows)["mode"] == "chunk128_exact_parity"
    records, rows = evidence(0.1)
    assert d.choose(records, rows)["mode"] == "chunk128_cpu_verified_bounded_drift"
    for row in rows:
        if row["kind"] == "cpu_reference" and row["left"] != "c1":
            row["max_abs_delta_nll"] = 0.5
    assert d.choose(records, rows)["mode"] == "serial_chunk1_cpu_verified"
    for row in rows:
        if row["kind"] == "cpu_reference":
            row["max_abs_delta_entropy"] = 0.5
    assert d.choose(records, rows)["mode"] == "blocked_unverified_numeric_divergence"
    assert d.choose([], [])["mode"] == "blocked_unverified_numeric_divergence"
    records, rows = evidence()
    rows = [r for r in rows if r["kind"] != "cross_prompt"]
    assert d.choose(records, rows)["mode"] == "blocked_unverified_numeric_divergence"


class Model:
    """Expose native reset and predecessor-index alignment without loading weights."""

    def __init__(self, **kwargs):
        self._ctx = SimpleNamespace(ctx=1, kv_cache_clear=lambda: None)
        self.scores = np.zeros((100, 256))
        self.reset()

    def reset(self):
        self.n_tokens = 0

    def eval(self, tokens):
        for token in tokens:
            self.scores[self.n_tokens] = np.arange(256) / 100 + token / 1000
            self.n_tokens += 1

    def tokenize(self, value, **kwargs):
        return list(value)

    def detokenize(self, value):
        return bytes(value)

    def close(self):
        pass


def test_forward_and_plan(monkeypatch):
    """SCENARIO-REPORT-9661-ABLATIONS: all requested geometries and native resets run."""
    binding = SimpleNamespace(
        llama_get_memory=lambda ctx: 2, llama_memory_clear=lambda mem, data: None
    )
    model = Model()
    value = dict(prefix_tokens=[1, 2], answer_tokens=[3, 4])
    for method in ["legacy", "memory_clear", "fresh"]:
        a = runtime.forward(model, value, 1, method, binding)
        b = runtime.forward(model, value, 128, method, binding)
        assert np.array_equal(a, b)
    assert len(runtime.plan("gpu")) == 18
    assert len(runtime.plan("cpu")) == 2
    assert {r["chunk_size"] for r in runtime.plan("gpu")} == {1, 2, 16, 64, 128}
    with pytest.raises(ValueError):
        runtime.forward(model, dict(prefix_tokens=[], answer_tokens=[]), 1, "memory_clear", binding)


class Lease:
    """Record owned phases while model fixtures run only on the CPU."""

    def __init__(self):
        self.document = {"phase": "acquired"}

    @classmethod
    def acquire(cls, **kwargs):
        assert kwargs["task_id"] == d.TASK
        return cls()

    def transition(self, phase, **kwargs):
        self.document["phase"] = phase

    def owner_receipt(self):
        return {"fixture": True}

    def release(self):
        return {"released": True}

    def close(self):
        pass


@pytest.fixture
def native(monkeypatch, tmp_path):
    import sys

    binding = SimpleNamespace(
        __file__=str(tmp_path / "llama_cpp/__init__.py"),
        Llama=Model,
        LLAMA_SPLIT_MODE_NONE=0,
        llama_get_memory=lambda ctx: 1,
        llama_memory_clear=lambda mem, data: None,
        _internals=SimpleNamespace(LlamaContext=SimpleNamespace(kv_cache_clear=Model.reset)),
    )
    monkeypatch.setitem(sys.modules, "llama_cpp", binding)
    monkeypatch.setattr(runtime, "GpuLease", Lease)
    original_plan = runtime.plan
    monkeypatch.setattr(
        runtime,
        "plan",
        lambda kind: [
            c
            for c in original_plan(kind)
            if kind == "cpu"
            or (c["n_ubatch"] == 128 and not c["flash_attn"] and c["chunk_size"] in (1, 64, 128))
        ],
    )
    monkeypatch.setattr(d.qualification, "coverage_result", lambda raw: coverage())
    calls = []

    def gpu():
        calls.append(1)
        return dict(
            index=0, uuid="GPU-fixture", used_mb=2000 if len(calls) % 3 == 2 else 0, free_mb=24000
        )

    monkeypatch.setattr(runtime, "gpu_state", gpu)
    model_file = tmp_path / "fixture.gguf"
    model_file.write_bytes(b"fixture bytes, never a model receipt")
    pilot = [
        dict(unit_id=f"u{i}", qid=f"q{i}", sibling="s", question="Q", answer_text="xy")
        for i in range(6)
    ]
    prepared = runtime.old.prepare(Model(), pilot[0])
    work = dict(
        pilot=pilot,
        sources=[],
        checks=[dict(check="fixture", passed=True)],
        code_references=[],
        model=dict(model_path=str(model_file), sha256=d.sha256_file(model_file)),
        expected_tokens=[len(prepared["prefix_tokens"]) + 1] * 6,
        answer_tokens=[prepared["answer_tokens"]] * 6,
    )
    return binding, work


def receipt(name, argv, logs, **kwargs):
    logs.mkdir(parents=True, exist_ok=True)
    stdout, stderr = logs / (name + ".out"), logs / (name + ".err")
    stdout.write_text("fixture check output")
    stderr.write_text("")
    return dict(
        name=name,
        argv=argv,
        passed=True,
        exit_code=0,
        timed_out=False,
        stdout_reference=d.ref(stdout),
        stderr_reference=d.ref(stderr),
    )


def mock_run(monkeypatch):
    def run(name, argv, logs, **kwargs):
        if "--worker" in argv:
            raw = Path(argv[argv.index("--worker") + 1])
            assert d.main(["--worker", str(raw)]) == 0
        return receipt(name, argv, logs, **kwargs)

    monkeypatch.setattr(d, "run", run)


def coverage():
    return dict(
        raw="/tmp/fixture-coverage",
        complete=True,
        percent=100.0,
        files=[dict(path=p, statements=1, missing=[], excluded=[]) for p in d.OWNED],
    )


def test_worker_and_measure(native, monkeypatch, tmp_path):
    """SCENARIO-REPORT-9661-ABLATIONS: real control flow covers every factor and six-unit confirmation."""
    _, work = native
    mock_run(monkeypatch)
    result = d.measure(work, tmp_path / "measured")
    assert result["recommended_runtime_config"]["mode"] == "chunk128_exact_parity"
    assert len(result["workers"]) == 2 * len(runtime.plan("gpu")) + 2
    assert all(w["result"]["blocker"] is None for w in result["workers"])
    assert {r["kind"] for r in result["rows"]} == {
        "repeat",
        "cross_prompt",
        "cpu_reference",
        "cpu_chunk_parity",
        "chunk_parity",
        "factor_ablation",
    }
    checks = [receipt(name, [], tmp_path / "validation") for name in d.REQUIRED]
    health = dict(
        ran=[], passed=[], failed=["old"], timeouts=["old"], wall_time_s=0.0, affects_gate=False
    )
    value = d.build(work, result, checks, coverage(), health, 1.0)
    assert value["diagnosis_ready_score"] == 1
    changed = deepcopy(checks)
    changed[0]["passed"] = False
    assert d.build(work, result, changed, coverage(), health, 1.0)["diagnosis_ready_score"] == 0
    assert d.build(work, result, [], coverage(), health, 1.0)["diagnosis_ready_score"] == 0
    broken = coverage()
    broken["files"][0]["excluded"] = [1]
    assert not d.build(work, result, checks, broken, health, 1.0)["required_checks_passed"]


@pytest.mark.parametrize("failure", ["load", "residency", "tokens", "forward"])
def test_worker_failure_receipts(native, monkeypatch, tmp_path, failure):
    """SCENARIO-REPORT-9661-ABLATIONS: failed operations remain attempted and never become model evidence."""
    binding, work = native
    if failure == "load":

        def fail(**kwargs):
            raise RuntimeError("load failed")

        monkeypatch.setattr(binding, "Llama", fail)
        # Source introspection must still succeed before the deliberate load failure.
        fail.reset = Model.reset
    if failure == "residency":
        monkeypatch.setattr(runtime, "gpu_state", lambda: dict(uuid="GPU-fixture", used_mb=0))
    if failure == "tokens":
        work["answer_tokens"][0] = [9]
    if failure == "forward":
        monkeypatch.setattr(
            runtime, "forward", lambda *args: (_ for _ in ()).throw(ValueError("forward failed"))
        )
    result = runtime.worker(
        work,
        dict(kind="gpu", env_vars={}, configurations=runtime.plan("gpu")[:1]),
        tmp_path / failure,
    )
    assert result["blocker"]
    assert result["current_work_receipt"]["invocation_counts"]["model_loads_attempted"] == 1
    assert result["lease_release"]["released"]


def test_measure_missing_workers(native, monkeypatch, tmp_path):
    """SCENARIO-REPORT-9661-VERDICT: absent subprocess outputs and wrong model bytes fail closed."""
    _, work = native
    monkeypatch.setattr(d, "run", receipt)
    result = d.measure(work, tmp_path)
    assert result["recommended_runtime_config"]["mode"] == "blocked_unverified_numeric_divergence"
    work["model"]["sha256"] = "sha256:wrong"
    with pytest.raises(ValueError, match="gguf_hash_drift"):
        d.measure(work, tmp_path)


def test_qualification_scope(monkeypatch, tmp_path):
    """SCENARIO-REPORT-9661-VERDICT: only owned files and every direct importer enter gates."""
    (tmp_path / "tests/python").mkdir(parents=True)
    (tmp_path / "tests/python/test_consumer.py").write_text("import qwen35_parity_diagnosis_9661")
    monkeypatch.setattr(d, "ROOT", tmp_path)
    monkeypatch.setattr(d, "run", receipt)
    monkeypatch.setattr(d.qualification, "coverage_result", lambda raw: coverage())
    checks, measured = d.qualify(tmp_path)
    assert [r["name"] for r in checks] == d.REQUIRED[:-1]
    assert "tests/python/test_consumer.py" in checks[0]["argv"]
    assert measured["percent"] == 100.0
    assert d.qualification.OWNED != d.OWNED


def test_main_and_cold_replay(native, monkeypatch, tmp_path):
    """SCENARIO-REPORT-9661-VERDICT: atomic publication and cold reconstruction reject evidence drift."""
    _, work = native
    mock_run(monkeypatch)
    monkeypatch.setattr(d, "inspect", lambda root: deepcopy(work))
    source_only = tmp_path / "source_only.json"
    d.atomic_json(source_only, dict(work=work))
    assert d.replay(source_only)["passed"]

    def qualify(raw):
        return [receipt(name, [], raw / "validation") for name in d.REQUIRED[:-1]], coverage()

    monkeypatch.setattr(d, "qualify", qualify)
    output = tmp_path / (d.NAME + ".json")
    assert d.main(["--output", str(output)]) == 0
    assert d.replay(output)["passed"]
    assert d.main(["--replay", str(output)]) == 0
    value = json.loads(output.read_bytes())
    original = deepcopy(value)
    value["diagnosis_ready_score"] = 0
    d.atomic_json(output, value)
    assert "headline_drift" in d.replay(output)["error"]
    d.atomic_json(output, original)
    work["checks"][0]["passed"] = False
    assert "authority_or_code_drift" in d.replay(output)["error"]
    assert d.main(["--replay", str(output)]) == 1
    with pytest.raises(ValueError, match="upstream_precondition_failed"):
        d.main(["--output", str(tmp_path / "other" / output.name)])
    assert d.main(["--date", "20261130"]) == 1
    work["checks"][0]["passed"] = True
    raw = Path(original["runtime_reference"]["path"]).parent
    assert d.main(["--resume", str(raw), "--output", str(output)]) == 0
    work["pilot"][0]["qid"] = "changed"
    with pytest.raises(ValueError, match="resume_source_drift"):
        d.main(["--resume", str(raw), "--output", str(output)])


def test_replay_corruption(native, monkeypatch, tmp_path):
    """SCENARIO-REPORT-9661-VERDICT: source, worker, array, row and validation bytes are authenticated."""
    _, work = native
    mock_run(monkeypatch)
    result = d.measure(work, tmp_path / "measured")
    monkeypatch.setattr(d, "inspect", lambda root: work)
    result["reference"] = d.ref(tmp_path / "measured/measurement.json")
    checks = [receipt(name, [], tmp_path / "checks") for name in d.REQUIRED]
    value = d.build(work, result, checks, coverage(), dict(affects_gate=False), 1.0)
    path = tmp_path / "artifact.json"
    d.atomic_json(path, value)
    assert d.replay(path)["passed"]
    # Mutations deliberately reseal the outer layer to exercise each inner boundary.
    runtime_path = Path(result["reference"]["path"])
    original = runtime_path.read_bytes()

    def reseal():
        value["runtime_reference"] = d.ref(runtime_path)
        d.atomic_json(path, value)

    for mutation, expected in [
        ("worker", "worker_drift"),
        ("array", "logit_bytes_drift"),
        ("row", "numeric_reduction_drift"),
    ]:
        changed = json.loads(original)
        if mutation == "worker":
            changed["workers"][0]["result"]["blocker"] = "tampered"
        elif mutation == "array":
            changed["records"][0]["logits"]["sha256"] = "wrong"
        else:
            changed["rows"][0]["max_abs_logit_error"] = 123.0
        d.atomic_json(runtime_path, changed)
        reseal()
        assert expected in d.replay(path)["error"]
    runtime_path.write_bytes(original)
    reseal()
    log = Path(checks[0]["stdout_reference"]["path"])
    log.write_text("changed")
    assert "validation_log_drift" in d.replay(path)["error"]
    with pytest.raises(ValueError, match="evidence_hash_drift"):
        d.authenticated(dict(path=str(log), sha256="wrong"))


def test_forward_heartbeat(monkeypatch):
    """SCENARIO-REPORT-9661-ABLATIONS: long native loops emit progress without timing assertions."""
    from itertools import count

    moments = count(0.0, 61.0)
    monkeypatch.setattr(runtime, "time", SimpleNamespace(monotonic=lambda: next(moments)))
    binding = SimpleNamespace(
        llama_get_memory=lambda ctx: 1, llama_memory_clear=lambda mem, data: None
    )
    assert runtime.forward(
        Model(), dict(prefix_tokens=[1], answer_tokens=[2, 3]), 1, "memory_clear", binding
    ).shape == (2, 256)


def test_cli_bootstrap(monkeypatch):
    """SCENARIO-REPORT-9661-VERDICT: the actual script bootstrap propagates runner exit codes."""
    import runpy

    monkeypatch.setattr(d, "main", lambda: 7)
    with pytest.raises(SystemExit) as caught:
        runpy.run_path(str(d.ROOT / d.CLI), run_name="__main__")
    assert caught.value.code == 7


def test_incomplete_pair_and_native_bytes(native, monkeypatch, tmp_path):
    """SCENARIO-REPORT-9661-VERDICT: missing geometry and changed native libraries cannot verify a path."""
    records, rows = evidence()
    assert (
        d.choose(records, [r for r in rows if r["left"] != "c64"])["mode"]
        == "blocked_unverified_numeric_divergence"
    )
    _, work = native
    work["native_libraries"] = [
        dict(work["model"], path=work["model"]["model_path"], sha256="wrong")
    ]
    with pytest.raises(ValueError, match="native_library_drift"):
        d.measure(work, tmp_path)
    work["native_libraries"] = []
    ticks = iter([0.0, 4000.0])
    monkeypatch.setattr(d, "time", SimpleNamespace(monotonic=lambda: next(ticks)))
    result = d.measure(work, tmp_path)
    assert not result["workers"]


def test_coverage_replay_drift(native, monkeypatch, tmp_path):
    """SCENARIO-REPORT-9661-VERDICT: even a resealed coverage headline must match the raw trace."""
    _, work = native
    mock_run(monkeypatch)
    result = d.measure(work, tmp_path / "measured")
    result["reference"] = d.ref(tmp_path / "measured/measurement.json")
    monkeypatch.setattr(d, "inspect", lambda root: work)
    checks = [receipt(name, [], tmp_path / "checks") for name in d.REQUIRED]
    value = d.build(work, result, checks, coverage(), dict(affects_gate=False), 1.0)
    value["owned_statement_coverage"]["percent"] = 99.0
    path = tmp_path / "artifact.json"
    d.atomic_json(path, value)
    assert "coverage_drift" in d.replay(path)["error"]


def test_publication_review_is_narrow(monkeypatch, tmp_path):
    """SCENARIO-REPORT-9661-VERDICT: mandatory measured-blocked naming cannot erase real work."""
    value = dict(
        experiment_id=9661,
        gate_policy=d.POLICY,
        honest_verdict="complete_blocked_qwen35_chunk_parity_diagnosis",
        verdict_class="blocked",
        diagnosis_ready_score=0,
        inference_substrate_class="model_load_no_generation",
        generated_tokens=0,
        required_checks_passed=True,
        ablation_summary=dict(complete=True),
        model_invocation_counts=dict(model_loads_completed=2, forward_calls_completed=2),
    )
    path = tmp_path / "candidate.json"
    d.atomic_json(path, value)
    checks = [receipt("adversarial", [], tmp_path), receipt("strict_rows", [], tmp_path)]
    checks[0]["passed"] = False
    flags = [
        dict(
            kind="SUBSTRATE_CLASS_MISMATCH",
            detail="inference_substrate_class=model_load_no_generation claims a model ran, but honest_verdict='complete_blocked_qwen35_chunk_parity_diagnosis' is a blocked_* verdict. Declare blocked_no_run when preconditions failed.",
        )
    ]
    stream = Path(checks[0]["stdout_reference"]["path"])
    d.atomic_json(stream, dict(reports=[dict(flags=flags)]))
    checks[0]["stdout_reference"] = d.ref(stream)
    monkeypatch.setattr(d, "replay", lambda path: dict(passed=True))
    assert d.publication_review(path, checks)["passed"]
    value["model_invocation_counts"]["forward_calls_completed"] = 0
    d.atomic_json(path, value)
    assert not d.publication_review(path, checks)["passed"]
    value["model_invocation_counts"]["forward_calls_completed"] = 2
    d.atomic_json(path, value)
    flags[0]["detail"] = "a different substrate mismatch"
    d.atomic_json(stream, dict(reports=[dict(flags=flags)]))
    checks[0]["stdout_reference"] = d.ref(stream)
    assert not d.publication_review(path, checks)["passed"]
    stream.write_text("invalid JSON")
    checks[0]["stdout_reference"] = d.ref(stream)
    assert not d.publication_review(path, checks)["passed"]
