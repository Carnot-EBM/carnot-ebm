"""REQ-REPORT-9687: qualify current code without treating fixtures as model work."""

from copy import deepcopy
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from carnot.inference import qwen35_single_pass_parity_9687 as native
from carnot.reporting import qwen35_single_pass_parity_9687 as d


class Model:
    """Causal fixture lets tests detect indexing and eval-call mistakes cheaply."""

    def __init__(self, **kwargs):
        self.metadata = {"general.architecture": "qwen35"}
        self._ctx = SimpleNamespace(ctx=1)
        self.scores = np.zeros((2048, 256), dtype=np.float32)
        self.calls = []
        self.reset()

    def reset(self):
        self.n_tokens = 0

    def eval(self, tokens):
        self.calls.append(list(tokens))
        for token in tokens:
            self.scores[self.n_tokens] = np.sin(np.arange(256) + token) * 2
            self.n_tokens += 1

    def close(self):
        pass


class Lease:
    """A fixture lease records phases without granting real GPU ownership."""

    def __init__(self):
        self.document = dict(phase="acquired")

    @classmethod
    def acquire(cls, **kwargs):
        assert kwargs["task_id"] == d.TASK
        return cls()

    def transition(self, phase, **kwargs):
        self.document["phase"] = phase

    def owner_receipt(self):
        return dict(fixture=True)

    def release(self):
        return dict(released=True)

    def close(self):
        pass


@pytest.fixture
def fixture(monkeypatch, tmp_path):
    import sys

    binding = SimpleNamespace(
        Llama=Model,
        LLAMA_SPLIT_MODE_NONE=0,
        llama_get_memory=lambda ctx: 1,
        llama_memory_clear=lambda mem, clear: None,
    )
    monkeypatch.setitem(sys.modules, "llama_cpp", binding)
    monkeypatch.setattr(native, "GpuLease", Lease)
    monkeypatch.setattr(
        native, "gpu_state", lambda: dict(uuid="fixture", used_mb=2000, free_mb=22000, index=0)
    )
    monkeypatch.setattr(native, "prepare", lambda model, row: row["prepared"])
    model_path = tmp_path / "fixture.gguf"
    model_path.write_bytes(b"fixture, not real inference")
    pilot = [
        dict(
            unit_id=f"u{i}",
            qid=f"q{i}",
            prepared=dict(prefix_tokens=[1, 2], answer_tokens=[3 + j % 200 for j in range(n - 1)]),
        )
        for i, n in enumerate(d.EXPECTED)
    ]
    work = dict(
        pilot=pilot,
        expected_tokens=d.EXPECTED,
        answer_tokens=[p["prepared"]["answer_tokens"] for p in pilot],
        model=dict(model_path=str(model_path), sha256=d.sha256_file(model_path)),
        native_libraries=[],
        sources=[],
        checks=[dict(check="fixture", passed=True)],
        code_references=[],
    )
    return binding, work


def receipt(name, argv, logs, **kwargs):
    logs.mkdir(parents=True, exist_ok=True)
    out, err = logs / (name + ".out"), logs / (name + ".err")
    out.write_text("{}")
    err.write_text("")
    return dict(
        name=name,
        argv=argv,
        passed=True,
        exit_code=0,
        timed_out=False,
        stdout_reference=d.ref(out),
        stderr_reference=d.ref(err),
    )


def coverage():
    return dict(
        raw="/tmp/fixture",
        percent=100.0,
        complete=True,
        files=[dict(path=p, statements=1, missing=[], excluded=[]) for p in d.OWNED],
    )


def mock_run(monkeypatch):
    def run(name, argv, logs, **kwargs):
        if "--worker" in argv:
            child = Path(argv[argv.index("--worker") + 1])
            assert d.main(["--worker", str(child)]) == 0
        return receipt(name, argv, logs, **kwargs)

    monkeypatch.setattr(d, "run", run)


def test_forward_single_call_and_cliff():
    """SCENARIO-REPORT-9687-CAUSAL: only the explicit contrast splits eval."""
    binding = SimpleNamespace(
        llama_get_memory=lambda ctx: 1, llama_memory_clear=lambda mem, clear: None
    )
    model = Model()
    a = native.forward(model, list(range(143)), binding)
    assert len(model.calls) == 1
    b = native.forward(model, list(range(143)), binding, chunk=128)
    assert len(model.calls) == 3
    assert np.array_equal(a, b)
    with pytest.raises(ValueError):
        native.forward(model, [], binding)
    model.scores[:] = np.nan
    model.eval = lambda tokens: None
    with pytest.raises(ValueError):
        native.forward(model, [1], binding)


def test_metrics_and_constant_correlations():
    """SCENARIO-REPORT-9687-METRICS: honest precision deltas and constant applicability."""
    rng = np.random.default_rng(4)
    z = rng.normal(size=(7, 80))
    row = d.compare(z, z + 0.01, list(range(7)))
    assert row["top1_token_agreement_rate"] == 1
    assert row["mean_abs_delta_nll"] < 1e-12
    assert row["correlations"]["nll"]["pearson"] > 0.999
    assert row["max_abs_delta_marginal_energy"] == pytest.approx(0.01)
    assert d.compare(z, z)["raw_parity"]
    constant = d.correlate([1, 1], [2, 2])
    assert constant["status"] == "constant_not_applicable"
    assert d.correlate([1, 1], [1, 2])["status"] == "constant_mismatch"
    with pytest.raises(ValueError):
        d.compare(z, z[:2])
    with pytest.raises(ValueError):
        d.compare(z, z * np.nan)


def test_authority_and_byte_drift(monkeypatch, tmp_path):
    """SCENARIO-REPORT-9687-AUTHORITY: source and token evidence fail closed."""
    source = dict(
        work=dict(
            pilot=[dict(unit_id=f"u{i}", qid=f"q{i}") for i in range(6)],
            expected_tokens=d.EXPECTED,
            answer_tokens=[[1]] * 6,
            model={},
            native_libraries=[],
        )
    )
    contract = dict(
        contract_ready_score=1,
        source_ready_score=1,
        v815_validation_retained_score=1,
        gate_policy=d.POLICY,
    )
    monkeypatch.setattr(d, "authenticated", lambda r: contract if "9686" in r["path"] else source)
    monkeypatch.setattr(
        d,
        "ref",
        lambda p: dict(
            path=str(p), sha256=d.REDUCER_PIN if p.name == "logit_methods_9126.py" else "fixture"
        ),
    )
    work = d.inspect(tmp_path)
    assert all(c["passed"] for c in work["checks"])
    contract["source_ready_score"] = True
    source["work"]["expected_tokens"] = [1]
    assert not all(c["passed"] for c in d.inspect(tmp_path)["checks"])


def test_matrix_selection_and_verdicts(fixture, monkeypatch, tmp_path):
    """SCENARIO-REPORT-9687-PUBLICATION: live null never uses blocked naming."""
    _, work = fixture
    mock_run(monkeypatch)
    measured = d.measure(work, tmp_path / "measured")
    recommendation = d.choose(measured)
    assert recommendation["mode"] == "single_pass_unchunked_n1024"
    assert recommendation["kernel_mode"] == "cuda_cublas_fp32"
    assert len(measured["same_length_causal_rows"]) == 9
    assert len(measured["chunk128_cliff_contrast_rows"]) == 3
    assert len(measured["cpu_reference_summary"]) == 6
    checks = [receipt(n, [], tmp_path / "checks") for n in d.REQUIRED]
    health = dict(
        ran=["historical"],
        passed=[],
        failed=["old"],
        timeouts=["old"],
        wall_time_s=0.0,
        affects_gate=False,
    )
    value = d.build(work, measured, checks, coverage(), health, 1.0)
    assert value["diagnosis_ready_score"] == 1
    assert value["honest_verdict"] == "complete_positive_qwen35_single_pass_parity"
    assert value["inference_substrate_class"] == "model_load_no_generation"
    for missing in [[], checks[:-1]]:
        null = d.build(work, measured, missing, coverage(), health, 1.0)
        assert null["diagnosis_ready_score"] == 0
        assert null["honest_verdict"] == "complete_null_qwen35_single_pass_parity"
        assert null["verdict_class"] == "null"
        assert null["inference_substrate_class"] == "model_load_no_generation"
    broken = deepcopy(measured)
    broken["same_length_causal_rows"][0]["raw_parity"] = False
    broken["same_length_causal_rows"][3]["raw_parity"] = False
    broken["same_length_causal_rows"][6]["raw_parity"] = False
    assert d.choose(broken)["mode"] == "null_unverified"
    for field in ["repeat", "cross_prompt"]:
        broken = deepcopy(measured)
        broken["rows"] = [r for r in broken["rows"] if r["kind"] != field]
        assert d.choose(broken)["mode"] == "null_unverified"
    broken = deepcopy(measured)
    broken["cpu_reference_summary"][2]["mean_abs_delta_nll"] = 0.1
    assert d.choose(broken)["kernel_mode"] != "cuda_cublas_fp32"
    broken = deepcopy(measured)
    broken["vram_envelope_summary"]["passed"] = False
    assert d.choose(broken)["mode"] == "null_unverified"
    assert not d.build(work, measured, checks, dict(coverage(), percent=99.0), health, 1.0)[
        "required_checks_passed"
    ]


def test_worker_failure_and_telemetry(fixture, monkeypatch, tmp_path):
    """SCENARIO-REPORT-9687-AUTHORITY: native failures preserve actual receipts."""
    binding, work = fixture
    for failure in ["load", "tokens", "forward"]:
        with monkeypatch.context() as patch:
            if failure == "load":

                def fail(**kwargs):
                    raise RuntimeError("load failed")

                patch.setattr(binding, "Llama", fail)
            elif failure == "tokens":
                patch.setattr(
                    native, "prepare", lambda *args: dict(prefix_tokens=[1], answer_tokens=[2])
                )
            else:
                patch.setattr(
                    native,
                    "forward",
                    lambda *args, **kwargs: (_ for _ in ()).throw(RuntimeError("forward failed")),
                )
            result = native.worker(
                work, dict(kind="gpu", kernel_mode="cuda_default", env_vars={}), tmp_path / failure
            )
            assert result["error"]
            assert result["current_work_receipt"]["invocation_counts"]["model_loads_attempted"] == 1
            assert result["lease_release"]["released"]
    monkeypatch.setattr(native, "gpu_state", lambda: (_ for _ in ()).throw(FileNotFoundError()))
    assert native.telemetry()["status"] == "unavailable"


def test_measure_preconditions_and_missing_workers(fixture, monkeypatch, tmp_path):
    """SCENARIO-REPORT-9687-AUTHORITY: no native bytes or outputs means no recommendation."""
    _, work = fixture
    monkeypatch.setattr(d, "run", receipt)
    assert d.choose(d.measure(work, tmp_path / "absent"))["mode"] == "null_unverified"
    work["model"]["sha256"] = "wrong"
    with pytest.raises(ValueError, match="hash_drift"):
        d.measure(work, tmp_path)
    work["model"]["sha256"] = d.sha256_file(Path(work["model"]["model_path"]))
    work["native_libraries"] = [dict(path=work["model"]["model_path"], sha256="wrong")]
    with pytest.raises(ValueError, match="hash_drift"):
        d.measure(work, tmp_path)


def test_qualification_and_cli(fixture, monkeypatch, tmp_path):
    """SCENARIO-REPORT-9687-PUBLICATION: scope includes every direct importer."""
    monkeypatch.setattr(d, "run", receipt)
    monkeypatch.setattr(d, "owned_coverage", lambda raw: coverage())
    monkeypatch.setattr(d, "ROOT", tmp_path)
    tests = tmp_path / "tests/python"
    tests.mkdir(parents=True)
    (tests / "test_consumer.py").write_text("import qwen35_single_pass_parity_9687")
    checks, cov = d.qualify(tmp_path / "qualify")
    assert [c["name"] for c in checks] == d.REQUIRED[:-1]
    assert "tests/python/test_consumer.py" in checks[0]["argv"]
    assert cov["complete"]
    assert d.main(["--date", "20261130"]) == 1


def test_main_publication_and_cold_replay(fixture, monkeypatch, tmp_path):
    """SCENARIO-REPORT-9687-PUBLICATION: cold claims reconstruct from authenticated arrays."""
    _, work = fixture
    mock_run(monkeypatch)
    monkeypatch.setattr(d, "inspect", lambda root: deepcopy(work))
    monkeypatch.setattr(
        d,
        "qualify",
        lambda raw: ([receipt(n, [], raw / "checks") for n in d.REQUIRED[:-1]], coverage()),
    )
    monkeypatch.setattr(d, "owned_coverage", lambda raw: coverage())
    out = tmp_path / (d.NAME + ".json")
    assert d.main(["--output", str(out)]) == 0
    assert d.replay(out)["passed"]
    assert d.main(["--replay", str(out)]) == 0
    value = json.loads(out.read_bytes())
    changed = deepcopy(value)
    changed["diagnosis_ready_score"] = 0
    d.atomic_json(out, changed)
    assert not d.replay(out)["passed"]
    assert d.main(["--replay", str(out)]) == 1
    d.atomic_json(out, value)
    work["checks"][0]["passed"] = False
    assert not d.replay(out)["passed"]
    blocked = tmp_path / "blocked" / out.name
    assert d.main(["--output", str(blocked)]) == 0
    blocked_value = json.loads(blocked.read_bytes())
    assert blocked_value["honest_verdict"] == "blocked_precondition_failed"
    assert blocked_value["inference_substrate_class"] == "blocked_no_run"


def test_script_bootstrap(monkeypatch):
    """SCENARIO-REPORT-9687-PUBLICATION: the real entry point returns runner status."""
    import runpy

    monkeypatch.setattr(d, "main", lambda: 7)
    with pytest.raises(SystemExit) as error:
        runpy.run_path(str(d.ROOT / d.CLI), run_name="__main__")
    assert error.value.code == 7


def test_replay_rejects_inner_corruption(fixture, monkeypatch, tmp_path):
    """SCENARIO-REPORT-9687-PUBLICATION: resealing JSON cannot hide changed evidence."""
    _, work = fixture
    mock_run(monkeypatch)
    monkeypatch.setattr(d, "inspect", lambda root: work)
    monkeypatch.setattr(d, "owned_coverage", lambda raw: coverage())
    runtime = d.measure(work, tmp_path / "measured")
    checks = [receipt(n, [], tmp_path / "checks") for n in d.REQUIRED]
    value = d.build(work, runtime, checks, coverage(), dict(affects_gate=False), 1.0)
    path = tmp_path / "artifact.json"
    d.atomic_json(path, value)
    assert d.replay(path)["passed"]
    runtime_path = Path(runtime["reference"]["path"])
    original = runtime_path.read_bytes()
    for mutation in ["worker", "array", "record", "row", "envelope_bytes", "envelope_reduction"]:
        changed = json.loads(original)
        if mutation == "worker":
            changed["workers"][0]["result"]["error"] = "tampered"
        elif mutation == "array":
            changed["records"][0]["logits"]["sha256"] = "wrong"
        elif mutation == "record":
            changed["records"][0]["tokens"] = [999]
        elif mutation == "row":
            changed["rows"][0]["max_abs_logit_error"] = 12.0
        elif mutation == "envelope_bytes":
            changed["vram_envelope_summary"]["logits"]["sha256"] = "wrong"
        else:
            changed["vram_envelope_summary"]["statistics"]["token_count"] = 7
        d.atomic_json(runtime_path, changed)
        value["runtime_reference"] = d.ref(runtime_path)
        d.atomic_json(path, value)
        assert not d.replay(path)["passed"], mutation
    runtime_path.write_bytes(original)
    value["runtime_reference"] = d.ref(runtime_path)
    d.atomic_json(path, value)
    monkeypatch.setattr(d, "owned_coverage", lambda raw: dict(coverage(), percent=99.0))
    assert "coverage_drift" in d.replay(path)["error"]
    monkeypatch.setattr(d, "owned_coverage", lambda raw: coverage())
    Path(checks[0]["stdout_reference"]["path"]).write_text("changed")
    assert "validation_log_drift" in d.replay(path)["error"]


def test_coverage_reader_budget_and_heartbeat(fixture, monkeypatch, tmp_path):
    """SCENARIO-REPORT-9687-PUBLICATION: exercise supervision without elapsed-time gates."""
    from itertools import count
    import time

    _, work = fixture
    monkeypatch.setattr(
        d.qualification,
        "coverage_result",
        lambda raw: coverage() if d.qualification.OWNED == d.OWNED else None,
    )
    assert d.owned_coverage(tmp_path)["complete"]
    ticks = iter([0.0, 4000.0, 4000.0, 4000.0, 4000.0, 4000.0, 4000.0])
    with monkeypatch.context() as patch:
        patch.setattr(d, "time", SimpleNamespace(monotonic=lambda: next(ticks)))
        measured = d.measure(work, tmp_path / "budget")
        assert not measured["workers"]
    ticks = count(0.0, 61.0)
    monkeypatch.setattr(
        native,
        "time",
        SimpleNamespace(monotonic=lambda: next(ticks), monotonic_ns=time.monotonic_ns),
    )
    result = native.worker(
        work, dict(kind="cpu", kernel_mode="cpu", env_vars={}), tmp_path / "heartbeat"
    )
    assert result["error"] is None


def test_publication_failures(monkeypatch, tmp_path):
    """SCENARIO-REPORT-9687-PUBLICATION: failed checks and oversized primaries never publish."""
    monkeypatch.setattr(d, "replay", lambda path: dict(passed=True))
    monkeypatch.setattr(d, "run", lambda *args, **kwargs: dict(passed=False))
    value = dict(phase_timings_s={}, duration_s=1.0)
    with pytest.raises(ValueError, match="preflight_failed"):
        d.publish(tmp_path / (d.NAME + ".json"), value, tmp_path)
    monkeypatch.setattr(d, "run", receipt)
    value["padding"] = "x" * 10_000_000
    with pytest.raises(ValueError, match="primary_too_large"):
        d.publish(tmp_path / (d.NAME + ".json"), value, tmp_path)


def test_substrate_verdict_discipline(fixture, monkeypatch, tmp_path):
    """SCENARIO-REPORT-9687-PUBLICATION: generic verifier accepts positive and null live work."""
    from scripts.adversarial_verify import check_substrate_class

    _, work = fixture
    mock_run(monkeypatch)
    runtime = d.measure(work, tmp_path / "measured")
    checks = [receipt(n, [], tmp_path / "checks") for n in d.REQUIRED]
    for gates in [checks, []]:
        value = d.build(work, runtime, gates, coverage(), dict(affects_gate=False), 100.0)
        flags = []
        check_substrate_class(value, flags)
        assert not any(f.kind == "SUBSTRATE_CLASS_MISMATCH" for f in flags)
    value["honest_verdict"] = "complete_blocked_invalid_legacy_name"
    flags = []
    check_substrate_class(value, flags)
    assert any(f.kind == "SUBSTRATE_CLASS_MISMATCH" for f in flags)


def test_terminated_worker_keeps_model_work(fixture, monkeypatch, tmp_path):
    """SCENARIO-REPORT-9687-PUBLICATION: a missing terminal receipt cannot erase a load."""
    import os
    import time

    _, work = fixture

    def terminate(name, argv, logs, **kwargs):
        child = Path(argv[argv.index("--worker") + 1])
        common = dict(
            call_id="1",
            operation="model_load",
            scope="current",
            transport="owned_runtime",
            run_id=child.name,
            owner_pid=os.getpid(),
        )
        d.atomic_json(
            child / "events.json",
            dict(
                events=[
                    dict(common, state="attempted", monotonic_ns=time.monotonic_ns()),
                    dict(common, state="completed", monotonic_ns=time.monotonic_ns()),
                ]
            ),
        )
        return dict(receipt(name, argv, logs), passed=False, timed_out=True, exit_code=-9)

    monkeypatch.setattr(d, "run", terminate)
    runtime = d.measure(work, tmp_path / "terminated")
    value = d.build(work, runtime, [], {}, dict(affects_gate=False), 1.0)
    assert value["inference_substrate_class"] == "model_load_no_generation"
    assert value["honest_verdict"] == "complete_null_qwen35_single_pass_parity"
    assert value["model_invocation_counts"]["model_loads_completed"] == 4


def test_same_length_swap_and_metric_bounds():
    """SCENARIO-REPORT-9687-CAUSAL: preserve length, change every future token."""
    tokens = [1, 2, 3, 4, 3]
    alt = native.swap_suffix(tokens, 2, [3, 4, 5])
    assert alt[:2] == tokens[:2] and len(alt) == len(tokens)
    assert all(a != b for a, b in zip(alt[2:], tokens[2:], strict=True))
    assert alt == native.swap_suffix(tokens, 2, [3, 4, 5])
    with pytest.raises(ValueError):
        native.swap_suffix(tokens, 2, [3])
    rng = np.random.default_rng(819)
    z = rng.normal(size=(32, 80))
    row = d.compare(z, z + 0.01, list(range(32)))
    assert d.cpu_aligned(row) and not row["raw_parity"]
    for key, value in [
        ("top1_token_agreement_rate", 0.94),
        ("mean_abs_delta_nll", 0.051),
        ("finite_float64_reductions", False),
    ]:
        assert not d.cpu_aligned(dict(row, **{key: value}))
    bad = deepcopy(row)
    bad["correlations"] = {}
    assert not d.cpu_aligned(bad)
    bad = deepcopy(row)
    bad["correlations"]["entropy"]["pearson"] = 0.98
    assert not d.cpu_aligned(bad)


def test_real_flags_and_fail_closed_controls(fixture, monkeypatch, tmp_path):
    """SCENARIO-REPORT-9687-AUTHORITY: compiled flags and architecture are checked."""
    binding, work = fixture
    library = tmp_path / "libggml-cuda.so"
    library.write_bytes(b"\0".join(k.encode() for k in d.ENV_KEYS) + b"\0")
    work["native_libraries"] = [d.ref(library)]
    assert d.verify_runtime_bytes(work)[-1]["check"] == "compiled_runtime_flags"
    library.write_bytes(b"absent")
    work["native_libraries"] = [d.ref(library)]
    with pytest.raises(ValueError, match="compiled_runtime_flag_missing"):
        d.verify_runtime_bytes(work)

    def wrong_arch(**kwargs):
        model = Model()
        model.metadata = {}
        return model

    monkeypatch.setattr(binding, "Llama", wrong_arch)
    result = native.worker(
        work, dict(kind="cpu", kernel_mode="cpu", env_vars={}), tmp_path / "arch"
    )
    assert "architecture_drift" in result["error"]


def test_separate_gates_and_env_receipts(fixture, monkeypatch, tmp_path):
    """SCENARIO-REPORT-9687-METRICS: bucket drift and suffix leakage are independent."""
    _, work = fixture
    mock_run(monkeypatch)
    runtime = d.measure(work, tmp_path / "matrix")
    assert len(runtime["cross_bucket_prefix_rows"]) == 9
    for worker in runtime["workers"]:
        job = worker["result"]["job"]
        if job["kernel_mode"] in ["cuda_cublas_fp32", "cuda_no_fusion_fp32"]:
            assert job["env_vars"]["GGML_CUDA_FORCE_CUBLAS_COMPUTE_32F"] == "1"
            assert job["env_vars"]["CUBLAS_WORKSPACE_CONFIG"] == ":4096:8"
        if job["kernel_mode"] == "cuda_no_fusion_fp32":
            assert job["env_vars"]["GGML_CUDA_DISABLE_FUSION"] == "1"
    for mode in d.MODES:
        changed = deepcopy(runtime)
        for row in changed["cross_bucket_prefix_rows"]:
            if row["kernel_mode"] == mode:
                row["mean_abs_delta_nll"] = 0.051
        assert not d.admissible(changed, mode)
    changed = deepcopy(runtime)
    changed["vram_envelope_summary"]["remaining_headroom_mb"] = 0
    assert d.choose(changed)["mode"] == "null_unverified"
    work["pre_existing_importers"] = ["tests/python/test_historical.py"]
    value = d.build(
        work,
        runtime,
        [receipt(n, [], tmp_path / "checks") for n in d.REQUIRED],
        coverage(),
        dict(affects_gate=False),
        1.0,
    )
    assert value["diagnosis_ready_score"] == 0
    model = Model()
    tokens = list(range(77))
    swapped = native.swap_suffix(tokens, 64, [88, 89])
    a = native.forward(
        model,
        tokens,
        SimpleNamespace(llama_get_memory=lambda c: 1, llama_memory_clear=lambda m, c: None),
    )
    b = native.forward(
        model,
        swapped,
        SimpleNamespace(llama_get_memory=lambda c: 1, llama_memory_clear=lambda m, c: None),
    )
    assert d.compare(a[:64], b[:64])["raw_parity"]
    b[0, 0] += 1
    assert not d.compare(a[:64], b[:64])["raw_parity"]
