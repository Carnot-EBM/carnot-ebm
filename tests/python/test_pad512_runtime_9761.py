"""REQ-REPORT-9761-AUTHORITY/EXACT/CPU/PUBLICATION: V825 local fixtures only."""

from copy import deepcopy
import json
from pathlib import Path
from types import SimpleNamespace
import sys

import numpy as np
import pytest

from carnot.reporting import pad512_runtime_9761 as d
from carnot.reporting import pad512_runtime_runner_9761 as r
from carnot.reporting import pad512_runtime_worker_9761 as w


@pytest.fixture
def work(tmp_path):
    """Keep fixture provenance independent of historical model modules."""
    model = tmp_path / "model.gguf"
    model.write_bytes(b"embedded tokenizer and weights")
    native = tmp_path / "libggml-cpu.so"
    native.write_bytes(b"native")
    units = [
        dict(unit_id=f"pilot-{i}", prefix_tokens=[0, 1], answer_tokens=[2, 1, 3, 0])
        for i in range(8)
    ]
    config = dict(env_vars=d.ENV, llama_kwargs=dict(model_path=str(model)), pad_length=512)
    return dict(
        model=dict(model_path=str(model), sha256=d.sha256_file(model)),
        native_libraries=[d.ref(native)],
        units=units,
        pad_token_id=4,
        config=config,
        source_references=[],
        historical_receipts={},
    )


def test_source_authentication(work, tmp_path, monkeypatch):
    """SCENARIO-REPORT-9761-AUTHORITY: changed native bytes fail admission."""
    old = dict(
        work=work,
        qualified_runtime_config_pad256=work["config"],
        qualified_runtime_config_pad1024=work["config"],
        runtime_determinism_ready_score=1,
        pad1024_ready_score=1,
    )
    p = tmp_path / d.UPSTREAM
    p.parent.mkdir(parents=True)
    d.atomic_json(p, old)
    monkeypatch.setattr(d, "PIN", d.sha256_file(p))
    actual = d.source(tmp_path)
    assert actual["config"]["llama_kwargs"]["n_batch"] == 512
    assert actual["embedded_tokenizer"]["sha256"] == work["model"]["sha256"]
    Path(work["native_libraries"][0]["path"]).write_bytes(b"drift")
    with pytest.raises(ValueError, match="drift"):
        d.source(tmp_path)
    p.write_text("{}")
    with pytest.raises(ValueError, match="hash_mismatch"):
        d.source(tmp_path)


def test_exact_majority_and_statistics(tmp_path):
    """SCENARIO-REPORT-9761-EXACT: corruption and nonfinite values fail."""
    assert d.majority(["bad", "ok", "ok"])["glitch_indices"] == [0]
    with pytest.raises(ValueError, match="empty"):
        d.majority([])
    z = np.array([[0.0, 1.0, 2.0, 3.0], [1.0, 6.0, 0.0, 2.0], [3.0, 0.0, 1.0, 2.0]])
    assert d.exact(z, z.copy())["passed"]
    assert not d.exact(z, z + 1)["passed"]
    for other in [z[:1], z * np.nan]:
        with pytest.raises(ValueError, match="comparison"):
            d.exact(z, other)
    stats = d.statistics(z, [0, 1, 2])
    assert len(stats["spill"]) == 2
    assert d.alignment(z, z, [0, 1, 2])["passed"]
    assert d.correlation([1, 1], [1, 1])["pearson"] is None
    assert not d.aligned({})
    assert not d.controls([], 6)
    path = tmp_path / "array.npy"
    np.save(path, z)
    assert np.array_equal(d.authenticated(d.ref(path)), z)
    assert d.vector_hash(z) == d.vector_hash(z.copy())


def test_cpu_isolation():
    """SCENARIO-REPORT-9761-CPU: backend logs are mandatory evidence."""
    cfg = dict(env_vars={"CUDA_VISIBLE_DEVICES": ""}, llama_kwargs={"n_gpu_layers": 0})
    assert d.isolation(cfg, "backend_ptrs.size() = 1")["cpu_only_verified"]
    for text in [
        "",
        "backend_ptrs.size() = 2",
        "backend_ptrs.size() = 1 CUDA0 compute buffer",
        "backend_ptrs.size() = 1 offloaded 1/2 layers",
    ]:
        assert not d.isolation(cfg, text)["cpu_only_verified"]


class FakeModel:
    def __init__(self, **kwargs):
        self.metadata = {"general.architecture": "qwen35"}
        self._ctx = SimpleNamespace(ctx=1)
        self.scores = np.empty((512, 5), dtype=np.float32)
        self.tokens = []
        self.closed = False

    def token_eos(self):
        return 4

    def n_vocab(self):
        return 5

    def reset(self):
        self.tokens.clear()

    def eval(self, tokens):
        self.tokens = tokens
        for i, token in enumerate(tokens):
            self.scores[i] = np.arange(5) * (i % 5 + 1) + token * np.array([1, 3, 0, 2, 1])

    def close(self):
        self.closed = True


@pytest.fixture
def native(monkeypatch):
    """Exercise real owned control flow with local native and lease boundaries."""
    binding = SimpleNamespace(
        Llama=FakeModel,
        llama_supports_gpu_offload=lambda: True,
        llama_get_memory=lambda ctx: ctx,
        llama_memory_clear=lambda *args: None,
    )
    monkeypatch.setitem(sys.modules, "llama_cpp", binding)
    for key in list(w.os.environ):
        if key.startswith(("CUDA_", "GGML_CUDA_")) or key == "CUBLAS_WORKSPACE_CONFIG":
            monkeypatch.delenv(key)
    for key, value in d.ENV.items():
        monkeypatch.setenv(key, value)
    lease = SimpleNamespace(
        document={"phase": "preflight"},
        release=lambda: {"released": True},
        close=lambda: None,
        heartbeat=lambda **kw: None,
    )

    def transition(phase, **kw):
        lease.document["phase"] = phase

    lease.transition = transition
    monkeypatch.setattr(w.GpuLease, "acquire", lambda **kw: lease)
    monkeypatch.setattr(
        w,
        "telemetry",
        lambda device: dict(status="measured", uuid="GPU-test", used_mb=100, free_mb=24000),
    )
    return binding


def test_worker_and_forward(work, tmp_path, native, monkeypatch):
    """SCENARIO-REPORT-9761-EXACT: AB/BA, fresh and CPU are independent jobs."""
    model = FakeModel()
    with pytest.raises(ValueError, match="length"):
        w.forward(model, [], 4, native)
    assert w.forward(model, [0, 1], 4, native).shape == (2, 5)
    for job in [
        dict(kind="gpu", process=0),
        dict(kind="gpu", process=1),
        dict(kind="gpu", process=2),
        dict(kind="fresh", unit_index=1, mode="unconditional"),
    ]:
        result = w.worker(work, job, tmp_path / str(job))
        assert result["error"] is None
        assert result["current_work_receipt"]["invocation_counts"]["forward_calls_completed"] > 0
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "")
    monkeypatch.delenv("GGML_CUDA_DISABLE_GRAPHS")
    monkeypatch.delenv("CUBLAS_WORKSPACE_CONFIG")
    assert w.worker(work, dict(kind="cpu"), tmp_path / "cpu")["error"] is None
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "2")
    assert "environment" in w.worker(work, dict(kind="gpu", process=0), tmp_path / "bad")["error"]


@pytest.fixture
def measured(work, tmp_path, native, monkeypatch):
    """Build a complete synthetic panel without importing old milestone fixtures."""
    jobs = [dict(kind="gpu", process=i) for i in range(3)] + [
        dict(kind="fresh", unit_index=i, mode=m) for i in range(6) for m in d.MODES
    ]
    runs = [w.worker(work, job, tmp_path / f"job-{j}") for j, job in enumerate(jobs)]
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "")
    monkeypatch.delenv("GGML_CUDA_DISABLE_GRAPHS")
    monkeypatch.delenv("CUBLAS_WORKSPACE_CONFIG")
    cpu = w.worker(work, dict(kind="cpu"), tmp_path / "cpu")
    cpu["cpu_isolation"] = d.isolation(cpu, "backend_ptrs.size() = 1")
    runs.append(cpu)
    return dict(runs=runs, errors=[])


def complete_checks():
    return [dict(name=name, passed=True) for name in d.REQUIRED]


def complete_coverage():
    return dict(percent_covered=100.0, missing=0, excluded=0, files=d.OWNED)


def test_reducer_gates_replay(work, measured, tmp_path):
    """SCENARIO-REPORT-9761-PUBLICATION: health cannot change current gates."""
    health = dict(
        ran=["old suite"],
        passed=[],
        failed=["old suite"],
        timeouts=[],
        wall_time_s=0.0,
        affects_gate=False,
    )
    value = d.build(work, measured, complete_checks(), complete_coverage(), health, 1.0, {})
    assert value["pad512_runtime_ready_score"] == value["dual_pass_isolation_ready_score"] == 1
    assert value["honest_verdict"] == "complete_positive_v825_pad512_runtime"
    assert len(value["cross_process_rows"]) == 36
    assert len(value["dual_pass_isolation_rows"]) == 48
    assert value["cpu_alignment_summary"]["answer_token_count"] == 42
    for changes in [
        dict(checks=[]),
        dict(covered={}),
        dict(runtime=dict(runs=[], errors=["deadline"])),
    ]:
        args = dict(
            work=work,
            runtime=measured,
            checks=complete_checks(),
            covered=complete_coverage(),
            health=health,
            duration=1.0,
            timings={},
        )
        args.update(changes)
        assert d.build(**args)["honest_verdict"] == "complete_null_v825_pad512_runtime"
    d.atomic_json(tmp_path / "runtime.json", measured)
    path = tmp_path / "artifact.json"
    r.publish(path, tmp_path, value)
    assert r.replay(path)["passed"]
    value["rows"][0]["passed"] = False
    r.publish(path, tmp_path, value)
    assert "reduction" in r.replay(path)["error"]
    value["reproducibility_checksum"] = "bad"
    d.atomic_json(path, value)
    assert "checksum" in r.replay(path)["error"]
    r.publish(path, tmp_path, value)
    Path(work["model"]["model_path"]).write_bytes(b"changed")
    # Source references are deliberately empty in this fixture; add a native pin.
    value["source_references"] = [
        dict(path=work["model"]["model_path"], sha256=work["model"]["sha256"])
    ]
    value.pop("reproducibility_checksum")
    r.publish(path, tmp_path, value)
    assert "evidence_hash" in r.replay(path)["error"]
    value["large"] = "x" * 10_000_000
    with pytest.raises(ValueError, match="large"):
        r.publish(path, tmp_path, value)


def test_measure(work, tmp_path, native, monkeypatch):
    """REQ-REPORT-9761-PUBLICATION: isolated child jobs retain failures and evidence."""

    def command(name, argv, raw, timeout):
        job = json.loads((raw / "job.json").read_bytes())
        for key in d.ENV:
            monkeypatch.delenv(key, raising=False)
        for key, val in ({"CUDA_VISIBLE_DEVICES": ""} if job["kind"] == "cpu" else d.ENV).items():
            monkeypatch.setenv(key, val)
        w.worker(work, job, raw)
        log = raw / "stderr"
        log.write_text("backend_ptrs.size() = 1")
        return dict(passed=True, stderr_reference=d.ref(log))

    monkeypatch.setattr(r, "command", command)
    runtime = r.measure(work, tmp_path / "measure")
    assert len(runtime["runs"]) == 16
    assert runtime["runs"][-1]["cpu_isolation"]["cpu_only_verified"]
    assert r.measure(work, tmp_path / "deadline", budget=0)["errors"] == ["measurement_deadline"]

    def failed(name, argv, raw, timeout):
        log = raw / "stderr"
        log.write_text("missing")
        return dict(passed=False, stderr_reference=d.ref(log))

    monkeypatch.setattr(r, "command", failed)
    assert all(run["error"] for run in r.measure(work, tmp_path / "failed")["runs"])


def test_runner_validation_health_main(work, measured, tmp_path, monkeypatch):
    """REQ-REPORT-9761-PUBLICATION: execute all CLI paths with local receipts."""

    def command(name, argv, raw, timeout):
        raw.mkdir(parents=True, exist_ok=True)
        log = raw / (name + ".log")
        log.write_text("FAILED historical::test_example\nE failure details\n")
        return dict(
            name=name,
            passed=True,
            argv=argv,
            timed_out=False,
            wall_time_s=0.0,
            stdout_reference=d.ref(log),
            stderr_reference=d.ref(log),
        )

    monkeypatch.setattr(r, "command", command)
    monkeypatch.setattr(r, "code_importers", lambda *args: [])
    monkeypatch.setattr(r, "owned_coverage", lambda raw: complete_coverage())
    checks, covered = r.qualify(tmp_path)
    assert len(checks) == 6 and covered["percent_covered"] == 100.0
    health = r.health_run(tmp_path)
    assert health["affects_gate"] is False and health["passed"]
    monkeypatch.setattr(r, "source", None, raising=False)
    monkeypatch.setattr(d, "source", lambda root: work)
    monkeypatch.setattr(r, "measure", lambda *args: measured)
    monkeypatch.setattr(r, "qualify", lambda raw: (checks.copy(), complete_coverage()))
    monkeypatch.setattr(r, "health_run", lambda raw: health)
    path = tmp_path / "final.json"
    assert r.main(["--output", str(path)]) == 0
    assert (
        json.loads(path.read_bytes())["honest_verdict"] == "complete_positive_v825_pad512_runtime"
    )
    assert r.main(["--replay", str(path)]) == 0
    assert r.main(["--replay", str(tmp_path / "absent.json")]) == 1
    assert r.main(["--date", "invalid"]) == 1
    child = tmp_path / "child"
    child.mkdir()
    d.atomic_json(child / "work.json", work)
    d.atomic_json(child / "job.json", dict(kind="cpu"))
    assert r.main(["--worker", str(child)]) == 0


def test_monitoring_native_failures(work, tmp_path, native, monkeypatch):
    """SCENARIO-REPORT-9761-CPU: absent telemetry and native faults stay explicit."""
    monkeypatch.setattr(w.subprocess, "check_output", lambda *args, **kw: "1, GPU-test, 123, 24000")
    # Restore the actual telemetry implementation hidden by the fixture.
    import importlib

    importlib.reload(w)
    assert w.telemetry(1)["status"] == "measured"

    def unavailable(*args, **kw):
        raise FileNotFoundError("no monitor")

    monkeypatch.setattr(w.subprocess, "check_output", unavailable)
    assert w.telemetry(1)["status"] == "unavailable"
    monkeypatch.setattr(w, "telemetry", lambda device: dict(status="unavailable"))
    assert (
        w.worker(
            work, dict(kind="fresh", unit_index=0, mode="conditional"), tmp_path / "unmonitored"
        )["error"]
        is None
    )
    model = FakeModel()
    model.n_vocab = lambda: 999
    with pytest.raises(ValueError, match="nonfinite_or_incomplete"):
        w.forward(model, [1], 4, native)

    class BadArchitecture(FakeModel):
        def __init__(self, **kwargs):
            super().__init__(**kwargs)
            self.metadata = {}

    monkeypatch.setattr(native, "Llama", BadArchitecture)
    assert "drift" in w.worker(work, dict(kind="gpu", process=2), tmp_path / "arch")["error"]

    def oom(**kwargs):
        raise RuntimeError("out of memory")

    monkeypatch.setattr(native, "Llama", oom)
    assert w.worker(work, dict(kind="gpu", process=2), tmp_path / "oom")["oom_count"] == 1
    monkeypatch.setattr(native, "llama_supports_gpu_offload", lambda: False)
    assert (
        "environment"
        in w.worker(work, dict(kind="gpu", process=2), tmp_path / "unsupported")["error"]
    )


def test_command_heartbeat_timeout(tmp_path, monkeypatch):
    """SCENARIO-REPORT-9761-PUBLICATION: safety deadlines kill whole child groups."""

    class Process:
        pid = 12345
        returncode = 0
        waits = 0

        def wait(self, timeout=None):
            self.waits += 1
            if self.waits == 1 and timeout is not None:
                raise r.subprocess.TimeoutExpired("fake", 1)
            return self.returncode

    monkeypatch.setattr(r.subprocess, "Popen", lambda *args, **kw: Process())
    assert r.command("normal", ["fake"], tmp_path, 100)["passed"]
    killed = []
    monkeypatch.setattr(r.os, "killpg", lambda *args: killed.append(args))
    assert r.command("timeout", ["fake"], tmp_path, 0)["timed_out"]
    assert killed == [(12345, r.signal.SIGKILL)]


def test_coverage_and_failed_health(tmp_path, monkeypatch):
    """REQ-REPORT-9761-PUBLICATION: coverage measures statements, never old modules."""
    (tmp_path / "coverage").write_bytes(b"coverage fixture")

    class Coverage:
        def __init__(self, **kwargs):
            pass

        def combine(self):
            pass

        def save(self):
            pass

        def load(self):
            pass

        def analysis2(self, path):
            return path, [1, 2], [], [], ""

    monkeypatch.setattr(r.coverage, "Coverage", Coverage)
    assert r.owned_coverage(tmp_path)["percent_covered"] == 100.0
    log = tmp_path / "failed.log"
    log.write_text("FAILED old::test\nERROR old\n")
    monkeypatch.setattr(
        r,
        "command",
        lambda *args: dict(
            argv=["pytest"],
            name="repository_health",
            passed=False,
            timed_out=True,
            wall_time_s=0.0,
            stdout_reference=d.ref(log),
            stderr_reference=d.ref(log),
        ),
    )
    value = r.health_run(tmp_path)
    assert value["failed"] and value["timeouts"] and value["failure_details"]


def test_standalone_cli(monkeypatch):
    """REQ-REPORT-9761-PUBLICATION: the launcher runs the V825 entry point."""
    import runpy

    monkeypatch.setattr(sys, "argv", [d.CLI, "--date", "invalid"])
    with pytest.raises(SystemExit) as status:
        runpy.run_path(str(d.ROOT / d.CLI), run_name="__main__")
    assert status.value.code == 1


def test_incomplete_panels_and_import_boundaries(work, measured):
    """SCENARIO-REPORT-9761-EXACT: partial processes fail without blocking publication."""
    broken = deepcopy(measured)
    broken["runs"][1]["records"].pop()
    broken["runs"][-1]["records"].clear()
    broken["runs"][3]["records"].clear()
    value = d.build(work, broken, complete_checks(), complete_coverage(), {}, 0.0, {})
    assert value["verdict_class"] == "null"
    assert value["pad512_runtime_ready_score"] == value["dual_pass_isolation_ready_score"] == 0
    import ast

    for path in [*d.OWNED, d.TEST]:
        for node in ast.walk(ast.parse((d.ROOT / path).read_text())):
            if isinstance(node, ast.Import | ast.ImportFrom):
                names = [alias.name for alias in node.names]
                if isinstance(node, ast.ImportFrom):
                    names.append(node.module or "")
                assert not any("v824" in name or "9748" in name for name in names)
