"""REQ-REPORT-9736: local controls for isolation, qualification and publication."""

from __future__ import annotations

import copy
import json
from pathlib import Path
import runpy
import sys
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest

from carnot.reporting import runtime_determinism_9736 as d
from carnot.reporting import runtime_determinism_runner_9736 as r
from carnot.reporting import runtime_determinism_worker_9736 as w


def work_fixture(tmp_path: Path) -> d.Json:
    """Small local vocabulary keeps controls independent of historical fixtures."""
    units = []
    for i, count in enumerate([7, 43, 67, 98, 110, 124, 1, 127, 128, 129]):
        units.append(
            dict(
                unit_id=f"unit-{i}",
                prefix_tokens=[1, 2, 3],
                answer_tokens=[4, 5, 6] * (count // 3) + [4, 5][: count % 3],
            )
        )
    model = tmp_path / "model.gguf"
    model.write_bytes(b"local fixture")
    return dict(
        model=dict(model_path=str(model), sha256=d.sha256_file(model)),
        native_libraries=[],
        units=units,
        pad_token_id=0,
        llama_kwargs=dict(model_path=str(model), n_gpu_layers=-1, n_threads=1),
        source_references=[d.ref(model)],
    )


def arrays(tokens: list[int], offset: float = 0.0) -> Any:
    rng = np.random.default_rng(42)
    return (
        rng.normal(size=(len(tokens), 16)) + np.arange(len(tokens))[:, None] * 0.03 + offset
    ).astype(np.float32)


def test_numerics_and_selection(tmp_path: Path) -> None:
    """SCENARIO-REPORT-9736-ALIGNMENT: finite bounds and deterministic choices."""
    work = work_fixture(tmp_path)
    ladder = d.ladder(work)
    assert len(ladder) == 5
    assert ladder[1]["env_vars"]["CUDA_LAUNCH_BLOCKING"] == "1"
    assert ladder[2]["cuda_device_index"] == 1
    assert "GGML_CUDA_FORCE_CUBLAS_COMPUTE_32F" not in ladder[2]["env_vars"]
    assert d.exact(arrays([1, 2]), arrays([1, 2]))["passed"]
    assert not d.exact(arrays([1, 2]), arrays([1, 2], 1))["passed"]
    with pytest.raises(ValueError):
        d.exact(np.array([[np.nan]]), np.array([[0.0]]))
    assert d.correlation([1, 1], [1, 1])["pearson"] is None
    rows = []
    for cfg in ladder:
        metric = d.alignment_metrics(arrays([4, 5, 6]), arrays([4, 5, 6]), [4, 5, 6])
        rows.append(
            dict(
                cfg,
                repeats_run=200,
                glitch_count=0,
                max_abs_logit_error=0.0,
                cpu_reference_rows=[dict(metric, unit_index=i) for i in range(2)],
            )
        )
    assert d.select(rows)["rung_id"] == ladder[2]["rung_id"]
    rows[2]["glitch_count"] = 1
    assert d.select(rows)["rung_id"] == ladder[0]["rung_id"]
    assert d.select([]) is None
    for row in rows:
        row["glitch_count"] = 1
    assert d.select(rows) is None
    assert not d.aligned({})
    assert d.classify(rows).startswith("inconclusive")
    rows[2]["glitch_count"] = rows[3]["glitch_count"] = rows[4]["glitch_count"] = 0
    assert "device" in d.classify(rows)
    rows[1]["glitch_count"] = 0
    assert "synchronization" in d.classify(rows)


class FakeLease:
    def __init__(self) -> None:
        self.document = dict(phase="acquired")

    @classmethod
    def acquire(cls, **kwargs: Any) -> Any:
        return cls()

    def transition(self, phase: str, **kwargs: Any) -> None:
        self.document["phase"] = phase

    def release(self) -> d.Json:
        return dict(released=True)

    def close(self) -> None:
        pass


class FakeModel:
    metadata = {"general.architecture": "qwen35"}
    _ctx = SimpleNamespace(ctx=1)

    def __init__(self, **kwargs: Any) -> None:
        self.scores = np.zeros((1024, 16), dtype=np.float32)

    def token_eos(self) -> int:
        return 0

    def n_vocab(self) -> int:
        return 16

    def reset(self) -> None:
        pass

    def eval(self, tokens: list[int]) -> None:
        self.scores = arrays(tokens)

    def close(self) -> None:
        pass


def native_fixture(monkeypatch: Any) -> None:
    binding = SimpleNamespace(
        Llama=FakeModel,
        llama_get_memory=lambda x: x,
        llama_memory_clear=lambda *a: None,
        llama_supports_gpu_offload=lambda: True,
    )
    monkeypatch.setitem(sys.modules, "llama_cpp", binding)
    monkeypatch.setattr(w, "GpuLease", FakeLease)
    monkeypatch.setattr(
        w,
        "telemetry",
        lambda device: dict(
            index=device,
            uuid=f"GPU-{device}",
            used_mb=17000,
            free_mb=20000,
            temperature_c=55,
            graphics_clock_mhz=1500,
            memory_clock_mhz=9500,
        ),
    )
    for key in list(__import__("os").environ):
        if key.startswith(("CUDA_", "GGML_CUDA_")) or key == "CUBLAS_WORKSPACE_CONFIG":
            monkeypatch.delenv(key)


def test_worker_and_forward(tmp_path: Path, monkeypatch: Any) -> None:
    """SCENARIO-REPORT-9736-ISOLATION: real worker control flow and cleanup."""
    native_fixture(monkeypatch)
    work = work_fixture(tmp_path)
    cfg = d.ladder(work)[2]
    for k, v in cfg["env_vars"].items():
        monkeypatch.setenv(k, v)
    for kind, pad in [("stress", 256), ("qualification", 256), ("pad1024", 1024)]:
        result = w.worker(work, dict(kind=kind, rung=cfg, pad_length=pad), tmp_path / kind)
        assert result["error"] is None
        assert result["lease_release"]["released"]
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "")
    for k in cfg["env_vars"]:
        if k != "CUDA_VISIBLE_DEVICES":
            monkeypatch.delenv(k)
    assert (
        w.worker(work, dict(kind="cpu", rung=cfg, pad_length=256), tmp_path / "cpu")["error"]
        is None
    )
    with pytest.raises(ValueError):
        w.forward(FakeModel(), [], 256, 0, sys.modules["llama_cpp"])
    model = FakeModel()
    monkeypatch.setattr(
        model, "eval", lambda tokens: setattr(model, "scores", np.full((256, 16), np.nan))
    )
    with pytest.raises(ValueError):
        w.forward(model, [1], 256, 0, sys.modules["llama_cpp"])
    assert w.worker(work, dict(kind="stress", rung=cfg, pad_length=256), tmp_path / "badenv")[
        "error"
    ]


def test_alignment_and_artifact(tmp_path: Path) -> None:
    """REQ-REPORT-9736-PUBLICATION: current gates and authenticated replay."""
    work = work_fixture(tmp_path)
    records = []
    for i, unit in enumerate(work["units"][:6]):
        tokens = unit["prefix_tokens"] + unit["answer_tokens"][:-1]
        path = tmp_path / f"logits-{i}.npy"
        np.save(path, arrays(tokens), allow_pickle=False)
        records.append(dict(unit_index=i, logits=d.ref(path)))
    rows, summary = d.summarize(records, records, work, 6)
    assert len(rows) == 6 and summary["passed"]
    assert summary["answer_token_count"] == 449
    assert not d.summarize([], [], work, 6)[1]["passed"]
    cfg = d.ladder(work)[2]
    stresses = [
        dict(
            c, repeats_run=200, glitch_count=0, max_abs_logit_error=0.0, cpu_reference_rows=rows[:2]
        )
        for c in d.ladder(work)
    ]
    controls = [dict(passed=True, bit_exact=True, max_abs_logit_error=0.0)]
    runtime = dict(
        stress_canary_rows=stresses,
        selected=cfg,
        cpu_reference_rows=rows,
        cpu_alignment_summary=summary,
        qualification=dict(
            records=records,
            repeat_rows=controls * 6,
            cross_rows=controls * 6,
            pad_rows=controls * 10,
            error=None,
        ),
        pad1024=dict(
            llama_kwargs=dict(cfg["llama_kwargs"], n_batch=1024, n_ubatch=1024, n_ctx=2048),
            env_vars=cfg["env_vars"],
            canary=dict(repeats_run=50, glitch_count=0, max_abs_logit_error=0.0),
            pad_rows=controls * 4,
            records=records[:2],
            error=None,
            oom_count=0,
            gpu_telemetry=[dict(free_mb=20000, used_mb=17000)],
        ),
        pad1024_cpu_summary=d.summarize(records[:2], records[:2], work, 2)[1],
        cpu_isolation=[dict(cpu_only_verified=True)] * 2,
        current_work_receipts=[],
        gpu_telemetry=[],
        phase_timings_s={},
    )
    checks = [dict(name=k, passed=True) for k in r.REQUIRED]
    covered = dict(percent_covered=100.0, missing=0, excluded=0, files=d.OWNED)
    health = dict(ran=[], passed=[], failed=["old"], timeouts=[], wall_time_s=0, affects_gate=False)
    value = d.build(work, runtime, checks, covered, health, 1.0, {})
    assert value["runtime_determinism_ready_score"] == value["pad1024_ready_score"] == 1
    assert value["verdict_class"] == "positive"
    runtime["pad1024"]["gpu_telemetry"][0]["free_mb"] = 1000
    assert d.build(work, runtime, checks, covered, health, 1, {})["pad1024_ready_score"] == 0
    runtime["stress_canary_rows"] = []
    assert d.build(work, runtime, checks, covered, health, 1, {})["honest_verdict"].startswith(
        "complete_null"
    )
    assert not d.build(work, runtime, [], {}, health, 1, {})["runtime_determinism_ready_score"]
    path = tmp_path / "artifact.json"
    runtime_ref = tmp_path / "runtime.json"
    d.atomic_json(runtime_ref, runtime)
    value = d.build(work, runtime, checks, covered, health, 1, {})
    value["runtime_reference_sidecar"] = d.ref(runtime_ref)
    value["reproducibility_checksum"] = d.canonical_hash(value)
    d.atomic_json(path, value)
    assert r.replay(path)["passed"]
    value["runtime_determinism_ready_score"] = 1
    value["reproducibility_checksum"] = d.canonical_hash(
        {k: v for k, v in value.items() if k != "reproducibility_checksum"}
    )
    d.atomic_json(path, value)
    assert not r.replay(path)["passed"]
    runtime_ref.write_text("{}")
    assert not r.replay(path)["passed"]


def test_command_cli_and_coverage(tmp_path: Path, monkeypatch: Any) -> None:
    """SCENARIO-REPORT-9736-PUBLICATION: genuine child commands and CLI paths."""
    assert r.command(
        "ok", [sys.executable, "-u", "-c", "print('[exp9736] local child')"], tmp_path, 30
    )["passed"]
    assert not r.command("fail", [sys.executable, "-c", "raise SystemExit(3)"], tmp_path, 30)[
        "passed"
    ]
    timeout = r.command(
        "timeout", [sys.executable, "-c", "import time;time.sleep(30)"], tmp_path, 0.01
    )
    assert timeout["timed_out"]
    assert r.main(["--date", "bad"]) == 1
    monkeypatch.setattr(r, "replay", lambda p: dict(passed=True))
    assert r.main(["--replay", str(tmp_path / "x")]) == 0
    work = work_fixture(tmp_path)
    d.atomic_json(tmp_path / "work.json", work)
    d.atomic_json(tmp_path / "job.json", {})
    monkeypatch.setattr(w, "worker", lambda *a: dict(error=None))
    assert r.main(["--worker", str(tmp_path)]) == 0
    monkeypatch.setattr(r, "main", lambda: 0)
    with pytest.raises(SystemExit) as error:
        runpy.run_path(str(d.ROOT / d.CLI), run_name="__main__")
    assert error.value.code == 0


def test_authority_and_shape_rejection(tmp_path: Path, monkeypatch: Any) -> None:
    """SCENARIO-REPORT-9736-ISOLATION: frozen bytes and panel identity are mandatory."""
    work = work_fixture(tmp_path)
    runtime_path = tmp_path / "native.json"
    cpu = tmp_path / "cpu.npy"
    np.save(cpu, arrays([4, 5, 6]), allow_pickle=False)
    runtime = dict(
        units=[
            dict(unit_id=u["unit_id"], prepared={k: v for k, v in u.items() if k != "unit_id"})
            for u in work["units"]
        ],
        cpu_records=[dict(logits=d.ref(cpu))],
        pad_token_id=0,
    )
    authority = dict(work=work, qualified_runtime_config=dict(llama_kwargs=work["llama_kwargs"]))

    def seal() -> None:
        d.atomic_json(runtime_path, runtime)
        authority["runtime_reference_sidecar"] = d.ref(runtime_path)
        d.atomic_json(tmp_path / "authority.json", authority)
        d.atomic_json(tmp_path / "forensic.json", {})
        monkeypatch.setattr(
            d, "PINS", {p: d.sha256_file(tmp_path / p) for p in ["authority.json", "forensic.json"]}
        )

    seal()
    assert len(d.source(tmp_path)["units"]) == 10
    runtime["units"] = runtime["units"][:2]
    seal()
    with pytest.raises(ValueError, match="panel"):
        d.source(tmp_path)
    Path(work["model"]["model_path"]).write_bytes(b"changed")
    with pytest.raises(ValueError, match="native"):
        d.source(tmp_path)
    with pytest.raises(ValueError, match="unit"):
        d.summarize([dict(unit_index=0)], [dict(unit_index=1)], work, 2)


def test_worker_failure_and_heartbeat(tmp_path: Path, monkeypatch: Any) -> None:
    """REQ-REPORT-9736-ISOLATION: errors retain receipts and clean lease release."""
    monkeypatch.setattr(
        w.subprocess,
        "check_output",
        lambda *a, **kw: "1, GPU-local, 17000, 7500, 55.25, 1500.5, 9500",
    )
    assert w.telemetry(1)["memory_clock_mhz"] == 9500
    assert w.telemetry(1)["temperature_c"] == 55.25
    native_fixture(monkeypatch)
    work = work_fixture(tmp_path)
    cfg = d.ladder(work)[0]
    for k, v in cfg["env_vars"].items():
        monkeypatch.setenv(k, v)

    class Event:
        def __init__(self) -> None:
            self.calls = 0

        def wait(self, seconds: int) -> bool:
            self.calls += 1
            return self.calls > 1

        def set(self) -> None:
            pass

    class Thread:
        def __init__(self, target: Any, **kw: Any) -> None:
            self.target = target

        def start(self) -> None:
            self.target()

        def join(self) -> None:
            pass

    monkeypatch.setattr(w.threading, "Event", Event)
    monkeypatch.setattr(w.threading, "Thread", Thread)
    monkeypatch.setattr(
        w, "telemetry", lambda device: dict(index=device, uuid="GPU-local", used_mb=4, free_mb=10)
    )
    assert (
        "vram"
        in w.worker(work, dict(kind="stress", rung=cfg, pad_length=256), tmp_path / "vram")["error"]
    )
    monkeypatch.setattr(
        w,
        "telemetry",
        lambda device: dict(index=device, uuid="GPU-local", used_mb=17000, free_mb=20000),
    )
    monkeypatch.setattr(FakeModel, "metadata", {})
    assert (
        "architecture"
        in w.worker(work, dict(kind="stress", rung=cfg, pad_length=256), tmp_path / "architecture")[
            "error"
        ]
    )
    monkeypatch.setattr(FakeModel, "metadata", {"general.architecture": "qwen35"})
    counter = [0]

    def faulty(*args: Any) -> Any:
        counter[0] += 1
        return arrays(args[1], counter[0] * 0.1)

    monkeypatch.setattr(w, "forward", faulty)
    result = w.worker(
        work, dict(kind="qualification", rung=cfg, pad_length=256), tmp_path / "glitch"
    )
    assert not result["repeat_rows"][0]["passed"]
    assert "logits" in result["repeat_rows"][0]


def test_measurement_orchestration(tmp_path: Path, monkeypatch: Any) -> None:
    """REQ-REPORT-9736-ALIGNMENT: five rungs precede both padding qualifications."""
    native_fixture(monkeypatch)
    work = work_fixture(tmp_path)
    calls = []

    def execute(name: str, argv: list[str], raw: Path, timeout: float) -> d.Json:
        child = Path(argv[-1])
        job = json.loads((child / "job.json").read_bytes())
        calls.append(job["kind"])
        for k in list(__import__("os").environ):
            if k.startswith(("CUDA_", "GGML_CUDA_")) or k == "CUBLAS_WORKSPACE_CONFIG":
                monkeypatch.delenv(k)
        for k, v in (
            dict(CUDA_VISIBLE_DEVICES="") if name == "cpu" else job["rung"]["env_vars"]
        ).items():
            monkeypatch.setenv(k, v)
        w.worker(work, job, child)
        stdout, stderr = child / "stdout", child / "stderr"
        stdout.write_text("fixture")
        stderr.write_text("n_backends = 1\n" if name == "cpu" else "offloaded 66/66 layers\n")
        return dict(
            name=name,
            passed=True,
            timed_out=False,
            wall_time_s=0,
            argv=argv,
            stdout_reference=d.ref(stdout),
            stderr_reference=d.ref(stderr),
        )

    monkeypatch.setattr(r, "command", execute)
    runtime = r.measure(work, tmp_path / "measure")
    assert len(runtime["stress_canary_rows"]) == 5
    assert runtime["cpu_alignment_summary"]["passed"]
    assert runtime["pad1024_cpu_summary"]["passed"]
    assert calls == [
        "cpu",
        "stress",
        "stress",
        "stress",
        "stress",
        "stress",
        "qualification",
        "pad1024",
        "cpu",
    ]
    monkeypatch.setattr(d, "select", lambda rows: None)
    assert "selected" not in r.measure(work, tmp_path / "null")
    monkeypatch.setattr(
        r,
        "command",
        lambda *a, **kw: dict(
            passed=False,
            stderr_reference=d.ref(tmp_path / "measure" / f"cpu-{d.RUNG_IDS[0]}-256" / "stderr"),
            wall_time_s=0,
        ),
    )
    result = r.measure(work, tmp_path / "failed")
    assert result["errors"]


def test_validation_and_main(tmp_path: Path, monkeypatch: Any) -> None:
    """SCENARIO-REPORT-9736-PUBLICATION: health stays separate from owned gates."""
    work = work_fixture(tmp_path)
    cov = __import__("coverage").Coverage(data_file=str(tmp_path / "coverage"), config_file=False)
    cov.start()
    d.progress("coverage_fixture")
    cov.stop()
    cov.save()
    covered = r.owned_coverage(tmp_path)
    assert covered["missing"] > 0
    root = tmp_path / "repo"
    (root / "tests/python").mkdir(parents=True)
    (root / "python").mkdir()
    (root / "scripts").mkdir()
    (root / "python/importer.py").write_text("import " + Path(d.OWNED[0]).stem)

    def fake_command(name: str, argv: list[str], raw: Path, timeout: float) -> d.Json:
        raw.mkdir(parents=True, exist_ok=True)
        out, err = raw / (name + ".stdout"), raw / (name + ".stderr")
        out.write_text("FAILED local_health_failure\n")
        err.write_text("")
        return dict(
            name=name,
            passed=True,
            timed_out=False,
            argv=argv,
            wall_time_s=0,
            stdout_reference=d.ref(out),
            stderr_reference=d.ref(err),
        )

    monkeypatch.setattr(r, "command", fake_command)
    monkeypatch.setattr(r, "owned_coverage", lambda p: covered)
    with monkeypatch.context() as m:
        m.setattr(d, "ROOT", root)
        checks, _ = r.qualify(tmp_path / "gates")
        assert not checks[1]["passed"]
        health = r.health_run(tmp_path)
        assert health["affects_gate"] is False
        assert health["failure_details"]
    monkeypatch.setattr(d, "source", lambda root: work)
    monkeypatch.setattr(r, "measure", lambda *args: dict(stress_canary_rows=[], errors=[]))
    monkeypatch.setattr(
        r, "qualify", lambda raw: ([dict(name=k, passed=True) for k in r.REQUIRED], covered)
    )
    monkeypatch.setattr(
        r,
        "health_run",
        lambda raw: dict(
            ran=[], passed=[], failed=[], timeouts=[], wall_time_s=0, affects_gate=False
        ),
    )
    output = tmp_path / "artifact.json"
    assert r.main(["--output", str(output)]) == 0
    assert json.loads(output.read_bytes())["verdict_class"] == "null"
    assert r.replay(output)["passed"]
    value = json.loads(output.read_bytes())
    value["generated_tokens"] = 1
    d.atomic_json(output, value)
    assert "checksum" in r.replay(output)["error"]
    value["generated_tokens"] = 0
    value["work"]["source_references"][0]["sha256"] = "sha256:changed"
    value["reproducibility_checksum"] = d.canonical_hash(
        {k: v for k, v in value.items() if k != "reproducibility_checksum"}
    )
    d.atomic_json(output, value)
    assert "evidence" in r.replay(output)["error"]


def test_command_heartbeat_and_failed_native_call(tmp_path: Path, monkeypatch: Any) -> None:
    """REQ-REPORT-9736-PUBLICATION: safety heartbeat and failed native events persist."""
    tick = [0.0]

    def monotonic() -> float:
        tick[0] += 61
        return tick[0]

    with monkeypatch.context() as m:
        m.setattr(r.time, "monotonic", monotonic)
        assert r.command("heartbeat", [sys.executable, "-c", "print('ok')"], tmp_path, 100000)[
            "passed"
        ]
    native_fixture(monkeypatch)
    work = work_fixture(tmp_path)
    cfg = d.ladder(work)[0]
    for k, v in cfg["env_vars"].items():
        monkeypatch.setenv(k, v)

    def fail(**kwargs: Any) -> Any:
        raise RuntimeError("out of memory")

    monkeypatch.setattr(sys.modules["llama_cpp"], "Llama", fail)
    result = w.worker(
        work, dict(kind="stress", rung=cfg, pad_length=256), tmp_path / "native-failure"
    )
    assert result["oom_count"] == 1
    assert result["lease_release"]["released"]
    events = json.loads((tmp_path / "native-failure/events.json").read_bytes())["events"]
    assert events[-1]["state"] == "failed"


def test_native_cpu_backend_evidence(tmp_path: Path) -> None:
    """REQ-REPORT-9736-ALIGNMENT: accept exact native backend counts, reject offload."""
    stderr = tmp_path / "stderr"
    cpu = dict(env_vars=dict(CUDA_VISIBLE_DEVICES=""), llama_kwargs=dict(n_gpu_layers=0))
    stderr.write_text("llama_context: backend_ptrs.size() = 1\nCPU compute buffer size = 261 MiB\n")
    assert r.isolation(cpu, dict(stderr_reference=d.ref(stderr)))["cpu_only_verified"]
    stderr.write_text(
        "llama_context: backend_ptrs.size() = 2\nCUDA0 compute buffer size = 2 MiB\noffloaded 66/66 layers to GPU\n"
    )
    assert not r.isolation(cpu, dict(stderr_reference=d.ref(stderr)))["cpu_only_verified"]
