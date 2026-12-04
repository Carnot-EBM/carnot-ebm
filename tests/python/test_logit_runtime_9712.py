"""REQ-REPORT-9712: independent fixtures exercise the serial native boundaries."""

from copy import deepcopy
import json
import os
from pathlib import Path
from types import SimpleNamespace
import sys

import numpy as np
import pytest

from carnot.reporting import logit_runtime_9712 as d
from carnot.reporting import logit_runtime_runner_9712 as runner
from carnot.inference import logit_runtime_9712 as native


class Model:
    """Deterministic token-local logits expose reset, position and leakage mistakes."""

    def __init__(self, **kwargs):
        self.metadata = {"general.architecture": "qwen35"}
        self._ctx = SimpleNamespace(ctx=1)
        self.scores = np.zeros((2048, 256), dtype=np.float32)
        self.n_tokens = 0
        self.calls = []

    def tokenize(self, value, **kwargs):
        return list(value)

    def detokenize(self, tokens):
        return bytes(tokens)

    def token_eos(self):
        return 255

    def n_vocab(self):
        return 256

    def reset(self):
        self.n_tokens = 0

    def eval(self, tokens):
        self.calls.append(tokens)
        for token in tokens:
            self.scores[self.n_tokens] = np.sin(np.arange(256) + token) * 2
            self.n_tokens += 1

    def close(self):
        pass


def sample_work():
    pilot = [
        dict(unit_id=str(i), qid=str(i), sibling="s", question="q", answer_text="answer" * (i + 1))
        for i in range(6)
    ]
    model = Model()
    prepared = [d.prepare(model, p) for p in pilot]
    return dict(
        pilot=pilot,
        roster=pilot,
        protocol=d.methods.protocol(),
        checks=[dict(passed=True)],
        sources=[],
        code_references=[],
        recommended_runtime_config=dict(
            mode="single_pass_padded_n256_cap1024",
            env_vars={"CUDA_VISIBLE_DEVICES": "0"},
            llama_kwargs={},
            reset_method="memory_clear",
            chunk_size=1024,
            verified_parity_bounds=dict(
                atol=1e-5, rtol=1e-4, top1_min=0.95, mean_abs_delta_nll_max=0.05, pearson_min=0.99
            ),
        ),
        answer_tokens=[p["answer_tokens"] for p in prepared],
        expected_tokens=[len(p["prefix_tokens"]) + len(p["answer_tokens"]) - 1 for p in prepared],
        model=dict(model_path="fixture", sha256="fixture"),
        native_libraries=[],
    )


def receipt(loaded=True):
    from carnot.reporting.current_work_receipt import build_current_work_receipt

    event = dict(
        call_id="test",
        operation="model_load",
        scope="current",
        transport="owned_runtime",
        run_id="fixture",
        owner_pid=1,
    )
    events = (
        [
            dict(event, state="attempted", monotonic_ns=1),
            dict(event, state="completed", monotonic_ns=2),
        ]
        if loaded
        else []
    )
    return build_current_work_receipt(
        run_id="fixture",
        owner_pid=1,
        events=events,
        inference_substrate="test_fixture",
        inference_substrate_details={},
        inference_substrate_class="model_load_no_generation" if loaded else "blocked_no_run",
        execution_venue="fixture",
        started_monotonic_ns=0,
        ended_monotonic_ns=3_000_000_000,
    )


def passing_checks():
    return [dict(name=n, passed=True, exit_code=0, timed_out=False) for n in runner.REQUIRED]


def covered_fixture():
    return dict(
        complete=True,
        percent=100.0,
        files=[dict(path=p, statements=1, missing=[], excluded=[]) for p in d.OWNED],
    )


def runtime_fixture():
    config = sample_work()["recommended_runtime_config"]
    primitive = dict(
        pad_invariance=dict(passed=True, bit_exact=True, max_abs_logit_error=0.0),
        original_tokens=1,
        padded_prefix_rows=[],
        same_prompt_bit_exact=True,
        cross_prompt_bit_exact=True,
        finite_float64_reductions=True,
        alignment_exact=True,
        token_ids_identical=True,
    )
    return dict(
        pad_token_id=255,
        alt_pad_token_id=0,
        cpu_reference_rows=[
            dict(
                unit_index=i,
                top1_token_agreement_rate=1.0,
                mean_abs_delta_nll=0.0,
                correlations={k: dict(status="measured", pearson=1.0) for k in d.STATISTICS},
            )
            for i in [0, 1]
        ],
        rows=[
            dict(
                unit_id=str(i),
                qid=str(i),
                sibling="s",
                passed=True,
                status="completed",
                parity=True,
                **primitive,
            )
            for i in range(6)
        ],
        shard_budget_rows=[dict(passed=True) for _ in range(3)],
        runtime_ok=True,
        current_work_receipt=receipt(),
        runtime_reference=dict(recommended_runtime_config=config),
        env_vars=config["env_vars"],
        llama_kwargs=config["llama_kwargs"],
        offload_layers=[["66", "66"]],
        boundary_rows=[
            dict(unit_id=f"boundary-{n}", token_ids=[1] * n, passed=True, **primitive)
            for n in [1, 127, 128, 129]
        ],
        envelope=dict(
            passed=True,
            eval_calls=1,
            evaluated_tokens=1024,
            oom_count=0,
            finite_float64_reductions=True,
            remaining_headroom_bytes=1,
        ),
    )


def canary_fixture(rung, error=0.0):
    return dict(
        rung,
        repeats_run=20,
        glitch_count=int(error > 0),
        max_abs_logit_error=error,
        first_nonzero_pos=3 if error else None,
        passed=error == 0,
        records=[],
    )


def test_prior_authority_remains_isolated():
    """SCENARIO-REPORT-9712-FIXTURE-ISOLATION: owned fixtures preserve prior authority."""
    work = d.prior.inspect(d.ROOT)
    assert work["pre_existing_importers"] == []
    assert all(c["passed"] for c in work["checks"])


def test_ladder_and_isolation():
    """SCENARIO-REPORT-9712-CANARY; SCENARIO-REPORT-9712-NUMERICS."""
    rungs = d.ladder(sample_work())
    assert len(rungs) == 5
    assert [r["llama_kwargs"]["n_batch"] for r in rungs] == [1024, 1024, 256, 256, 1024]
    rows = []
    assert d.select(rows) is None
    for rung in rungs:
        rows.append(canary_fixture(rung, 1))
    assert d.select(rows) is None
    rows[-1] = canary_fixture(rungs[-1])
    assert d.select(rows)["cuda_device_index"] == 1
    rows[0] = canary_fixture(rungs[0])
    assert d.select(rows)["rung_id"] == rungs[0]["rung_id"]
    rows[0]["repeats_run"] = 19
    assert d.select(rows) is None
    for stderr, visible, expected in [
        ("backend_ptrs.size() = 1", "", True),
        ("backend_ptrs.size() = 1\noffloaded 0/66 layers to GPU", "", True),
        ("backend_ptrs.size() = 2", "", False),
        ("backend_ptrs.size() = 1\nCUDA0 compute buffer size = 1", "", False),
        ("backend_ptrs.size() = 1\noffloaded 1/66 layers to GPU", "", False),
        ("", "", False),
        ("backend_ptrs.size() = 1", "0", False),
    ]:
        assert d.cpu_isolation(stderr, visible)["cpu_only_verified"] is expected


def test_canary_reconstruction(tmp_path):
    """SCENARIO-REPORT-9712-CANARY: measure onset and authenticate all twenty repeats."""
    rung = d.ladder(sample_work())[0]
    records = []
    for i in range(20):
        z = np.ones((4, 8), dtype=np.float32)
        if i == 3:
            z[2, 0] += 2
        p = tmp_path / f"{i}.npy"
        np.save(p, z)
        records.append(d.methods.ref(p))
    row = d.reduce_canary(rung, records)
    assert row["glitch_count"] == 1 and row["first_nonzero_pos"] == 2
    assert row["max_abs_logit_error"] == 2 and not row["passed"]
    assert not d.reduce_canary(rung, [])["passed"]
    Path(records[0]["path"]).write_bytes(b"bad")
    with pytest.raises(ValueError):
        d.reduce_canary(rung, records)


def ready_runtime():
    work, runtime = sample_work(), runtime_fixture()
    rung = d.ladder(work)[0]
    runtime.update(
        determinism_canary_rows=[canary_fixture(rung)],
        selected_config=rung,
        supplemental_padded_prefix_rows=[
            dict(passed=True, bit_exact=True, max_abs_logit_error=0.0)
        ],
        cpu_only_isolation_receipt=d.cpu_isolation("backend_ptrs.size() = 1", ""),
    )
    runtime["env_vars"] = rung["env_vars"]
    runtime["llama_kwargs"] = rung["llama_kwargs"]
    runtime["runtime_reference"]["recommended_runtime_config"] = d.config(work, rung)
    return work, runtime


def test_gate_fail_closed():
    """SCENARIO-REPORT-9712-PUBLICATION: current checks alone gate a measured result."""
    work, runtime = ready_runtime()
    cover = covered_fixture()
    cover["files"] = [dict(path=p, statements=1, missing=[], excluded=[]) for p in d.OWNED]
    health = dict(ran=["old"], passed=[], failed=["old"], timeouts=["old"], affects_gate=False)
    assert d.runtime_valid(work, runtime)
    value = runner.build(work, runtime, passing_checks(), cover, health, 3)
    assert value["logit_runtime_ready_score"] == 1
    assert value["qualified_runtime_config"]["cpu_only_verified"] is True
    for key in ["determinism_canary_rows", "cpu_only_isolation_receipt"]:
        bad = deepcopy(runtime)
        bad.pop(key)
        null = runner.build(work, bad, passing_checks(), cover, health, 3)
        assert null["verdict_class"] == "null"
        assert null["qualified_runtime_config"] is None
    assert runner.build(work, runtime, [], cover, health, 3)["logit_runtime_ready_score"] == 0


def test_authority_and_scoped_checks(tmp_path, monkeypatch):
    """SCENARIO-REPORT-9712-PUBLICATION: verify immutable sources and owned scope."""
    work = d.inspect(d.ROOT)
    assert all(c["passed"] for c in work["checks"])
    assert work["pre_existing_importers"] == []
    assert not all(c["passed"] for c in d.inspect(tmp_path)["checks"])
    calls = []
    monkeypatch.setattr(
        runner,
        "run",
        lambda name, argv, *a, **kw: calls.append((name, argv)) or dict(name=name, passed=True),
    )
    monkeypatch.setattr(runner, "coverage", lambda raw: {})
    checks, _ = runner.qualify(tmp_path)
    assert [r["name"] for r in checks] == runner.REQUIRED[:-1]
    assert d.TEST in calls[0][1]


def test_native_boundaries(tmp_path, monkeypatch):
    """SCENARIO-REPORT-9712-NUMERICS: native state, serial cap reload, lease and CPU."""

    class Lease:
        def __init__(self):
            self.document = dict(phase="loading")

        def owner_receipt(self):
            return dict(fixture=True)

        def transition(self, phase, **kw):
            self.document["phase"] = phase

        def release(self):
            return dict(released=True)

        def close(self):
            pass

    class Event:
        def __init__(self):
            self.n = 0

        def wait(self, n):
            self.n += 1
            return self.n > 1

        def set(self):
            pass

    class Thread:
        def __init__(self, target, **kw):
            self.target = target

        def start(self):
            self.target()

        def join(self):
            pass

    monkeypatch.setattr(
        native.subprocess, "check_output", lambda *a, **kw: "0, fixture, 16000, 8000"
    )
    assert native.telemetry(0)["uuid"] == "fixture"
    monkeypatch.setattr(
        native,
        "telemetry",
        lambda i: dict(status="available", index=i, uuid="fixture", used_mb=4, free_mb=24000),
    )
    monkeypatch.setattr(native.GpuLease, "acquire", lambda **kw: Lease())
    monkeypatch.setattr(native.threading, "Event", Event)
    monkeypatch.setattr(native.threading, "Thread", Thread)
    monkeypatch.setattr(native.shutil, "disk_usage", lambda p: SimpleNamespace(free=10 * 1024**3))
    stderr = tmp_path / "stderr"
    stderr.write_text("offloaded 66/66 layers to GPU")
    monkeypatch.setattr(native.os, "readlink", lambda p: str(stderr))
    binding = SimpleNamespace(
        Llama=Model, llama_memory_clear=lambda *a: None, llama_get_memory=lambda c: c
    )
    monkeypatch.setitem(sys.modules, "llama_cpp", binding)
    for k in list(os.environ):
        if k.startswith(("CUDA_", "GGML_CUDA_")) or k == "CUBLAS_WORKSPACE_CONFIG":
            monkeypatch.delenv(k)
    work = sample_work()
    rung = d.ladder(work)[2]
    for k, v in rung["env_vars"].items():
        monkeypatch.setenv(k, v)
    qualification = native.worker(work, dict(kind="qualification", rung=rung), tmp_path / "qual")
    assert qualification["blocker"] is None
    assert qualification["current_work_receipt"]["invocation_counts"]["model_loads_completed"] == 2
    result = native.worker(work, dict(kind="canary", rung=rung), tmp_path / "canary")
    assert result["canary"]["passed"]
    for fault in [
        "environment",
        "resource",
        "architecture",
        "offload",
        "load",
        "forward",
        "boundary",
    ]:
        binding.Llama = Model
        stderr.write_text("offloaded 66/66 layers to GPU")
        monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "0")
        monkeypatch.setattr(
            native.shutil, "disk_usage", lambda p: SimpleNamespace(free=10 * 1024**3)
        )
        broken = deepcopy(work)
        if fault == "environment":
            monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "1")
        if fault == "resource":
            monkeypatch.setattr(native.shutil, "disk_usage", lambda p: SimpleNamespace(free=0))
        if fault == "offload":
            stderr.write_text("offloaded 0/66 layers to GPU")
        if fault == "architecture":

            class BadModel(Model):
                def __init__(self, **kw):
                    super().__init__(**kw)
                    self.metadata = {}

            binding.Llama = BadModel
        if fault == "load":

            def fail_load(**kw):
                raise RuntimeError("load failed")

            binding.Llama = fail_load
        if fault == "forward":

            class BadForward(Model):
                def eval(self, tokens):
                    raise RuntimeError("forward failed")

            binding.Llama = BadForward
        if fault == "boundary":
            broken["expected_tokens"][0] += 1
        failed = native.worker(broken, dict(kind="canary", rung=rung), tmp_path / fault)
        assert failed["blocker"]
    binding.Llama = Model
    for k in rung["env_vars"]:
        monkeypatch.delenv(k, raising=False)
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "")
    work["unpadded_cpu_references"] = [
        dict(unit_index=i, logits=qualification["units"][i]["baseline"]) for i in [0, 1]
    ]
    cpu = native.worker(
        work, dict(kind="cpu", rung=rung, units=qualification["units"]), tmp_path / "cpu"
    )
    assert cpu["blocker"] is None
    assert all(r["passed"] for r in cpu["cpu_reference_rows"])


def test_coordinator_ladder(tmp_path, monkeypatch):
    """SCENARIO-REPORT-9712-CANARY: GPU1 follows four actual glitched GPU0 receipts."""
    work, runtime = ready_runtime()
    calls = []
    scenario = "gpu1"

    def fake_run(name, argv, logs, **kw):
        calls.append((name, argv))
        logs.mkdir(parents=True)
        stderr = logs / "stderr"
        stderr.write_text("backend_ptrs.size() = 1")
        child = logs.parent
        job = json.loads((child / "job.json").read_bytes())
        result = deepcopy(runtime)
        result["current_work_receipt"] = receipt()
        result["blocker"] = None
        result["gpu_telemetry"] = []
        result["units"] = []
        if name == "canary":
            error = (
                1
                if scenario == "allfail"
                or (scenario == "gpu1" and job["rung"]["cuda_device_index"] == 0)
                else 0
            )
            result["canary"] = canary_fixture(job["rung"], error)
            if scenario == "incomplete":
                result["canary"]["repeats_run"] = 19
        if name == "cpu":
            result["env_vars"] = dict(CUDA_VISIBLE_DEVICES="")
        if scenario != "missing":
            d.atomic_json(child / "runtime.json", result)
        return dict(
            name=name,
            argv=argv,
            passed=True,
            timed_out=False,
            exit_code=0,
            stdout_reference=d.methods.ref(stderr),
            stderr_reference=d.methods.ref(stderr),
        )

    monkeypatch.setattr(runner, "run", fake_run)
    monkeypatch.setattr(d.diagnosis, "verify_runtime_bytes", lambda w: [])
    for scenario in ["gpu1", "allfail", "incomplete", "missing", "first"]:
        child = tmp_path / scenario
        child.mkdir()
        result = runner.measure(work, child)
        if scenario == "gpu1":
            assert result["selected_config"]["cuda_device_index"] == 1
            assert len(result["determinism_canary_rows"]) == 5
            assert result["cpu_only_isolation_receipt"]["cpu_only_verified"]
        if scenario == "allfail":
            assert result["blocker"] == "no_deterministic_rung"
        if scenario == "first":
            assert len(result["determinism_canary_rows"]) == 1
    assert any("CUDA_VISIBLE_DEVICES=" in argv for _, argv in calls)


def test_replay_authentication(tmp_path, monkeypatch):
    """SCENARIO-REPORT-9712-PUBLICATION: cold reconstruction rejects rehashed claims."""
    from coverage import Coverage

    work = d.inspect(d.ROOT)
    tracer = Coverage(data_file=str(tmp_path / ".coverage"), config_file=False)
    tracer.start()
    d.progress("coverage_fixture")
    tracer.stop()
    tracer.save()
    covered = runner.coverage(tmp_path)
    runtime = dict(current_work_receipt=receipt(False), blocker="fixture")
    health = dict(ran=[], passed=[], failed=[], timeouts=[], wall_time_s=0, affects_gate=False)
    candidate = tmp_path / "candidate.json"

    def write(rt):
        d.atomic_json(tmp_path / "runtime.json", rt)
        r = dict(rt, reference=d.methods.ref(tmp_path / "runtime.json"))
        value = runner.build(work, r, [], covered, health, 3)
        d.atomic_json(candidate, value)
        return value

    value = write(runtime)
    assert runner.replay(candidate)["passed"]
    import subprocess

    env = dict(os.environ)
    env.pop("PYTHONPATH", None)
    for args, code in [(["--replay", str(candidate)], 0), (["--date", "bad"], 1)]:
        child = subprocess.run(
            [str(d.ROOT / ".venv/bin/python"), str(d.ROOT / d.CLI), *args],
            cwd=tmp_path,
            env=env,
            capture_output=True,
            text=True,
            timeout=120,
        )
        assert child.returncode == code, child.stdout + child.stderr
    value["logit_runtime_ready_score"] = 1
    d.atomic_json(candidate, value)
    assert not runner.replay(candidate)["passed"]
    assert not runner.replay(tmp_path / "missing")["passed"]
    rung = d.ladder(work)[0]
    rt = dict(runtime, determinism_canary_rows=[dict(canary_fixture(rung), repeats_run=1)])
    write(rt)
    assert runner.replay(candidate)["error"] == "canary_reduction_drift"
    rt["determinism_canary_rows"] = [d.reduce_canary(rung, [])]
    write(rt)
    assert runner.replay(candidate)["passed"]
    log = tmp_path / "cpu.stderr"
    log.write_text("backend_ptrs.size() = 1")
    isolation = dict(d.cpu_isolation(log.read_text(), ""), stderr_reference=d.methods.ref(log))
    rt["cpu_only_isolation_receipt"] = isolation
    write(rt)
    assert runner.replay(candidate)["passed"]
    log.write_text("changed")
    assert runner.replay(candidate)["error"] == "cpu_stderr_drift"
    isolation["stderr_reference"] = d.methods.ref(log)
    write(rt)
    assert runner.replay(candidate)["error"] == "cpu_isolation_drift"
    rt.pop("cpu_only_isolation_receipt")
    rt["cpu_reference_rows"] = [dict(passed=True)]
    write(rt)
    assert runner.replay(candidate)["error"] == "cpu_reduction_drift"
    monkeypatch.setattr(runner, "reconstruct_extra", lambda r: [dict(changed=True)])
    assert runner.replay(candidate)["error"] == "supplemental_prefix_drift"


def test_main_orchestration(tmp_path, monkeypatch):
    """SCENARIO-REPORT-9712-PUBLICATION: health runs once after current-code checks."""
    assert runner.main(["--date", "bad"]) == 1
    monkeypatch.setattr(runner, "replay", lambda p: dict(passed=False))
    assert runner.main(["--replay", str(tmp_path / "x")]) == 1
    d.atomic_json(tmp_path / "work.json", {})
    d.atomic_json(tmp_path / "job.json", {})
    monkeypatch.setattr(native, "worker", lambda w, j, p: dict(blocker=None))
    assert runner.main(["--worker", str(tmp_path)]) == 0
    work, runtime = ready_runtime()
    cover = covered_fixture()
    cover["files"] = [dict(path=p, statements=1, missing=[], excluded=[]) for p in d.OWNED]
    monkeypatch.setattr(d, "inspect", lambda root: deepcopy(work))
    monkeypatch.setattr(runner, "measure", lambda w, raw: deepcopy(runtime))
    monkeypatch.setattr(runner, "qualify", lambda raw: (passing_checks()[:-1], cover))
    calls = []

    def fake_run(name, argv, logs, **kw):
        calls.append(name)
        logs.mkdir(parents=True, exist_ok=True)
        log = logs / (name + ".log")
        log.write_text("FAILED old_test\n" if name == "repository_health" else "")
        return dict(
            name=name,
            argv=argv,
            passed=name != "repository_health",
            timed_out=name == "repository_health",
            exit_code=0 if name != "repository_health" else -1,
            stdout_reference=d.methods.ref(log),
            stderr_reference=d.methods.ref(log),
        )

    monkeypatch.setattr(runner, "run", fake_run)
    monkeypatch.setattr(
        d.diagnosis,
        "publish",
        lambda output, value, raw: d.atomic_json(output, value) or dict(published=True),
    )
    output = tmp_path / "out.json"
    assert runner.main(["--output", str(output)]) == 0
    value = json.loads(output.read_bytes())
    assert value["logit_runtime_ready_score"] == 1
    assert calls == ["cold_replay", "repository_health"]
    work["checks"] = [dict(passed=False)]
    assert runner.main(["--output", str(output)]) == 0
    assert json.loads(output.read_bytes())["verdict_class"] == "blocked"


def test_reject_bad_canary_and_config(tmp_path):
    """SCENARIO-REPORT-9712-CANARY: nonfinite or mismatched evidence cannot pass."""
    rung = d.ladder(sample_work())[0]
    paths = []
    for i, z in enumerate([np.ones((3, 2)), np.full((3, 2), np.nan)]):
        path = tmp_path / f"z{i}.npy"
        np.save(path, z)
        paths.append(d.methods.ref(path))
    with pytest.raises(ValueError, match="invalid_canary"):
        d.reduce_canary(rung, paths)
    work, runtime = ready_runtime()
    runtime["determinism_canary_rows"][0]["env_vars"] = {}
    assert not d.runtime_valid(work, runtime)


def test_missing_or_forged_control(monkeypatch):
    """SCENARIO-REPORT-9712-CANARY: a cached pass never replaces exact measured controls."""
    rung = d.ladder(sample_work())[0]
    row = canary_fixture(rung)
    row["passed"] = False
    assert d.select([row]) is None
    monkeypatch.setattr(d, "sha256_file", lambda path: "changed")
    work = d.inspect(d.ROOT)
    assert any(c.get("check") == "v821_authority" and not c["passed"] for c in work["checks"])


def test_supplemental_prefix_and_timeout_receipt(tmp_path, monkeypatch):
    """SCENARIO-REPORT-9712-NUMERICS: 33 inherited controls plus alternate-pad prefix."""
    work = sample_work()
    model = Model()
    binding = SimpleNamespace(llama_memory_clear=lambda *a: None, llama_get_memory=lambda c: c)
    runtime = d.exercise(model, work, tmp_path, lambda t: native.forward(model, t, binding))
    assert runtime["supplemental_padded_prefix_rows"][0]["passed"]
    assert runtime["supplemental_padded_prefix_rows"][0]["control"] == "alternate_pad_prefix"
    assert runner.reconstruct_extra(runtime) == runtime["supplemental_padded_prefix_rows"]
    events = receipt()["current_invocation_events"]
    events.append(
        dict(
            events[0], call_id="interrupted", operation="forward", state="attempted", monotonic_ns=3
        )
    )
    d.atomic_json(tmp_path / "events.json", dict(events=events))
    failed = runner.empty_runtime(tmp_path, 0)
    assert failed["current_work_receipt"]["inference_substrate_class"] == "model_load_no_generation"
    assert failed["current_work_receipt"]["invocation_counts"]["forward_calls_cancelled"] == 1
