"""REQ-REPORT-9724: local fixtures for isolated runtime and scientific parity."""

from copy import deepcopy
import json
import os
from pathlib import Path
from types import SimpleNamespace
import runpy
import sys

import numpy as np
import pytest

from carnot.reporting import logit_runtime_9724 as d
from carnot.reporting import logit_runtime_runner_9724 as runner
from carnot.inference import logit_runtime_9724 as native


class Model:
    """Position-local fixture makes state leakage and padding errors observable."""

    def __init__(self, **kwargs):
        self.metadata = {"general.architecture": "qwen35"}
        self._ctx = SimpleNamespace(ctx=1)
        self.scores = np.zeros((2048, 256), dtype=np.float32)
        self.n_tokens = 0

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
    prepared = [d.prepare(Model(), p) for p in pilot]
    return dict(
        pilot=pilot,
        roster=pilot,
        protocol=d.methods.protocol(),
        checks=[dict(passed=True)],
        sources=[],
        code_references=[],
        pre_existing_importers=[],
        model=dict(model_path="fixture", sha256="fixture"),
        native_libraries=[],
        answer_tokens=[p["answer_tokens"] for p in prepared],
        expected_tokens=[len(p["prefix_tokens"]) + len(p["answer_tokens"]) - 1 for p in prepared],
        recommended_runtime_config=dict(
            mode="single_pass_padded_n256_cap1024",
            pad_length=256,
            cap_length=1024,
            env_vars={},
            llama_kwargs=dict(
                n_ctx=2048,
                n_batch=1024,
                n_ubatch=1024,
                n_gpu_layers=-1,
                flash_attn=False,
                logits_all=True,
            ),
            reset_method="memory_clear",
            verified_parity_bounds={},
        ),
    )


def parity_row(index=0, energy=1.0):
    return dict(
        unit_index=index,
        top1_token_agreement_rate=1.0,
        mean_abs_delta_nll=0.0,
        correlations={
            k: dict(status="measured", pearson=energy if k in ["marginal_energy", "spill"] else 1.0)
            for k in d.STATISTICS
        },
    )


def test_configuration_selection():
    """SCENARIO-REPORT-9724-ABLATION: stable strict preference and energy fallback."""
    configs = d.ladder(sample_work())
    assert len(configs) == 4
    assert all(c["env_vars"]["GGML_CUDA_DISABLE_GRAPHS"] == "1" for c in configs)
    assert "GGML_CUDA_FORCE_CUBLAS_COMPUTE_32F" not in configs[1]["env_vars"]
    assert configs[2]["env_vars"]["GGML_CUDA_DISABLE_FUSION"] == "1"
    assert configs[3]["llama_kwargs"]["n_batch"] == 256
    rows = [dict(c, cpu_reference_rows=[parity_row(0, 0.98), parity_row(1, 0.98)]) for c in configs]
    assert d.select_ablation(rows)["rung_id"] == configs[0]["rung_id"]
    rows[2]["cpu_reference_rows"] = [parity_row(0), parity_row(1)]
    assert d.select_ablation(rows)["rung_id"] == configs[2]["rung_id"]
    assert d.select_ablation([]) is None
    rows[2]["cpu_reference_rows"] = []
    assert d.select_ablation(rows) is None
    assert d.cpu_aligned(parity_row(0, 0.95))
    assert not d.cpu_aligned(parity_row(0, 0.949))
    bad = parity_row()
    bad["correlations"]["nll"]["pearson"] = None
    assert not d.cpu_aligned(bad)


def test_cpu_alignment_arrays(tmp_path):
    """SCENARIO-REPORT-9724-ALIGNMENT: pool within-unit transitions and frozen features."""
    work = sample_work()
    units = []
    refs = []
    rng = np.random.default_rng(9724)
    for i, p in enumerate([d.prepare(Model(), p) for p in work["pilot"]]):
        z = rng.normal(size=(len(p["prefix_tokens"]) + len(p["answer_tokens"]) - 1, 256)).astype(
            "float32"
        )
        path = tmp_path / f"cpu-{i}.npy"
        np.save(path, z)
        ref = d.methods.ref(path)
        refs.append(dict(unit_index=i, logits=ref))
        units.append(dict(unit_id=str(i), prepared=p, baseline=ref))
    runtime = dict(units=units, cpu_records=refs)
    rows, summary = d.alignment(runtime)
    assert len(rows) == 6 and all(r["passed"] for r in rows)
    assert summary["answer_token_count"] == 126
    assert summary["spill_transition_count"] == 120
    assert summary["feature_maes"] == [0.0] * 7
    assert summary["passed"]
    assert summary["selected_cpu_alignment_tier"] == "strict_per_unit_r99"
    runtime["cpu_records"] = []
    assert not d.alignment(runtime)[1]["passed"]


def test_isolation_and_canary(tmp_path):
    """SCENARIO-REPORT-9724-CONTROLS: native evidence, never a cached success flag."""
    assert d.cpu_isolation("backend_ptrs.size() = 1", "")["cpu_only_verified"]
    assert not d.cpu_isolation("backend_ptrs.size() = 2\nCUDA0 compute buffer", "")[
        "cpu_only_verified"
    ]
    path = tmp_path / "z.npy"
    np.save(path, np.zeros((3, 4), dtype="float32"))
    row = d.reduce_canary(d.ladder(sample_work())[0], [d.methods.ref(path)] * 20)
    assert row["passed"] and row["glitch_count"] == 0
    assert (
        d.config(sample_work(), row, "strict_per_unit_r99")["selected_config_id"] == row["rung_id"]
    )


def test_authority():
    """SCENARIO-REPORT-9724-AUTHORITY: current pins and fixture isolation."""
    work = d.inspect(d.ROOT)
    assert all(r["passed"] for r in work["checks"])
    assert work["pre_existing_importers"] == []
    assert d.inspect(Path("/nonexistent"))["checks"][-1]["passed"] is False


def receipt():
    from carnot.reporting.current_work_receipt import build_current_work_receipt

    event = dict(
        call_id="fixture",
        operation="model_load",
        scope="current",
        transport="owned_runtime",
        run_id="fixture",
        owner_pid=1,
    )
    return build_current_work_receipt(
        run_id="fixture",
        owner_pid=1,
        events=[
            dict(event, state="attempted", monotonic_ns=1),
            dict(event, state="completed", monotonic_ns=2),
        ],
        inference_substrate="fixture",
        inference_substrate_details={},
        inference_substrate_class="model_load_no_generation",
        execution_venue="fixture",
        started_monotonic_ns=0,
        ended_monotonic_ns=3_000_000_000,
    )


def covered_fixture():
    return dict(
        complete=True,
        percent=100.0,
        files=[dict(path=p, statements=1, missing=[], excluded=[]) for p in d.OWNED],
    )


def passing_checks():
    return [dict(name=n, passed=True, exit_code=0, timed_out=False) for n in runner.REQUIRED]


def runtime_fixture():
    work = sample_work()
    rung = d.ladder(work)[0]
    exact = dict(passed=True, bit_exact=True, max_abs_logit_error=0.0)
    lengths = [20, 77, 89, 116, 143, 183, 14, 140, 141, 142]
    rows = []
    for i, length in enumerate(lengths):
        rows.append(
            dict(
                unit_id=str(i),
                qid=str(i),
                sibling="s",
                passed=True,
                parity=True,
                status="completed",
                token_ids=list(range([7, 43, 55, 73, 109, 162, 1, 127, 128, 129][i])),
                original_tokens=length,
                same_prompt_bit_exact=True,
                cross_prompt_bit_exact=True,
                finite_float64_reductions=True,
                alignment_exact=True,
                token_ids_identical=True,
                pad_invariance=dict(exact),
                padded_prefix_rows=[
                    dict(exact, cutoff=k) for k in [1, 64, 127, 128, 129] if k < length
                ],
            )
        )
    summary = dict(
        passed=True,
        answer_token_count=449,
        spill_transition_count=443,
        selected_cpu_alignment_tier="strict_per_unit_r99",
        correlations=parity_row()["correlations"],
        pooled_maes={k: 0.0 for k in d.STATISTICS},
        feature_maes=[0.0] * 7,
    )
    cfg = d.config(work, rung, summary["selected_cpu_alignment_tier"])
    return dict(
        blocker=None,
        rows=rows[:6],
        boundary_rows=rows[6:],
        current_work_receipt=receipt(),
        all_current_work_receipts=[receipt()],
        pad_token_id=255,
        alt_pad_token_id=0,
        offload_layers=[["66", "66"]],
        env_vars=rung["env_vars"],
        llama_kwargs=rung["llama_kwargs"],
        runtime_reference=dict(recommended_runtime_config=cfg),
        ablation_rows=[
            dict(c, cpu_reference_rows=[parity_row(0), parity_row(1)]) for c in d.ladder(work)
        ],
        determinism_canary_rows=[
            dict(
                rung,
                repeats_run=20,
                glitch_count=0,
                max_abs_logit_error=0.0,
                first_nonzero_pos=None,
                passed=True,
            )
        ],
        cpu_reference_rows=[parity_row(i) for i in range(6)],
        cpu_alignment_summary=summary,
        cpu_only_isolation_receipt=dict(cpu_only_verified=True),
        supplemental_padded_prefix_rows=[dict(exact)],
        envelope=dict(
            passed=True,
            eval_calls=1,
            evaluated_tokens=1024,
            oom_count=0,
            finite_float64_reductions=True,
            remaining_headroom_bytes=1,
        ),
        shard_budget_rows=[
            dict(
                passed=True,
                length_bucket_splits=0,
                pad_length=256,
                answer_count=300,
                free_disk_bytes=3 * 1024**3,
            )
            for _ in range(3)
        ],
    )


def test_gate_primitives_and_verdict():
    """SCENARIO-REPORT-9724-CONTROLS: missing operands and wrong canaries fail closed."""
    work = sample_work()
    runtime = runtime_fixture()
    assert d.runtime_valid(work, runtime)
    health = dict(
        ran=[], passed=[], failed=["historical"], timeouts=["historical"], affects_gate=False
    )
    value = runner.build(work, runtime, passing_checks(), covered_fixture(), health, 3.0)
    assert value["logit_runtime_ready_score"] == 1 and value["verdict_class"] == "positive"
    assert value["gate_policy"] == d.POLICY and len(value["padded_prefix_rows"]) == 34
    for path, value in [
        ("ablation_rows", []),
        ("determinism_canary_rows", []),
        ("cpu_reference_rows", []),
        ("supplemental_padded_prefix_rows", []),
        ("shard_budget_rows", []),
    ]:
        broken = deepcopy(runtime)
        broken[path] = value
        assert not d.runtime_valid(work, broken)
    broken = deepcopy(runtime)
    broken["determinism_canary_rows"][0]["rung_id"] = "wrong"
    assert not d.runtime_valid(work, broken)
    broken = deepcopy(runtime)
    broken["determinism_canary_rows"] *= 5
    assert not d.runtime_valid(work, broken)
    broken = deepcopy(runtime)
    broken["determinism_canary_rows"] *= 2
    assert not d.runtime_valid(work, broken)
    broken = deepcopy(runtime)
    broken["cpu_alignment_summary"]["passed"] = False
    assert not d.runtime_valid(work, broken)
    for key, value in [
        ("feature_maes", [1.0] * 7),
        ("pooled_maes", {"marginal_energy": 1.0, "spill": 1.0}),
    ]:
        broken = deepcopy(runtime)
        broken["cpu_alignment_summary"][key] = value
        assert not d.runtime_valid(work, broken)
    runtime["determinism_canary_rows"] = []
    value = runner.build(work, runtime, [], covered_fixture(), health, 3.0)
    assert value["logit_runtime_ready_score"] == 0 and value["verdict_class"] == "null"
    assert value["qualified_runtime_config"] is None


def test_owned_checks(tmp_path, monkeypatch):
    """SCENARIO-REPORT-9724-PUBLICATION: scoped validation and exact coverage paths."""
    calls = []
    monkeypatch.setattr(
        runner,
        "run",
        lambda name, argv, *a, **kw: calls.append((name, argv)) or dict(name=name, passed=True),
    )
    monkeypatch.setattr(d.diagnosis, "owned_coverage", lambda raw: dict(complete=True))
    assert runner.coverage(tmp_path) == dict(complete=True)
    checks, _ = runner.qualify(tmp_path)
    assert [r["name"] for r in checks] == runner.REQUIRED[:-1]
    assert d.TEST in calls[0][1]


def test_native_workers(tmp_path, monkeypatch):
    """SCENARIO-REPORT-9724-ABLATION: serial CPU6/GPU2 paths and native failures."""

    class Event:
        def wait(self, n):
            return True

        def set(self):
            pass

    class Thread:
        def __init__(self, **kw):
            self.target = kw["target"]

        def start(self):
            self.target()

        def join(self):
            pass

    class Lease:
        def __init__(self):
            self.document = dict(phase="loading")

        def transition(self, phase, **kw):
            self.document["phase"] = phase

        def release(self):
            return dict(released=True)

        def close(self):
            pass

    binding = SimpleNamespace(
        Llama=Model, llama_get_memory=lambda p: p, llama_memory_clear=lambda *a: None
    )
    monkeypatch.setitem(sys.modules, "llama_cpp", binding)
    monkeypatch.setattr(native.threading, "Event", Event)
    monkeypatch.setattr(native.threading, "Thread", Thread)
    monkeypatch.setattr(
        native.frozen, "telemetry", lambda i: dict(uuid="fixture", free_mb=24000, used_mb=1)
    )
    monkeypatch.setattr(native.frozen.GpuLease, "acquire", lambda **kw: Lease())
    for k in list(os.environ):
        if k.startswith(("CUDA_", "GGML_CUDA_")) or k == "CUBLAS_WORKSPACE_CONFIG":
            monkeypatch.delenv(k)
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "")
    work = sample_work()
    rung = d.ladder(work)[0]
    cpu = native.worker(work, dict(kind="cpu", rung=rung), tmp_path / "cpu")
    assert cpu["blocker"] is None and len(cpu["cpu_records"]) == 6
    for k, v in rung["env_vars"].items():
        monkeypatch.setenv(k, v)
    gpu = native.worker(work, dict(kind="ablation", rung=rung), tmp_path / "gpu")
    assert gpu["blocker"] is None and len(gpu["units"]) == 2
    assert len(runner.ablation_reduce(gpu, cpu)) == 2
    binding.Llama = lambda **kw: (_ for _ in ()).throw(ValueError("load_failure"))
    assert (
        "load_failure"
        in native.worker(work, dict(kind="ablation", rung=rung), tmp_path / "fail")["blocker"]
    )
    monkeypatch.setattr(native.shutil, "disk_usage", lambda p: SimpleNamespace(free=0))
    assert native.worker(work, dict(kind="cpu", rung=rung), tmp_path / "disk")["blocker"]
    monkeypatch.setattr(native.frozen, "worker", lambda *a: dict(blocker=None))
    assert native.worker(work, dict(kind="canary", rung=rung), tmp_path) == dict(blocker=None)


def array_fixture(tmp_path):
    work = sample_work()
    units = []
    refs = []
    rng = np.random.default_rng(42)
    for i, p in enumerate([d.prepare(Model(), p) for p in work["pilot"]]):
        z = rng.normal(size=(len(p["prefix_tokens"]) + len(p["answer_tokens"]) - 1, 256)).astype(
            "float32"
        )
        path = tmp_path / f"array-{i}.npy"
        np.save(path, z)
        ref = d.methods.ref(path)
        refs.append(dict(unit_index=i, logits=ref))
        units.append(dict(unit_id=str(i), prepared=p, baseline=ref))
    return dict(units=units, cpu_records=refs)


def test_serial_coordinator(tmp_path, monkeypatch):
    """SCENARIO-REPORT-9724-ABLATION: CPU-first and fallback after measured glitches."""
    work = sample_work()
    arrays = array_fixture(tmp_path)
    calls = []
    mode = {"fallback": True, "missing": False, "cpu_fail": False, "interrupted": False}

    def fake_run(kind, argv, destination, **kw):
        destination.mkdir(parents=True, exist_ok=True)
        child = Path(argv[-1])
        job = json.loads((child / "job.json").read_bytes())
        rung = job["rung"]
        calls.append(kind)
        log = destination / "stdout.log"
        log.write_text("")
        err = destination / "stderr.log"
        err.write_text("backend_ptrs.size() = 1\n")
        value = dict(
            blocker=None,
            current_work_receipt=receipt(),
            phase_timings_s={},
            gpu_telemetry=[],
            units=arrays["units"],
            cpu_records=arrays["cpu_records"],
            llama_kwargs=rung["llama_kwargs"],
            env_vars={"CUDA_VISIBLE_DEVICES": ""} if kind == "cpu" else rung["env_vars"],
        )
        if kind == "cpu" and mode["cpu_fail"]:
            value["blocker"] = "cpu_failed"
        if kind == "ablation":
            value["units"] = arrays["units"][:2]
        if kind == "canary":
            glitches = int(mode["fallback"] and rung["rung_id"] == d.RUNG_IDS[0])
            value["canary"] = dict(
                rung,
                repeats_run=20,
                glitch_count=glitches,
                max_abs_logit_error=float(glitches),
                first_nonzero_pos=0 if glitches else None,
                passed=not glitches,
            )
            if mode["interrupted"]:
                value["canary"].update(repeats_run=0, glitch_count=0, passed=False)
        if kind == "qualification":
            value.update(runtime_fixture(), units=arrays["units"])
        if not mode["missing"]:
            d.atomic_json(child / "runtime.json", value)
        return dict(
            stdout_reference=d.methods.ref(log), stderr_reference=d.methods.ref(err), passed=True
        )

    monkeypatch.setattr(runner, "run", fake_run)
    monkeypatch.setattr(d.diagnosis, "verify_runtime_bytes", lambda w: [])
    raw = tmp_path / "run"
    raw.mkdir()
    value = runner.measure(work, raw)
    assert calls[:5] == ["cpu"] + ["ablation"] * 4
    assert len(value["ablation_rows"]) == 4 and len(value["determinism_canary_rows"]) == 2
    assert value["cpu_only_isolation_receipt"]["cpu_only_verified"]
    mode["interrupted"] = True
    raw = tmp_path / "interrupted"
    raw.mkdir()
    assert not runner.measure(work, raw)["runtime_ok"]
    mode["interrupted"] = False
    mode["missing"] = True
    raw = tmp_path / "missing"
    raw.mkdir()
    value = runner.measure(work, raw)
    assert not value["runtime_ok"]
    mode.update(missing=False, cpu_fail=True)
    raw = tmp_path / "cpu-fail"
    raw.mkdir()
    assert not runner.measure(work, raw)["runtime_ok"]


def test_cold_replay(tmp_path, monkeypatch):
    """SCENARIO-REPORT-9724-PUBLICATION: authenticate reductions and reject changed evidence."""
    arrays = array_fixture(tmp_path)
    cpu_path = tmp_path / "cpu.json"
    d.atomic_json(cpu_path, arrays)
    gpu_path = tmp_path / "gpu.json"
    d.atomic_json(gpu_path, dict(units=arrays["units"][:2]))
    row = dict(
        d.ladder(sample_work())[0],
        worker_reference=d.methods.ref(gpu_path),
        cpu_reference_rows=runner.ablation_reduce(dict(units=arrays["units"][:2]), arrays),
    )
    path = tmp_path / "canary.npy"
    np.save(path, np.ones((3, 4), dtype="float32"))
    canary = d.reduce_canary(
        dict(
            d.ladder(sample_work())[0],
            cpu_reference_rows=row["cpu_reference_rows"],
            worker_reference=row["worker_reference"],
        ),
        [d.methods.ref(path)] * 20,
    )
    err = tmp_path / "stderr"
    err.write_text("backend_ptrs.size() = 1")
    runtime = dict(
        arrays,
        cpu_worker_reference=d.methods.ref(cpu_path),
        ablation_rows=[row],
        determinism_canary_rows=[canary],
        supplemental_padded_prefix_rows=[],
        cpu_only_isolation_receipt=dict(
            d.cpu_isolation(err.read_text(), ""), stderr_reference=d.methods.ref(err)
        ),
    )
    rows, summary = d.alignment(runtime)
    runtime.update(cpu_reference_rows=rows, cpu_alignment_summary=summary)
    runtime_path = tmp_path / "runtime.json"
    primary = tmp_path / "primary.json"

    def save():
        d.atomic_json(runtime_path, runtime)
        d.atomic_json(primary, dict(runtime_reference_sidecar=d.methods.ref(runtime_path)))

    monkeypatch.setattr(runner.baseline.prior, "replay", lambda p: dict(passed=True))
    save()
    assert runner.replay(primary)["passed"]
    for key in [
        "ablation_rows",
        "determinism_canary_rows",
        "cpu_only_isolation_receipt",
        "cpu_alignment_summary",
    ]:
        previous = deepcopy(runtime[key])
        if key == "ablation_rows":
            runtime[key][0]["cpu_reference_rows"][0]["mean_abs_delta_nll"] = 5
        elif key == "determinism_canary_rows":
            runtime[key][0]["glitch_count"] = 1
        elif key == "cpu_only_isolation_receipt":
            runtime[key]["cpu_only_verified"] = False
        else:
            runtime[key]["answer_token_count"] = 0
        save()
        assert not runner.replay(primary)["passed"]
        runtime[key] = previous
    save()
    err.write_text("changed")
    assert not runner.replay(primary)["passed"]
    err.write_text("backend_ptrs.size() = 1")
    monkeypatch.setattr(runner.frozen, "reconstruct_extra", lambda r: [dict(changed=True)])
    assert not runner.replay(primary)["passed"]


def test_main_and_script(tmp_path, monkeypatch):
    """SCENARIO-REPORT-9724-PUBLICATION: CLI worker, invalid date, health and publication."""
    assert runner.main(["--date", "bad"]) == 1
    monkeypatch.setattr(runner, "replay", lambda p: dict(passed=False))
    assert runner.main(["--replay", str(tmp_path / "no")]) == 1
    d.atomic_json(tmp_path / "work.json", {})
    d.atomic_json(tmp_path / "job.json", {})
    monkeypatch.setattr(native, "worker", lambda *a: dict(blocker=None))
    assert runner.main(["--worker", str(tmp_path)]) == 0
    work = sample_work()
    runtime = runtime_fixture()
    monkeypatch.setattr(d, "inspect", lambda root: deepcopy(work))
    monkeypatch.setattr(runner, "measure", lambda *a: deepcopy(runtime))
    monkeypatch.setattr(runner, "qualify", lambda *a: (passing_checks()[:-1], covered_fixture()))

    def fake_run(name, argv, destination, **kwargs):
        destination.mkdir(parents=True, exist_ok=True)
        out = destination / (name + ".out")
        out.write_text("FAILED fixture\n")
        err = destination / (name + ".err")
        err.write_text("")
        return dict(
            name=name,
            argv=argv,
            passed=name == "cold_replay",
            exit_code=0 if name == "cold_replay" else 1,
            timed_out=False,
            stdout_reference=d.methods.ref(out),
            stderr_reference=d.methods.ref(err),
        )

    monkeypatch.setattr(runner, "run", fake_run)

    def publish(output, value, raw):
        d.atomic_json(output, value)
        return dict(published=True)

    monkeypatch.setattr(d.diagnosis, "publish", publish)
    output = tmp_path / (d.NAME + ".json")
    assert runner.main(["--output", str(output)]) == 0
    value = json.loads(output.read_bytes())
    assert value["logit_runtime_ready_score"] == 1
    assert value["health_run"]["failed"] == ["older_runtime_health", "repository_health"]
    assert value["health_run"]["affects_gate"] is False
    work["checks"] = [dict(passed=False)]
    assert runner.main(["--output", str(output)]) == 0
    assert json.loads(output.read_bytes())["verdict_class"] == "null"
    monkeypatch.setattr(runner, "main", lambda: 0)
    with pytest.raises(SystemExit, match="0"):
        runpy.run_path(str(d.ROOT / d.CLI), run_name="__main__")
    runpy.run_path(str(d.ROOT / d.CLI), run_name="import_fixture")


def test_authority_failure_and_budgets(monkeypatch):
    """SCENARIO-REPORT-9724-AUTHORITY: byte drift and external consumers cannot qualify."""
    monkeypatch.setattr(d.frozen.prior, "inspect", lambda root: sample_work())
    with monkeypatch.context() as m:
        m.setattr(d, "sha256_file", lambda p: "changed")
        assert d.inspect(d.ROOT)["checks"][-1]["passed"] is False
    with monkeypatch.context() as m:
        m.setattr(d, "PINS", {})

        def importer(root):
            work = sample_work()
            work["pre_existing_importers"] = ["consumer.py"]
            return work

        m.setattr(d.frozen.prior, "inspect", importer)
        assert d.inspect(d.ROOT)["checks"][-1]["passed"] is False
    cost = dict(
        load_s=1,
        worst_token_s=1,
        serialization_s=1,
        checkpoint_s=1,
        bytes_per_answer=1,
        memory_headroom_bytes=1,
        free_disk_bytes=3 * 1024**3,
    )
    assert len(d.budgets([], cost)) == 3
    assert not any(r["passed"] for r in d.budgets([], cost))


def test_native_rejections_and_heartbeat(tmp_path, monkeypatch):
    """SCENARIO-REPORT-9724-CONTROLS: architecture, roster and GPU-resource validation."""

    class Event:
        def __init__(self):
            self.waits = 0

        def wait(self, n):
            self.waits += 1
            return self.waits > 1

        def set(self):
            pass

    class Thread:
        def __init__(self, **kw):
            self.target = kw["target"]

        def start(self):
            self.target()

        def join(self):
            pass

    monkeypatch.setattr(native.threading, "Event", Event)
    monkeypatch.setattr(native.threading, "Thread", Thread)
    for k in list(os.environ):
        if k.startswith(("CUDA_", "GGML_CUDA_")) or k == "CUBLAS_WORKSPACE_CONFIG":
            monkeypatch.delenv(k)
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "")
    binding = SimpleNamespace(
        Llama=Model, llama_get_memory=lambda p: p, llama_memory_clear=lambda *a: None
    )
    monkeypatch.setitem(sys.modules, "llama_cpp", binding)
    work = sample_work()
    rung = d.ladder(work)[0]
    work["expected_tokens"][0] = 0
    assert (
        "pilot_token_drift"
        in native.worker(work, dict(kind="cpu", rung=rung), tmp_path / "tokens")["blocker"]
    )
    model = Model()
    model.metadata = {}
    binding.Llama = lambda **kw: model
    assert (
        "architecture_drift"
        in native.worker(work, dict(kind="cpu", rung=rung), tmp_path / "arch")["blocker"]
    )
    for k, v in rung["env_vars"].items():
        monkeypatch.setenv(k, v)
    monkeypatch.setattr(
        native.frozen, "telemetry", lambda i: dict(uuid="fixture", used_mb=1, free_mb=1)
    )
    assert (
        "gpu0_unavailable"
        in native.worker(work, dict(kind="ablation", rung=rung), tmp_path / "gpu")["blocker"]
    )


def test_live_substrate_provenance():
    """SCENARIO-REPORT-9724-PUBLICATION: the unchanged verifier recognizes live GGUF work."""
    from scripts import adversarial_verify as verifier

    value = runner.build(
        sample_work(),
        runtime_fixture(),
        passing_checks(),
        covered_fixture(),
        dict(ran=[], passed=[], failed=[], timeouts=[], affects_gate=False),
        3.0,
    )
    assert verifier._classify_current_task_inference_claim(value)["state"] == "live_inference"
    assert value["inference_substrate_id"] == "live_gpu_cuda_qwen35_padded_n256_deterministic_v822"


def test_exact_control_publication(tmp_path):
    """SCENARIO-REPORT-9724-PUBLICATION: exact controls are identity evidence, with raw errors retained."""
    from scripts import verdict_row_consistency_lint as lint

    runtime = runtime_fixture()
    for row in [*runtime["rows"], *runtime["boundary_rows"]]:
        for key in ["same_prompt_comparison", "cross_prompt_comparison", "pad_invariance"]:
            row[key] = dict(
                passed=True,
                bit_exact=True,
                max_abs_logit_error=0.0,
                mean_abs_logit_error=0.0,
                mean_abs_delta_nll=0.0,
                top1_token_agreement_rate=1.0,
            )
    value = runner.build(
        sample_work(),
        runtime,
        passing_checks(),
        covered_fixture(),
        dict(ran=[], passed=[], failed=[], timeouts=[], affects_gate=False),
        3.0,
    )
    path = tmp_path / "candidate.json"
    d.atomic_json(path, value)
    assert lint.check_artifact(path)[0] == "ok"
    assert runtime["rows"][0]["same_prompt_comparison"]["top1_token_agreement_rate"] == 1.0
    assert value["rows"][0]["same_prompt_comparison"]["max_abs_logit_error"] == 0.0
    assert value["cpu_reference_rows"][0]["top1_token_agreement_rate"] == 1.0
