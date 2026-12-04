"""REQ-REPORT-9700: independent causal fixtures never count as frozen Qwen work."""

from copy import deepcopy
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from carnot.reporting import logit_runtime_9700 as d
from carnot.reporting import logit_runtime_runner_9700 as runner
from carnot.inference import logit_runtime_9700 as native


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


def test_authority_and_frozen_config():
    """SCENARIO-REPORT-9700-AUTHORITY: authenticate real producer pins, never labels."""
    work = d.inspect(d.ROOT)
    assert len(work["pilot"]) == 6 and len(work["roster"]) == 900
    assert all(c["passed"] for c in work["checks"])
    assert work["recommended_runtime_config"]["mode"] == "single_pass_padded_n256_cap1024"
    assert work["expected_tokens"] == [20, 77, 89, 116, 143, 183]


def test_metric_controls():
    """SCENARIO-REPORT-9700-NUMERICS: reject nonfinite data and distinguish raw/metric parity."""
    z = np.sin(np.arange(8 * 256).reshape(8, 256))
    row = d.metrics(z, z, list(range(8)))
    assert row["passed"] and row["bit_exact"]
    assert not d.metrics(z, z + 2, list(range(8)))["bit_exact"]
    for bad in [np.full_like(z, np.nan), z[:0]]:
        with pytest.raises(ValueError):
            d.metrics(bad, bad, list(range(len(bad))))
    assert d.metrics(z[:1], z[:1], [1])["passed"]


def test_exercise_and_reduction(tmp_path):
    """SCENARIO-REPORT-9700-NUMERICS: six real-shape fixtures plus boundary and cap controls."""
    work = sample_work()
    binding = SimpleNamespace(llama_memory_clear=lambda *a: None, llama_get_memory=lambda c: c)
    model = Model()
    runtime = d.exercise(
        model, work, tmp_path, lambda tokens: native.forward(model, tokens, binding)
    )
    assert len(runtime["rows"]) == 6
    assert len(runtime["boundary_rows"]) == 4
    assert all(r["passed"] for r in [*runtime["rows"], *runtime["boundary_rows"]])
    assert runtime["envelope"]["evaluated_tokens"] == 1024
    assert runtime["rows"] == d.reduce_units(runtime["units"])[:6]
    assert all(len(tokens) <= 1024 for tokens in model.calls)
    mutated = deepcopy(runtime["units"])
    mutated[0]["token_ids_identical"] = False
    assert not d.reduce_units(mutated)[0]["passed"]
    ref = runtime["units"][0]["repeat"]
    p = Path(ref["path"])
    z = np.load(p)
    z[0, 0] += 1
    np.save(p, z)
    with pytest.raises(ValueError):
        d.reduce_units(runtime["units"])


def test_resource_budget_is_not_timing():
    """SCENARIO-REPORT-9700-BUDGET: huge timing is permitted, missing population is not."""
    lengths = [
        dict(unit_id=f"{q}-{s}", qid=f"{q:03}", sibling=s, total_tokens=256)
        for q in range(300)
        for s in range(3)
    ]
    cost = dict(
        load_s=1e9,
        worst_token_s=1e9,
        serialization_s=1,
        checkpoint_s=1,
        bytes_per_answer=10,
        memory_headroom_bytes=1,
        free_disk_bytes=3 * 1024**3,
    )
    assert all(r["passed"] and r["timing_is_gate"] is False for r in d.budgets(lengths, cost))
    assert not all(r["passed"] for r in d.budgets(lengths[:-1], cost))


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


def test_gate_and_live_null():
    """SCENARIO-REPORT-9700-PUBLICATION: failed current checks produce null after a load."""
    work, runtime = sample_work(), runtime_fixture()
    health = dict(
        ran=["old"], passed=[], failed=["old"], timeouts=["old"], wall_time_s=1, affects_gate=False
    )
    value = runner.build(work, runtime, passing_checks(), covered_fixture(), health, 3)
    assert value["logit_runtime_ready_score"] == value["shard_feasible_score"] == 1
    assert (
        value["qualified_runtime_config"]["llama_kwargs"]
        == work["recommended_runtime_config"]["llama_kwargs"]
    )
    assert value["honest_verdict"] == "complete_positive_frozen_logit_runtime"
    for checks, cover in [
        ([], covered_fixture()),
        (passing_checks(), dict(covered_fixture(), percent=99)),
    ]:
        null = runner.build(work, runtime, checks, cover, health, 3)
        assert null["honest_verdict"] == "complete_null_frozen_logit_runtime"
        assert null["qualified_runtime_config"] is None
    runtime = dict(current_work_receipt=receipt(False), blocker="missing")
    assert (
        runner.build(work, runtime, [], {}, health, 3)["inference_substrate_class"]
        == "blocked_no_run"
    )


def test_native_worker(tmp_path, monkeypatch):
    """SCENARIO-REPORT-9700-AUTHORITY: mocked native boundary keeps lease and failure receipts."""
    import os
    import sys

    work = sample_work()
    gpu = dict(index=0, uuid="test-gpu0", used_mb=18000, free_mb=6000)
    pre = dict(model=work["model"], gpu=gpu, gpu_offload_supported=True)

    class Lease:
        def __init__(self):
            self.document = dict(phase="loading")

        def owner_receipt(self):
            return dict(test=True)

        def transition(self, phase, **kwargs):
            self.document["phase"] = phase

        def release(self):
            return dict(released=True)

        def close(self):
            pass

    class Event:
        def __init__(self):
            self.calls = 0

        def wait(self, n):
            self.calls += 1
            return self.calls > 1

        def set(self):
            pass

    class Thread:
        def __init__(self, target, **kwargs):
            self.target = target

        def start(self):
            self.target()

        def join(self):
            pass

    binding = SimpleNamespace(
        Llama=Model, llama_memory_clear=lambda *a: None, llama_get_memory=lambda c: c
    )
    monkeypatch.setitem(sys.modules, "llama_cpp", binding)
    monkeypatch.setattr(native, "preflight", lambda raw: pre)
    monkeypatch.setattr(native, "gpu_state", lambda: gpu)
    monkeypatch.setattr(native, "telemetry", lambda: dict(status="available", **gpu))
    monkeypatch.setattr(native.GpuLease, "acquire", lambda **kwargs: Lease())
    monkeypatch.setattr(d.diagnosis, "verify_runtime_bytes", lambda work: [])
    monkeypatch.setattr(native.threading, "Event", Event)
    monkeypatch.setattr(native.threading, "Thread", Thread)
    monkeypatch.setattr(native.os, "readlink", lambda p: str(tmp_path / "stderr"))
    (tmp_path / "stderr").write_text("offloaded 66/66 layers")
    for k in d.diagnosis.ENV_KEYS:
        monkeypatch.delenv(k, raising=False)
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "0")
    real_cpu = native.cpu_reference

    def fixture_cpu(w, result, raw):
        w["unpadded_cpu_references"] = [
            dict(unit_index=i, logits=result["units"][i]["baseline"]) for i in [0, 1]
        ]
        return real_cpu(w, result, raw)

    monkeypatch.setattr(native, "cpu_reference", fixture_cpu)
    for fault in [
        "none",
        "resources",
        "model",
        "gpu",
        "tokenizer",
        "environment",
        "offload",
        "forward",
        "cpu",
    ]:
        monkeypatch.setattr(
            native.shutil,
            "disk_usage",
            lambda p: SimpleNamespace(free=4 * 1024**3 if fault != "resources" else 0),
        )
        pre["model"] = dict(work["model"], sha256="bad") if fault == "model" else work["model"]
        gpu["free_mb"] = 0 if fault == "gpu" else 6000
        (tmp_path / "stderr").write_text(
            "offloaded 0/66 layers" if fault == "offload" else "offloaded 66/66 layers"
        )
        binding.Llama = Model
        if fault == "cpu":

            def fail_cpu(**kwargs):
                if kwargs.get("n_batch") == 256:
                    raise RuntimeError("CPU load failure")
                return Model(**kwargs)

            binding.Llama = fail_cpu
        if fault == "tokenizer":

            class BadTokenizer(Model):
                def tokenize(self, value, **kwargs):
                    return [1]

            binding.Llama = BadTokenizer
        if fault == "forward":

            class BadForward(Model):
                def eval(self, tokens):
                    raise RuntimeError("native failure")

            binding.Llama = BadForward
        if fault == "environment":
            monkeypatch.setenv("GGML_CUDA_DISABLE_FUSION", "1")
        else:
            monkeypatch.delenv("GGML_CUDA_DISABLE_FUSION", raising=False)
        child = tmp_path / fault
        child.mkdir()
        result = native.worker(work, child)
        assert result["blocker"] is None if fault == "none" else result["blocker"]
        assert (child / "runtime.json").exists()
        if fault in ["offload", "forward"]:
            assert (
                result["current_work_receipt"]["inference_substrate_class"]
                == "model_load_no_generation"
            )


def test_exercise_refuses_nonfinite(tmp_path):
    """SCENARIO-REPORT-9700-NUMERICS: a finite fallback cannot hide corrupt native logits."""
    with pytest.raises(ValueError, match="nonfinite"):
        d.exercise(Model(), sample_work(), tmp_path, lambda t: np.full((len(t), 256), np.nan))


def test_qualify_scope_and_coverage(tmp_path, monkeypatch):
    """SCENARIO-REPORT-9700-PUBLICATION: all current importers run before coverage reduction."""
    calls = []
    monkeypatch.setattr(
        runner,
        "run",
        lambda name, argv, *a, **kw: calls.append((name, argv)) or dict(name=name, passed=True),
    )
    monkeypatch.setattr(runner, "coverage", lambda raw: covered_fixture())
    checks, cover = runner.qualify(tmp_path)
    assert [r["name"] for r in checks] == runner.REQUIRED[:-1]
    assert cover["complete"]
    owned = calls[0][1]
    assert d.TEST in owned and "tests/python/test_logit_runtime_9637.py" not in owned
    monkeypatch.undo()
    monkeypatch.setattr(d.diagnosis, "owned_coverage", lambda raw: dict(owned=d.diagnosis.OWNED))
    assert runner.coverage(tmp_path)["owned"] == d.OWNED


def test_missing_authority_is_terminal(tmp_path):
    """SCENARIO-REPORT-9700-AUTHORITY: missing producer bytes must still yield publishable refusal."""
    work = d.inspect(tmp_path)
    assert work["checks"] and not all(c["passed"] for c in work["checks"])
    assert work["pilot"] == []


def test_private_cli_replay_and_tampering(tmp_path):
    """SCENARIO-REPORT-9700-PUBLICATION: E2E-018/021 private CLI checks outside checkout."""
    import os
    import subprocess
    from coverage import Coverage

    work = d.inspect(d.ROOT)
    tracer = Coverage(data_file=str(tmp_path / ".coverage"), config_file=False)
    tracer.start()
    d.progress("private_fixture_coverage")
    tracer.stop()
    tracer.save()
    covered = runner.coverage(tmp_path)
    runtime = dict(current_work_receipt=receipt(False), blocker="private_fixture_no_model")
    d.atomic_json(tmp_path / "runtime.json", runtime)
    runtime["reference"] = d.methods.ref(tmp_path / "runtime.json")
    health = dict(ran=[], passed=[], failed=[], timeouts=[], wall_time_s=0.0, affects_gate=False)
    value = runner.build(work, runtime, [], covered, health, 3)
    candidate = tmp_path / "candidate.json"
    d.atomic_json(candidate, value)
    assert runner.replay(candidate)["passed"]
    env = dict(os.environ)
    env.pop("PYTHONPATH", None)
    cli = [str(d.ROOT / ".venv/bin/python"), str(d.ROOT / d.CLI)]
    for argv, code in [
        (["--replay", str(candidate)], 0),
        (["--date", "bad"], 1),
        (["--replay", str(tmp_path / "missing.json")], 1),
    ]:
        child = subprocess.run(
            [*cli, *argv], cwd=tmp_path, env=env, capture_output=True, text=True, timeout=120
        )
        assert child.returncode == code, child.stderr + child.stdout
    value["logit_runtime_ready_score"] = 1
    d.atomic_json(candidate, value)
    assert runner.replay(candidate)["error"] == "headline_drift"
    child = subprocess.run(
        [*cli, "--replay", str(candidate)],
        cwd=tmp_path,
        env=env,
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert child.returncode == 1


def test_main_phases(tmp_path, monkeypatch):
    """SCENARIO-REPORT-9700-PUBLICATION: genuine orchestration keeps health outside gates."""
    import sys

    assert runner.main(["--date", "bad"]) == 1
    monkeypatch.setattr(runner, "replay", lambda p: dict(passed=True))
    assert runner.main(["--replay", str(tmp_path / "x")]) == 0
    monkeypatch.setattr(native, "worker", lambda w, p: dict(blocker=None))
    d.atomic_json(tmp_path / "work.json", {})
    assert runner.main(["--worker", str(tmp_path)]) == 0
    work = sample_work()
    calls = []
    monkeypatch.setattr(d, "inspect", lambda root: deepcopy(work))
    monkeypatch.setattr(runner, "qualify", lambda raw: (passing_checks()[:-1], covered_fixture()))

    def fake_run(name, argv, logs, **kwargs):
        calls.append(name)
        logs.mkdir(parents=True, exist_ok=True)
        path = logs / (name + ".log")
        path.write_text("FAILED historical_example\n" if "health" in name else "")
        if name == "measurement":
            d.atomic_json(logs.parent / "runtime.json", runtime_fixture())
        return dict(
            name=name,
            argv=argv,
            passed=True,
            exit_code=0,
            timed_out=False,
            stdout_reference=d.methods.ref(path),
            stderr_reference=d.methods.ref(path),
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
    assert (
        calls.index("cold_replay")
        < calls.index("historical_health")
        < calls.index("repository_health")
    )
    work["checks"] = [dict(passed=False)]
    assert runner.main(["--output", str(output)]) == 0
    assert json.loads(output.read_bytes())["verdict_class"] == "blocked"


def test_primitive_runtime_gate_cannot_be_forged():
    """SCENARIO-REPORT-9700-PUBLICATION: a cached boolean cannot replace cap/reset/resource evidence."""
    work, runtime = sample_work(), runtime_fixture()
    assert d.runtime_valid(work, runtime)
    for key in ["envelope", "boundary_rows", "env_vars", "offload_layers"]:
        broken = deepcopy(runtime)
        broken.pop(key)
        assert not d.runtime_valid(work, broken)
    lengths = [
        dict(unit_id=f"{q}-{s}", qid=f"{q:03}", sibling=s, total_tokens=4)
        for q in range(300)
        for s in range(3)
    ]
    lengths[0]["unit_id"] = lengths[1]["unit_id"]
    cost = dict(
        load_s=1,
        worst_token_s=1,
        serialization_s=1,
        checkpoint_s=1,
        bytes_per_answer=1,
        memory_headroom_bytes=1,
        free_disk_bytes=3 * 1024**3,
    )
    assert not any(r["passed"] for r in d.budgets(lengths, cost))


def test_cold_numeric_reconstruction(tmp_path, monkeypatch):
    """SCENARIO-REPORT-9700-PUBLICATION: rehashed numeric, budget and log edits still fail replay."""
    work = sample_work()
    binding = SimpleNamespace(llama_memory_clear=lambda *a: None, llama_get_memory=lambda c: c)
    model = Model()
    runtime = d.exercise(
        model, work, tmp_path, lambda tokens: native.forward(model, tokens, binding)
    )
    runtime.update(
        current_work_receipt=receipt(), runtime_ok=True, runtime_reference={}, shard_budget_rows=[]
    )
    lengths = [
        dict(unit_id=f"{q}-{s}", qid=f"{q:03}", sibling=s, total_tokens=1)
        for q in range(300)
        for s in range(3)
    ]
    d.atomic_json(tmp_path / "lengths.json", lengths)
    runtime["length_reference"] = d.methods.ref(tmp_path / "lengths.json")
    runtime["cost"] = dict(
        load_s=1,
        worst_token_s=1,
        serialization_s=1,
        checkpoint_s=1,
        bytes_per_answer=1,
        memory_headroom_bytes=1,
        free_disk_bytes=3 * 1024**3,
    )
    runtime["shard_budget_rows"] = d.budgets(lengths, runtime["cost"])
    monkeypatch.setattr(d, "inspect", lambda root: deepcopy(work))
    cover = covered_fixture()
    cover["raw"] = str(tmp_path)
    monkeypatch.setattr(runner, "coverage", lambda path: deepcopy(cover))
    log = tmp_path / "log"
    log.write_text("intact")
    checks = passing_checks()
    for check in checks:
        check.update(stdout_reference=d.methods.ref(log), stderr_reference=d.methods.ref(log))
    health = dict(ran=[], passed=[], failed=[], timeouts=[], wall_time_s=0, affects_gate=False)

    def write(rt):
        d.atomic_json(tmp_path / "runtime.json", rt)
        rt = dict(rt, reference=d.methods.ref(tmp_path / "runtime.json"))
        value = runner.build(work, rt, checks, cover, health, 3)
        d.atomic_json(tmp_path / "candidate.json", value)
        return value

    value = write(runtime)
    candidate = tmp_path / "candidate.json"
    assert runner.replay(candidate)["passed"]
    for kind in ["rows", "envelope", "budget", "cpu"]:
        bad = deepcopy(runtime)
        if kind == "rows":
            bad["rows"][0]["passed"] = False
        if kind == "envelope":
            bad["envelope"]["statistics"]["status"] = "changed"
        if kind == "budget":
            bad["shard_budget_rows"][0]["passed"] = False
        if kind == "cpu":
            bad["cpu_reference_rows"] = [dict(passed=True)]
        write(bad)
        assert not runner.replay(candidate)["passed"]
    write(runtime)
    log.write_text("tampered")
    assert runner.replay(candidate)["error"] == "validation_log_drift"
    log.write_text("intact")
    monkeypatch.setattr(runner, "coverage", lambda path: {})
    assert runner.replay(candidate)["error"] == "coverage_drift"
    monkeypatch.setattr(d, "inspect", lambda root: {})
    assert runner.replay(candidate)["error"] == "authority_or_code_drift"


def test_forward_padded_exact_native_contract(monkeypatch):
    """SCENARIO-REPORT-9700-NUMERICS: one eval, clear first, slice original length."""
    import sys

    clears = []
    binding = SimpleNamespace(
        llama_memory_clear=lambda *a: clears.append(a), llama_get_memory=lambda c: c
    )
    monkeypatch.setitem(sys.modules, "llama_cpp", binding)
    model = Model()
    a = native.forward_padded(model, [2, 3, 4])
    assert a.shape == (3, 256) and a.dtype == np.float32
    assert model.calls == [[2, 3, 4] + [255] * 253] and clears
    assert np.array_equal(a, native.forward_padded(model, [2, 3, 4], pad_token_id=0))
    for tokens in [[], [1] * 257]:
        with pytest.raises(ValueError, match="invalid_padded_length"):
            native.forward_padded(model, tokens)
    model.scores[:] = np.nan
    model.eval = lambda t: None
    with pytest.raises(ValueError, match="nonfinite"):
        native.forward_padded(model, [1])


def test_overlength_panel_refused(tmp_path):
    """SCENARIO-REPORT-9700-BUDGET: no silent truncation to the fixed batch."""
    work = sample_work()
    work["pilot"][0]["answer_text"] = "x" * 300
    with pytest.raises(ValueError, match="invalid_padded_length"):
        d.exercise(Model(), work, tmp_path, lambda tokens: None)


def test_padding_bound_and_cpu_support():
    """SCENARIO-REPORT-9700-BUDGET: the entire population must fit the fixed batch."""
    lengths = [
        dict(unit_id=f"{q}-{s}", qid=str(q), sibling=s, total_tokens=256)
        for q in range(300)
        for s in range(3)
    ]
    cost = dict(
        load_s=1,
        worst_token_s=1e9,
        serialization_s=1,
        checkpoint_s=1,
        bytes_per_answer=1,
        memory_headroom_bytes=1,
        free_disk_bytes=3 * 1024**3,
    )
    assert all(r["passed"] and r["evaluated_tokens"] == 300 * 256 for r in d.budgets(lengths, cost))
    lengths[0]["total_tokens"] = 257
    assert not any(r["passed"] for r in d.budgets(lengths, cost))
    row = dict(
        passed=True,
        top1_token_agreement_rate=1,
        mean_abs_delta_nll=0,
        correlations={k: dict(status="measured", pearson=1) for k in d.STATISTICS},
    )
    assert d.cpu_aligned(row)
    row["correlations"]["spill"] = dict(status="constant_not_applicable", pearson=None)
    assert not d.cpu_aligned(row)
