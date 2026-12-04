"""REQ-REPORT-9748-ABLATION/CONSENSUS/ALIGNMENT/PUBLICATION: local fixtures only."""

from collections import deque
from pathlib import Path

import numpy as np
import pytest

from carnot.reporting import runtime_determinism_9748 as d
from carnot.reporting import runtime_determinism_runner_9748 as r
from carnot.reporting import runtime_determinism_worker_9748 as w


@pytest.mark.parametrize(
    "values,passes",
    [([1, 1, 1], 3), ([9, 1, 1, 1], 4), ([9, 9, 1, 1, 1], 5), ([9, 8, 7, 1, 1, 1], 6)],
)
def test_consensus_exact_quorum(values, passes):
    """SCENARIO-REPORT-9748-CONSENSUS: repeated glitches cannot win with two votes."""
    queue = deque(np.asarray([[v]], dtype=np.float32) for v in values)
    vector, receipt = d.consensus(queue.popleft)
    assert vector.item() == 1
    assert receipt["passes"] == passes
    assert receipt["raw_hashes"].count(receipt["winner_sha256"]) == 3
    summary = d.consensus_summary([receipt])
    assert summary["total_raw_forwards"] == passes
    assert summary["mean_passes_per_call"] == passes
    assert summary["retry_overhead_ratio"] == passes / 3
    assert summary["single_pass_glitch_rate"] == (passes - 3) / passes


def test_consensus_exhaustion_and_majority():
    """REQ-REPORT-9748-ABLATION: repeat zero is not a privileged baseline."""
    queue = deque(np.asarray([[v]], dtype=np.float32) for v in [1, 1, 2, 2, 3, 3, 4])
    with pytest.raises(ValueError, match="consensus_no_quorum"):
        d.consensus(queue.popleft)
    row = d.majority(["bad", "good", "good", "good"])
    assert row["canonical_sha256"] == "good"
    assert row["glitch_count"] == 1 and row["glitch_indices"] == [0]
    assert row["distinct_hashes"] == {"bad": 1, "good": 3}
    with pytest.raises(ValueError, match="empty_canary"):
        d.majority([])
    assert not d.majority(["a", "b"])["has_majority"]
    assert d.consensus_summary([])["total_raw_forwards"] == 0


@pytest.mark.parametrize(
    "text,expected",
    [
        ("n_backends = 1", True),
        ("backend_ptrs.size() = 1", True),
        ("", False),
        ("n_backends = 2", False),
        ("n_backends = 1\nCUDA0 compute buffer", False),
        ("n_backends = 1\noffloaded 0/65 layers", False),
        ("n_backends = 1\nn_backends = 1", False),
    ],
)
def test_cpu_isolation(text, expected):
    """SCENARIO-REPORT-9748-ALIGNMENT: CPU isolation needs positive stderr proof."""
    runtime = dict(env_vars={"CUDA_VISIBLE_DEVICES": ""}, llama_kwargs={"n_gpu_layers": 0})
    assert d.isolation(runtime, text)["cpu_only_verified"] is expected


def test_exact_alignment_and_hash(tmp_path):
    """REQ-REPORT-9748-ALIGNMENT: bounds and authenticated arrays reject drift."""
    z = np.asarray([[3.0, 1.0, 0.0], [0.0, 2.0, 1.0], [1.0, 0.0, 4.0], [2.0, 3.0, 0.0]])
    assert d.exact(z, z)["passed"]
    assert not d.exact(z, z + 1)["passed"]
    for other in [z[:1], np.full_like(z, np.nan)]:
        with pytest.raises(ValueError):
            d.exact(z, other)
    assert d.alignment(z, z, [0, 1, 2, 0])["passed"]
    assert not d.aligned({})
    assert d.correlation([1], [1])["pearson"] is None
    p = tmp_path / "a.npy"
    np.save(p, z)
    ref = d.ref(p)
    assert np.array_equal(d.authenticated(ref), z)
    p.write_bytes(b"changed")
    with pytest.raises(ValueError, match="hash_mismatch"):
        d.authenticated(ref)


def test_rungs():
    """REQ-REPORT-9748-ABLATION: all new controls enable flash attention on GPU1."""
    rows = d.ladder({"llama_kwargs": {}})
    assert len(rows) == 3
    for row in rows:
        assert row["env_vars"]["CUDA_VISIBLE_DEVICES"] == "1"
        assert row["llama_kwargs"]["flash_attn"] is True
        assert row["llama_kwargs"]["n_batch"] == row["llama_kwargs"]["n_ubatch"] == 256
    assert rows[2]["env_vars"]["GGML_CUDA_DISABLE_FUSION"] == "1"


@pytest.fixture
def panel(tmp_path):
    """REQ-REPORT-9748-ALIGNMENT: a private varying-logit panel has no old test imports."""
    import json

    rng = np.random.default_rng(9748)
    units, records = [], []
    for i in range(10):
        count = 74 if i == 5 else 75
        tokens = rng.integers(0, 8, count).tolist()
        units.append(dict(unit_id=f"unit-{i}", prefix_tokens=[0], answer_tokens=tokens))
        path = tmp_path / f"unit-{i}.npy"
        np.save(path, rng.normal(size=(count, 8)).astype(np.float32))
        records.append(dict(unit_index=i, unit_id=f"unit-{i}", logits=d.ref(path)))
    work = dict(
        units=units,
        model=dict(model_path="frozen.gguf", sha256="not-live"),
        llama_kwargs={},
        pad_token_id=7,
        source_references=[],
    )
    runtime = tmp_path / "runtime.json"
    runtime.write_text(json.dumps({}))
    return work, records


def test_summarize_and_source(panel, tmp_path, monkeypatch):
    """REQ-REPORT-9748-ALIGNMENT: six-unit N and byte authority are verified independently."""
    import json

    work, records = panel
    rows, summary = d.summarize(records[:6], records[:6], work, 6)
    assert len(rows) == 6 and summary["passed"] and summary["answer_token_count"] == 449
    assert not d.summarize([], [], work, 2)[1]["passed"]
    with pytest.raises(ValueError, match="cpu_unit_mismatch"):
        d.summarize(records[:1], [dict(records[0], unit_index=3)], work, 1)
    native = tmp_path / "model.gguf"
    native.write_bytes(b"private-native")
    work["model"].update(model_path=str(native), sha256=d.sha256_file(native))
    runtime = dict(
        units=[
            dict(unit_id=u["unit_id"], prepared={k: v for k, v in u.items() if k != "unit_id"})
            for u in work["units"]
        ],
        cpu_records=records[:6],
        pad_token_id=7,
    )
    runtime_path = tmp_path / "frozen-runtime.json"
    runtime_path.write_text(json.dumps(runtime))
    authority = dict(
        work=dict(work, native_libraries=[]),
        qualified_runtime_config=dict(llama_kwargs={}),
        runtime_reference_sidecar=d.ref(runtime_path),
    )
    a, b = tmp_path / "a.json", tmp_path / "b.json"
    a.write_text(json.dumps(authority))
    b.write_text("{}")
    monkeypatch.setattr(d, "PINS", {str(a): d.sha256_file(a), str(b): d.sha256_file(b)})
    assert len(d.source(tmp_path)["units"]) == 10
    native.write_bytes(b"changed")
    with pytest.raises(ValueError, match="model_native_drift"):
        d.source(tmp_path)
    native.write_bytes(b"private-native")
    runtime["units"] = []
    runtime_path.write_text(json.dumps(runtime))
    authority["runtime_reference_sidecar"] = d.ref(runtime_path)
    a.write_text(json.dumps(authority))
    d.PINS[str(a)] = d.sha256_file(a)
    with pytest.raises(ValueError, match="pilot_panel_drift"):
        d.source(tmp_path)


@pytest.fixture
def native(monkeypatch):
    """REQ-REPORT-9748-CONSENSUS: scripted native calls verify resets without a GPU."""
    import os
    import sys
    from types import SimpleNamespace
    from unittest.mock import Mock

    for key in list(os.environ):
        if key.startswith(("CUDA_", "GGML_CUDA_")) or key == "CUBLAS_WORKSPACE_CONFIG":
            monkeypatch.delenv(key)

    class Model:
        metadata = {"general.architecture": "qwen35"}
        _ctx = SimpleNamespace(ctx="context")

        def __init__(self, **kwargs):
            self.scores = np.ones((1024, 8), dtype=np.float32)
            self.resets = 0

        def token_eos(self):
            return 7

        def reset(self):
            self.resets += 1

        def eval(self, tokens):
            self.scores = np.tile(np.arange(8, dtype=np.float32), (len(tokens), 1))

        def n_vocab(self):
            return 8

        def close(self):
            pass

    class Lease:
        document = {"phase": "loading"}

        @classmethod
        def acquire(cls, **kwargs):
            return cls()

        def transition(self, phase, **kwargs):
            self.document = {"phase": phase}

        def release(self):
            return dict(released=True)

        def close(self):
            pass

    binding = SimpleNamespace(
        Llama=Model,
        llama_supports_gpu_offload=lambda: True,
        llama_memory_clear=Mock(),
        llama_get_memory=lambda context: context,
    )
    monkeypatch.setitem(sys.modules, "llama_cpp", binding)
    monkeypatch.setattr(w, "GpuLease", Lease)
    monkeypatch.setattr(
        w,
        "telemetry",
        lambda device: dict(index=device, uuid="private-gpu", used_mb=100, free_mb=24042),
    )
    monkeypatch.setattr(d, "progress", lambda phase: None)
    return binding


@pytest.mark.parametrize(
    "kind,pad,mode",
    [
        ("cpu", 256, "single_pass"),
        ("cpu", 1024, "single_pass"),
        ("stress", 256, "single_pass"),
        ("consensus", 256, "consensus_3of7"),
        ("qualification", 256, "single_pass"),
        ("cross", 256, "single_pass"),
        ("pad1024", 1024, "consensus_3of7"),
    ],
)
def test_worker_lifecycle(native, panel, tmp_path, monkeypatch, kind, pad, mode):
    """REQ-REPORT-9748-ABLATION: real worker control flow owns all synthetic calls."""
    work, _ = panel
    rung = d.ladder(work)[0]
    for key, value in (
        dict(CUDA_VISIBLE_DEVICES="") if kind == "cpu" else rung["env_vars"]
    ).items():
        monkeypatch.setenv(key, value)
    out = w.worker(
        work,
        dict(kind=kind, rung=rung, pad_length=pad, execution_mode=mode, canonical_sha256="unused"),
        tmp_path / kind,
    )
    assert out["error"] is None
    assert out["current_work_receipt"]["invocation_counts"]["model_loads_completed"] == 1
    if kind == "stress":
        assert out["canary"]["repeats_run"] == 200 and out["canary"]["glitch_count"] == 0
    if mode == "consensus_3of7":
        assert out["consensus_telemetry"]["mean_passes_per_call"] == 3
    if kind == "qualification":
        assert len(out["pad_rows"]) == 6 and all(r["passed"] for r in out["pad_rows"])
    assert out["oom_count"] == 0


@pytest.mark.parametrize("failure", ["env", "offload", "vram", "load", "architecture", "forward"])
def test_worker_errors(native, panel, tmp_path, monkeypatch, failure):
    """REQ-REPORT-9748-PUBLICATION: failed native work remains auditable and unloads."""
    work, _ = panel
    rung = d.ladder(work)[0]
    for key, value in rung["env_vars"].items():
        monkeypatch.setenv(key, value)
    if failure == "env":
        monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "0")
    if failure == "offload":
        native.llama_supports_gpu_offload = lambda: False
    if failure == "vram":
        monkeypatch.setattr(w, "telemetry", lambda device: dict(free_mb=0))
    if failure == "load":

        def broken(**kwargs):
            raise RuntimeError("out of memory")

        native.Llama = broken
    if failure == "architecture":
        monkeypatch.setattr(native.Llama, "metadata", {})
    if failure == "forward":

        def broken_forward(*args):
            raise ValueError("forward failed")

        monkeypatch.setattr(w, "forward", broken_forward)
    result = w.worker(
        work, dict(kind="qualification", rung=rung, pad_length=256), tmp_path / failure
    )
    assert result["error"]
    assert result["oom_count"] == int(failure == "load")


def test_forward_validation(native):
    """REQ-REPORT-9748-CONSENSUS: each pass clears full memory and rejects bad logits."""
    model = native.Llama()
    assert w.forward(model, [1, 2], 4, 7, native).shape == (2, 8)
    assert model.resets == 1 and native.llama_memory_clear.call_args.args[-1] is True
    with pytest.raises(ValueError, match="invalid_padded_length"):
        w.forward(model, [], 4, 7, native)
    model.eval = lambda tokens: None
    model.scores[:] = np.nan
    with pytest.raises(ValueError, match="nonfinite"):
        w.forward(model, [1, 2], 4, 7, native)


@pytest.fixture
def measured(panel):
    """REQ-REPORT-9748-PUBLICATION: a complete local receipt exercises both score reducers."""
    work, _ = panel
    okay = dict(passed=True, bit_exact=True, max_abs_logit_error=0.0)
    canary = dict(repeats_run=200, glitch_count=0, has_majority=True, cpu_alignment_passed=True)
    runtime = dict(
        selected=d.ladder(work)[0],
        execution_mode="single_pass",
        stress_canary_rows=[canary],
        qualification=dict(pad_rows=[okay] * 6),
        cpu_alignment_summary=dict(passed=True),
        cross_process_rows=[okay] * 21,
        cpu_isolation=[dict(cpu_only_verified=True)] * 2,
        pad1024=dict(
            canary=dict(canary, repeats_run=30),
            pad_rows=[okay] * 3,
            oom_count=0,
            gpu_telemetry=[dict(used_mb=20000, free_mb=4000)],
        ),
        pad1024_cpu_summary=dict(passed=True),
    )
    checks = [dict(name=name, passed=True) for name in d.REQUIRED]
    covered = dict(percent_covered=100.0, missing=0, excluded=0, files=d.OWNED)
    health = dict(ran=[], passed=[], failed=[], timeouts=[], wall_time_s=0.0, affects_gate=False)
    return work, runtime, checks, covered, health


def test_readiness_policy(measured):
    """REQ-REPORT-9748-PUBLICATION: historical failures cannot alter owned readiness."""
    from copy import deepcopy

    work, runtime, checks, covered, health = measured
    positive = d.build(*measured, 12.0, {})
    assert positive["verdict_class"] == "positive"
    assert positive["runtime_determinism_ready_score"] == positive["pad1024_ready_score"] == 1
    health["failed"] = ["historical"]
    assert d.build(*measured, 12.0, {})["verdict_class"] == "positive"
    for changed in ["coverage", "checks", "cross", "pad", "cpu"]:
        rt, cs, cv = deepcopy(runtime), deepcopy(checks), deepcopy(covered)
        if changed == "coverage":
            cv["percent_covered"] = 99.0
        if changed == "checks":
            cs.pop()
        if changed == "cross":
            rt["cross_process_rows"] = []
        if changed == "pad":
            rt["pad1024"]["oom_count"] = 1
        if changed == "cpu":
            rt["cpu_isolation"][0]["cpu_only_verified"] = False
        out = d.build(work, rt, cs, cv, health, 12.0, {})
        assert out["honest_verdict"] == "complete_null_v824_runtime_determinism"
    runtime.update(
        execution_mode="consensus_3of7",
        stress_canary_rows=[dict(glitch_count=4)] * 3,
        consensus_canary_rows=[
            dict(repeats_run=100, glitch_count=0, has_majority=True, canonical_match=True)
        ],
    )
    assert d.build(*measured, 12.0, {})["verdict_class"] == "positive"
    assert "consensus" in d.build(*measured, 12.0, {})["root_cause_classification"]
    assert not d.controls([dict(passed=True, bit_exact=True, max_abs_logit_error=1.0)], 1)


@pytest.fixture
def fake_commands(panel, tmp_path, monkeypatch):
    """REQ-REPORT-9748-ABLATION: independent synthetic subprocess artifacts drive orchestration."""
    import json

    work, records = panel
    settings = dict(glitch=False, missing=False, failed=False, qmissing=False, aligned=True)

    def fake(name, argv, raw, timeout):
        raw.mkdir(parents=True, exist_ok=True)
        stdout, stderr = raw / (name + ".stdout"), raw / (name + ".stderr")
        stdout.write_text("")
        stderr.write_text("n_backends = 1\n")
        if "--worker" in argv and not settings["missing"]:
            job = json.loads((raw / "job.json").read_text())
            kind, pad = job["kind"], job["pad_length"]
            count = 6 if kind in ["qualification", "cross"] or kind == "cpu" and pad == 256 else 2
            rs = records[:count] + ([records[7]] if kind in ["cross", "pad1024"] else [])
            if kind == "qualification" and settings["qmissing"]:
                rs = []
            baseline = d.authenticated(records[7]["logits"])
            digest = d.vector_hash(baseline)
            n = dict(stress=200, consensus=100, pad1024=30).get(kind, 1)
            hashes = [digest] * n
            if settings["glitch"] and kind == "stress":
                hashes[0] = "glitch"
            canary = dict(
                d.majority(hashes), canonical_vector=records[7]["logits"], canonical_match=True
            )
            result = dict(
                error=None,
                records=rs,
                canary=canary,
                env_vars={"CUDA_VISIBLE_DEVICES": ""} if kind == "cpu" else job["rung"]["env_vars"],
                llama_kwargs=dict(n_gpu_layers=0),
                oom_count=0,
                current_work_receipt=dict(invocation_counts={}),
                gpu_telemetry=[dict(used_mb=18000, free_mb=6000)],
                consensus_telemetry=dict(total_raw_forwards=300),
                pad_rows=[dict(passed=True, bit_exact=True, max_abs_logit_error=0.0)]
                * (6 if kind == "qualification" else 3),
            )
            d.atomic_json(raw / "runtime.json", result)
            d.atomic_json(raw / "consensus-calls.json", dict(calls=[]))
        return dict(
            name=name,
            argv=argv,
            passed=not settings["failed"],
            exit_code=0,
            timed_out=False,
            wall_time_s=1.0,
            stdout_reference=d.ref(stdout),
            stderr_reference=d.ref(stderr),
        )

    monkeypatch.setattr(r, "command", fake)
    monkeypatch.setattr(
        d,
        "summarize",
        lambda gpu, cpu, work, count: (
            [dict(correlations={k: dict(pearson=1.0) for k in d.STATS})] * count,
            dict(passed=settings["aligned"]),
        ),
    )
    return settings


@pytest.mark.parametrize(
    "variant", ["clean", "consensus", "unaligned", "missing", "failed", "qmissing", "deadline"]
)
def test_measure_orchestration(fake_commands, panel, tmp_path, variant):
    """REQ-REPORT-9748-ABLATION/ALIGNMENT: all stages stay serial and failures close gates."""
    work, _ = panel
    if variant == "consensus":
        fake_commands["glitch"] = True
    if variant == "unaligned":
        fake_commands.update(glitch=True, aligned=False)
    if variant in ["missing", "failed", "qmissing"]:
        fake_commands[variant] = True
    out = r.measure(
        work, tmp_path / "measurement", budget=-1.0 if variant == "deadline" else 3300.0
    )
    if variant == "consensus":
        assert out["execution_mode"] == "consensus_3of7"
        assert len(out["stress_canary_rows"]) == 3
        assert len(out["cross_process_rows"]) == 21
    if variant == "clean":
        assert len(out["stress_canary_rows"]) == 1
        assert len(out["worker_references"]) == 8
        assert len(d.authenticated(out["worker_references"][0])["records"]) == 6
        assert len(out["cross_process_rows"]) == 21
    if variant in ["missing", "failed", "deadline"]:
        assert out["errors"]


def test_command_and_telemetry(tmp_path, monkeypatch):
    """REQ-REPORT-9748-PUBLICATION: process safety timeouts retain both log references."""
    import sys
    from unittest.mock import Mock

    okay = r.command("okay", [sys.executable, "-c", 'print("ok")'], tmp_path, 10.0)
    assert okay["passed"] and Path(okay["stdout_reference"]["path"]).read_text().strip() == "ok"
    failed = r.command("failed", [sys.executable, "-c", "raise SystemExit(3)"], tmp_path, 10.0)
    assert failed["exit_code"] == 3 and not failed["passed"]
    timeout = r.command(
        "timeout", [sys.executable, "-c", "import time; time.sleep(60)"], tmp_path, 0.0
    )
    assert timeout["timed_out"] and not timeout["passed"]
    monkeypatch.setattr(w.subprocess, "check_output", Mock(return_value="1, fake-uuid, 123, 456"))
    assert w.telemetry(1)["free_mb"] == 456


def test_coverage_and_qualify(tmp_path, monkeypatch):
    """REQ-REPORT-9748-PUBLICATION: real coverage counts and importer scans are owned."""
    import coverage

    root = tmp_path / "root"
    for directory in ["python", "tests", "scripts"]:
        (root / directory).mkdir(parents=True)
    module = root / "python" / "owned.py"
    module.write_text("value = 1\n")
    cov = coverage.Coverage(data_file=str(tmp_path / "coverage"), config_file=False)
    cov.start()
    exec(compile(module.read_text(), str(module), "exec"), {})
    cov.stop()
    cov.save()
    monkeypatch.setattr(d, "ROOT", root)
    monkeypatch.setattr(d, "OWNED", ["python/owned.py"])
    assert r.owned_coverage(tmp_path)["percent_covered"] == 100.0
    monkeypatch.setattr(r, "owned_coverage", lambda raw: dict(percent_covered=100.0))
    monkeypatch.setattr(r, "command", lambda name, argv, raw, timeout: dict(name=name, passed=True))
    checks, _ = r.qualify(tmp_path)
    assert checks[1]["passed"]
    (root / "tests" / "consumer.py").write_text("import owned\n")
    checks, _ = r.qualify(tmp_path)
    assert not checks[1]["passed"] and checks[1]["importers"] == ["tests/consumer.py"]


def test_health_records(tmp_path, monkeypatch):
    """REQ-REPORT-9748-PUBLICATION: health failures/timeouts remain separate evidence."""
    for passed in [True, False]:
        log = tmp_path / "health.txt"
        log.write_text("FAILED old_case\nERROR old_import\nE failure detail\n")
        monkeypatch.setattr(
            r,
            "command",
            lambda name, argv, raw, timeout, passed=passed: dict(
                name=name,
                argv=argv,
                passed=passed,
                timed_out=not passed,
                wall_time_s=1.0,
                stdout_reference=d.ref(log),
                stderr_reference=d.ref(log),
            ),
        )
        result = r.health_run(tmp_path)
        assert result["affects_gate"] is False
        assert len(result["failure_details"]) == 6
        assert bool(result["failed"]) is not passed
        assert bool(result["timeouts"]) is not passed


def test_main_worker_and_date(tmp_path, monkeypatch):
    """REQ-REPORT-9748-PUBLICATION: CLI rejects wrong dates and propagates worker failure."""
    import json

    assert r.main(["--date", "20260101"]) == 1
    for name in ["work", "job"]:
        (tmp_path / (name + ".json")).write_text(json.dumps({}))
    monkeypatch.setattr(w, "worker", lambda work, job, raw: dict(error=None))
    assert r.main(["--worker", str(tmp_path)]) == 0
    monkeypatch.setattr(w, "worker", lambda work, job, raw: dict(error="failed"))
    assert r.main(["--worker", str(tmp_path)]) == 1


def test_main_private_replay_and_tamper(measured, tmp_path, monkeypatch):
    """SCENARIO-REPORT-9748-PUBLICATION: outside-checkout replay rejects changed scores."""
    import json
    import os
    import subprocess
    import sys

    work, runtime, checks, covered, health = measured
    monkeypatch.setattr(d, "source", lambda root: work)
    monkeypatch.setattr(r, "measure", lambda work, raw, budget: runtime)
    monkeypatch.setattr(r, "qualify", lambda raw: (checks[:6].copy(), covered))
    monkeypatch.setattr(r, "health_run", lambda raw: health)

    def receipt(name, argv, raw, timeout):
        raw.mkdir(parents=True, exist_ok=True)
        path = raw / (name + ".log")
        path.write_text("private check\n")
        return dict(name=name, passed=True, stdout_reference=d.ref(path))

    monkeypatch.setattr(r, "command", receipt)
    output = tmp_path / "private.json"
    assert r.main(["--output", str(output)]) == 0
    assert r.replay(output)["passed"]
    assert r.main(["--replay", str(output)]) == 0
    cli = str(d.ROOT / d.CLI)
    env = dict(os.environ, COVERAGE_FILE=str(tmp_path / "cli-coverage"))
    assert Path(env["COVERAGE_FILE"]).is_relative_to(tmp_path)
    env.pop("PYTHONPATH", None)
    argv = [
        sys.executable,
        "-m",
        "coverage",
        "run",
        "--rcfile=/dev/null",
        "--parallel-mode",
        "--include=" + ",".join(str(d.ROOT / p) for p in d.OWNED),
        cli,
        "--replay",
        str(output),
    ]
    external = subprocess.run(argv, cwd="/tmp", env=env, text=True, capture_output=True, timeout=30)
    assert external.returncode == 0, external.stdout + external.stderr
    value = json.loads(output.read_text())
    value["runtime_determinism_ready_score"] = 0
    value.pop("reproducibility_checksum")
    value["reproducibility_checksum"] = d.canonical_hash(value)
    d.atomic_json(output, value)
    assert r.replay(output)["error"] == "artifact_reduction_drift"
    external = subprocess.run(argv, cwd="/tmp", env=env, text=True, capture_output=True, timeout=30)
    assert external.returncode == 1 and "artifact_reduction_drift" in external.stdout
    assert r.main(["--replay", str(output)]) == 1
    value["duration_s"] = -1
    d.atomic_json(output, value)
    assert r.replay(output)["error"] == "artifact_checksum_mismatch"
    assert not r.replay(tmp_path / "absent.json")["passed"]
    import coverage

    active = coverage.Coverage.current()
    child = coverage.Coverage(data_file=str(tmp_path / "cli-coverage"), config_file=False)
    child.combine()
    child.load()
    if active is not None:
        active.get_data().update(child.get_data())


def test_nested_evidence_tampering(measured, tmp_path):
    """REQ-REPORT-9748-PUBLICATION: rehashing a sidecar cannot hide changed array bytes."""
    work, runtime, checks, covered, health = measured
    array = tmp_path / "array.npy"
    np.save(array, np.asarray([[1]], dtype=np.float32))
    sidecar = tmp_path / "vectors.json"
    d.atomic_json(sidecar, dict(vector=d.ref(array)))
    runtime["evidence"] = d.ref(sidecar)
    d.atomic_json(tmp_path / "runtime.json", runtime)
    out = tmp_path / "artifact.json"
    r.publish(out, tmp_path, d.build(*measured, 12.0, {}))
    assert r.replay(out)["passed"]
    array.write_bytes(b"tampered")
    assert r.replay(out)["error"] == "evidence_hash_mismatch"


def test_heartbeat_timeout(tmp_path):
    """REQ-REPORT-9748-PUBLICATION: timeout polling emits a heartbeat then ends safely."""
    import sys

    result = r.command(
        "heartbeat", [sys.executable, "-c", "import time; time.sleep(60)"], tmp_path, 0.01
    )
    assert result["timed_out"] and not result["passed"]
