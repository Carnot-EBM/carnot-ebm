"""REQ-REPORT-9981-AUTHORITY/EXACT/CPU/PUBLICATION: V842 local fixtures only."""

from copy import deepcopy
import json
from pathlib import Path
from types import SimpleNamespace
import sys

import numpy as np
import pytest

from carnot.reporting.current_work_receipt import atomic_json, sha256_file, canonical_hash
from carnot.reporting import pad1024_runtime_9981 as d
from carnot.reporting import pad1024_runtime_runner_9981 as r
from carnot.reporting import pad1024_runtime_worker_9981 as w


@pytest.fixture
def work(tmp_path):
    """Keep fixture provenance independent of historical model modules."""
    model = tmp_path / "model.gguf"
    model.write_bytes(b"embedded tokenizer and weights")
    native = tmp_path / "libggml-cpu.so"
    native.write_bytes(b"native")
    units = [
        dict(
            unit_id=f"pilot-{i}",
            prefix_tokens=[0, 1],
            answer_tokens=(
                [2, 1, 3, 0] * (1 if i == 0 else 22) + [2] * (0 if i == 0 else (5 if i == 5 else 0))
            ),
        )
        for i in range(8)
    ]
    config = dict(
        env_vars=d.ENV,
        llama_kwargs=dict(model_path=str(model)),
        pad_length=1024,
        rung_id=d.RUNG_IDS[0],
    )
    return dict(
        model=dict(model_path=str(model), sha256=sha256_file(model)),
        native_libraries=[d.ref(native)],
        units=units,
        pad_token_id=4,
        config=config,
        rung_ids=d.RUNG_IDS,
        source_references=[],
        historical_receipts={},
    )


def test_source_authentication(work, tmp_path, monkeypatch):
    """SCENARIO-REPORT-9981-AUTHORITY: roster/native tampering fails closed."""
    old = dict(work=work, qualified_runtime_config_pad1024=work["config"])
    old["qualified_runtime_config_pad512"] = work["config"]
    p = tmp_path / d.UPSTREAM
    p.parent.mkdir(parents=True)
    atomic_json(p, old)
    monkeypatch.setattr(d, "PIN", sha256_file(p))
    rows = [
        dict(item_id=str(i), tokens_cond=[0] * n + [2, 1, 3], answer_start=n, answer_token_count=3)
        for i, n in enumerate([510, 612, 714, 816, 918, 1021])
    ]
    roster = tmp_path / "public_roster.json"
    atomic_json(roster, dict(rows=rows))
    authority = tmp_path / d.ROSTER_UPSTREAM
    atomic_json(authority, dict(public_roster_reference=d.ref(roster)))
    monkeypatch.setattr(d, "ROSTER_PIN", sha256_file(authority))
    actual = d.source(tmp_path)
    assert actual["config"]["llama_kwargs"]["n_batch"] == 1024
    assert actual["config"]["llama_kwargs"]["n_ctx"] == 1024
    assert len(actual["units"]) == 8
    assert actual["units"][0]["probe_token_count"] == 513
    assert actual["units"][5]["probe_token_count"] == 1024
    assert actual["embedded_tokenizer"]["sha256"] == work["model"]["sha256"]
    rows[0]["answer_token_count"] = 4
    atomic_json(roster, dict(rows=rows))
    atomic_json(authority, dict(public_roster_reference=d.ref(roster)))
    monkeypatch.setattr(d, "ROSTER_PIN", sha256_file(authority))
    with pytest.raises(ValueError, match="answer_alignment"):
        d.source(tmp_path)
    rows[0]["answer_token_count"] = 3
    atomic_json(roster, dict(rows=rows[:5]))
    atomic_json(authority, dict(public_roster_reference=d.ref(roster)))
    monkeypatch.setattr(d, "ROSTER_PIN", sha256_file(authority))
    with pytest.raises(ValueError, match="insufficient"):
        d.source(tmp_path)
    Path(work["native_libraries"][0]["path"]).write_bytes(b"drift")
    with pytest.raises(ValueError, match="drift"):
        d.source(tmp_path)
    p.write_text("{}")
    with pytest.raises(ValueError, match="hash_mismatch"):
        d.source(tmp_path)


def test_exact_majority_and_statistics(tmp_path):
    """SCENARIO-REPORT-9981-EXACT: corruption and nonfinite values fail."""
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
    """SCENARIO-REPORT-9981-CPU: backend logs are mandatory evidence."""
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
        self.scores = np.empty((1024, 5), dtype=np.float32)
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
        self.scores[: len(tokens)] = (np.arange(len(tokens))[:, None] % 5 + 1) * np.arange(
            5
        ) + np.asarray(tokens)[:, None] * np.array([1, 3, 0, 2, 1])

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
        lambda device: dict(
            status="measured",
            uuid="GPU-test",
            used_mb=100,
            free_mb=24000,
            power_w=100.0,
            temperature_c=50.0,
            utilization_gpu_pct=10.0,
        ),
    )
    return binding


def test_worker_and_forward(work, tmp_path, native, monkeypatch):
    """SCENARIO-REPORT-9981-EXACT: AB/BA, fresh and CPU are independent jobs."""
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
    monkeypatch.delenv("GGML_CUDA_FORCE_CUBLAS_COMPUTE_32F", raising=False)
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
    monkeypatch.delenv("GGML_CUDA_FORCE_CUBLAS_COMPUTE_32F", raising=False)
    cpu = w.worker(work, dict(kind="cpu"), tmp_path / "cpu")
    cpu["cpu_isolation"] = d.isolation(cpu, "backend_ptrs.size() = 1")
    runs.append(cpu)
    comparison = deepcopy(runs[0])
    comparison["job"] = dict(kind="comparison", process=0, rung_id=d.RUNG_IDS[1])
    comparison.pop("canary_hashes")
    comparison["env_vars"] = dict(d.ENV)
    comparison["env_vars"].pop("GGML_CUDA_FORCE_CUBLAS_COMPUTE_32F")
    runs.append(comparison)
    return dict(runs=runs, errors=[], selected_rung_id=d.RUNG_IDS[0], rung_results=[])


def complete_checks():
    return [dict(name=name, passed=True) for name in d.REQUIRED]


def complete_coverage():
    return dict(percent_covered=100.0, missing=0, excluded=0, files=d.OWNED)


def test_reducer_gates_replay(work, measured, tmp_path):
    """SCENARIO-REPORT-9981-PUBLICATION: health cannot change current gates."""
    health = dict(
        ran=["old suite"],
        passed=[],
        failed=["old suite"],
        timeouts=[],
        wall_time_s=0.0,
        affects_gate=False,
    )
    value = d.build(work, measured, complete_checks(), complete_coverage(), health, 1.0, {})
    assert value["pad1024_runtime_ready_score"] == value["dual_pass_isolation_ready_score"] == 1
    assert value["honest_verdict"] == "complete_positive_v842_pad1024_runtime"
    assert len(value["cross_process_rows"]) == 36
    assert len(value["dual_pass_isolation_rows"]) == 48
    assert value["cpu_alignment_summary"]["answer_token_count"] == 892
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
        assert d.build(**args)["honest_verdict"] == "complete_null_v842_pad1024_runtime"
    atomic_json(tmp_path / "runtime.json", measured)
    path = tmp_path / "artifact.json"
    r.publish(path, tmp_path, value)
    assert r.replay(path)["passed"]
    value["rows"][0]["passed"] = False
    r.publish(path, tmp_path, value)
    assert "reduction" in r.replay(path)["error"]
    value["reproducibility_checksum"] = "bad"
    atomic_json(path, value)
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
    """REQ-REPORT-9981-PUBLICATION: isolated child jobs retain failures and evidence."""

    def command(name, argv, raw, timeout):
        job = json.loads((raw / "job.json").read_bytes())
        current = json.loads((raw / "work.json").read_bytes())
        for key in d.ENV:
            monkeypatch.delenv(key, raising=False)
        for key, val in (
            {"CUDA_VISIBLE_DEVICES": ""} if job["kind"] == "cpu" else current["config"]["env_vars"]
        ).items():
            monkeypatch.setenv(key, val)
        w.worker(current, job, raw)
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
    """REQ-REPORT-9981-PUBLICATION: execute all CLI paths with local receipts."""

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
        json.loads(path.read_bytes())["honest_verdict"] == "complete_positive_v842_pad1024_runtime"
    )
    retained = tmp_path / "retained.json"
    atomic_json(retained, measured)
    assert r.main(["--output", str(path), "--reuse-runtime", str(retained)]) == 0
    assert r.main(["--replay", str(path)]) == 0
    assert r.main(["--replay", str(tmp_path / "absent.json")]) == 1
    assert r.main(["--date", "invalid"]) == 1
    child = tmp_path / "child"
    child.mkdir()
    atomic_json(child / "work.json", work)
    atomic_json(child / "job.json", dict(kind="cpu"))
    assert r.main(["--worker", str(child)]) == 0


def test_monitoring_native_failures(work, tmp_path, native, monkeypatch):
    """SCENARIO-REPORT-9981-CPU: absent telemetry and native faults stay explicit."""
    monkeypatch.setattr(
        w.subprocess, "check_output", lambda *args, **kw: "1, GPU-test, 123, 24000, 100, 50, 10"
    )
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
    """SCENARIO-REPORT-9981-PUBLICATION: safety deadlines kill whole child groups."""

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
    """REQ-REPORT-9981-PUBLICATION: coverage measures statements, never old modules."""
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
    """REQ-REPORT-9981-PUBLICATION: the launcher runs the V842 entry point."""
    import runpy

    monkeypatch.setattr(sys, "argv", [d.CLI, "--date", "invalid"])
    with pytest.raises(SystemExit) as status:
        runpy.run_path(str(d.ROOT / d.CLI), run_name="__main__")
    assert status.value.code == 1


def test_incomplete_panels_and_import_boundaries(work, measured):
    """SCENARIO-REPORT-9981-EXACT: partial processes fail without blocking publication."""
    broken = deepcopy(measured)
    broken["runs"][1]["records"].pop()
    broken["runs"][-2]["records"].clear()
    broken["runs"][3]["records"].clear()
    value = d.build(work, broken, complete_checks(), complete_coverage(), {}, 0.0, {})
    assert value["verdict_class"] == "null"
    assert value["pad1024_runtime_ready_score"] == value["dual_pass_isolation_ready_score"] == 0
    import ast

    for path in [*d.OWNED, d.TEST]:
        for node in ast.walk(ast.parse((d.ROOT / path).read_text())):
            if isinstance(node, ast.Import | ast.ImportFrom):
                names = [alias.name for alias in node.names]
                if isinstance(node, ast.ImportFrom):
                    names.append(node.module or "")
                assert not any("v824" in name or "9748" in name for name in names)


def test_scale_aware_alignment():
    """SCENARIO-REPORT-9981-CPU: both scale and short-response floors matter."""
    row = dict(
        answer_token_count=7,
        mean_cpu_nll=1.82,
        mean_abs_delta_nll=0.05484,
        relative_delta_nll=0.05484 / 1.82,
        top1_token_agreement_rate=1.0,
        correlations={k: dict(pearson=0.999) for k in d.STATS},
    )
    row["correlations"]["marginal_energy"]["pearson"] = 0.93589
    assert d.aligned(row)
    assert not d.aligned(dict(row, answer_token_count=20))
    assert not d.aligned(dict(row, relative_delta_nll=0.05001))
    assert not d.aligned(dict(row, mean_abs_delta_nll=0.06001))
    assert not d.aligned(dict(row, top1_token_agreement_rate=0.9499))
    assert not d.aligned(dict(row, relative_delta_nll=float("nan")))
    assert not d.aligned(dict(row, correlations={}))


def test_feature_formulas_and_mae(work, measured):
    """SCENARIO-REPORT-9981-CPU: answer features preserve context sign and D."""
    c = np.array([[1.0, 2.0, 0.0], [0.0, 4.0, 1.0], [2.0, 0.0, 3.0]])
    u = c[1:] + 0.1
    features = d.answer_features(c, u, [1, 0, 2])
    s = d.statistics(c, [1, 0, 2])
    us = d.statistics(u, [0, 2])
    assert features["mean_nll"] == pytest.approx(np.mean(s["nll"]))
    assert features["p95_M"] == pytest.approx(np.quantile(s["marginal_energy"], 0.95))
    assert features["mean_delta_M_ctx"] == pytest.approx(0.1)
    assert features["mean_delta_E_tok_ctx"] == pytest.approx(0.1)
    assert features["mean_delta_nll_ctx"] == pytest.approx(
        np.mean(np.array(s["nll"])[1:] - us["nll"])
    )
    assert features["mean_abs_D"] == pytest.approx(np.mean(np.abs(s["spill"])))
    records = measured["runs"][0]["records"]
    parity = d.feature_parity(work, records, records)
    assert parity["passed"] and all(v == 0 for v in parity["mae"].values())
    assert not d.feature_parity(work, [], records)["passed"]
    bad = deepcopy(records)
    path = Path(bad[0]["logits"]["path"]).with_name("feature-shift.npy")
    np.save(path, d.authenticated(bad[0]["logits"]) + 2)
    bad[0]["logits"] = d.ref(path)
    assert not d.feature_parity(work, bad, records)["passed"]


def test_two_rung_selection_and_shift(work, measured):
    """SCENARIO-REPORT-9981-EXACT: fallback never promotes a partial rung."""
    first = d.reduce(work, measured["runs"])
    assert d.rung_passed(first)
    assert not d.fallback_needed(first)
    bad = deepcopy(first)
    bad["stress_canary_rows"][0]["glitch_count"] = 1
    assert d.fallback_needed(bad) and not d.rung_passed(bad)
    assert d.select_rung([first, bad]) == d.RUNG_IDS[0]
    assert d.select_rung([bad, first]) == d.RUNG_IDS[1]
    assert d.select_rung([bad, bad]) is None
    bad = deepcopy(first)
    bad["dual_pass_isolation_rows"][0]["max_abs_logit_error"] = 1e-9
    assert not d.rung_passed(bad)
    assert d.fallback_needed(bad)
    bad["feature_parity_summary"]["passed"] = False
    assert d.fallback_needed(bad)
    records = measured["runs"][0]["records"]
    audit = d.shift_audit(work, records, records)
    assert audit["status"] == "measured"
    assert len(audit["score_shift_rows"]) == 12
    assert d.shift_audit(work, [], records)["status"] == "unavailable"


@pytest.mark.parametrize("severity", [-1, 0, 1, 2])
def test_verifier_severity_branches(severity):
    """SCENARIO-REPORT-9981-PUBLICATION: one predicate handles all severities."""
    flags = (
        []
        if severity == -1
        else [dict(severity={0: "info", 1: "warning", 2: "critical"}[severity])]
    )
    report = dict(
        loaded=True,
        max_severity=severity,
        warning_count=int(severity == 1),
        critical_count=int(severity == 2),
        flags=flags,
    )
    for exit_code in [0, 1]:
        assert d.verifier_check(report, False, exit_code) is (severity <= 0)
    assert not d.verifier_check(report, True, 0)
    assert not d.verifier_check(report, False, 2)
    assert not d.verifier_check({}, False, 0)


def test_exact_identity_and_telemetry_gate(work, measured):
    """REQ-REPORT-9981-EVIDENCE: exact identity and honest missing monitoring."""
    value = d.build(work, measured, complete_checks(), complete_coverage(), {}, 0, {})
    assert value["milestone"] == "2026.12.842"
    assert value["task_id"] == "exp9981-pad1024-runtime-determinism"
    assert value["experiment_id"] == 9981
    assert value["gate_policy"] == "current_milestone_only_v1"
    assert value["MODEL_SPECS"] == ["unsloth/Qwen3.8-27B-GGUF"]
    assert value["generated_tokens"] == value["label_access_count"] == 0
    assert value["canary_glitch_count"] == 0
    assert value["canary_max_abs_diff"] == 0.0
    assert value["runner_selection"] == "single_gpu_leased_gpu1"
    assert value["target_model"]["sha256"] == work["model"]["sha256"]
    broken = deepcopy(measured)
    for run in broken["runs"]:
        run["gpu_telemetry"] = []
    assert (
        d.build(work, broken, complete_checks(), complete_coverage(), {}, 0, {})[
            "pad1024_runtime_ready_score"
        ]
        == 0
    )


def test_adversarial_receipt_and_phase_clock(tmp_path):
    """REQ-REPORT-9981-PUBLICATION: real subprocess output uses the unified verifier."""
    for report, expected in [
        (dict(reports=[dict(loaded=True, max_severity=-1, flags=[])]), True),
        (dict(reports=[]), False),
        ({}, False),
    ]:
        argv = [sys.executable, "-c", "print(" + repr(json.dumps(report)) + ")"]
        assert r.command("adversarial", argv, tmp_path, 30)["passed"] is expected
    timings = {}
    r.phase(timings, "first", r.time.monotonic(), tmp_path)
    with pytest.raises(ValueError, match="duplicate"):
        r.phase(timings, "first", r.time.monotonic(), tmp_path)
    assert len((tmp_path / "phase_clock.jsonl").read_text().splitlines()) == 1


def test_pooled_cpu_contract_and_independent_isolation(work, measured, monkeypatch):
    """REQ-REPORT-9981-CPU: pooled thresholds gate; per-probe results are diagnostics."""
    original = d.alignment
    monkeypatch.setattr(d, "alignment", lambda *a: dict(original(*a), passed=False))
    summary = d.reduce(work, measured["runs"])
    assert summary["cpu_alignment_summary"]["passed"]
    assert not any(row["passed"] for row in summary["per_unit_rows"])
    no_cpu = deepcopy(measured)
    no_cpu["runs"] = [run for run in no_cpu["runs"] if run["job"]["kind"] != "cpu"]
    value = d.build(work, no_cpu, complete_checks(), complete_coverage(), {}, 0, {})
    assert value["pad1024_runtime_ready_score"] == 0
    assert value["dual_pass_isolation_ready_score"] == 1


def test_retained_measurement_authentication(work, measured, tmp_path):
    """REQ-REPORT-9981-PUBLICATION: reuse only current task, model and native config."""
    path = tmp_path / "runtime.json"
    atomic_json(path, measured)
    assert r.retained_runtime(work, path)["runs"] == measured["runs"]
    bad = deepcopy(measured)
    bad["runs"][0]["target_model"] = dict(sha256="tampered")
    atomic_json(path, bad)
    with pytest.raises(ValueError, match="retained_model"):
        r.retained_runtime(work, path)


def test_retained_worker_and_config_drift(work, measured, tmp_path):
    """SCENARIO-REPORT-9981-RETAINED: pin worker bytes, native parameters and original clocks."""
    path = tmp_path / "runtime.json"
    original = tmp_path / "0-gpu/work.json"
    original.parent.mkdir()
    worker_ref = d.ref(d.ROOT / d.OWNED[1])
    atomic_json(original, dict(code_references=[worker_ref]))
    (tmp_path / "phase_clock.jsonl").write_text("{}\n")
    atomic_json(path, measured)
    assert r.retained_runtime(work, path)["retained_measurement"]["original_phase_clock_reference"]
    bad = deepcopy(measured)
    bad["runs"][0]["llama_kwargs"] = {}
    atomic_json(path, bad)
    with pytest.raises(ValueError, match="retained_config"):
        r.retained_runtime(work, path)
    atomic_json(path, measured)
    atomic_json(original, dict(code_references=[dict(worker_ref, sha256="bad")]))
    with pytest.raises(ValueError, match="retained_worker"):
        r.retained_runtime(work, path)
