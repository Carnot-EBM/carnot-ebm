"""REQ-V849-C2-RUNTIME-1..6: Check live boundaries and independent replay operands."""

from copy import deepcopy
from datetime import UTC, datetime
import json
from pathlib import Path
import runpy
import subprocess
import sys
import time
from types import SimpleNamespace

import numpy as np
import pytest

from carnot.reporting import zero_shift_chunked1024_runtime_10078 as d


@pytest.fixture
def work():
    return d.source(d.ROOT)


def test_source(work, monkeypatch):
    """SCENARIO-V849-C2-RUNTIME-1: Accept only public TRAIN prompts and pinned controls."""
    assert len(work["long"]) == 100 and len(work["short"]) == 10
    assert len({r["item_id"] for r in work["long"]}) == 100
    assert all(
        r["static_role"] == "TRAIN240" and 512 < len(r["tokens_cond"]) <= 1024 for r in work["long"]
    )
    assert all(r["static_role"].startswith("TRAIN") for r in work["short"])
    cfg = work["configs"]["C2"]
    assert cfg["pad_length"] == 1024
    assert cfg["llama_kwargs"]["n_batch"] == cfg["llama_kwargs"]["n_ubatch"] == 512
    assert cfg["llama_kwargs"]["n_ctx"] == 2048 and cfg["llama_kwargs"]["flash_attn"]
    assert cfg["env_vars"]["CUDA_VISIBLE_DEVICES"] == "1"
    monkeypatch.setattr(d, "PINS", {next(iter(d.PINS)): "sha256:" + "0" * 64})
    with pytest.raises(ValueError):
        d.source(d.ROOT)


@pytest.mark.parametrize(
    "severity,code,expected", [(-1, 0, True), (0, 1, True), (1, 1, False), (2, 2, False)]
)
def test_verifier(severity, code, expected):
    """SCENARIO-V849-C2-RUNTIME-4: All four severity branches fail closed."""
    report = dict(
        loaded=True,
        max_severity=severity,
        flags=[]
        if severity == -1
        else [dict(severity={0: "info", 1: "warn", 2: "critical"}[severity])],
    )
    assert d.verifier_check(report, False, code) is expected
    assert not d.verifier_check(report, True, code)
    assert not d.verifier_check(report, False, 73)


def evidence(work, tmp_path):
    runs = []
    for job in d.jobs(work):
        records = []
        for item in job["panel"]:
            for mode in ("cond", "uncond"):
                path = (
                    tmp_path
                    / f"{job['name']}-{item['item_id'].replace('/', '_').replace(':', '_')}-{mode}.npy"
                )
                np.save(path, np.array([[1.0, 2.0, 4.0], [3.0, 8.0, 2.0]], dtype=np.float32))
                records.append(
                    dict(
                        item_id=item["item_id"],
                        mode=mode,
                        input_token_count=len(item["tokens_" + mode]),
                        logits=d.ref(path),
                        full_logits_sha256="sha256:" + "a" * 64,
                        finite=True,
                        noncollapsed=True,
                    )
                )
        runs.append(
            dict(
                name=job["name"],
                cell=job["cell"],
                pid=100 + len(runs),
                records=records,
                error=None,
                forward_count=len(records),
                oom_count=0,
                gpu_telemetry=[]
                if job["cell"] == "CPU"
                else [
                    dict(
                        milestone=d.MILESTONE,
                        task_id=d.TASK,
                        experiment_id=d.EXPERIMENT,
                        status="measured",
                        index=1,
                    )
                ],
                cpu_only_verified=job["cell"] == "CPU",
                phase_timings_s={},
            )
        )
    return runs


def test_reduction(work, tmp_path):
    """SCENARIO-V849-C2-RUNTIME-3: Recompute exact differences from real operands."""
    runs = evidence(work, tmp_path)
    summary = d.reduce(work, runs)
    assert d.reduce(work, runs, summary["rows"]) == summary
    with pytest.raises(ValueError):
        d.reduce(work, runs, summary["rows"][:-1])
    assert summary["passed"] and summary["max_abs_3proc_diff"] == 0.0
    assert summary["dual_pass_isolation_diff"] == summary["max_abs_c2_vs_c0_diff"] == 0.0
    assert summary["cpu_fp32_reference_c2_vs_c3_summary"]["C2"]["pooled_pearson_r"] >= 0.99
    assert not d.reduce(work, runs[:-1])["passed"]
    invalid = deepcopy(runs)
    invalid[0]["forward_count"] = 1
    assert not d.reduce(work, invalid)["passed"]
    row = runs[2]["records"][0]
    np.save(row["logits"]["path"], np.array([[1.0, 3.0, 4.0], [3.0, 8.0, 2.0]], dtype=np.float32))
    row["logits"] = d.ref(Path(row["logits"]["path"]))
    row["full_logits_sha256"] = "different"
    assert not d.reduce(work, runs)["passed"]
    row["item_id"] = "wrong"
    with pytest.raises(ValueError):
        d.reduce(work, runs)


def candidate(work, runs, tmp_path, blocked=False):
    d.write_json(
        tmp_path / "measurements.json",
        dict(
            runs=[] if blocked else runs,
            blocker="blocked_external_precondition" if blocked else None,
        ),
    )
    d.write_json(tmp_path / "clock.json", dict(utc=datetime.now(UTC).isoformat()))
    d.write_json(tmp_path / "work.json", work)
    return d.build(
        work,
        dict(
            runs=[] if blocked else runs,
            blocker="blocked_external_precondition" if blocked else None,
        ),
        [dict(name=n, passed=True) for n in d.REQUIRED],
        dict(percent_covered=100.0, missing=0, excluded=0, files=d.OWNED),
        dict(affects_gate=False, failed=["old"]),
        dict(utc=datetime.now(UTC).isoformat(), began=time.monotonic() - 37, phases={}),
        tmp_path,
    )


@pytest.mark.parametrize("blocked", [False, True])
def test_payload(work, tmp_path, blocked):
    """SCENARIO-V849-C2-RUNTIME-4: Full-schema completed and blocked verifier payloads."""
    value = candidate(work, evidence(work, tmp_path), tmp_path, blocked)
    assert value["milestone"] == "2026.12.849"
    assert value["task_id"] == "exp10078-zero-shift-chunked1024-runtime"
    assert value["experiment_id"] == 10078 and type(value["random_seed"]) is int
    assert value["random_seed"] == 10078
    assert value["run_spec"]["planned_forwards"] == 348
    assert "planned_forwards" not in value and "requested_live_forwards" not in value
    assert value["inference_substrate_class"] == (
        "blocked_no_run" if blocked else "model_load_no_generation"
    )
    assert all(t["milestone"] == "2026.12.849" for t in value["gpu_telemetry"])
    path = tmp_path / "payload.json"
    d.publish(path, value)
    assert path.stat().st_size < 10_000_000
    assert (
        value["reproducibility_checksum"].startswith("sha256:")
        and len(value["reproducibility_checksum"]) == 71
    )
    result = subprocess.run(
        [sys.executable, str(d.ROOT / "scripts/adversarial_verify.py"), "--json", str(path)],
        capture_output=True,
        text=True,
        timeout=60,
    )
    report = json.loads(result.stdout)["reports"][0]
    assert report["flag_count"] == 0, report
    assert d.verifier_check(report, False, result.returncode), report
    assert d.replay(path)["passed"]
    if not blocked:
        assert value["zero_shift_chunked1024_runtime_ready_score"] == 1.0
        value["gate_check_summary"][0]["passed"] = False
        changed = d.build(
            work,
            dict(runs=evidence(work, tmp_path), blocker=None),
            value["gate_check_summary"],
            value["owned_statement_coverage"],
            {},
            dict(utc="now", began=time.monotonic(), phases={}),
            tmp_path,
        )
        assert changed["zero_shift_chunked1024_runtime_ready_score"] == 0.0
    value["total_live_forwards"] = 73
    d.publish(path, value)
    assert not d.replay(path)["passed"]
    path.write_text("{}")
    assert not d.replay(path)["passed"]


def test_replay_and_size(work, tmp_path):
    """SCENARIO-V849-C2-RUNTIME-5: Cold CPU replay authenticates sidecars outside checkout."""
    value = candidate(work, evidence(work, tmp_path), tmp_path)
    path = tmp_path / "payload.json"
    d.publish(path, value)
    result = subprocess.run(
        [sys.executable, "-I", str(d.ROOT / d.CLI), "--cold-replay", str(path)],
        cwd="/tmp",
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    refpath = Path(value["measurement_reference"]["path"])
    refpath.write_text("{}")
    assert not d.replay(path)["passed"]
    with pytest.raises(ValueError):
        d.publish(path, dict(payload="x" * 10_000_000))
    assert d.pooled(np.ones((2, 3)), np.ones((2, 3)))["pooled_pearson_r"] is None


@pytest.mark.parametrize("cell,fail", [("C2", False), ("CPU", False), ("C0", True)])
def test_worker(work, tmp_path, monkeypatch, cell, fail):
    """SCENARIO-V849-C2-RUNTIME-2: Real worker control flow uses explicit reset and receipts."""
    calls = []

    class Model:
        metadata = {"general.architecture": "qwen35"}
        _ctx = SimpleNamespace(ctx=1)
        scores = np.tile(np.arange(3, dtype=np.float32), (2048, 1))

        def __init__(self, **kw):
            if fail:
                raise ValueError("out of memory")

        def reset(self):
            calls.append("reset")

        def eval(self, tokens):
            calls.append(len(tokens))

        def close(self):
            calls.append("close")

        def token_eos(self):
            return work["pad_token_id"]

        def n_vocab(self):
            return 3

    class Lease:
        def __init__(self):
            self.document = {"phase": "loading"}

        def transition(self, phase, **kw):
            self.document["phase"] = phase

        def heartbeat(self):
            calls.append("heartbeat")

        def release(self):
            return {"released": True}

        def close(self):
            pass

    monkeypatch.setitem(
        sys.modules,
        "llama_cpp",
        SimpleNamespace(
            Llama=Model,
            llama_supports_gpu_offload=lambda: True,
            llama_get_memory=lambda ctx: 1,
            llama_memory_clear=lambda *a: calls.append("clear"),
        ),
    )
    monkeypatch.setattr(d.GpuLease, "acquire", lambda **kw: Lease())
    monkeypatch.setattr(
        d,
        "gpu_sample",
        lambda dev: dict(status="measured", index=1, uuid="gpu1", used_mb=1, free_mb=24000),
    )
    monkeypatch.setattr(d, "sha256_file", lambda path: d.MODEL_HASH)
    job = deepcopy(next(j for j in d.jobs(work) if j["cell"] == cell))
    job["panel"] = job["panel"][:1]
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "" if cell == "CPU" else "1")
    for k, v in work["configs"]["C2"]["env_vars"].items():
        if k != "CUDA_VISIBLE_DEVICES":
            monkeypatch.setenv(k, v)
    result = d.worker(dict(work, job=job, deadline=time.monotonic() + 60), tmp_path)
    assert result["error"] is not None if fail else result["error"] is None
    if not fail:
        assert result["forward_count"] == 2 and calls.count("reset") == calls.count("clear") == 2
        assert all(t["milestone"] == "2026.12.849" for t in result["gpu_telemetry"])
        assert (
            result["current_work_receipt"]["invocation_counts"]["generation_calls_attempted"] == 0
        )
    else:
        assert result["oom_count"] == 1


def test_measure(work, tmp_path, monkeypatch):
    """SCENARIO-V849-C2-RUNTIME-6: Preserve partial work and respect the measurement cap."""
    monkeypatch.setattr(
        d,
        "sha256_file",
        lambda p: next(r["sha256"] for r in work["native_references"] if r["path"] == str(p)),
    )

    def command(name, argv, raw, timeout):
        w = json.loads((raw / "work.json").read_text())
        j = w["job"]
        d.write_json(
            raw / "runtime.json",
            dict(
                name=j["name"],
                cell=j["cell"],
                records=[],
                error=None,
                forward_count=2 * len(j["panel"]),
                env_vars={"CUDA_VISIBLE_DEVICES": ""},
                llama_kwargs={"n_gpu_layers": 0},
            ),
        )
        err = raw / "stderr.txt"
        err.write_text("backend_ptrs.size() = 1")
        return dict(name=name, passed=True, stderr_reference=d.ref(err))

    monkeypatch.setattr(d, "command", command)
    assert len(d.measure(work, tmp_path, time.monotonic() + 60)["runs"]) == 9
    assert d.measure(work, tmp_path / "expired", 0)["blocker"]
    monkeypatch.setattr(d, "command", lambda *a: dict(passed=False))
    assert d.measure(work, tmp_path / "bad", time.monotonic() + 60)["blocker"]


def test_gates(tmp_path, monkeypatch):
    """REQ-V849-C2-RUNTIME-4: Gate only owned files and count all statements."""
    monkeypatch.setattr(
        d, "run_command", lambda name, argv, raw, timeout: dict(name=name, passed=True)
    )
    assert d.command("probe", [], tmp_path, 1)["passed"]
    assert "--strict" in d.mypy_args() and "--config-file=/dev/null" in d.mypy_args()
    monkeypatch.setattr(
        d,
        "prior_qualify",
        lambda raw, deadline: (
            [dict(name="owned_pytest", passed=True)],
            dict(percent_covered=100.0),
        ),
    )
    assert d.qualify(tmp_path, time.monotonic() + 60)[1]["percent_covered"] == 100.0


def test_main(work, tmp_path, monkeypatch):
    """SCENARIO-V849-C2-RUNTIME-6: Cover publication and every CLI mode without GPU."""
    runs = evidence(work, tmp_path)
    monkeypatch.setattr(d, "source", lambda root: work)
    monkeypatch.setattr(d, "measure", lambda *a: dict(runs=runs, blocker=None))
    monkeypatch.setattr(
        d,
        "qualify",
        lambda *a: (
            [dict(name=n, passed=True) for n in d.REQUIRED],
            dict(percent_covered=100.0, missing=0, excluded=0, files=d.OWNED),
        ),
    )

    def command(name, argv, raw, timeout):
        out = raw / (name + ".txt")
        d.write_json(out, dict(reports=[dict(loaded=True, max_severity=-1, flags=[])]))
        return dict(
            name=name, passed=True, timed_out=False, exit_code=0, stdout_reference=d.ref(out)
        )

    monkeypatch.setattr(d, "command", command)
    monkeypatch.setattr(d, "health_run", lambda *a: dict(affects_gate=False, ran=[], failed=[]))
    output = tmp_path / "final.json"
    assert d.main(["--output", str(output)]) == 0
    monkeypatch.setattr(d, "replay", lambda path: dict(passed=True))
    assert d.main(["--cold-replay", str(output)]) == 0
    child = tmp_path / "child"
    d.write_json(child / "work.json", {})
    monkeypatch.setattr(d, "worker", lambda *a: dict(error=None))
    assert d.main(["--worker", str(child)]) == 0
    with pytest.raises(SystemExit):
        d.main(["--date", "wrong"])
    monkeypatch.setattr(
        d, "source", lambda *a: (_ for _ in ()).throw(ValueError("source unavailable"))
    )
    assert d.main(["--output", str(output)]) == 1
    monkeypatch.setattr(d, "main", lambda **kw: 0)
    with pytest.raises(SystemExit):
        runpy.run_path(str(d.ROOT / d.CLI), run_name="__main__")
    counts = iter([False, True])
    d.heartbeat(SimpleNamespace(wait=lambda seconds: next(counts)))


def test_strict_types():
    """REQ-V849-C2-RUNTIME-4: New runtime and CLI pass strict mypy in a clean config."""
    result = subprocess.run(d.mypy_args(), cwd=d.ROOT, capture_output=True, text=True, timeout=120)
    assert result.returncode == 0, result.stdout + result.stderr


def test_owned_statement_coverage():
    """REQ-V849-C2-RUNTIME-4: Assert 100.0% owned statements without exclusions."""
    from coverage import Coverage

    current = Coverage.current()
    if current is not None:
        for path in d.OWNED:
            _, statements, excluded, missing, _ = current.analysis2(str(d.ROOT / path))
            assert statements and not excluded and not missing, (path, missing)
            assert 100.0 * (len(statements) - len(missing)) / len(statements) == 100.0
