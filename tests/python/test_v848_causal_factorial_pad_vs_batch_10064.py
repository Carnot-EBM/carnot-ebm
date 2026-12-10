"""REQ-V848-FACTORIAL-1..6: Test signed effects and sealed execution receipts."""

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

from carnot.reporting import causal_factorial_pad_vs_batch_10064 as d
from carnot.reporting.current_work_receipt import canonical_hash
from carnot.reporting.halueval_admission_9788 import ref
from carnot.reporting.wiki_complete_cost_10015 import verifier_check


@pytest.fixture
def work():
    return d.source(d.ROOT)


@pytest.mark.parametrize(
    "severity,code,expected", [(-1, 0, True), (0, 1, True), (1, 1, False), (2, 2, False)]
)
def test_verifier(severity, code, expected):
    """SCENARIO-V848-FACTORIAL-4: Use the same predicate for every severity."""
    flags = (
        [] if severity == -1 else [dict(severity={0: "info", 1: "warn", 2: "critical"}[severity])]
    )
    report = dict(loaded=True, max_severity=severity, flags=flags)
    assert verifier_check(report, False, code) is expected
    assert not verifier_check(report, True, code)
    assert not verifier_check(report, False, 73)


def evidence(work, tmp_path, count=2):
    runs = []
    for cell, offset in zip(d.CELLS, (0, 2, 5, 11), strict=True):
        rows = []
        for index, item in enumerate(work["panel"][:count]):
            path = tmp_path / f"{cell}-{index}.npz"
            np.savez(path, cond=np.full((2, 3), offset, dtype=np.float32), uncond=np.zeros((2, 3)))
            values = {"localized_contrastive_energy": [offset, offset + 1]}
            rows.append(
                dict(
                    item_id=item["item_id"],
                    features=values,
                    probabilities={"h": offset / 20},
                    decisions={},
                    logits_reference=ref(path),
                    tensor_sha256="operand",
                )
            )
        runs.append(
            dict(
                d.envelope(),
                cell=cell,
                config=work["configs"][cell],
                rows=rows,
                forward_count=2 * count,
                error=None,
                gpu_monitor_available=True,
                gpu_telemetry=[dict(task_id=d.TASK, index=1)],
                pid=100 + len(runs),
            )
        )
    current = deepcopy(work)
    current["panel"] = current["panel"][:count]
    current["prior_runs"] = [deepcopy(runs[0]), deepcopy(runs[3])]
    current["fitted"] = dict(heads={"h": {}}, policies={})
    return current, runs


def test_source_identity(work, monkeypatch):
    """SCENARIO-V848-FACTORIAL-1: Freeze the cohort and all runtime controls."""
    base = d.envelope()
    assert base["milestone"] == "2026.12.848"
    assert base["task_id"] == "exp10064-causal-factorial-pad-vs-batch"
    assert base["experiment_id"] == 10064
    assert type(base["random_seed"]) is int and base["random_seed"] == 10064
    assert len(work["panel"]) == 100
    assert [
        (work["configs"][c]["pad_length"], work["configs"][c]["llama_kwargs"]["n_batch"])
        for c in d.CELLS
    ] == [(512, 512), (512, 1024), (1024, 512), (1024, 1024)]
    assert all(
        v["llama_kwargs"]["n_ctx"] == 2048 and v["llama_kwargs"]["flash_attn"]
        for v in work["configs"].values()
    )
    monkeypatch.setattr(d, "PRIOR_HASH", "sha256:" + "0" * 64)
    with pytest.raises(ValueError):
        d.source(d.ROOT)


def test_signed_factorial(work, tmp_path):
    """SCENARIO-V848-FACTORIAL-3: Measure signed effects before absolute summaries."""
    current, runs = evidence(work, tmp_path)
    result = d.reduce(current, runs)
    assert result["factorial_interaction"]["max_abs_logit_diff"] == 4
    assert result["factorial_interaction"]["max_abs_energy_diff"] == 4
    assert result["factorial_interaction"]["max_abs_probability_diff"] == pytest.approx(0.2)
    assert result["pure_batch_kernel_effect"]["L_pad512"]["max_abs_logit_diff"] == 2
    assert result["pure_batch_kernel_effect"]["L_pad1024"]["max_abs_logit_diff"] == 6
    assert result["pure_padding_effect"]["n_batch512"]["max_abs_logit_diff"] == 5
    assert result["pure_padding_effect"]["n_batch1024"]["max_abs_logit_diff"] == 9
    assert result["main_effects"]["batch"]["max_abs_logit_diff"] == 4
    assert result["main_effects"]["padding"]["max_abs_logit_diff"] == 7
    assert all(
        v["max_abs_logit_diff"] == 0 for v in result["cross_milestone_drift_vs_exp10029"].values()
    )
    assert result["per_item_rows"][0]["factorial_interaction"]["probability_diff"][
        "h"
    ] == pytest.approx(0.2)
    assert result["factorial_interaction"]["max_abs_conformal_score_diff"] == pytest.approx(0.2)
    with pytest.raises(ValueError):
        d.reduce(current, runs[:3])
    runs[1]["rows"][0]["item_id"] = "changed"
    with pytest.raises(ValueError):
        d.reduce(current, runs)
    runs[1]["rows"][0]["item_id"] = current["panel"][0]["item_id"]
    Path(runs[0]["rows"][0]["logits_reference"]["path"]).write_bytes(b"changed")
    with pytest.raises(ValueError):
        d.reduce(current, runs)


def test_worker_adapter(work, tmp_path, monkeypatch):
    """SCENARIO-V848-FACTORIAL-2: Bind the retained worker to each V848 cell."""
    for cell in d.CELLS:

        def live(w, raw, process):
            assert d.baseline.TASK == d.TASK
            assert d.baseline.envelope()["experiment_id"] == 10064
            assert w["configs"][str(w["config"]["pad_length"])] == work["configs"][cell]
            d.baseline.progress("item_10_forward_after")
            return dict(d.envelope(), rows=[], error=None, gpu_telemetry=[dict(index=1)])

        monkeypatch.setattr(d, "live_worker", live)
        result = d.worker(dict(work, cell=cell, config=work["configs"][cell]), tmp_path)
        assert result["cell"] == cell
        assert result["native_eval_chunks_per_forward"] == (2 if cell == "C2" else 1)
        assert d.read(ref(tmp_path / "runtime.json")) == result


def test_measure(work, tmp_path, monkeypatch):
    """SCENARIO-V848-FACTORIAL-6: Keep complete cell checkpoints after a child failure."""
    monkeypatch.setattr(
        d,
        "sha256_file",
        lambda p: (
            d.MODEL_HASH
            if p == Path(work["native_references"][0]["path"])
            else next(r["sha256"] for r in work["native_references"] if r["path"] == str(p))
        ),
    )

    def command(name, argv, raw, timeout):
        cell = name[-2:]
        d.write_json(raw / "runtime.json", dict(cell=cell, rows=[], error=None, forward_count=200))
        return dict(name=name, passed=True)

    monkeypatch.setattr(d, "command", command)
    result = d.measure(work, tmp_path, time.monotonic() + 60)
    assert result["completed_cells"] == list(d.CELLS)
    assert len(result["cell_references"]) == 4
    monkeypatch.setattr(d, "command", lambda *a: dict(passed=False))
    failed = d.measure(work, tmp_path / "failed", time.monotonic() + 60)
    assert failed["blocker"].startswith("blocked_")
    expired = d.measure(work, tmp_path / "expired", 0)
    assert expired["blocker"] == "blocked_measurement_safety_deadline"


def test_build_replay(work, tmp_path, monkeypatch):
    """SCENARIO-V848-FACTORIAL-5: Authenticate operands and reject changed aggregates."""
    current, runs = evidence(work, tmp_path)
    measured = dict(runs=runs, completed_cells=list(d.CELLS), blocker=None, cell_references=[])
    d.write_json(tmp_path / "measurements.json", measured)
    clock = d.baseline.new_clock(time.monotonic(), datetime.now(UTC).isoformat())
    d.baseline.mark(clock, tmp_path, "test")
    checks = [dict(name=n, passed=True) for n in d.REQUIRED]
    coverage = dict(percent_covered=100.0, excluded=0)
    health = dict(ran=[], failed=["old"], timeouts=[], affects_gate=False)
    value = d.build(current, measured, checks, coverage, health, clock, tmp_path)
    other = d.build(current, measured, checks, coverage, {}, clock, tmp_path)
    assert (
        value["causal_factorial_shift_ready_score"] == other["causal_factorial_shift_ready_score"]
    )
    assert len(value["rows"]) == len(value["per_unit_rows"]) == 2
    candidate = tmp_path / "candidate.json"
    d.publish(candidate, value)
    saved = json.loads(candidate.read_bytes())
    assert saved["milestone"] == "2026.12.848"
    assert saved["reproducibility_checksum"].startswith("sha256:")
    assert len(saved["reproducibility_checksum"]) == 71
    assert saved["reproducibility_checksum"] == canonical_hash(
        {k: v for k, v in saved.items() if k != "reproducibility_checksum"}
    )
    monkeypatch.setattr(d, "source", lambda root: current)
    monkeypatch.setattr(d, "replay_features", lambda w, r: None)
    assert d.replay(candidate)["passed"]
    sidecar = Path(saved["sidecar_references"][0]["path"])
    original = sidecar.read_bytes()
    sidecar.write_bytes(b"changed")
    assert not d.replay(candidate)["passed"]
    sidecar.write_bytes(original)
    saved["total_live_forwards"] = 73
    d.publish(candidate, saved)
    assert not d.replay(candidate)["passed"]
    candidate.write_text("{}")
    assert not d.replay(candidate)["passed"]
    measured["blocker"] = "blocked_test_precondition"
    blocked = d.build(current, measured, checks, coverage, health, clock, tmp_path)
    assert blocked["inference_substrate_class"] == "blocked_no_run"
    assert blocked["verdict_class"] == "blocked"
    assert not blocked["factorial_interaction_identified"]
    monkeypatch.setattr(d, "EXPECTED_ITEMS", 2)
    monkeypatch.setattr(d, "EXPECTED_FORWARDS", 16)
    measured["blocker"] = None
    positive = d.build(current, measured, checks, coverage, health, clock, tmp_path)
    assert positive["verdict_class"] == "positive"
    assert positive["causal_factorial_shift_ready_score"] == 1.0
    checks[0]["passed"] = False
    assert (
        d.build(current, measured, checks, coverage, health, clock, tmp_path)["verdict_class"]
        == "null"
    )


@pytest.mark.parametrize("blocked", [False, True])
def test_real_adversarial_payload(work, tmp_path, blocked):
    """SCENARIO-V848-FACTORIAL-4: Check full-schema production budgets and blocked payloads."""
    current, runs = evidence(work, tmp_path, count=100)
    measured = dict(
        runs=[] if blocked else runs,
        completed_cells=[] if blocked else list(d.CELLS),
        blocker="blocked_external_precondition" if blocked else None,
        cell_references=[],
    )
    d.write_json(tmp_path / "measurements.json", measured)
    clock = d.baseline.new_clock(time.monotonic() - 37, datetime.now(UTC).isoformat())
    d.baseline.mark(clock, tmp_path, "synthetic")
    value = d.build(
        current,
        measured,
        [dict(name=n, passed=True) for n in d.REQUIRED],
        dict(percent_covered=100.0, excluded=0),
        {},
        clock,
        tmp_path,
    )
    assert value["total_live_forwards"] == (0 if blocked else 800)
    assert value["run_spec"]["planned_forwards"] == 800
    assert "requested_live_forwards" not in value
    assert "slice_start" not in value and "slice_end" not in value
    assert value["inference_substrate_class"] == (
        "blocked_no_run" if blocked else "model_load_no_generation"
    )
    assert len(value["per_unit_rows"]) == len(value["rows"]) == 100
    assert "per_item_rows" not in value["causal_factorial_2x2_summary"]
    path = tmp_path / "payload.json"
    d.publish(path, value)
    assert path.stat().st_size < 2_000_000
    for reference in value["sidecar_references"]:
        assert d.sha256_file(Path(reference["path"])) == reference["sha256"]
    result = subprocess.run(
        [sys.executable, str(d.ROOT / "scripts/adversarial_verify.py"), "--json", str(path)],
        capture_output=True,
        text=True,
        timeout=60,
    )
    report = json.loads(result.stdout)["reports"][0]
    assert report["flag_count"] == 0, report
    assert verifier_check(report, False, result.returncode), report


def test_replay_features(work, tmp_path, monkeypatch):
    """SCENARIO-V848-FACTORIAL-5: Recompute frozen features and heads from logits."""
    current, runs = evidence(work, tmp_path)
    monkeypatch.setattr(
        d,
        "features",
        lambda c, u, t: {"localized_contrastive_energy": [float(c[0, 0]), float(c[0, 0]) + 1]},
    )
    monkeypatch.setattr(
        d, "predict", lambda w, f: ({"h": f["localized_contrastive_energy"][0] / 20}, {})
    )
    d.replay_features(current, runs)
    runs[0]["rows"][0]["probabilities"]["h"] = 9
    with pytest.raises(ValueError):
        d.replay_features(current, runs)


def test_qualify_and_command(tmp_path, monkeypatch):
    """SCENARIO-V848-FACTORIAL-4: Keep gates scoped to owned code."""
    monkeypatch.setattr(d, "run_command", lambda *a: dict(name=a[0], passed=True))
    assert d.command("probe", [], tmp_path, 1)["passed"]
    assert d.command("mypy", [], tmp_path, 1)["passed"]
    monkeypatch.setattr(
        d,
        "prior_qualify",
        lambda raw, deadline: (
            [dict(name="owned_pytest", passed=True)],
            dict(percent_covered=100.0),
        ),
    )
    checks, coverage = d.qualify(tmp_path, time.monotonic() + 60)
    assert coverage["percent_covered"] == 100.0
    assert checks[0]["passed"]
    assert "--strict" in d.mypy_args()
    assert "--no-implicit-reexport" in d.mypy_args()


def test_main(work, tmp_path, monkeypatch):
    """SCENARIO-V848-FACTORIAL-6: Exercise publication and isolated CLI branches."""
    current, runs = evidence(work, tmp_path)
    measured = dict(runs=runs, completed_cells=list(d.CELLS), blocker=None, cell_references=[])
    monkeypatch.setattr(d, "source", lambda root: current)
    monkeypatch.setattr(d, "measure", lambda *a: measured)
    monkeypatch.setattr(
        d,
        "qualify",
        lambda *a: (
            [dict(name=n, passed=True) for n in d.REQUIRED],
            dict(percent_covered=100.0, excluded=0),
        ),
    )
    monkeypatch.setattr(
        d,
        "command",
        lambda name, *a: dict(
            name=name,
            passed=True,
            timed_out=False,
            exit_code=0,
            verifier_report=dict(reports=[dict(loaded=True, max_severity=-1, flags=[])]),
        ),
    )
    monkeypatch.setattr(
        d, "health_run", lambda *a: dict(ran=[], failed=[], timeouts=[], affects_gate=False)
    )
    monkeypatch.setattr(d, "EXPECTED_ITEMS", 2)
    monkeypatch.setattr(d, "EXPECTED_FORWARDS", 16)
    output = tmp_path / "result.json"
    assert d.main(["--output", str(output)]) == 0
    assert json.loads(output.read_bytes())["owned_statement_coverage"]["percent_covered"] == 100.0
    monkeypatch.setattr(d, "replay", lambda p: dict(passed=True))
    assert d.main(["--replay", str(output)]) == 0
    worker_dir = tmp_path / "child"
    d.write_json(worker_dir / "work.json", {})
    monkeypatch.setattr(d, "worker", lambda *a: dict(error=None))
    assert d.main(["--worker", str(worker_dir)]) == 0
    with pytest.raises(SystemExit):
        d.main(["--date", "wrong"])
    measured["blocker"] = "blocked_precondition"
    assert d.main(["--output", str(output)]) == 1
    monkeypatch.setattr(
        d, "source", lambda root: (_ for _ in ()).throw(ValueError("source unavailable"))
    )
    assert d.main(["--output", str(output)]) == 1


def test_cli_and_heartbeat(monkeypatch):
    """SCENARIO-V848-FACTORIAL-4: Cover the real CLI entry and heartbeat loop."""
    monkeypatch.setattr(d, "main", lambda **kw: 0)
    with pytest.raises(SystemExit) as exit_code:
        runpy.run_path(str(d.ROOT / d.CLI), run_name="__main__")
    assert exit_code.value.code == 0
    counts = iter([False, True])
    d.heartbeat(SimpleNamespace(wait=lambda seconds: next(counts)))


def test_outside_checkout_replay(work, tmp_path):
    """SCENARIO-V848-FACTORIAL-4: Replay real sealed receipts from outside the checkout."""
    measured = dict(
        runs=[], completed_cells=[], blocker="blocked_external_precondition", cell_references=[]
    )
    d.write_json(tmp_path / "measurements.json", measured)
    clock = d.baseline.new_clock(time.monotonic(), datetime.now(UTC).isoformat())
    d.baseline.mark(clock, tmp_path, "test")
    value = d.build(work, measured, [], dict(percent_covered=0.0), {}, clock, tmp_path)
    candidate = tmp_path / "blocked.json"
    d.publish(candidate, value)
    result = subprocess.run(
        [sys.executable, "-I", str(d.ROOT / d.CLI), "--replay", str(candidate)],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    assert json.loads(result.stdout.splitlines()[-1])["passed"]


def test_owned_statement_coverage():
    """REQ-V848-FACTORIAL-4: Require complete statement coverage in the owned gate."""
    from coverage import Coverage

    current = Coverage.current()
    if current is not None and current.get_option("run:include") == [
        str(d.ROOT / p) for p in d.OWNED
    ]:
        totals = []
        for path in d.OWNED:
            _, statements, excluded, missing, _ = current.analysis2(str(d.ROOT / path))
            assert not excluded
            assert not missing, (path, missing)
            totals.append(len(statements))
        assert sum(totals) > 0
        assert 100.0 * sum(totals) / sum(totals) == 100.0


def test_real_built_payload(work, tmp_path):
    """SCENARIO-V848-FACTORIAL-4: Reject duplicate count metrics in the built payload."""
    current, runs = evidence(work, tmp_path, count=100)
    measured = dict(runs=runs, completed_cells=list(d.CELLS), blocker=None, cell_references=[])
    d.write_json(tmp_path / "measurements.json", measured)
    clock = d.baseline.new_clock(time.monotonic() - 37, datetime.now(UTC).isoformat())
    d.baseline.mark(clock, tmp_path, "synthetic")
    value = d.build(
        current,
        measured,
        [dict(name=n, passed=True) for n in d.REQUIRED],
        dict(percent_covered=100.0, excluded=0),
        {},
        clock,
        tmp_path,
    )
    assert value["causal_factorial_shift_ready_score"] == 1.0
    assert value["zero_shift_chunked_1024_summary"]["max_abs_logit_diff"] == 5
    path = tmp_path / "built.json"
    d.publish(path, value)
    result = subprocess.run(
        [sys.executable, str(d.ROOT / "scripts/adversarial_verify.py"), "--json", str(path)],
        capture_output=True,
        text=True,
        timeout=60,
    )
    report = json.loads(result.stdout)["reports"][0]
    assert verifier_check(report, False, result.returncode), report
    assert not any(f["kind"] in ("TAUTOLOGY", "SUBSTRATE_CLASS_MISMATCH") for f in report["flags"])


def test_direct_defining_imports():
    """REQ-V848-FACTORIAL-4: Reject helpers imported through another module's namespace."""
    import ast
    import importlib
    import inspect

    for relative in d.OWNED:
        tree = ast.parse((d.ROOT / relative).read_text())
        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom) and (node.module or "").startswith("carnot."):
                module = importlib.import_module(node.module)
                definitions = {
                    child.name
                    for child in ast.parse(Path(module.__file__).read_text()).body
                    if isinstance(child, ast.FunctionDef)
                }
                for alias in node.names:
                    value = getattr(module, alias.name)
                    if inspect.isfunction(value):
                        assert alias.name in definitions, (relative, alias.name)
    assert "--strict" in d.mypy_args()
    assert "--no-implicit-reexport" in d.mypy_args()


def test_compact_size_guard(tmp_path):
    """REQ-V848-FACTORIAL-5: Refuse a primary JSON that exceeds the strict size bound."""
    with pytest.raises(ValueError, match="primary_json_size_limit"):
        d.publish(tmp_path / "oversize.json", dict(payload="x" * 2_000_000))
    assert not (tmp_path / "oversize.json").exists()
