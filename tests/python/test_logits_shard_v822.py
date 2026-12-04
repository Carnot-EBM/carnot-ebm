"""REQ-REPORT-9726-V822, REQ-REPORT-9726-PUBLICATION, REQ-REPORT-9512-V812.

Small explicit vocabularies test custody and arithmetic without claiming model work.
"""

from pathlib import Path
from typing import Any

import numpy as np
import pytest

from carnot.reporting import logits_shard_v822 as d


def roster() -> list[dict[str, Any]]:
    return [
        dict(
            unit_id=f"q{i:03d}__{s}",
            qid=f"q{i:03d}",
            sibling=s,
            question="question",
            answer_text="answer",
            role="TRAIN",
            group_id=f"g{i}",
        )
        for i in range(300)
        for s in ["a", "b", "c"]
    ]


def test_roster_is_lexical_complete_and_label_free() -> None:
    rows = roster()
    assert len(d.select(rows, "A")) == 300
    assert d.select(rows[::-1], "B")[0]["qid"] == "q100"
    assert d.select(rows, "C")[-1]["qid"] == "q299"
    for broken in [rows[:-1], rows + rows[:1], [dict(r, role="bad") for r in rows]]:
        with pytest.raises(ValueError):
            d.select(broken, "A")


def test_hashed_authority_refuses_missing_and_changed(tmp_path: Path) -> None:
    path = tmp_path / "authority.json"
    d.atomic_json(path, dict(value=1))
    reference = d.ref(path)
    assert d.read(reference) == dict(value=1)
    path.write_text("{}")
    with pytest.raises(ValueError, match="drift"):
        d.read(reference)
    path.unlink()
    with pytest.raises(ValueError, match="drift"):
        d.read(reference)


def test_stream_crosses_chunk_boundary_and_replays_raw(tmp_path: Path) -> None:
    tokens = [0, 1] * 65
    z = np.array([[0.2, 1.3, -0.7]] * len(tokens), dtype=np.float32)
    value = d.statistics(z, tokens, 5, True)
    assert len(value["spill"]) == 129
    assert len(value["raw_samples"]) == 8
    reference = d.save_statistics(tmp_path, "unit", value)
    d.verify_statistics(reference)
    sidecar = d.read(reference)
    sidecar["features"][1] += 1
    d.atomic_json(Path(reference["path"]), sidecar)
    with pytest.raises(ValueError):
        d.verify_statistics(d.ref(Path(reference["path"])))


def test_empty_and_nonfinite_are_not_success() -> None:
    assert d.statistics(np.empty((0, 3)), [], 1, False)["status"] == "escalate_empty"
    with pytest.raises(ValueError):
        d.statistics(np.array([[float("nan"), 0]]), [0], 1, False)


def test_resume_refuses_binding_and_record_changes(tmp_path: Path) -> None:
    work = dict(binding="frozen", roster=roster()[:3])
    assert d.resume(work, tmp_path) == []
    d.atomic_json(tmp_path / "checkpoint.json", dict(binding="other", rows=[]))
    with pytest.raises(ValueError, match="resume"):
        d.resume(work, tmp_path)


def test_native_precondition_failure_retains_slots(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from carnot.inference import logits_shard_v822 as native

    monkeypatch.setattr(native, "cached_current_model", lambda **kw: None)
    work = dict(binding="frozen", roster=roster()[:3], config={}, raw_qids=[])
    value = native.collect(work, tmp_path)
    assert len(value["rows"]) == 3
    assert value["blocker"] == "ValueError:cached_model_missing_or_changed"
    assert value["current_work_receipt"]["invocation_counts"]["model_loads_attempted"] == 0


def test_cli_rejects_wrong_date() -> None:
    import os
    import subprocess

    env = dict(os.environ)
    env.pop("PYTHONPATH", None)
    result = subprocess.run(
        [str(d.ROOT / ".venv/bin/python"), str(d.ROOT / d.CLI), "--date", "bad"],
        cwd="/tmp",
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode != 0


def test_replay_refuses_invented_readiness(tmp_path: Path) -> None:
    from carnot.reporting import logits_shard_runner_v822 as runner

    d.atomic_json(tmp_path / "bad.json", dict(logits_a_ready_score=1))
    with pytest.raises((KeyError, ValueError)):
        runner.replay(tmp_path / "bad.json")


def native_fixture(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> tuple[Any, Any, dict[str, Any]]:
    """A tiny explicit test runtime cannot be confused with live Qwen work."""
    import sys
    from types import SimpleNamespace
    from carnot.inference import logits_shard_v822 as native

    model_path = tmp_path / "fixture.gguf"
    model_path.write_bytes(b"private-fixture")
    model_ref = dict(d.ref(model_path), model_path=str(model_path))
    config = dict(
        env_vars={"CUDA_VISIBLE_DEVICES": "0"},
        llama_kwargs={},
        mode="single_pass_padded_n256_cap1024",
        pad_length=256,
    )
    work = dict(
        binding="frozen",
        model=model_ref,
        config=config,
        native_libraries=[],
        roster=roster()[:3],
        raw_qids=["q000"],
    )

    class Model:
        metadata = {"general.architecture": "qwen35"}

        def n_vocab(self) -> int:
            return 3

        def token_eos(self) -> int:
            return 2

        def tokenize(self, value: bytes, **kwargs: Any) -> list[int]:
            return [0, 1] if value else []

        def detokenize(self, tokens: list[int]) -> bytes:
            return b"question"

        def close(self) -> None:
            pass

    class Lease:
        document = dict(phase="new")

        def transition(self, phase: str, **kwargs: Any) -> None:
            self.document = dict(phase=phase)

        def owner_receipt(self) -> dict[str, Any]:
            return dict(private_fixture=True)

        def release(self) -> dict[str, Any]:
            return dict(released=True)

        def close(self) -> None:
            pass

    calls = iter([4, 16000, 4])
    binding = SimpleNamespace(
        Llama=lambda **kwargs: Model(), llama_supports_gpu_offload=lambda: True
    )
    monkeypatch.setitem(sys.modules, "llama_cpp", binding)
    monkeypatch.setattr(
        native,
        "cached_current_model",
        lambda **kw: dict(hf_id=d.MODEL_SPECS[0]["hf_id"], model_path=str(model_path)),
    )
    monkeypatch.setattr(native, "GpuLease", SimpleNamespace(acquire=lambda **kw: Lease()))
    monkeypatch.setattr(
        native,
        "gpu_state",
        lambda: dict(index=0, uuid="fixture", used_mb=next(calls, 4), free_mb=24000),
    )
    monkeypatch.setattr(
        native,
        "forward_padded",
        lambda model, tokens, **kw: np.array([[0.2, 1.3, -0.7]] * len(tokens), dtype=np.float32),
    )
    for key in list(native.os.environ):
        if key.startswith(("CUDA_", "GGML_CUDA_")) or key == "CUBLAS_WORKSPACE_CONFIG":
            monkeypatch.delenv(key)
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "0")
    return native, binding, work


def test_native_success_failure_and_exact_resume(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    native, binding, work = native_fixture(tmp_path, monkeypatch)
    value = native.collect(work, tmp_path / "run")
    assert value["blocker"] is None
    assert d.verify_rows(work, value["rows"])["completed"] == 3
    assert len(d.resume(work, tmp_path / "run")) == 3
    calls = iter([4, 16000, 4])
    monkeypatch.setattr(
        native,
        "gpu_state",
        lambda: dict(index=0, uuid="fixture", used_mb=next(calls, 4), free_mb=24000),
    )
    assert native.collect(work, tmp_path / "run")["rows"] == value["rows"]
    count = value["current_work_receipt"]["invocation_counts"]
    assert count["model_loads_completed"] == 1 and count["forward_calls_completed"] == 3
    monkeypatch.setattr(binding, "Llama", lambda **kw: (_ for _ in ()).throw(RuntimeError("load")))
    value = native.collect(work, tmp_path / "loadfail")
    assert value["current_work_receipt"]["invocation_counts"]["model_loads_failed"] == 1


@pytest.mark.parametrize(
    "defect", ["hash", "env", "gpu", "architecture", "offload", "forward", "empty", "censor"]
)
def test_native_rejecting_controls(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, defect: str
) -> None:
    from types import SimpleNamespace

    native, binding, work = native_fixture(tmp_path, monkeypatch)
    if defect == "hash":
        work["model"]["sha256"] = "sha256:changed"
    elif defect == "env":
        monkeypatch.setenv("GGML_CUDA_UNQUALIFIED", "1")
    elif defect == "gpu":
        monkeypatch.setattr(
            native, "gpu_state", lambda: dict(index=0, uuid="fixture", used_mb=4, free_mb=0)
        )
    elif defect == "architecture":
        model = binding.Llama()
        model.metadata = {"general.architecture": "wrong"}
        monkeypatch.setattr(binding, "Llama", lambda **kw: model)
    elif defect == "offload":
        monkeypatch.setattr(
            native, "gpu_state", lambda: dict(index=0, uuid="fixture", used_mb=4, free_mb=24000)
        )
    elif defect == "forward":
        monkeypatch.setattr(
            native,
            "forward_padded",
            lambda *a, **kw: (_ for _ in ()).throw(RuntimeError("forward")),
        )
    elif defect == "empty":
        work["roster"][0]["answer_text"] = ""
    elif defect == "censor":
        calls = iter([0, 3301_000_000_000])
        monkeypatch.setattr(
            native,
            "time",
            SimpleNamespace(
                monotonic_ns=lambda: next(calls, 3301_000_000_000), monotonic=lambda: 0
            ),
        )
    value = native.collect(work, tmp_path / "run")
    assert len(value["rows"]) == 3
    assert any(r["status"] != "completed" for r in value["rows"])


def test_nonraw_one_token_and_tampering(tmp_path: Path) -> None:
    import json

    reference = d.save_statistics(
        tmp_path, "one", d.statistics(np.array([[0.0, 1.0]]), [1], 2, False)
    )
    assert d.verify_statistics(reference)["spill"] == []
    original = d.read(reference)
    for field, replacement in [("token_count", 0), ("raw_required", True)]:
        changed = json.loads(json.dumps(original))
        changed[field] = replacement
        d.atomic_json(Path(reference["path"]), changed)
        with pytest.raises(ValueError):
            d.verify_statistics(d.ref(Path(reference["path"])))
    changed = json.loads(json.dumps(original))
    changed["token_statistics"][0]["prediction_position"] += 1
    d.atomic_json(Path(reference["path"]), changed)
    with pytest.raises(ValueError, match="token_statistic"):
        d.verify_statistics(d.ref(Path(reference["path"])))


def authority_fixture(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> dict[str, Any]:
    """Private authorities make every authentication edge independently mutable."""

    def save(name: str, value: Any) -> dict[str, Any]:
        path = tmp_path / name
        d.atomic_json(path, value)
        return d.ref(path)

    rows = roster()
    roles = [{k: r[k] for k in ["unit_id", "role", "group_id"]} for r in rows]
    original = dict(
        inference_view_reference=save("view.json", dict(rows=rows)),
        shard_a_roster_reference=save("a.json", dict(rows=roles[:450])),
        shard_b_roster_reference=save("b.json", dict(rows=roles[450:])),
    )
    source = save("experiment_9124_v778_contract.json", original)
    config = dict(
        mode="single_pass_padded_n256_cap1024",
        pad_length=256,
        reset_method="memory_clear",
        cuda_device_index=0,
        llama_kwargs=dict(main_gpu=0, n_gpu_layers=-1),
    )
    contract = save(
        "contract.json", dict(source_ready_score=1, work_reference=save("contract_work.json", {}))
    )
    runtime = save(
        "runtime.json",
        dict(
            logit_runtime_ready_score=1,
            shard_feasible_score=1,
            qualified_runtime_config=config,
            source_references=[source],
            work=dict(model={}, native_libraries=[], protocol=d.methods.protocol()),
        ),
    )
    monkeypatch.setattr(d, "PINS", {r["path"]: r["sha256"] for r in [contract, runtime]})
    return d.inspect(tmp_path)


def test_authority_authenticates_config_roles_and_bytes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    work = authority_fixture(tmp_path, monkeypatch)
    assert all(c["passed"] for c in work["checks"])
    assert len(work["roster"]) == 300
    source = tmp_path / "experiment_9124_v778_contract.json"
    source.write_text("{}")
    assert not all(c["passed"] for c in d.inspect(tmp_path)["checks"])
    (tmp_path / "contract.json").unlink()
    assert not all(c["passed"] for c in d.inspect(tmp_path)["checks"])


def test_raw_vector_and_resume_rejecting_controls(tmp_path: Path) -> None:
    import copy

    path = tmp_path / "sample.json"
    reference = d.save_statistics(
        tmp_path, "sample", d.statistics(np.array([[0.0, 1.0]]), [1], 2, True)
    )
    original = d.read(reference)
    vector = Path(original["raw_vectors"]["path"])
    vector.write_bytes(b"changed")
    with pytest.raises(ValueError, match="vector_drift"):
        d.verify_statistics(reference)
    np.save(vector, np.array([[0.0, 1.0], [2.0, 3.0]]), allow_pickle=False)
    changed = copy.deepcopy(original)
    changed["raw_vectors"] = d.ref(vector)
    d.atomic_json(path, changed)
    with pytest.raises(ValueError, match="shape"):
        d.verify_statistics(d.ref(path))
    np.save(vector, np.array([[0.0, 2.0]]), allow_pickle=False)
    changed["raw_vectors"] = d.ref(vector)
    d.atomic_json(path, changed)
    with pytest.raises(ValueError, match="reduction"):
        d.verify_statistics(d.ref(path))


def test_row_identity_and_feature_completeness(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import copy

    native, _, work = native_fixture(tmp_path, monkeypatch)
    rows = native.collect(work, tmp_path / "run")["rows"]
    for changed in [
        rows[:-1],
        [dict(r, role="TEST") for r in rows],
        [dict(r, token_count=999) for r in rows],
    ]:
        with pytest.raises(ValueError):
            d.verify_rows(work, changed)
    changed = copy.deepcopy(rows)
    changed[0]["status"] = "failed"
    assert d.verify_rows(work, changed)["failed"] == 1
    d.atomic_json(tmp_path / "checkpoint.json", dict(binding=work["binding"], rows=changed))
    assert d.resume(work, tmp_path)[0]["status"] == "failed"


def artifact_fixture(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> tuple[Any, dict[str, Any], Path]:
    import time
    from carnot.reporting import logits_shard_runner_v822 as runner

    native, _, work = native_fixture(tmp_path, monkeypatch)
    runtime = native.collect(work, tmp_path / "worker")
    work.update(
        checks=[d.operand(tmp_path, "authority", True, True)], sources=[], code_config_hashes=[]
    )
    validation = [dict(name=name, exit_code=0) for name in runner.REQUIRED]
    value = runner.build(
        work,
        runtime,
        validation,
        dict(complete=True),
        dict(affects_gate=False),
        tmp_path,
        "20261202",
        time.monotonic_ns(),
    )
    path = tmp_path / "artifact.json"
    d.atomic_json(path, value)
    return runner, value, path


def test_private_cli_replay_and_rehashed_tampering(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import json
    import os
    import subprocess

    runner, value, path = artifact_fixture(tmp_path, monkeypatch)
    assert runner.replay(path)["passed"]
    env = dict(os.environ)
    env.pop("PYTHONPATH", None)
    command = [str(d.ROOT / ".venv/bin/python"), str(d.ROOT / d.CLI), "--replay", str(path)]
    assert subprocess.run(command, cwd="/tmp", env=env, check=False).returncode == 0
    value["rows"][0]["token_count"] += 1
    d.atomic_json(path, value)
    assert subprocess.run(command, cwd="/tmp", env=env, check=False).returncode == 1
    d.atomic_json(path, dict(logits_a_ready_score=1))
    assert runner.main(["--replay", str(path)]) == 1
    assert json.loads(path.read_text())["logits_a_ready_score"] == 1


def test_qualify_runs_exact_owned_union(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from carnot.reporting import logits_shard_runner_v822 as runner

    class Cov:
        def __init__(self, **kwargs: Any) -> None:
            self.data = kwargs["data_file"]

        def combine(self, **kwargs: Any) -> None:
            pass

        def save(self) -> None:
            Path(self.data).write_bytes(b"private-coverage-fixture")

        def json_report(self, outfile: str) -> float:
            Path(outfile).write_text("{}")
            return 100.0

        def analysis2(self, path: str) -> tuple[str, list[int], list[int], list[int], str]:
            return path, [1], [], [], ""

    monkeypatch.setattr(runner, "Coverage", Cov)
    monkeypatch.setattr(
        runner, "run", lambda name, argv, logs, **kw: dict(name=name, argv=argv, exit_code=0)
    )
    receipts, coverage = runner.qualify(tmp_path)
    assert coverage["complete"]
    assert {r["name"] for r in receipts} == set(runner.REQUIRED)


@pytest.mark.parametrize("mode", ["live", "blocked", "timeout"])
def test_main_publishes_terminal_private_results(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, mode: str
) -> None:
    from carnot.reporting import logits_shard_runner_v822 as runner

    native, _, work = native_fixture(tmp_path, monkeypatch)
    work.update(checks=[d.operand(tmp_path, "authority", True, mode != "blocked")], sources=[])
    (tmp_path / "tests").mkdir()
    (tmp_path / "tests/test_fixture.py").write_text("# private fixture")
    monkeypatch.setattr(d, "ROOT", tmp_path)
    monkeypatch.setattr(d, "OWNED", [])
    monkeypatch.setattr(d, "TEST", "tests/test_fixture.py")
    monkeypatch.setattr(d, "inspect", lambda root: work)
    monkeypatch.setattr(
        runner,
        "qualify",
        lambda raw: ([dict(name=n, exit_code=0) for n in runner.REQUIRED], dict(complete=True)),
    )

    def execute(name: str, command: list[str], logs: Path, **kwargs: Any) -> dict[str, Any]:
        if name == "measurement" and mode != "timeout":
            raw = Path(command[command.index("--raw") + 1])
            native.collect(work, raw)
        return dict(
            name=name,
            argv=command,
            exit_code=-9
            if name == "repository_health" or (mode == "timeout" and name == "measurement")
            else 0,
            timed_out=name == "repository_health",
            duration_s=0.0,
        )

    monkeypatch.setattr(runner, "run", execute)
    assert runner.main(["--date", "20261202"]) == 0
    value = d.read(d.ref(tmp_path / "results" / (d.NAME + ".json")))
    assert value["logits_a_ready_score"] == 0
    assert value["health_run"]["affects_gate"] is False


def test_worker_cli_and_replay_refusals(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import os
    import subprocess
    from carnot.reporting import logits_shard_runner_v822 as runner

    native, _, work = native_fixture(tmp_path, monkeypatch)
    path = tmp_path / "work.json"
    d.atomic_json(path, work)
    assert runner.main(["--worker", str(path), "--raw", str(tmp_path / "direct")]) == 0
    env = dict(os.environ)
    env.pop("PYTHONPATH", None)
    command = [
        str(d.ROOT / ".venv/bin/python"),
        str(d.ROOT / d.CLI),
        "--worker",
        str(path),
        "--raw",
        str(tmp_path / "child"),
    ]
    assert subprocess.run(command, cwd="/tmp", env=env, check=False).returncode == 0
    assert d.read(d.ref(tmp_path / "child/runtime.json"))["blocker"]


def test_interrupted_worker_recovers_saved_events(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import time
    from carnot.reporting import logits_shard_runner_v822 as runner

    native, _, work = native_fixture(tmp_path, monkeypatch)
    runtime = native.collect(work, tmp_path / "worker")
    path = tmp_path / "worker/events.json"
    events = d.read(d.ref(path))["events"]
    events.pop()
    d.atomic_json(path, dict(events=events))
    runtime["blocker"] = "worker_killed"
    recovered = runner.recover(work, tmp_path, runtime)
    assert recovered["current_work_receipt"]["invocation_counts"]["forward_calls_cancelled"] == 1
    work["code_config_hashes"] = []
    work.update(checks=[], sources=[])
    broken = dict(recovered, rows=[])
    value = runner.build(work, broken, [], {}, {}, tmp_path, "20261202", time.monotonic_ns())
    assert value["logits_a_ready_score"] == 0


def test_replay_rejects_budget_gate_and_source_tampering(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import copy

    runner, value, path = artifact_fixture(tmp_path, monkeypatch)
    for field, replacement in [("sample_size_budget", {}), ("logits_a_ready_score", 1)]:
        changed = copy.deepcopy(value)
        changed[field] = replacement
        d.atomic_json(path, changed)
        with pytest.raises(ValueError):
            runner.replay(path)
    source = tmp_path / "source.json"
    source.write_text("{}")
    changed = copy.deepcopy(value)
    changed["source_references"] = [d.ref(source)]
    source.write_text("changed")
    d.atomic_json(path, changed)
    with pytest.raises(ValueError, match="source_drift"):
        runner.replay(path)


def test_complete_private_population_requires_all_owned_checks(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import time
    from carnot.reporting import logits_shard_runner_v822 as runner
    from carnot.reporting.current_work_receipt import build_current_work_receipt

    native, _, work = native_fixture(tmp_path, monkeypatch)
    work["roster"] = roster()[:300]
    runtime = native.collect(work, tmp_path / "worker")
    receipt = runtime["current_work_receipt"]
    events = receipt["current_invocation_events"]
    # Logical fixture timestamps exercise only the permitted fabrication floor.
    # They are never a measured timing result or a performance assertion.
    ended = events[0]["monotonic_ns"] + 3_000_000_000
    events[-1]["monotonic_ns"] = max(ended, events[-1]["monotonic_ns"])
    runtime["current_work_receipt"] = build_current_work_receipt(
        run_id=receipt["current_run_id"],
        owner_pid=receipt["current_owner_pid"],
        events=events,
        inference_substrate="private_unit_fixture",
        inference_substrate_details=dict(generated_tokens=0),
        inference_substrate_class="model_load_no_generation",
        execution_venue="host",
        started_monotonic_ns=events[0]["monotonic_ns"],
        ended_monotonic_ns=events[-1]["monotonic_ns"],
    )
    work.update(
        checks=[d.operand(tmp_path, "authority", True, True)], sources=[], code_config_hashes=[]
    )
    validation = [dict(name=n, exit_code=0) for n in runner.REQUIRED]
    value = runner.build(
        work,
        runtime,
        validation,
        dict(complete=True),
        {},
        tmp_path,
        "20261202",
        time.monotonic_ns(),
    )
    assert value["logits_a_ready_score"] == 1
    path = tmp_path / "positive.json"
    d.atomic_json(path, value)
    assert runner.replay(path)["passed"]
    failed = runner.build(work, runtime, [], {}, {}, tmp_path, "20261202", time.monotonic_ns())
    assert failed["verdict_class"] == "disqualified"
