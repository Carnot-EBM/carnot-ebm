"""REQ-REPORT-9728-V822 and SCENARIO-REPORT-9514-V812: preserve every shard-C slot."""

import copy
import json
import os
from pathlib import Path
import subprocess
import time
from typing import Any

import pytest

from carnot.reporting import logits_c_runner_v822 as c
from carnot.reporting import logits_shard_v822 as d
from test_logits_shard_v822 import native_fixture, roster


def artifact(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> tuple[Any, Any, Path]:
    native, _, work = native_fixture(tmp_path, monkeypatch)
    runtime = native.collect(work, tmp_path / "worker")
    work.update(
        checks=[d.operand(tmp_path, "authority", True, True)], sources=[], code_config_hashes=[]
    )
    validation = [dict(name=n, exit_code=0) for n in c.REQUIRED]
    value = c.build(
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
    return work, value, path


def child(*args: str) -> subprocess.CompletedProcess[str]:
    env = dict(os.environ)
    env.pop("PYTHONPATH", None)
    return subprocess.run(
        [str(c.ROOT / ".venv/bin/python"), str(c.ROOT / c.CLI), *args],
        cwd="/tmp",
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )


def test_shard_c_selection_and_exact_config(monkeypatch: pytest.MonkeyPatch) -> None:
    config = dict(mode="qualified", env_vars={"GGML_CUDA_DISABLE_GRAPHS": "1"})
    original = dict(
        roster=d.select(roster(), "C"), config=config, checks=[], sources=[], binding="frozen"
    )

    def inspect(root: Path, shard: str = "A") -> Any:
        assert shard == "C"
        return copy.deepcopy(original)

    monkeypatch.setattr(d, "inspect", inspect)
    value = c.inspect(c.ROOT)
    assert value["roster"][0]["qid"] == "q200"
    assert value["roster"][-1]["qid"] == "q299"
    assert len(value["roster"]) == 300
    assert value["raw_qids"] == [f"q{i}" for i in range(200, 220)]
    assert value["config"] == config
    assert value["binding"] != original["binding"]
    assert all(r["sha256"] for r in value["sources"])


def test_e2e_018_021_private_replay_and_tampering(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """REQ-REPORT-9728-V822: outside-checkout success, refusal, and rehashed drift."""
    _, value, path = artifact(tmp_path, monkeypatch)
    assert value["experiment_id"] == 9728
    assert value["task_id"] == "exp9728-logits-c"
    assert "logits_a_ready_score" not in value
    assert c.replay(path)["passed"]
    assert child("--replay", str(path)).returncode == 0
    for field, replacement in [
        ("sample_size_budget", {}),
        ("logits_c_ready_score", 1),
        ("experiment_id", 9726),
        ("task_id", "exp9726-logits-a"),
    ]:
        changed = copy.deepcopy(value)
        changed[field] = replacement
        d.atomic_json(path, changed)
        with pytest.raises(ValueError):
            c.replay(path)
    changed = copy.deepcopy(value)
    changed["rows"][0]["token_count"] += 1
    d.atomic_json(path, changed)
    assert child("--replay", str(path)).returncode == 1
    changed = copy.deepcopy(value)
    feature = d.read(value["feature_shard_reference"])
    feature["rows"][0]["role"] = "TEST"
    d.atomic_json(Path(value["feature_shard_reference"]["path"]), feature)
    changed["feature_shard_reference"] = d.ref(Path(value["feature_shard_reference"]["path"]))
    d.atomic_json(path, changed)
    with pytest.raises(ValueError, match="feature_rows"):
        c.replay(path)
    source = tmp_path / "source.json"
    source.write_text("{}")
    changed = copy.deepcopy(value)
    changed["source_references"] = [d.ref(source)]
    source.write_text("changed")
    d.atomic_json(path, changed)
    with pytest.raises(ValueError, match="source_drift"):
        c.replay(path)
    d.atomic_json(path, {})
    assert c.main(["--replay", str(path)]) == 1
    assert child("--date", "bad").returncode != 0


def test_qualification_receipts(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    class Cov:
        def __init__(self, **kwargs: Any) -> None:
            self.data = kwargs["data_file"]

        def combine(self, **kwargs: Any) -> None:
            pass

        def save(self) -> None:
            Path(self.data).write_bytes(b"private fixture")

        def json_report(self, outfile: str) -> float:
            Path(outfile).write_text("{}")
            return 100.0

        def analysis2(self, path: str) -> Any:
            return path, [1], [], [], ""

    monkeypatch.setattr(c, "Coverage", Cov)
    monkeypatch.setattr(
        c, "run", lambda name, argv, logs, **kw: dict(name=name, argv=argv, exit_code=0)
    )
    receipts, coverage = c.qualify(tmp_path)
    assert coverage["complete"]
    assert {r["name"] for r in receipts} == set(c.REQUIRED)


@pytest.mark.parametrize("mode", ["live", "blocked", "timeout"])
def test_main_retains_terminal_slots_and_health(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, mode: str
) -> None:
    native, _, work = native_fixture(tmp_path, monkeypatch)
    work.update(checks=[d.operand(tmp_path, "authority", True, mode != "blocked")], sources=[])
    (tmp_path / "tests").mkdir()
    (tmp_path / "tests/test_fixture.py").write_text("# fixture")
    monkeypatch.setattr(c, "ROOT", tmp_path)
    monkeypatch.setattr(c, "OWNED", [])
    monkeypatch.setattr(c, "TEST", "tests/test_fixture.py")
    monkeypatch.setattr(c, "inspect", lambda root: work)
    monkeypatch.setattr(
        c,
        "qualify",
        lambda raw: ([dict(name=n, exit_code=0) for n in c.REQUIRED], dict(complete=True)),
    )

    def run(name: str, command: list[str], logs: Path, **kwargs: Any) -> Any:
        if name == "measurement" and mode != "timeout":
            native.collect(work, Path(command[command.index("--raw") + 1]))
        return dict(
            name=name,
            argv=command,
            exit_code=-9
            if name == "repository_health" or (name == "measurement" and mode == "timeout")
            else 0,
            timed_out=name == "repository_health",
            duration_s=0.0,
        )

    monkeypatch.setattr(c, "run", run)
    assert c.main(["--date", "20261202"]) == 0
    value = json.loads((tmp_path / "results" / (c.NAME + ".json")).read_bytes())
    assert value["logits_c_ready_score"] == 0
    assert len(value["rows"]) == 3
    assert value["health_run"]["affects_gate"] is False


def test_worker_entrypoint(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _, _, work = native_fixture(tmp_path, monkeypatch)
    path = tmp_path / "work.json"
    d.atomic_json(path, work)
    assert c.main(["--worker", str(path), "--raw", str(tmp_path / "direct")]) == 0
    assert child("--worker", str(path), "--raw", str(tmp_path / "child")).returncode == 0
