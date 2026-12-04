"""REQ-REPORT-9754-AUTH/RAW/VIEWS/GATES: public-only fixtures and mutation controls."""

from copy import deepcopy
import json
from pathlib import Path
import runpy
import sys
from types import SimpleNamespace

import numpy as np
import pytest

from carnot.reporting import ragtruth_admission_v824 as a


def fixture(tmp_path, monkeypatch):
    """Seal independent public data; evaluator access fails before any file can open."""
    root = tmp_path / "inputs"
    root.mkdir()
    public = dict(questions=[], rows=[])
    z = np.array([[1.0, -1, 0], [0.5, 2, -0.5]])
    stat = a.reduce(z, [0, 1], 1)
    for i in range(300):
        task = "QA" if i < 140 else "Data2txt" if i < 220 else "Summary"
        static = "TRAIN150" if i < 150 else "CAL50" if i < 200 else "TEST100"
        online = "TRAIN100" if i < 100 else f"STREAM{(i - 100) // 5 + 1:02}" if i < 150 else static
        public["questions"].append(
            dict(
                source_id=str(i),
                order=i,
                shard=i // 100,
                prompt="prompt",
                passages="passage",
                static_role=static,
                online_role=online,
                task_type=task,
            )
        )
        for j in range(3):
            public["rows"].append(
                dict(
                    unit_id=f"{i}:{j}",
                    response_id=f"{i}:{j}",
                    qid=str(i),
                    order=i,
                    sibling=str(j),
                    question="prompt",
                    answer_text="answer",
                    answer_tokens=2,
                    total_tokens=3,
                    static_role=static,
                    online_role=online,
                    task_type=task,
                )
            )
    a.atomic_json(root / "public.json", public)
    config = dict(pad_length=1024, execution_mode="single_pass")
    cohort = dict(
        cohort_authority_ready_score=1,
        independent_cohort_verified=True,
        task_type_counts=dict(QA=140, Data2txt=80, Summary=80),
        public_roster_reference=a.ref(root / "public.json"),
        evaluator_label_reference=dict(path="/must/not/open"),
    )
    documents = [("cohort.json", cohort)]
    for index, letter in enumerate("abc"):
        folder = root / letter
        folder.mkdir()
        roster = public["rows"][index * 300 : (index + 1) * 300]
        work = dict(
            config=config,
            roster=roster,
            raw_qids=[str(i) for i in range(index * 100, index * 100 + 10)],
        )
        work["binding"] = a.canonical_hash(work)
        rows, vectors = [], []
        for j, item in enumerate(roster):
            row = {k: v for k, v in item.items() if k not in ["question", "answer_text"]}
            row.update(
                status="completed",
                token_count=2,
                features=stat["features"],
                logits_sha256=stat["logits_sha256"],
                prepared=dict(answer_tokens=[0, 1], input_tokens=[2, 0], prefix_length=1),
            )
            if j < 30:
                path = folder / f"{j}.npy"
                np.save(path, z)
                row["raw_vector_reference"] = a.ref(path)
                vectors.append(dict(unit_id=item["unit_id"], qid=item["qid"], vector=a.ref(path)))
            rows.append(row)
        values = dict(
            work=work,
            features=dict(binding=work["binding"], rows=rows),
            raw_vectors=dict(rows=vectors),
            runtime=dict(rows=rows, raw_vectors=vectors),
        )
        artifact = dict(
            qualified_runtime_config_pad1024=config,
            execution_mode="single_pass",
            spot_check_max_abs_diff=0.0,
            consensus_telemetry=dict(
                call_count=315, total_raw_forwards=315, single_pass_glitches_caught=0
            ),
            **{f"logits_{letter}_ready_score": 1},
        )
        for key, value in values.items():
            a.atomic_json(folder / f"{key}.json", value)
            artifact[key + "_reference"] = a.ref(folder / f"{key}.json")
        documents.append((f"{letter}.json", artifact))
    pins = {}
    for name, value in documents:
        a.atomic_json(root / name, value)
        pins[name] = a.sha256_file(root / name)
    monkeypatch.setattr(a, "PINS", pins)
    original = Path.open

    def guarded(path, *args, **kwargs):
        assert str(path) != "/must/not/open", "evaluator opened"
        return original(path, *args, **kwargs)

    monkeypatch.setattr(Path, "open", guarded)
    return root, a.source(root)


def test_admission_and_views(tmp_path, monkeypatch):
    """SCENARIO-REPORT-9754-VIEWS: all designated answers reduce and fits exclude held-out rows."""
    root, work = fixture(tmp_path, monkeypatch)
    data = a.admit(work)
    assert len(data["rows"]) == 900 and len(data["recompute_rows"]) == 90
    assert data["max_abs_recompute_diff"] == 0.0
    assert len(data["static"]["fit_qids"]) == 150
    assert len(data["online"]["fit_qids"]) == 100
    assert list(map(len, data["online"]["stream_roster"])) == [5] * 10
    perturbed = deepcopy(data["rows"])
    for row in perturbed:
        if row["static_role"] == "TEST100":
            row["features"] = [v + 1000 for v in row["features"]]
    assert a.fit_view(perturbed, "static")["fitted"] == data["static"]["fitted"]
    assert a.fit_view(perturbed, "online")["fitted"] == data["online"]["fitted"]
    assert a.source(root)["public"] == work["public"]
    p = root / "public.json"
    p.write_text("{}")
    with pytest.raises(ValueError, match="hash"):
        a.source(root)


@pytest.mark.parametrize(
    "mutation", ["score", "independent", "spot", "config", "mode", "binding", "sidecar"]
)
def test_authentication_mutations(tmp_path, monkeypatch, mutation):
    """SCENARIO-REPORT-9754-AUTH: self-consistent metadata cannot replace pinned authority."""
    root, _ = fixture(tmp_path, monkeypatch)
    name = "cohort.json" if mutation in ["score", "independent"] else "a.json"
    path = root / name
    value = json.loads(path.read_bytes())
    if mutation == "score":
        value["cohort_authority_ready_score"] = 0
    elif mutation == "independent":
        value["independent_cohort_verified"] = False
    elif mutation == "spot":
        value["spot_check_max_abs_diff"] = 1e-7
    elif mutation == "config":
        value["qualified_runtime_config_pad1024"] = dict(
            pad_length=256, execution_mode="single_pass"
        )
    elif mutation == "mode":
        value["execution_mode"] = "changed"
    else:
        key = "work_reference" if mutation == "binding" else "runtime_reference"
        side = Path(value[key]["path"])
        obj = json.loads(side.read_bytes())
        if mutation == "binding":
            obj["binding"] = "bad"
        else:
            obj["rows"] = []
        a.atomic_json(side, obj)
        value[key] = a.ref(side)
    a.atomic_json(path, value)
    monkeypatch.setitem(a.PINS, name, a.sha256_file(path))
    with pytest.raises(ValueError):
        a.source(root)


@pytest.mark.parametrize(
    "mutation",
    [
        "duplicate",
        "question",
        "task",
        "role",
        "label",
        "nan",
        "empty",
        "roster",
        "prepared",
        "manifest",
        "rawqid",
        "rawhash",
        "feature",
        "logithash",
        "shape",
    ],
)
def test_admission_mutations(tmp_path, monkeypatch, mutation):
    """SCENARIO-REPORT-9754-RAW: identity, finite reductions and complete raw custody fail closed."""
    _, work = fixture(tmp_path, monkeypatch)
    row = work["shards"][0]["features"]["rows"][0]
    if mutation == "duplicate":
        work["public"]["rows"][1] = work["public"]["rows"][0]
    elif mutation == "question":
        work["public"]["questions"][0]["source_id"] = "wrong"
    elif mutation == "task":
        row["task_type"] = "wrong"
    elif mutation == "role":
        work["public"]["questions"][0]["static_role"] = "TEST100"
    elif mutation == "label":
        row["prepared"]["annotations"] = []
    elif mutation == "nan":
        row["features"] = [float("nan")] * 7
    elif mutation == "empty":
        row["status"] = "failed"
    elif mutation == "roster":
        work["shards"][0]["work"]["roster"][0]["answer_text"] = "drift"
    elif mutation == "prepared":
        row["prepared"]["input_tokens"] = []
    elif mutation == "manifest":
        work["shards"][0]["raw_vectors"]["rows"][1] = work["shards"][0]["raw_vectors"]["rows"][0]
    elif mutation == "rawqid":
        work["shards"][0]["work"]["raw_qids"] = []
    elif mutation == "rawhash":
        row["raw_vector_reference"]["sha256"] = "bad"
    elif mutation == "feature":
        row["features"] = [v + 0.001 for v in row["features"]]
    elif mutation == "logithash":
        row["logits_sha256"] = "bad"
    else:
        path = Path(row["raw_vector_reference"]["path"])
        np.save(path, np.ones((1, 3)))
        row["raw_vector_reference"] = a.ref(path)
        work["shards"][0]["raw_vectors"]["rows"][0]["vector"] = a.ref(path)
    with pytest.raises(ValueError):
        a.admit(work)


def passing():
    return [dict(name=name, passed=True) for name in a.REQUIRED]


def test_build_replay_and_null(tmp_path, monkeypatch):
    """SCENARIO-REPORT-9754-GATES: publication authenticates code, rows and both view fits."""
    _, work = fixture(tmp_path, monkeypatch)
    data = a.admit(work)
    covered = dict(percent_covered=100.0, excluded=0)
    raw = tmp_path / "output"
    value = a.build(
        work,
        data,
        passing(),
        covered,
        dict(affects_gate=False),
        raw,
        "20261203",
        1.0,
        dict(admission_complete=0.5),
        1,
    )
    assert value["admission_ready_score"] == 1
    path = raw / "candidate.json"
    a.publish(path, value)
    assert a.replay(path)["passed"]
    assert len(json.dumps(value).encode()) < 10_000_000
    for key, bad in [("admission_ready_score", 0), ("verdict_class", "null")]:
        changed = dict(value, **{key: bad})
        a.publish(path, changed)
        assert not a.replay(path)["passed"]
    a.publish(path, value)
    changed = json.loads(path.read_bytes())
    changed["admitted_question_count"] = 299
    a.atomic_json(path, changed)
    assert not a.replay(path)["passed"]
    a.publish(path, value)
    reference = value["static_features_reference"]
    side = Path(reference["path"])
    side.write_text("{}")
    assert not a.replay(path)["passed"]
    assert a.ready(data, [], covered) == 0
    assert a.ready(data, passing(), dict(percent_covered=99, excluded=0)) == 0
    assert a.ready(data, [dict(name=n, passed=False) for n in a.REQUIRED], covered) == 0
    value = a.build(work, data, [], covered, dict(affects_gate=False), raw, "20261203", 2.0, {}, 1)
    assert value["honest_verdict"] == "complete_null_v824_ragtruth_admission"
    huge = {"text": "x" * 10_000_000}
    with pytest.raises(ValueError, match="10 MB"):
        a.publish(path, huge)
    with pytest.raises(ValueError):
        a.reduce(np.ones((1, 2)), [0, 1], 1)
    long = a.reduce(np.zeros((129, 3)), [0] * 129, 1)
    assert long["token_count"] == 129


def test_importers_qualification_health(tmp_path, monkeypatch):
    """SCENARIO-REPORT-9754-GATES: check scope, coverage accounting and health failure logs."""
    root = tmp_path / "repo"
    for base in ["python", "scripts", "tests/python"]:
        (root / base).mkdir(parents=True)
    importer = root / "tests/python/test_old.py"
    importer.write_text("import ragtruth_admission_v824")
    monkeypatch.setattr(a, "ROOT", root)
    assert a.importers() == ["tests/python/test_old.py"]
    calls = []

    def command(name, argv, folder, timeout):
        calls.append((name, argv, timeout))
        folder.mkdir(parents=True, exist_ok=True)
        out = folder / f"{name}.stdout"
        err = folder / f"{name}.stderr"
        out.write_text("FAILED old_test - known\n")
        err.write_text("ERROR collection failed\n")
        return dict(
            name=name,
            passed=False,
            timed_out=True,
            wall_time_s=0.1,
            stdout=a.ref(out),
            stderr=a.ref(err),
        )

    class Coverage:
        def __init__(self, **kwargs):
            pass

        def load(self):
            pass

        def analysis2(self, path):
            return path, [1, 2], [], [], ""

    monkeypatch.setattr(a, "command", command)
    monkeypatch.setattr(a, "Coverage", Coverage)
    checks, cov = a.qualify(tmp_path / "checks")
    assert cov["percent_covered"] == 100.0
    assert "tests/python/test_old.py" in calls[0][1]
    assert not next(c for c in checks if c["name"] == "zero_preexisting_importers")["passed"]
    health = a.health_run(tmp_path / "health")
    assert health["affects_gate"] is False and health["timeouts"] == ["health_run"]
    assert len(health["failure_details"]) == 2
    monkeypatch.setattr(
        a,
        "command",
        lambda *args: dict(
            name="health_run",
            passed=True,
            timed_out=False,
            wall_time_s=0.1,
            stdout=health["ran"][0]["stdout"],
            stderr=health["ran"][0]["stderr"],
        ),
    )
    assert a.health_run(tmp_path / "health2")["passed"] == ["health_run"]
    monkeypatch.setattr(Coverage, "analysis2", lambda self, path: (path, [], [], [], ""))
    assert a.qualify(tmp_path / "empty")[1]["percent_covered"] == 0


def test_main_and_cli(tmp_path, monkeypatch):
    """SCENARIO-REPORT-9754-GATES: the real orchestration calls gates before bounded health."""
    _, work = fixture(tmp_path, monkeypatch)
    monkeypatch.setattr(a, "source", lambda root: work)
    monkeypatch.setattr(
        a, "qualify", lambda raw: (passing(), dict(percent_covered=100.0, excluded=0))
    )
    seen = []
    monkeypatch.setattr(
        a, "command", lambda name, *args: seen.append(name) or dict(name=name, passed=True)
    )
    monkeypatch.setattr(
        a, "health_run", lambda raw: seen.append("health") or dict(affects_gate=False)
    )
    output = tmp_path / "final.json"
    assert a.main(["--output", str(output), "--raw", str(tmp_path / "raw")]) == 0
    assert seen[-1] == "health"
    value = json.loads(output.read_bytes())
    assert value["admission_ready_score"] == 1
    elapsed = list(value["phase_timings_s"].values())
    assert elapsed == sorted(elapsed)
    assert a.main(["--verify", str(output)]) == 0
    with pytest.raises(SystemExit):
        a.main(["--date", "wrong"])
    monkeypatch.setattr(a, "source", lambda root: (_ for _ in ()).throw(ValueError("bad source")))
    assert a.main(["--output", str(output), "--raw", str(tmp_path / "null")]) == 1
    assert json.loads(output.read_bytes())["verdict_class"] == "null"

    class Stop:
        n = 0

        def wait(self, seconds):
            self.n += 1
            return self.n > 1

    a.heartbeat(Stop(), 0)
    cli = str(a.ROOT / a.CLI)
    monkeypatch.setattr(sys, "argv", [cli])
    monkeypatch.setattr(a, "main", lambda: 0)
    with pytest.raises(SystemExit) as exited:
        runpy.run_path(cli, run_name="__main__")
    assert exited.value.code == 0
    runpy.run_path(cli, run_name="imported_cli")
