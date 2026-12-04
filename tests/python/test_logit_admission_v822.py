"""REQ-REPORT-9515-V812, SCENARIO-REPORT-9729-V822: exact label-free admission."""

import copy
import json
import os
from pathlib import Path
import subprocess
import time
from typing import Any

import numpy as np
import pytest

from carnot.reporting import logit_admission_v822 as d
from carnot.reporting import logit_admission_runner_v822 as runner
from carnot.reporting import logits_shard_v822 as shard


def fixture(tmp_path: Path) -> dict[str, Any]:
    rows, originals, shards, works = [], [], [], []
    for index in range(300):
        role = "TRAIN" if index < 150 else "CAL" if index < 200 else "TEST"
        for sibling in ("a", "b", "c"):
            original = dict(
                unit_id=f"q{index:03}__{sibling}",
                qid=f"q{index:03}",
                generator=sibling,
                group_id=f"g{index}",
                role=role,
                question_sha256="sha256:" + d.hashlib.sha256(b"x").hexdigest(),
                answer_sha256="sha256:" + d.hashlib.sha256(b"y").hexdigest(),
            )
            originals.append(original)
            rows.append(
                dict(
                    original,
                    sibling=sibling,
                    status="completed",
                    seed=d.SEED,
                    arm="frozen",
                    condition=d.MODE,
                    absolute_metric=1,
                    numerator=1,
                    denominator=1,
                    exclusion_reason=None,
                    censor_reason=None,
                    features=[1.0, 2.0, 3.0, 4.0, 5.0, None, 1],
                    token_count=2,
                )
            )
    stats = shard.statistics(np.array([[0.0, 1.0, 2.0], [1.0, 0.0, 2.0]]), [1, 2], 3, True)
    reference = shard.save_statistics(tmp_path, "stats", stats)
    unsampled = shard.statistics(np.array([[0.0, 1.0, 2.0], [1.0, 0.0, 2.0]]), [1, 2], 3, False)
    unsampled_ref = shard.save_statistics(tmp_path, "unsampled", unsampled)
    for row in rows:
        row.update(
            statistics_reference=reference if int(row["qid"][1:]) % 100 < 20 else unsampled_ref,
            features=stats["features"],
            prepared=dict(
                question_tokens=[0],
                answer_tokens=[1, 2],
                prefix_tokens=[0, 1, 2],
                prefix_bytes_hex=b"Question:\nx\nAnswer:\n".hex(),
            ),
        )
    for index in range(3):
        selected = rows[index * 300 : (index + 1) * 300]
        work = dict(
            roster=[
                dict(
                    {k: r[k] for k in ["unit_id", "qid", "sibling", "role", "group_id"]},
                    question="x",
                    answer_text="y",
                )
                for r in selected
            ],
            raw_qids=sorted({r["qid"] for r in selected})[:20],
            config=dict(mode=d.MODE, pad_length=256, cap_length=1024),
            model=dict(sha256="model"),
            native_libraries=[dict(sha256="build")],
            protocol=shard.methods.protocol(),
        )
        works.append(work)
        shards.append(dict(rows=selected, qualified_runtime_config=work["config"]))
    return dict(
        checks=[d.operand(tmp_path, "fixture", True, True)],
        sources=[],
        authority=dict(rows=originals),
        shards=shards,
        works=works,
        runtime=dict(qualified_runtime_config=works[0]["config"], work=works[0]),
        online=dict(
            initial_group_roster=[f"q{i:03}" for i in range(100)],
            stream_roster=[[f"q{i:03}" for i in range(100, 150)]],
        ),
        evaluator_reference=dict(path=str(tmp_path / "labels.json"), sha256="private"),
    )


def test_full_join_views_and_diagnostics(tmp_path: Path) -> None:
    work = fixture(tmp_path)
    value = d.admit(work)
    assert len(value["rows"]) == 900
    assert len(value["raw_reduction_rows"]) == 1800
    assert len(value["static"]["fit_unit_ids"]) == 450
    assert len(value["online"]["fit_unit_ids"]) == 300
    assert value["static"]["rows"][0]["token_entropy_sequence"]
    assert value["static"]["rows"][0]["tail_surprise"]["max"] > 0
    assert value["static"]["rows"][0]["guri"]["positions"][0]["top_token_ids"]
    assert "annotator1" not in json.dumps(value["static"])
    changed = copy.deepcopy(value["static"]["rows"])
    changed[-1]["features"] = [1000.0] * 7
    assert (
        d.fit_view(changed, set(work["online"]["initial_group_roster"]), "initial100")["fitted"]
        == value["online"]["fitted"]
    )


@pytest.mark.parametrize(
    "mutation",
    [
        "subset",
        "duplicate",
        "role",
        "config",
        "model",
        "label",
        "offset",
        "tokens",
        "prefix",
        "features",
        "stream",
    ],
)
def test_refuse_custody_mutations(tmp_path: Path, mutation: str) -> None:
    work = fixture(tmp_path)
    if mutation == "subset":
        work["shards"][0]["rows"].pop()
    elif mutation == "duplicate":
        work["shards"][0]["rows"][0] = work["shards"][0]["rows"][1]
    elif mutation == "role":
        work["shards"][0]["rows"][0]["role"] = "TEST"
    elif mutation == "config":
        work["shards"][1]["qualified_runtime_config"] = {}
    elif mutation == "model":
        work["works"][1]["model"] = {}
    elif mutation == "label":
        work["works"][0]["roster"][0]["annotator1"] = 1
    elif mutation == "stream":
        work["online"]["stream_roster"] = [["q000"]]
    else:
        row = work["shards"][0]["rows"][0]
        if mutation == "tokens":
            row["prepared"]["answer_tokens"] = [2]
        elif mutation == "prefix":
            row["prepared"]["prefix_bytes_hex"] = "00"
        elif mutation == "features":
            row["features"] = []
        else:
            stats = shard.read(row["statistics_reference"])
            stats["token_statistics"][0]["prediction_position"] += 1
            shard.atomic_json(Path(row["statistics_reference"]["path"]), stats)
            row["statistics_reference"] = shard.ref(Path(row["statistics_reference"]["path"]))
    with pytest.raises((ValueError, KeyError)):
        d.admit(work)


def frozen_sources(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> dict[str, Any]:
    work = fixture(tmp_path)
    pins = {}

    def freeze(name: str, value: Any) -> dict[str, Any]:
        path = tmp_path / name
        d.atomic_json(path, value)
        return d.ref(path)

    labels = freeze("labels.json", dict(rows=[]))
    from carnot.reporting.current_work_receipt import build_current_work_receipt

    events = []
    for i in range(301):
        event = dict(
            call_id=str(i),
            operation="model_load" if i == 0 else "forward",
            scope="current",
            transport="owned_runtime",
            run_id="fixture",
            owner_pid=9,
        )
        events.extend(
            [
                dict(event, state="attempted", monotonic_ns=2 * i + 1),
                dict(event, state="completed", monotonic_ns=2 * i + 2),
            ]
        )
    receipt = build_current_work_receipt(
        run_id="fixture",
        owner_pid=9,
        events=events,
        inference_substrate="fixture",
        inference_substrate_details={},
        inference_substrate_class="model_load_no_generation",
        execution_venue="host",
        started_monotonic_ns=0,
        ended_monotonic_ns=603,
    )
    values = [dict(work["authority"], evaluator_label_reference=labels), work["runtime"]]
    for i, source in enumerate(work["shards"]):
        source = dict(
            source,
            current_work_receipts=[receipt],
            pad_token_id=0,
            preconditions_checked=[
                dict(resource="embedded_tokenizer_cuda_residency", receipt=dict(vocabulary=248320))
            ],
        )
        source_work = dict(work["works"][i], sources=[])
        values.append(
            dict(
                source,
                work_reference=freeze(f"work{i}.json", source_work),
                feature_shard_reference=freeze(f"feature{i}.json", source),
            )
        )
    values.extend(
        [
            dict(static_protocol_reference=freeze("protocol.json", shard.methods.protocol())),
            dict(initial_roster_reference=freeze("online.json", work["online"])),
        ]
    )
    for i, (name, (_, field)) in enumerate(d.PINS.items()):
        value = dict(values[i], **{field: 1})
        path = tmp_path / Path(name).name
        d.atomic_json(path, value)
        pins[path.name] = (d.ref(path)["sha256"], field)
    monkeypatch.setattr(d, "PINS", pins)
    return d.inspect(tmp_path)


def test_authentication_operands_and_transitive_refusal(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    work = frozen_sources(tmp_path, monkeypatch)
    assert all(r["passed"] for r in work["checks"])
    first = next(iter(d.PINS))
    path = tmp_path / first
    original = json.loads(path.read_bytes())
    digest, field = d.PINS[first]
    for observed in ["missing_field", 0]:
        changed = dict(original)
        if observed == "missing_field":
            del changed[field]
        else:
            changed[field] = observed
        d.atomic_json(path, changed)
        d.PINS[first] = (d.ref(path)["sha256"], field)
        checked = d.inspect(tmp_path)
        assert checked["checks"][1]["observed"] == observed
        assert not checked["checks"][1]["passed"]
    path.unlink()
    assert d.inspect(tmp_path)["checks"][0]["observed"] == "missing_file"
    d.atomic_json(path, original)
    d.PINS[first] = (digest, field)
    for mode in ["feature", "source", "protocol"]:
        target = tmp_path / (
            "feature0.json"
            if mode == "feature"
            else "work0.json"
            if mode == "source"
            else "protocol.json"
        )
        saved = target.read_bytes()
        changed = json.loads(saved)
        if mode == "feature":
            changed["rows"] = []
        elif mode == "source":
            changed["sources"] = [dict(path=str(tmp_path / "labels.json"), sha256="wrong")]
        else:
            changed = {}
        d.atomic_json(target, changed)
        owner_name = list(d.PINS)[2 if mode != "protocol" else 5]
        owner_path = tmp_path / owner_name
        owner = json.loads(owner_path.read_bytes())
        refkey = (
            "feature_shard_reference"
            if mode == "feature"
            else "work_reference"
            if mode == "source"
            else "static_protocol_reference"
        )
        owner[refkey] = d.ref(target)
        d.atomic_json(owner_path, owner)
        d.PINS[owner_name] = (d.ref(owner_path)["sha256"], d.PINS[owner_name][1])
        checked = d.inspect(tmp_path)
        assert checked["checks"][-1]["passed"] is False
        target.write_bytes(saved)
        owner[refkey] = d.ref(target)
        d.atomic_json(owner_path, owner)
        d.PINS[owner_name] = (d.ref(owner_path)["sha256"], d.PINS[owner_name][1])


def artifact(tmp_path: Path) -> tuple[dict[str, Any], dict[str, Any], Path]:
    work = fixture(tmp_path)
    work["code_config_hashes"] = [d.ref(d.ROOT / p) for p in d.OWNED]
    data = d.admit(work)
    validation = [dict(name=n, exit_code=0) for n in runner.REQUIRED]
    health = dict(
        ran=[],
        passed=[],
        failed=["historical failure"],
        timeouts=[],
        wall_time_s=0.0,
        affects_gate=False,
    )
    value = runner.build(
        work, data, validation, dict(complete=True), health, tmp_path, time.monotonic_ns(), {}
    )
    path = tmp_path / "artifact.json"
    d.atomic_json(path, value)
    return work, value, path


def child(*args: str) -> subprocess.CompletedProcess[str]:
    env = dict(os.environ)
    env.pop("PYTHONPATH", None)
    return subprocess.run(
        [str(d.ROOT / ".venv/bin/python"), str(d.ROOT / d.CLI), *args],
        cwd="/tmp",
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )


def test_e2e_018_021_outside_checkout_replay(tmp_path: Path) -> None:
    _, value, path = artifact(tmp_path)
    assert value["admission_ready_score"] == 1
    assert runner.replay(path)["passed"]
    assert child("--replay", str(path)).returncode == 0
    assert child("--date", "bad").returncode != 0
    for field, replacement, error in [
        ("admission_ready_score", 0, "readiness"),
        ("sample_size_budget", {}, "budget"),
        ("population_checksum", "changed", "population"),
    ]:
        changed = dict(value, **{field: replacement})
        d.atomic_json(path, changed)
        with pytest.raises(ValueError, match=error):
            runner.replay(path)
    changed = copy.deepcopy(value)
    static = d.read(value["static_features_reference"])
    static["rows"][0]["features"][0] += 1
    d.atomic_json(Path(value["static_features_reference"]["path"]), static)
    changed["static_features_reference"] = d.ref(Path(value["static_features_reference"]["path"]))
    d.atomic_json(path, changed)
    assert child("--replay", str(path)).returncode == 1
    source = tmp_path / "source.json"
    source.write_text("{}")
    changed = dict(value, source_references=[d.ref(source)])
    source.write_text("changed")
    d.atomic_json(path, changed)
    with pytest.raises(ValueError, match="source_drift"):
        runner.replay(path)
    d.atomic_json(path, {})
    assert runner.main(["--replay", str(path)]) == 1


@pytest.mark.parametrize("mode", ["live", "blocked", "reduction_failure"])
def test_main_publication_and_nonblocking_health(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, mode: str
) -> None:
    work = fixture(tmp_path)
    work["checks"][0]["passed"] = mode != "blocked"
    monkeypatch.setattr(d, "ROOT", tmp_path)
    monkeypatch.setattr(d, "OWNED", [])
    monkeypatch.setattr(d, "TEST", "fixture.txt")
    (tmp_path / "fixture.txt").write_text("fixture")
    monkeypatch.setattr(d, "inspect", lambda root: work)
    monkeypatch.setattr(
        runner,
        "qualify",
        lambda raw: ([dict(name=n, exit_code=0) for n in runner.REQUIRED], dict(complete=True)),
    )
    monkeypatch.setattr(
        runner,
        "run",
        lambda name, command, logs, **kwargs: dict(
            name=name,
            exit_code=-9 if name == "repository_health" else 0,
            timed_out=name == "repository_health",
            duration_s=0.0,
        ),
    )
    if mode == "reduction_failure":

        def refuse(work: Any) -> Any:
            raise ValueError("raw_absent")

        monkeypatch.setattr(d, "admit", refuse)
    assert runner.main([]) == 0
    path = tmp_path / "results" / (d.NAME + ".json")
    value = json.loads(path.read_bytes())
    assert value["admission_ready_score"] == int(mode == "live")
    assert len(value["rows"]) == 900
    assert value["health_run"]["timeouts"]
    assert value["current_llm_invocations"] == 0


def test_qualification_includes_all_owned_files(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    class Cov:
        def __init__(self, **kwargs: Any) -> None:
            self.path = kwargs["data_file"]

        def combine(self, **kwargs: Any) -> None:
            pass

        def save(self) -> None:
            Path(self.path).write_bytes(b"private coverage fixture")

        def json_report(self, outfile: str) -> float:
            Path(outfile).write_text("{}")
            return 100.0

        def analysis2(self, path: str) -> Any:
            return path, [1], [], [], ""

    monkeypatch.setattr(runner, "Coverage", Cov)
    monkeypatch.setattr(
        runner, "run", lambda name, argv, logs, **kwargs: dict(name=name, argv=argv, exit_code=0)
    )
    receipts, coverage = runner.qualify(tmp_path)
    assert coverage["complete"]
    assert {r["name"] for r in receipts} == set(runner.REQUIRED)


@pytest.mark.parametrize("mutation", ["partition", "padded", "shard", "failed", "missing_feature"])
def test_complete_refusal_controls(tmp_path: Path, mutation: str) -> None:
    work = fixture(tmp_path)
    if mutation == "partition":
        work["authority"]["rows"][0]["role"] = "CAL"
    elif mutation == "padded":
        work["runtime"]["qualified_runtime_config"]["mode"] = "bucketed"
    elif mutation == "shard":
        work["shards"][0], work["shards"][1] = work["shards"][1], work["shards"][0]
    elif mutation == "failed":
        work["shards"][0]["rows"][0]["status"] = "failed"
    else:
        with pytest.raises(ValueError, match="missing_training"):
            d.fit_view([dict(qid="q", features=[None] * 7)], {"q"}, "TRAIN")
        return
    with pytest.raises(ValueError):
        d.admit(work)


def test_unsampled_diagnostics_and_censored_slots(tmp_path: Path) -> None:
    work = fixture(tmp_path)
    row = work["shards"][0]["rows"][0]
    stats = shard.read(row["statistics_reference"])
    stats["raw_vectors"] = None
    view, rows = d.diagnostics(row, stats)
    assert view["guri"]["positions"] == []
    assert all(not r["raw_vector_recomputed"] for r in rows)
    work["shards"] = [{"rows": []}]
    work["checks"][0]["passed"] = False
    work["code_config_hashes"] = []
    value = runner.build(work, {}, [], dict(complete=False), {}, tmp_path, time.monotonic_ns(), {})
    assert value["sample_size_budget"]["censored"] == 900
    assert value["admission_ready_score"] == 0
    assert value["required_checks_passed"] is False


def test_online_scaling_matches_frozen_transform(tmp_path: Path) -> None:
    from carnot.reporting.online_methods_9132 import transform

    work = fixture(tmp_path)
    data = d.admit(work)
    view = data["online"]
    assert "minimum" in view["fitted"] and "maximum" in view["fitted"]
    expected = transform([r["features"] for r in view["rows"]], view["fitted"])
    assert np.array_equal(expected, [r["transformed_features"] for r in view["rows"]])


@pytest.mark.parametrize("field", ["vocabulary_size", "max_probability"])
def test_full_vocabulary_probability_controls(tmp_path: Path, field: str) -> None:
    work = fixture(tmp_path)
    row = work["shards"][0]["rows"][0]
    value = shard.read(row["statistics_reference"])
    value["token_statistics"][0][field] += 1
    with pytest.raises(ValueError):
        d.diagnostics(row, value, vocabulary=3)


@pytest.mark.parametrize("mode", ["receipt", "vocabulary"])
def test_producer_runtime_receipt_authentication(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, mode: str
) -> None:
    frozen_sources(tmp_path, monkeypatch)
    name = list(d.PINS)[2]
    path = tmp_path / name
    value = json.loads(path.read_bytes())
    if mode == "receipt":
        value["current_work_receipts"][0]["event_sha256"] = "changed"
    else:
        value["preconditions_checked"][0]["receipt"]["vocabulary"] = 3
    d.atomic_json(path, value)
    d.PINS[name] = (d.ref(path)["sha256"], d.PINS[name][1])
    assert d.inspect(tmp_path)["checks"][-1]["passed"] is False
