"""REQ-REPORT-9519-V812, REQ-REPORT-9733-V822 and SCENARIO-REPORT-9733-V822-CONTROLS."""

import copy
import json
from pathlib import Path

import numpy as np
import pytest

from carnot.reporting import complete_cost_v822 as d


def test_missing_exact_operands(tmp_path: Path) -> None:
    work = d.inspect(tmp_path)
    assert not any(work["eligible"].values())
    assert work["checks"] and not all(c["passed"] for c in work["checks"])
    assert any(c["observed"] == "missing_file" for c in work["checks"])
    assert all(
        set(
            (
                "check",
                "upstream",
                "path",
                "sha256",
                "artifact_field",
                "op",
                "expected",
                "observed",
                "passed",
            )
        )
        <= set(c)
        for c in work["checks"]
    )


def test_probability_and_typed_decision_controls() -> None:
    expected = dict(probability=0.25, decision="escalate")
    assert d.matches(dict(probability=0.250001, decision="escalate"), expected)
    assert not d.matches(dict(probability=0.5, decision="escalate"), expected)
    assert not d.matches(dict(probability=0.25, decision="accept"), expected)
    assert not d.matches(dict(probability=float("nan"), decision="escalate"), expected)


def test_nonoverlap_and_unknown_hardware() -> None:
    rows = [
        dict(
            status="completed",
            boundary="warm_uncached",
            condition="static",
            arm="combined",
            complete_clock_s=10.0,
            component_clocks_s=dict(
                float64_statistics=2.0, score=1.0, cuda_forward_and_transfer=7.0
            ),
        )
    ]
    hardware = d.hardware(rows)
    native = next(r for r in hardware if r["hardware"] == "future_native_cpu")
    assert native["measured_fraction"] == pytest.approx(0.3)
    assert native["amdahl_ceiling"] == pytest.approx(1 / 0.7)
    assert all(
        r["measured_fraction"] is None
        for r in hardware
        if r["hardware"] in ("KV260", "PolarFire", "GateMate", "future_TSU")
    )
    assert all(r["amdahl_ceiling"] is None for r in d.hardware([]))
    with pytest.raises(ValueError, match="overlap"):
        d.hardware([dict(rows[0], component_clocks_s=dict(a=11.0))])


def test_seeded_original_roster_selection() -> None:
    rows = [
        dict(unit_id=f"q{i:02}__{j}", qid=f"q{i:02}", sibling=str(j), role="TEST")
        for i in range(25)
        for j in range(3)
    ]
    selected = d.panel(rows)
    assert len(selected) == 60
    assert {r["qid"] for r in selected} == {f"q{i:02}" for i in range(20)}
    assert d.panel(rows) == selected
    with pytest.raises(ValueError, match="siblings"):
        d.panel(rows[1:])


def test_frozen_head_reduction() -> None:
    model = dict(
        transform=dict(median=[0.0] * 7, mean=[0.0] * 7, scale=[1.0] * 7),
        coefficients=[0.0, 1.0],
        feature_indices=[0],
        temperature=1.0,
        kind="static",
    )
    p = d.predict([0.0] * 7, model, 2)
    assert p == dict(probability=0.5, decision="escalate")
    assert d.predict([10.0] * 7, model, 0)["decision"] == "escalate"
    assert d.predict([10.0] * 7, model, 2)["decision"] == "reject"
    assert d.predict([-10.0] * 7, model, 2)["decision"] == "accept"
    online = dict(
        model,
        transform=dict(model["transform"], minimum=[-1.0] * 7, maximum=[1.0] * 7),
        kind="linear",
        coefficients=[0.0] * 8,
    )
    assert d.predict([0.0] * 7, online, 1)["probability"] == 0.5
    online.update(kind="spline", coefficients=[0.0] * 57)
    assert d.predict([None] * 7, online, 1)["probability"] == 0.5


def test_cost_rows_are_recomputed_and_censored() -> None:
    work = dict(
        panel=[dict(unit_id="q__a", qid="q", sibling="a")],
        heads={"static": {"combined": {}}},
        eligible=dict(static=True, online=False),
    )
    rows = d.slots(work)
    assert len(rows) == 9
    assert all(r["status"] == "censored" and r["complete_clock_s"] is None for r in rows)
    budget = d.budget(rows)
    assert budget["intended"] == 9 and budget["completed"] == 0
    assert budget["effective_independent_groups"] == 0
    assert d.budget([])["intended"] == 0


def test_meter_retains_failures_without_padding() -> None:
    from carnot.reporting.complete_cost_worker_v822 import Meter

    meter = Meter()
    assert meter.call("outer", lambda: meter.call("inner", lambda: 3)) == 3
    with pytest.raises(ValueError):
        meter.call("failure", lambda: (_ for _ in ()).throw(ValueError("control")))
    assert set(meter.clocks) == {"outer", "inner", "failure"}
    assert set(meter.cpu) == set(meter.clocks)


def test_native_blocked_has_no_model_receipt(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from carnot.reporting import complete_cost_worker_v822 as w

    monkeypatch.setattr(w, "cached_current_model", lambda **k: None)
    work = dict(panel=[], heads={}, eligible={}, config={})
    result = w.measure(work, tmp_path, 0)
    assert result["blocker"] == "ValueError:cached_model_missing_or_changed"
    assert result["current_work_receipt"]["inference_substrate_class"] == "blocked_no_run"
    assert not result["current_work_receipt"]["model_invoked"]


def test_inventory_gate_types_are_exact(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    name = next(iter(d.PINS))
    path = tmp_path / "results" / ("experiment_" + name + ".json")
    d.atomic_json(path, dict(source_ready_score=True))
    monkeypatch.setattr(
        d,
        "PINS",
        {
            name: (d.ref(path)["sha256"][7:], ["source_ready_score"]),
            **{k: v for k, v in d.PINS.items() if k != name},
        },
    )
    work = d.inspect(tmp_path)
    assert not next(c for c in work["checks"] if c["artifact_field"] == "source_ready_score")[
        "passed"
    ]


def test_adaptation_uses_existing_durable_service(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from carnot.reporting import complete_cost_worker_v822 as w

    state = dict(rows=[], retention_rows=[], snapshots=[], coefficients={})

    def execute(items, work, raw):
        w.adaptation.child("control", [], raw)
        w.durable.learner.initial({})
        return dict(streams=[], recovery_rows=[])

    monkeypatch.setattr(w.adaptation, "execute", execute)
    monkeypatch.setattr(w.adaptation.d, "requests", lambda work: [])
    monkeypatch.setattr(w.adaptation, "child", lambda *a, **k: {})
    monkeypatch.setattr(w.durable.learner, "initial", lambda *a: state)
    monkeypatch.setattr(w.durable.d, "unused", None, raising=False) if hasattr(
        w.durable, "d"
    ) else None
    work = dict(adaptation=[], adaptation_work={})
    result = w.adapt(work, tmp_path)
    assert "initialization" in result["component_clocks_s"]
    assert result["data"]["recovery_rows"] == []


def test_artifact_gates_ignore_health_and_require_measurements(tmp_path: Path) -> None:
    from carnot.reporting import complete_cost_runner_v822 as r

    work = d.inspect(tmp_path)
    work["code_config_hashes"] = []
    data = dict(runtimes=[], adaptations=[])
    validation = dict(passed=False, receipts=[], coverage={})
    value = r.build(
        work,
        data,
        validation,
        dict(ran=[], passed=[], failed=["old"], timeouts=[], wall_time_s=0, affects_gate=False),
        tmp_path,
        0,
        {},
    )
    assert value["cost_inventory_ready_score"] == 0
    assert value["service_cost_ready_score"] == 0
    assert value["adaptation_cost_ready_score"] == 0
    assert value["verdict_class"] == "blocked"
    assert value["gate_policy"] == d.POLICY
    assert value["inference_substrate_class"] == "blocked_no_run"
    assert value["generated_tokens"] == 0
    assert r.gates(work, data, True)["inventory"]
    assert not r.gates(work, data, True)["service"]


def test_private_cli_refuses_wrong_date_and_changed_replay(tmp_path: Path) -> None:
    import os
    import subprocess

    py, cli = str(d.ROOT / ".venv/bin/python"), str(d.ROOT / d.CLI)
    env = dict(os.environ)
    env.pop("PYTHONPATH", None)
    bad = subprocess.run(
        [py, cli, "--date", "20260101"], cwd=tmp_path, env=env, capture_output=True, text=True
    )
    assert bad.returncode == 2
    output = tmp_path / (d.NAME + ".json")
    call = subprocess.run(
        [py, cli, "--sources", str(tmp_path), "--private-output", str(output)],
        cwd=tmp_path,
        env=env,
        capture_output=True,
        text=True,
    )
    assert call.returncode == 0, call.stdout + call.stderr
    replay = subprocess.run(
        [py, cli, "--replay", str(output)], cwd=tmp_path, env=env, capture_output=True, text=True
    )
    assert replay.returncode == 0, replay.stdout + replay.stderr
    value = json.loads(output.read_bytes())
    value["service_cost_ready_score"] = 1
    d.atomic_json(output, value)
    replay = subprocess.run(
        [py, cli, "--replay", str(output)], cwd=tmp_path, env=env, capture_output=True, text=True
    )
    assert replay.returncode == 1


def native_fixture(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    import sys
    from types import SimpleNamespace
    from carnot.reporting import complete_cost_worker_v822 as w

    path = tmp_path / "model.gguf"
    path.write_bytes(b"private fake model: no live inference")
    transform = dict(
        median=[0.0] * 7, mean=[0.0] * 7, scale=[1.0] * 7, minimum=[-1.0] * 7, maximum=[1.0] * 7
    )
    head = dict(
        transform=transform, coefficients=[0.0], feature_indices=[], temperature=1.0, kind="static"
    )
    work = dict(
        panel=[dict(unit_id="q__a", qid="q", sibling="a", question="Q", answer_text="A")],
        heads={"static": {"combined": head}},
        eligible=dict(static=True, online=False),
        model=dict(model_path=str(path), sha256=d.ref(path)["sha256"]),
        native_libraries=[],
        config=dict(env_vars={}, llama_kwargs={}, pad_length=256),
        pad_token_id=248046,
        expected={"static": {"q__a/combined": dict(probability=0.5, decision="escalate")}},
    )

    class Model:
        metadata = {"general.architecture": "qwen35"}
        _ctx = SimpleNamespace(ctx=0)
        scores = np.zeros((256, 4), dtype=np.float32)

        def token_eos(self):
            return 248046

        def reset(self):
            pass

        def eval(self, tokens):
            self.tokens = tokens

        def close(self):
            self.closed = True

    model = Model()

    class Lease:
        def __init__(self):
            self.document = {"phase": "new"}

        def transition(self, phase, **kwargs):
            self.document["phase"] = phase

        def owner_receipt(self):
            return dict(owner="private-test")

        def release(self):
            return dict(released=True)

        def close(self):
            pass

    lease = Lease()
    monkeypatch.setattr(w, "GpuLease", SimpleNamespace(acquire=lambda **k: lease))
    binding = SimpleNamespace(
        Llama=lambda **k: model,
        llama_supports_gpu_offload=lambda: True,
        llama_memory_clear=lambda *a: None,
        llama_get_memory=lambda *a: 0,
    )
    monkeypatch.setitem(sys.modules, "llama_cpp", binding)
    monkeypatch.setattr(
        w,
        "cached_current_model",
        lambda **k: dict(hf_id=d.MODEL_SPECS[0]["hf_id"], model_path=str(path)),
    )
    monkeypatch.setattr(
        w, "gpu_state", lambda: dict(index=0, uuid="private", free_mb=24000, used_mb=18000)
    )
    monkeypatch.setattr(w, "prepare", lambda *a: dict(prefix_tokens=[0, 1], answer_tokens=[1, 2]))
    for key in list(os_environ()):
        if key.startswith(("GGML_CUDA_", "CUDA_")) or key == "CUBLAS_WORKSPACE_CONFIG":
            monkeypatch.delenv(key)
    return w, work, model, binding


def os_environ():
    import os

    return os.environ


def test_native_current_load_forward_and_output_failure(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    w, work, model, binding = native_fixture(tmp_path, monkeypatch)
    result = w.measure(work, tmp_path / "positive", 0)
    assert all(r["status"] == "completed" for r in result["rows"])
    assert result["current_work_receipt"]["invocation_counts"]["forward_calls_completed"] == 1
    assert model.closed and len(model.tokens) == 256
    work["expected"]["static"]["q__a/combined"]["decision"] = "accept"
    result = w.measure(work, tmp_path / "mismatch", 0)
    assert any(r["exclusion_reason"] == "scientific_output_mismatch" for r in result["rows"])
    work["remaining_budget_s"] = 0
    result = w.measure(work, tmp_path / "censored", 0)
    assert result["rows"][1]["status"] == "censored"
    work.pop("remaining_budget_s")
    monkeypatch.setattr(
        w, "prepare", lambda *a: dict(prefix_tokens=list(range(257)), answer_tokens=[1, 2])
    )
    result = w.measure(work, tmp_path / "length", 0)
    assert "padded_token_length" in result["rows"][1]["exclusion_reason"]

    def fail(*a, **k):
        raise RuntimeError("native failure control")

    monkeypatch.setattr(binding, "Llama", fail)
    result = w.measure(work, tmp_path / "load-failed", 0)
    assert result["current_work_receipt"]["inference_substrate_class"] == "model_load_no_generation"
    assert result["current_work_receipt"]["invocation_counts"]["model_loads_failed"] == 1


@pytest.mark.parametrize("defect", ["hash", "env", "vram", "tokenizer", "forward"])
def test_native_resource_defects_have_exact_receipts(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, defect: str
) -> None:
    w, work, model, binding = native_fixture(tmp_path, monkeypatch)
    if defect == "hash":
        work["model"]["sha256"] = "sha256:wrong"
    if defect == "env":
        work["config"]["env_vars"] = {"CUDA_VISIBLE_DEVICES": "0"}
    if defect == "vram":
        monkeypatch.setattr(w, "gpu_state", lambda: dict(index=0, free_mb=0, used_mb=0))
    if defect == "tokenizer":
        monkeypatch.setattr(model, "token_eos", lambda: 1)
    if defect == "forward":

        def fail(*a):
            raise RuntimeError("forward control")

        monkeypatch.setattr(model, "eval", fail)
    result = w.measure(work, tmp_path / "worker", 0)
    if defect == "forward":
        assert result["current_work_receipt"]["invocation_counts"]["forward_calls_failed"] == 1
    else:
        assert result["blocker"] and not result["preconditions_checked"][-1]["available"]


def inventory_fixture(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    def save(name, value):
        path = tmp_path / name
        d.atomic_json(path, value)
        return d.ref(path)

    rows = [
        dict(
            unit_id=f"q{i:02}__{s}",
            qid=f"q{i:02}",
            sibling=s,
            role="TEST",
            group_id=f"g{i:02}",
            features=[0.0] * 7,
            token_count=2,
        )
        for i in range(20)
        for s in ["llama3-8b", "gemma-2-9b", "mistral-7b"]
    ]
    raw = [dict(r, question="Q", answer_text="A") for r in rows]
    transform = dict(
        median=[0.0] * 7, mean=[0.0] * 7, scale=[1.0] * 7, minimum=[-1.0] * 7, maximum=[1.0] * 7
    )
    static = save("features.json", dict(rows=rows))
    online = save("online.json", dict(fitted=transform))
    predictions = [dict(r, arm="combined", probability=0.5, decision="escalate") for r in rows]
    heads = save(
        "heads.json",
        dict(
            transform=transform,
            heads={"combined": dict(coefficients=[0.0], feature_indices=[], temperature=1.0)},
        ),
    )
    pred = save("pred.json", dict(rows=predictions))
    states = dict(
        coefficients={"adaptive_linear": [0.0] * 8},
        temperature=dict(u=0.0),
        retention_rows=[
            dict(
                original_qid=r["qid"],
                sibling=["llama3-8b", "gemma-2-9b", "mistral-7b"].index(r["sibling"]),
                arm="adaptive_linear",
                value=0.5,
                decision="escalate",
            )
            for r in rows
        ],
    )
    state = save("state.json", dict(state=states))
    request = save("request.json", {})
    labels = save("labels.json", dict(labels=[]))
    data = save(
        "online-data.json", dict(streams=[dict(state=state, request=request, labels=labels)])
    )
    groups = save(
        "groups.json", dict(partition=dict(roles=dict(test=[f"g{i:02}" for i in range(20)])))
    )
    manifest = save("manifest.json", {})
    monkeypatch.setattr(
        d,
        "COHORT_INPUTS",
        {
            "roles": (groups["path"], groups["sha256"]),
            "manifest": (manifest["path"], manifest["sha256"]),
        },
    )
    values = [
        dict(source_ready_score=1),
        dict(
            logit_runtime_ready_score=1,
            qualified_runtime_config={},
            work=dict(model={}, native_libraries=[], roster=raw),
        ),
        dict(
            admission_ready_score=1,
            static_features_reference=static,
            online_features_reference=online,
        ),
        dict(
            static_predictions_ready_score=1,
            fitted_heads_reference=heads,
            static_prediction_reference=pred,
        ),
        dict(
            online_predictions_ready_score=1,
            data_reference=data,
            work_reference=save("online-work.json", {}),
        ),
    ]
    pins = {}
    for (name, (_, fields)), value in zip(d.PINS.items(), values, strict=True):
        ref = save("results/experiment_" + name + ".json", value)
        pins[name] = (ref["sha256"][7:], fields)
    monkeypatch.setattr(d, "PINS", pins)
    monkeypatch.setattr(
        d.source, "inspect", lambda root: dict(checks=[dict(passed=True)], sources=[])
    )
    return values, pins


def test_full_inventory_and_independent_branches(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    values, pins = inventory_fixture(tmp_path, monkeypatch)
    work = d.inspect(tmp_path)
    assert work["eligible"] == dict(static=True, online=True)
    assert len(work["panel"]) == 60
    values[4]["online_predictions_ready_score"] = 0
    name = list(pins)[4]
    path = tmp_path / "results" / ("experiment_" + name + ".json")
    d.atomic_json(path, values[4])
    pins[name] = (d.ref(path)["sha256"][7:], pins[name][1])
    work = d.inspect(tmp_path)
    assert work["eligible"] == dict(static=True, online=False)
    assert "static" in work["heads"]


@pytest.mark.parametrize("branch", ["common", "source", "static", "online"])
def test_inventory_missing_transitive_operand(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, branch: str
) -> None:
    inventory_fixture(tmp_path, monkeypatch)
    if branch == "common":
        (tmp_path / "features.json").unlink()
    if branch == "source":
        monkeypatch.setattr(
            d.source, "inspect", lambda root: dict(checks=[dict(passed=False)], sources=[])
        )
    if branch == "static":
        (tmp_path / "heads.json").unlink()
    if branch == "online":
        (tmp_path / "online-data.json").unlink()
    work = d.inspect(tmp_path)
    assert not all(work["eligible"].values())
    assert any(not c["passed"] for c in work["checks"])


def test_qualification_and_terminal_commands(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from types import SimpleNamespace
    from carnot.reporting import complete_cost_runner_v822 as r

    paths = []

    class Coverage:
        def __init__(self, **kwargs):
            pass

        def combine(self, **kwargs):
            pass

        def save(self):
            pass

        def json_report(self, outfile):
            Path(outfile).write_text("{}")

        def analysis2(self, path):
            return path, [1, 2], [], [], ""

    def child(name, argv, logs, **kwargs):
        paths.append((name, argv))
        return dict(name=name, exit_code=0, passed=True)

    monkeypatch.setattr(r, "Coverage", Coverage)
    monkeypatch.setattr(r, "child", child)
    monkeypatch.setattr(r.checks, "validation_ok", lambda *a: True)
    result = r.qualify(tmp_path / "validation")
    assert result["passed"] and result["coverage"]["complete"]
    assert set(name for name, argv in paths) == {
        "owned_tests",
        "ruff_check",
        "ruff_format",
        "mypy",
        "spec_coverage",
    }
    monkeypatch.setattr(r, "replay", lambda p: dict(passed=True))
    assert r.terminal(tmp_path / "candidate.json", tmp_path)["passed"]
    assert {"adversarial", "strict_rows", "cold_replay"} <= {name for name, argv in paths}


def test_main_worker_and_adaptation_paths(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from carnot.reporting import complete_cost_runner_v822 as r
    from carnot.reporting import complete_cost_worker_v822 as w

    work = tmp_path / "work.json"
    d.atomic_json(work, {})
    monkeypatch.setattr(w, "measure", lambda *a: dict(blocker=None))
    assert r.main(["--worker", str(work), str(tmp_path / "worker"), "0"]) == 0
    monkeypatch.setattr(w, "adapt", lambda *a: dict(current="private"))
    assert r.main(["--adapt", str(work), str(tmp_path / "adapt")]) == 0
    assert d.read(d.ref(tmp_path / "adapt/adaptation.json")) == dict(current="private")
    with pytest.raises(SystemExit):
        r.main(["--private-output", str(d.ROOT / "results/private.json")])


def test_replay_detects_rehashed_aggregate_and_sources(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from carnot.reporting import complete_cost_runner_v822 as r

    work = d.inspect(tmp_path)
    work["code_config_hashes"] = []
    data = dict(runtimes=[], adaptations=[])
    validation = dict(passed=False, receipts=[], coverage={})
    health = dict(affects_gate=False)
    value = r.build(work, data, validation, health, tmp_path, 0, {})
    path = tmp_path / "candidate.json"
    d.atomic_json(path, value)
    assert r.replay(path)["passed"]
    value["cost_rows"][0]["status"] = "completed"
    d.atomic_json(path, value)
    with pytest.raises(ValueError, match="reduction_drift"):
        r.replay(path)
    reference = d.ref(tmp_path / "work.json")
    (tmp_path / "work.json").write_text("edited")
    with pytest.raises(ValueError, match="source_hash_drift"):
        r.verify_hash(reference)


def test_main_supervision_and_missing_child_results(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from carnot.reporting import complete_cost_runner_v822 as r

    real_root = d.ROOT
    work = dict(
        root=str(tmp_path),
        checks=[dict(path=str(tmp_path), artifact_field="available", passed=True)],
        sources=[],
        heads={},
        expected={},
        panel=[],
        adaptation=[],
        eligible=dict(static=True, online=True),
        config=dict(env_vars={}),
    )
    monkeypatch.setattr(d, "ROOT", tmp_path)
    monkeypatch.setattr(d, "inspect", lambda root: copy.deepcopy(work))
    monkeypatch.setattr(r, "qualify", lambda raw: dict(passed=False, receipts=[], coverage={}))
    monkeypatch.setattr(r.checks, "health_run", lambda raw: dict(affects_gate=False))
    monkeypatch.setattr(r, "build", lambda *a: dict(honest_verdict="complete_blocked_test"))
    monkeypatch.setattr(r, "publish_primary", lambda output, value, validator: None)

    def child(name, argv, logs, **kwargs):
        if name.startswith("measure"):
            index = argv.index("--worker")
            target = Path(argv[index + 2])
            d.atomic_json(target / "runtime.json", dict(rows=[], current_work_receipt={}))
        if name.startswith("adapt"):
            index = argv.index("--adapt")
            target = Path(argv[index + 2])
            d.atomic_json(target / "adaptation.json", dict(data={}))
        return dict(passed=True)

    monkeypatch.setattr(r, "child", child)
    assert r.main([]) == 0
    monkeypatch.setattr(r, "child", lambda *a, **k: dict(passed=False))
    assert r.main([]) == 0

    def no_adapt(name, argv, logs, **kwargs):
        if name.startswith("measure"):
            return child(name, argv, logs, **kwargs)
        return dict(passed=False)

    monkeypatch.setattr(r, "child", no_adapt)
    assert r.main([]) == 0

    class Clock:
        def __init__(self):
            self.counter = 0

        def __call__(self):
            self.counter += 1
            return self.counter * 4000 * 10**9

    monkeypatch.setattr(r.time, "monotonic_ns", Clock())
    assert r.main([]) == 0
    monkeypatch.setattr(d, "ROOT", real_root)


def test_positive_current_receipts_and_replay_controls(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from carnot.reporting import complete_cost_runner_v822 as r

    w, work, model, binding = native_fixture(tmp_path, monkeypatch)
    work.update(
        root=str(tmp_path),
        checks=[dict(path=str(tmp_path), artifact_field="fixture", passed=True)],
        sources=[],
        code_config_hashes=[],
        adaptation=[],
    )
    runtime = w.measure(work, tmp_path / "native", 0)
    runtime["runtime_reference"] = d.ref(tmp_path / "native/runtime.json")
    data = dict(runtimes=[runtime], adaptations=[])
    validation = dict(passed=True, receipts=[], coverage={})
    monkeypatch.setattr(d, "inspect", lambda root: copy.deepcopy(work))
    monkeypatch.setattr(r.checks, "validation_ok", lambda *a: True)
    value = r.build(work, data, validation, dict(affects_gate=False), tmp_path, 0, {})
    path = tmp_path / "candidate.json"
    d.atomic_json(path, value)
    assert r.replay(path)["passed"]
    monkeypatch.setattr(r.checks, "validation_ok", lambda *a: False)
    with pytest.raises(ValueError, match="validation_drift"):
        r.replay(path)
    monkeypatch.setattr(r.checks, "validation_ok", lambda *a: True)
    monkeypatch.setattr(r, "validate_current_work_receipt", lambda receipt: ["control"])
    with pytest.raises(ValueError, match="current_work_drift"):
        r.replay(path)
    monkeypatch.setattr(r, "validate_current_work_receipt", lambda receipt: [])
    row = runtime["rows"][1]
    row["output"]["probability"] = 0.7
    d.atomic_json(
        tmp_path / "native/runtime.json",
        {k: v for k, v in runtime.items() if k != "runtime_reference"},
    )
    runtime["runtime_reference"] = d.ref(tmp_path / "native/runtime.json")
    d.atomic_json(tmp_path / "data.json", data)
    value["data_reference"] = d.ref(tmp_path / "data.json")
    d.atomic_json(path, value)
    with pytest.raises(ValueError, match="scientific_output_drift"):
        r.replay(path)
    runtime["rows"][1]["status"] = "censored"
    d.atomic_json(tmp_path / "data.json", data)
    value["data_reference"] = d.ref(tmp_path / "data.json")
    d.atomic_json(path, value)
    with pytest.raises(ValueError, match="measurement_drift"):
        r.replay(path)
    work["panel"] = []
    with pytest.raises(ValueError, match="authentication_drift"):
        r.replay(path)


def test_actual_child_refuses_unavailable_operands(tmp_path: Path) -> None:
    import os
    import subprocess

    path = tmp_path / "work.json"
    d.atomic_json(path, dict(panel=[], heads={}, eligible={}, config={}))
    env = dict(os.environ)
    env.pop("PYTHONPATH", None)
    result = subprocess.run(
        [
            str(d.ROOT / ".venv/bin/python"),
            str(d.ROOT / d.CLI),
            "--worker",
            str(path),
            str(tmp_path / "worker"),
            "0",
        ],
        cwd=tmp_path,
        env=env,
        capture_output=True,
        text=True,
    )
    assert result.returncode == 1
    runtime = json.loads((tmp_path / "worker/runtime.json").read_bytes())
    assert not runtime["current_work_receipt"]["model_invoked"]


def test_monitor_bundle_accounting_and_complete_adaptation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from carnot.reporting import complete_cost_runner_v822 as r

    work = d.inspect(tmp_path)
    work.update(code_config_hashes=[], adaptation=[{}])
    a = dict(
        component_clocks_s={"monitoring_bundle": 0.1, "noninterfering_escalation_eviction": 0.2},
        cpu_clocks_s={"monitoring_bundle": 0.05},
        complete_clock_s=0.3,
        monitoring_scope="joint proxy",
        states_match_original=True,
        data=dict(
            streams=[{}],
            recovery_rows=[dict(passed=True)],
            shadow_rows=[dict(queried=True), dict(queried=False)],
        ),
    )
    data = dict(runtimes=[], adaptations=[a, a, a])
    work["eligible"]["online"] = True
    value = r.build(
        work,
        data,
        dict(passed=True, receipts=[], coverage={}),
        dict(affects_gate=False),
        tmp_path,
        0,
        {},
    )
    assert value["adaptation_cost_ready_score"] == 1
    assert len(value["v822_monitoring_cost_and_hardware_leads"]["measurements"]) == 3
    assert value["escalation_cost_accounting"][0]["query_numerator"] == 1
    assert value["escalation_cost_accounting"][0]["query_denominator"] == 2
    a["states_match_original"] = False
    assert not r.gates(work, data, True)["adaptation"]


def test_initialization_mismatch_and_adaptation_reference_drift(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from carnot.reporting import complete_cost_runner_v822 as r
    from carnot.reporting import complete_cost_worker_v822 as w

    request = tmp_path / "request.json"
    labels = tmp_path / "labels.json"
    d.atomic_json(request, {"original": True})
    d.atomic_json(labels, {"labels": []})
    work = dict(adaptation_work={}, adaptation=[dict(request=d.ref(request), labels=d.ref(labels))])
    monkeypatch.setattr(w.adaptation.d, "requests", lambda work: [dict(request={}, labels=[])])
    with pytest.raises(ValueError, match="initialization_output_mismatch"):
        w.adapt(work, tmp_path)
    work = d.inspect(tmp_path)
    work["code_config_hashes"] = []
    original = tmp_path / "original-adaptation.json"
    d.atomic_json(original, {"original": True})
    data = dict(runtimes=[], adaptations=[dict(adaptation_reference=d.ref(original), edited=True)])
    # Readiness short-circuits before it consumes incomplete adaptation records.
    data["adaptations"] = [dict(adaptation_reference=d.ref(original), edited=True)]
    value = r.build(
        work,
        dict(runtimes=[], adaptations=[]),
        dict(passed=False, receipts=[], coverage={}),
        dict(affects_gate=False),
        tmp_path,
        0,
        {},
    )
    d.atomic_json(tmp_path / "data.json", data)
    value["data_reference"] = d.ref(tmp_path / "data.json")
    path = tmp_path / "candidate.json"
    d.atomic_json(path, value)
    with pytest.raises(ValueError, match="adaptation_drift"):
        r.replay(path)


def test_output_mismatch_names_exact_failed_gate_operand(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from carnot.reporting import complete_cost_runner_v822 as r

    w, work, model, binding = native_fixture(tmp_path, monkeypatch)
    work.update(
        root=str(tmp_path),
        checks=[dict(path=str(tmp_path), artifact_field="fixture", passed=True)],
        sources=[],
        code_config_hashes=[],
        adaptation=[],
    )
    work["expected"]["static"]["q__a/combined"]["probability"] = 0.8
    runtime = w.measure(work, tmp_path / "native", 0)
    value = r.build(
        work,
        dict(runtimes=[runtime], adaptations=[]),
        dict(passed=True, receipts=[], coverage={}),
        dict(affects_gate=False),
        tmp_path,
        0,
        {},
    )
    mismatch = [
        c for c in value["gate_check_summary"] if c.get("check") == "scientific_output_match"
    ]
    assert len(mismatch) == 2 and all(not c["passed"] for c in mismatch)
    assert all(
        c["expected"]["probability"] == 0.8 and c["observed"]["probability"] == 0.5
        for c in mismatch
    )


def test_blocked_after_load_scanner_policy_is_narrow(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """SCENARIO-REPORT-9733-V822-POST-LOAD-BLOCK: never erase an actual load."""
    from carnot.reporting import complete_cost_runner_v822 as r

    w, work, model, binding = native_fixture(tmp_path, monkeypatch)
    runtime = w.measure(work, tmp_path / "native", 0)
    value = dict(
        gate_policy=d.POLICY,
        verdict_class="blocked",
        honest_verdict="complete_blocked_complete_cost",
        inference_substrate_class="model_load_no_generation",
        current_work_receipts=[runtime["current_work_receipt"]],
    )
    path = tmp_path / "scanner.stdout"
    detail = "inference_substrate_class=model_load_no_generation claims a model ran, but honest_verdict='complete_blocked_complete_cost' is a blocked_* verdict. Declare blocked_no_run when preconditions failed."
    report = dict(
        flagged_count=1,
        reports=[
            dict(flags=[dict(kind="SUBSTRATE_CLASS_MISMATCH", severity="critical", detail=detail)])
        ],
    )
    d.atomic_json(path, report)
    receipt = dict(
        exit_code=1, timed_out=False, stdout_path=str(path), stdout_sha256=d.ref(path)["sha256"]
    )
    assert r.post_load_policy(value, receipt)["passed"]
    assert not r.post_load_policy(dict(value, current_work_receipts=[]), receipt)["passed"]
    assert not r.post_load_policy(dict(value, gate_policy="old_policy"), receipt)["passed"]
    broken = copy.deepcopy(value)
    broken["current_work_receipts"][0]["event_sha256"] = "changed"
    assert not r.post_load_policy(broken, receipt)["passed"]
    report["reports"][0]["flags"].append(dict(kind="DURATION_TOO_SHORT"))
    d.atomic_json(path, report)
    receipt["stdout_sha256"] = d.ref(path)["sha256"]
    assert not r.post_load_policy(value, receipt)["passed"]
    receipt["stdout_sha256"] = "wrong"
    assert not r.post_load_policy(value, receipt)["passed"]
    path.write_text("invalid json")
    receipt["stdout_sha256"] = d.ref(path)["sha256"]
    assert not r.post_load_policy(value, receipt)["passed"]
