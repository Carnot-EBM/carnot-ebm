"""REQ-REPORT-9788-AUTH/RAW/VIEWS/GATES: independent public-only fixtures."""

from copy import deepcopy
import json
from pathlib import Path
import runpy
import sys
from types import SimpleNamespace

import numpy as np
import pytest

from carnot.reporting import halueval_admission_9788 as c


def reference_features(z, u, tokens):
    """Use direct small-vocabulary probabilities as an independent arithmetic oracle."""
    values = []
    for a in (z.astype(float), u.astype(float)):
        normalizer = np.log(np.exp(a).sum(1))
        probabilities = np.exp(a) / np.exp(a).sum(1)[:, None]
        values.append(
            (
                -normalizer,
                normalizer - a[np.arange(len(tokens)), tokens],
                -(probabilities * np.log(probabilities)).sum(1),
                -a[np.arange(len(tokens)), tokens],
            )
        )
    (m, n, h, e), (um, un, uh, ue) = values
    d = e[:-1] - m[1:] if len(tokens) > 1 else np.array([0.0])
    q = np.quantile
    length = np.log1p(len(tokens))
    return dict(
        localized_contrastive_energy=[
            length,
            m.mean(),
            q(m, 0.9),
            q(m, 0.95),
            m.max(),
            m.std(),
            q(m, 0.95) - q(m, 0.5),
            abs(d).mean(),
            q(abs(d), 0.95),
            max(0, d.max()),
            d.mean(),
            e.mean(),
            q(e, 0.95),
            (m - um).mean(),
            q(m - um, 0.95),
            (e - ue).mean(),
        ],
        probability_length_rich=[
            length,
            n.mean(),
            q(n, 0.9),
            q(n, 0.95),
            n.max(),
            n.std(),
            h.mean(),
            q(h, 0.9),
            q(h, 0.95),
            h.max(),
            h.std(),
            (n - un).mean(),
            q(n - un, 0.95),
            (h - uh).mean(),
        ],
        raw_energy=[length, m.mean(), abs(d).mean(), float(len(tokens) == 1)],
    )


@pytest.fixture
def evidence(tmp_path, monkeypatch):
    z = np.array([[1, 2, 3, -1], [2, -2, 1, 3]], dtype=np.float32)
    u = np.array([[0, 2, -1, 3], [-1, 1, 3, 2]], dtype=np.float32)
    pairs = []
    for name, a in [("conditional", z), ("unconditional", u)]:
        path = tmp_path / (name + ".npy")
        np.save(path, a)
        pairs.append(c.ref(path))
    roster = []
    for i in range(900):
        static = "TRAIN450" if i < 450 else "CAL150" if i < 600 else "TEST300"
        roster.append(
            dict(
                item_id=f"halueval/general:{i}",
                selection_order=i,
                static_role=static,
                online_role="STREAM450" if i < 450 else static,
                stream_order=i if i < 450 else None,
                stream_block=i // 30 if i < 450 else None,
                shard="abc"[i // 300],
                answer_tokens=2,
                tokens_cond=[0, 1, 2],
                tokens_uncond=[3, 1, 2],
                answer_start_token_idx=1,
                answer_start_token_idx_uncond=1,
                total_tokens_cond=3,
                total_tokens_uncond=3,
            )
        )

    def save(name, value):
        path = tmp_path / name
        c.atomic_json(path, value)
        return c.ref(path)

    public = save("public_roster.json", dict(rows=roster))
    seal = save("seal.json", dict(public_roster_reference=public))
    cfg = dict(
        rung_id=c.RUNG,
        pad_length=512,
        cuda_device_index=1,
        execution_mode="single_pass",
        generated_tokens=0,
        reset_method="memory_clear",
        env_vars=dict(
            CUDA_VISIBLE_DEVICES="1",
            GGML_CUDA_DISABLE_GRAPHS="1",
            GGML_CUDA_FORCE_CUBLAS_COMPUTE_32F="1",
            CUBLAS_WORKSPACE_CONFIG=":4096:8",
        ),
        llama_kwargs=dict(flash_attn=True, n_batch=512, n_ubatch=512),
    )
    protocol = {k: list(v) for k, v in c.NAMES.items() if k != "raw_energy"}
    authority = dict(
        public_roster_reference=public,
        seal_reference=seal,
        preregistered_protocol=protocol,
        evaluator_label_reference=dict(path="/never/evaluator_labels.json"),
    )
    artifacts = [dict(qualified_runtime_config_pad512=cfg), authority]
    for shard in range(3):
        rows = [
            dict(
                item_id=r["item_id"],
                selection_order=j,
                source_selection_order=r["selection_order"],
                token_ids=[1, 2],
                status="completed",
                conditional_sha256=c.tensor_hash(z),
                unconditional_sha256=c.tensor_hash(u),
                features={
                    k: [float(x) for x in v] for k, v in reference_features(z, u, [1, 2]).items()
                },
            )
            for j, r in enumerate(roster[shard * 300 : (shard + 1) * 300])
        ]
        raw = [
            dict(
                item_id=r["item_id"],
                selection_order=r["selection_order"],
                conditional=pairs[0],
                unconditional=pairs[1],
            )
            for r in rows[::10]
        ]
        work = dict(config=cfg, roster=roster[shard * 300 : (shard + 1) * 300], protocol=protocol)
        work["binding"] = c.canonical_hash(work)
        artifacts.append(
            dict(
                qualified_runtime_config_pad512=cfg,
                selected_rung_id=c.RUNG,
                label_access_count=0,
                generated_tokens=0,
                execution_mode="single_pass",
                work_reference=save(f"work{shard}.json", work),
                shard_feature_table_reference=save(
                    f"features{shard}.json",
                    dict(rows=rows, feature_names=c.NAMES, binding=work["binding"]),
                ),
                raw_pair_manifest_reference=save(f"raw{shard}.json", dict(rows=raw)),
                runtime_reference=save(
                    f"runtime{shard}.json", dict(rows=rows, raw_pairs=raw, error=None)
                ),
            )
        )
    pins = {}
    for i, a in enumerate(artifacts):
        ref = save(f"artifact{i}.json", a)
        pins[f"artifact{i}.json"] = ref["sha256"]
    monkeypatch.setattr(c, "PINS", pins)
    monkeypatch.setattr(c, "PUBLIC_PIN", public["sha256"])
    return tmp_path, c.source(tmp_path)


def checks():
    return [dict(name=k, passed=True) for k in c.REQUIRED]


def test_formulas():
    """SCENARIO-REPORT-9788-RAW: independently check all34 definitions and signs."""
    z = np.array([[1, 2, 3, -1], [3, 1, -2, 2]], dtype=np.float32)
    u = z[:, ::-1].copy()
    for count in [1, 2]:
        expected = reference_features(z[:count], u[:count], [1, 2][:count])
        actual = c.features(z[:count], u[:count], [1, 2][:count])
        for key in expected:
            np.testing.assert_allclose(actual[key], expected[key], rtol=0, atol=1e-14)
    for a, b, t in [
        (z, u, []),
        (z, u[:1], [1, 2]),
        (z, u, [-1, 2]),
        (z, u, [1, 4]),
        (np.full_like(z, np.nan), u, [1, 2]),
    ]:
        with pytest.raises(ValueError):
            c.features(a, b, t)


def test_admission_and_isolation(evidence, monkeypatch):
    """SCENARIO-REPORT-9788-AUTH/VIEWS: never open labels; retain all90 raw pairs."""
    root, work = evidence
    original = Path.open

    def guarded(path, *args, **kwargs):
        assert "evaluator_labels" not in str(path)
        return original(path, *args, **kwargs)

    monkeypatch.setattr(Path, "open", guarded)
    data = c.admit(c.source(root))
    assert len(data["rows"]) == 900 and len(data["recompute_rows"]) == 90
    assert data["max_abs_recompute_diff"] <= 1e-12
    assert [len(data["static"]["splits"][role]) for role in ["TRAIN450", "CAL150", "TEST300"]] == [
        450,
        150,
        300,
    ]
    assert len(data["online"]["blocks"]) == 15
    assert all(len(block) == 30 for block in data["online"]["blocks"])
    assert len(data["online"]["test"]) == 300
    for ref in [
        dict(path="/never/evaluator_labels.json", sha256="bad"),
        dict(path=str(root / "conditional.npy"), sha256="bad"),
    ]:
        with pytest.raises(ValueError):
            c.read(ref)
    for node in [dict(label=0), dict(nested=[dict(is_hallucinated=False)])]:
        with pytest.raises(ValueError):
            c.blind(node)


@pytest.mark.parametrize(
    "mutation",
    [
        lambda w: w["public"]["rows"].pop(),
        lambda w: w["public"]["rows"][0].update(item_id=w["public"]["rows"][1]["item_id"]),
        lambda w: w["public"]["rows"][0].update(static_role="TEST300"),
        lambda w: w["public"]["rows"][0].update(answer_tokens=3),
        lambda w: w["public"]["rows"][0].update(stream_order=100),
        lambda w: w["shards"][0]["features"]["rows"][0]["features"]["raw_energy"].__setitem__(
            1, float("nan")
        ),
        lambda w: w["shards"][0]["features"]["rows"][0]["features"]["raw_energy"].__setitem__(1, 0),
        lambda w: w["shards"][0]["features"]["rows"][0].update(source_selection_order=2),
        lambda w: w["shards"][0]["raw"]["rows"].pop(),
        lambda w: w["shards"][0]["raw"]["rows"][0].update(item_id="wrong"),
    ],
)
def test_reject_admission_drift(evidence, mutation):
    """SCENARIO-REPORT-9788-AUTH/RAW: reject population and numerical drift."""
    _, work = evidence
    mutation(work)
    with pytest.raises(ValueError):
        c.admit(work)


@pytest.mark.parametrize(
    "target,field,value",
    [
        ("artifact0.json", "qualified_runtime_config_pad512", {}),
        ("artifact2.json", "qualified_runtime_config_pad512", {}),
        ("artifact2.json", "label_access_count", 1),
        ("runtime0.json", "error", "failure"),
        ("features0.json", "binding", "wrong"),
        ("work0.json", "binding", "wrong"),
    ],
)
def test_source_drift(evidence, monkeypatch, target, field, value):
    """SCENARIO-REPORT-9788-AUTH: authenticate internal sidecar bindings too."""
    root, _ = evidence
    p = root / target
    payload = json.loads(p.read_bytes())
    payload[field] = value
    c.atomic_json(p, payload)
    if target.startswith("artifact"):
        monkeypatch.setitem(c.PINS, target, c.sha256_file(p))
    else:
        artifact = root / "artifact2.json"
        a = json.loads(artifact.read_bytes())
        key = {
            "runtime0.json": "runtime_reference",
            "features0.json": "shard_feature_table_reference",
            "work0.json": "work_reference",
        }[target]
        a[key] = c.ref(p)
        c.atomic_json(artifact, a)
        monkeypatch.setitem(c.PINS, artifact.name, c.sha256_file(artifact))
    with pytest.raises(ValueError):
        c.source(root)


def test_raw_dtype(evidence):
    """SCENARIO-REPORT-9788-RAW: a rehashed float64 archive is not float32 evidence."""
    root, work = evidence
    p = root / "wrong.npy"
    np.save(p, np.ones((2, 4), dtype=np.float64))
    work["shards"][0]["raw"]["rows"][0]["conditional"] = c.ref(p)
    with pytest.raises(ValueError):
        c.admit(work)


def test_publication_replay_and_gates(evidence, monkeypatch):
    """SCENARIO-REPORT-9788-VIEWS/GATES: replay rederives claims and detects rehashes."""
    root, work = evidence
    data = c.admit(work)
    coverage = dict(percent_covered=100.0, excluded=0)
    assert c.ready(data, checks(), coverage) == 1
    assert c.ready(data, [], coverage) == 0
    assert c.ready(data, [dict(name="bad", passed=False)], coverage) == 0
    assert c.ready(data, checks(), dict(percent_covered=99, excluded=0)) == 0
    assert c.ready(data, checks(), dict(percent_covered=100, excluded=1)) == 0
    value = c.build(
        work,
        data,
        checks(),
        coverage,
        dict(failed=["health"], affects_gate=False),
        root / "output",
        "20261204",
        0.001,
        dict(a=0.001),
        1,
    )
    assert value["target_model"] == "not_applicable_no_model_load"
    path = root / "result.json"
    c.publish(path, value)
    assert c.replay(path)["passed"]
    saved = deepcopy(value)
    for field, v in [
        ("admitted_question_count", 899),
        ("admission_ready_score", 0),
        ("max_abs_recompute_diff", 1),
        ("label_access_count", 1),
    ]:
        bad = deepcopy(saved)
        bad[field] = v
        c.publish(path, bad)
        assert not c.replay(path)["passed"]
    c.publish(path, saved)
    side = Path(saved["online_stream_view_reference"]["path"])
    altered = json.loads(side.read_bytes())
    altered["blocks"].reverse()
    c.atomic_json(side, altered)
    saved["online_stream_view_reference"] = c.ref(side)
    c.publish(path, saved)
    assert not c.replay(path)["passed"]
    path.write_text("{}")
    assert not c.replay(path)["passed"]
    with pytest.raises(ValueError):
        c.publish(path, dict(huge="a" * 10_000_001))


def test_qualification_health_and_heartbeat(tmp_path, monkeypatch):
    """SCENARIO-REPORT-9788-GATES: missing coverage and health never become gate passes."""
    logs = []

    def command(name, argv, raw, timeout):
        raw.mkdir(parents=True, exist_ok=True)
        p = raw / (name + ".stdout")
        p.write_text("FAILED old::test\nERROR old\n")
        logs.append(name)
        return dict(
            name=name,
            argv=argv,
            passed=True,
            timed_out=False,
            wall_time_s=0.01,
            stdout_reference=c.ref(p),
            stderr_reference=c.ref(p),
        )

    monkeypatch.setattr(c, "command", command)
    monkeypatch.setattr(c, "code_importers", lambda *a: [])

    class Cov:
        def __init__(self, **kw):
            pass

        def load(self):
            pass

        def analysis2(self, p):
            return p, [1, 2], [], [], ""

    monkeypatch.setattr(c, "Coverage", Cov)
    checks_, coverage = c.qualify(tmp_path / "checks")
    assert all(r["passed"] for r in checks_) and coverage["percent_covered"] == 100
    assert logs and c.health_run(tmp_path / "health")["affects_gate"] is False

    def failed(*a):
        receipt = command(*a)
        receipt.update(passed=False, timed_out=True)
        return receipt

    monkeypatch.setattr(c, "command", failed)
    assert c.health_run(tmp_path / "health2")["timeouts"]
    monkeypatch.setattr(Cov, "analysis2", lambda self, p: (p, [], [], [], ""))
    assert c.qualify(tmp_path / "empty")[1]["percent_covered"] == 0
    stop = SimpleNamespace(wait=iter([False, True]).__next__)
    monkeypatch.setattr(c.time, "monotonic", lambda: 10)
    c.heartbeat(SimpleNamespace(wait=lambda seconds: stop.wait()), 1)


def test_main_and_cli(evidence, monkeypatch):
    """SCENARIO-REPORT-9788-GATES: exercise the dated entry point and both outcomes."""
    root, work = evidence
    data = c.admit(work)
    monkeypatch.setattr(c, "source", lambda r: work)
    monkeypatch.setattr(c, "admit", lambda w: data)
    monkeypatch.setattr(
        c, "qualify", lambda r: (checks()[:7], dict(percent_covered=100, excluded=0))
    )
    monkeypatch.setattr(c, "health_run", lambda r: dict(affects_gate=False))

    def command(name, argv, raw, timeout):
        raw.mkdir(parents=True, exist_ok=True)
        p = raw / (name + ".json")
        c.atomic_json(p, dict(reports=[dict(loaded=True, max_severity=-1, flags=[])]))
        return dict(name=name, passed=True, timed_out=False, stdout_reference=c.ref(p))

    monkeypatch.setattr(c, "command", command)
    output = root / "run.json"
    assert c.main(["--output", str(output), "--raw", str(root / "run")]) == 0
    assert c.main(["--verify", str(output)]) == 0
    with pytest.raises(SystemExit):
        c.main(["--date", "20200101"])
    monkeypatch.setattr(c, "qualify", lambda r: ([], dict(percent_covered=0, excluded=0)))
    assert c.main(["--output", str(root / "null.json")]) == 1
    monkeypatch.setattr(c, "main", lambda: 0)
    monkeypatch.setattr(sys, "argv", [c.CLI])
    with pytest.raises(SystemExit) as exit_:
        runpy.run_path(str(c.ROOT / c.CLI), run_name="__main__")
    assert exit_.value.code == 0
