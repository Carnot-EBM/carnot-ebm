"""REQ-REPORT-9867-AUTH/RAW/VIEWS/GATES/PUBLICATION: public-only admission."""

from copy import deepcopy
import hashlib
import json
from pathlib import Path
import runpy
import sys

import numpy as np
import pytest
from test_halueval_admission_9788 import reference_features

from carnot.reporting import prmbench_admission_9867 as c
from carnot.reporting.prmbench_logits_a_9864 import features as archived_features


@pytest.fixture
def evidence(tmp_path, monkeypatch):
    """All identities remain present while tiny logits make tampering tests cheap."""

    def save(name, value):
        path = tmp_path / name
        c.base.atomic_json(path, value)
        return c.base.ref(path)

    z = np.array([[1, 2, 3, -1], [2, -2, 1, 3]], dtype=np.float32)
    u = np.array([[0, 2, -1, 3], [-1, 1, 3, 2]], dtype=np.float32)
    refs = []
    for name, array in [("conditional", z), ("unconditional", u)]:
        path = tmp_path / (name + ".npy")
        np.save(path, array)
        refs.append(c.base.ref(path))
    categories = [k for k, count in c.CATEGORY_COUNTS.items() for _ in range(count)]
    roster = [
        dict(
            item_id=f"prmbench/preview:{i}",
            source_row_id=str(i),
            selection_order=i,
            question=f"question {i}",
            question_sha256=hashlib.sha256(f"question {i}".encode()).hexdigest(),
            category=categories[i],
            shard="abc"[i // 200],
            static_role="TRAIN300" if i < 300 else "CAL100" if i < 400 else "TEST200",
            answer_start=1,
            answer_end=3,
            answer_start_uncond=1,
            answer_end_uncond=3,
            answer_token_count=2,
            tokens_cond=[0, 1, 2, 0],
            tokens_uncond=[3, 1, 2, 0],
            total_tokens_cond=4,
            total_tokens_uncond=4,
        )
        for i in range(600)
    ]
    cfg = dict(
        rung_id=c.base.RUNG,
        pad_length=512,
        cuda_device_index=1,
        execution_mode="single_pass",
        reset_method="memory_clear",
        generated_tokens=0,
        env_vars=c.ENV,
        llama_kwargs=dict(flash_attn=True, n_batch=512, n_ubatch=512),
    )
    protocol = {k: v for k, v in c.base.NAMES.items() if k != "raw_energy"}
    protocol.update(
        online=dict(stream="TRAIN300 blocks of30", release="predict before release"),
        stepwise_marginal_information_gain=dict(measured=False, citation=c.MIG["citation"]),
        delta_prm_diagnostics=dict(formula="step_gain=-mean_delta_nll_ctx"),
    )
    authority = dict(
        category_counts=c.CATEGORY_COUNTS,
        preregistered_protocol=protocol,
        public_roster_reference=save("public.json", dict(rows=roster)),
        protocol_reference=save("protocol.json", protocol),
        evaluator_labels_reference=dict(path="/never/evaluator_labels.json", sha256="opaque"),
    )
    for i, letter in enumerate("abc"):
        authority[f"shard_{letter}_reference"] = save(
            f"roster-{letter}.json", dict(rows=roster[200 * i : 200 * (i + 1)])
        )
    authority["seal_reference"] = save(
        "seal.json",
        {k: v for k, v in authority.items() if k.endswith("_reference") and "evaluator" not in k},
    )
    artifacts = {9862: authority}
    for i, letter in enumerate("abc"):
        selected = roster[200 * i : 200 * (i + 1)]
        work = dict(config=cfg, protocol=protocol, roster=selected)
        work["binding"] = c.base.canonical_hash(work)
        rows = [
            dict(
                item_id=r["item_id"],
                selection_order=j,
                source_selection_order=r["selection_order"],
                static_role=r["static_role"],
                status="completed",
                token_ids=[1, 2],
                features=archived_features(z, u, [1, 2]),
                conditional_sha256=c.base.tensor_hash(z),
                unconditional_sha256=c.base.tensor_hash(u),
            )
            for j, r in enumerate(selected)
        ]
        pairs = [
            dict(
                item_id=r["item_id"],
                selection_order=r["selection_order"],
                conditional=refs[0],
                unconditional=refs[1],
            )
            for r in rows[::10]
        ]
        artifacts[9864 + i] = dict(
            label_access_count=0,
            generated_tokens=0,
            item_count=200,
            forward_count=400,
            spot_check_max_abs_logit_error=0.0,
            measurement_error=None,
            qualified_runtime_config_pad512=cfg,
            work_reference=save(f"work-{letter}.json", work),
            shard_features_reference=save(
                f"features-{letter}.json", dict(feature_names=c.base.NAMES, rows=rows)
            ),
            raw_pairs_manifest_reference=save(f"pairs-{letter}.json", dict(rows=pairs)),
            runtime_reference=save(
                f"runtime-{letter}.json",
                dict(rows=rows, raw_pairs=pairs, error=None, label_access_count=0),
            ),
        )
    pins = {n: save(f"artifact-{n}.json", a) for n, a in artifacts.items()}
    monkeypatch.setattr(
        c, "PINS", {n: (Path(r["path"]).name, r["sha256"]) for n, r in pins.items()}
    )
    return tmp_path


def checks():
    return [dict(name=k, passed=True) for k in c.REQUIRED]


def test_public_admission(evidence, monkeypatch):
    """SCENARIO-REPORT-9867-AUTH/VIEWS: even hashing cannot touch the vault."""
    original = Path.open

    def guard(path, *args, **kwargs):
        assert "evaluator_labels" not in str(path)
        return original(path, *args, **kwargs)

    monkeypatch.setattr(Path, "open", guard)
    data = c.admit(c.source(evidence))
    assert len(data["rows"]) == 600 and len(data["recompute_rows"]) == 60
    assert data["category_counts"] == c.CATEGORY_COUNTS
    assert data["max_abs_recompute_diff"] <= 1e-12
    assert [len(v) for v in data["static"]["splits"].values()] == [300, 100, 200]
    blocks = data["online"]["blocks"]
    assert len(blocks) == 15 and all(len(b["rows"]) == 20 for b in blocks)
    assert [r["selection_order"] for b in blocks for r in b["rows"]] == list(range(300))
    assert all(b["fit_blocks"] == list(range(i)) for i, b in enumerate(blocks))
    assert all("stream_order" not in r for r in data["static"]["splits"]["TRAIN300"])
    assert data["online"]["operator_override"]["block_size"] == 20
    with pytest.raises(ValueError, match="label"):
        c.base.read(dict(path="/never/evaluator_labels.json", sha256="bad"))


def test_independent_arithmetic():
    """SCENARIO-REPORT-9867-RAW: direct probabilities independently check every family."""
    z = np.array([[1, 2, 3, -1], [2, -2, 1, 3]], dtype=np.float32)
    u = z[::-1].copy()
    for tokens, a, b in [([1, 2], z, u), ([1], z[:1], u[:1])]:
        got = c.features(a, b, tokens)
        for key, expected in reference_features(a, b, tokens).items():
            np.testing.assert_allclose(got[key], expected, atol=1e-14, rtol=0)
        assert c.difference(got, archived_features(a, b, tokens)) <= 1e-12
        assert got["stepwise_mig"] == c.MIG
        assert got["stepwise_mig"]["value"] is None
        assert got["delta_prm"]["step_gain"] == -got["probability_length_rich"][11]
        c.validate_features(got, len(tokens))
    assert c.difference([], []) == 0
    for bad in [{}, dict(got, delta_prm={}), dict(got, stepwise_mig=dict(c.MIG, measured=True))]:
        with pytest.raises((ValueError, KeyError)):
            c.validate_features(bad, 1)
    for bad in [None, "bad", True, float("nan")]:
        with pytest.raises(ValueError):
            c.difference(bad, 1.0)
    for a, b in [([1], []), ({"x": 1}, {}), ("x", "y"), (True, False)]:
        with pytest.raises(ValueError):
            c.difference(a, b)


@pytest.mark.parametrize("number", [9862, 9864, 9865, 9866])
def test_source_hash_drift(evidence, number):
    """SCENARIO-REPORT-9867-AUTH: top-level pins reject changed historical bytes."""
    (evidence / c.PINS[number][0]).write_text("{}")
    with pytest.raises(ValueError):
        c.source(evidence)


@pytest.mark.parametrize(
    "kind", ["seal", "protocol", "binding", "config", "runtime", "labels", "schema"]
)
def test_rehashed_source_drift(evidence, monkeypatch, kind):
    """SCENARIO-REPORT-9867-AUTH: internal bindings survive attacker rehashing."""
    number = 9862 if kind in ["seal", "protocol"] else 9864
    path = evidence / c.PINS[number][0]
    artifact = json.loads(path.read_bytes())
    if kind == "seal":
        artifact["public_roster_reference"] = artifact["shard_a_reference"]
    elif kind == "labels":
        artifact["label_access_count"] = 1
    elif kind == "config":
        artifact["qualified_runtime_config_pad512"]["pad_length"] = 128
    else:
        field = {
            "protocol": "protocol_reference",
            "binding": "work_reference",
            "runtime": "runtime_reference",
            "schema": "shard_features_reference",
        }[kind]
        side = Path(artifact[field]["path"])
        value = json.loads(side.read_bytes())
        if kind == "protocol":
            value["localized_contrastive_energy"] = []
        elif kind == "binding":
            value["binding"] = "bad"
        elif kind == "schema":
            value["feature_names"] = {}
        else:
            value["error"] = "incomplete"
        c.base.atomic_json(side, value)
        artifact[field] = c.base.ref(side)
    c.base.atomic_json(path, artifact)
    monkeypatch.setitem(c.PINS, number, (path.name, c.base.ref(path)["sha256"]))
    with pytest.raises(ValueError):
        c.source(evidence)


@pytest.mark.parametrize(
    "mutation",
    [
        lambda w: w["public"]["rows"].pop(),
        lambda w: w["public"]["rows"][0].update(item_id=w["public"]["rows"][1]["item_id"]),
        lambda w: w["public"]["rows"][0].update(
            question_sha256=w["public"]["rows"][1]["question_sha256"]
        ),
        lambda w: w["public"]["rows"][0].update(static_role="TEST200"),
        lambda w: w["public"]["rows"][0].update(category="unknown"),
        lambda w: w["public"]["rows"][0].update(answer_end=999),
        lambda w: w["shards"][0]["features"]["rows"][0].update(token_ids=[2, 1]),
        lambda w: w["shards"][0]["features"]["rows"][0].update(conditional_sha256="bad"),
        lambda w: w["shards"][0]["features"]["rows"][0]["features"]["raw_energy"].__setitem__(
            1, 99.0
        ),
        lambda w: w["shards"][0]["features"]["rows"][0]["features"]["token_potentials"]["ctx"][
            "nll_t"
        ].__setitem__(0, float("nan")),
        lambda w: w["shards"][0]["raw"]["rows"].pop(),
        lambda w: w["shards"][0]["raw"]["rows"][0].update(item_id="bad"),
    ],
)
def test_admission_tampering(evidence, mutation):
    """SCENARIO-REPORT-9867-RAW: bad identities, shapes and values fail admission."""
    work = c.source(evidence)
    mutation(work)
    with pytest.raises(ValueError):
        c.admit(work)


def test_raw_safety(evidence, monkeypatch):
    """SCENARIO-REPORT-9867-RAW: dtype, shape and safety timeout are enforced."""
    work = c.source(evidence)
    pair = work["shards"][0]["raw"]["rows"][0]
    path = Path(pair["conditional"]["path"])
    np.save(path, np.zeros((2, 4), dtype=np.float64))
    pair["conditional"] = c.base.ref(path)
    with pytest.raises(ValueError, match="dtype"):
        c.admit(work)
    for a, b, tokens in [
        (np.zeros((2, 4)), np.zeros((1, 4)), [1, 2]),
        (np.zeros((1, 4)), np.zeros((1, 4)), [5]),
        (np.full((1, 4), np.nan), np.zeros((1, 4)), [1]),
    ]:
        with pytest.raises(ValueError):
            c.features(a, b, tokens)
    ticks = iter([0.0, 3301.0])
    monkeypatch.setattr(c.time, "monotonic", lambda: next(ticks))
    with pytest.raises(ValueError, match="timeout"):
        c.admit(work)


def test_build_replay_and_gates(evidence):
    """SCENARIO-REPORT-9867-PUBLICATION/GATES: rehashed claims must match sources."""
    work = c.source(evidence)
    data = c.admit(work)
    coverage = dict(percent_covered=100.0, excluded=0)
    assert c.ready(data, checks(), coverage) == 1
    for bad, cov in [
        ([], coverage),
        (checks()[:-1], coverage),
        (checks() + checks()[:1], coverage),
        ([dict(name=k, passed=False) for k in c.REQUIRED], coverage),
        (checks(), dict(percent_covered=99, excluded=0)),
        (checks(), dict(percent_covered=100, excluded=1)),
    ]:
        assert c.ready(data, bad, cov) == 0
    value = c.build(
        work,
        data,
        checks(),
        coverage,
        dict(ran=[], failed=["historical"], affects_gate=False),
        evidence / "run",
        "20261206",
        0.01,
        dict(auth=0.01),
        1,
    )
    assert value["prmbench_admission_ready_score"] == 1
    assert value["label_access_count"] == 0 and value["admitted_item_count"] == 600
    assert len(value["per_unit_rows"]) == 63
    assert value["current_work_receipts"][0]["invocation_counts"]["model_loads_completed"] == 0
    path = evidence / "result.json"
    c.base.publish(path, value)
    assert c.replay(path)["passed"]
    for key, bad in [
        ("admitted_item_count", 599),
        ("category_counts", {}),
        ("max_abs_recompute_diff", 0.1),
        ("label_access_count", 1),
        ("rows", []),
        ("gate_policy", "old"),
        ("prmbench_admission_ready_score", 0),
        ("MODEL_SPECS", [{}]),
    ]:
        c.base.publish(path, dict(value, **{key: bad}))
        assert not c.replay(path)["passed"]
    c.base.atomic_json(path, dict(value, reproducibility_checksum="bad"))
    assert not c.replay(path)["passed"]
    c.base.publish(path, value)
    side = Path(value["online_views_reference"]["path"])
    altered = json.loads(side.read_bytes())
    altered["blocks"].reverse()
    c.base.atomic_json(side, altered)
    c.base.publish(path, dict(value, online_views_reference=c.base.ref(side)))
    assert not c.replay(path)["passed"]
    assert not c.replay(evidence / "absent.json")["passed"]
    negative = c.build(work, data, [], coverage, {}, evidence / "negative", "20261206", 0.01, {}, 1)
    assert negative["honest_verdict"] == "complete_disqualified_v833_prmbench_admission"


def test_qualify(tmp_path, monkeypatch):
    """SCENARIO-REPORT-9867-GATES: consumers run and empty coverage fails."""
    observed = []

    def command(name, argv, raw, timeout):
        observed.append((name, argv))
        return dict(name=name, passed=True)

    class Cov:
        def __init__(self, **kwargs):
            self.data = kwargs

        def load(self):
            assert self.data

        def analysis2(self, path):
            return path, [1], [], [], ""

    monkeypatch.setattr(c, "command", command)
    monkeypatch.setattr(c, "Coverage", Cov)
    monkeypatch.setattr(c, "code_importers", lambda *a: ["tests/python/test_existing.py"])
    result, coverage = c.qualify(tmp_path)
    assert coverage["percent_covered"] == 100
    assert "tests/python/test_existing.py" in observed[0][1]
    assert next(r for r in result if r["name"] == "ast_importers")["passed"]
    monkeypatch.setattr(Cov, "analysis2", lambda self, path: (path, [], [], [], ""))
    assert c.qualify(tmp_path)[1]["percent_covered"] == 0


def test_main_and_cli(evidence, monkeypatch, capsys):
    """SCENARIO-REPORT-9867-PUBLICATION: gates precede health and canonical write."""
    work = c.source(evidence)
    data = c.admit(work)
    monkeypatch.setattr(c, "source", lambda root: work)
    monkeypatch.setattr(c, "admit", lambda work: data)
    monkeypatch.setattr(
        c,
        "qualify",
        lambda raw: (
            [dict(name=k, passed=True) for k in c.REQUIRED if k not in c.QA_NAMES],
            dict(percent_covered=100, excluded=0),
        ),
    )
    monkeypatch.setattr(
        c, "health_run", lambda raw: dict(ran=[], failed=["old"], affects_gate=False)
    )

    def command(name, argv, raw, timeout):
        raw.mkdir(parents=True, exist_ok=True)
        path = raw / "report.json"
        c.base.atomic_json(path, dict(reports=[dict(loaded=True, max_severity=-1, flags=[])]))
        return dict(name=name, passed=True, timed_out=False, stdout_reference=c.base.ref(path))

    monkeypatch.setattr(c, "command", command)
    output = evidence / "canonical.json"
    args = ["--date", "20261206", "--output", str(output)]
    assert c.main(args) == 0
    assert json.loads(output.read_bytes())["prmbench_admission_ready_score"] == 1
    assert c.main(["--verify", str(output)]) == 0
    assert c.main(["--verify", str(evidence / "missing")]) == 1
    with pytest.raises(SystemExit):
        c.main(["--date", "bad"])
    monkeypatch.setattr(c, "verifier_check", lambda receipt: dict(receipt, passed=False))
    assert c.main([*args, "--raw", str(evidence / "failed")]) == 1
    assert "publication_after" in capsys.readouterr().out
    monkeypatch.setattr(c, "main", lambda: 0)
    with pytest.raises(SystemExit) as exited:
        runpy.run_path(str(c.ROOT / c.CLI), run_name="__main__")
    assert exited.value.code == 0
    assert runpy.run_path(str(c.ROOT / c.CLI), run_name="imported")["MODEL_SPECS"] == []
