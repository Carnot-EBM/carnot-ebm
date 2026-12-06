"""REQ-REPORT-9880-AUTH/RAW/VIEWS/GATES/PUBLICATION: public-only admission."""

from copy import deepcopy
import hashlib
import json
from pathlib import Path
import runpy
import sys

import numpy as np
import pytest
from test_halueval_admission_9788 import reference_features

from carnot.reporting import gsmplus_admission_9880 as c
from carnot.reporting.gsmplus_logits_a_9877 import features as archived_features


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
    categories = [k for k, count in c.TYPE_COUNTS.items() for _ in range(count)]
    roster = [
        dict(
            item_id=f"gsmplus/test:{i}",
            source_row_id=str(i),
            selection_order=i,
            question=f"question {i}",
            candidate="candidate",
            seed_question_sha256=hashlib.sha256(f"question {i}".encode()).hexdigest(),
            perturbation_type=categories[i],
            shard="abc"[i // 300],
            static_role="TRAIN450" if i < 450 else "CAL150" if i < 600 else "TEST300",
            answer_start=1,
            answer_end=3,
            answer_start_uncond=1,
            answer_end_uncond=3,
            answer_token_count=2,
            tokens_cond=[0, 1, 2],
            tokens_uncond=[3, 1, 2],
            total_tokens_cond=3,
            total_tokens_uncond=3,
        )
        for i in range(900)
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
    protocol = dict(features=protocol)
    protocol.update(
        online=dict(stream="TRAIN450 blocks of30", release="predict before release"),
        diagnostics=dict(c.DIAGNOSTICS),
        templates=dict(L_pad=512),
        delta_prm_diagnostics=dict(formula="step_gain=-mean_delta_nll_ctx"),
    )
    authority = dict(
        experiment_id=9875,
        task_id="exp9875-gsmplus-cohort-authority",
        milestone=c.MILESTONE,
        target_model=dict(hf_id=c.MODEL_ID, sha256=c.MODEL_HASH, inference_invoked=False),
        exposure_overlap_count=0,
        perturbation_type_counts=c.TYPE_COUNTS,
        preregistered_protocol=protocol,
        public_roster_reference=save("public.json", dict(rows=roster)),
        protocol_reference=save("protocol.json", protocol),
        evaluator_labels_reference=dict(path="/never/evaluator_labels.json", sha256="opaque"),
    )
    for i, letter in enumerate("abc"):
        authority[f"shard_{letter}_reference"] = save(
            f"roster-{letter}.json", dict(rows=roster[300 * i : 300 * (i + 1)])
        )
    authority["role_roster_reference"] = save(
        "roles.json", dict(rows=[{k: r[k] for k in c.ROLE_FIELDS} for r in roster])
    )
    authority["inventory_reference"] = save("inventory.json", dict(overlap_seed_ids=[]))
    authority["role_seal_reference"] = save(
        "role-seal.json",
        dict(
            role_roster_reference=authority["role_roster_reference"],
            protocol_reference=authority["protocol_reference"],
            sealed_monotonic_ns=1,
        ),
    )
    authority["seal_reference"] = save(
        "seal.json",
        dict(
            {
                k: v
                for k, v in authority.items()
                if k.endswith("_reference") and "evaluator" not in k
            },
            roles_sealed_monotonic_ns=1,
            label_assignment_monotonic_ns=2,
        ),
    )
    artifacts = {9875: authority}
    for i, letter in enumerate("abc"):
        selected = roster[300 * i : 300 * (i + 1)]
        work = dict(config=cfg, protocol=protocol, roster=selected)
        work["binding"] = c.base.canonical_hash(work)
        rows = [
            dict(
                item_id=r["item_id"],
                selection_order=r["selection_order"],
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
        artifacts[9877 + i] = dict(
            experiment_id=9877 + i,
            task_id=f"exp{9877 + i}-gsmplus-logits-{letter}",
            milestone=c.MILESTONE,
            evaluator_vault_opened=False,
            raw_pair_count=30,
            target_model=dict(hf_id=c.MODEL_ID, sha256=c.MODEL_HASH),
            label_access_count=0,
            generated_tokens=0,
            item_count=300,
            forward_count=600,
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
    """SCENARIO-REPORT-9880-AUTH/VIEWS: even hashing cannot touch the vault."""
    original = Path.open

    def guard(path, *args, **kwargs):
        assert "evaluator_labels" not in str(path)
        return original(path, *args, **kwargs)

    monkeypatch.setattr(Path, "open", guard)
    data = c.admit(c.source(evidence))
    assert len(data["rows"]) == 900 and len(data["recompute_rows"]) == 90
    assert data["perturbation_type_counts"] == c.TYPE_COUNTS
    assert data["max_abs_recompute_diff"] <= 1e-12
    assert [len(v) for v in data["static"]["splits"].values()] == [450, 150, 300]
    blocks = data["online"]["blocks"]
    assert len(blocks) == 15 and all(len(b["rows"]) == 30 for b in blocks)
    assert [r["selection_order"] for b in blocks for r in b["rows"]] == list(range(450))
    assert all(b["fit_blocks"] == list(range(i)) for i, b in enumerate(blocks))
    assert all("stream_order" not in r for r in data["static"]["splits"]["TRAIN450"])
    assert data["online"]["schedule"]["block_size"] == 30
    with pytest.raises(ValueError, match="label"):
        c.base.read(dict(path="/never/evaluator_labels.json", sha256="bad"))


def test_independent_arithmetic():
    """SCENARIO-REPORT-9880-RAW: direct probabilities independently check every family."""
    z = np.array([[1, 2, 3, -1], [2, -2, 1, 3]], dtype=np.float32)
    u = z[::-1].copy()
    for tokens, a, b in [([1, 2], z, u), ([1], z[:1], u[:1])]:
        got = c.features(a, b, tokens)
        for key, expected in reference_features(a, b, tokens).items():
            np.testing.assert_allclose(got[key], expected, atol=1e-14, rtol=0)
        assert c.difference(got, archived_features(a, b, tokens)) <= 1e-12
        assert got["pacr"]["diagnostic_only"] is True
        assert got["delta_prm"]["step_gain"] == -got["probability_length_rich"][11]
        c.validate_features(got, len(tokens))
    assert c.difference([], []) == 0
    for bad in [{}, dict(got, delta_prm={}), dict(got, pacr={})]:
        with pytest.raises((ValueError, KeyError)):
            c.validate_features(bad, 1)
    for bad in [None, "bad", True, float("nan")]:
        with pytest.raises(ValueError):
            c.difference(bad, 1.0)
    for a, b in [([1], []), ({"x": 1}, {}), ("x", "y"), (True, False)]:
        with pytest.raises(ValueError):
            c.difference(a, b)


@pytest.mark.parametrize("number", [9875, 9877, 9878, 9879])
def test_source_hash_drift(evidence, number):
    """SCENARIO-REPORT-9880-AUTH: top-level pins reject changed historical bytes."""
    (evidence / c.PINS[number][0]).write_text("{}")
    with pytest.raises(ValueError):
        c.source(evidence)


@pytest.mark.parametrize(
    "kind", ["seal", "protocol", "binding", "config", "runtime", "labels", "schema"]
)
def test_rehashed_source_drift(evidence, monkeypatch, kind):
    """SCENARIO-REPORT-9880-AUTH: internal bindings survive attacker rehashing."""
    number = 9875 if kind in ["seal", "protocol"] else 9877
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
            value["features"]["localized_contrastive_energy"] = []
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
            seed_question_sha256=w["public"]["rows"][1]["seed_question_sha256"]
        ),
        lambda w: w["public"]["rows"][0].update(static_role="TEST300"),
        lambda w: w["public"]["rows"][0].update(perturbation_type="unknown"),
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
    """SCENARIO-REPORT-9880-RAW: bad identities, shapes and values fail admission."""
    work = c.source(evidence)
    mutation(work)
    with pytest.raises(ValueError):
        c.admit(work)


def test_raw_safety(evidence, monkeypatch):
    """SCENARIO-REPORT-9880-RAW: dtype, shape and safety timeout are enforced."""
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
    """SCENARIO-REPORT-9880-PUBLICATION/GATES: rehashed claims must match sources."""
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
    assert value["gsmplus_admission_ready_score"] == 1
    assert value["label_access_count"] == 0 and value["item_count"] == 900
    assert value["milestone"] == "2026.12.834"
    assert value["task_id"] == "exp9880-gsmplus-admission"
    assert type(value["experiment_id"]) is int and value["experiment_id"] == 9880
    assert value["evaluator_vault_opened"] is False
    assert len(value["per_unit_rows"]) == 93
    assert value["current_work_receipts"][0]["invocation_counts"]["model_loads_completed"] == 0
    path = evidence / "result.json"
    c.base.publish(path, value)
    assert c.replay(path)["passed"]
    for key, bad in [
        ("item_count", 599),
        ("perturbation_type_counts", {}),
        ("max_abs_recompute_diff", 0.1),
        ("label_access_count", 1),
        ("rows", []),
        ("gate_policy", "old"),
        ("gsmplus_admission_ready_score", 0),
        ("MODEL_SPECS", [{}]),
    ]:
        c.base.publish(path, dict(value, **{key: bad}))
        assert not c.replay(path)["passed"]
    c.base.atomic_json(path, dict(value, reproducibility_checksum="bad"))
    assert not c.replay(path)["passed"]
    c.base.publish(path, value)
    side = Path(value["online_stream_view_reference"]["path"])
    altered = json.loads(side.read_bytes())
    altered["blocks"].reverse()
    c.base.atomic_json(side, altered)
    c.base.publish(path, dict(value, online_stream_view_reference=c.base.ref(side)))
    assert not c.replay(path)["passed"]
    assert not c.replay(evidence / "absent.json")["passed"]
    negative = c.build(work, data, [], coverage, {}, evidence / "negative", "20261206", 0.01, {}, 1)
    assert negative["honest_verdict"] == "complete_disqualified_v834_gsmplus_admission"


def test_qualify(tmp_path, monkeypatch):
    """SCENARIO-REPORT-9880-GATES: consumers run and empty coverage fails."""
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
    """SCENARIO-REPORT-9880-PUBLICATION: gates precede health and canonical write."""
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
    assert json.loads(output.read_bytes())["gsmplus_admission_ready_score"] == 1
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


@pytest.mark.parametrize("number", [9875, 9877, 9878, 9879])
@pytest.mark.parametrize(
    "field,bad", [("milestone", "2026.12.833"), ("task_id", "wrong"), ("experiment_id", True)]
)
def test_exact_source_identity(evidence, monkeypatch, number, field, bad):
    """SCENARIO-REPORT-9880-AUTH: rehashing cannot authorize another shard identity."""
    path = evidence / c.PINS[number][0]
    artifact = json.loads(path.read_bytes())
    artifact[field] = bad
    c.base.atomic_json(path, artifact)
    monkeypatch.setitem(c.PINS, number, (path.name, c.base.ref(path)["sha256"]))
    with pytest.raises(ValueError, match="identity"):
        c.source(evidence)


def test_diagnostic_inputs(evidence):
    """SCENARIO-REPORT-9880-VIEWS: rising confidence has positive slope; CoLD has no fitted result."""
    work = c.source(evidence)
    row = work["public"]["rows"][0]
    value = c.cold(row)
    assert value["answer_to_conditional_length_ratio"] == 2 / 3
    assert value["answer_to_unconditional_length_ratio"] == 2 / 3
    assert value["log1p_answer_length"] == float(np.log1p(2))
    assert value["residualization_measured"] is False
    potentials = dict(
        conditional=dict(nll_t=[2.0, 1.0, 0.0]), unconditional=dict(nll_t=[0.0, 1.0, 2.0])
    )
    slopes = c.pacr(potentials)
    assert slopes["conditional_slope"] > 0
    assert slopes["unconditional_slope"] < 0
    assert slopes["ctx_slope"] == slopes["conditional_slope"] - slopes["unconditional_slope"]
