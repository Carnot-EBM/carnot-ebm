"""REQ-REPORT-9919-AUTH/RAW/VIEWS/GATES/PUBLICATION: public-only admission."""

from copy import deepcopy
import hashlib
import json
from pathlib import Path
import runpy

import numpy as np
import pytest

from carnot.reporting import tool_admission_9919 as c
from carnot.reporting.tool_logits_a_9916 import features as archived_features


@pytest.fixture
def evidence(tmp_path, monkeypatch):
    """Keep the full population while tiny tensors make mutation checks cheap."""

    def save(name, value):
        path = tmp_path / name
        c.atomic_json(path, value)
        return c.base.ref(path)

    z = np.array([[1, 2, 3, -1], [2, -2, 1, 3], [3, 1, 0, 2]], dtype=np.float32)
    u = np.array([[0, 2, -1, 3], [-1, 1, 3, 2], [1, 2, -1, 0]], dtype=np.float32)
    refs = []
    for name, array in [("conditional", z), ("unconditional", u)]:
        path = tmp_path / (name + ".npy")
        np.save(path, array)
        refs.append(c.base.ref(path))
    roster = [
        dict(
            item_id=f"lettucedetect-tool-output:train:{i}",
            source_row_id=str(i),
            selection_order=i,
            context=f"document {i}",
            question="question",
            answer="aé",
            source_split="train",
            instance_id=f"swe-{i}",
            stream_order=i if i < 360 else None,
            stream_block=i // 30 if i < 360 else None,
            context_sha256=c.document_hash(f"document {i}"),
            answer_length_tertile=c.TERTILES[i % 3],
            shard="ABC"[i // 300],
            static_role="TRAIN360" if i < 360 else "CAL240" if i < 600 else "TEST300",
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
    protocol = dict(
        templates=c.TEMPLATES,
        localization=dict(
            temporal_window_size=5,
            energy_features=c.ENERGY_FEATURES,
            probability_features=c.PROBABILITY_FEATURES,
        ),
    )
    authority = dict(
        experiment_id=9914,
        task_id="exp9914-tool-cohort-authority",
        milestone=c.MILESTONE,
        target_model=dict(hf_id=c.MODEL_ID, sha256=c.MODEL_HASH, inference_invoked=False),
        exposure_overlap_count=0,
        roles_sealed_timestamp_ns=1,
        label_materialization_timestamp_ns=2,
        public_roster_contains_no_labels_or_taxonomy=True,
        public_roster_reference=save("public.json", dict(rows=roster)),
        protocol_reference=save("protocol.json", protocol),
        evaluator_labels_reference=dict(path="/never/evaluator_labels.json", sha256="opaque"),
    )
    for i, letter in enumerate("ABC"):
        authority[f"shard_{letter}_reference"] = save(
            f"roster-{letter}.json", dict(rows=roster[300 * i : 300 * (i + 1)])
        )
    authority["inventory_reference"] = save(
        "inventory.json",
        dict(
            overlap_context_ids=[c.document_hash("excluded document")], cross_split_context_ids=[]
        ),
    )
    authority["role_seal_reference"] = save(
        "role-seal.json",
        dict(
            public_roster_reference=authority["public_roster_reference"],
            protocol_reference=authority["protocol_reference"],
            roles_sealed_timestamp_ns=1,
        ),
    )
    values = archived_features(z, u, [1, 2])
    artifacts = {9914: authority}
    for i, letter in enumerate("ABC"):
        selected = roster[300 * i : 300 * (i + 1)]
        work = dict(
            config=cfg,
            protocol=dict(
                templates=c.TEMPLATES,
                features={k: v for k, v in c.base.NAMES.items() if k != "raw_energy"},
            ),
            roster=selected,
        )
        work["binding"] = c.canonical_hash(work)
        rows = [
            dict(
                item_id=r["item_id"],
                selection_order=r["selection_order"],
                status="completed",
                token_ids=[1, 2],
                features=deepcopy(values),
                conditional_sha256=c.base.tensor_hash(z),
                unconditional_sha256=c.base.tensor_hash(u),
            )
            for r in selected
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
        traces = [
            dict(
                item_id=r["item_id"],
                selection_order=r["selection_order"],
                answer_token_ids=[1, 2],
                answer_byte_offsets=[[0, 1], [1, 3]],
                start_byte=[0, 1],
                end_byte=[1, 3],
                trace_dtype="float64",
                spill_alignment=c.SPILL_ALIGNMENT,
                **c.trace_values(r["features"]),
            )
            for r in rows
        ]
        artifacts[9916 + i] = dict(
            experiment_id=9916 + i,
            task_id=f"exp{9916 + i}-tool-logits-{letter.lower()}",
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
            token_trace_item_count=300,
            token_traces_reference=save(
                f"traces-{letter}.json", dict(rows=traces, offset_basis=c.OFFSET_BASIS)
            ),
            work_reference=save(f"work-{letter}.json", work),
            shard_features_reference=save(
                f"features-{letter}.json", dict(feature_names=c.base.NAMES, rows=rows)
            ),
            raw_pairs_manifest_reference=save(f"pairs-{letter}.json", dict(rows=pairs)),
            runtime_reference=save(
                f"runtime-{letter}.json",
                dict(
                    rows=rows,
                    raw_pairs=pairs,
                    token_traces=traces,
                    error=None,
                    label_access_count=0,
                ),
            ),
        )
    pins = {n: save(f"artifact-{n}.json", a) for n, a in artifacts.items()}
    monkeypatch.setattr(
        c, "PINS", {n: (Path(r["path"]).name, r["sha256"]) for n, r in pins.items()}
    )
    return tmp_path


def admit(work):
    data = c.recompute(work)
    c.align_traces(work, data)
    c.views(work, data)
    return data


def checks():
    return [dict(name=k, passed=True) for k in c.REQUIRED]


def test_public_admission(evidence, monkeypatch):
    """SCENARIO-REPORT-9919-AUTH/VIEWS: even hashing cannot touch the vault."""
    original = Path.open

    def guard(path, *args, **kwargs):
        assert "evaluator_labels" not in str(path)
        return original(path, *args, **kwargs)

    monkeypatch.setattr(Path, "open", guard)
    data = admit(c.source(evidence))
    assert len(data["rows"]) == 900 and len(data["recompute_rows"]) == 90
    assert data["tertile_counts"] == dict.fromkeys(c.TERTILES, 300)
    assert data["max_abs_recompute_diff"] <= 1e-12
    assert [len(v) for v in data["static"]["splits"].values()] == [360, 240, 300]
    blocks = data["online"]["blocks"]
    assert len(blocks) == 12 and all(len(b["rows"]) == 30 for b in blocks)
    assert [r["selection_order"] for b in blocks for r in b["rows"]] == list(range(360))
    assert all(b["fit_blocks"] == list(range(i)) for i, b in enumerate(blocks))

    assert len(data["traces"]["rows"]) == 900
    with pytest.raises(ValueError, match="label"):
        c.base.read(dict(path="/never/evaluator_labels.json", sha256="bad"))
    link = evidence / "alias.json"
    link.symlink_to("/never/evaluator_labels.json")
    with pytest.raises(ValueError, match="label"):
        c.base.read(dict(path=str(link), sha256="bad"))


def test_independent_arithmetic():
    """REQ-REPORT-9919-RAW: direct softmax checks signs, tails and CONCOR."""
    z = np.array([[1, 2, 3, -1], [2, -2, 1, 3], [1, 3, -1, 2], [2, 0, 1, -1]], dtype=np.float32)
    for tokens in [[1], [1, 2], [1, 2, 3]]:
        a, b = z[: len(tokens) + 1], z[: len(tokens) + 1][::-1].copy()
        got = c.features(a, b, tokens)
        assert c.difference(got, archived_features(a, b, tokens)) <= 1e-12
        c.validate_features(got, len(tokens))
        arrays = []
        for raw in [a, b]:
            p = np.exp(raw[:-1].astype(np.float64))
            norm = p.sum(axis=1)
            arrays.append(-np.log(p[np.arange(len(tokens)), tokens] / norm))
        nll, unll = arrays
        np.testing.assert_allclose(got["token_potentials"]["conditional"]["nll_t"], nll, atol=1e-14)
        assert got["concor"]["grounding_margin"] == pytest.approx((unll - nll).mean())
        start = len(tokens) - (len(tokens) + 3) // 4
        assert got["tail_span"]["start"] == start
        assert len(got["tail_span"]["conditional"]["D_t"]) == len(tokens) - start
    for key in ["concor", "tail_span", "pacr", "token_potentials", "localized_contrastive_energy"]:
        bad = deepcopy(got)
        bad[key] = {}
        with pytest.raises((ValueError, KeyError)):
            c.validate_features(bad, 3)
    bad = deepcopy(got)
    bad["concor"]["grounding_margin"] += 0.1
    with pytest.raises(ValueError):
        c.validate_features(bad, 3)
    bad = deepcopy(got)
    bad["token_potentials"]["conditional"]["nll_t"][0] = float("inf")
    with pytest.raises(ValueError):
        c.validate_features(bad, 3)
    with pytest.raises(ValueError):
        c.features(z, z, [9, 2, 1])


@pytest.mark.parametrize("number", [9914, 9916, 9917, 9918])
def test_source_hash_drift(evidence, number):
    """REQ-REPORT-9919-AUTH: pinned artifact bytes cannot change."""
    (evidence / c.PINS[number][0]).write_text("{}")
    with pytest.raises(ValueError, match="hash"):
        c.source(evidence)


@pytest.mark.parametrize("number", [9914, 9916, 9917, 9918])
@pytest.mark.parametrize(
    "field,bad", [("milestone", "2026.12.835"), ("task_id", "wrong"), ("experiment_id", True)]
)
def test_exact_source_identity(evidence, monkeypatch, number, field, bad):
    """REQ-REPORT-9919-AUTH: rehashing cannot authorize foreign identities."""
    path = evidence / c.PINS[number][0]
    value = json.loads(path.read_bytes())
    value[field] = bad
    c.atomic_json(path, value)
    monkeypatch.setitem(c.PINS, number, (path.name, c.base.ref(path)["sha256"]))
    with pytest.raises(ValueError, match="identity"):
        c.source(evidence)


@pytest.mark.parametrize(
    "mutation",
    [
        "duplicate",
        "token",
        "role",
        "tertile",
        "feature",
        "raw",
        "hash",
        "annotation",
        "dtype",
        "pair",
    ],
)
def test_admission_rejects_drift(evidence, mutation):
    """REQ-REPORT-9919-RAW/VIEWS: reject bad population, tensors or fields."""
    work = c.source(evidence)
    row = work["shards"][0]["features"]["rows"][0]
    if mutation == "duplicate":
        work["public"]["rows"][1]["context_sha256"] = work["public"]["rows"][0]["context_sha256"]
    elif mutation == "token":
        row["token_ids"] = [0, 1]
    elif mutation == "role":
        work["public"]["rows"][0]["static_role"] = "TEST300"
    elif mutation == "tertile":
        work["public"]["rows"][0]["answer_length_tertile"] = "other"
    elif mutation == "feature":
        row["features"]["concor"]["grounding_margin"] += 1
    elif mutation == "raw":
        Path(work["shards"][0]["raw"]["rows"][0]["conditional"]["path"]).write_bytes(b"bad")
    elif mutation == "hash":
        row["conditional_sha256"] = "bad"
    elif mutation == "annotation":
        row["features"]["evaluator_label"] = 0
    elif mutation == "dtype":
        pair = work["shards"][0]["raw"]["rows"][0]
        path = evidence / "float64.npy"
        np.save(path, np.zeros((2, 4), dtype=np.float64))
        pair["conditional"] = c.base.ref(path)
    else:
        work["shards"][0]["raw"]["rows"][0]["item_id"] = "wrong"
    with pytest.raises(ValueError):
        admit(work)


def test_build_replay_identity_and_gates(evidence):
    """REQ-REPORT-9919-PUBLICATION/GATES: exact identity precedes publication."""
    work = c.source(evidence)
    data = admit(work)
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
    c.serialize_views(work, data, evidence / "run")
    value = c.build(
        work,
        data,
        checks(),
        coverage,
        dict(ran=[], failed=["historical"], affects_gate=False),
        evidence / "run",
        "20261207",
        c.clock_state(),
    )
    assert value["milestone"] == "2026.12.837"
    assert value["task_id"] == "exp9919-tool-admission"
    assert type(value["experiment_id"]) is int and value["experiment_id"] == 9919
    assert value["tool_admission_ready_score"] == 1
    assert value["label_access_count"] == 0 and value["item_count"] == 900
    assert value["evaluator_vault_opened"] is False
    assert value["raw_pair_count"] == 90
    assert value["target_model"]["inference_invoked"] is False
    assert value["current_work_receipts"][0]["invocation_counts"]["model_loads_completed"] == 0
    spans = value["phase_timings_s"]
    assert all(
        a["end_s"] == b["start_s"] for a, b in zip(list(spans.values()), list(spans.values())[1:])
    )
    path = evidence / "result.json"
    c.base.publish(path, value)
    assert c.replay(path)["passed"]
    for key, bad in [
        ("item_count", 899),
        ("max_abs_recompute_diff", 0.1),
        ("label_access_count", 1),
        ("rows", []),
        ("gate_policy", "old"),
        ("tool_admission_ready_score", 0),
        ("MODEL_SPECS", [{}]),
        ("experiment_id", True),
        ("health_run", dict(affects_gate=True)),
    ]:
        c.base.publish(path, dict(value, **{key: bad}))
        assert not c.replay(path)["passed"]
    c.atomic_json(path, dict(value, reproducibility_checksum="bad"))
    assert not c.replay(path)["passed"]
    c.base.publish(path, value)
    side = Path(value["online_stream_reference"]["path"])
    altered = json.loads(side.read_bytes())
    altered["blocks"].reverse()
    c.atomic_json(side, altered)
    c.base.publish(path, dict(value, online_stream_reference=c.base.ref(side)))
    assert not c.replay(path)["passed"]
    assert not c.replay(evidence / "absent.json")["passed"]
    negative = c.build(
        work, data, [], coverage, {}, evidence / "negative", "20261207", c.clock_state()
    )
    assert negative["honest_verdict"] == "complete_disqualified_v837_tool_admission"


def test_qualify(tmp_path, monkeypatch):
    """REQ-REPORT-9919-GATES: include AST consumers and fail empty coverage."""
    observed = []

    def command(name, argv, raw, timeout):
        observed.append((name, argv))
        return dict(name=name, passed=True)

    class Cov:
        def __init__(self, **kwargs):
            self.data = kwargs

        def set_option(self, key, value):
            assert key == "report:exclude_lines" and value == []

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
    """REQ-REPORT-9919-PUBLICATION: gates precede health and canonical write."""
    work = c.source(evidence)
    data = admit(work)
    monkeypatch.setattr(c, "source", lambda root: work)
    monkeypatch.setattr(c, "recompute", lambda work: data)
    monkeypatch.setattr(
        c,
        "qualify",
        lambda raw: (
            [dict(name=k, passed=True) for k in c.REQUIRED if k not in c.QA_NAMES],
            dict(percent_covered=100, excluded=0),
        ),
    )
    events = []
    monkeypatch.setattr(
        c,
        "health_run",
        lambda raw: events.append("health") or dict(ran=[], failed=["old"], affects_gate=False),
    )

    def command(name, argv, raw, timeout):
        events.append(name)
        raw.mkdir(parents=True, exist_ok=True)
        path = raw / "report.json"
        c.atomic_json(path, dict(reports=[dict(loaded=True, max_severity=0, flags=[])]))
        return dict(name=name, passed=True, timed_out=False, stdout_reference=c.base.ref(path))

    monkeypatch.setattr(c, "command", command)
    output = evidence / "canonical.json"
    args = ["--date", "20261207", "--output", str(output)]
    assert c.main(args) == 0
    assert json.loads(output.read_bytes())["tool_admission_ready_score"] == 1
    assert events[-1] == "health"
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


def test_heartbeat(monkeypatch):
    """REQ-REPORT-9919-PUBLICATION: progress remains visible while work runs."""
    seen = []

    class Stop:
        def wait(self, seconds):
            seen.append(seconds)
            return len(seen) > 1

    c.heartbeat(Stop(), c.clock_state())
    assert seen == [45, 45]


def test_selected_exposure_is_rejected(evidence, monkeypatch):
    """REQ-REPORT-9919-AUTH: excluded inventory entries cannot cover selected prose."""
    original = c.base.read

    def read(ref):
        value = original(ref)
        if Path(ref["path"]).name == "inventory.json":
            value["overlap_context_ids"] = [c.document_hash("document 0")]
        return value

    monkeypatch.setattr(c.base, "read", read)
    with pytest.raises(ValueError, match="exposure"):
        c.source(evidence)


@pytest.mark.parametrize(
    "mutation",
    [
        "gap",
        "overlap",
        "float",
        "bool",
        "short",
        "length",
        "ids",
        "trace_score",
        "unknown",
        "span_shape",
    ],
)
def test_token_trace_alignment_rejects_drift(evidence, mutation):
    """REQ-REPORT-9919-TRACE: malformed byte partitions and trace schemas fail."""
    work = c.source(evidence)
    trace = work["shards"][0]["traces"]["rows"][0]
    if mutation == "gap":
        trace["answer_byte_offsets"][1][0] = 2
    elif mutation == "overlap":
        trace["answer_byte_offsets"][1][0] = 0
    elif mutation == "float":
        trace["answer_byte_offsets"][0][0] = 0.0
    elif mutation == "bool":
        trace["answer_byte_offsets"][0][0] = False
    elif mutation == "short":
        trace["answer_byte_offsets"][-1][1] = 2
    elif mutation == "length":
        trace["answer_byte_offsets"].pop()
    elif mutation == "ids":
        trace["answer_token_ids"][0] = 3
    elif mutation == "trace_score":
        trace["nll_cond_t"][0] += 0.1
    elif mutation == "unknown":
        trace["extra"] = 1
    else:
        trace["answer_byte_offsets"][0] = [0]
    with pytest.raises(ValueError):
        c.align_traces(work, {})


def test_utf8_split_tokens_and_frozen_stream(evidence):
    """REQ-REPORT-9919-TRACE/VIEWS: token boundaries may split a UTF-8 codepoint."""
    work = c.source(evidence)
    trace = work["shards"][0]["traces"]["rows"][0]
    trace["answer_byte_offsets"] = [[0, 2], [2, 3]]
    trace["start_byte"], trace["end_byte"] = [0, 2], [2, 3]
    data = admit(work)
    first = data["traces"]["rows"][0]
    assert first["answer_byte_offsets"] == [[0, 2], [2, 3]]
    windows = first["tokenhd_palimpsest"]["span_windows"]
    assert windows[0]["start_byte"] == 0 and windows[-1]["end_byte"] == 3
    assert windows[0]["score"] == pytest.approx(
        -data["rows"][0]["features"]["concor"]["grounding_margin"]
    )
    work["public"]["rows"][0]["stream_order"] = 1
    with pytest.raises(ValueError, match="stream"):
        c.views(work, data)


def test_raw_token_trace_disagreement_rejected(evidence):
    """REQ-REPORT-9919-RAW: raw replay compares per-token scores as well as summaries."""
    work = c.source(evidence)
    work["shards"][0]["traces"]["rows"][0]["delta_M_ctx_t"][0] += 0.1
    with pytest.raises(ValueError, match="recompute"):
        c.recompute(work)


def test_temporal_reference_and_symmetry():
    """REQ-REPORT-9919-TEMPORAL: hand-computed edge windows and population z-scores."""
    vector = [1.0, 2.0, 3.0, 4.0, 10.0, 0.0]
    trace = {k: vector for k in c.TRACE_KEYS}
    got = c.temporal(trace)
    assert got["local_w5_mean_nll_cond_t"][:3] == [2.0, 2.5, 4.0]
    assert got["local_w5_max_nll_cond_t"] == [3, 4, 10, 10, 10, 10]
    assert got["causal_w5_mean_nll_cond_t"] == [1, 1.5, 2, 2.5, 4, 3.8]
    assert got["causal_w5_max_nll_cond_t"] == [1, 2, 3, 4, 10, 10]
    for key in c.TRACE_KEYS:
        np.testing.assert_allclose(
            got["within_item_z_" + key], (np.array(vector) - np.mean(vector)) / np.std(vector)
        )
        assert got["local_w5_mean_" + key] == got["local_w5_mean_nll_cond_t"]
    assert c.temporal({k: [2.0] for k in c.TRACE_KEYS})["within_item_z_nll_cond_t"] == [0.0]


def test_duplicate_swe_and_terminal_spill(evidence):
    """REQ-REPORT-9919-AUTH/RAW: reject duplicate SWE identities and final-token drift."""
    work = c.source(evidence)
    work["public"]["rows"][600]["instance_id"] = work["public"]["rows"][0]["instance_id"]
    with pytest.raises(ValueError, match="population"):
        c.recompute(work)
    work = c.source(evidence)
    work["shards"][0]["traces"]["rows"][0]["delta_D_ctx_t"][-1] += 0.1
    with pytest.raises(ValueError, match="recompute"):
        c.recompute(work)
    with pytest.raises(ValueError, match="terminal"):
        c.features(np.zeros((2, 4)), np.zeros((2, 4)), [1, 2])
    value = c.features(np.zeros((3, 4)), np.zeros((3, 4)), [1, 2])
    value["token_potentials"]["conditional"]["D_t"] = []
    with pytest.raises(ValueError, match="spill"):
        c.validate_features(value, 2)
