"""REQ-REPORT-9932: custody, cold reduction, symmetric pooling and publication."""

from copy import deepcopy
import json
from pathlib import Path
import runpy
import sys
import threading

import numpy as np
import pytest

from carnot.reporting import nlifever_admission_9932 as c
from carnot.reporting.nlifever_logits_a_9929 import features as archived_features


@pytest.fixture
def evidence(tmp_path, monkeypatch):
    """Build all 900 identities with tiny real NPY pairs and a forbidden vault."""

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
            item_id=f"nli_fever:{'train' if i < 600 else 'dev'}:{i}",
            cid=i,
            selection_order=i,
            shard="ABC"[i // 300],
            static_role="TRAIN360" if i < 360 else "CAL240" if i < 600 else "TEST300",
            source_split="train" if i < 600 else "dev",
            source_row_id=str(i),
            claim="aé",
            evidence=f"document {i}",
            claim_sha256=c.document_hash("aé"),
            evidence_sha256=c.document_hash(f"document {i}"),
            evidence_length_tertile=["short", "medium", "long"][i % 3],
            stream_order=i if i < 360 else None,
            stream_block=i // 30 if i < 360 else None,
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
    config = dict(
        pad_length=512,
        cuda_device_index=1,
        rung_id=c.base.RUNG,
        execution_mode="single_pass",
        reset_method="memory_clear",
        generated_tokens=0,
        env_vars=c.ENV,
        llama_kwargs=dict(flash_attn=True, n_batch=512, n_ubatch=512),
    )
    authority = dict(
        experiment_id=9927,
        task_id="exp9927-nlifever-cohort-authority",
        milestone=c.MILESTONE,
        target_model=dict(hf_id=c.MODEL_ID, sha256=c.MODEL_HASH, inference_invoked=False),
        exposure_overlap_count=0,
        roles_sealed_timestamp_ns=1,
        label_materialization_timestamp_ns=2,
        public_roster_contains_no_labels=True,
        public_roster_reference=save("public_roster.json", dict(rows=roster)),
        protocol_reference=save(
            "protocol.json", dict(templates=c.TEMPLATES, temporal_arms=list(c.ADDITIONS))
        ),
        evaluator_labels_reference=dict(
            path=str(tmp_path / "evaluator_labels.json"), sha256="never"
        ),
    )
    for i, letter in enumerate("ABC"):
        authority[f"shard_{letter}_reference"] = save(
            f"roster-{letter}.json", dict(rows=roster[300 * i : 300 * (i + 1)])
        )
    authority["role_seal_reference"] = save(
        "seal.json",
        dict(
            roles_sealed_timestamp_ns=1,
            **{
                k: v
                for k, v in authority.items()
                if k
                in [
                    "public_roster_reference",
                    "protocol_reference",
                    *[f"shard_{s}_reference" for s in "ABC"],
                ]
            },
        ),
    )
    authority["inventory_reference"] = save("inventory.json", dict(overlap_item_ids=[]))
    values = archived_features(z, u, [1, 2])
    artifacts = {9927: authority}
    for i, letter in enumerate("ABC"):
        selected = roster[300 * i : 300 * (i + 1)]
        work = dict(config=config, roster=selected)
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
                claim_token_ids=[1, 2],
                answer_byte_offsets=[[0, 1], [1, 3]],
                claim_byte_offsets=[[0, 1], [1, 3]],
                start_byte=[0, 1],
                end_byte=[1, 3],
                trace_dtype="float64",
                spill_alignment=c.reference.SPILL_ALIGNMENT,
                **c.trace_values(values),
            )
            for r in rows
        ]
        artifacts[9929 + i] = dict(
            experiment_id=9929 + i,
            task_id=f"exp{9929 + i}-nlifever-logits-{letter.lower()}",
            milestone=c.MILESTONE,
            target_model=dict(hf_id=c.MODEL_ID, sha256=c.MODEL_HASH),
            label_access_count=0,
            generated_tokens=0,
            item_count=300,
            raw_pair_count=30,
            measurement_error=None,
            qualified_runtime_config_pad512=config,
            spot_check_max_abs_logit_error=0.0,
            work_reference=save(f"work-{letter}.json", work),
            shard_features_reference=save(
                f"features-{letter}.json", dict(feature_names=c.FEATURE_NAMES, rows=rows)
            ),
            raw_pairs_manifest_reference=save(f"raw-{letter}.json", dict(rows=pairs)),
            token_traces_reference=save(
                f"traces-{letter}.json", dict(offset_basis=c.OFFSET_BASIS, rows=traces)
            ),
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
    pins = {}
    for number, value in artifacts.items():
        receipt = save(f"artifact-{number}.json", value)
        pins[number] = (receipt["path"], receipt["sha256"])
    monkeypatch.setattr(c, "PINS", pins)
    return c.source(tmp_path), z, u


def test_cold_features_and_temporal(evidence):
    """REQ-REPORT-9932-RECOMPUTE: full terminal spill and signed matched additions."""
    work, z, u = evidence
    assert (
        c.reference.difference(c.features(z, u, [1, 2]), archived_features(z, u, [1, 2])) <= 1e-12
    )
    data = c.admit(work)
    assert len(data["rows"]) == 900 and len(data["recompute_rows"]) == 90
    assert data["max_abs_recompute_diff"] <= 1e-12
    assert data["max_abs_token_recompute_diff"] <= 1e-12
    trace = dict(
        delta_E_tok_ctx_t=[1.0, 2.0, 3.0, 10.0],
        delta_D_ctx_t=[-2.0, -1.0, 0.0, 1.0],
        delta_M_ctx_t=[0.0] * 4,
        nll_cond_t=[1.0, 2.0, 3.0, 10.0],
        nll_uncond_t=[2.0] * 4,
        entropy_cond_t=[5.0] * 4,
        entropy_uncond_t=[2.0] * 4,
    )
    heads = c.temporal(trace)
    energy = heads["temporal_bipartite_energy"]
    prob = heads["temporal_bipartite_prob_control"]
    assert len(energy) == len(prob) == 7
    assert energy[:2] == pytest.approx([5.0, 3.5])
    assert energy[2:5] == [1.0, -0.5, -3.0]
    assert energy[0:2] == prob[0:2] and energy[5:] == prob[5:]
    assert c.temporal({k: [v[0]] for k, v in trace.items()})["temporal_bipartite_energy"][-1] == 0


def test_authority_text_hash():
    """REQ-REPORT-9932-CUSTODY: match Exp9927 normalized canonical JSON hashes."""
    assert c.document_hash("Bill Gates was the largest individual shareholder of Microsoft.") == (
        "sha256:8cec440bab4b96d6c32b001a1a0a1b028879c253e79c2ee3350c8327d080f650"
    )
    assert c.document_hash("Ａ  É") == c.document_hash("a é")


def test_labels_and_hashes_are_rejected(tmp_path, tmp_path_factory):
    """REQ-REPORT-9932-CUSTODY: reject vault access before the first byte is read."""
    with pytest.raises(ValueError, match="label_file_access_forbidden"):
        c.base.read(dict(path=str(tmp_path / "evaluator_labels.json"), sha256="unknown"))
    path = tmp_path / "clean.json"
    path.symlink_to(tmp_path / "evaluator_labels.json")
    with pytest.raises(ValueError, match="label_file_access_forbidden"):
        c.base.read(dict(path=str(path), sha256="unknown"))
    path.unlink()
    path = tmp_path_factory.mktemp("custody") / "clean.json"
    path.write_text("{}")
    with pytest.raises(ValueError, match="hash_drift"):
        c.base.read(dict(path=str(path), sha256="wrong"))


@pytest.mark.parametrize(
    "mutation", ["cid", "tokens", "trace", "bytes", "raw", "feature", "stream", "nan"]
)
def test_admission_tampering(evidence, mutation):
    """SCENARIO-REPORT-9932-CUSTODY: every sealed field is checked again."""
    work, _, _ = evidence
    w = deepcopy(work)
    if mutation == "cid":
        w["public"]["rows"][300]["cid"] = w["public"]["rows"][0]["cid"]
    elif mutation == "tokens":
        w["shards"][0]["features"]["rows"][0]["token_ids"][0] = 0
    elif mutation == "trace":
        w["shards"][0]["traces"]["rows"][0]["entropy_uncond_t"][0] += 1
    elif mutation == "bytes":
        w["shards"][0]["traces"]["rows"][0]["claim_byte_offsets"][0][0] = 1
    elif mutation == "raw":
        w["shards"][0]["raw"]["rows"].pop()
    elif mutation == "feature":
        w["shards"][0]["features"]["rows"][0]["features"]["energy_donor"][0] += 1
    elif mutation == "stream":
        w["public"]["rows"][0]["stream_order"] = 2
    else:
        w["shards"][0]["traces"]["rows"][0]["nll_cond_t"][0] = float("nan")
    with pytest.raises(ValueError):
        c.admit(w)


def qualified(data):
    return [dict(name=n, passed=True) for n in c.REQUIRED], dict(percent_covered=100.0, excluded=0)


def test_identity_views_replay_and_gates(evidence, tmp_path, monkeypatch):
    """REQ-REPORT-9932-PUBLICATION: exact identity is asserted before any publish."""
    work, _, _ = evidence
    data = c.admit(work)
    clock = c.clock_state()
    c.mark(clock, "z_first")
    c.mark(clock, "a_second")
    c.serialize_views(work, data, tmp_path, clock)
    checks, cov = qualified(data)
    health = dict(
        ran=[], passed=[], failed=["historical"], timeouts=[], wall_time_s=0.0, affects_gate=False
    )
    artifact = c.build(work, data, checks, cov, health, tmp_path, "20261207", clock)
    assert type(artifact["experiment_id"]) is int and artifact["experiment_id"] == 9932
    assert artifact["task_id"] == "exp9932-nlifever-admission"
    assert artifact["milestone"] == "2026.12.838"
    assert artifact["nlifever_admission_ready_score"] == 1
    assert c.ready(data, checks[:-1], cov) == 0
    assert c.ready(data, checks, dict(percent_covered=99.0, excluded=0)) == 0
    assert c.ready(data, [dict(name=n, passed=False) for n in c.REQUIRED], cov) == 0
    assert c.ready(data, checks + checks[:1], cov) == 0
    assert [len(v) for v in data["admitted_features"]["splits"].values()] == [360, 240, 300]
    assert [len(v["rows"]) for v in data["stream_view"]["blocks"]] == [30] * 12
    candidate = tmp_path / "candidate.json"
    c.base.publish(candidate, artifact)
    assert c.replay(candidate)["passed"]
    artifact["admitted_item_count"] = 899
    c.base.publish(candidate, artifact)
    assert not c.replay(candidate)["passed"]
    c.atomic_json(candidate, {})
    assert not c.replay(candidate)["passed"]
    assert (
        c.build(work, data, checks[:-1], cov, health, tmp_path, "20261207", clock)["verdict_class"]
        == "disqualified"
    )


def test_source_tamper(evidence, tmp_path, monkeypatch):
    """REQ-REPORT-9932-CUSTODY: valid new hashes cannot override pinned identities."""
    path, _ = c.PINS[9929]
    value = json.loads(Path(path).read_text())
    value["experiment_id"] = 9929.0
    c.atomic_json(Path(path), value)
    monkeypatch.setitem(c.PINS, 9929, (path, c.base.ref(Path(path))["sha256"]))
    with pytest.raises(ValueError, match="identity"):
        c.source(tmp_path)


def test_qualification_and_importers(tmp_path, monkeypatch):
    """REQ-REPORT-9932-GATES: run owned checks and every AST-discovered consumer."""
    calls = []

    def command(name, argv, raw, timeout):
        calls.append((name, argv))
        return dict(name=name, passed=True)

    class Coverage:
        def __init__(self, **kwargs):
            pass

        def set_option(self, *args):
            pass

        def load(self):
            pass

        def analysis2(self, path):
            return path, [1, 2], [], [], ""

    monkeypatch.setattr(c, "command", command)
    monkeypatch.setattr(c, "Coverage", Coverage)
    monkeypatch.setattr(c, "code_importers", lambda *args: ["tests/python/test_consumer.py"])
    checks, cov = c.qualify(tmp_path)
    assert cov["percent_covered"] == 100.0 and cov["excluded"] == 0
    assert all(r["passed"] for r in checks)
    assert "tests/python/test_consumer.py" in calls[0][1]


def test_runner_and_cli(evidence, tmp_path, monkeypatch, capsys):
    """REQ-REPORT-9932-GATES: publication follows checks, then bounded health."""
    work, _, _ = evidence
    data = c.admit(work)
    checks, cov = qualified(data)
    monkeypatch.setattr(c, "source", lambda root: work)
    monkeypatch.setattr(c, "admit", lambda work: data)
    monkeypatch.setattr(c, "qualify", lambda raw: (checks[:7], cov))
    events = []

    def command(name, argv, raw, timeout):
        events.append(name)
        out = tmp_path / (name + ".json")
        c.atomic_json(out, dict(reports=[dict(loaded=True, max_severity=-1, flags=[])]))
        return dict(name=name, passed=True, timed_out=False, stdout_reference=c.base.ref(out))

    def health(raw):
        assert events[-3:] == c.QA_NAMES
        events.append("health")
        return dict(ran=[], passed=[], failed=[], timeouts=[], wall_time_s=0.0, affects_gate=False)

    monkeypatch.setattr(c, "command", command)
    monkeypatch.setattr(c, "health_run", health)
    output = tmp_path / "out.json"
    assert c.main(["--date", "20261207", "--output", str(output)]) == 0
    assert json.loads(output.read_text())["health_run"]["affects_gate"] is False
    assert events[-1] == "health"
    monkeypatch.setattr(c, "replay", lambda path: dict(passed=True))
    assert c.main(["--verify", str(output)]) == 0
    with pytest.raises(SystemExit):
        c.main(["--date", "wrong"])
    monkeypatch.setattr(c, "main", lambda: 0)
    with pytest.raises(SystemExit) as exit_info:
        runpy.run_path(str(c.ROOT / c.CLI), run_name="__main__")
    assert exit_info.value.code == 0
    runpy.run_path(str(c.ROOT / c.CLI), run_name="imported")


def test_heartbeat(capsys):
    """REQ-REPORT-9932-PUBLICATION: long reductions retain visible progress."""

    class Stop:
        count = 0

        def wait(self, seconds):
            self.count += 1
            return self.count > 1

    c.heartbeat(Stop(), c.clock_state())
    assert "heartbeat" in capsys.readouterr().out
