"""REQ-REPORT-10039: public custody, numerical diagnostics and owned qualification."""

from copy import deepcopy
import json
from pathlib import Path
import runpy
import sys

import numpy as np
import pytest

from carnot.reporting import codeagent_admission_10039 as c
from carnot.reporting.acl_admission_9986 import derive, topk, residual
from carnot.reporting.mmlupro_admission_9957 import trace_values
from carnot.reporting.acl_logits_a_9983 import features as features_a, trace as trace_a
from carnot.reporting.acl_logits_b_9984 import features as features_b
from carnot.reporting.current_work_receipt import atomic_json, canonical_hash
from carnot.reporting.halueval_admission_9788 import ref, publish
from carnot.reporting.summ_cohort_authority_9888 import document_hash


@pytest.fixture
def evidence(tmp_path, monkeypatch):
    """SCENARIO-REPORT-10039-CUSTODY: authenticated public-only tiny archives."""

    def save(name, value):
        p = tmp_path / name
        atomic_json(p, value)
        return ref(p)

    z = np.array(
        [
            [1, 2, 3, -1, 0, 4, 5, -3, 1, 2, 1, -4],
            [2, -2, 1, 3, 0, 2, 4, 5, 1, 2, -3, -4],
            [3, 1, 0, 2, 5, 1, 2, 3, -1, 0, 1, -2],
            [2, 1, 0, 3, 2, 4, 1, 2, 0, 3, -1, 1],
        ],
        dtype=np.float32,
    )
    u = z[:, ::-1].copy()
    pairs = []
    for name, array in [("c", z), ("u", u)]:
        p = tmp_path / (name + ".npy")
        np.save(p, array)
        pairs.append(ref(p))
    public = [
        dict(
            item_id=f"lettucedetect-code-agent:train2:{i}",
            context=f"context {i}",
            context_sha256=document_hash(f"context {i}"),
            source_split="train2",
            question=f"question {i}",
            source_row_id=str(i),
            selection_order=i,
            answer="aé",
            answer_start=1,
            answer_start_uncond=1,
            answer_token_count=3,
            total_tokens_cond=4,
            total_tokens_uncond=4,
            tokens_cond=[0, 1, 2, 3],
            tokens_uncond=[4, 1, 2, 3],
            static_role="TRAIN180" if i < 180 else "CAL150" if i < 330 else "TEST180",
            shard="abc"[i // 170],
        )
        for i in range(510)
    ]
    pubref = save("public.json", dict(rows=public))
    monkeypatch.setattr(c, "PUBLIC_PIN", pubref["sha256"])
    cfg = dict(pad_length=1024, generated_tokens=0, execution_mode="dual_pass", cuda_device_index=1)
    monkeypatch.setattr(c, "CONFIG_PIN", canonical_hash(cfg))
    target = dict(hf_id=c.MODEL_ID, sha256=c.MODEL_HASH, inference_invoked=False)
    authority = dict(
        experiment_id=10034,
        task_id="exp10034-codeagent-cohort-authority",
        milestone=c.MILESTONE,
        codeagent_cohort_authority_ready_score=1,
        evaluator_vault_unopened=True,
        public_roster_reference=pubref,
        roles_sealed_timestamp_ns=1,
        label_materialization_timestamp_ns=2,
        prior_exposure_overlap_count=0,
        target_model=target,
        evaluator_vault_reference=dict(path=str(tmp_path / "vault.json"), sha256="never"),
    )
    authority["shard_roster_references"] = {
        letter: save(f"shard-{letter}.json", dict(rows=public[170 * i : 170 * (i + 1)]))
        for i, letter in enumerate("abc")
    }
    authority["role_seal_reference"] = save(
        "seal.json",
        dict(
            public_roster_reference=pubref,
            roles_sealed_timestamp_ns=1,
            shard_roster_references=authority["shard_roster_references"],
        ),
    )
    artifacts = {10034: authority}
    value = features_a(z, u, [1, 2, 3])
    for i in range(3):
        roster = public[170 * i : 170 * (i + 1)]
        rows = [
            dict(
                item_id=r["item_id"],
                selection_order=r["selection_order"],
                token_ids=[1, 2, 3],
                features=deepcopy(value),
                status="completed",
            )
            for r in roster
        ]
        traces = [trace_a(r, [1, 2, 3], [[0, 1], [1, 2], [2, 3]], value) for r in roster]
        raw = [
            dict(
                item_id=r["item_id"],
                selection_order=r["selection_order"],
                conditional=pairs[0],
                unconditional=pairs[1],
            )
            for r in roster[::10]
        ]
        rt = dict(rows=rows, token_traces=traces, raw_pairs=raw, label_access_count=0, error=None)
        a = dict(
            experiment_id=10036 + i,
            task_id=f"exp{10036 + i}-codeagent-logits-" + "abc"[i],
            milestone=c.MILESTONE,
            target_model=target,
            item_count=170,
            raw_pair_count=17,
            shard_spec=dict(
                shard_id="ABC"[i],
                slice_start=170 * i,
                slice_end=170 * (i + 1),
                slice_range=f"{170 * i}:{170 * (i + 1)}",
            ),
            collection_forward_count=340,
            label_access_count=0,
            generated_tokens=0,
            measurement_error=None,
            spot_check_max_abs_logit_error=0.0,
            qualified_runtime_config_pad1024=cfg,
        )
        for key, data in [
            (
                "work_reference",
                dict(
                    roster=roster,
                    config=cfg,
                    source_references=[pubref],
                ),
            ),
            ("shard_features_reference", dict(rows=rows)),
            ("raw_pairs_manifest_reference", dict(rows=raw)),
            ("token_traces_reference", dict(rows=traces)),
            ("runtime_reference", rt),
        ]:
            a[key] = save(f"{i}-{key}.json", data)
        artifacts[10036 + i] = a
    pins = {}
    for n, a in artifacts.items():
        receipt = save(f"{n}.json", a)
        pins[n] = (Path(receipt["path"]).name, receipt["sha256"])
    monkeypatch.setattr(c, "PINS", pins)
    return tmp_path, z, u


def test_admission_and_views(evidence, tmp_path):
    """REQ-REPORT-10039-CUSTODY / RECOMPUTE / TRACES / VIEWS."""
    work = c.source(evidence[0])
    assert c.read(ref(evidence[0] / "c.npy")).dtype == np.float32
    clock = c.clock_state()
    data = c.admit(work, clock)
    assert len(data["rows"]) == data["token_trace_verified_count"] == 510
    assert len(data["recompute_rows"]) == 51
    assert data["max_abs_recompute_diff"] <= 1e-12
    schema = data["full"]["feature_names"]
    for row in data["rows"]:
        assert set(schema) == set(row["features"])
        assert all(len(row["features"][k]) == len(names) for k, names in schema.items())
        assert row["features"]["cgm_semantic_energy"] == row["features"]["symmetric_cgm_energy"]
        assert (
            row["features"]["cgm_prob_control"]
            == row["features"]["symmetric_cgm_probability_control"]
        )
    assert [len(x["rows"]) for x in data["static"]["splits"].values()] == [180, 150, 180]
    assert all(len(b["rows"]) == 30 for b in data["online"]["blocks"])
    c.serialize_views(work, data, tmp_path / "views", clock)
    assert all(
        c.read(r)["target_model"] == work["target_model"] for r in data["view_references"].values()
    )
    assert len(data["online"]["blocks"]) == 6
    assert {r["selection_order"] for b in data["online"]["blocks"] for r in b["rows"]} == set(
        range(180)
    )
    assert all(
        b["stratum_counts"] == {"short": 10, "medium": 10, "long": 10}
        for b in data["online"]["blocks"]
    )
    assert c.MILESTONE == "2026.12.846"
    assert c.TASK == "exp10039-codeagent-admission"
    assert c.EXPERIMENT == 10039


@pytest.mark.parametrize(
    "severity, flags, expected",
    [
        (-1, [], True),
        (0, [{"severity": "info"}], True),
        (1, [{"severity": "warning"}], False),
        (2, [{"severity": "critical"}], False),
    ],
)
def test_verifier(severity, flags, expected):
    """SCENARIO-REPORT-10039-GATES: unified four-branch predicate."""
    report = dict(
        loaded=True,
        max_severity=severity,
        flags=flags,
        warning_count=int(severity == 1),
        critical_count=int(severity == 2),
    )
    assert c.verifier_check(report, False, int(severity >= 0)) is expected
    for field, value in [("loaded", False), ("warning_count", 1), ("critical_count", 1)]:
        assert not c.verifier_check(dict(report, **{field: value}), False, 0)
    for field in ["warning_count", "critical_count"]:
        missing = dict(report)
        del missing[field]
        assert not c.verifier_check(missing, False, 0)
    assert not c.verifier_check(report, True, 0)
    assert not c.verifier_check(report, False, 2)


def test_tampering(evidence):
    """SCENARIO-REPORT-10039-CUSTODY: reject rehashed data and trace mutations."""
    work = c.source(evidence[0])
    for mutate in [
        lambda w: w["public"][1].update(item_id=w["public"][0]["item_id"]),
        lambda w: w["shards"][0]["traces"]["rows"][0]["answer_byte_offsets"][1].__setitem__(0, 0),
        lambda w: w["shards"][0]["features"]["rows"][0]["features"]["energy_donor"].__setitem__(
            0, 99
        ),
        lambda w: w["shards"][0]["raw"]["rows"][0]["conditional"].update(sha256="wrong"),
        lambda w: w["shards"][0]["traces"]["rows"][0]["gray_box_stability"]["conditional"][
            "topk_logits_t"
        ][0].__setitem__(-1, 99),
    ]:
        changed = deepcopy(work)
        mutate(changed)
        with pytest.raises(ValueError):
            c.admit(changed, c.clock_state())
    with pytest.raises(ValueError):
        c.read(dict(path=str(evidence[0] / "vault.json"), sha256="never"))
    with pytest.raises(ValueError):
        c.read(dict(path=str(evidence[0] / "public.json"), sha256="wrong"))


def test_diagnostics(evidence):
    """REQ-REPORT-10039-FEATURES: exact matched pooling and causal prefix math."""
    value = features_b(evidence[1], evidence[2], [1, 2, 3])
    trace = trace_values(value)
    matrices, diagnostic = derive(trace, topk(value), [1, 2, 3])
    assert len(matrices["energy"]) == len(matrices["probability_control"])
    for vector in matrices.values():
        assert np.isfinite(vector).all()
    expected = np.cumsum(trace["delta_E_tok_ctx_t"])
    assert diagnostic["prefix_energy_sum_t"] == expected.tolist()
    assert residual(np.array([2.0, 5.0, 8.0])).tolist() == [2.0, 3.0, 4.5]
    assert matrices["energy"][0] == pytest.approx(-np.mean(trace["delta_E_tok_ctx_t"]))
    assert matrices["probability_control"][0] == pytest.approx(
        np.mean(np.asarray(trace["nll_uncond_t"]) - trace["nll_cond_t"])
    )
    assert diagnostic["cgm"]["available_position_count"] > 0
    bad = dict(trace, nll_cond_t=[float("nan")] * 3)
    with pytest.raises(ValueError):
        derive(bad, topk(value), [1, 2, 3])


def qualified():
    return [dict(name=n, passed=True) for n in c.REQUIRED], dict(percent_covered=100.0, excluded=0)


def test_publication_replay(evidence, tmp_path, monkeypatch):
    """SCENARIO-REPORT-10039-REPLAY: real private views and rehashed tampering."""
    work = c.source(evidence[0])
    clock = c.clock_state()
    data = c.admit(work, clock)
    c.serialize_views(work, data, tmp_path / "views", clock)
    checks, coverage = qualified()
    health = dict(affects_gate=False, failed=["historical"], timeouts=["historical"])
    value = c.build(work, data, checks, coverage, health, tmp_path, "20261210", clock)
    assert type(value["experiment_id"]) is int and value["experiment_id"] == 10039
    assert type(value["random_seed"]) is int and value["random_seed"] == 10039
    assert value["task_id"] == "exp10039-codeagent-admission"
    assert value["milestone"] == "2026.12.846"
    assert value["codeagent_admission_ready_score"] == 1
    assert value["gate_policy"] == "current_milestone_only_v1"
    assert value["inference_substrate_class"] == "no_model_load"
    assert value["label_access_count"] == 0
    assert value["evaluator_vault_opened"] is False
    assert value["raw_pair_recompute_count"] == 51
    assert value["item_count"] == value["token_trace_count"] == 510
    assert value["cold_recompute_max_abs_diff"] <= 1e-12
    assert set(c.VIEW_FIELDS.values()) <= set(value)
    assert value["MODEL_SPECS"] == [] and value["verifier_is_oracle"] is False
    p = tmp_path / "candidate.json"
    publish(p, value)
    sealed = json.loads(p.read_bytes())
    checksum = sealed.pop("reproducibility_checksum")
    assert checksum.startswith("sha256:") and len(checksum) == 71
    assert checksum == canonical_hash(sealed)
    assert c.replay(p)["passed"]
    value["item_count"] = 509
    publish(p, value)
    assert not c.replay(p)["passed"]
    value["item_count"] = 510
    receipt = value["split_views_reference"]
    sidecar = c.read(receipt)
    sidecar["splits"]["TEST180"]["rows"][0]["features"]["energy"][0] += 1
    atomic_json(Path(receipt["path"]), sidecar)
    value["split_views_reference"] = ref(Path(receipt["path"]))
    publish(p, value)
    assert not c.replay(p)["passed"]
    assert c.ready(data, checks[:-1], coverage) == 0
    assert c.ready(data, checks, dict(coverage, percent_covered=99.9)) == 0
    checks[0]["passed"] = False
    assert c.ready(data, checks, coverage) == 0
    c.mark(clock, "compute")
    with pytest.raises(ValueError):
        c.mark(clock, next(iter(clock["phases"])))


def test_qualification(tmp_path, monkeypatch):
    """REQ-REPORT-10039-GATES: every command, importer and coverage statement."""
    calls = []
    monkeypatch.setattr(c, "code_importers", lambda *a: ["tests/python/existing.py"])
    monkeypatch.setattr(
        c,
        "command",
        lambda name, argv, raw, timeout: calls.append((name, argv)) or dict(name=name, passed=True),
    )

    class FakeCoverage:
        def __init__(self, **kwargs):
            pass

        def set_option(self, *args):
            pass

        def load(self):
            pass

        def analysis2(self, path):
            return path, [1, 2], [], [], ""

    monkeypatch.setattr(c, "Coverage", FakeCoverage)
    checks, cov = c.qualify(tmp_path, c.clock_state())
    assert cov["percent_covered"] == 100.0
    assert {x["name"] for x in checks} == set(c.REQUIRED) - set(c.QA_NAMES)
    assert "tests/python/existing.py" in calls[0][1]
    assert "--strict" in next(argv for name, argv in calls if name == "mypy")


def test_qa_and_health(tmp_path, monkeypatch):
    """REQ-REPORT-10039-GATES: real report loading, failures and health isolation."""
    out = tmp_path / "out.json"
    atomic_json(
        out,
        dict(reports=[dict(loaded=True, max_severity=-1, flags=[])]),
    )
    err = tmp_path / "err.log"
    err.write_text("")
    result = dict(
        argv=["fixture"],
        passed=True,
        timed_out=False,
        exit_code=0,
        wall_time_s=1.0,
        stdout_reference=ref(out),
        stderr_reference=ref(err),
    )
    monkeypatch.setattr(c, "command", lambda name, *a: dict(result, name=name))
    checks = c.qa(tmp_path / "candidate.json", tmp_path, c.clock_state())
    assert all(r["passed"] for r in checks)
    out.write_text("FAILED example\nERROR other\nE detail\n")
    result.update(passed=False, timed_out=True)
    assert not c.qa(tmp_path / "candidate.json", tmp_path)[1]["passed"]
    health = c.health_run(tmp_path)
    assert health["affects_gate"] is False
    assert health["timeouts"] == ["historical_e2e", "repository_health"]
    assert len(health["failure_details"]) == 6
    result.update(passed=True, timed_out=False)
    assert len(c.health_run(tmp_path)["passed"]) == 2


def test_main_and_entrypoint(evidence, tmp_path, monkeypatch, capsys):
    """REQ-REPORT-10039-PUBLICATION: run orchestration and actual script entry."""
    monkeypatch.setattr(c, "ROOT", evidence[0])
    monkeypatch.setattr(c, "qualify", lambda raw, clock: (qualified()[0][:-3], qualified()[1]))
    monkeypatch.setattr(c, "qa", lambda *a: [dict(name=n, passed=True) for n in c.QA_NAMES])
    monkeypatch.setattr(c, "health_run", lambda raw: dict(affects_gate=False, failed=[]))
    monkeypatch.setattr(c, "code_references", lambda: [])
    out = tmp_path / "output.json"
    assert c.main(["--output", str(out), "--raw", str(tmp_path / "run")]) == 0
    assert c.main(["--verify", str(out)]) == 0
    value = json.loads(out.read_bytes())
    value["experiment_id"] = 1
    publish(out, value)
    assert c.main(["--verify", str(out)]) == 1
    monkeypatch.setattr(c, "main", lambda *a, **kw: 0)
    monkeypatch.setattr(sys, "argv", [c.CLI])
    with pytest.raises(SystemExit) as exc:
        runpy.run_path(str(Path(__file__).resolve().parents[2] / c.CLI), run_name="__main__")
    assert exc.value.code == 0

    class Stop:
        n = 0

        def wait(self, seconds):
            self.n += 1
            return self.n > 1

    c.heartbeat(Stop(), c.clock_state())
    assert "heartbeat" in capsys.readouterr().out


def test_extra_diagnostics(evidence):
    """REQ-REPORT-10039-FEATURES: TRAIN-only PACE and named paper diagnostics."""
    work = c.source(evidence[0])
    data = c.admit(work, c.clock_state())
    row = data["rows"][0]
    assert len(row["input_covariates"]) == 5
    assert np.isfinite(row["pace_relative_mahalanobis"])
    assert data["config_shift_feature_summary"]["reference_role"] == "TRAIN180"
    assert set(data["shars_prefix_drift_summary"]) == {"TRAIN180", "CAL150", "TEST180"}
    diagnostic = data["traces"]["rows"][0]["diagnostics"]
    assert diagnostic["yamada_arase_predictability_t"] == pytest.approx(
        np.exp(-np.asarray(data["traces"]["rows"][0]["nll_cond_t"]))
    )
    assert "symmetric_cgm_energy" in row["features"]
    before = row["pace_relative_mahalanobis"]
    work["public"][509]["question"] = "q" * 10000
    data["traces"]["rows"][0]["top5"]["unconditional"]["token_ids"] = [
        [100, 101, 102, 103, 104] for _ in range(3)
    ]
    c.enrich(data["rows"], data["traces"]["rows"], work["public"])
    assert row["pace_relative_mahalanobis"] == before
    assert row["features"]["symmetric_cgm_energy"] == [0.0] * 6


def test_symmetric_cgm():
    """REQ-REPORT-10039-FEATURES: swapping passes negates a canonical shared-rival margin."""
    signals = dict(
        nll_cond_t=[1.0], nll_uncond_t=[2.0], free_energy_cond_t=[-4.0], free_energy_uncond_t=[-3.0]
    )
    candidates = dict(
        conditional=dict(
            token_ids=[[8, 3, 1]], logits=[[6.0, 4.0, 2.0]], probabilities=[[0.5, 0.3, 0.1]]
        ),
        unconditional=dict(
            token_ids=[[3, 8, 1]], logits=[[5.0, 3.0, 1.0]], probabilities=[[0.4, 0.2, 0.05]]
        ),
    )
    a = c.symmetric_cgm(signals, candidates, [1])
    swapped = dict(
        nll_cond_t=signals["nll_uncond_t"],
        nll_uncond_t=signals["nll_cond_t"],
        free_energy_cond_t=signals["free_energy_uncond_t"],
        free_energy_uncond_t=signals["free_energy_cond_t"],
    )
    b = c.symmetric_cgm(
        swapped,
        dict(conditional=candidates["unconditional"], unconditional=candidates["conditional"]),
        [1],
    )
    assert a["rival_token_ids"] == b["rival_token_ids"] == [3]
    assert a["energy_margin_t"] == [-v for v in b["energy_margin_t"]]
    assert a["probability_control_t"] == [-v for v in b["probability_control_t"]]
    assert a["energy_margin_t"] == [3.0]
    candidates["unconditional"]["token_ids"] = [[11, 12, 13]]
    absent = c.symmetric_cgm(signals, candidates, [1])
    assert absent["available_mask"] == [False]
    assert absent["energy_margin_t"] == [0.0]


def test_raw_recompute_controls(evidence):
    """SCENARIO-REPORT-10039-RECOMPUTE: raw entropy, shape and numeric tampering fail."""
    work = c.source(evidence[0])
    pair = work["shards"][0]["raw"]["rows"][0]
    value = work["shards"][0]["features"]["rows"][0]["features"]
    for key in ["entropy_t", "E_tok_t"]:
        changed = deepcopy(value)
        changed["token_potentials"]["conditional"][key][0] += 1
        with pytest.raises(ValueError):
            c.raw_check(pair, changed, [1, 2, 3])
    p = evidence[0] / "bad.npy"
    np.save(p, np.ones((4, 12), dtype=np.float64))
    with pytest.raises(ValueError):
        c.raw_check(dict(pair, conditional=ref(p)), value, [1, 2, 3])
    link = evidence[0] / "safe.json"
    link.symlink_to(evidence[0] / "vault.json")
    with pytest.raises(ValueError):
        c.read(dict(path=str(link), sha256="never"))
