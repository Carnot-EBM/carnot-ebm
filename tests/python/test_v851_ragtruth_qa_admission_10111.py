"""REQ-V851-ADMIT-3: public custody, numerical diagnostics and owned qualification."""

from copy import deepcopy
import json
from pathlib import Path
import runpy
import sys
import ast
import importlib
import os
import subprocess

import numpy as np
import pytest

from carnot.reporting import ragtruth_qa_admission_10111 as c
from carnot.reporting.acl_admission_9986 import derive, topk, residual, pool
from carnot.reporting.mmlupro_admission_9957 import trace_values
from carnot.reporting.ragtruth_qa_logits_a_10108 import features as features_a
from carnot.reporting.ragtruth_qa_logits_a_10108 import trace as trace_a
from carnot.reporting.ragtruth_qa_cohort_authority_10104 import lexical_coverage
from carnot.reporting.acl_logits_b_9984 import features as features_b
from carnot.reporting.current_work_receipt import atomic_json, canonical_hash
from carnot.reporting.halueval_admission_9788 import ref, publish
from carnot.reporting.summ_cohort_authority_9888 import document_hash


@pytest.fixture
def evidence(tmp_path, monkeypatch):
    """SCENARIO-V851-ADMIT-1: authenticated public-only tiny archives."""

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
            item_id=f"ragtruth:{i}",
            source_id=str(i),
            context_sha256=document_hash(f"context {i}"),
            context=f"context {i}",
            prompt=f"context {i}",
            question="context",
            passages=f"context {i}",
            lexical_retrieval_coverage=lexical_coverage("context", f"context {i}", "aé"),
            source_model="fixture",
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
            static_role="TRAIN240" if i < 240 else "CAL180" if i < 420 else "TEST180",
            shard="abc"[i // 200],
            source_split="train",
        )
        for i in range(600)
    ]
    pubref = save("public.json", dict(rows=public))
    monkeypatch.setattr(c, "PUBLIC_PIN", pubref["sha256"])
    cfg = dict(
        pad_length=1024,
        generated_tokens=0,
        execution_mode="dual_pass",
        cuda_device_index=1,
        reset_method="memory_clear",
        llama_kwargs=dict(n_batch=512, n_ubatch=512),
        env_vars=dict(CUDA_VISIBLE_DEVICES="1"),
    )
    monkeypatch.setattr(c, "CONFIG_PIN", canonical_hash(cfg))
    target = dict(hf_id=c.MODEL_ID, sha256=c.MODEL_HASH, inference_invoked=False)
    authority = dict(
        experiment_id=10104,
        task_id="exp10104-ragtruth-qa-cohort-authority",
        milestone=c.MILESTONE,
        ragtruth_qa_cohort_authority_ready_score=1,
        evaluator_vault_unopened=True,
        public_roster_reference=pubref,
        roles_sealed_timestamp_ns=1,
        label_materialization_timestamp_ns=2,
        prior_exposure_overlap_count=0,
        target_model=target,
        evaluator_vault_reference=dict(path=str(tmp_path / "vault.json"), sha256="never"),
    )
    authority["shard_roster_references"] = {
        letter: save(f"shard-{letter}.json", dict(rows=public[200 * i : 200 * (i + 1)]))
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
    artifacts = {10104: authority}
    value = features_a(z, u, [1, 2, 3])
    for i in range(3):
        roster = public[200 * i : 200 * (i + 1)]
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
        rt = dict(
            rows=rows,
            token_traces=traces,
            raw_pairs=raw,
            label_access_count=0,
            evaluator_vault_opened=False,
            error=None,
        )
        a = dict(
            experiment_id=10108 + i,
            task_id=f"exp{10108 + i}-ragtruth-qa-logits-" + "abc"[i],
            milestone=c.MILESTONE,
            target_model=target,
            raw_pair_count=20,
            shard_spec=dict(
                slice_start=200 * i,
                slice_end=200 * (i + 1),
                item_count=200,
                collection_forwards=400,
                planned_forwards=402,
                spot_check_forwards=2,
                raw_pair_count=20,
            ),
            total_live_forwards=402,
            checkpoint_resume_max_abs_diff=0.0,
            blocker=None,
            label_access_count=0,
            generated_tokens=0,
            measurement_error=None,
            spot_check_max_abs_logit_error=0.0,
        )
        for key, data in [
            (
                "work_reference",
                dict(
                    roster=roster,
                    config=cfg,
                    label_access_count=0,
                    source_references=[pubref, authority["shard_roster_references"]["abc"[i]]],
                ),
            ),
            ("shard_output_reference", dict(rows=rows)),
            ("raw_npy_manifest_reference", dict(rows=raw)),
            ("token_trace_reference", dict(rows=traces)),
            ("runtime_reference", rt),
        ]:
            a[key] = save(f"{i}-{key}.json", data)
        artifacts[10108 + i] = a
    pins = {}
    for n, a in artifacts.items():
        receipt = save(f"{n}.json", a)
        pins[n] = (Path(receipt["path"]).name, receipt["sha256"])
    monkeypatch.setattr(c, "PINS", pins)
    return tmp_path, z, u


def test_admission_and_views(evidence, tmp_path):
    """REQ-V851-ADMIT-1 / RECOMPUTE / TRACES / VIEWS."""
    work = c.source(evidence[0])
    assert c.read(ref(evidence[0] / "c.npy")).dtype == np.float32
    clock = c.clock_state()
    data = c.admit(work, clock)
    assert len(data["rows"]) == data["token_trace_verified_count"] == 600
    assert len(data["recompute_rows"]) == 60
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
    assert [len(x["rows"]) for x in data["static"]["splits"].values()] == [240, 180, 180]
    assert all(len(b["rows"]) == 30 for b in data["online"]["blocks"])
    c.serialize_views(work, data, tmp_path / "views", clock)
    assert all(
        c.read(r)["target_model"] == work["target_model"] for r in data["view_references"].values()
    )
    online = [r for b in data["online"]["blocks"] for r in b["rows"]]
    assert len({r["item_id"] for r in online}) == 240
    assert len(data["online"]["blocks"]) == 8
    assert all(
        b["stratum_counts"] == dict(short=10, medium=10, long=10) for b in data["online"]["blocks"]
    )
    assert data["rank_gap_feature_summary"]["item_count"] == 600
    assert data["retrieval_coverage_feature_summary"]["item_count"] == 600
    assert c.MILESTONE == "2026.12.851"
    assert c.TASK == "exp10111-ragtruth-qa-admission"
    assert c.EXPERIMENT == 10111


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
    """SCENARIO-V851-ADMIT-5: unified four-branch predicate."""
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
    """SCENARIO-V851-ADMIT-1: reject rehashed data and trace mutations."""
    work = c.source(evidence[0])
    for mutate in [
        lambda w: w["public"][1].update(item_id=w["public"][0]["item_id"]),
        lambda w: w["shards"][0]["traces"]["rows"][0]["answer_byte_offsets"][1].__setitem__(0, 0),
        lambda w: w["shards"][0]["features"]["rows"][0]["features"]["energy_donor"].__setitem__(
            0, 99
        ),
        lambda w: w["shards"][0]["raw"]["rows"][0]["conditional"].update(sha256="wrong"),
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
    """REQ-V851-ADMIT-3: exact matched pooling and causal prefix math."""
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
    """SCENARIO-V851-ADMIT-6: real private views and rehashed tampering."""
    work = c.source(evidence[0])
    clock = c.clock_state()
    data = c.admit(work, clock)
    c.serialize_views(work, data, tmp_path / "views", clock)
    checks, coverage = qualified()
    health = dict(affects_gate=False, failed=["historical"], timeouts=["historical"])
    value = c.build(work, data, checks, coverage, health, tmp_path, "20261211", clock)
    assert type(value["experiment_id"]) is int and value["experiment_id"] == 10111
    assert type(value["random_seed"]) is int and value["random_seed"] == 10111
    assert value["task_id"] == "exp10111-ragtruth-qa-admission"
    assert value["milestone"] == "2026.12.851"
    assert value["ragtruth_qa_admission_ready_score"] == 1
    assert value["gate_policy"] == "current_milestone_only_v1"
    assert value["inference_substrate_class"] == "no_model_load"
    assert value["label_access_count"] == 0
    assert value["evaluator_vault_opened"] is False
    assert value["verified_raw_pair_count"] == 60
    p = tmp_path / "candidate.json"
    publish(p, value)
    sealed = json.loads(p.read_bytes())
    checksum = sealed.pop("reproducibility_checksum")
    assert checksum.startswith("sha256:") and len(checksum) == 71
    assert checksum == canonical_hash(sealed)
    assert c.replay(p)["passed"]
    value["admitted_item_count"] = 599
    publish(p, value)
    assert not c.replay(p)["passed"]
    value["admitted_item_count"] = 600
    receipt = value["static_view_reference"]
    sidecar = c.read(receipt)
    sidecar["splits"]["TEST180"]["rows"][0]["features"]["energy"][0] += 1
    atomic_json(Path(receipt["path"]), sidecar)
    value["static_view_reference"] = ref(Path(receipt["path"]))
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
    """REQ-V851-ADMIT-5: every command, importer and coverage statement."""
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
    assert cov["excluded"] == 0
    assert all(not row["missing"] and not row["excluded"] for row in cov["per_file"])
    assert {x["name"] for x in checks} == set(c.REQUIRED) - set(c.QA_NAMES)
    assert "tests/python/existing.py" in calls[0][1]
    assert "--strict" in next(argv for name, argv in calls if name == "mypy")


def test_qa_and_health(tmp_path, monkeypatch):
    """REQ-V851-ADMIT-5: real report loading, failures and health isolation."""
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
    """REQ-V851-ADMIT-6: run orchestration and actual script entry."""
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
    """REQ-V851-ADMIT-3: TRAIN-only PACE and named paper diagnostics."""
    work = c.source(evidence[0])
    data = c.admit(work, c.clock_state())
    row = data["rows"][0]
    assert len(row["input_covariates"]) == 5
    assert np.isfinite(row["pace_relative_mahalanobis"])
    assert data["config_shift_feature_summary"]["reference_role"] == "TRAIN240"
    assert set(data["shars_prefix_drift_summary"]) == {"TRAIN240", "CAL180", "TEST180"}
    diagnostic = data["traces"]["rows"][0]["diagnostics"]
    assert diagnostic["yamada_arase_predictability_t"] == pytest.approx(
        np.exp(-np.asarray(data["traces"]["rows"][0]["nll_cond_t"]))
    )
    assert "symmetric_cgm_energy" in row["features"]
    before = row["pace_relative_mahalanobis"]
    work["public"][599]["context"] = "q" * 10000
    data["traces"]["rows"][0]["top5"]["unconditional"]["token_ids"] = [
        [100, 101, 102, 103, 104] for _ in range(3)
    ]
    c.enrich(data["rows"], data["traces"]["rows"], work["public"])
    assert row["pace_relative_mahalanobis"] == before
    assert row["features"]["symmetric_cgm_energy"] == [0.0] * 6


def test_symmetric_cgm():
    """REQ-V851-ADMIT-3: swapping passes negates a canonical shared-rival margin."""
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
    """SCENARIO-V851-ADMIT-2: raw entropy, shape and numeric tampering fail."""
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


def test_uncertainty_ingredients(evidence):
    """REQ-V851-ADMIT-3: CAELUM proxies have exact label-free formulas."""
    work = c.source(evidence[0])
    data = c.admit(work, c.clock_state())
    trace = data["traces"]["rows"][0]
    values = data["rows"][0]["features"]
    p, q = [np.exp(-np.asarray(trace[k])) for k in ["nll_cond_t", "nll_uncond_t"]]
    entropy = lambda x: -(x * np.log(x) + (1 - x) * np.log1p(-x))
    epistemic = entropy((p + q) / 2) - (entropy(p) + entropy(q)) / 2
    aleatoric = (np.asarray(trace["entropy_cond_t"]) + trace["entropy_uncond_t"]) / 2
    assert values["caelum_epistemic_proxy"][0] == pytest.approx(epistemic.mean())
    assert values["caelum_aleatoric_proxy"][0] == pytest.approx(aleatoric.mean())
    assert values["caelum_matchability_proxy"][0] == pytest.approx(np.sqrt(p * q).mean())
    assert data["full"]["uncertainty_scope"]["risk_certified"] is False
    assert len({r["source_id"] for r in data["rows"]}) == 600
    assert data["duplicate_item_id_count"] == data["missing_item_count"] == 0
    assert c.ready(data, [], dict(percent_covered=100.0, excluded=0)) == 0


def test_direct_defining_imports():
    """REQ-V851-ADMIT-5: prevent implicit numerical re-exports."""
    root = Path(__file__).resolve().parents[2]
    for relative in c.OWNED:
        tree = ast.parse((root / relative).read_text())
        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom) and (node.module or "").startswith("carnot."):
                module = importlib.import_module(node.module)
                definitions = ast.parse(Path(module.__file__).read_text())
                names = {
                    n.name
                    for n in definitions.body
                    if isinstance(n, (ast.FunctionDef, ast.ClassDef))
                }
                names.update(
                    n.id
                    for n in ast.walk(definitions)
                    if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Store)
                )
                assert {n.name for n in node.names} <= names


def test_outside_checkout_replay(evidence, tmp_path):
    """SCENARIO-V851-ADMIT-6: run the actual CLI outside the checkout."""
    work = c.source(evidence[0])
    clock = c.clock_state()
    c.mark(clock, "launch")
    data = c.admit(work, clock)
    c.serialize_views(work, data, tmp_path / "views", clock)
    checks, coverage = qualified()
    value = c.build(
        work, data, checks, coverage, dict(affects_gate=False), tmp_path, "20261211", clock
    )
    path = tmp_path / "candidate.json"
    publish(path, value)
    assert path.stat().st_size < 10_000_000
    root = Path(__file__).resolve().parents[2]
    bootstrap = (
        "import sys,runpy;sys.path.insert(0," + repr(str(root / "python")) + ");"
        "import carnot.reporting.ragtruth_qa_admission_10111 as c;"
        + "c.PINS="
        + repr(c.PINS)
        + ";c.PUBLIC_PIN="
        + repr(c.PUBLIC_PIN)
        + ";c.CONFIG_PIN="
        + repr(c.CONFIG_PIN)
        + ";"
        + "runpy.run_path("
        + repr(str(root / c.CLI))
        + ",run_name='__main__')"
    )
    env = {k: v for k, v in os.environ.items() if k != "PYTHONPATH"}
    for tamper, expected in [(False, 0), (True, 1)]:
        if tamper:
            value["admitted_item_count"] = 599
            publish(path, value)
        print("[exp10111] phase=test_cold_replay_before", flush=True)
        result = subprocess.run(
            [sys.executable, "-I", "-c", bootstrap, "--verify", str(path)],
            cwd=tmp_path,
            env=env,
            capture_output=True,
            text=True,
            timeout=120,
        )
        print("[exp10111] phase=test_cold_replay_after", flush=True)
        assert result.returncode == expected, result.stdout + result.stderr
        assert json.loads(result.stdout.splitlines()[-1])["passed"] is (not tamper)


def test_zero_tautology(tmp_path, monkeypatch):
    """SCENARIO-V851-ADMIT-5: reject tautology flags at every severity."""
    path = tmp_path / "report.json"
    err = tmp_path / "err.log"
    err.write_text("")
    for severity in [-1, 0, 1, 2]:
        atomic_json(
            path,
            dict(
                reports=[
                    dict(
                        loaded=True,
                        max_severity=severity,
                        flags=[dict(code="TAUTOLOGY", severity="info")],
                    )
                ]
            ),
        )
        monkeypatch.setattr(
            c,
            "command",
            lambda name, *a: dict(
                name=name,
                passed=True,
                timed_out=False,
                exit_code=0,
                stdout_reference=ref(path),
                stderr_reference=ref(err),
            ),
        )
        assert c.qa(tmp_path / "candidate.json", tmp_path)[1]["passed"] is False


def test_large_token_sidecar(tmp_path):
    """REQ-V851-ADMIT-4: the primary size limit must allow complete token sidecars."""
    work = dict(target_model=dict(hf_id=c.MODEL_ID))
    data = {key: dict(rows=[]) for key in c.VIEW_FIELDS}
    data["traces"]["payload"] = "x" * 10_000_000
    c.serialize_views(work, data, tmp_path, c.clock_state())
    receipt = data["view_references"]["token_view_reference"]
    path = Path(receipt["path"])
    assert path.stat().st_size > 10_000_000
    sidecar = c.read(receipt)
    checksum = sidecar.pop("reproducibility_checksum")
    assert checksum == canonical_hash(sidecar)


def test_critical_token_formulas():
    """SCENARIO-V851-ADMIT-3: backward changes preserve causal token alignment."""
    signals = dict(
        nll_cond_t=[1.0, 4.0, 2.0],
        entropy_cond_t=[2.0, 5.0, 4.0],
        top1_top2_margin_cond_t=[4.0, 1.0, 2.0],
        delta_E_tok_ctx_t=[0.0, 3.0, 1.0],
    )
    values = c.critical_tokens(signals)
    assert values["local_log_prob_drop_t"] == [0.0, 3.0, 0.0]
    assert values["entropy_surge_t"] == [0.0, 3.0, 0.0]
    assert values["topk_margin_collapse_t"] == [0.0, 3.0, 0.0]
    assert values["contrastive_energy_spike_t"] == [0.0, 3.0, 0.0]
    assert values["windowed_local_gradient_proxy_t"] == pytest.approx([0.0, 3.0, 10 / 3])
    assert values["critical_token_attribution_t"] == pytest.approx([0.0, 15.0, 10 / 3])
    prefix = c.critical_tokens({k: v[:2] for k, v in signals.items()})
    assert all(v[:2] == prefix[k] for k, v in values.items())
    one = c.critical_tokens({k: v[:1] for k, v in signals.items()})
    assert all(v == [0.0] for v in one.values())
    for changed in [dict(signals, nll_cond_t=[]), dict(signals, entropy_cond_t=[float("nan")])]:
        with pytest.raises(ValueError):
            c.critical_tokens(changed)


def test_critical_token_views(evidence, tmp_path):
    """REQ-V851-ADMIT-3: all token scores and pooled scores reach sealed views."""
    work = c.source(evidence[0])
    assert all("label" not in row for row in work["public"])
    data = c.admit(work, c.clock_state())
    summary = data["critical_token_feature_summary"]
    assert summary["item_count"] == 600
    assert summary["token_count"] == 1800
    assert summary["trained_attribution_measured"] is False
    assert summary["reference"] == "https://arxiv.org/abs/2612.12952"
    for row, trace in zip(data["rows"], data["traces"]["rows"], strict=True):
        expected = c.critical_tokens(trace)
        assert trace["diagnostics"]["critical_tokens"] == expected
        for name, values in expected.items():
            assert len(values) == row["answer_token_count"]
            assert row["features"][name.removesuffix("_t")] == pool(np.asarray(values))
    c.serialize_views(work, data, tmp_path, c.clock_state())
    assert "token_view_reference" in data["view_references"]


def test_owned_coverage_receipt():
    """REQ-V851-ADMIT-5: an available measured receipt must show complete owned statements."""
    path = os.environ.get("EXP10111_COVERAGE_RECEIPT")
    if path:
        receipt = json.loads(Path(path).read_bytes())
        assert receipt["percent_covered"] == 100.0
        assert receipt["excluded"] == 0
        assert all(row["statements"] and not row["missing"] for row in receipt["per_file"])


def test_rank_and_retrieval_checks(evidence):
    """SCENARIO-V851-ADMIT-2: reject rank and retrieval drift."""
    work = c.source(evidence[0])
    pair = work["shards"][0]["raw"]["rows"][0]
    value = work["shards"][0]["features"]["rows"][0]["features"]
    assert c.raw_check(pair, value, [1, 2, 3]) <= 1e-12
    changed = deepcopy(value)
    changed["conditional_rank_gaps_t"][0][0] += 1
    with pytest.raises(ValueError, match="raw_recompute_drift"):
        c.raw_check(pair, changed, [1, 2, 3])
    changed_work = deepcopy(work)
    changed_work["shards"][0]["traces"]["rows"][1]["unconditional_rank_gaps_t"][0][0] += 1
    with pytest.raises(ValueError, match="rank_gap_drift"):
        c.admit(changed_work, c.clock_state())
    changed_work = deepcopy(work)
    changed_work["public"][0]["lexical_retrieval_coverage"]["answer_word_recall"] = 1.0
    with pytest.raises(ValueError, match="retrieval_coverage_drift"):
        c.admit(changed_work, c.clock_state())
    data = c.admit(work, c.clock_state())
    trace = data["traces"]["rows"][0]
    assert len(trace["conditional_rank_gaps_t"]) == 3
    assert len(trace["conditional_rank_gaps_t"][0]) == 4
    for mode in ["conditional", "unconditional"]:
        logp = np.asarray(trace[mode + "_top5_log_probs_t"])
        assert np.allclose(
            logp[:, :-1] - logp[:, 1:], trace[mode + "_rank_gaps_t"], atol=1e-12, rtol=0
        )
        expected = np.asarray(value[mode + "_rank_gaps_t"])
        assert data["rows"][0]["features"][mode + "_rank_gap_1"] == pool(expected[:, 0])
    coverage = trace["diagnostics"]["retrieval_coverage"]
    assert coverage == lexical_coverage("context", "context 0", "aé")
    assert coverage == dict(question_word_recall=1.0, answer_word_recall=0.0)
    assert lexical_coverage("", "", "") == dict(question_word_recall=0.0, answer_word_recall=0.0)
    assert lexical_coverage("ＣＡＦÉ", "café", "CAFÉ") == dict(
        question_word_recall=1.0, answer_word_recall=1.0
    )
    checks, cov = qualified()
    c.serialize_views(work, data, evidence[0] / "rank_views", c.clock_state())
    artifact = c.build(
        work, data, checks, cov, dict(affects_gate=False), evidence[0], "20261211", c.clock_state()
    )
    assert artifact["cold_recompute_pair_count"] == 60
    assert artifact["cold_recompute_max_abs_diff"] <= 1e-12
    assert artifact["owned_statement_coverage"]["percent_covered"] == 100.0
    assert artifact["rows"] == artifact["per_unit_rows"]
