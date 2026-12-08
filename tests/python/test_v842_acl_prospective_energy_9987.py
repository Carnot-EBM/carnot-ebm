"""REQ-ACL-9987: validate prospective heads before TEST annotation access."""

from copy import deepcopy
import json
from pathlib import Path
import runpy
import sys
from unittest.mock import Mock

import numpy as np
import pytest

from carnot.reporting import acl_prospective_energy_9987 as m


@pytest.fixture(scope="module")
def work():
    """REQ-ACL-9987-AUTH: use authenticated, admitted ACL operands."""
    return m.source(m.ROOT)


@pytest.fixture(scope="module")
def fitted(work):
    """REQ-ACL-9987-FIT: exercise the complete real fitting pipeline."""
    return m.fit(work, m.clock_state())


def test_identity(work):
    """REQ-ACL-9987-SEAL: assert exact task and model identities."""
    a = m.envelope(work, m.clock_state())
    assert a["experiment_id"] == 9987 and type(a["experiment_id"]) is int
    assert a["task_id"] == "exp9987-acl-prospective-energy"
    assert a["milestone"] == "2026.12.842"
    assert a["gate_policy"] == "current_milestone_only_v1"
    assert a["MODEL_SPECS"] == [] and a["inference_substrate_class"] == "no_model_load"
    assert a["target_model"]["hf_id"] == "unsloth/Qwen3.8-27B-GGUF"
    assert len(m.TRAINED) == 10 and len(m.TRANSFERS) == 12
    assert len(work["frozen_heads"]) == 11
    assert len(work["rows"][0]["features"][m.PRIMARY]) == 16
    assert len(work["rows"][0]["features"][m.CONTROL]) == 14
    assert len(work["rows"][0]["features"]["cgm_semantic_energy"]) == 6


def test_private_boundaries(work, monkeypatch):
    """REQ-ACL-9987-ISOLATION: reject TEST before any file access."""
    with monkeypatch.context() as patch:
        patch.setattr(Path, "open", Mock(side_effect=AssertionError("vault opened")))
        for rows in [[], work["rows"][540:], work["rows"][299:301]]:
            with pytest.raises(ValueError, match="forbidden"):
                m.authorized_annotations(rows, work["vault"])
    with pytest.raises(ValueError, match="population"):
        m.population(work["rows"][:-1])
    with pytest.raises(ValueError, match="train"):
        m.train(m.PRIMARY, work["rows"][300:540], np.zeros(240), {})
    with pytest.raises(ValueError, match="train"):
        m.pure_fit([], np.array([]), {}, m.clock_state())
    with pytest.raises(ValueError, match="span"):
        m.token_labels(dict(answer="é"), dict(answer_byte_offsets=[[0, 2]]), [dict(start=0, end=2)])
    assert m.token_labels(
        dict(answer="éx"), dict(answer_byte_offsets=[[0, 2], [2, 3]]), [dict(start=0, end=1)]
    ).tolist() == [1, 0]


def test_real_fits(work, fitted):
    """REQ-ACL-9987-FIT: check folds, immutability and pure calibration."""
    assert set(fitted["heads"]) == set(m.ARMS)
    assert len(fitted["predictions"]) == len(fitted["token_predictions"]) == 840
    assert all(len(r["arms"]) == 22 for r in fitted["predictions"])
    for arm, choice in fitted["choices"].items():
        assert choice["cal240_access"] is False
        assert sorted(i for f in choice["folds"] for i in f["validation_indices"]) == list(
            range(300)
        )
        for fold in choice["folds"]:
            tr = {work["rows"][i]["context_sha256"] for i in fold["train_indices"]}
            va = {work["rows"][i]["context_sha256"] for i in fold["validation_indices"]}
            assert not tr & va
        assert choice["threshold_sequence"] == sorted(set(choice["threshold_sequence"]))
    for arm, (domain, name) in m.TRANSFERS.items():
        assert fitted["heads"][arm] == work["frozen_heads"][domain][name]
    assert fitted["fitted_heads_parameters_unchanged"] is True
    assert all(h["fit_role"] == "TRAIN300" for a, h in fitted["heads"].items() if a in m.TRAINED)
    assert all(h["fit_role"] == "TRAIN300" for h in fitted["token_heads"].values())
    assert fitted["audit"][1]["cal240_touched_before_pure_cert"] is False
    accessed = [i for event in fitted["audit"] for i in event.get("label_item_ids", [])]
    assert len(accessed) == len(set(accessed)) == 540
    assert not set(accessed) & {r["item_id"] for r in work["rows"][540:]}
    assert fitted["test300_label_access_count"] == fitted["test300_span_access_count"] == 0
    assert fitted["multialpha"]["passed"]
    assert '"label":' not in json.dumps(fitted["predictions"])


def test_calibration_and_audit(work, fitted):
    """REQ-ACL-9987-CAL: preserve assumptions and all four lane families."""
    for p in fitted["policies"].values():
        assert p["fst_cp"]["targets"]["0.1"]["n_min"] == 29
        assert p["fst_cp"]["sequence_source"].startswith("TRAIN300")
        assert p["fst_cp"]["q_start"] == 0.15
        assert sum(g["calibration_count"] for g in p["hgcrc"]["groups"].values()) == 240
        assert len(p["dscp"]["prediction_sets"]) == 840
        assert p["dscp"]["covariate_transform_fit_role"] == "TRAIN300"
        assert p["citeguard"]["null_count"] == 120
        assert not p["eclosure"]["conditional_accepted_risk_certificate"]
    for p in fitted["token_policies"].values():
        assert p["null_context_count"] == 120
        assert p["minimum_context_pvalue"] == 1 / 121
        assert p["token_bh"]["q"] == 0.05
    audit = fitted["localization_audit"]
    assert audit["prefix_drift"]["citation"].endswith("2606.03628")
    assert audit["input_alignment"]["citation"].endswith("2608.15804")
    assert audit["input_alignment"]["trained_masked_encoder"] is False
    for row, trace in zip(audit["rows"], work["traces"], strict=True):
        np.testing.assert_allclose(
            row["prefix_energy_sum_t"], np.cumsum(trace["delta_E_tok_ctx_t"])
        )
        assert len(row["evidence_token_positions"]) == trace["answer_token_count"]
    p = np.linspace(0.001, 0.999, 240)
    fst = m.fst_cp(p, np.r_[np.zeros(120), np.ones(120)], [0.15, 0.3, 0.9])
    assert fst["targets"]["0.1"]["certified"]
    assert m.monotonicity(p, fst)["passed"]


@pytest.mark.parametrize(
    "severity,flags,code,expected",
    [
        (-1, [], 0, True),
        (0, [dict(severity="info")], 1, True),
        (1, [dict(severity="warning")], 1, False),
        (2, [dict(severity="critical")], 2, False),
    ],
)
def test_verifier(severity, flags, code, expected):
    """REQ-ACL-9987-GATES: use the unified four-severity predicate."""
    report = dict(
        loaded=True,
        max_severity=severity,
        flags=flags,
        warning_count=int(severity == 1),
        critical_count=int(severity == 2),
    )
    assert m.verifier_check(report, False, code) is expected
    assert not m.verifier_check(report, True, code)
    assert not m.verifier_check(dict(report, loaded=False), False, code)
    assert not m.verifier_check(report, False, 3)


@pytest.mark.parametrize("target", ["contract", "admission", "static", "traces", "role_seal"])
def test_source_tamper(work, monkeypatch, target):
    """SCENARIO-ACL-9987-TAMPER: authenticated but inconsistent data fails."""
    original = m.read

    def corrupt(receipt):
        value = deepcopy(original(receipt))
        if receipt == work["sources"][target]:
            if target in ["contract", "admission"]:
                value["experiment_id"] = -1
            elif target == "role_seal":
                value["roles_sealed_timestamp_ns"] = 10**30
            elif target == "static":
                value["splits"]["TRAIN300"]["rows"][0]["selection_order"] = -1
            else:
                value["rows"][0]["item_id"] = "wrong"
        return value

    monkeypatch.setattr(m, "read", corrupt)
    with pytest.raises(ValueError):
        m.source(m.ROOT)


def test_seal_replay_and_gates(work, fitted, tmp_path, monkeypatch):
    """REQ-ACL-9987-SEAL: refit validation rejects rehashed drift."""
    clock = m.clock_state()
    m.mark(clock, "fit")
    with pytest.raises(ValueError, match="duplicate"):
        m.mark(clock, "fit")
    refs = m.seal(work, fitted, tmp_path, clock)
    checks = [dict(name=n, passed=True) for n in m.REQUIRED]
    cov = dict(percent_covered=100.0, missing=0, excluded=0)
    health = dict(ran=[], failed=["historical"], timeouts=["historical"], affects_gate=False)
    artifact = m.build(work, fitted, refs, checks, cov, health, "20261208", clock)
    assert artifact["acl_static_predictions_ready_score"] == 1
    assert artifact["verdict_class"] == "positive"
    assert artifact["item_head_count"] == 22 and artifact["token_head_count"] == 3
    assert artifact["health_run"]["failed"] == ["historical"]
    assert m.ready(fitted, checks[:-1], cov) == 0
    assert m.ready(fitted, checks + checks[:1], cov) == 0
    assert m.ready(fitted, checks, dict(cov, missing=1)) == 0
    assert m.ready(fitted, checks, dict(cov, excluded=1)) == 0
    assert (
        m.build(work, fitted, refs, [], cov, health, "20261208", clock)["verdict_class"]
        == "disqualified"
    )
    candidate = tmp_path / "candidate.json"
    m.publish(candidate, artifact)
    monkeypatch.setattr(m, "fit", lambda *a: fitted)
    assert m.replay(candidate)["passed"]
    artifact["item_head_count"] = 21
    m.publish(candidate, artifact)
    assert not m.replay(candidate)["passed"]
    candidate.write_text("{}")
    assert not m.replay(candidate)["passed"]
    for key in ["fitted_heads_reference", "token_heads_reference", "prediction_seal_reference"]:
        sidecar = m.read(refs[key])
        assert sidecar["experiment_id"] == 9987
        assert sidecar["target_model"] == work["target_model"]


def test_qualification_driver(tmp_path, monkeypatch):
    """REQ-ACL-9987-GATES: include AST consumers and zero-exclusion coverage."""
    consumer = "tests/python/test_fake_consumer.py"
    monkeypatch.setattr(m, "code_importers", lambda *a: [consumer, "scripts/other.py"])
    calls = []

    def cmd(name, argv, *args):
        calls.append((name, argv))
        return dict(name=name, passed=True)

    monkeypatch.setattr(m, "command", cmd)
    fake = Mock()
    fake.analysis2.return_value = ("file", [1, 2], [], [], "")
    monkeypatch.setattr(m, "Coverage", lambda **k: fake)
    checks, cov = m.qualify(tmp_path, m.clock_state())
    assert cov["percent_covered"] == 100.0
    assert all(c["passed"] for c in checks)
    assert consumer in calls[0][1]
    assert "--strict" in next(argv for name, argv in calls if name == "mypy")
    fake.analysis2.return_value = ("file", [1, 2], [1], [2], "")
    assert m.qualify(tmp_path, m.clock_state())[1]["percent_covered"] == 50.0


def test_external_driver(tmp_path, monkeypatch):
    """REQ-ACL-9987-GATES: malformed and severe verifier reports fail closed."""
    out = tmp_path / "stdout.json"
    out.write_text(json.dumps(dict(reports=[dict(loaded=True, max_severity=-1, flags=[])])))

    def cmd(name, *a):
        return dict(
            name=name,
            passed=True,
            exit_code=0,
            timed_out=False,
            stdout_reference=dict(path=str(out)),
        )

    monkeypatch.setattr(m, "command", cmd)
    assert all(
        c["passed"] for c in m.run_checks(tmp_path / "candidate.json", tmp_path, m.clock_state())
    )
    out.write_text("{}")
    assert not m.run_checks(tmp_path / "candidate.json", tmp_path, m.clock_state())[1]["passed"]


def test_cli_order(work, fitted, tmp_path, monkeypatch):
    """SCENARIO-ACL-9987-CLI: gate first, bounded health second, publish last."""
    checks = [dict(name=n, passed=True) for n in m.REQUIRED if n not in m.QA]
    monkeypatch.setattr(m, "source", lambda *a: work)
    monkeypatch.setattr(m, "fit", lambda *a: fitted)
    monkeypatch.setattr(
        m, "qualify", lambda *a: (checks, dict(percent_covered=100.0, missing=0, excluded=0))
    )
    order = []

    def qa(*a):
        order.append("gate")
        return [dict(name=n, passed=True) for n in m.QA]

    def health(*a):
        assert order[-1] == "gate"
        order.append("health")
        return dict(ran=[], failed=[], timeouts=[], affects_gate=False)

    monkeypatch.setattr(m, "run_checks", qa)
    monkeypatch.setattr(m, "health_run", health)
    out = tmp_path / "result.json"
    assert m.main(["--output", str(out), "--raw", str(tmp_path / "raw")]) == 0
    assert order == ["gate", "gate", "health"]
    result = json.loads(out.read_bytes())
    assert result["task_clock_reference"]["clock"] == "time.monotonic"
    phases = sorted(result["phase_timings_s"].values(), key=lambda p: p["start_s"])
    assert phases[0]["start_s"] == 0
    assert all(a["end_s"] == b["start_s"] for a, b in zip(phases, phases[1:]))
    monkeypatch.setattr(m, "replay", lambda p: dict(passed=True))
    assert m.main(["--verify", str(out)]) == 0
    with pytest.raises(SystemExit):
        m.main(["--date", "wrong"])
    monkeypatch.setattr(sys, "argv", [m.CLI, "--verify", str(out)])
    with pytest.raises(SystemExit) as info:
        runpy.run_path(str(m.ROOT / m.CLI), run_name="__main__")
    assert info.value.code == 0


def test_heartbeat():
    """REQ-ACL-9987-SEAL: keep long phases observable without timing gates."""
    stop = Mock()
    stop.wait.side_effect = [False, True]
    m.heartbeat(stop, m.clock_state())


def test_annotation_projection(work, monkeypatch):
    """REQ-ACL-9987-ISOLATION: Arrow selection precedes annotation conversion."""
    requested = {int(r["source_row_id"]) for r in work["rows"][:540]}
    forbidden = {
        int(r["source_row_id"]) for r in work["rows"][540:] if r["source_split"] == "train"
    }
    assert not requested & forbidden
    original = m.pq.ParquetFile
    converted = []

    class Selected:
        def __init__(self, table, offset):
            self.table, self.offset = table, offset

        def take(self, indices):
            ids = [self.offset + i for i in indices]
            assert set(ids) <= requested and not set(ids) & forbidden
            converted.extend(ids)
            return self.table.take(indices)

    class Projection:
        def __init__(self, path):
            assert "evaluator_vault" not in str(path)
            self.file = original(path)
            self.metadata = self.file.metadata
            self.num_row_groups = self.file.num_row_groups

        def read_row_group(self, group, columns):
            offset = sum(self.metadata.row_group(i).num_rows for i in range(group))
            return Selected(self.file.read_row_group(group, columns=columns), offset)

    monkeypatch.setattr(m.pq, "ParquetFile", Projection)
    train = m.authorized_annotations(work["rows"][:300], work["vault"])
    cal = m.authorized_annotations(work["rows"][300:540], work["vault"])
    assert len(train) == 300 and len(cal) == 240
    assert set(converted) == requested and len(converted) == 540
