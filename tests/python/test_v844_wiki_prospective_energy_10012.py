"""REQ-REPORT-10012: validate prospective heads before TEST annotation access."""

from copy import deepcopy
import json
from pathlib import Path
import runpy
import sys
from unittest.mock import Mock

import numpy as np
import pytest

from carnot.reporting import wiki_prospective_energy_10012 as m


@pytest.fixture(scope="module")
def work():
    """REQ-REPORT-10012-AUTH: use authenticated, admitted ACL operands."""
    return m.source(m.ROOT)


@pytest.fixture(scope="module")
def fitted(work):
    """REQ-REPORT-10012-FIT: exercise the complete real fitting pipeline."""
    return m.fit(work, m.clock_state())


def test_identity(work):
    """REQ-REPORT-10012-SEAL: assert exact task and model identities."""
    a = m.envelope(work, m.clock_state())
    assert a["experiment_id"] == 10012 and type(a["experiment_id"]) is int
    assert a["task_id"] == "exp10012-wiki-prospective-energy"
    assert a["milestone"] == "2026.12.844"
    assert a["gate_policy"] == "current_milestone_only_v1"
    assert a["MODEL_SPECS"] == [] and a["inference_substrate_class"] == "no_model_load"
    assert a["target_model"]["hf_id"] == "unsloth/Qwen3.8-27B-GGUF"
    assert len(m.TRAINED) == 10 and len(m.TRANSFERS) == 13
    assert len(work["frozen_heads"]) == 12
    assert len(work["rows"][0]["features"][m.PRIMARY]) == 16
    assert len(work["rows"][0]["features"][m.CONTROL]) == 14
    assert len(work["rows"][0]["features"]["cgm_semantic_energy"]) == 6


def test_private_boundaries(work, monkeypatch):
    """REQ-REPORT-10012-ISOLATION: reject TEST before any file access."""
    with monkeypatch.context() as patch:
        patch.setattr(Path, "open", Mock(side_effect=AssertionError("vault opened")))
        for rows in [[], work["rows"][600:], work["rows"][359:361]]:
            with pytest.raises(ValueError, match="forbidden"):
                m.authorized_annotations(rows, work["vault"])
    with pytest.raises(ValueError, match="population"):
        m.population(work["rows"][:-1])
    with pytest.raises(ValueError, match="train"):
        m.train(m.PRIMARY, work["rows"][360:600], np.zeros(240), {})
    with pytest.raises(ValueError, match="train"):
        m.pure_fit([], np.array([]), {}, m.clock_state())
    with pytest.raises(ValueError, match="span"):
        m.token_labels(dict(answer="é"), dict(answer_byte_offsets=[[0, 2]]), [dict(start=0, end=2)])
    assert m.token_labels(
        dict(answer="éx"), dict(answer_byte_offsets=[[0, 2], [2, 3]]), [dict(start=0, end=1)]
    ).tolist() == [1, 0]


def test_real_fits(work, fitted):
    """REQ-REPORT-10012-FIT: check folds, immutability and pure calibration."""
    assert set(fitted["heads"]) == set(m.ARMS)
    assert len(fitted["predictions"]) == len(fitted["token_predictions"]) == 900
    assert all(len(r["arms"]) == 23 for r in fitted["predictions"])
    for arm, choice in fitted["choices"].items():
        assert choice["cal240_access"] is False
        assert sorted(i for f in choice["folds"] for i in f["validation_indices"]) == list(
            range(360)
        )
        for fold in choice["folds"]:
            tr = {work["rows"][i]["context_sha256"] for i in fold["train_indices"]}
            va = {work["rows"][i]["context_sha256"] for i in fold["validation_indices"]}
            assert not tr & va
        assert choice["threshold_sequence"] == sorted(set(choice["threshold_sequence"]))
    for arm, (domain, name) in m.TRANSFERS.items():
        assert fitted["heads"][arm] == work["frozen_heads"][domain][name]
    assert fitted["fitted_heads_parameters_unchanged"] is True
    assert all(h["fit_role"] == "TRAIN360" for a, h in fitted["heads"].items() if a in m.TRAINED)
    assert all(h["fit_role"] == "TRAIN360" for h in fitted["token_heads"].values())
    assert fitted["audit"][1]["cal240_touched_before_pure_cert"] is False
    accessed = [i for event in fitted["audit"] for i in event.get("label_item_ids", [])]
    assert len(accessed) == len(set(accessed)) == 600
    assert not set(accessed) & {r["item_id"] for r in work["rows"][600:]}
    assert fitted["test300_label_access_count"] == fitted["test300_span_access_count"] == 0
    assert fitted["multialpha"]["passed"]
    assert '"label":' not in json.dumps(fitted["predictions"])


def test_calibration_and_audit(work, fitted):
    """REQ-REPORT-10012-CAL: preserve assumptions and all four lane families."""
    for p in fitted["policies"].values():
        assert p["fst_cp"]["targets"]["0.1"]["n_min"] == 29
        assert p["fst_cp"]["sequence_source"].startswith("TRAIN360")
        assert p["fst_cp"]["q_start"] == 0.15
        assert sum(g["calibration_count"] for g in p["hgcrc"]["groups"].values()) == 240
        assert len(p["dscp"]["prediction_sets"]) == 900
        assert p["dscp"]["covariate_transform_fit_role"] == "TRAIN360"
        assert p["citeguard"]["null_count"] == 120
        assert not p["eclosure"]["conditional_accepted_risk_certificate"]
    for p in fitted["token_policies"].values():
        assert p["null_context_count"] == 120
        assert p["minimum_context_pvalue"] == 1 / 121
        assert p["discrete"]["0.1"]["token_bh"]["q"] == 0.1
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
    """REQ-REPORT-10012-GATES: use the unified four-severity predicate."""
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
    """SCENARIO-REPORT-10012-TAMPER: authenticated but inconsistent data fails."""
    original = m.read

    def corrupt(receipt):
        value = deepcopy(original(receipt))
        if receipt == work["sources"][target]:
            if target in ["contract", "admission"]:
                value["experiment_id"] = -1
            elif target == "role_seal":
                value["roles_sealed_timestamp_ns"] = 10**30
            elif target == "static":
                value["splits"]["TRAIN360"]["rows"][0]["selection_order"] = -1
            else:
                value["rows"][0]["item_id"] = "wrong"
        return value

    monkeypatch.setattr(m, "read", corrupt)
    with pytest.raises(ValueError):
        m.source(m.ROOT)


def test_seal_replay_and_gates(work, fitted, tmp_path, monkeypatch):
    """REQ-REPORT-10012-SEAL: refit validation rejects rehashed drift."""
    clock = m.clock_state()
    m.mark(clock, "fit")
    with pytest.raises(ValueError, match="duplicate"):
        m.mark(clock, "fit")
    refs = m.seal(work, fitted, tmp_path, clock)
    checks = [dict(name=n, passed=True) for n in m.REQUIRED]
    cov = dict(percent_covered=100.0, missing=0, excluded=0)
    health = dict(ran=[], failed=["historical"], timeouts=["historical"], affects_gate=False)
    artifact = m.build(work, fitted, refs, checks, cov, health, "20261209", clock)
    assert artifact["wiki_static_predictions_ready_score"] == 1
    assert artifact["verdict_class"] == "positive"
    assert artifact["item_head_count"] == 23 and artifact["token_head_count"] == 3
    assert artifact["health_run"]["failed"] == ["historical"]
    assert m.ready(fitted, checks[:-1], cov) == 0
    assert m.ready(fitted, checks + checks[:1], cov) == 0
    assert m.ready(fitted, checks, dict(cov, missing=1)) == 0
    assert m.ready(fitted, checks, dict(cov, excluded=1)) == 0
    assert (
        m.build(work, fitted, refs, [], cov, health, "20261209", clock)["verdict_class"]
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
        assert sidecar["experiment_id"] == 10012
        assert sidecar["target_model"] == work["target_model"]


def test_qualification_driver(tmp_path, monkeypatch):
    """REQ-REPORT-10012-GATES: include AST consumers and zero-exclusion coverage."""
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
    """REQ-REPORT-10012-GATES: malformed and severe verifier reports fail closed."""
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
    """SCENARIO-REPORT-10012-CLI: gate first, bounded health second, publish last."""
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
    """REQ-REPORT-10012-SEAL: keep long phases observable without timing gates."""
    stop = Mock()
    stop.wait.side_effect = [False, True]
    m.heartbeat(stop, m.clock_state())


def test_smoothing():
    """REQ-REPORT-10012-CAL: smooth entire tie blocks with score-independent draws."""
    null = [1.0, 1.0, 2.0]
    scores, ids = [1.0, 3.0, 0.0], ["a", "b", "c"]
    got = m.smoothed_p(null, scores, ids)
    uniforms = m.smoothed_p([1.0, 1.0, 1.0], [1.0] * 3, ids)
    np.testing.assert_allclose(
        got, [(1 + 3 * uniforms[0]) / 4, uniforms[1] / 4, (3 + uniforms[2]) / 4]
    )
    np.testing.assert_array_equal(got[::-1], m.smoothed_p(null, scores[::-1], ids[::-1]))
    assert all(0 < p < 1 for p in got)
    assert got[1] < 1 / 4
    for n, s, k in [
        ([], [1], ["a"]),
        ([float("nan")], [1], ["a"]),
        ([1], [1, 2], ["a", "a"]),
        ([1], [2], []),
    ]:
        with pytest.raises(ValueError, match="smoothing"):
            m.smoothed_p(n, s, k)


def test_token_policies(fitted):
    """REQ-REPORT-10012-CAL: seal BH/BY at both requested error budgets."""
    for arm, policy in fitted["token_policies"].items():
        assert policy["citation"].endswith("2611.27315")
        assert policy["randomization_seed"] == 10012
        assert policy["score_ordered_uniforms"] is False
        assert policy["target_certificate_claimed"] is False
        assert set(policy["smoothed"]) == set(policy["discrete"]) == {"0.1", "0.2"}
        for family in ["smoothed", "discrete"]:
            for q in ["0.1", "0.2"]:
                assert (
                    policy[family][q]["window_by"]["rejection_count"]
                    <= policy[family][q]["window_bh"]["rejection_count"]
                )
        if arm == "token_yamada_arase_predictability":
            head = fitted["token_heads"][arm]
            assert head["citation"].endswith("2608.15804")
            assert head["trained_masked_encoder"] is False


def test_annotation_projection(work, monkeypatch):
    """REQ-REPORT-10012-ISOLATION: select Arrow rows before decoding private spans."""
    original = m.pq.ParquetFile
    converted = []

    class Selected:
        def __init__(self, table, offset, split):
            self.table, self.offset, self.split = table, offset, split

        def take(self, indices):
            ids = {(self.split, str(self.offset + i)) for i in indices}
            allowed = {(r["source_split"], r["source_row_id"]) for r in work["rows"][:600]}
            assert ids <= allowed
            converted.extend(ids)
            return self.table.take(indices)

    class Projection:
        def __init__(self, path):
            assert "test-00000" not in str(path) and "vault" not in str(path)
            self.split = next(k for k, v in work["vault"].items() if v["path"] == str(path))
            self.file = original(path)
            self.metadata = self.file.metadata
            self.num_row_groups = self.file.num_row_groups

        def read_row_group(self, group, columns):
            offset = sum(self.metadata.row_group(i).num_rows for i in range(group))
            return Selected(self.file.read_row_group(group, columns=columns), offset, self.split)

    monkeypatch.setattr(m.pq, "ParquetFile", Projection)
    assert len(m.authorized_annotations(work["rows"][:360], work["vault"])) == 360
    assert len(m.authorized_annotations(work["rows"][360:600], work["vault"])) == 240
    assert len(converted) == 600


def test_publication_identity(work, fitted, tmp_path):
    """REQ-REPORT-10012-SEAL: canonical deliverable carries exact typed identity."""
    clock = m.clock_state()
    for phase in m.PHASES:
        m.mark(clock, phase)
    refs = m.seal(work, fitted, tmp_path, clock)
    value = m.build(
        work,
        fitted,
        refs,
        [dict(name=n, passed=True) for n in m.REQUIRED],
        dict(percent_covered=100.0, missing=0, excluded=0),
        dict(affects_gate=False),
        "20261209",
        clock,
    )
    path = tmp_path / "result.json"
    m.publish(path, value)
    saved = json.loads(path.read_bytes())
    assert saved["milestone"] == "2026.12.844"
    assert saved["task_id"] == "exp10012-wiki-prospective-energy"
    assert saved["experiment_id"] == 10012 and type(saved["experiment_id"]) is int
    assert saved["random_seed"] == 10012 and type(saved["random_seed"]) is int
    checksum = saved.pop("reproducibility_checksum")
    assert checksum.startswith("sha256:") and len(checksum) == 71
    assert checksum == m.canonical_hash(saved)
    assert set(saved["phase_timings_s"]) == set(m.PHASES)
    assert set(saved["task_timestamps"]) >= {"started_at_utc", "ended_at_utc", "wall_time_s"}
