"""REQ-REPORT-10040: validate prospective heads before TEST annotation access."""

from copy import deepcopy
import json
from pathlib import Path
import runpy
import sys
from unittest.mock import Mock

import numpy as np
import pytest

from carnot.reporting import codeagent_prospective_energy_10040 as m


@pytest.fixture(scope="module")
def work():
    """REQ-REPORT-10040-AUTH: use authenticated, admitted ACL operands."""
    return m.source(m.ROOT)


@pytest.fixture(scope="module")
def fitted(work):
    """REQ-REPORT-10040-FIT: exercise the complete real fitting pipeline."""
    return m.fit(work, m.clock_state())


def test_identity(work):
    """REQ-REPORT-10040-SEAL: assert exact task and model identities."""
    a = m.envelope(work, m.clock_state())
    assert a["experiment_id"] == 10040 and type(a["experiment_id"]) is int
    assert a["task_id"] == "exp10040-codeagent-prospective-energy"
    assert a["milestone"] == "2026.12.846"
    assert a["gate_policy"] == "current_milestone_only_v1"
    assert a["MODEL_SPECS"] == [] and a["inference_substrate_class"] == "no_model_load"
    assert a["target_model"]["hf_id"] == "unsloth/Qwen3.8-27B-GGUF"
    assert len(m.TRAINED) == 10 and len(m.TRANSFERS) == 15
    assert len(work["frozen_heads"]) == 14
    assert len(work["rows"][0]["features"][m.PRIMARY]) == 16
    assert len(work["rows"][0]["features"][m.CONTROL]) == 14
    assert len(work["rows"][0]["features"]["cgm_semantic_energy"]) == 6


def test_private_boundaries(work, monkeypatch):
    """REQ-REPORT-10040-ISOLATION: reject TEST before any file access."""
    with monkeypatch.context() as patch:
        patch.setattr(Path, "open", Mock(side_effect=AssertionError("vault opened")))
        for rows in [[], work["rows"][330:], work["rows"][179:181]]:
            with pytest.raises(ValueError, match="forbidden"):
                m.authorized_annotations(rows, work["vault"])
    with pytest.raises(ValueError, match="population"):
        m.population(work["rows"][:-1])
    with pytest.raises(ValueError, match="train"):
        m.train(m.PRIMARY, work["rows"][180:330], np.zeros(150), {})
    with pytest.raises(ValueError, match="train"):
        m.pure_fit([], np.array([]), {}, m.clock_state())
    with pytest.raises(ValueError, match="span"):
        m.token_labels(dict(answer="é"), dict(answer_byte_offsets=[[0, 2]]), [dict(start=0, end=2)])
    assert m.token_labels(
        dict(answer="éx"), dict(answer_byte_offsets=[[0, 2], [2, 3]]), [dict(start=0, end=1)]
    ).tolist() == [1, 0]


def test_real_fits(work, fitted):
    """REQ-REPORT-10040-FIT: check folds, immutability and pure calibration."""
    assert set(fitted["heads"]) == set(m.ARMS)
    assert len(fitted["predictions"]) == len(fitted["token_predictions"]) == 510
    assert all(len(r["arms"]) == 25 for r in fitted["predictions"])
    for arm, choice in fitted["choices"].items():
        assert choice["cal150_access"] is False
        assert sorted(i for f in choice["folds"] for i in f["validation_indices"]) == list(
            range(180)
        )
        for fold in choice["folds"]:
            tr = {work["rows"][i]["context_sha256"] for i in fold["train_indices"]}
            va = {work["rows"][i]["context_sha256"] for i in fold["validation_indices"]}
            assert not tr & va
        assert choice["threshold_sequence"] == sorted(set(choice["threshold_sequence"]))
    for arm, (domain, name) in m.TRANSFERS.items():
        assert fitted["heads"][arm] == work["frozen_heads"][domain][name]
    assert fitted["fitted_heads_parameters_unchanged"] is True
    assert all(h["fit_role"] == "TRAIN180" for a, h in fitted["heads"].items() if a in m.TRAINED)
    assert all(h["fit_role"] == "TRAIN180" for h in fitted["token_heads"].values())
    assert fitted["audit"][1]["cal150_touched_before_pure_cert"] is False
    accessed = [i for event in fitted["audit"] for i in event.get("label_item_ids", [])]
    assert len(accessed) == len(set(accessed)) == 330
    assert not set(accessed) & {r["item_id"] for r in work["rows"][330:]}
    assert fitted["test180_label_access_count"] == fitted["test180_span_access_count"] == 0
    assert fitted["multialpha"]["passed"]
    assert '"label":' not in json.dumps(fitted["predictions"])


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
    """REQ-REPORT-10040-GATES: use the unified four-severity predicate."""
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
    """SCENARIO-REPORT-10040-TAMPER: authenticated but inconsistent data fails."""
    original = m.read

    def corrupt(receipt):
        value = deepcopy(original(receipt))
        if receipt == work["sources"][target]:
            if target in ["contract", "admission"]:
                value["experiment_id"] = -1
            elif target == "role_seal":
                value["roles_sealed_timestamp_ns"] = 10**30
            elif target == "static":
                value["splits"]["TRAIN180"]["rows"][0]["selection_order"] = -1
            else:
                value["rows"][0]["item_id"] = "wrong"
        return value

    monkeypatch.setattr(m, "read", corrupt)
    with pytest.raises(ValueError):
        m.source(m.ROOT)


def test_seal_replay_and_gates(work, fitted, tmp_path, monkeypatch):
    """REQ-REPORT-10040-SEAL: refit validation rejects rehashed drift."""
    clock = m.clock_state()
    m.mark(clock, "fit")
    with pytest.raises(ValueError, match="duplicate"):
        m.mark(clock, "fit")
    refs = m.seal(work, fitted, tmp_path, clock)
    checks = [dict(name=n, passed=True) for n in m.REQUIRED]
    cov = dict(percent_covered=100.0, missing=0, excluded=0)
    health = dict(ran=[], failed=["historical"], timeouts=["historical"], affects_gate=False)
    artifact = m.build(work, fitted, refs, checks, cov, health, "20261210", clock)
    assert artifact["codeagent_static_predictions_ready_score"] == 1
    assert artifact["verdict_class"] == "positive"
    assert artifact["item_head_count"] == 25 and artifact["token_head_count"] == 3
    assert artifact["health_run"]["failed"] == ["historical"]
    assert m.ready(fitted, checks[:-1], cov) == 0
    assert m.ready(fitted, checks + checks[:1], cov) == 0
    assert m.ready(fitted, checks, dict(cov, missing=1)) == 0
    assert m.ready(fitted, checks, dict(cov, excluded=1)) == 0
    assert (
        m.build(work, fitted, refs, [], cov, health, "20261210", clock)["verdict_class"]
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
        assert sidecar["experiment_id"] == 10040
        assert sidecar["target_model"] == work["target_model"]


def test_qualification_driver(tmp_path, monkeypatch):
    """REQ-REPORT-10040-GATES: include AST consumers and zero-exclusion coverage."""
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
    """REQ-REPORT-10040-GATES: malformed and severe verifier reports fail closed."""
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
    assert not m.run_checks(tmp_path / "candidate.json", tmp_path, m.clock_state())[0]["passed"]


def test_cli_order(work, fitted, tmp_path, monkeypatch):
    """SCENARIO-REPORT-10040-CLI: gate first, bounded health second, publish last."""
    checks = [dict(name=n, passed=True) for n in m.REQUIRED if n not in m.QA]
    monkeypatch.setattr(m, "source", lambda *a: work)
    monkeypatch.setattr(m, "fit", lambda *a: fitted)
    monkeypatch.setattr(
        m, "qualify", lambda *a: (checks, dict(percent_covered=100.0, missing=0, excluded=0))
    )
    order = []

    def qa(*a):
        order.append("gate")
        return [dict(name=n, passed=True) for n in m.QA if n != "cold_replay"]

    def cold(name, *a):
        order.append("cold")
        return dict(name=name, passed=True)

    def health(*a):
        assert order[-1] == "gate"
        order.append("health")
        return dict(ran=[], failed=[], timeouts=[], affects_gate=False)

    monkeypatch.setattr(m, "run_checks", qa)
    monkeypatch.setattr(m, "command", cold)
    monkeypatch.setattr(m, "health_run", health)
    out = tmp_path / "result.json"
    assert m.main(["--output", str(out), "--raw", str(tmp_path / "raw")]) == 0
    assert order == ["cold", "gate", "gate", "health"]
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
    """REQ-REPORT-10040-SEAL: keep long phases observable without timing gates."""
    stop = Mock()
    stop.wait.side_effect = [False, True]
    m.heartbeat(stop, m.clock_state())


def test_smoothing():
    """REQ-REPORT-10040-CAL: smooth entire tie blocks with score-independent draws."""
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


def test_annotation_projection(work, monkeypatch):
    """REQ-REPORT-10040-ISOLATION: select Arrow rows before decoding private spans."""
    original = m.pq.ParquetFile
    converted = []

    class Selected:
        def __init__(self, table, offset, split):
            self.table, self.offset, self.split = table, offset, split

        def take(self, indices):
            ids = {(self.split, str(self.offset + i)) for i in indices}
            allowed = {(r["source_split"], r["source_row_id"]) for r in work["rows"][:330]}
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
    assert len(m.authorized_annotations(work["rows"][:180], work["vault"])) == 180
    assert len(m.authorized_annotations(work["rows"][180:330], work["vault"])) == 150
    assert len(converted) == 330


def test_publication_identity(work, fitted, tmp_path):
    """REQ-REPORT-10040-SEAL: canonical deliverable carries exact typed identity."""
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
        "20261210",
        clock,
    )
    path = tmp_path / "result.json"
    m.publish(path, value)
    saved = json.loads(path.read_bytes())
    assert saved["milestone"] == "2026.12.846"
    assert saved["task_id"] == "exp10040-codeagent-prospective-energy"
    assert saved["experiment_id"] == 10040 and type(saved["experiment_id"]) is int
    assert saved["random_seed"] == 10040 and type(saved["random_seed"]) is int
    checksum = saved.pop("reproducibility_checksum")
    assert checksum.startswith("sha256:") and len(checksum) == 71
    assert checksum == m.canonical_hash(saved)
    assert set(saved["phase_timings_s"]) == set(m.PHASES)
    assert set(saved["task_timestamps"]) >= {"started_at_utc", "ended_at_utc", "wall_time_s"}


def test_item_calibration(fitted):
    """REQ-REPORT-10040-CAL: support-first sequences and all risk lanes remain pure."""
    for policy in fitted["policies"].values():
        for lane in ["fst_cp", "ecrc", "hoeffding", "empirical_bernstein"]:
            assert policy[lane]["q_start"] == 0.20
            assert policy[lane]["calibration_role"] == "CAL150"
            assert set(policy[lane]["targets"]) == {"0.1", "0.2", "0.4"}
            assert all(t["n_min"] == 29 for t in policy[lane]["targets"].values())
        assert sum(g["calibration_count"] for g in policy["hgcrc"]["groups"].values()) == 150
        assert len(policy["dscp"]["prediction_sets"]) == 510
        assert policy["dscp"]["covariate_transform_fit_role"] == "TRAIN180"
        assert len(policy["slice"]["paired_cal_evalues"]) == 75
        assert len(policy["slice"]["test_candidate_evalues"]) == 180
        assert policy["slice"]["test_product_guarantee"] is False
        assert not policy["eclosure"]["conditional_accepted_risk_certificate"]
    p = np.linspace(0.001, 0.999, 150)
    for y in [np.zeros(150), np.ones(150)]:
        policy = m.calibrate(p, y, [0.2, 0.5, 1.0])
        assert policy["fst_cp"]["targets"]["0.1"]["certified"] == (not y.any())
        assert policy["ecrc"]["targets"]["0.4"]["certified"] == (not y.any())
        empty = m.calibrate(p, y, [0.0, 1.0])
        assert not empty["fst_cp"]["targets"]["0.1"]["certified"]
        assert len(empty["fst_cp"]["targets"]["0.1"]["tested"]) == 1
    with pytest.raises(ValueError, match="calibration"):
        m.calibrate(p, np.zeros(150), [0.5, 0.2])
    assert m.betting([], [], 0.1)["minimum_final_logwealth"] == 0


def test_token_fdr(fitted):
    """REQ-REPORT-10040-FDR: genuine normalized e-values feed e-BH without TEST gold."""
    for arm, policy in fitted["token_policies"].items():
        assert policy["null_context_count"] == 75
        assert policy["minimum_context_pvalue"] == 1 / 76
        assert policy["randomization_seed"] == 10040
        assert policy["target_certificate_claimed"] is False
        assert policy["score_ordered_uniforms"] is False
        assert (
            set(policy["discrete"])
            == set(policy["smoothed"])
            == set(policy["betting_ebh"])
            == {"0.1", "0.2"}
        )
        assert policy["betting_evalues"]["score_rule"] == "exp(8*p); fixed before CAL150"
        for q in ["0.1", "0.2"]:
            for family in ["discrete", "smoothed"]:
                decisions = policy[family][q]
                assert (
                    decisions["window_by"]["rejection_count"]
                    <= decisions["window_bh"]["rejection_count"]
                )
        null_g = np.exp(8 * np.asarray(policy["null_context_maxima"]))
        test = fitted["token_predictions"][330]["arms"][arm]
        g = np.exp(8 * np.asarray(test["probability"]))
        np.testing.assert_allclose(test["evalues"], 76 * g / (g + null_g.sum()))
    assert m.ebh([0.0, 0.0], 0.1)["rejected_indices"] == []
    result = m.ebh([40.0, 1.0, 30.0], 0.1)
    assert result["rejected_indices"] == [0, 2]
    assert result["threshold"] == 3 / (0.1 * 2)
    assert m.ebh([], 0.1)["rejection_count"] == 0
    for e, q in [([-1], 0.1), ([float("nan")], 0.1), ([1], 0)]:
        with pytest.raises(ValueError, match="ebh"):
            m.ebh(e, q)


def test_exact_annotation_allowlist(work):
    """REQ-REPORT-10040-ISOLATION: role relabeling cannot open a TEST parquet row."""
    forged = deepcopy(work["rows"][330:331])
    forged[0].update(static_role="TRAIN180", selection_order=0)
    with pytest.raises(ValueError, match="authorization"):
        m.authorized_annotations(forged, work["vault"])
