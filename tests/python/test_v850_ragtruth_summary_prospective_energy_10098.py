"""REQ-V850-SUMM-STATIC-1: test Summary fitting and closed TEST custody."""

from copy import deepcopy
import json
from pathlib import Path
import runpy
import sys
from unittest.mock import Mock

import numpy as np
import pytest

from carnot.reporting import ragtruth_summary_prospective_energy_10098 as m
from carnot.reporting.ragtruth_summary_admission_10097 import clock_state, verifier_check
from carnot.reporting.current_work_receipt import canonical_hash
from carnot.reporting.dialogue_prospective_energy_9812 import publish


@pytest.fixture(scope="module")
def work():
    """REQ-V850-SUMM-STATIC-1: use real authenticated inputs."""
    return m.source(m.ROOT)


@pytest.fixture(scope="module")
def fitted(work):
    """REQ-V850-SUMM-STATIC-2: fit the real head stack."""
    return m.fit(work, clock_state())


def test_identity_and_fit(work, fitted):
    """REQ-V850-SUMM-STATIC-6: assert identities and all transfer bindings."""
    a = m.envelope(work, clock_state())
    assert a["milestone"] == "2026.12.850"
    assert a["task_id"] == "exp10098-ragtruth-summary-prospective-energy"
    assert a["experiment_id"] == 10098 and type(a["experiment_id"]) is int
    assert a["random_seed"] == 10098 and type(a["random_seed"]) is int
    assert a["MODEL_SPECS"] == [] and a["verifier_is_oracle"] is False
    assert a["inference_substrate_class"] == "no_model_load"
    assert len(m.TRAINED) == 10 and len(m.TRANSFERS) == 18
    assert len(work["frozen_heads"]) == 17
    assert len(fitted["heads"]) == 28 and len(fitted["predictions"]) == 510
    assert len(fitted["audit"][0]["label_item_ids"]) == 180
    assert len(fitted["audit"][2]["label_item_ids"]) == 150
    assert fitted["audit"][1]["cal150_accessed"] is False
    for arm, (domain, name) in m.TRANSFERS.items():
        assert fitted["heads"][arm] == work["frozen_heads"][domain][name]
    for arm in m.TRAINED:
        assert fitted["heads"][arm]["fit_role"] == "TRAIN180"
        assert fitted["heads"][arm]["training_support"] == 180
    assert fitted["heads"]["cgm_semantic_energy"]["feature_groups"] == ["symmetric_cgm_energy"]
    assert fitted["heads"]["cgm_prob_control"]["feature_groups"] == [
        "symmetric_cgm_probability_control"
    ]
    for choice in fitted["choices"].values():
        assert sorted(i for f in choice["folds"] for i in f["validation_indices"]) == list(
            range(180)
        )
        for fold in choice["folds"]:
            assert not set(fold["train_indices"]) & set(fold["validation_indices"])
    assert '"label":' not in json.dumps(fitted["predictions"])


def test_boundaries(work, monkeypatch):
    """SCENARIO-V850-SUMM-STATIC-1: reject forbidden roles before file reads."""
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
        m.pure_fit([], np.array([]), {}, clock_state())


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
    """REQ-V850-SUMM-STATIC-5: check all unified severity branches."""
    report = dict(
        loaded=True,
        max_severity=severity,
        flags=flags,
        warning_count=int(severity == 1),
        critical_count=int(severity == 2),
    )
    assert verifier_check(report, False, code) is expected
    assert not verifier_check(report, True, code)
    assert not verifier_check(dict(report, loaded=False), False, code)


def test_calibration_math():
    """REQ-V850-SUMM-STATIC-3: check exact bounds and conservative loss controls."""
    p = np.linspace(0, 1, 150)
    z = np.zeros(150, dtype=int)
    cuts = [0.2, 0.5, 0.8]
    c = m.calibrate(p, z, cuts, p)
    f = c["fst_cp"]["targets"]["0.1"]
    assert f["threshold"] == 0.8
    assert f["grid"][0]["cp_upper"] == pytest.approx(1 - 0.05 ** (1 / 30))
    s = c["scrc_i"]
    assert s["coverage_lcb"] == pytest.approx(s["selection_rate"] - np.sqrt(np.log(40) / 300))
    assert s["targets"]["0.1"]["threshold"] <= s["selection_threshold"]
    assert m.tail_statistic([0, 0, 0, 1], 0.5) == 0.5
    assert m.tail_statistic([0, 0, 0, 1], 0.75) == 1.0
    assert m.tail_statistic([0, 0, 0, 1], 0.0) == 0.25
    for row in c["ctrc"]["targets"]["0.1"]["grid"]:
        assert row["upper"] >= row["l_statistic"]
    b = c["bbcrc"]
    assert np.allclose(np.sum(b["rbwa_weights"], axis=1), 1)
    assert b["batch_count"] == 15 and b["batch_size"] == 10
    for lane in ["bb_crc", "rbwa_crc"]:
        values = b[lane]["targets"]["0.1"]["grid"]
        assert all(r["upper"] >= 1 / 16 for r in values)
        assert values[-1]["upper"] == pytest.approx(1 / 16)
    bad = m.calibrate(p, np.ones(150, dtype=int), cuts, p)
    assert bad["fst_cp"]["targets"]["0.1"]["threshold"] is None
    assert bad["ecrc_and_slice"]["kotte"]["abstention_floor"]["0.1"] == 1.0
    assert (
        m.calibrate(np.ones(150), z, [0.0], p)["fst_cp"]["targets"]["0.1"]["grid"][0]["cp_upper"]
        is None
    )
    with pytest.raises(ValueError, match="calibration"):
        m.calibrate(p[:-1], z, cuts, p)


def test_bcea_partition():
    """SCENARIO-V850-SUMM-STATIC-3: keep all three actions disjoint and bounded."""
    actions = m.bcea_actions(np.linspace(0, 1, 100), 0.1, 0.4)
    assert set(a["action"] for a in actions) == {"accept", "abstain", "escalate_evidence"}
    assert sum(a["action"] == "escalate_evidence" for a in actions) == 20
    assert len(m.bcea_actions(np.array([0.5]), None, 1.0)) == 1
    assert all(0 <= a["confidence"] <= 1 for a in actions)


def test_seal_replay(work, fitted, tmp_path, monkeypatch):
    """REQ-V850-SUMM-STATIC-4: reject rehashed evidence and aggregate drift."""
    clock = clock_state()
    m.mark(clock, "fit")
    with pytest.raises(ValueError, match="duplicate"):
        m.mark(clock, "fit")
    refs = m.seal(work, fitted, tmp_path, clock)
    checks = [dict(name=n, passed=True) for n in m.REQUIRED]
    cov = dict(percent_covered=100.0, missing=0, excluded=0)
    health = dict(ran=[], failed=["old"], timeouts=["old"], affects_gate=False)
    value = m.build(work, fitted, refs, checks, cov, health, "20261211", clock)
    assert value["ragtruth_summary_static_predictions_ready_score"] == 1
    assert value["verdict_class"] == "positive" and value["item_arm_count"] == 28
    assert value["test_label_access_count"] == 0 and value["evaluator_vault_opened"] is False
    assert value["per_unit_rows"][0]["primary_probability"] >= 0
    assert value["health_run"] == health
    assert m.ready(fitted, checks[:-1], cov) == 0
    assert m.ready(fitted, checks, dict(cov, missing=1)) == 0
    candidate = tmp_path / "candidate.json"
    publish(candidate, value)
    saved = json.loads(candidate.read_bytes())
    checksum = saved.pop("reproducibility_checksum")
    assert checksum == canonical_hash(saved)
    assert checksum.startswith("sha256:") and len(checksum) == 71
    assert type(saved["random_seed"]) is int and saved["random_seed"] == 10098
    monkeypatch.setattr(m, "fit", lambda *a: fitted)
    assert m.replay(candidate)["passed"]
    head_path = Path(refs["fitted_heads_reference"]["path"])
    original = head_path.read_bytes()
    changed = json.loads(original)
    changed["heads"][m.PRIMARY]["bias"] += 1
    publish(head_path, changed)
    saved["fitted_heads_reference"] = m.ref(head_path)
    publish(candidate, saved)
    assert not m.replay(candidate)["passed"]
    head_path.write_bytes(original)
    saved["fitted_heads_reference"] = refs["fitted_heads_reference"]
    saved["item_arm_count"] = 27
    publish(candidate, saved)
    assert not m.replay(candidate)["passed"]
    candidate.write_text("{}")
    assert not m.replay(candidate)["passed"]
    assert m.main(["--verify", str(candidate)]) == 1
    m.heartbeat(Mock(wait=Mock(side_effect=[False, True])), clock_state())


def test_outside_checkout(work, fitted, tmp_path):
    """SCENARIO-V850-SUMM-STATIC-4: cold replay must work outside this checkout."""
    clock = clock_state()
    refs = m.seal(work, fitted, tmp_path, clock)
    cov = dict(percent_covered=100.0, missing=0, excluded=0)
    checks = [dict(name=n, passed=True) for n in m.REQUIRED]
    candidate = tmp_path / "candidate.json"
    publish(
        candidate,
        m.build(work, fitted, refs, checks, cov, dict(affects_gate=False), "20261211", clock),
    )
    from carnot.reporting.pad512_runtime_runner_9774 import command

    result = command(
        "cold_replay_test",
        [
            "env",
            "--unset=PYTHONPATH",
            "--chdir=/tmp",
            str(m.ROOT / ".venv/bin/python"),
            "-u",
            str(m.ROOT / m.CLI),
            "--verify",
            str(candidate),
        ],
        tmp_path / "cold",
        300,
    )
    assert result["passed"], Path(result["stdout_reference"]["path"]).read_text()


def test_qualification(tmp_path, monkeypatch):
    """REQ-V850-SUMM-STATIC-5: inventory consumers and measure every owned statement."""
    calls = []
    consumer = "tests/python/test_consumer.py"
    monkeypatch.setattr(m, "code_importers", lambda *a: [consumer])
    monkeypatch.setattr(
        m,
        "command",
        lambda name, argv, *a: calls.append((name, argv)) or dict(name=name, passed=True),
    )
    fake = Mock()
    fake.analysis2.return_value = ("file", [1, 2], [], [], "")
    monkeypatch.setattr(m, "Coverage", lambda **k: fake)
    checks, cov = m.qualify(tmp_path, clock_state())
    assert cov["percent_covered"] == 100.0 and cov["missing"] == cov["excluded"] == 0
    assert all(c["passed"] for c in checks)
    assert consumer in next(argv for name, argv in calls if name == "owned_pytest")
    assert "--strict" in next(argv for name, argv in calls if name == "mypy")
    fake.analysis2.return_value = ("file", [1, 2], [1], [2], "")
    assert m.qualify(tmp_path, clock_state())[1]["percent_covered"] == 50.0


def test_artifact_checks_and_health(tmp_path, monkeypatch):
    """REQ-V850-SUMM-STATIC-5: parse verifier reports and preserve health failures."""
    out = tmp_path / "stdout.json"
    out.write_text(json.dumps(dict(reports=[dict(loaded=True, max_severity=-1, flags=[])])))

    def cmd(name, *args):
        return dict(
            name=name,
            passed=True,
            exit_code=0,
            timed_out=False,
            wall_time_s=1.0,
            argv=list(args[0]),
            stdout_reference=dict(path=str(out)),
            stderr_reference=dict(path=str(out)),
        )

    monkeypatch.setattr(m, "command", cmd)
    assert all(c["passed"] for c in m.run_checks(tmp_path / "x", tmp_path, clock_state()))
    out.write_text("{}")
    assert not m.run_checks(tmp_path / "x", tmp_path, clock_state())[0]["passed"]
    health = m.health_run(tmp_path)
    assert health["affects_gate"] is False and len(health["ran"]) == 2


def test_main_and_entry(work, fitted, tmp_path, monkeypatch):
    """REQ-V850-SUMM-STATIC-6: run publication and the direct script entry."""
    monkeypatch.setattr(m, "source", lambda *a: work)
    monkeypatch.setattr(m, "fit", lambda *a: fitted)
    monkeypatch.setattr(
        m,
        "qualify",
        lambda *a: (
            [dict(name=n, passed=True) for n in m.REQUIRED if n not in m.QA],
            dict(percent_covered=100.0, missing=0, excluded=0),
        ),
    )
    monkeypatch.setattr(m, "command", lambda name, *a: dict(name=name, passed=True))
    monkeypatch.setattr(m, "run_checks", lambda *a: [dict(name=n, passed=True) for n in m.QA[1:]])
    monkeypatch.setattr(m, "health_run", lambda *a: dict(affects_gate=False))
    output = tmp_path / "result.json"
    assert m.main(["--output", str(output)]) == 0
    value = json.loads(output.read_bytes())
    assert value["owned_statement_coverage"]["percent_covered"] == 100.0
    assert m.main(["--verify", str(output)]) == 0
    monkeypatch.setattr(m, "main", lambda **k: 0)
    monkeypatch.setattr(sys, "argv", [m.CLI])
    with pytest.raises(SystemExit) as exit_info:
        runpy.run_path(str(m.ROOT / m.CLI), run_name="__main__")
    assert exit_info.value.code == 0


def test_severity_and_token_policies(work, fitted):
    """REQ-V850-SUMM-STATIC-3: check severity, UTF-8 spans and all FDR lanes."""
    assert len(fitted["token_heads"]) == 4
    assert len(fitted["token_predictions"]) == 510
    for head in fitted["token_heads"].values():
        assert head["fit_role"] == "TRAIN180"
        assert head["training_context_count"] == 180
    gold = m.authorized_annotations(work["rows"][180:330], work["vault"])
    weights = m.severity_weights(gold)
    assert set(weights) <= {0.0, 1.0, 2.0}
    assert 1 in weights and 2 in weights
    for arm, policy in fitted["policies"].items():
        assert policy["ctrc"]["loss_range"] == [0, 2]
        assert policy["ctrc"]["severity_weights"] == {"Evident": 2.0, "Subtle": 1.0}
        for row in policy["ctrc"]["targets"]["0.1"]["grid"]:
            assert row["upper"] >= row["l_statistic"]
        assert policy["cfc_pac"]["calibration_role"] == "CAL150"
        assert policy["caelum"]["calibration_role"] == "CAL150"
        assert policy["caelum"]["lambda_selection_role"] == "TRAIN180"
        assert len(policy["cfc_pac"]["groups"]) == 3
    for policy in fitted["token_policies"].values():
        assert policy["null_context_count"] == 75
        assert policy["randomization_seed"] == 10098
        assert all(k in policy for k in ["discrete", "smoothed", "betting_ebh"])
    assert m.smoothed_p([1, 1], [1, 1], ["a", "b"]) == m.smoothed_p([1, 1], [1, 1], ["a", "b"])
    assert len(set(m.smoothed_p([1, 1], [1, 1], ["a", "b"]))) == 2
    with pytest.raises(ValueError, match="smoothing"):
        m.smoothed_p([], [1], ["a"])
    with pytest.raises(ValueError, match="severity"):
        m.severity_weights([dict(label=1, severity_tags=["Unknown"])])
    from carnot.reporting.readme_prospective_energy_9907 import token_labels

    assert token_labels(
        dict(answer="éa"), dict(answer_byte_offsets=[[0, 2], [2, 3]]), [dict(start=0, end=1)]
    ).tolist() == [1, 0]


def test_annotation_integrity(work, monkeypatch):
    """SCENARIO-V850-SUMM-STATIC-1: authorize IDs before annotation decoding."""
    rows = deepcopy(work["rows"][:1])
    rows[0]["answer"] = "changed"
    with pytest.raises(ValueError, match="authorization"):
        m.authorized_annotations(rows, work["vault"])
    with pytest.raises(ValueError, match="forbidden"):
        m.authorized_annotations(work["rows"][:1] * 2, work["vault"])
    original = m.decode_record
    seen = []

    def decode(line):
        row = original(line)
        seen.append(row["id"])
        return row

    monkeypatch.setattr(m, "decode_record", decode)
    gold = m.authorized_annotations(work["rows"][:180], work["vault"])
    assert len(gold) == 180 and set(seen) == {r["source_row_id"] for r in work["rows"][:180]}
    assert not set(seen) & {r["source_row_id"] for r in work["rows"][330:]}


def test_primary_size_and_gate_policy(work, fitted, tmp_path):
    """REQ-V850-SUMM-STATIC-6: retain exact schema and independent health."""
    clock = clock_state()
    refs = m.seal(work, fitted, tmp_path, clock)
    checks = [dict(name=n, passed=True) for n in m.REQUIRED]
    cov = dict(percent_covered=100.0, missing=0, excluded=0)
    a = m.build(
        work, fitted, refs, checks, cov, dict(affects_gate=False, failed=["old"]), "20261211", clock
    )
    assert len(json.dumps(a).encode()) < 10_000_000
    assert a["item_arm_count"] == 28 and a["token_arm_count"] == 4
    assert a["evaluator_vault_unopened"] is True and a["generated_tokens"] == 0
    assert a["gate_policy"] == "current_milestone_only_v1"
    assert a["owned_statement_coverage"]["percent_covered"] == 100.0
    assert m.ready(fitted, [], cov) == 0


def test_score_and_scope():
    """REQ-V850-SUMM-STATIC-3: test generalized e-values and judge risk cuts."""
    p = np.linspace(0.01, 0.99, 150)
    loss = np.zeros(150)
    result = m.selective_policies(p, loss, p, [0.25, 0.7], loss)
    score = result["score"]
    expected = 151 * np.exp(-4 * p) / np.exp(-4 * p)
    assert np.allclose(score["generalized_evalues"], expected)
    assert score["loss_range"] == [0, 1]
    assert score["calibration_role"] == "CAL150"
    assert score["target_certificate_claimed"] is False
    scope = result["scope"]
    assert scope["targets"]["0.1"]["threshold"] == 0.7
    assert all(
        r["linearized_sum"] <= -1
        for r in scope["targets"]["0.1"]["grid"]
        if r["accepted_count"] >= 10
    )
    failed = m.selective_policies(p, np.ones(150), p, [0.0], np.ones(150))
    assert failed["scope"]["targets"]["0.1"]["threshold"] is None
    for alpha, lane in score["targets"].items():
        assert float(alpha) in m.ALPHAS and "test_ebh" in lane


def test_direct_helper_imports():
    """REQ-V850-SUMM-STATIC-5: helpers come from their defining modules."""
    import ast
    import importlib

    tree = ast.parse((m.ROOT / m.OWNED[0]).read_text())
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom) and (node.module or "").startswith("carnot."):
            source = importlib.import_module(node.module)
            definitions = ast.parse(Path(source.__file__).read_text())
            defined = {
                item.name
                for item in definitions.body
                if isinstance(item, (ast.FunctionDef, ast.ClassDef))
            }
            for alias in node.names:
                helper = getattr(source, alias.name)
                if callable(helper):
                    assert alias.name in defined


def test_critical_head_and_policy_manifest(fitted):
    """REQ-V850-SUMM-STATIC-2: fit the admitted critical-token proxy."""
    head = fitted["token_heads"]["token_critical_attribution"]
    assert "critical_token_attribution" in head["features"]
    assert head["citation"] == "https://arxiv.org/abs/2612.12952"
    assert head["training_context_count"] == 180
    for policy in fitted["policies"].values():
        assert "score" in policy and "scope" in policy
        assert policy["scope"]["bidirectional_judge_run"] is False
