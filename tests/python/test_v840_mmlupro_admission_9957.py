"""REQ-REPORT-9957: custody, matched diagnostics and measured publication gates."""

from collections import Counter
from copy import deepcopy
import json
from pathlib import Path
import runpy
import threading

import numpy as np
import pytest

from carnot.reporting import mmlupro_admission_9957 as c
from carnot.reporting import mmlupro_logits_a_9954 as archived_a
from carnot.reporting import mmlupro_logits_c_9956 as archived_c


@pytest.fixture
def evidence(tmp_path, monkeypatch):
    """Use real tiny archives and both retained schemas without an evaluator vault."""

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
            item_id=f"mmlupro:{i}",
            question_id=i,
            role="TRAIN360" if i < 360 else "CAL240" if i < 600 else "TEST300",
            shard_id="ABC"[i // 300],
            domain=c.DOMAINS[i % 8],
            src_family="fixture",
            conditional_prompt=f"Question {i}\nCandidate Answer:\naé",
            unconditional_prompt="Candidate Answer:\naé",
            answer_text="aé",
            token_counts=dict(answer=2, conditional=3, unconditional=3),
            answer_token_span=dict(conditional=[1, 3], unconditional=[1, 3]),
            answer_char_len=2,
            question_char_len=10,
        )
        for i in range(900)
    ]
    public_ref = save("public_roster.json", dict(rows=roster))
    monkeypatch.setattr(c, "PUBLIC_PIN", public_ref["sha256"])
    authority = dict(
        experiment_id=9940,
        task_id="exp9940-mmlupro-cohort-authority",
        milestone="2026.12.839",
        public_roster_reference=public_ref,
        public_roster_contains_no_labels=True,
        roles_sealed_timestamp_ns=1,
        label_materialization_timestamp_ns=2,
        prior_exposure_overlap_count=0,
        role_seal_reference=save(
            "seal.json",
            dict(public_roster_sha256=public_ref["sha256"], roles_sealed_timestamp_ns=1),
        ),
        target_model=dict(hf_id=c.MODEL_ID, sha256=c.MODEL_HASH, inference_invoked=False),
        evaluator_labels_reference=dict(
            path=str(tmp_path / "evaluator_labels.json"), sha256="never"
        ),
    )
    config = dict(pad_length=512, generated_tokens=0)
    artifacts = {9940: authority}
    for index, letter in enumerate("ABC"):
        collector = archived_c if index == 2 else archived_a
        value = collector.features(z, u, [1, 2])
        prepared, rows, traces = [], [], []
        for order in range(300 * index, 300 * (index + 1)):
            row = dict(
                roster[order],
                selection_order=order,
                answer_start=1,
                answer_end=3,
                answer_start_uncond=1,
                answer_end_uncond=3,
            )
            if index < 2:
                row.update(tokens_cond=[0, 1, 2], tokens_uncond=[3, 1, 2])
            prepared.append(row)
            rows.append(
                dict(
                    item_id=row["item_id"],
                    selection_order=order,
                    status="completed",
                    token_ids=[1, 2],
                    features=deepcopy(value),
                    conditional_sha256=c.base.tensor_hash(z),
                    unconditional_sha256=c.base.tensor_hash(u),
                )
            )
            traces.append(collector.trace(row, [1, 2], [[0, 1], [1, 3]], value))
        pairs = [
            dict(
                item_id=r["item_id"],
                selection_order=r["selection_order"],
                conditional=refs[0],
                unconditional=refs[1],
            )
            for r in rows[::10]
        ]
        work = dict(roster=prepared, config=config, source_references=[public_ref])
        work["binding"] = c.canonical_hash(work)
        artifacts[9954 + index] = dict(
            experiment_id=9954 + index,
            task_id=f"exp{9954 + index}-mmlupro-logits-{letter.lower()}",
            milestone=c.MILESTONE,
            target_model=dict(hf_id=c.MODEL_ID, sha256=c.MODEL_HASH),
            label_access_count=0,
            generated_tokens=0,
            item_count=300,
            raw_pair_count=30,
            spot_check_max_abs_logit_error=0.0,
            qualified_runtime_config_pad512=config,
            work_reference=save(f"work-{letter}.json", work),
            shard_features_reference=save(
                f"features-{letter}.json", dict(feature_names=c.FEATURE_NAMES, rows=rows)
            ),
            raw_pairs_manifest_reference=save(f"raw-{letter}.json", dict(rows=pairs)),
            token_traces_reference=save(
                f"traces-{letter}.json",
                dict(
                    offset_basis="half-open UTF-8 claim bytes"
                    if index == 2
                    else "half-open UTF-8 answer bytes",
                    rows=traces,
                ),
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


def qualified():
    return [dict(name=n, passed=True) for n in c.REQUIRED], dict(percent_covered=100.0, excluded=0)


def test_cold_parity_and_matched_features(evidence):
    """REQ-REPORT-9957-RECOMPUTE / REQ-REPORT-9957-FEATURES."""
    work, z, u = evidence
    for schema, collector in [("AB", archived_a), ("C", archived_c)]:
        assert (
            c.reference.difference(
                c.features(z, u, [1, 2], schema), collector.features(z, u, [1, 2])
            )
            <= 1e-12
        )
    data = c.admit(work)
    assert len(data["rows"]) == 900 and len(data["recompute_rows"]) == 90
    assert data["max_abs_recompute_diff"] <= 1e-12
    assert data["max_abs_token_recompute_diff"] <= 1e-12
    trace = dict(
        free_energy_cond_t=[1.0, 3.0, 7.0],
        top1_top2_margin_cond_t=[4.0, 5.0, 6.0],
        spilled_energy_cond_t=[-1.0, 2.0, -3.0],
        delta_E_tok_ctx_t=[2.0, 4.0, 8.0],
        nll_cond_t=[1.0, 3.0, 7.0],
        entropy_cond_t=[4.0, 5.0, 6.0],
        nll_uncond_t=[-1.0, -1.0, -1.0],
    )
    head = c.semantic(trace)
    assert all(len(v) == 7 for v in head.values())
    energy, prob = head.values()
    assert energy[:4] == pytest.approx([7.0, 6.0, 2.0, 2.9])
    assert energy[4:6] == pytest.approx([3.0, np.std([2.0, 2.0, 5.0])])
    assert energy[-1] == prob[-1] == np.std([1.0, 3.0, 7.0])
    assert c.semantic({k: [v[0]] for k, v in trace.items()})["semantic_residual_energy"][-1] == 0.0
    assert c.residual(np.array([2.0, 4.0, 8.0])).tolist() == [2.0, 2.0, 5.0]


@pytest.mark.parametrize(
    "mutation",
    ["duplicate", "missing", "tokens", "trace", "bytes", "raw", "feature", "nan", "inf", "role"],
)
def test_admission_tamper(evidence, mutation):
    """SCENARIO-REPORT-9957-CUSTODY: fail closed on malformed retained evidence."""
    work, _, _ = evidence
    w = deepcopy(work)
    row = w["shards"][0]["features"]["rows"][0]
    trace = w["shards"][0]["traces"]["rows"][0]
    if mutation == "duplicate":
        w["public"][300]["question_id"] = w["public"][0]["question_id"]
    elif mutation == "missing":
        w["shards"][0]["features"]["rows"].pop()
    elif mutation == "tokens":
        row["token_ids"][0] = 0
    elif mutation == "trace":
        trace["entropy_uncond_t"][0] += 1
    elif mutation == "bytes":
        trace["answer_byte_offsets"][0][0] = 1
    elif mutation == "raw":
        w["shards"][0]["raw"]["rows"].pop()
    elif mutation == "feature":
        row["features"]["energy_donor"][0] += 1
    elif mutation == "role":
        w["public"][0]["role"] = "TEST300"
    else:
        trace["nll_cond_t"][0] = float(mutation)
    with pytest.raises(ValueError):
        c.admit(w)


def test_label_rejection(tmp_path, tmp_path_factory):
    """REQ-REPORT-9957-CUSTODY: reject labels and symlinks before hashing."""
    vault = tmp_path / "evaluator_labels.json"
    with pytest.raises(ValueError, match="label"):
        c.base.read(dict(path=str(vault), sha256="never"))
    link = tmp_path / "innocent.json"
    link.symlink_to(vault)
    with pytest.raises(ValueError, match="label"):
        c.base.read(dict(path=str(link), sha256="never"))
    clean = tmp_path_factory.mktemp("custody") / "public.json"
    clean.write_text("{}")
    with pytest.raises(ValueError, match="hash_drift"):
        c.base.read(dict(path=str(clean), sha256="wrong"))


@pytest.mark.parametrize(
    "severity,code,flags,expected",
    [
        (-1, 0, [], True),
        (0, 1, [dict(severity="info")], True),
        (1, 1, [dict(severity="warn")], False),
        (2, 2, [dict(severity="critical")], False),
        (0, 0, [dict(severity="warn")], False),
        (-1, 73, [], False),
    ],
)
def test_verifier_predicate(tmp_path, severity, code, flags, expected):
    """SCENARIO-REPORT-9957-VERIFIER: clean and info-only pass before publishing."""
    path = tmp_path / "verifier.json"
    c.atomic_json(path, dict(reports=[dict(loaded=True, max_severity=severity, flags=flags)]))
    result = dict(exit_code=code, timed_out=False, stdout_reference=c.base.ref(path))
    assert c.verifier_check(deepcopy(result))["passed"] is expected
    result["timed_out"] = True
    assert not c.verifier_check(result)["passed"]


@pytest.mark.parametrize("content", ["{}", '{"reports": []}', '{"reports": [null]}', "not json"])
def test_verifier_malformed(tmp_path, content):
    """REQ-REPORT-9957-GATES: missing or broken reports cannot certify readiness."""
    path = tmp_path / "report.json"
    path.write_text(content)
    assert not c.verifier_check(
        dict(exit_code=0, timed_out=False, stdout_reference=dict(path=str(path)))
    )["passed"]


def test_identity_views_replay(evidence, tmp_path):
    """SCENARIO-REPORT-9957-PUBLICATION / SCENARIO-REPORT-9957-REPLAY."""
    work, _, _ = evidence
    data = c.admit(work)
    clock = c.clock_state()
    c.mark(clock, "custody")
    c.mark(clock, "admission")
    with pytest.raises(ValueError, match="duplicate_phase"):
        c.mark(clock, "admission")
    c.serialize_views(work, data, tmp_path / "views", clock)
    checks, cov = qualified()
    health = dict(
        ran=[], passed=[], failed=["historical"], timeouts=[], wall_time_s=0.0, affects_gate=False
    )
    value = c.build(work, data, checks, cov, health, tmp_path, "20261208", clock)
    assert type(value["experiment_id"]) is int and value["experiment_id"] == 9957
    assert value["task_id"] == "exp9957-mmlupro-admission"
    assert value["milestone"] == "2026.12.840"
    assert value["mmlupro_admission_ready_score"] == 1
    assert value["label_access_count"] == 0
    assert [len(data["static_views"][r]["rows"]) for r in c.ROLES] == [360, 240, 300]
    stream = data["stream360"]["blocks"]
    assert [len(b["rows"]) for b in stream] == [30] * 12
    assert len({r["item_id"] for b in stream for r in b["rows"]}) == 360
    for b in stream:
        counts = Counter(r["domain"] for r in b["rows"])
        assert set(counts) == set(c.DOMAINS) and set(counts.values()) <= {3, 4}
        assert b["fit_blocks"] == list(range(b["block_id"]))
        assert all(r["role"] == "TRAIN360" for r in b["rows"])
    path = tmp_path / "candidate.json"
    c.base.publish(path, value)
    assert c.replay(path)["passed"]
    for mutation in ["item_count", "identity", "phase", "sidecar"]:
        bad = deepcopy(value)
        if mutation == "item_count":
            bad["item_count"] = 899
        elif mutation == "identity":
            bad["experiment_id"] = 9957.0
        elif mutation == "phase":
            bad["phase_timings_s"]["admission"]["start_s"] += 1
        else:
            receipt = bad["stream360_reference"]
            sidecar = c.base.read(receipt)
            sidecar["blocks"][0]["rows"][0]["features"]["semantic_residual_energy"][0] += 1
            altered = tmp_path / "altered.json"
            c.atomic_json(altered, sidecar)
            bad["stream360_reference"] = c.base.ref(altered)
        c.base.publish(path, bad)
        assert not c.replay(path)["passed"]
    c.atomic_json(path, {})
    assert not c.replay(path)["passed"]
    for missing in [
        checks[:-1],
        checks + checks[:1],
        [dict(name=n, passed=False) for n in c.REQUIRED],
    ]:
        assert c.ready(data, missing, cov) == 0
    assert c.ready(data, checks, dict(percent_covered=99.0, excluded=0)) == 0
    assert c.ready(data, checks, dict(percent_covered=100.0, excluded=1)) == 0
    assert (
        c.build(work, data, [], cov, health, tmp_path, "20261208", clock)["verdict_class"]
        == "disqualified"
    )


def test_source_identity_tamper(evidence, tmp_path, monkeypatch):
    """REQ-REPORT-9957-CUSTODY: new hashes do not override typed identities."""
    path, _ = c.PINS[9954]
    value = json.loads(Path(path).read_bytes())
    value["experiment_id"] = 9954.0
    c.atomic_json(Path(path), value)
    monkeypatch.setitem(c.PINS, 9954, (path, c.base.ref(Path(path))["sha256"]))
    with pytest.raises(ValueError, match="identity"):
        c.source(tmp_path)


def test_qualify_and_importers(tmp_path, monkeypatch):
    """REQ-REPORT-9957-GATES: inspect AST importers and measure all owned statements."""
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


def test_runner_and_cli(evidence, tmp_path, monkeypatch):
    """REQ-REPORT-9957-GATES: private gates run before bounded health and publication."""
    work, _, _ = evidence
    data = c.admit(work)
    checks, cov = qualified()
    monkeypatch.setattr(c, "source", lambda root: work)
    monkeypatch.setattr(c, "admit", lambda work: data)
    monkeypatch.setattr(c, "qualify", lambda raw: (deepcopy(checks[:7]), cov))
    events = []

    def command(name, argv, raw, timeout):
        events.append(name)
        out = raw / "report.json"
        c.atomic_json(out, dict(reports=[dict(loaded=True, max_severity=-1, flags=[])]))
        return dict(
            name=name, passed=True, exit_code=0, timed_out=False, stdout_reference=c.base.ref(out)
        )

    def health(raw):
        assert events[-3:] == c.QA_NAMES
        events.append("health")
        return dict(
            ran=[], passed=[], failed=["old"], timeouts=["old"], wall_time_s=0.0, affects_gate=False
        )

    monkeypatch.setattr(c, "command", command)
    monkeypatch.setattr(c, "health_run", health)
    output = tmp_path / "out.json"
    assert c.main(["--date", "20261208", "--output", str(output)]) == 0
    assert events[-1] == "health"
    assert json.loads(output.read_bytes())["mmlupro_admission_ready_score"] == 1
    monkeypatch.setattr(c, "replay", lambda path: dict(passed=True))
    assert c.main(["--verify", str(output)]) == 0
    with pytest.raises(SystemExit):
        c.main(["--date", "wrong"])
    monkeypatch.setattr(c, "main", lambda: 0)
    with pytest.raises(SystemExit) as result:
        runpy.run_path(str(c.ROOT / c.CLI), run_name="__main__")
    assert result.value.code == 0
    runpy.run_path(str(c.ROOT / c.CLI), run_name="imported")


def test_heartbeat(capsys):
    """REQ-REPORT-9957-PUBLICATION: native calls remain observable."""

    class Stop:
        count = 0

        def wait(self, seconds):
            self.count += 1
            return self.count > 1

    c.heartbeat(Stop(), c.clock_state())
    assert "heartbeat" in capsys.readouterr().out
