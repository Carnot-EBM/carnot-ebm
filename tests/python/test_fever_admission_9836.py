"""REQ-REPORT-9836-AUTH/RAW/PUBLICATION/GATES: sealed qa admission."""

from copy import deepcopy
import json
from pathlib import Path
import runpy
import sys

import numpy as np
import pytest
from test_halueval_admission_9788 import reference_features

from carnot.reporting import fever_admission_9836 as c


@pytest.fixture
def evidence(tmp_path, monkeypatch):
    """Small independent logits retain all 900 identities and 90 designated pairs."""

    def save(name, value):
        path = tmp_path / name
        c.base.atomic_json(path, value)
        return c.base.ref(path)

    z = np.array([[1, 2, 3, -1], [2, -2, 1, 3]], dtype=np.float32)
    u = np.array([[0, 2, -1, 3], [-1, 1, 3, 2]], dtype=np.float32)
    refs = []
    for name, value in [("conditional", z), ("unconditional", u)]:
        path = tmp_path / (name + ".npy")
        np.save(path, value)
        refs.append(c.base.ref(path))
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
    protocol["online"] = dict(
        stream="TRAIN450 only, blocks of30 ordered by answer_token_count then selection_order"
    )
    roster = [
        dict(
            item_id=f"fever/gold:{i}",
            source_row_id=str(i),
            selection_order=i,
            static_role="TRAIN450" if i < 450 else "CAL150" if i < 600 else "TEST300",
            shard="abc"[i // 300],
            answer_start=1,
            answer_end=3,
            answer_start_uncond=1,
            answer_end_uncond=3,
            answer_token_count=2,
            tokens_cond=[0, 1, 2, 0],
            tokens_uncond=[3, 1, 2, 0],
            total_tokens_cond=4,
            total_tokens_uncond=4,
        )
        for i in range(900)
    ]
    authority = dict(
        fever_cohort_authority_ready_score=1,
        preregistered_protocol=protocol,
        public_roster_reference=save("public.json", dict(rows=roster)),
        evaluator_labels_reference=dict(path="/never/evaluator_labels.json"),
    )
    for i, letter in enumerate("abc"):
        authority[f"shard_{letter}_reference"] = save(
            f"shard-{letter}.json", dict(rows=roster[300 * i : 300 * (i + 1)])
        )
    authority["seal_reference"] = save(
        "seal.json",
        dict(
            **{
                k: v
                for k, v in authority.items()
                if k == "public_roster_reference" or k.startswith("shard_")
            },
            protocol_reference=save("protocol.json", protocol),
        ),
    )
    artifacts = {
        9774: dict(
            pad512_runtime_ready_score=1,
            dual_pass_isolation_ready_score=1,
            qualified_runtime_config_pad512=cfg,
        ),
        9830: authority,
    }
    for i, letter in enumerate("abc"):
        rows = [
            dict(
                item_id=r["item_id"],
                selection_order=j,
                source_selection_order=r["selection_order"],
                token_ids=[1, 2],
                status="completed",
                conditional_sha256=c.base.tensor_hash(z),
                unconditional_sha256=c.base.tensor_hash(u),
                features={
                    k: [float(x) for x in v] for k, v in reference_features(z, u, [1, 2]).items()
                },
            )
            for j, r in enumerate(roster[i * 300 : (i + 1) * 300])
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
        work = dict(config=cfg, protocol=protocol, roster=roster[i * 300 : (i + 1) * 300])
        work["binding"] = c.base.canonical_hash(work)
        artifacts[9831 + i] = dict(
            qualified_runtime_config_pad512=cfg,
            selected_rung_id=c.base.RUNG,
            **{f"fever_logits_{letter}_ready_score": 1},
            label_access_count=0,
            spot_check_max_abs_logit_error=0.0,
            generated_tokens=0,
            execution_mode="single_pass",
            work_reference=save(f"work{i}.json", work),
            shard_feature_table_reference=save(
                f"features{i}.json",
                dict(binding=work["binding"], feature_names=c.base.NAMES, rows=rows),
            ),
            raw_pair_manifest_reference=save(f"raw{i}.json", dict(rows=pairs)),
            runtime_reference=save(
                f"runtime{i}.json", dict(rows=rows, raw_pairs=pairs, error=None)
            ),
        )
    pins = {n: save(f"artifact{n}.json", a) for n, a in artifacts.items()}
    retained = []
    for n in [9830, 9831, 9832, 9833]:
        fields = (
            [
                "seal_reference",
                "public_roster_reference",
                "shard_a_reference",
                "shard_b_reference",
                "shard_c_reference",
            ]
            if n == 9830
            else [
                "runtime_reference",
                "shard_feature_table_reference",
                "raw_pair_manifest_reference",
            ]
        )
        retained.append(
            dict(experiment_id=n, reference=pins[n], sidecars=[artifacts[n][f] for f in fields])
        )
    contract = dict(
        contract_ready_score=0,
        retained_assets=retained,
        v830_all_fever_shards_retained_score=1,
        v830_fever_cohort_retained_score=1,
        **{f"retained_exp{n}_reference": r for n, r in pins.items()},
    )
    pins[9835] = save("contract.json", contract)
    monkeypatch.setattr(
        c, "PINS", {n: (Path(r["path"]).name, r["sha256"]) for n, r in pins.items()}
    )
    return tmp_path


def checks():
    return [dict(name=k, passed=True) for k in c.REQUIRED]


def test_admission(evidence, monkeypatch):
    """SCENARIO-REPORT-9836-AUTH/RAW: every file open remains label-blind."""
    original = Path.open

    def guard(path, *args, **kwargs):
        assert "evaluator_labels" not in str(path)
        return original(path, *args, **kwargs)

    monkeypatch.setattr(Path, "open", guard)
    work = c.source(evidence)
    data = c.admit(work)
    assert len(data["rows"]) == 900 and len(data["recompute_rows"]) == 90
    assert len(data["shard_rows"]) == 3
    assert data["max_abs_recompute_diff"] <= 1e-12
    assert [len(x) for x in data["static"]["splits"].values()] == [450, 150, 300]
    online = data["online"]
    assert len(online["blocks"]) == 15 and all(len(b) == 30 for b in online["blocks"])
    assert len(online["calibration"]) == 150 and len(online["test"]) == 300
    assert [r["selection_order"] for b in online["blocks"] for r in b] == list(range(450))
    with pytest.raises(ValueError, match="label"):
        c.authenticate(dict(path="/never/evaluator_labels.json", sha256="bad"))


def test_sealed_protocol_metadata(evidence):
    """SCENARIO-REPORT-9836-AUTH: metadata is separate from preregistered formulas."""
    work = c.source(evidence)
    authority = c.base.read(dict(path=str(evidence / c.PINS[9830][0]), sha256=c.PINS[9830][1]))
    seal = c.base.read(authority["seal_reference"])
    protocol_ref = seal["protocol_reference"]
    protocol = c.base.read(protocol_ref)
    # The fixture updates the sealed bytes, while retaining the expected formula content.
    protocol.update(gate_policy=c.POLICY, phase_timings_s={"auth": 1.0}, runner_identity={"pid": 1})
    c.base.atomic_json(Path(protocol_ref["path"]), protocol)
    monkey = pytest.MonkeyPatch()
    original = c.base.read
    monkey.setattr(c.base, "read", lambda ref: protocol if ref == protocol_ref else original(ref))
    monkey.setattr(c, "authenticate", lambda ref: None if ref == protocol_ref else c.base.read(ref))
    try:
        assert c.source(evidence)["protocol"] == work["protocol"]
    finally:
        monkey.undo()


@pytest.mark.parametrize("number", [9835, 9830, 9831, 9832, 9833])
def test_source_hash_drift(evidence, number):
    """SCENARIO-REPORT-9836-AUTH: immutable artifact bytes are checked."""
    (evidence / c.PINS[number][0]).write_text("{}")
    with pytest.raises(ValueError):
        c.source(evidence)


@pytest.mark.parametrize("kind", ["retention", "seal", "runtime", "binding", "protocol"])
def test_rehashed_authority_drift(evidence, monkeypatch, kind):
    """SCENARIO-REPORT-9836-AUTH: nested bindings cannot be replaced by new hashes."""
    pins = dict(c.PINS)
    number = 9835 if kind == "retention" else 9830 if kind == "seal" else 9831
    path = evidence / pins[number][0]
    value = json.loads(path.read_bytes())
    if kind == "retention":
        value["v830_fever_cohort_retained_score"] = 0
    elif kind == "seal":
        value["public_roster_reference"] = value["shard_a_reference"]
    elif kind == "runtime":
        value["qualified_runtime_config_pad512"]["pad_length"] = 1
    else:
        field = "work_reference"
        side = Path(value[field]["path"])
        changed = json.loads(side.read_bytes())
        if kind == "binding":
            changed["binding"] = "bad"
        else:
            changed["protocol"] = {}
            changed["binding"] = c.base.canonical_hash(
                {k: v for k, v in changed.items() if k != "binding"}
            )
        c.base.atomic_json(side, changed)
        value[field] = c.base.ref(side)
    c.base.atomic_json(path, value)
    pins[number] = (path.name, c.base.ref(path)["sha256"])
    if number != 9835:
        contract_path = evidence / pins[9835][0]
        contract = json.loads(contract_path.read_bytes())
        contract[f"retained_exp{number}_reference"] = c.base.ref(path)
        for retained in contract["retained_assets"]:
            if retained["experiment_id"] == number:
                retained["reference"] = c.base.ref(path)
        c.base.atomic_json(contract_path, contract)
        pins[9835] = (contract_path.name, c.base.ref(contract_path)["sha256"])
    monkeypatch.setattr(c, "PINS", pins)
    with pytest.raises(ValueError):
        c.source(evidence)


@pytest.mark.parametrize(
    "mutation",
    [
        lambda w: w["public"]["rows"].pop(),
        lambda w: w["public"]["rows"][0].update(item_id=w["public"]["rows"][1]["item_id"]),
        lambda w: w["public"]["rows"][0].update(static_role="TEST300"),
        lambda w: w["shards"][0]["features"]["rows"][0]["features"]["raw_energy"].__setitem__(
            1, float("nan")
        ),
        lambda w: w["shards"][0]["features"]["rows"][0].update(token_ids=[2, 1]),
        lambda w: w["shards"][0]["raw"]["rows"].pop(),
        lambda w: w["shards"][0]["raw"]["rows"][0].update(item_id="bad"),
        lambda w: w["shards"][0]["features"]["rows"][0].update(conditional_sha256="bad"),
        lambda w: w["shards"][0]["features"]["rows"][0]["features"]["raw_energy"].__setitem__(
            1, 100.0
        ),
    ],
)
def test_admission_drift(evidence, mutation):
    """SCENARIO-REPORT-9836-RAW: identities, finite vectors and raw arithmetic bind."""
    work = c.source(evidence)
    mutation(work)
    with pytest.raises(ValueError):
        c.admit(work)


def test_build_replay(evidence):
    """SCENARIO-REPORT-9836-PUBLICATION/GATES: rehashed claims must match reductions."""
    work = c.source(evidence)
    data = c.admit(work)
    coverage = dict(percent_covered=100.0, excluded=0)
    assert c.ready(data, checks(), coverage) == 1
    for bad_checks, cov in [
        ([], coverage),
        ([dict(name="bad", passed=False)], coverage),
        (checks(), dict(percent_covered=99, excluded=0)),
        (checks(), dict(percent_covered=100, excluded=1)),
    ]:
        assert c.ready(data, bad_checks, cov) == 0
    value = c.build(
        work,
        data,
        checks(),
        coverage,
        dict(ran=[], failed=["historical"], affects_gate=False),
        evidence / "run",
        "20261205",
        0.001,
        dict(auth=0.001),
        1,
    )
    assert value["milestone"] == "2026.12.831"
    assert value["random_seed"] == 831836
    assert value["item_count"] == 900 and value["raw_pair_recompute_count"] == 90
    for key, field in c.VIEW_FIELDS.items():
        reference = value[field]
        assert Path(reference["path"]).name == c.VIEW_FILES[key]
        view = c.base.read(reference)
        assert view["phase_timings_s"] == value["phase_timings_s"]
        assert view["runner_identity"] == value["runner_identity"]
    assert value["MODEL_SPECS"] == [] and value["target_model"] == "not_applicable_no_model_load"
    assert value["fever_admission_ready_score"] == 1
    assert len(value["per_unit_rows"]) == 93
    assert value["current_work_receipts"][0]["invocation_counts"]["model_loads_completed"] == 0
    path = evidence / "result.json"
    c.base.publish(path, value)
    assert path.stat().st_size < 10_000_000
    assert c.replay(path)["passed"]
    for field, bad in [
        ("target_model", "bad"),
        ("label_access_count", 1),
        ("qualified_runtime_config_pad512", {}),
        ("admitted_question_count", 899),
        ("fever_admission_ready_score", 0),
        ("rows", []),
        ("item_count", 899),
        ("raw_pair_recompute_count", 89),
    ]:
        c.base.publish(path, dict(value, **{field: bad}))
        assert not c.replay(path)["passed"]
    c.base.atomic_json(path, dict(value, reproducibility_checksum="bad"))
    assert not c.replay(path)["passed"]
    c.base.publish(path, value)
    work_path = Path(value["work_reference"]["path"])
    altered = json.loads(work_path.read_bytes())
    altered["config"]["pad_length"] = 1
    c.base.atomic_json(work_path, altered)
    c.base.publish(path, dict(value, work_reference=c.base.ref(work_path)))
    assert not c.replay(path)["passed"]
    c.base.atomic_json(work_path, work)
    side = Path(value["online_stream_view_reference"]["path"])
    altered = json.loads(side.read_bytes())
    altered["blocks"].reverse()
    c.base.atomic_json(side, altered)
    c.base.publish(path, dict(value, online_stream_view_reference=c.base.ref(side)))
    assert not c.replay(path)["passed"]
    assert not c.replay(evidence / "absent.json")["passed"]


def test_raw_dtype(evidence):
    """SCENARIO-REPORT-9836-RAW: archived logits must retain float32 custody."""
    work = c.source(evidence)
    pair = work["shards"][0]["raw"]["rows"][0]
    path = Path(pair["conditional"]["path"])
    np.save(path, np.zeros((2, 4), dtype=np.float64))
    pair["conditional"] = c.base.ref(path)
    with pytest.raises(ValueError, match="dtype"):
        c.admit(work)


def test_qualify(tmp_path, monkeypatch):
    """SCENARIO-REPORT-9836-GATES: AST consumers and unexcluded coverage are mandatory."""
    observed = []

    def command(name, argv, raw, timeout):
        observed.append((name, argv, timeout))
        return dict(name=name, passed=True)

    class Cov:
        def __init__(self, **kwargs):
            pass

        def load(self):
            pass

        def analysis2(self, path):
            return path, [1], [], [], ""

    monkeypatch.setattr(c, "command", command)
    monkeypatch.setattr(c, "Coverage", Cov)
    monkeypatch.setattr(c, "code_importers", lambda *a: ["tests/python/test_old.py"])
    rows, coverage = c.qualify(tmp_path)
    assert coverage["percent_covered"] == 100
    assert "tests/python/test_old.py" in observed[0][1]
    assert next(r for r in rows if r["name"] == "ast_importers")["passed"]
    monkeypatch.setattr(Cov, "analysis2", lambda self, path: (path, [], [], [], ""))
    assert c.qualify(tmp_path)[1]["percent_covered"] == 0


@pytest.mark.parametrize("severity,expected", [("info", True), ("warning", False)])
def test_verifier(tmp_path, severity, expected):
    """SCENARIO-REPORT-9836-GATES: information passes; warnings fail closed."""
    path = tmp_path / "verifier.json"
    c.base.atomic_json(
        path, dict(reports=[dict(loaded=True, max_severity=0, flags=[dict(severity=severity)])])
    )
    result = c.verifier_check(dict(passed=True, timed_out=False, stdout_reference=c.base.ref(path)))
    assert result["passed"] == expected


def test_main(evidence, monkeypatch):
    """SCENARIO-REPORT-9836-PUBLICATION: qualify, independently check, then publish."""
    work = c.source(evidence)
    data = c.admit(work)
    monkeypatch.setattr(c, "source", lambda root: work)
    monkeypatch.setattr(c, "admit", lambda work: data)
    gates = [dict(name=k, passed=True) for k in c.REQUIRED if k not in c.QA_NAMES]
    monkeypatch.setattr(
        c, "qualify", lambda raw: (deepcopy(gates), dict(percent_covered=100, excluded=0))
    )
    monkeypatch.setattr(
        c,
        "health_run",
        lambda raw: dict(
            ran=[], passed=[], failed=["old"], timeouts=["old"], wall_time_s=1, affects_gate=False
        ),
    )

    def command(name, argv, raw, timeout):
        path = raw / "report.json"
        c.base.atomic_json(path, dict(reports=[dict(loaded=True, max_severity=-1, flags=[])]))
        return dict(name=name, passed=True, timed_out=False, stdout_reference=c.base.ref(path))

    monkeypatch.setattr(c, "command", command)
    path = evidence / "out.json"
    assert c.main(["--output", str(path), "--raw", str(evidence / "raw")]) == 0
    value = json.loads(path.read_bytes())
    assert value["fever_admission_ready_score"] == 1
    assert len(value["per_unit_rows"]) == 93
    assert list(value["phase_timings_s"].values()) == sorted(value["phase_timings_s"].values())
    assert c.main(["--verify", str(path)]) == 0
    assert c.main(["--verify", str(evidence / "absent.json")]) == 1
    with pytest.raises(SystemExit):
        c.main(["--date", "20000101"])
    monkeypatch.setattr(c, "qualify", lambda raw: ([], dict(percent_covered=0, excluded=0)))
    assert c.main(["--output", str(path)]) == 1
    monkeypatch.setattr(c, "main", lambda: 0)
    monkeypatch.setattr(sys, "argv", [c.CLI])
    with pytest.raises(SystemExit) as outcome:
        runpy.run_path(str(c.ROOT / c.CLI), run_name="__main__")
    assert outcome.value.code == 0


@pytest.mark.parametrize("kind", ["extra", "missing", "inf", "shape", "string", "bool"])
def test_exact_feature_schema(evidence, kind):
    """SCENARIO-REPORT-9836-AUTH: schema cannot silently coerce corrupt values."""
    work = c.source(evidence)
    features = work["shards"][0]["features"]["rows"][0]["features"]
    if kind == "extra":
        features["unknown"] = [1.0]
    elif kind == "missing":
        del features["raw_energy"]
    else:
        features["raw_energy"][0] = {
            "inf": float("inf"),
            "shape": [1.0],
            "string": "1.0",
            "bool": True,
        }[kind]
    with pytest.raises(ValueError, match="features"):
        c.admit(work)


def test_health_run(tmp_path, monkeypatch):
    """SCENARIO-REPORT-9836-GATES: full historical suite remains bounded health."""
    out = tmp_path / "out"
    out.write_text("FAILED old\nERROR old\n")

    def command(name, argv, raw, timeout):
        assert argv[1:] == ["tests/python", "-q"]
        assert timeout == 120
        return dict(
            passed=False,
            timed_out=True,
            wall_time_s=5,
            stdout_reference=dict(path=str(out)),
            stderr_reference=dict(path=str(out)),
        )

    monkeypatch.setattr(c, "command", command)
    result = c.health_run(tmp_path)
    assert result["affects_gate"] is False
    assert result["failed"] == result["timeouts"] == ["repository_health"]
    monkeypatch.setattr(
        c,
        "command",
        lambda *a: dict(
            passed=True,
            timed_out=False,
            wall_time_s=1,
            stdout_reference=dict(path=str(out)),
            stderr_reference=dict(path=str(out)),
        ),
    )
    assert c.health_run(tmp_path)["passed"] == ["repository_health"]


def test_symlink_label_guard(evidence):
    """SCENARIO-REPORT-9836-AUTH: a public-looking path cannot hide a label file."""
    forbidden = evidence / "evaluator_labels.json"
    forbidden.write_text("never read")
    link = evidence / "public-link.json"
    link.symlink_to(forbidden)
    with pytest.raises(ValueError, match="label"):
        c.base.read(dict(path=str(link), sha256="bad"))
