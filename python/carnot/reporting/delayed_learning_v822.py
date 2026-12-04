"""REQ-REPORT-9731-V822: authenticate cached operands before small-head learning.

The evaluator remains separate: fitting projects TRAIN/CAL labels only, and the
online request has no TEST target interface. Producer bytes define the rosters.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np

from carnot.memory import human_online_9099 as learner
from carnot.reporting import online_methods_9132 as frozen
from carnot.reporting.current_work_receipt import atomic_json, canonical_hash
from carnot.reporting.logit_methods_9126 import ref

Json = dict[str, Any]
ROOT = Path(__file__).resolve().parents[3]
NAME, TASK = "experiment_9731_v822_delayed_learning", "exp9731-delayed-learning"
POLICY, SEED = "current_milestone_only_v1", 8229731
CLI, TEST = f"scripts/experiments/{NAME}.py", "tests/python/test_delayed_learning_v822.py"
OWNED = [
    f"python/carnot/reporting/delayed_learning{suffix}_v822.py"
    for suffix in ["", "_worker", "_shadows", "_runner"]
] + [CLI]
MODEL_SPECS: list[Json] = []
SIBLINGS = ["llama3-8b", "gemma-2-9b", "mistral-7b"]
PINS = {
    "9729_v822_logit_admission": (
        "c874541b21cb496b33c629fbe1a8d8427fecbf1f78275720830bd9a0f91d56c5",
        "admission_ready_score",
    ),
    "9723_v822_contract": (
        "a1b1d2075aff98255e579cd8c95a224b027f7b4d1c5c61df5153019f7f3fa503",
        "online_methods_ready_score",
    ),
    "9132_v778_online_methods": (
        "f59a4197962a8591757d094b480082a9abcad40e81ecd2e1bf6244218802bd55",
        "online_methods_ready_score",
    ),
    "9097_v776_human_authority": (
        "24c9e0983d9a4eb0aa5a488b5467386e57d6f13b79447f0f3a2f3d1c68e25532",
        "source_ready_score",
    ),
}
SHADOW_PINS = {
    "9225_v785_selective_deferral_protocol": (
        "73125a9151fc8be16793ccd1daf3e2b369c5ac0929eac5a088cea7863ed8a4af",
        "selective_deferral_ready_score",
    ),
    "9244_v787_conformal_risk_protocol": (
        "36890bc36e8a84c4d91b8d8bff2d60698de061938f591dafbf7845c38fe2e693",
        "ca_ocrc_ready_score",
    ),
}


def progress(phase: str) -> None:
    """Flush boundaries so cached work cannot be mistaken for a silent model load."""
    print("[exp9731] phase=" + phase, flush=True)


def check(path: Path, field: str, expected: Any, observed: Any) -> Json:
    """Keep missing operands distinct from measured zero and reject boolean scores."""
    return dict(
        check=field,
        upstream=path.stem,
        **ref(path),
        artifact_field=field,
        op="==",
        expected=expected,
        observed=observed,
        passed=type(expected) is type(observed) and expected == observed,
    )


def read(reference: Json) -> Json:
    """Reopen exact producer bytes so a sidecar cannot silently change authority."""
    path = Path(reference["path"])
    if ref(path)["sha256"] != reference["sha256"]:
        raise ValueError("reference_hash:" + str(path))
    return dict(json.loads(path.read_bytes()))


def inspect(root: Path) -> Json:
    """Authenticate primary and shadow branches separately before projecting labels."""
    work: Json = dict(
        root=str(root),
        checks=[],
        shadow_checks=[],
        sources=[],
        shadows={},
        online={},
        label_rows=[],
        roster={},
    )
    values = {}
    for pins, target in [(PINS, "checks"), (SHADOW_PINS, "shadow_checks")]:
        for name, (digest, field) in pins.items():
            path = root / "results" / ("experiment_" + name + ".json")
            actual = ref(path)["sha256"] or "missing_file"
            work[target].append(check(path, "sha256", "sha256:" + digest, actual))
            value = json.loads(path.read_bytes()) if actual == "sha256:" + digest else {}
            work[target].append(check(path, field, 1, value.get(field, "missing_field")))
            work["sources"].append(dict(ref(path), imported_fields=[field]))
            if value.get(field) == 1 and actual == "sha256:" + digest:
                values[name.split("_")[0]] = value
    if not all(c["passed"] for c in work["checks"]):
        return work
    try:
        admission, original, authority = [values[k] for k in ["9729", "9132", "9097"]]
        references = [
            admission["online_features_reference"],
            original["online_protocol_reference"],
            original["donor_map_reference"],
            admission["evaluator_reference"],
        ]
        work["sources"].extend(references)
        work["checks"].extend(
            check(
                Path(r["path"]),
                "sha256",
                r["sha256"],
                ref(Path(r["path"]))["sha256"] or "missing_file",
            )
            for r in references
        )
        online, protocol, donor = [read(r) for r in references[:3]]
        if ref(Path(references[3]["path"]))["sha256"] != references[3]["sha256"]:
            raise ValueError("evaluator_hash")
        if protocol != frozen.protocol() or online["fit_role"] != "initial100":
            raise ValueError("frozen_protocol")
        roster = {
            k: original[k]
            for k in ["initial_group_roster", "stream_roster", "guard_roster", "retention_roster"]
        }
        roster["donor_map"] = donor
        expected = {
            q
            for key in ["initial_group_roster", "guard_roster", "retention_roster"]
            for q in roster[key]
        } | {q for stream in roster["stream_roster"] for q in stream}
        if (
            len(online["rows"]) != 900
            or len({r["unit_id"] for r in online["rows"]}) != 900
            or {r["qid"] for r in online["rows"]} != expected
            or online["fit_qids"] != sorted(roster["initial_group_roster"])
            or online["stream_roster"] != roster["stream_roster"]
        ):
            raise ValueError("online_roster")
        work.update(
            online=online,
            protocol=protocol,
            roster=roster,
            evaluator_reference=references[3],
            label_rows=[r for r in authority["rows"] if r["role"] in {"TRAIN", "CAL"}],
        )
        work["checks"].append(check(root, "transitive_custody", True, True))
    except (OSError, ValueError, KeyError, TypeError) as error:
        work["checks"].append(check(root, "transitive_custody", True, str(error)))
    for key, field in [
        ("9225", "selective_deferral_protocol_reference"),
        ("9244", "ca_ocrc_protocol_reference"),
    ]:
        if key in values:
            try:
                reference = values[key][field]
                work["shadows"][key] = dict(protocol=read(reference), authority=reference)
                work["sources"].append(reference)
            except (OSError, ValueError, KeyError, TypeError) as error:
                work["shadow_checks"].append(check(root / key, "shadow_custody", True, str(error)))
    return work


def requests(work: Json) -> list[Json]:
    """Refit only initial100 and reuse the original donor and guard operands."""
    roster, rows = work["roster"], work["online"]["rows"]
    lookup = {(r["qid"], r["sibling"]): r for r in rows}
    labels = {r["unit_id"]: r["annotator1"] for r in work["label_rows"]}

    def ys(qids: list[str]) -> list[list[int]]:
        """Project only known labels; TEST has no entry in this mapping."""
        return [[labels[lookup[q, s]["unit_id"]] for s in SIBLINGS] for q in qids]

    initial = roster["initial_group_roster"]
    fit_rows = [r for r in rows if r["qid"] in set(initial)]
    if [r["unit_id"] for r in fit_rows] != work["online"]["fit_unit_ids"]:
        raise ValueError("initial_unit_order")
    x = [r["features"] for r in fit_rows]
    fit = frozen.fit_initial(x, [labels[r["unit_id"]] for r in fit_rows])
    if fit["transform"] != work["online"]["fitted"]:
        raise ValueError("initial_transform")
    result = []
    for index, stream in enumerate(roster["stream_roster"]):
        request = dict(
            feature_count=7,
            random_seed=SEED,
            stream_id=f"stream_{index:02d}",
            condition="full_release",
            initial=fit["initial"],
            initial_labels=dict(zip(initial, ys(initial), strict=True)),
            donor_qids=[roster["donor_map"][q] for q in stream],
            donor_labels=ys([roster["donor_map"][q] for q in stream]),
            online_qids=stream,
            online_domains=[q.split("_")[0] for q in stream],
            online_token_surprise=[
                [lookup[q, s]["token_surprise_sequence"] for s in SIBLINGS] for q in stream
            ],
            guard_domains=[q.split("_")[0] for q in roster["guard_roster"] for _ in SIBLINGS],
            retention_qids=roster["retention_roster"],
            guard_labels=np.asarray(ys(roster["guard_roster"])).reshape(-1).tolist(),
            online_design={},
            retention_design={},
            guard_design={},
        )
        for role, qids in [
            ("online", stream),
            ("retention", roster["retention_roster"]),
            ("guard", roster["guard_roster"]),
        ]:
            transformed = frozen.transform(
                [lookup[q, s]["features"] for q in qids for s in SIBLINGS], fit["transform"]
            )
            for kind, width in [("spline", 57), ("linear", 8)]:
                phi = frozen.design(transformed, kind == "spline")
                request[role + "_design"][kind] = (
                    phi if role == "guard" else phi.reshape(len(qids), 3, width)
                ).tolist()
        learner.checked_request(request)
        result.append(dict(request=request, labels=ys(stream), fit=fit))
    return result
