"""REQ-REPORT-9733-V822: retain exact operands and honest complete-service clocks.

Each service has independent eligibility. A failed online benefit test cannot
remove a measurable service or convert missing component clocks into zeros.
"""

from __future__ import annotations

import json
from pathlib import Path
import random
from typing import Any

import numpy as np
from scipy.special import expit

from carnot.reporting import logits_shard_v822 as source
from carnot.reporting import online_methods_9132 as online
from carnot.reporting.complete_cost_9122 import COHORT_INPUTS
from carnot.reporting.current_work_receipt import atomic_json as atomic_json
from carnot.reporting.current_work_receipt import canonical_hash as canonical_hash
from carnot.reporting.delayed_learning_v822 import check as check
from carnot.reporting.delayed_learning_v822 import read as read
from carnot.reporting.logit_methods_9126 import ref as ref

Json = dict[str, Any]
ROOT = Path(__file__).resolve().parents[3]
NAME, TASK, SEED = "experiment_9733_v822_complete_cost", "exp9733-complete-cost", 776108
POLICY = "current_milestone_only_v1"
CLI, TEST = f"scripts/experiments/{NAME}.py", "tests/python/test_complete_cost_v822.py"
OWNED = [
    f"python/carnot/reporting/complete_cost{suffix}_v822.py"
    for suffix in ("", "_worker", "_runner")
] + [CLI]
MODEL_SPECS = [dict(hf_id="unsloth/Qwen3.8-27B-GGUF", quantization="Q4_K_M")]
PINS = {
    "9723_v822_contract": (
        "a1b1d2075aff98255e579cd8c95a224b027f7b4d1c5c61df5153019f7f3fa503",
        ["source_ready_score"],
    ),
    "9724_v822_logit_runtime": (
        "bbc5f68033127cda7d870745a346f328d8f2a7dbebfca12ed6d96bab64ae9112",
        ["logit_runtime_ready_score"],
    ),
    "9729_v822_logit_admission": (
        "c874541b21cb496b33c629fbe1a8d8427fecbf1f78275720830bd9a0f91d56c5",
        ["admission_ready_score"],
    ),
    "9730_v822_static_energy": (
        "291a1cd144935d9781e5c3d3619d41572c78c9df2ee2711ef45a0fcb19134e2b",
        ["static_predictions_ready_score"],
    ),
    "9731_v822_delayed_learning": (
        "12988d0279cd51715eaee3a0a86ae288a86b4a2e77f0184374c984182c60b5f8",
        ["online_predictions_ready_score"],
    ),
}


def progress(phase: str) -> None:
    """Flush boundaries so a slow native call remains distinguishable from a stall."""
    print("[exp9733] phase=" + phase, flush=True)


def panel(rows: list[Json]) -> list[Json]:
    """Choose original TEST questions before the fixed random ordering is applied."""
    test = [r for r in rows if r["role"] == "TEST"]
    qids = list(dict.fromkeys(r["qid"] for r in test))[:20]
    selected = [r for r in test if r["qid"] in qids]
    if (
        len(selected) != 60
        or len({r["unit_id"] for r in selected}) != 60
        or any(len({r["sibling"] for r in selected if r["qid"] == q}) != 3 for q in qids)
    ):
        raise ValueError("incomplete_TEST_siblings")
    random.Random(SEED).shuffle(selected)
    return selected


def inspect(root: Path) -> Json:
    """Authenticate exact producer bytes before importing any scientific operand."""
    work: Json = dict(
        root=str(root),
        checks=[],
        sources=[],
        eligible={},
        heads={},
        expected={},
        panel=[],
        adaptation=[],
    )
    values, ready = {}, {}
    for name, (digest, fields) in PINS.items():
        path = root / "results" / ("experiment_" + name + ".json")
        actual = ref(path)["sha256"] or "missing_file"
        checks = [check(path, "sha256", "sha256:" + digest, actual)]
        value = json.loads(path.read_bytes()) if checks[0]["passed"] else {}
        checks.extend(
            check(
                path,
                field,
                1,
                value.get(field, "missing_file" if actual == "missing_file" else "missing_field"),
            )
            for field in fields
        )
        work["checks"].extend(checks)
        work["sources"].append(dict(ref(path), imported_fields=fields))
        key = name[:4]
        values[key], ready[key] = value, all(c["passed"] for c in checks)
    common = all(ready[k] for k in ("9723", "9724", "9729"))
    work["eligible"] = dict(static=common and ready["9730"], online=common and ready["9731"])
    if not common:
        return work
    try:
        upstream = source.inspect(root)
        work["checks"].extend(upstream["checks"])
        work["sources"].extend(upstream["sources"])
        if not all(c["passed"] for c in upstream["checks"]):
            raise ValueError("original_source_authentication")
        runtime, admission = values["9724"], values["9729"]
        work.update(
            config=runtime["qualified_runtime_config"],
            model=runtime["work"]["model"],
            native_libraries=runtime["work"]["native_libraries"],
        )

        def operand(reference: Json) -> Json:
            work["sources"].append(reference)
            return dict(read(reference))

        features = operand(admission["static_features_reference"])["rows"]
        raw = {r["unit_id"]: r for r in runtime["work"]["roster"]}
        cohort = {
            key: operand(dict(path=str(root / path), sha256=digest))
            for key, (path, digest) in COHORT_INPUTS.items()
        }
        groups = cohort["roles"]["partition"]["roles"]["test"][:20]
        selected = [dict(r, **raw[r["unit_id"]]) for r in features if r["group_id"] in groups]
        selected.sort(key=lambda r: (groups.index(r["group_id"]), r["sibling"]))
        work["panel"] = panel(selected)
        work["original_TEST_groups"] = groups
        online_features = operand(admission["online_features_reference"])
        work["online_transform"] = online_features["fitted"]
        work["pad_token_id"] = 248046
        for branch, number in [("static", "9730"), ("online", "9731")]:
            if not work["eligible"][branch]:
                continue
            try:
                value = values[number]
                if branch == "static":
                    heads = operand(value["fitted_heads_reference"])
                    work["heads"][branch] = {
                        arm: dict(head, transform=heads["transform"], kind="static")
                        for arm, head in heads["heads"].items()
                    }
                    predictions = operand(value["static_prediction_reference"])["rows"]
                else:
                    data = operand(value["data_reference"])
                    work["adaptation"] = data["streams"]
                    work["adaptation_work"] = operand(value["work_reference"])
                    for stream in data["streams"]:
                        for key in ("request", "labels", "state"):
                            operand(stream[key])
                    state = operand(data["streams"][0]["state"])["state"]
                    work["heads"][branch] = {
                        arm: dict(
                            transform=online_features["fitted"],
                            coefficients=coeff,
                            kind="linear" if arm == "adaptive_linear" else "spline",
                            temperature=float(np.exp(state["temperature"]["u"]))
                            if arm == "temperature_only_spline"
                            else 1.0,
                        )
                        for arm, coeff in state["coefficients"].items()
                    }
                    request = operand(data["streams"][0]["request"])
                    predictions = [
                        dict(
                            r,
                            unit_id=r["original_qid"]
                            + "__"
                            + request.get(
                                "sibling_roster", ["llama3-8b", "gemma-2-9b", "mistral-7b"]
                            )[r["sibling"]],
                            probability=r["value"],
                        )
                        for r in state["retention_rows"]
                    ]
                work["expected"][branch] = {
                    r["unit_id"] + "/" + r["arm"]: dict(
                        probability=r.get("probability"), decision=r["decision"]
                    )
                    for r in predictions
                }
                for r in work["panel"]:
                    for arm in work["heads"][branch]:
                        work["expected"][branch][r["unit_id"] + "/" + arm]
            except (OSError, ValueError, KeyError, TypeError, IndexError) as error:
                work["eligible"][branch] = False
                work["checks"].append(check(root / number, "service_operands", True, str(error)))
    except (OSError, ValueError, KeyError, TypeError) as error:
        work["eligible"] = dict(static=False, online=False)
        work["checks"].append(check(root, "common_operands", True, str(error)))
    return work


def predict(features: Any, head: Json, token_count: int) -> Json:
    """Use the producer's frozen transform, spline basis and calibrated temperature."""
    fit = head["transform"]
    a = np.asarray([features], dtype=float)
    z = (
        (np.where(np.isnan(a), fit["median"], a) - fit["mean"]) / fit["scale"]
        if head["kind"] == "static"
        else online.transform(a, fit)
    )
    if head["kind"] == "static":
        phi = np.r_[1.0, z[0, head["feature_indices"]]]
    else:
        phi = online.design(z, head["kind"] == "spline")[0]
    p = float(expit(float(phi @ head["coefficients"]) / head["temperature"]))
    decision = (
        "escalate"
        if not token_count
        else "accept"
        if p <= 0.1
        else "reject"
        if p >= 0.9
        else "escalate"
    )
    return dict(probability=p, decision=decision)


def matches(actual: Json, expected: Json) -> bool:
    """Numerical agreement cannot hide a different typed decision."""
    return (
        bool(np.isclose(actual["probability"], expected["probability"], atol=1e-5, rtol=1e-4))
        and actual["decision"] == expected["decision"]
    )


def slots(work: Json) -> list[Json]:
    """Keep every planned boundary visible even when no clock was obtained."""
    rows = []
    for process in range(3):
        rows.append(
            dict(
                unit_id=f"cold/{process}",
                qid=None,
                group=None,
                sibling=None,
                arm="shared_model",
                condition="cold_load",
                process=process,
                boundary="cold_load",
            )
        )
        for branch, heads in work["heads"].items():
            for original in work["panel"]:
                for arm in heads:
                    for boundary in ("warm_uncached", "cached_head_only"):
                        rows.append(
                            dict(
                                unit_id=f"{original['unit_id']}/{branch}/{arm}/{process}/{boundary}",
                                original_unit_id=original["unit_id"],
                                qid=original["qid"],
                                group=original["qid"],
                                sibling=original["sibling"],
                                arm=arm,
                                condition=branch,
                                process=process,
                                boundary=boundary,
                            )
                        )
    return [
        dict(
            r,
            seed=SEED,
            status="censored",
            exclusion_reason=None,
            censor_reason="not_measured",
            complete_clock_s=None,
            component_clocks_s=None,
            absolute_metric=0,
            numerator=0,
            denominator=1,
        )
        for r in rows
    ]


def budget(rows: list[Json]) -> Json:
    """Repeated processes, heads and siblings never multiply independent questions."""
    completed = [r for r in rows if r["status"] == "completed"]
    return dict(
        intended=len(rows),
        attempted=sum(r["status"] != "censored" for r in rows),
        completed=len(completed),
        failed=sum(r["status"] == "failed" for r in rows),
        censored=sum(r["status"] == "censored" for r in rows),
        effective_independent_groups=len({r["qid"] for r in completed if r.get("qid")}),
    )


def hardware(rows: list[Json]) -> list[Json]:
    """A hardware fraction must come from matching, nonoverlapping measured work."""
    active = [r for r in rows if r["status"] == "completed" and r["boundary"] == "warm_uncached"]
    for r in active:
        clocks = r["component_clocks_s"]
        if any(v < 0 or not np.isfinite(v) for v in clocks.values()) or sum(clocks.values()) > r[
            "complete_clock_s"
        ] * (1 + 1e-9):
            raise ValueError("component_overlap_or_invalid_clock")
    total = sum(r["complete_clock_s"] for r in active)
    native = sum(
        sum(v for k, v in r["component_clocks_s"].items() if k in ("float64_statistics", "score"))
        for r in active
    )
    f = native / total if total else None
    result = [
        dict(
            hardware="future_native_cpu",
            actual_supported_operation="float64 statistics and frozen head transforms/scores; candidate native kernel",
            measured_fraction=f,
            amdahl_ceiling=None if f is None else (1 / (1 - f) if f < 1 else None),
            unavailable_reason=None if f is not None else "no complete measured service",
            scope="infinite-speed kernel upper bound, not a measured speedup",
        )
    ]
    for name, operation, reason in [
        (
            "CPU",
            "tokenization, statistics, spline/linear scoring, serialization and durability",
            "already measured on host; no replacement kernel benchmark",
        ),
        (
            "GPU0",
            "frozen GGUF CUDA teacher-forced forward",
            "llama.cpp evaluation includes transfers and host orchestration; GPU-only fraction unknown",
        ),
        (
            "KV260",
            "existing Ising fabric k_max<=5",
            "no operation-matched spline/logit kernel or new local timing",
        ),
        ("PolarFire", "Linux CPU only", "no local FPGA kernel; no new board timing"),
        (
            "GateMate",
            "unchanged physical/JTAG 0xffffffff blocker",
            "no repeated identical probe; no execution",
        ),
        (
            "future_TSU",
            "future Ising/Potts sampling",
            "no local TSU access or operation-matched timing",
        ),
    ]:
        result.append(
            dict(
                hardware=name,
                actual_supported_operation=operation,
                measured_fraction=None,
                amdahl_ceiling=None,
                unavailable_reason=reason,
                local_speedup_claim=False,
            )
        )
    return result
