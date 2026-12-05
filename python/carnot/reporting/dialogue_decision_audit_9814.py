"""REQ-REPORT-9814: evaluate frozen predictions after authenticating their seals.

The independent query is the sampling unit. Historical health and paper-inspired
shadows cannot rescue a failed prospective contrast or an empty acceptance set.
"""

from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path
import sys
import time
from typing import Any

from coverage import Coverage
import numpy as np
from scipy.stats import rankdata

from carnot.reporting.current_work_receipt import (
    atomic_json,
    build_current_work_receipt,
    canonical_hash,
    sha256_file,
)
from carnot.reporting.prospective_decision_audit_9801 import (
    require,
    reference,
    read,
    energy_signal,
    crc_phase,
    metrics as base_metrics,
)
from carnot.reporting.v828_contract import run, verifier_check
from carnot.testing.code_importers import code_importers

Json = dict[str, Any]
ROOT = Path(__file__).resolve().parents[3]
NAME = "experiment_9814_v829_dialogue_decision_audit"
CLI = f"scripts/experiments/{NAME}.py"
TEST = "tests/python/test_dialogue_decision_audit_9814.py"
OWNED = ["python/carnot/reporting/dialogue_decision_audit_9814.py", CLI]
POLICY, SEED, DRAWS = "current_milestone_only_v1", 9804, 10000
PRIMARY = "localized_contrastive_energy"
CONTROLS = ["probability_length_rich", "energy_donor"]
STATIC = [
    PRIMARY,
    *CONTROLS,
    "legacy_raw_energy",
    "combined_rich",
    "prevalence",
    "kan_tsl_energy",
    "svgp_kan_energy",
    "frozen_general_localized_transfer",
    "frozen_general_combined_transfer",
]
ONLINE = [
    "frozen_general_prior",
    "frozen_dialogue_localized",
    "frozen_dialogue_probability",
    "adaptive_localized_energy",
    "adaptive_scale_bias",
    "adaptive_kan_tsl",
    "adaptive_probability_length_rich",
    "adaptive_highdim_spline",
]
PINS = {
    "results/experiment_9804_v828_halueval_dialogue_cohort_authority.json": "sha256:0197fbdeccca2614899da9be4fdc6c0684eaf26f44c29619ac48aa31544bf341",
    "results/experiment_9810_v829_dialogue_admission.json": "sha256:fe599f175cc4f47a506b35b33e5c61855b57342da10d1e5055bc5bd195807748",
    "results/experiment_9812_v829_dialogue_prospective_energy.json": "sha256:78203e423bc103897e36db4a5fb3753d72a1c714702042a1357c57b1da33c711",
    "results/experiment_9813_v829_dialogue_shifted_self_learning.json": "sha256:eeef19ada876d6d337efb404a7035aab4700e07949f488d2ddcd2809614c8f52",
}
TRANSFERS = {
    "frozen_general_localized_transfer": PRIMARY,
    "frozen_general_combined_transfer": "combined_rich",
}
ADAPTIVE_ENERGY = ["adaptive_localized_energy", "adaptive_scale_bias", "adaptive_kan_tsl"]

REQUIRED = {
    "owned_pytest",
    "ruff",
    "format",
    "mypy",
    "spec_coverage",
    "nonmutation",
    "zero_preexisting_importers",
    "owned_statement_coverage",
    "cold_replay",
    "verifier_check",
    "row_lint",
}


def progress(message: str) -> None:
    """Flush boundaries so the operator can distinguish work from a stalled run."""
    print(f"[exp9814] {message}", flush=True)


def authenticate(root: Path) -> Json:
    """Authenticate admission, predictions and protocol without evaluator IO."""
    auth_started = time.monotonic_ns()
    progress("authentication_before labels_closed")
    refs = [dict(path=str(root / p), sha256=h) for p, h in PINS.items()]
    cohort, admission, static, online = [read(ref) for ref in refs]
    require(
        cohort["dialogue_cohort_authority_ready_score"] == 1
        and cohort["evaluator_labels_unopened"] is True,
        "cohort_not_ready",
    )
    require(
        admission["dialogue_admission_ready_score"] == 1 and admission["label_access_count"] == 0,
        "admission_not_ready",
    )
    require(refs[0] in admission["source_references"], "admission_cohort_link")
    for producer, key in [
        (static, "dialogue_static_predictions_ready_score"),
        (online, "dialogue_online_predictions_ready_score"),
    ]:
        require(
            producer[key] == 1 and producer["test300_labels_accessed"] is False,
            "producer_not_ready_or_exposed",
        )
        require(all(ref in producer["source_references"] for ref in refs[:2]), "producer_link")
    cs = read(cohort["seal_reference"])
    require(cs["public_roster_reference"] == cohort["public_roster_reference"], "roster_link")
    protocol = read(cs["protocol_reference"])
    require(protocol == cohort["preregistered_protocol"], "protocol_drift")
    expected = dict(
        draws=10000,
        seed=9804,
        sample_size=300,
        replacement=True,
        quantile_method="linear",
        shared_draws_across_arms=True,
        tail=0.025,
    )
    require(all(protocol["bootstrap"][k] == v for k, v in expected.items()), "bootstrap_protocol")
    roster = read(cohort["public_roster_reference"])["rows"]
    test = [
        dict(
            item_id=r["item_id"],
            answer_tokens=r["answer_token_count"],
            static_role=r["static_role"],
        )
        for r in roster
        if r["static_role"] == "TEST300"
    ]
    require(len(test) == len({r["item_id"] for r in test}) == 300, "TEST300_identity_support")
    ss = read(static["prediction_seal_reference"])
    os = read(online["online_prediction_seal_reference"])
    require(
        ss["test300_labels_accessed"] is os["test300_labels_accessed"] is False,
        "prediction_seal_exposure",
    )
    require(ss["test_item_count"] == 300 and ss["full_item_count"] == 900, "seal_counts")
    for key in ("test_prediction_reference", "full_prediction_reference", "fitted_heads_reference"):
        require(ss[key] == static[key], "static_seal_link")
    sealed_static = read(ss["test_prediction_reference"])
    full = read(ss["full_prediction_reference"])["rows"]
    require(len(full) == len({r["item_id"] for r in full}) == 900, "full900_support")
    test_ids = {r["item_id"] for r in test}
    require(
        [r for r in full if r["item_id"] in test_ids] == sealed_static["rows"],
        "full_test_prediction_drift",
    )
    require(sealed_static["fitted_heads_reference"] == ss["fitted_heads_reference"], "head_link")
    refs += [
        cohort["seal_reference"],
        cohort["public_roster_reference"],
        cs["protocol_reference"],
        admission["static_feature_view_reference"],
        admission["online_stream_view_reference"],
        static["prediction_seal_reference"],
        *[
            ss[k]
            for k in (
                "test_prediction_reference",
                "full_prediction_reference",
                "fitted_heads_reference",
            )
        ],
        online["online_prediction_seal_reference"],
        online["fitted_online_heads_reference"],
    ]
    for ref in refs[4:]:
        read(ref)
    work = dict(
        started_monotonic_ns=auth_started,
        test_rows=test,
        static_rows=sealed_static["rows"],
        online_rows=os["rows"],
        online=online,
        static=static,
        protocol=protocol,
        source_references=refs,
        label_reference=cohort["evaluator_labels_reference"],
        seals_authenticated=True,
        labels_opened=False,
        opening_marker=str(root / "results/raw" / NAME / "one_shot_opening.json"),
    )
    panels(work)
    work["authentication_monotonic_ns"] = time.monotonic_ns()
    progress("authentication_after labels_still_closed")
    return work


def open_labels(work: Json) -> Json:
    """The exclusive durable receipt prevents a second evaluator opening after a crash."""
    require(work["seals_authenticated"] is True, "seal_authentication_required")
    marker = Path(work["opening_marker"])
    require(not work["labels_opened"] and not marker.exists(), "labels_already_opened")
    marker.parent.mkdir(parents=True, exist_ok=True)
    work["label_open_monotonic_ns"] = time.monotonic_ns()
    require(work["authentication_monotonic_ns"] < work["label_open_monotonic_ns"], "opening_order")
    with marker.open("x") as stream:
        json.dump(
            dict(
                authentication_monotonic_ns=work["authentication_monotonic_ns"],
                label_open_monotonic_ns=work["label_open_monotonic_ns"],
                sources=work["source_references"],
                owner_pid=os.getpid(),
                gate_policy=POLICY,
                runner_identity=dict(cli=CLI, pid=os.getpid()),
                phase_timings_s=dict(
                    authentication_complete=(
                        work["authentication_monotonic_ns"] - work["started_monotonic_ns"]
                    )
                    / 1e9,
                    label_open_boundary=(
                        work["label_open_monotonic_ns"] - work["started_monotonic_ns"]
                    )
                    / 1e9,
                ),
            ),
            stream,
        )
        stream.flush()
        os.fsync(stream.fileno())
    work["labels_opened"] = True
    progress("one_shot_evaluator_open_before")
    vault = read(work["label_reference"])
    wanted = {r["item_id"] for r in work["test_rows"]}
    selected = [r for r in vault["rows"] if r["item_id"] in wanted]
    labels = {r["item_id"]: r["label"] for r in selected}
    require(
        len(selected) == len(labels) == 300
        and set(labels) == wanted
        and all(type(y) is int and y in (0, 1) for y in labels.values()),
        "label_support",
    )
    path = marker.parent / "opened_test_labels.json"
    atomic_json(
        path,
        dict(
            labels=labels,
            evaluator_reference=work["label_reference"],
            gate_policy=POLICY,
            runner_identity=dict(cli=CLI, pid=os.getpid()),
            phase_timings_s=dict(
                label_read_complete=(time.monotonic_ns() - work["started_monotonic_ns"]) / 1e9
            ),
        ),
    )
    work["opened_labels_reference"] = reference(path)
    work["opening_receipt_reference"] = reference(marker)
    progress("one_shot_evaluator_open_after")
    return labels


def panels(work: Json) -> tuple[Json, Json]:
    """Exact identity joins prevent silent dropouts or mismatched paired samples."""
    roster = work["test_rows"]
    wanted = {r["item_id"] for r in roster}
    result = []
    for rows, arms, kind in [
        (work["static_rows"], STATIC, "static"),
        (work["online_rows"], ONLINE, "online"),
    ]:
        by_id = {r["item_id"]: r for r in rows}
        if kind == "static":
            require(
                len(rows) == len(by_id) == len(wanted)
                and set(by_id) == wanted
                and all(
                    r["static_role"] == "TEST300" and set(r["arms"]) == set(arms) for r in rows
                ),
                "static_support",
            )
            normalized = {arm: [by_id[r["item_id"]]["arms"][arm] for r in roster] for arm in arms}
        else:
            require(
                len(rows) == len(wanted) * len(arms) and set(r["arm"] for r in rows) == set(arms),
                "online_support",
            )
            normalized = {}
            for arm in arms:
                rr = [r for r in rows if r["arm"] == arm]
                by_id = {r["item_id"]: r for r in rr}
                require(
                    len(rr) == len(by_id) == len(wanted)
                    and set(by_id) == wanted
                    and all(r["role"] == "TEST300" and r["block"] == 15 for r in rr),
                    "online_arm_support",
                )
                normalized[arm] = [
                    dict(
                        probability=by_id[r["item_id"]]["p_error"],
                        decision=by_id[r["item_id"]]["decision"],
                    )
                    for r in roster
                ]
        for values in normalized.values():
            require(
                all(
                    type(r["probability"]) in (int, float)
                    and math.isfinite(r["probability"])
                    and 0 <= r["probability"] <= 1
                    and r["decision"] in ("accept", "reject", "abstain")
                    for r in values
                ),
                "prediction_support",
            )
        result.append(normalized)
    return result[0], result[1]


def metrics(probabilities: Any, targets: Any, decisions: list[str]) -> Json:
    """Count rejections explicitly so all three sealed actions can be reconciled."""
    return dict(
        base_metrics(probabilities, targets, decisions), reject_count=decisions.count("reject")
    )


def scrc_summary(work: Json, static: Json, y: Any) -> Json:
    """Apply sealed CAL thresholds; empty accepted sets never become certificates."""
    arms = {}
    for arm in STATIC:
        targets = work["static"]["scrc_cal150_certification_2512_12844"]["arms"][arm]["targets"]
        cells = {}
        for alpha in (0.1, 0.2, 0.4):
            sealed = targets[str(alpha)]
            cut = sealed["threshold"]
            mask = np.array([cut is not None and r["probability"] <= cut for r in static[arm]])
            require(
                all(
                    r.get("scrc_accept", {}).get(str(alpha), bool(mask[i])) == bool(mask[i])
                    for i, r in enumerate(static[arm])
                ),
                "scrc_sealed_mask_drift",
            )
            count = int(mask.sum())
            risk = float(y[mask].mean()) if count else "undefined_no_accepted_items"
            cells[str(alpha)] = dict(
                alpha=alpha,
                sealed_threshold=cut,
                calibration_certified=sealed["certified"],
                accepted_count=count,
                accepted_error=risk,
                risk_violation=bool(float(risk) > alpha)
                if count
                else "undefined_no_accepted_items",
                target_certificate_claimed=False,
            )
        arms[arm] = cells
    return dict(
        citation="2512.12844",
        descriptive_only=True,
        affects_gate=False,
        target_certificate_claimed=False,
        arms=arms,
    )


def bootstrap_indices(y: Any, draws: int) -> Any:
    """Use the frozen RNG stream and redraw single-class panels as preregistered."""
    y = np.asarray(y)
    require(y.ndim == 1 and set(y) == {0, 1} and draws > 0, "bootstrap_class_support")
    rng = np.random.default_rng(SEED)
    result = rng.integers(len(y), size=(draws, len(y)))
    bad = np.where(np.ptp(y[result], axis=1) == 0)[0]
    while len(bad):
        result[bad] = rng.integers(len(y), size=(len(bad), len(y)))
        bad = bad[np.ptp(y[result[bad]], axis=1) == 0]
    return result


def bootstrap(treatment: Any, control: Any, targets: Any, ids: Any) -> Json:
    """Shared independent-query draws preserve pairing for both effect directions."""
    t, c, y = [np.asarray(v, dtype=float) for v in (treatment, control, targets)]
    require(t.shape == c.shape == y.shape and y.ndim == 1, "bootstrap_support")
    values: Json = dict(auroc=[], brier=[])
    for start in range(0, len(ids), 500):
        ix = ids[start : start + 500]
        yy = y[ix]
        n1 = yy.sum(1)
        n0 = yy.shape[1] - n1
        aucs = [
            (np.sum(rankdata(p[ix], axis=1) * yy, axis=1) - n1 * (n1 + 1) / 2) / (n1 * n0)
            for p in (t, c)
        ]
        values["auroc"].extend((aucs[0] - aucs[1]).tolist())
        values["brier"].extend(np.mean((c[ix] - yy) ** 2 - (t[ix] - yy) ** 2, axis=1).tolist())
        progress(f"paired_bootstrap {min(start + 500, len(ids))}/{len(ids)}")
    point_t = metrics(t, y, ["abstain"] * len(y))
    point_c = metrics(c, y, ["abstain"] * len(y))
    out: Json = dict(
        draws=len(ids),
        seed=SEED,
        replacement=True,
        quantile_method="linear",
        quantiles=[0.025, 0.975],
        sampling_unit="independent TEST300 query",
        direction="positive favors treatment",
        shared_draws_checksum=canonical_hash(ids.tolist()),
    )
    for key, vv in values.items():
        lo, hi = np.quantile(vv, [0.025, 0.975], method="linear")
        point = point_t[key] - point_c[key] if key == "auroc" else point_c[key] - point_t[key]
        out[key] = dict(point=point, lower=float(lo), upper=float(hi), ci95=[float(lo), float(hi)])
    return out


def audit(work: Json, labels: Json) -> Json:
    """Reduce all frozen endpoints once; slices and shadows remain descriptive."""
    roster = work["test_rows"]
    require(
        set(labels) == {r["item_id"] for r in roster}
        and all(type(v) is int and v in (0, 1) for v in labels.values()),
        "label_support",
    )
    y = np.array([labels[r["item_id"]] for r in roster])
    static, online = panels(work)
    arrays = [
        {arm: np.array([r["probability"] for r in rr]) for arm, rr in part.items()}
        for part in (static, online)
    ]
    absolute = [
        {arm: metrics(pp[arm], y, [r["decision"] for r in part[arm]]) for arm in part}
        for part, pp in zip((static, online), arrays, strict=True)
    ]
    ids = bootstrap_indices(y, DRAWS)
    bounds = [
        dict(
            treatment=PRIMARY,
            control=arm,
            fair_primary=arm == CONTROLS[0],
            preregistered_gate_control=arm in CONTROLS,
            **bootstrap(arrays[0][PRIMARY], arrays[0][arm], y, ids),
        )
        for arm in STATIC[1:8]
    ]
    learning = [
        dict(
            treatment=arm,
            control=control,
            endpoint_block=15,
            **bootstrap(arrays[1][arm], arrays[1][control], y, ids),
        )
        for arm in ADAPTIVE_ENERGY
        for control in ("frozen_general_prior", "adaptive_probability_length_rich")
    ]
    online_success = {
        arm: bool(
            absolute[1][arm]["accepted_count"] > 0
            and all(
                b["auroc"]["lower"] > 0 and b["brier"]["lower"] > 0
                for b in learning
                if b["treatment"] == arm
            )
        )
        for arm in ADAPTIVE_ENERGY
    }
    ordering = sorted(
        range(len(roster)), key=lambda i: (roster[i]["answer_tokens"], roster[i]["item_id"])
    )
    slices = {}
    for name, ix in zip(("short", "medium", "long"), np.array_split(ordering, 3), strict=True):
        slices[name] = dict(
            sample_size=len(ix),
            descriptive_only=True,
            affects_gate=False,
            min_response_tokens=min(roster[i]["answer_tokens"] for i in ix),
            max_response_tokens=max(roster[i]["answer_tokens"] for i in ix),
            item_ids=[roster[i]["item_id"] for i in ix],
            static_arm_metrics={
                arm: metrics(p[ix], y[ix], [static[arm][i]["decision"] for i in ix])
                for arm, p in arrays[0].items()
            },
            online_arm_metrics={
                arm: metrics(p[ix], y[ix], [online[arm][i]["decision"] for i in ix])
                for arm, p in arrays[1].items()
            },
        )
    rows = [
        dict(
            item_id=r["item_id"],
            label=int(y[i]),
            response_tokens=r["answer_tokens"],
            static={
                arm: dict(**static[arm][i], brier=float((p[i] - y[i]) ** 2))
                for arm, p in arrays[0].items()
            },
            online={
                arm: dict(**online[arm][i], brier=float((p[i] - y[i]) ** 2))
                for arm, p in arrays[1].items()
            },
        )
        for i, r in enumerate(roster)
    ]
    signal = int(energy_signal(absolute[0], bounds))
    shadows = {
        f"v{v}": dict(work["online"][f"v{v}_shadows"], descriptive_only=True, affects_gate=False)
        for v in (829, 828, 827, 826, 825)
    }
    require(
        all(
            s["non_interfering"] is True
            and s["affects_predictions"] is False
            and s["affects_updates"] is False
            and s["learner_state_hash_before"] == s["learner_state_hash_after"]
            for s in shadows.values()
        ),
        "shadow_interference",
    )
    leads = [
        ("EPR", "2509.04492"),
        ("HalluField", "2509.10753"),
        ("Fes", "2606.19404"),
        ("DCF", ""),
        ("Effective Rank", ""),
        ("Shapley NEAR", ""),
        ("DiffuTruth", ""),
        ("sAwMIL", ""),
        ("CLIFT", ""),
        ("LYNX", ""),
        ("CPR", ""),
        ("SCRC follow-up", "2512.12844"),
    ]
    transfer = [
        dict(
            treatment=arm, control=control, **bootstrap(arrays[0][arm], arrays[0][control], y, ids)
        )
        for arm, control in TRANSFERS.items()
    ]
    scrc = scrc_summary(work, static, y)
    return dict(
        test_sample_size=300,
        bootstrap_draws=DRAWS,
        static_arm_metrics=absolute[0],
        paired_bootstrap_contrasts=bounds,
        online_arm_metrics=absolute[1],
        online_bootstrap_contrasts=learning,
        online_arm_signal=online_success,
        prospective_energy_increment_score=signal,
        independent_generalization_score=int(
            bool(
                signal
                and next(b for b in bounds if b["control"] == "prevalence")["brier"]["lower"] > 0
            )
        ),
        shifted_learning_signal_score=int(any(online_success.values())),
        length_tertile_slices=slices,
        length_tertile_rule="stable rank by response_tokens then item_id; three equal groups; descriptive only",
        crc_feasibility_phase_2606_29054=crc_phase(y, arrays[0][PRIMARY]),
        v829_shadows_summary=shadows,
        scrc_test300_summary_2512_12844=scrc,
        shared_draws_checksum=canonical_hash(ids.tolist()),
        cross_dataset_transfer_summary=dict(
            contrasts=transfer,
            descriptive_only=True,
            affects_gate=False,
            target_certificate_claimed=False,
            primary_cut_risk={
                arm: dict(
                    accepted_count=absolute[0][arm]["accepted_count"],
                    accepted_error=absolute[0][arm]["accepted_error"],
                    risk_violations={
                        str(alpha): (
                            absolute[0][arm]["accepted_error"] > alpha
                            if absolute[0][arm]["accepted_count"]
                            else "undefined_no_accepted_items"
                        )
                        for alpha in (0.1, 0.2, 0.4)
                    },
                )
                for arm in TRANSFERS
            },
            sealed_cal150_risk={arm: scrc["arms"][arm] for arm in TRANSFERS},
            protocol=work["protocol"]["cross_dataset_transfer"],
        ),
        deferred_reference_leads=[
            dict(
                name=n,
                arxiv=i,
                status="deferred_unimplemented",
                bibliographic_status="operator_supplied_not_verified",
                affects_gate=False,
            )
            for n, i in leads
        ],
        rows=rows,
        per_unit_rows=rows,
    )


def qualify(raw: Path) -> tuple[list[Json], Json]:
    """Scope checks by AST imports and trace every owned production statement."""
    raw.mkdir(parents=True, exist_ok=True)
    existing = code_importers(ROOT, OWNED, TEST)
    tests = sorted({TEST, *(p for p in existing if p.startswith("tests/"))})
    config = raw / "coverage.ini"
    config.write_text(
        "[run]\ninclude =\n"
        + "".join("    " + str(ROOT / p) + "\n" for p in OWNED)
        + "[report]\nexclude_lines =\n"
    )
    py = str(ROOT / ".venv/bin/python")
    jobs = [
        (
            "owned_pytest",
            [
                "env",
                "--unset=COVERAGE_PROCESS_START",
                "--unset=PYTEST_ADDOPTS",
                "COVERAGE_FILE=" + str(raw / ".coverage"),
                py,
                "-m",
                "coverage",
                "run",
                "--rcfile=" + str(config),
                "-m",
                "pytest",
                "-n0",
                "-o",
                "addopts=",
                "--no-cov",
                "-q",
                *tests,
            ],
        ),
        ("ruff", [py, "-m", "ruff", "check", *OWNED, *tests]),
        ("format", [py, "-m", "ruff", "format", "--check", *OWNED, *tests]),
        (
            "mypy",
            [
                py,
                "-m",
                "mypy",
                "--config-file=/dev/null",
                "--strict",
                "--follow-imports=silent",
                "--ignore-missing-imports",
                *OWNED,
            ],
        ),
        ("spec_coverage", [py, "scripts/check_spec_coverage.py", *tests]),
        (
            "nonmutation",
            ["git", "diff", "--exit-code", "--", "python/carnot", "scripts/research_conductor.py"],
        ),
    ]
    checks = [run(name, argv, raw / "logs", deadline=300) for name, argv in jobs]
    checks.append(dict(name="zero_preexisting_importers", passed=not existing, observed=existing))
    tracer = Coverage(data_file=str(raw / ".coverage"), config_file=False)
    tracer.set_option("report:exclude_lines", [])
    tracer.load()
    files: list[Json] = []
    for path in OWNED:
        _, statements, excluded, missing, _ = tracer.analysis2(str(ROOT / path))
        files.append(
            dict(path=path, statements=len(statements), excluded=excluded, missing=missing)
        )
    total = sum(f["statements"] for f in files)
    missing_total = sum(len(f["missing"]) for f in files)
    coverage = dict(
        percent_covered=100 * (total - missing_total) / max(1, total),
        excluded=sum(len(f["excluded"]) for f in files),
        per_file=files,
    )
    checks.append(
        dict(
            name="owned_statement_coverage",
            passed=bool(total) and missing_total == 0 and coverage["excluded"] == 0,
            observed=coverage,
        )
    )
    return checks, coverage


def health_run(raw: Path) -> Json:
    """The requested full suite has a safety cap and no scientific gate authority."""
    began = time.monotonic()
    receipts = []
    saved = raw / "repository_health.receipt.json"
    if saved.is_file():
        receipt = read(reference(saved))
        for stream in ("stdout", "stderr"):
            ref = reference(Path(receipt[stream + "_path"]))
            require(ref["sha256"] == receipt[stream + "_sha256"], "health_receipt_log_drift")
            receipt[stream + "_reference"] = ref
    else:
        receipts.append(
            run(
                "older_audit_suites",
                [
                    str(ROOT / ".venv/bin/pytest"),
                    "-n0",
                    "-o",
                    "addopts=",
                    "--no-cov",
                    "-q",
                    "tests/python/test_prospective_decision_audit_9801.py",
                    "tests/python/test_dialogue_admission_9810.py",
                    "tests/python/test_dialogue_prospective_energy_9812.py",
                    "tests/python/test_dialogue_shifted_self_learning_9813.py",
                    "tests/python/test_experiment_7891_v685_authority_lifecycle.py",
                    "tests/python/test_restricted_decision_audit_8210.py",
                ],
                raw,
                deadline=180,
            )
        )
        receipt = run(
            "repository_health",
            [str(ROOT / ".venv/bin/pytest"), "tests/python", "-q"],
            raw,
            deadline=max(0.1, 600 - (time.monotonic() - began)),
        )
    receipts.append(receipt)
    return dict(
        ran=receipts,
        passed=[r["name"] for r in receipts if r["passed"]],
        failed=[r["name"] for r in receipts if not r["passed"]],
        timeouts=[r["name"] for r in receipts if r["timed_out"]],
        wall_time_s=sum(r["duration_s"] for r in receipts),
        affects_gate=False,
    )


def build(
    work: Json,
    data: Json,
    checks: list[Json],
    coverage: Json,
    health: Json,
    date: str,
    duration: float,
    phases: Json,
    started: int,
) -> Json:
    """Keep administrative completeness distinct from the preregistered science."""
    complete = bool(
        REQUIRED <= {c["name"] for c in checks}
        and all(c["passed"] for c in checks)
        and coverage["percent_covered"] == 100.0
        and coverage["excluded"] == 0
    )
    verdict = (
        (
            "positive"
            if all(
                data[k]
                for k in (
                    "prospective_energy_increment_score",
                    "independent_generalization_score",
                    "shifted_learning_signal_score",
                )
            )
            else "null"
        )
        if complete
        else "disqualified"
    )
    result = dict(data)
    result.update(
        experiment_id=9814,
        milestone="2026.12.829",
        task_id="exp9814-dialogue-decision-audit",
        run_date=date,
        duration_s=duration,
        phase_timings_s=phases,
        phase_timing_basis="cumulative monotonic elapsed seconds",
        runner_identity=dict(cli=CLI, python=sys.executable, pid=os.getpid()),
        task_classification="synthesis_only",
        random_seed=SEED,
        MODEL_SPECS=[],
        target_model="not_applicable_no_model_load",
        inference_substrate="cpu_dialogue_decision_audit_v829",
        inference_substrate_class="no_model_load",
        generated_tokens=0,
        verifier_is_oracle=False,
        gate_policy=POLICY,
        health_run=health,
        honest_verdict=f"complete_{verdict}_v829_dialogue_decision_audit",
        verdict_class=verdict,
        dialogue_audit_complete_score=int(complete),
        seals_authenticated_before_label_open=bool(
            work["seals_authenticated"]
            and work["authentication_monotonic_ns"] < work["label_open_monotonic_ns"]
        ),
        authentication_monotonic_timestamp_ns=work["authentication_monotonic_ns"],
        label_open_monotonic_timestamp_ns=work["label_open_monotonic_ns"],
        test300_label_open_count=1,
        source_references=work["source_references"],
        opening_receipt_reference=work["opening_receipt_reference"],
        opened_labels_reference=work["opened_labels_reference"],
        code_references=[reference(ROOT / p) for p in [*OWNED, TEST]],
        inspection_root=str(ROOT),
        owned_statement_coverage=coverage,
        gate_check_summary=checks,
        preconditions_checked=dict(
            admission_authenticated=True,
            static_seal_authenticated=True,
            online_seal_authenticated=True,
            no_producer_imports=True,
            independent_query_unit=True,
            preregistered_protocol_authenticated=True,
            no_model_load=True,
        ),
        sample_size_budget=dict(
            independent_test_queries=300,
            bootstrap_draws=DRAWS,
            domain="HaluEval/dialogue",
            claims_limited_to_single_domain=True,
        ),
        methodology="Authenticate frozen admission and prediction seals before a single evaluator read; shared paired independent-query bootstrap; no fitting, selection, model loads or forward calls. Undefined accepted risk cannot pass. All descriptive slices and paper leads are excluded from scientific gates.",
        scientific_limitations=[
            "One single-domain test cohort; no universal or cross-domain energy efficacy claim.",
            "Seven static pairwise intervals are reported without post-hoc selection; joint gate requires both prespecified controls.",
            "Online signal requires AUROC and Brier lower bounds >0 versus both prespecified controls and nonempty acceptance.",
            "CRC and inherited shadows are descriptive; no formal coverage or certification claim.",
        ],
        current_work_receipts=build_current_work_receipt(
            run_id=str(started),
            owner_pid=os.getpid(),
            events=[],
            inference_substrate="cpu_dialogue_decision_audit_v829",
            inference_substrate_class="no_model_load",
            inference_substrate_details=dict(
                operation="authenticated_independent_query_paired_bootstrap"
            ),
            execution_venue="host",
            started_monotonic_ns=started,
            ended_monotonic_ns=time.monotonic_ns(),
        ),
    )
    for key in (
        "prospective_energy_increment_score",
        "independent_generalization_score",
        "shifted_learning_signal_score",
    ):
        result[key] = int(complete) * data[key]
    result["reproducibility_checksum"] = canonical_hash(data)
    return result


def restore_labels(work: Json, value: Json) -> Json:
    """Recover only authenticated retained scalars, preserving the original opening."""
    receipt = read(value["opening_receipt_reference"])
    require(
        receipt["sources"] == work["source_references"]
        and receipt["authentication_monotonic_ns"] < receipt["label_open_monotonic_ns"],
        "opening_drift",
    )
    retained = read(value["opened_labels_reference"])
    require(retained["evaluator_reference"] == work["label_reference"], "evaluator_link_drift")
    work.update(
        authentication_monotonic_ns=receipt["authentication_monotonic_ns"],
        label_open_monotonic_ns=receipt["label_open_monotonic_ns"],
        opened_labels_reference=value["opened_labels_reference"],
        opening_receipt_reference=value["opening_receipt_reference"],
        labels_opened=True,
    )
    labels: Json = retained["labels"]
    return labels


def replay(path: Path) -> Json:
    """Recompute from authenticated retained labels; never reopen the evaluator."""
    try:
        value: Json = json.loads(path.read_bytes())
        for ref in [*value["source_references"], *value["code_references"]]:
            read(ref) if Path(ref["path"]).suffix == ".json" else require(
                reference(Path(ref["path"])) == ref, "code_drift"
            )
        work = authenticate(Path(value["inspection_root"]))
        require(work["source_references"] == value["source_references"], "source_drift")
        labels = restore_labels(work, value)
        require(
            work["authentication_monotonic_ns"] == value["authentication_monotonic_timestamp_ns"]
            and work["label_open_monotonic_ns"] == value["label_open_monotonic_timestamp_ns"],
            "opening_drift",
        )
        data = audit(work, labels)
        require(value["reproducibility_checksum"] == canonical_hash(data), "scientific_checksum")
        score_keys = {
            "prospective_energy_increment_score",
            "independent_generalization_score",
            "shifted_learning_signal_score",
        }
        require(
            all(value[k] == v for k, v in data.items() if k not in score_keys),
            "scientific_field_drift",
        )
        for check in value["gate_check_summary"]:
            for key in ("stdout_reference", "stderr_reference"):
                if key in check:
                    require(reference(Path(check[key]["path"])) == check[key], "gate_log_drift")
        rebuilt = build(
            work,
            data,
            value["gate_check_summary"],
            value["owned_statement_coverage"],
            value["health_run"],
            value["run_date"],
            value["duration_s"],
            value["phase_timings_s"],
            1,
        )
        require(
            all(
                value[k] == rebuilt[k]
                for k in [
                    *score_keys,
                    "dialogue_audit_complete_score",
                    "verdict_class",
                    "honest_verdict",
                    "milestone",
                    "target_model",
                    "gate_policy",
                ]
            ),
            "gate_or_identity_drift",
        )
        return dict(passed=True, evaluator_reopened=False)
    except (OSError, ValueError, KeyError, TypeError) as error:
        return dict(passed=False, error=str(error))


def main(argv: list[str] | None = None) -> int:
    """Run current gates, bounded historical health, then publish checked final bytes."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--date", default="20261205")
    parser.add_argument("--output", type=Path, default=ROOT / "results" / (NAME + ".json"))
    parser.add_argument("--cold-replay", type=Path)
    parser.add_argument(
        "--resume", type=Path, help="reuse retained labels and completed health receipt"
    )
    args = parser.parse_args(argv)
    if args.cold_replay:
        result = replay(args.cold_replay)
        print(json.dumps(result), flush=True)
        return int(not result["passed"])
    began, started = time.monotonic(), time.monotonic_ns()
    previous = json.loads(args.resume.read_bytes()) if args.resume else None
    if previous:
        if not previous["health_run"]["ran"]:
            saved = args.resume.parent / "health"
            require(
                (saved / "repository_health.receipt.json").is_file(), "resume_health_incomplete"
            )
            previous["health_run"] = health_run(saved)
        began = previous["current_work_receipts"]["started_monotonic_ns"] / 1e9
    raw = args.output.parent / "raw" / NAME / str(started)
    raw.mkdir(parents=True, exist_ok=True)
    work = authenticate(ROOT)
    phases = {"01_authentication_complete": time.monotonic() - began}
    labels = restore_labels(work, previous) if previous else open_labels(work)
    phases["02_label_open_complete"] = time.monotonic() - began
    progress("scientific_reduction_before")
    data = audit(work, labels)
    phases["03_scientific_reduction_complete"] = time.monotonic() - began
    progress("scientific_reduction_after owned_gates_before")
    checks, coverage = qualify(raw / "checks")
    phases["04_owned_gates_complete"] = time.monotonic() - began
    health = dict(ran=[], passed=[], failed=[], timeouts=[], wall_time_s=0.0, affects_gate=False)
    candidate = raw / "candidate.json"
    py = str(ROOT / ".venv/bin/python")
    for name, command in [
        ("cold_replay", [CLI, "--cold-replay", str(candidate)]),
        ("verifier_check", ["scripts/adversarial_verify.py", "--json", str(candidate)]),
        ("row_lint", ["scripts/verdict_row_consistency_lint.py", "--strict", str(candidate)]),
    ]:
        atomic_json(
            candidate,
            build(
                work,
                data,
                checks,
                coverage,
                health,
                args.date,
                time.monotonic() - began,
                phases,
                started,
            ),
        )
        receipt = run(name, [py, *command], raw / "artifact_checks", deadline=300)
        checks.append(verifier_check(receipt) if name == "verifier_check" else receipt)
    phases["05_artifact_gates_complete"] = time.monotonic() - began
    progress("gating_after historical_health_before")
    health = previous["health_run"] if previous else health_run(raw / "health")
    phases["06_health_complete"] = time.monotonic() - began
    progress("historical_health_after publication_before")
    value = build(
        work, data, checks, coverage, health, args.date, time.monotonic() - began, phases, started
    )
    atomic_json(candidate, value)
    final_checks = []
    for name, command in [
        ("cold_replay", [CLI, "--cold-replay", str(candidate)]),
        ("verifier_check", ["scripts/adversarial_verify.py", "--json", str(candidate)]),
        ("row_lint", ["scripts/verdict_row_consistency_lint.py", "--strict", str(candidate)]),
    ]:
        receipt = run(name, [py, *command], raw / "final_checks", deadline=300)
        final_checks.append(verifier_check(receipt) if name == "verifier_check" else receipt)
    require(all(c["passed"] for c in final_checks), "final_artifact_checks_failed")
    atomic_json(args.output, value)
    progress(
        f"published {args.output} verdict={value['verdict_class']} audit_complete={value['dialogue_audit_complete_score']}"
    )
    return int(not value["dialogue_audit_complete_score"])
