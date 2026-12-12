"""Audit sealed MuSR decisions. Never fit on TEST outcomes."""

from __future__ import annotations

import argparse
from copy import deepcopy
from datetime import UTC, datetime
import hashlib
import json
import math
import os
from pathlib import Path
import sys
import threading
import time
from typing import Any

from coverage import Coverage
import numpy as np

from carnot.reporting.current_work_receipt import atomic_json, canonical_hash
from carnot.reporting.mmlu_admission_10134 import verifier_check
from carnot.reporting.mmlu_decision_audit_10137 import holm, new_clock
from carnot.reporting.nlifever_decision_audit_9935 import bootstrap_distribution, mask_summary
from carnot.reporting.pad512_runtime_runner_9774 import command
from carnot.reporting.prospective_decision_audit_9801 import metrics, read, reference, require
from carnot.reporting.truthfulqa_decision_audit_10028 import ci
from carnot.testing.code_importers import code_importers

Json = dict[str, Any]
ROOT = Path(__file__).resolve().parents[3]
NAME = "experiment_10158_v855_musr_decision_audit"
CLI = f"scripts/experiments/{NAME}.py"
TEST = "tests/python/test_musr_decision_audit_10158.py"
SPEC = "openspec/capabilities/v855-musr-decision-audit-10158/spec.md"
OWNED = ["python/carnot/reporting/musr_decision_audit_10158.py", CLI]
PRIMARY, CONTROL = "localized_contrastive_energy", "probability_length_rich"
BOOTSTRAP_SEED, DRAWS = 10141, 10000
REQUIRED = {
    "ast_importers",
    "owned_pytest",
    "ruff",
    "format",
    "mypy",
    "spec",
    "owned_statement_coverage",
    "cold_replay",
    "verifier_check",
    "row_lint",
}
PINS = {
    "results/experiment_10141_v853_musr_cohort_authority.json": "sha256:e83212d35dc17da3dcfad12e3d44f6a23e7b6b426806c303627d13e181f8a564",
    "results/experiment_10157_v855_musr_prospective_energy.json": "sha256:8925fb1292f058a6e2e1cc01366f945f5a5db8337919f10b15eb9922294a49b3",
    "results/experiment_10148_v854_musr_shifted_self_learning.json": "sha256:0d30240dfba8cf22cf930cf9a3e201ec856b928cee812d38d4b3924a43464362",
}


def progress(phase: str) -> None:
    print(f"[exp10158] phase={phase} timestamp={datetime.now(UTC).isoformat()}", flush=True)


def authenticate(root: Path) -> Json:
    """Authenticate public producer bytes before any evaluator access."""
    progress("authentication_before_TEST90_closed")
    refs: list[Json] = []

    def load(ref: Json) -> Json:
        require("evaluator_vault" not in ref["path"], "private_authentication_access")
        value = read(ref)
        refs.append(ref)
        return dict(value)

    cohort, static, online = [load(dict(path=str(root / p), sha256=h)) for p, h in PINS.items()]
    require(
        cohort["experiment_id"] == 10141
        and cohort["musr_cohort_authority_ready_score"] == 1
        and cohort["evaluator_vault_unopened"],
        "cohort_identity",
    )
    require(
        static["experiment_id"] == 10157
        and static["musr_static_predictions_ready_score"] == 1
        and static["test_label_access_count"] == 0
        and not static["evaluator_vault_opened"],
        "static_identity",
    )
    require(
        online["experiment_id"] == 10148
        and online["musr_online_predictions_ready_score"] == 1
        and online["test_label_access_count"] == online["calibration_label_access_count"] == 0
        and not online["evaluator_vault_opened"],
        "online_identity",
    )
    roster = load(cohort["public_roster_reference"])["rows"]
    role = load(cohort["role_seal_reference"])
    require(
        role["public_roster_reference"] == cohort["public_roster_reference"]
        and role["random_seed"] == BOOTSTRAP_SEED
        and role["roles_sealed_timestamp_ns"]
        == cohort["roles_sealed_timestamp_ns"]
        < cohort["label_materialization_timestamp_ns"],
        "role_seal",
    )
    predictions, heads = [
        load(static[k]) for k in ("sealed_predictions_reference", "fitted_heads_reference")
    ]
    for value in (static, predictions, heads):
        payload = dict(value)
        require(
            payload.pop("reproducibility_checksum") == canonical_hash(payload), "static_checksum"
        )
        require(
            value["test_label_access_count"] == 0 and not value["evaluator_vault_opened"],
            "static_exposure",
        )
    require(
        heads["frozen_parameters_sha256"]
        == canonical_hash(dict(heads=heads["heads"], choices=heads["choices"])),
        "head_seal",
    )
    seal = load(online["online_seal_reference"])
    ow, oh, op = [
        load(seal[k]) for k in ("work_reference", "heads_reference", "predictions_reference")
    ]
    require(
        seal["test_label_access_count"] == 0
        and not seal["evaluator_vault_opened"]
        and seal["predictions_reference"] == online["online_predictions_reference"]
        and seal["heads_reference"] == online["online_heads_reference"]
        and online["reproducibility_checksum"]
        == canonical_hash(dict(work=ow, heads=oh, predictions=op)),
        "online_seal",
    )
    for obj in (static, online, seal):
        for ref in obj.get("code_references", []):
            require(reference(Path(ref["path"])) == ref, "producer_code_drift")
            refs.append(ref)
    wanted = [r["item_id"] for r in roster[210:]]
    arms = sorted(heads["heads"])
    online_arms = sorted({r["arm"] for r in op["test_predictions"]})
    require(
        len(roster) == len(set(r["item_id"] for r in roster)) == 300
        and [r["static_role"] for r in roster]
        == ["TRAIN120"] * 120 + ["CAL90"] * 90 + ["TEST90"] * 90
        and [(r["item_id"], r["static_role"]) for r in predictions["rows"]]
        == [(r["item_id"], r["static_role"]) for r in roster],
        "roster_support",
    )
    require(
        len(arms) == 31
        and len(online_arms) == 8
        and all(set(r["arms"]) == set(arms) for r in predictions["rows"])
        and not any(set(wanted).intersection(e.get("label_item_ids", [])) for e in heads["audit"]),
        "arm_exposure_support",
    )
    require(
        [r["item_id"] for r in ow["rows"]] == [r["item_id"] for r in roster]
        and all("label" not in r for r in ow["rows"]),
        "online_roster",
    )
    for arm in online_arms:
        rows = [r for r in op["test_predictions"] if r["arm"] == arm]
        require(
            [r["item_id"] for r in rows] == wanted
            and all(r["role"] == "TEST90" and r["block"] == 4 for r in rows),
            "online_panel",
        )
    require(
        cohort["evaluator_vault_reference"]["sha256"]
        == "sha256:d76b8acb7ec69579dccef3a9662d8affd935297548d6f5e157cdb3fec79ea2b1",
        "vault_pin",
    )
    progress("authentication_after_TEST90_closed")
    return dict(
        test_rows=roster[210:],
        static_rows=predictions["rows"][210:],
        online_rows=op["test_predictions"],
        heads=heads,
        arms=arms,
        online_arms=online_arms,
        online=online,
        source_references=refs,
        label_reference=cohort["evaluator_vault_reference"],
        seals_authenticated=True,
        authentication_ns=time.monotonic_ns(),
        opening_marker=str(root / "results/raw" / NAME / "one_shot_opening.json"),
        target_model=online["target_model"],
    )


def open_labels(work: Json) -> Json:
    """Read evaluator bytes once after a durable exclusive receipt."""
    require(work["seals_authenticated"], "seal_authentication_required")
    marker = Path(work["opening_marker"])
    require(not marker.exists(), "labels_already_opened")
    marker.parent.mkdir(parents=True, exist_ok=True)
    receipt = dict(
        sources=work["source_references"],
        evaluator_reference=work["label_reference"],
        authentication_ns=work["authentication_ns"],
        opening_ns=time.monotonic_ns(),
        test90_label_open_count=1,
    )
    with marker.open("x") as stream:
        json.dump(receipt, stream)
        stream.flush()
        os.fsync(stream.fileno())
    descriptor = os.open(marker.parent, os.O_RDONLY)
    os.fsync(descriptor)
    os.close(descriptor)
    progress("TEST90_single_open_before")
    raw = Path(work["label_reference"]["path"]).read_bytes()
    require(
        "sha256:" + hashlib.sha256(raw).hexdigest() == work["label_reference"]["sha256"],
        "vault_hash",
    )
    wanted = {r["item_id"] for r in work["test_rows"]}
    rows = [r for r in json.loads(raw)["rows"] if r["item_id"] in wanted]
    labels = {r["item_id"]: r["label"] for r in rows}
    require(
        len(rows) == len(labels) == 90
        and set(labels) == wanted
        and all(type(v) is int and v in (0, 1) for v in labels.values()),
        "label_support",
    )
    retained = marker.parent / "opened_test_labels.json"
    atomic_json(retained, dict(labels=labels, evaluator_reference=work["label_reference"]))
    work.update(
        opening_receipt_reference=reference(marker), opened_labels_reference=reference(retained)
    )
    progress("TEST90_single_open_after_count=1")
    return labels


def restore_labels(work: Json, value: Json) -> Json:
    receipt, retained = [
        read(value[k]) for k in ("opening_receipt_reference", "opened_labels_reference")
    ]
    require(
        receipt["sources"] == work["source_references"]
        and receipt["test90_label_open_count"] == 1
        and receipt["authentication_ns"] < receipt["opening_ns"]
        and receipt["evaluator_reference"]
        == retained["evaluator_reference"]
        == work["label_reference"],
        "opening_drift",
    )
    work.update({k: value[k] for k in ("opening_receipt_reference", "opened_labels_reference")})
    return dict(retained["labels"])


def bootstrap_indices(y: Any, draws: int) -> Any:
    y = np.asarray(y)
    require(y.ndim == 1 and set(y) == {0, 1} and draws > 0, "bootstrap_class_support")
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    ids = rng.integers(len(y), size=(draws, len(y)))
    bad = np.where(np.ptp(y[ids], axis=1) == 0)[0]
    while len(bad):
        ids[bad] = rng.integers(len(y), size=(len(bad), len(y)))
        bad = bad[np.ptp(y[ids[bad]], axis=1) == 0]
    return ids


def primary_pass(value: Json) -> bool:
    return all(value[k]["lower"] > 0 for k in ("auroc", "brier"))


def paired(t: str, c: str, dist: Json, measured: Json, checksum: str) -> Json:
    value: Json = dict(
        treatment=t,
        control=c,
        seed=BOOTSTRAP_SEED,
        draws=DRAWS,
        sampling_unit="TEST90 narrative",
        shared_draws_checksum=checksum,
        direction="Positive favors treatment",
    )
    for key, sign in (("auroc", 1), ("brier", -1)):
        delta = sign * (dist[t][key] - dist[c][key])
        point = sign * (measured[t][key] - measured[c][key])
        value[key] = dict(
            ci(delta, point), p_value=float((1 + np.sum(delta - point >= point)) / (len(delta) + 1))
        )
    return value


def audit(work: Json, labels: Json) -> Json:
    """Reduce frozen arms on shared paired narrative draws."""
    progress(f"bootstrap_before_draws={DRAWS}_seed={BOOTSTRAP_SEED}")
    roster = work["test_rows"]
    require(set(labels) == {r["item_id"] for r in roster}, "outcome_support")
    y = np.asarray([labels[r["item_id"]] for r in roster])
    ids = bootstrap_indices(y, DRAWS)
    checksum = canonical_hash(ids.tolist())
    panels = {a: [r["arms"][a] for r in work["static_rows"]] for a in work["arms"]}
    panels.update(
        {
            a: [
                dict(probability=r["p_error"], decision=r["decision"])
                for r in work["online_rows"]
                if r["arm"] == a
            ]
            for a in work["online_arms"]
        }
    )
    p, measured, dist, contributions = {}, {}, {}, {}
    for arm, values in panels.items():
        scores = np.asarray([v["probability"] for v in values])
        require(
            scores.shape == (90,)
            and bool(np.isfinite(scores).all())
            and bool(((scores >= 0) & (scores <= 1)).all()),
            "prediction_support",
        )
        p[arm] = scores
        measured[arm] = metrics(
            scores,
            y,
            [
                v.get(
                    "decision", "accept" if v.get("accepts", {}).get("fst_cp", False) else "abstain"
                )
                for v in values
            ],
        )
        dist[arm] = bootstrap_distribution(scores, y, ids)
        measured[arm].update(
            {
                k + "_ci95": np.quantile(dist[arm][k], [0.025, 0.975]).tolist()
                for k in ("auroc", "brier")
            }
        )
        positive, negative = scores[y == 1], scores[y == 0]
        contributions[arm] = [
            float(np.mean((s > negative) + 0.5 * (s == negative)))
            if label
            else float(np.mean((positive > s) + 0.5 * (positive == s)))
            for s, label in zip(scores, y, strict=True)
        ]
        progress("bootstrap_arm_after_" + arm)
    pairs = [
        (PRIMARY, CONTROL),
        ("combined_rich", CONTROL),
        ("cgm_semantic_energy", "cgm_prob_control"),
    ]
    pairs += [(a, CONTROL) for a in work["arms"] if a not in (PRIMARY, CONTROL, "combined_rich")]
    online_pairs = [
        (f"{kind}_from_{source}", f"{baseline}_from_{source}")
        for source in ("mmlu", "ragtruth_summary")
        for kind in ("spline_refit", "kan_cl")
        for baseline in ("frozen", "probability")
    ]
    online_pairs += [
        (f"{kind}_from_ragtruth_summary", f"{kind}_from_mmlu")
        for kind in ("frozen", "spline_refit", "kan_cl", "probability")
    ]
    contrasts = [paired(t, c, dist, measured, checksum) for t, c in pairs + online_pairs]
    strata = {}
    for name in ("murder_mystery", "object_placements", "team_allocation"):
        mask = np.asarray([r["subtask"] == name for r in roster])
        yy = y[mask]
        cell: Json = dict(sample_size=int(mask.sum()), measured=False)
        if set(yy) == {0, 1}:
            ix = bootstrap_indices(yy, DRAWS)
            mm = {a: metrics(p[a][mask], yy, ["abstain"] * len(yy)) for a in (PRIMARY, CONTROL)}
            dd = {a: bootstrap_distribution(p[a][mask], yy, ix) for a in (PRIMARY, CONTROL)}
            cell.update(
                measured=True,
                arm_metrics=mm,
                contrast=paired(PRIMARY, CONTROL, dd, mm, canonical_hash(ix.tolist())),
            )
        strata[name] = cell
    holm(contrasts + [s["contrast"] for s in strata.values() if s["measured"]])
    conformal: Json = {}
    full_rows = [
        dict(item_id=r["item_id"], subtask=r["subtask"], label=int(y[i]), arms={})
        for i, r in enumerate(roster)
    ]
    for arm, values in panels.items():
        policies = {}
        if arm in work["arms"]:
            frozen = work["heads"]["policies"][arm]
            for lane in values[0]["accepts"]:
                mask = np.asarray([v["accepts"][lane] for v in values], dtype=bool)
                require(mask.tolist() == frozen[lane]["accepts"][210:], "frozen_mask_drift")
                policies[lane] = dict(
                    mask_summary(mask, y, ids),
                    target_certificate_claimed=False,
                    calibration_role="Pure-CAL90",
                    risk_scope=frozen[lane].get(
                        "risk_scope", frozen[lane].get("adaptation", "Frozen acceptance diagnostic")
                    ),
                )
            evalues = np.asarray([v["slice_evalue"] for v in values])
            require(
                evalues.tolist() == frozen["slice"]["marginal_evalues"][210:]
                and bool(np.isfinite(evalues).all())
                and bool((evalues >= 0).all()),
                "slice_drift",
            )
            policies["slice"] = dict(
                mean_test_evalue=float(evalues.mean()),
                threshold_exceedance_count=int((evalues >= 10).sum()),
                anytime_valid_claimed=False,
                fresh_null_simulations=False,
                target_certificate_claimed=False,
            )
            conformal[arm] = policies
        for i, row in enumerate(full_rows):
            row["arms"][arm] = dict(
                probability=float(p[arm][i]),
                squared_error=float((p[arm][i] - y[i]) ** 2),
                auc_contribution=contributions[arm][i],
                decision=values[i].get(
                    "decision",
                    "accept" if values[i].get("accepts", {}).get("fst_cp", False) else "abstain",
                ),
                policies=values[i].get("accepts", {}),
                slice_evalue=values[i].get("slice_evalue"),
            )
        progress("policy_arm_after_" + arm)
    rows = [
        dict(
            item_id=r["item_id"],
            subtask=r["subtask"],
            label=r["label"],
            item_metrics={
                a: {k: v for k, v in r["arms"][a].items() if k not in ("policies", "slice_evalue")}
                for a in (PRIMARY, CONTROL)
            },
        )
        for r in full_rows
    ]
    progress("bootstrap_after")
    return dict(
        test_item_count=90,
        bootstrap_draws=DRAWS,
        bootstrap_seed=BOOTSTRAP_SEED,
        shared_bootstrap_draws_checksum=checksum,
        primary_comparison=dict(
            contrasts[0], claim="GAP-ORACLE-DISTINCT", verifier_is_oracle=False
        ),
        combined_rich_comparison=contrasts[1],
        cgm_comparison=contrasts[2],
        paired_contrasts=contrasts,
        arm_metrics=measured,
        cic_audit_summary=dict(
            arms={a: c["cic"] for a, c in conformal.items()},
            citation="https://arxiv.org/abs/2607.04430",
            target_certificate_claimed=False,
        ),
        shift_jev_audit_summary=dict(
            arms={a: c["shift_jev"] for a, c in conformal.items()},
            citation="https://arxiv.org/abs/2610.34329",
            option_permutations_used=False,
            target_certificate_claimed=False,
        ),
        conformal_audit_summary=dict(
            arms=conformal,
            ecrc_lane="betting_ecrc",
            target_certificate_claimed=False,
            scope="Frozen paper proxies. Target exchangeability is unproved. SLICE reuses calibration scores.",
        ),
        subtask_strata_summary=strata,
        zero_shot_transfer_summary=dict(
            source_count=20,
            heads={a: measured[a] for a in work["arms"] if a.endswith("_localized_transfer")},
            refitting_performed=False,
        ),
        shifted_self_learning_summary=dict(
            contrasts=contrasts[len(pairs) :],
            regime_comparison=work["online"]["regime_comparison"],
            runtime_confound=False,
            stream_label_count=120,
            test_updates=0,
            calibration_updates=0,
            shadows={
                k: work["online"]["shadow_summaries"][k] for k in ("cop", "ocira", "shift_jev")
            },
            limitations=work["online"]["regime_comparison"]["limitations"],
        ),
        multiplicity=dict(method="Holm-Bonferroni", secondary_tests_control_primary=False),
        rows=rows,
        per_unit_rows=rows,
        full_rows=full_rows,
    )


def compact(data: Json, raw: Path) -> Json:
    value = dict(data)
    details = {k: value.pop(k) for k in ("full_rows", "conformal_audit_summary")}
    path = raw / ("details_" + canonical_hash(details).removeprefix("sha256:") + ".json")
    atomic_json(path, details)
    value["details_reference"] = reference(path)
    value["conformal_audit_summary"] = dict(
        detail_reference=value["details_reference"],
        arm_count=31,
        target_certificate_claimed=False,
        lanes=[
            "cic",
            "shift_jev",
            "geoca",
            "tecp",
            "cpr",
            "compcrc",
            "fst_cp",
            "betting_ecrc",
            "slice",
        ],
    )
    value["science_checksum"] = canonical_hash(data)
    return value


def build(
    work: Json, data: Json, checks: list[Json], coverage: Json, health: Json, date: str, clock: Json
) -> Json:
    complete = (
        REQUIRED <= {c["name"] for c in checks}
        and all(c["passed"] for c in checks)
        and coverage.get("percent_covered") == 100.0
        and coverage.get("missing") == coverage.get("excluded") == 0
    )
    verdict = (
        ("positive" if primary_pass(data["primary_comparison"]) else "null")
        if complete
        else "disqualified"
    )
    duration = float(time.monotonic() - clock["began"])
    require(math.isfinite(duration) and duration > 0, "invalid_duration_s")
    return dict(
        data,
        experiment_id=10158,
        task_id="exp10158-musr-decision-audit",
        milestone="2026.12.855",
        gate_policy="current_milestone_only_v1",
        random_seed=10158,
        run_date=date,
        honest_verdict=verdict,
        verdict_class=verdict,
        musr_audit_complete_score=int(complete),
        duration_s=duration,
        inference_substrate="no_model_load_musr_sealed_test90_audit_v855",
        inference_substrate_class="no_model_load",
        MODEL_SPECS=[],
        target_model=work["target_model"],
        generated_tokens=0,
        verifier_is_oracle=False,
        owned_statement_coverage=coverage,
        gate_check_summary=checks,
        health_run=health,
        phase_timings_s=deepcopy(clock["phases"]),
        task_timestamps=dict(
            started_at_utc=clock["started_at"],
            ended_at_utc=datetime.now(UTC).isoformat(),
            wall_time_s=duration,
        ),
        task_clock_reference=dict(
            clock="time.monotonic", origin_s=clock["began"], utc_origin=clock["started_at"]
        ),
        runner_identity=dict(executable=sys.executable, pid=os.getpid(), entrypoint=CLI),
        source_references=work["source_references"],
        code_references=[reference(ROOT / p) for p in [*OWNED, TEST, SPEC]],
        opening_receipt_reference=work["opening_receipt_reference"],
        opened_labels_reference=work["opened_labels_reference"],
        test90_label_open_count=1,
        seals_authenticated_before_label_open=True,
        methodology="Audit frozen TEST90 predictions. No model or fit runs. Share 10000 paired draws with seed 10141. Positive requires both primary gain intervals above zero. Secondary tests cannot rescue primary. Policies remain calibration diagnostics.",
        science_keys=sorted(data),
    )


def publish(path: Path, value: Json) -> None:
    value = dict(value)
    value["reproducibility_checksum"] = canonical_hash(value)
    require(
        len(json.dumps(value, indent=2, sort_keys=True).encode()) + 1 < 10_000_000,
        "primary_size_limit",
    )
    atomic_json(path, value)


def replay(path: Path) -> int:
    """Recompute evidence from retained labels without original vault reads."""
    progress("cold_replay_before")
    value = json.loads(path.read_bytes())
    require(
        value.pop("reproducibility_checksum") == canonical_hash(value), "artifact_checksum_drift"
    )
    require(
        value["code_references"] == [reference(ROOT / p) for p in [*OWNED, TEST, SPEC]],
        "code_drift",
    )
    require(
        type(value["duration_s"]) is float
        and math.isfinite(value["duration_s"])
        and value["duration_s"] > 0
        and type(value["random_seed"]) is int,
        "replay_metadata",
    )
    work = authenticate(ROOT)
    labels = restore_labels(work, value)
    data = audit(work, labels)
    detail = read(value["details_reference"])
    require(
        detail == {k: data[k] for k in ("full_rows", "conformal_audit_summary")}
        and canonical_hash(data) == value["science_checksum"],
        "reduction_drift",
    )
    expected = build(
        work,
        compact(data, Path(value["details_reference"]["path"]).parent),
        value["gate_check_summary"],
        value["owned_statement_coverage"],
        value["health_run"],
        value["run_date"],
        new_clock(),
    )
    ignored = {
        "duration_s",
        "phase_timings_s",
        "task_timestamps",
        "task_clock_reference",
        "runner_identity",
    }
    require(
        all(value[k] == v for k, v in expected.items() if k not in ignored)
        and value["health_run"]["affects_gate"] is False,
        "aggregate_drift",
    )
    progress("cold_replay_after_vault_reads=0")
    return 0


def run(name: str, argv: list[str], raw: Path, timeout: float = 300) -> Json:
    progress(name + "_subprocess_before")
    result = command(name, argv, raw, timeout)
    progress(name + "_subprocess_after")
    return dict(result)


def qualify(raw: Path) -> tuple[list[Json], Json]:
    """Gate current files and direct consumers with zero coverage exclusions."""
    consumers = code_importers(ROOT, OWNED, TEST)
    tests = sorted({TEST, *(p for p in consumers if p.startswith("tests/"))})
    py = str(ROOT / ".venv/bin/python")
    config = raw / "coverage.ini"
    raw.mkdir(parents=True, exist_ok=True)
    config.write_text(
        "[run]\ninclude=\n"
        + "".join("    " + str(ROOT / p) + "\n" for p in OWNED)
        + "[report]\nexclude_lines=\n"
    )
    jobs = [
        (
            "owned_pytest",
            [
                "env",
                "--unset=COVERAGE_PROCESS_START",
                "--unset=PYTEST_ADDOPTS",
                "COVERAGE_FILE=" + str(raw / "coverage"),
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
                *tests,
            ],
        ),
        ("spec", [py, "scripts/check_spec_coverage.py", *tests]),
    ]
    checks = [
        dict(
            name="ast_importers", passed=True, observed=consumers, tests=tests, method="python_AST"
        )
    ]
    checks += [run(name, argv, raw / "logs") for name, argv in jobs]
    cov = Coverage(data_file=str(raw / "coverage"), config_file=str(config))
    cov.load()
    files: list[Json] = []
    for path in OWNED:
        _, statements, excluded, missing, _ = cov.analysis2(str(ROOT / path))
        files.append(
            dict(path=path, statements=len(statements), missing=missing, excluded=excluded)
        )
    total = sum(f["statements"] for f in files)
    missing_count = sum(len(f["missing"]) for f in files)
    coverage = dict(
        percent_covered=100.0 * (total - missing_count) / total if total else 0.0,
        missing=missing_count,
        excluded=sum(len(f["excluded"]) for f in files),
        per_file=files,
    )
    checks.append(
        dict(
            name="owned_statement_coverage",
            passed=bool(total)
            and coverage["percent_covered"] == 100.0
            and coverage["excluded"] == 0,
            observed=coverage,
        )
    )
    return checks, coverage


def artifact_checks(path: Path, raw: Path) -> list[Json]:
    py = str(ROOT / ".venv/bin/python")
    jobs = [
        (
            "cold_replay",
            ["env", "--unset=PYTHONPATH", py, str(ROOT / CLI), "--cold-replay", str(path)],
        ),
        ("verifier_check", [py, "scripts/adversarial_verify.py", "--json", str(path)]),
        ("row_lint", [py, "scripts/verdict_row_consistency_lint.py", "--strict", str(path)]),
    ]
    checks = []
    for name, argv in jobs:
        receipt = run(name, argv, raw)
        if name == "verifier_check":
            reports = json.loads(Path(receipt["stdout_reference"]["path"]).read_bytes())["reports"]
            for report in reports:
                for severity in ("warning", "critical"):
                    report.setdefault(
                        severity + "_count",
                        sum(f.get("severity") in {severity, severity[:4]} for f in report["flags"]),
                    )
            receipt.update(
                passed=bool(reports)
                and all(
                    verifier_check(r, receipt["timed_out"], receipt["exit_code"]) for r in reports
                ),
                reports=reports,
            )
        checks.append(receipt)
    return checks


def health_run(raw: Path) -> Json:
    """Retain bounded repository health after current gates."""
    receipt = run(
        "repository_health", [str(ROOT / ".venv/bin/pytest"), "tests/python", "-q"], raw, 120
    )
    failures = [
        line
        for key in ("stdout_reference", "stderr_reference")
        for line in Path(receipt[key]["path"]).read_text(errors="replace").splitlines()
        if line.startswith(("FAILED", "ERROR", "E "))
    ]
    return dict(
        ran=[receipt["argv"]],
        receipts=[receipt],
        failed=[] if receipt["passed"] else [receipt["name"]],
        failure_details=failures,
        timeouts=[receipt["name"]] if receipt["timed_out"] else [],
        cap_s=120,
        affects_gate=False,
    )


def mark(clock: Json, phase: str) -> None:
    end = time.monotonic() - clock["began"]
    clock["phases"][phase] = dict(
        start_s=clock["boundary"], end_s=end, duration_s=end - clock["boundary"]
    )
    clock["boundary"] = end
    progress(phase + "_after")


def heartbeat(stop: Any) -> None:
    while not stop.wait(45):
        progress("heartbeat")


def main(
    argv: list[str] | None = None,
    *,
    started: float | None = None,
    utc_origin: str | None = None,
    phase_timings_s: Json | None = None,
) -> int:
    clock = new_clock(started, utc_origin, phase_timings_s)
    progress("runner_start")
    parser = argparse.ArgumentParser()
    parser.add_argument("--date", choices=["20261212"], default="20261212")
    parser.add_argument("--output", type=Path, default=ROOT / "results" / (NAME + ".json"))
    parser.add_argument("--raw", type=Path)
    parser.add_argument("--cold-replay", type=Path)
    args = parser.parse_args(argv)
    stop = threading.Event()
    thread = threading.Thread(target=heartbeat, args=(stop,), daemon=True)
    thread.start()
    try:
        if args.cold_replay:
            return replay(args.cold_replay)
        raw = (args.raw or args.output.parent / "raw" / NAME / str(time.time_ns())).resolve()
        mark(clock, "launch")
        work = authenticate(ROOT)
        marker = Path(work["opening_marker"])
        labels = (
            restore_labels(
                work,
                dict(
                    opening_receipt_reference=reference(marker),
                    opened_labels_reference=reference(marker.parent / "opened_test_labels.json"),
                ),
            )
            if marker.exists()
            else open_labels(work)
        )
        mark(clock, "authenticated_single_open")
        data = compact(audit(work, labels), raw / "sidecars")
        require(time.monotonic() - clock["began"] <= 3300, "measurement_safety_timeout")
        mark(clock, "measurement")
        checks, coverage = qualify(raw / "checks")
        require(all(c["passed"] for c in checks), "owned_gates_failed")
        mark(clock, "owned_gates")
        health: Json = dict(ran=[], failed=[], timeouts=[], affects_gate=False)
        candidate = raw / "candidate.json"
        publish(candidate, build(work, data, checks, coverage, health, args.date, clock))
        checks += artifact_checks(candidate, raw / "preflight")
        require(all(c["passed"] for c in checks), "artifact_gates_failed")
        publish(candidate, build(work, data, checks, coverage, health, args.date, clock))
        require(
            all(c["passed"] for c in artifact_checks(candidate, raw / "qualified")),
            "qualified_artifact_failed",
        )
        mark(clock, "artifact_gates")
        health = health_run(raw / "health")
        mark(clock, "health_run")
        publish(args.output, build(work, data, checks, coverage, health, args.date, clock))
        progress("publication_after")
        return 0
    finally:
        stop.set()
        thread.join()
