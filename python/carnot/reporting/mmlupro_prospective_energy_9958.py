"""REQ-MMLUPRO-9958: seal prospective decisions before TEST300 labels open.

CPU selectors learn from admitted frozen-logit features. Readiness certifies
custody and execution, while calibration diagnostics retain their assumptions.
"""

from __future__ import annotations

import argparse
from copy import deepcopy
import json
import mmap
from pathlib import Path
import sys
import threading
import time
from typing import Any

from coverage import Coverage
import numpy as np
from scipy.optimize import minimize
from scipy.special import expit

from carnot.reporting import nlifever_prospective_energy_9933 as reference
from carnot.reporting import mmlupro_admission_9957 as admission
from carnot.reporting import dialogue_prospective_energy_9812 as base
from carnot.reporting import prmbench_prospective_energy_9868 as methods
from carnot.reporting import summ_prospective_energy_9894 as timing
from carnot.reporting import tool_prospective_energy_9920 as learners
from carnot.reporting.qa_prospective_energy_9825 import cp_upper
from carnot.reporting.current_work_receipt import canonical_hash
from carnot.reporting.pad512_runtime_runner_9774 import command
from carnot.reporting.ragtruth_admission_v824 import require
from carnot.reporting.static_energy_v822 import temperature
from carnot.testing.code_importers import code_importers

Json = dict[str, Any]
ROOT = Path(__file__).resolve().parents[3]
NAME = "experiment_9958_v840_mmlupro_prospective_energy"
CLI = f"scripts/experiments/{NAME}.py"
TEST = "tests/python/test_v840_mmlupro_prospective_energy_9958.py"
SPEC = "openspec/capabilities/v840-mmlupro-prospective-energy-9958/spec.md"
OWNED = ["python/carnot/reporting/mmlupro_prospective_energy_9958.py", CLI]
POLICY, SEED = "current_milestone_only_v1", 9958
PRIMARY, CONTROL = reference.PRIMARY, reference.CONTROL
SEMANTIC = ["semantic_residual_energy", "semantic_residual_prob_control"]
TRAINED = [
    PRIMARY,
    CONTROL,
    *SEMANTIC,
    "combined_rich",
    "kan_tsl_energy",
    "touckan_energy",
    "svgp_kan_energy",
    "legacy_raw_energy",
    "length_only",
]
TRANSFERS = {"nlifever_transfer": ("nlifever", PRIMARY), **reference.TRANSFERS}
ARMS = [*TRAINED, *TRANSFERS]
QA, REQUIRED = reference.QA, reference.REQUIRED
PINS = {
    "contract": (
        "results/experiment_9952_v840_contract.json",
        "sha256:0b17961e570d4f91d96561bcc124ebf61f044a0c46798c837cd07bea40348001",
    ),
    "authority": admission.PINS[9940],
    "admission": (
        "results/experiment_9957_v840_mmlupro_admission.json",
        "sha256:50b24f2d4f81ee750e2c1cf9cce3eb6803b5bde54cba1c29b2baaa26377747c8",
    ),
}
read, write, publish = reference.read, reference.write, reference.publish
verifier_check = admission.verifier_check
health_run = reference.health_run


def progress(phase: str) -> None:
    """Flush boundaries so supervisors can distinguish CPU work from a stall."""
    print("[exp9958] " + phase, flush=True)


def population(rows: list[Json]) -> None:
    """A question cannot cross fitting, calibration and evaluation roles."""
    require(
        len(rows) == len({r["item_id"] for r in rows}) == len({r["cid"] for r in rows}) == 900
        and [r["selection_order"] for r in rows] == list(range(900))
        and [r["static_role"] for r in rows]
        == ["TRAIN360"] * 360 + ["CAL240"] * 240 + ["TEST300"] * 300
        and all(
            r["item_id"] == f"mmlupro:{r['cid']}" and r["domain"] in admission.DOMAINS for r in rows
        ),
        "population_drift",
    )


def source(root: Path) -> Json:
    """Authenticate public operands and ten retained authorities without decoding labels."""
    progress("authentication_before")
    refs = {k: dict(path=str(root / p), sha256=h) for k, (p, h) in PINS.items()}
    contract, authority, admitted = [read(refs[k]) for k in PINS]
    require(
        all(
            type(v["experiment_id"]) is int
            and v["experiment_id"] == n
            and v["milestone"] == milestone
            for v, n, milestone in [
                (contract, 9952, "2026.12.840"),
                (authority, 9940, "2026.12.839"),
                (admitted, 9957, "2026.12.840"),
            ]
        ),
        "identity_drift",
    )
    refs.update(
        features=admitted["admitted_features_reference"],
        roster=authority["public_roster_reference"],
        role_seal=authority["role_seal_reference"],
    )
    features, public, role_seal = [read(refs[k]) for k in ["features", "roster", "role_seal"]]
    require(
        role_seal["public_roster_sha256"] == refs["roster"]["sha256"] == admission.PUBLIC_PIN
        and role_seal["roles_sealed_timestamp_ns"]
        == authority["roles_sealed_timestamp_ns"]
        < authority["label_materialization_timestamp_ns"]
        and authority["prior_exposure_overlap_count"] == 0,
        "role_seal_drift",
    )
    names = deepcopy(features["feature_names"])
    require(names == dict(admission.FEATURE_NAMES, **admission.ADDITIONS), "feature_schema_drift")
    rows = deepcopy(features["rows"])
    for i, (row, pub) in enumerate(zip(rows, public["rows"], strict=True)):
        require(
            all(row[k] == pub[k] for k in ["item_id", "question_id", "domain", "role", "shard_id"])
            and row["selection_order"] == i,
            "alignment_drift",
        )
        row.update(
            cid=row["question_id"],
            static_role=row["role"],
            answer_length_tertile=row["domain"],
            evidence_length_tertile=row["domain"],
        )
        row["features"]["raw_energy"] = row["features"]["legacy_raw_energy"]
        for group, fields in names.items():
            values = np.asarray(row["features"][group])
            require(values.shape == (len(fields),) and np.isfinite(values).all(), "feature_drift")
    population(rows)
    frozen = {}
    for domain, number in [
        ("nlifever", 9933),
        ("tool", 9920),
        ("readme", 9907),
        ("summ", 9894),
        ("gsmplus", 9881),
        ("prmbench", 9868),
        ("fever_contradiction", 9838),
        ("qa", 9825),
        ("dialogue", 9812),
        ("general", 9799),
    ]:
        refs[domain + "_authority"] = contract[f"retained_exp{number}_reference"]
        prior = read(refs[domain + "_authority"])
        require(
            type(prior["experiment_id"]) is int and prior["experiment_id"] == number,
            "retained_identity",
        )
        refs[domain] = prior["fitted_heads_reference"]
        frozen[domain] = read(refs[domain])["heads"]
    progress("authentication_after")
    return dict(
        root=str(root),
        rows=rows,
        frozen_heads=frozen,
        sources=refs,
        vault=authority["evaluator_labels_reference"],
        feature_names=names,
    )


def authorized_labels(rows: list[Json], vault: Json) -> Any:
    """Decode authorized record slices only; no JSON decoder receives TEST bytes."""
    require(
        bool(rows)
        and len({r["static_role"] for r in rows}) == 1
        and all(
            (r["static_role"] == "TRAIN360" and 0 <= r["selection_order"] < 360)
            or (r["static_role"] == "CAL240" and 360 <= r["selection_order"] < 600)
            for r in rows
        ),
        "annotation_role_forbidden",
    )
    path = Path(vault["path"])
    require(base.ref(path) == vault, "vault_hash_drift")
    result = []
    with (
        path.open("rb") as stream,
        mmap.mmap(stream.fileno(), 0, access=mmap.ACCESS_READ) as memory,
    ):
        for row in rows:
            token = b'"item_id": ' + json.dumps(row["item_id"]).encode()
            index = memory.find(token)
            require(index >= 0 and memory.find(token, index + 1) == -1, "annotation_identity")
            start = memory.rfind(b"\n    {", 0, index) + 1
            end = memory.find(b"\n    }", index) + 6
            require(start > 0 and end > index, "annotation_record_boundary")
            value = json.loads(memory[start:end])
            require(
                value["item_id"] == row["item_id"]
                and value["question_id"] == row["cid"]
                and type(value["y"]) is int
                and value["y"] in [0, 1],
                "annotation_shape",
            )
            result.append(value["y"])
    return np.asarray(result, dtype=float)


def touckan_basis(z: Any, scales: Any) -> tuple[Any, Any]:
    """Bound each univariate branch before averaging so the outer map stays polynomial."""
    leaves = np.tanh(z[:, :, None] * scales)
    xi = leaves.mean(axis=1)
    return np.column_stack((np.ones(len(z)), xi, 2 * xi**2 - 1, 4 * xi**3 - 3 * xi)), leaves


def touckan_loss(theta: Any, z: Any, y: Any) -> tuple[float, Any]:
    """Joint gradients fit inner scales and outer polynomials with binary log loss."""
    scales, coef = theta[:-10].reshape(z.shape[1], 3), theta[-10:]
    phi, leaves = touckan_basis(z, scales)
    logits = phi @ coef
    residual = (expit(logits) - y) / len(y)
    xi = leaves.mean(axis=1)
    slope = coef[1:4] + 4 * xi * coef[4:7] + (12 * xi**2 - 3) * coef[7:10]
    inner = np.einsum("n,nq,ndq,nd->dq", residual, slope, 1 - leaves**2, z) / z.shape[1]
    inner += 0.01 * scales / z.shape[1]
    outer = phi.T @ residual + 0.01 * np.r_[0.0, coef[1:]]
    loss = np.mean(np.logaddexp(0.0, logits) - y * logits) + 0.005 * (
        coef[1:] @ coef[1:] + np.sum(scales**2) / z.shape[1]
    )
    return float(loss), np.r_[inner.ravel(), outer]


def train(arm: str, rows: list[Json], y: Any, primary: Json) -> Json:
    """Matched semantic heads use identical learners; TOUCKAN learns only on TRAIN."""
    require(
        arm in TRAINED
        and bool(rows)
        and all(r["static_role"] == "TRAIN360" and r["selection_order"] < 360 for r in rows),
        "train_only_required",
    )
    if arm in SEMANTIC:
        mapped = [dict(r, features={PRIMARY: r["features"][arm]}) for r in rows]
        head = learners.train(PRIMARY, mapped, y, {})
        head["feature_groups"] = [arm]
        return head
    if arm != "touckan_energy":
        return learners.train(arm, rows, y, primary)
    x = base.matrix(rows, [PRIMARY])
    mean, std = x.mean(0), x.std(0)
    std[std == 0] = 1.0
    z = (x - mean) / std
    initial = np.r_[np.random.default_rng(SEED).normal(0, 0.5, size=x.shape[1] * 3), np.zeros(10)]
    result = minimize(
        touckan_loss,
        initial,
        args=(z, y),
        method="L-BFGS-B",
        jac=True,
        options=dict(maxiter=2000, ftol=1e-12, gtol=1e-7),
    )
    require(result.success and np.isfinite(result.x).all(), "touckan_nonconvergence")
    return dict(
        kind=arm,
        feature_groups=[PRIMARY],
        mean=mean.tolist(),
        std=std.tolist(),
        scales=result.x[:-10].reshape(x.shape[1], 3).tolist(),
        coefficients=result.x[-10:].tolist(),
        fit_role="TRAIN360",
        fit_item_ids=[r["item_id"] for r in rows],
        training_support=len(rows),
        optimizer_success=True,
        optimizer_loss=float(result.fun),
        iterations=int(result.nit),
        citation="https://arxiv.org/abs/2610.29909",
        adaptation="Three bounded univariate tanh branches per dimension; normalized sums and degree-three Chebyshev outer polynomials; jointly learned inner scales and outer binary energy gap; no moment operator or physics benchmark claim",
    )


def raw_score(head: Json, rows: list[Json]) -> Any:
    """Portable TOUCKAN parameters and unchanged legacy scorers determine logits."""
    if head["kind"] == "touckan_energy":
        z = (base.matrix(rows, [PRIMARY]) - head["mean"]) / head["std"]
        return touckan_basis(z, np.asarray(head["scales"]))[0] @ head["coefficients"]
    return reference.raw_score(head, rows)


def probability(head: Json, rows: list[Json]) -> Any:
    """Keep source Platt calibration intact on every zero-shot transfer."""
    cal = head["calibration"]
    return expit(
        cal.get("platt_slope", 1.0) * raw_score(head, rows) / cal["temperature"]
        + cal.get("platt_intercept", 0.0)
    )


def pure_fit(rows: list[Json], y: Any, frozen: Json) -> tuple[Json, Json]:
    """All fitting, temperatures and candidate cuts freeze before CAL is decoded."""
    require(
        len(rows) == 360
        and len({r["cid"] for r in rows}) == 360
        and all(r["static_role"] == "TRAIN360" for r in rows),
        "pure_train_only",
    )
    folds = np.empty(360, dtype=int)
    counts: dict[tuple[int, str], int] = {}
    for i, row in enumerate(rows):
        key = int(y[i]), row["evidence_length_tertile"]
        counts[key] = counts.get(key, 0) + 1
        folds[i] = (counts[key] - 1) % 5
    oof = {arm: np.empty(360) for arm in TRAINED}
    fold_rows = []
    for fold in range(5):
        progress(f"OOF_fold_{fold}_before")
        ti, vi = np.flatnonzero(folds != fold), np.flatnonzero(folds == fold)
        tr, vr = [rows[i] for i in ti], [rows[i] for i in vi]
        heads: Json = {}
        for arm in TRAINED:
            progress(f"OOF_fold_{fold}_arm_{arm}")
            heads[arm] = train(arm, tr, y[ti], heads.get(PRIMARY, {}))
            oof[arm][vi] = raw_score(heads[arm], vr)
        fold_rows.append(
            dict(
                train_indices=ti.tolist(),
                validation_indices=vi.tolist(),
                train_cids=[r["cid"] for r in tr],
                validation_cids=[r["cid"] for r in vr],
            )
        )
        progress(f"OOF_fold_{fold}_after")
    heads, choices = {}, {}
    for arm in ARMS:
        progress("full_train_before_" + arm)
        if arm in TRANSFERS:
            domain, name = TRANSFERS[arm]
            head = deepcopy(frozen[domain][name])
            p = probability(head, rows)
            choice = dict(
                temperature=head["calibration"]["temperature"],
                calibration_source="unchanged retained source",
                zero_refitting=True,
            )
        else:
            chosen, losses = temperature(oof[arm], y)
            head = train(arm, rows, y, heads.get(PRIMARY, {}))
            head["calibration"] = dict(temperature=chosen, calibration_role="TRAIN360_OOF5")
            p = expit(oof[arm] / chosen)
            choice = dict(
                temperature=chosen, temperature_logloss=losses, oof_raw_logits=oof[arm].tolist()
            )
        heads[arm] = head
        choice.update(
            folds=fold_rows,
            threshold_sequence=np.unique(np.quantile(p, np.arange(3, 19) / 20)).tolist(),
            selection_role="TRAIN360 only",
            cal240_access=False,
        )
        choices[arm] = choice
        progress("full_train_after_" + arm)
    return heads, choices


def hgcrc(rows: list[Json], p: Any, y: Any, cuts: list[float]) -> Json:
    """Simultaneous bounds across eight leaves and frozen cuts avoid CAL selection bias."""
    groups = {}
    delta = 0.05 / (8 * len(cuts))
    for domain in admission.DOMAINS:
        mask = np.asarray([r["domain"] == domain for r in rows])
        grid: list[Json] = []
        for cut in cuts:
            selected = mask & (p <= cut)
            n, k = int(selected.sum()), int(y[selected].sum())
            upper = cp_upper(k, n, delta) if n else 1.0
            grid.append(
                dict(
                    threshold=cut,
                    accepted_count=n,
                    errors=k,
                    upper_risk=upper,
                    certified=bool(n and upper is not None and upper <= 0.1),
                )
            )
        legal = [r for r in grid if r["certified"]]
        chosen = max(legal, key=lambda r: r["accepted_count"]) if legal else None
        groups[domain] = dict(
            calibration_count=int(mask.sum()),
            certified=chosen is not None,
            threshold=chosen["threshold"] if chosen else None,
            grid=grid,
        )
    return dict(
        groups=groups,
        delta_per_group=0.05 / 8,
        delta_per_candidate=delta,
        diagnostic_only=True,
        target_certificate_claimed=False,
        citation="https://arxiv.org/abs/2607.24562",
        adaptation="Single-level eight-domain simultaneous leaf/candidate CP; no parent fallback",
        assumptions="Selected class-balanced source does not establish exchangeability or stable group-conditional risk",
    )


def monotonicity(p: Any, fst: Json) -> Json:
    """Increasing accepted-risk budgets must yield nested acceptance on every scored item."""
    masks = [
        np.asarray(p <= fst["targets"][str(a)]["threshold"])
        if fst["targets"][str(a)]["threshold"] is not None
        else np.zeros(len(p), dtype=bool)
        for a in [0.1, 0.2, 0.4]
    ]
    violations = [int(np.sum(left & ~right)) for left, right in zip(masks, masks[1:])]
    return dict(
        passed=sum(violations) == 0,
        violation_count=sum(violations),
        pair_violation_counts=violations,
        alphas=[0.1, 0.2, 0.4],
        evaluated_item_count=len(p),
        accepted_counts=[int(v.sum()) for v in masks],
        citation="https://arxiv.org/abs/2605.12668",
        adaptation="Static FST acceptance nesting check; no online optimization, online coverage or regret guarantee claimed",
    )


def clift(p: Any, y: Any, cuts: list[float]) -> Json:
    """Certify a frozen two-polarity bank against CAL labels with simultaneous bounds."""
    bank = []
    for polarity in [1, -1]:
        grid: list[Json] = []
        for cut in cuts:
            selected = (p <= cut) if polarity == 1 else (p >= cut)
            n = int(selected.sum())
            errors = int((y[selected] if polarity == 1 else 1 - y[selected]).sum())
            upper = cp_upper(errors, n, 0.05 / (2 * len(cuts))) if n else 1.0
            lift = (1 - upper) - 0.5 if upper is not None else -0.5
            grid.append(
                dict(
                    threshold=cut,
                    support=n,
                    errors=errors,
                    upper_error=upper,
                    lower_lift=lift,
                    certified=bool(n and lift > 0),
                )
            )
        legal = [r for r in grid if r["certified"]]
        chosen = max(legal, key=lambda r: r["support"]) if legal else None
        bank.append(
            dict(
                polarity=polarity,
                signed_trust_weight=polarity * chosen["lower_lift"] if chosen else 0.0,
                chosen=chosen,
                grid=grid,
            )
        )
    return dict(
        bank=bank,
        calibration_role="CAL240",
        candidate_source="TRAIN360 frozen",
        citation="https://arxiv.org/abs/2610.06829",
        diagnostic_only=True,
        target_certificate_claimed=False,
        adaptation="Polarity-aware confidence-lift bank of scalar item signals, simultaneous CP; no URL traces, judge reward, web-agent training or CTS reproduction",
        assumptions="CAL binomial model and stable signal correctness are unestablished on selected cohorts",
    )


csa = reference.csa


def fit(work: Json) -> Json:
    """Decode TRAIN, freeze heads and choices, then decode CAL; never decode TEST."""
    rows = work["rows"]
    population(rows)
    progress("TRAIN360_label_access_before")
    y = authorized_labels(rows[:360], work["vault"])
    audit: list[Json] = [
        dict(phase="train360_fit", label_item_ids=[r["item_id"] for r in rows[:360]])
    ]
    progress("TRAIN360_label_access_after; ten_arm_OOF_fitting_before")
    heads, choices = pure_fit(rows[:360], y, work["frozen_heads"])
    frozen_hash = canonical_hash(dict(heads=heads, choices=choices))
    audit.append(
        dict(
            phase="all_heads_and_choices_frozen",
            sha256=frozen_hash,
            cal240_touched_before_pure_cert=False,
        )
    )
    progress("ten_arm_OOF_fitting_after; Pure_CAL240_certification_before")
    cy = authorized_labels(rows[360:600], work["vault"])
    require(int((cy == 0).sum()) == 120, "cal_class_balance")
    audit.append(
        dict(phase="cal240_certification", label_item_ids=[r["item_id"] for r in rows[360:600]])
    )
    predictions = [
        dict(item_id=r["item_id"], cid=r["cid"], static_role=r["static_role"], arms={})
        for r in rows
    ]
    policies, diagnostics = {}, {}
    for arm in ARMS:
        progress("certification_arm_before_" + arm)
        raw = raw_score(heads[arm], rows)
        p = probability(heads[arm], rows)
        require(np.isfinite(raw).all() and np.isfinite(p).all(), "nonfinite_predictions")
        cp, cuts = p[360:600], choices[arm]["threshold_sequence"]
        fst = learners.fst_cp(cp, cy, cuts)
        policies[arm] = dict(
            lane_a=learners.lane_a(cp, cy),
            fst_cp=fst,
            hgcrc=hgcrc(rows[360:600], cp, cy, cuts),
            dscp=learners.dscp(rows, p, cy),
            csa=csa(cp, cy, cuts),
            eclosure=methods.eclosure(cp, cy, cuts),
            clift=clift(cp, cy, cuts),
            multialpha=monotonicity(p, fst),
        )
        diagnostics[arm] = dict(TRAIN360=base.metrics(y, p[:360]), CAL240=base.metrics(cy, cp))
        for i, row in enumerate(predictions):
            row["arms"][arm] = dict(
                probability=float(p[i]),
                raw_score=float(raw[i]),
                fst_cp_accept={
                    a: bool(t["threshold"] is not None and p[i] <= t["threshold"])
                    for a, t in fst["targets"].items()
                },
                hgcrc_accept=bool(
                    policies[arm]["hgcrc"]["groups"][rows[i]["domain"]]["threshold"] is not None
                    and p[i] <= policies[arm]["hgcrc"]["groups"][rows[i]["domain"]]["threshold"]
                ),
            )
        progress("certification_arm_after_" + arm)
        if arm in TRANSFERS:
            progress("transfer_scored_" + arm)
    require(
        frozen_hash == canonical_hash(dict(heads=heads, choices=choices))
        and all(
            heads[arm] == work["frozen_heads"][domain][name]
            for arm, (domain, name) in TRANSFERS.items()
        ),
        "head_mutation",
    )
    progress("Pure_CAL240_certification_after; multi_alpha_nesting_after; TEST300_label_access=0")
    return dict(
        multialpha=dict(
            passed=all(p["multialpha"]["passed"] for p in policies.values()),
            arms={a: p["multialpha"] for a, p in policies.items()},
        ),
        heads=heads,
        choices=choices,
        policies=policies,
        predictions=predictions,
        diagnostics=diagnostics,
        audit=audit,
        frozen_parameters_sha256=frozen_hash,
    )


def metadata(date: str, phases: Json) -> Json:
    """Name only the CPU work done here, retaining no historical model invocation claim."""
    return dict(
        experiment_id=9958,
        task_id="exp9958-mmlupro-prospective-energy",
        milestone="2026.12.840",
        run_date=date,
        gate_policy=POLICY,
        inference_substrate="no_model_load_v840_mmlupro_prospective_static",
        inference_substrate_class="no_model_load",
        MODEL_SPECS=[],
        target_model="not_applicable_no_model_load",
        generated_tokens=0,
        verifier_is_oracle=False,
        random_seed=SEED,
        runner_identity=dict(cli=CLI, executable=sys.executable, numpy_version=np.__version__),
        phase_timings_s=deepcopy(phases),
        phase_timing_basis="runner-entry append-only disjoint monotonic spans; no disk mtime; timings never gate",
    )


def seal(data: Json, raw: Path, meta: Json, work: Json) -> Json:
    """Bind all 900 by 21 predictions and portable parameters before TEST evaluation."""
    progress("sealing_before")
    fitted = write(
        raw / "fitted_heads.json",
        dict(
            meta,
            **{k: data[k] for k in ["heads", "choices", "policies", "frozen_parameters_sha256"]},
            feature_names=work["feature_names"],
        ),
    )
    full = write(
        raw / "full_predictions.json",
        dict(meta, rows=data["predictions"], fitted_heads_reference=fitted),
    )
    sealed = write(
        raw / "prediction_seal.json",
        dict(
            meta,
            full_item_count=900,
            predictions_per_item=21,
            label_access_count=600,
            label_access_roles=["TRAIN360", "CAL240"],
            test300_label_access_count=0,
            access_audit=data["audit"],
            source_references=work["sources"],
            fitted_heads_reference=fitted,
            full_prediction_reference=full,
            payload_sha256=canonical_hash(data["predictions"]),
        ),
    )
    progress("sealing_after")
    return dict(
        fitted_heads_reference=fitted,
        full_prediction_reference=full,
        prediction_seal_reference=sealed,
    )


def ready(data: Json, checks: list[Json], coverage: Json) -> int:
    """Only complete current checks gate; historical health cannot change readiness."""
    return int(
        data["multialpha"]["passed"]
        and len(data.get("predictions", [])) == 900
        and all(len(r["arms"]) == 21 for r in data["predictions"])
        and set(REQUIRED) == {c["name"] for c in checks}
        and len(checks) == len(REQUIRED)
        and all(c["passed"] for c in checks)
        and coverage.get("percent_covered") == 100.0
        and coverage.get("missing") == coverage.get("excluded") == 0
    )


def build(
    work: Json,
    data: Json,
    refs: Json,
    checks: list[Json],
    coverage: Json,
    health: Json,
    date: str,
    clock: Json,
) -> Json:
    """Readiness certifies sealed predictions, not effectiveness on unopened TEST labels."""
    score = ready(data, checks, coverage)
    verdict = "positive" if score else "disqualified"
    policies = data["policies"]
    return dict(
        metadata(date, clock["phases"]),
        **refs,
        root=work["root"],
        duration_s=clock["boundary"],
        task_started_at=clock["started_at"],
        task_ended_at=clock["ended_at"],
        task_started_monotonic_ns=clock["started_ns"],
        task_ended_monotonic_ns=clock["ended_ns"],
        honest_verdict="complete_" + verdict + "_v840_mmlupro_prospective_static",
        verdict_class=verdict,
        mmlupro_static_predictions_ready_score=score,
        arm_count=21,
        primary_arm=PRIMARY,
        cal240_touched_before_pure_cert=False,
        fitted_heads_parameters_unchanged=True,
        label_access_count=600,
        label_access_roles=["TRAIN360", "CAL240"],
        test300_label_access_count=0,
        test300_labels_accessed=False,
        source_references=work["sources"],
        evaluator_labels_reference=work["vault"],
        feature_names=work["feature_names"],
        code_references=[base.ref(ROOT / p) for p in [*OWNED, TEST, SPEC]],
        pure_cal240_primary_first_fst_cp_summary=dict(
            primary_arm=PRIMARY,
            primary_alpha=0.1,
            delta_primary=0.05,
            confirmatory_hypothesis_count=1,
            primary=policies[PRIMARY]["fst_cp"],
            primary_numerical_pass=policies[PRIMARY]["fst_cp"]["targets"]["0.1"]["certified"],
            primary_delta_recycled=False,
            other_alphas_diagnostic_only=True,
            diagnostic_arms={a: p["fst_cp"] for a, p in policies.items() if a != PRIMARY},
            target_certificate_claimed=False,
        ),
        multialpha_monotonicity_summary=data["multialpha"],
        clift_cal240_summary=dict(
            arms={a: p["clift"] for a, p in policies.items()},
            diagnostic_only=True,
            target_certificate_claimed=False,
        ),
        hgcrc_cal240_summary=dict(
            arms={a: p["hgcrc"] for a, p in policies.items()},
            diagnostic_only=True,
            target_certificate_claimed=False,
        ),
        dscp_cal240_summary=dict(
            arms={a: p["dscp"] for a, p in policies.items()},
            diagnostic_only=True,
            target_certificate_claimed=False,
        ),
        csa_cal240_summary=dict(
            arms={a: p["csa"] for a, p in policies.items()},
            diagnostic_only=True,
            target_certificate_claimed=False,
        ),
        eclosure_cal240_summary=dict(
            arms={a: p["eclosure"] for a, p in policies.items()},
            conditional_accepted_risk_certificate=False,
            target_certificate_claimed=False,
        ),
        lane_a_cal240_summary=dict(
            arms={a: p["lane_a"] for a, p in policies.items()}, target_certificate_claimed=False
        ),
        rows=[
            dict(arm=a, **v, heldout_efficacy_evaluated=False)
            for a, v in data["diagnostics"].items()
        ],
        per_unit_rows=[
            dict(item_id=r["item_id"], cid=r["cid"], static_role=r["static_role"], prediction_row=i)
            for i, r in enumerate(data["predictions"])
        ],
        access_audit=data["audit"],
        owned_statement_coverage=coverage,
        gate_check_summary=checks,
        health_run=health,
        methodology="Ten TRAIN360 CPU binary heads with five cid-disjoint OOF temperatures; eleven unchanged zero-shot heads from ten SHA256-authenticated authorities. Seven-value energy and probability semantic-residual heads use identical linear optimization. TOUCKAN (https://arxiv.org/abs/2610.29909) jointly learns bounded univariate tanh scales and degree-three Chebyshev outer coefficients; no moment-operator claim. Cubic spline TSL and sparse variational GP retain validated binary adaptations. All heads, temperatures and TRAIN-OOF quantile cuts freeze before CAL240 decoding. Primary-first FST-CP uses q_start=.15, primary n_min=29, alpha=.10, delta=.05; alphas .20/.40 and other arms are diagnostic. Multi-alpha acceptance nesting is checked on all 900 scored items, inspired by https://arxiv.org/abs/2605.12668; no online optimization guarantee. Lane A uses finite-grid simultaneous CP, mixture betting and Hoeffding. Eight-domain HG-CRC is a conservative simultaneous leaf/candidate CP adaptation without parent fallback. DS-CP proximity weights are not density ratios. CSA uses predictable fixed betting products with Ville/Bonferroni. CLIFT is a two-polarity simultaneous confidence-lift bank for item signals; no URL trace, external judge, reward training or trajectory selection reproduction. E-closure targets marginal bounded loss rather than conditional accepted risk. Selected-cohort exchangeability and stable conditional risk are not established. Decode only 600 individual TRAIN360/CAL240 annotation records per fit; TEST300 annotation bytes never reach a JSON decoder. All 900x21 predictions sealed before heldout evaluation. No TEST efficacy or target certificate, generator load, inference or generator updates. Applicable artifact E2E uses the real direct CLI and outside-checkout cold recomputation; Rust/hardware/ARC E2E surfaces are unchanged.",
    )


def replay(path: Path) -> Json:
    """Recompute fits and aggregates so recomputed hashes cannot hide tampering."""
    try:
        value = json.loads(path.read_bytes())
        checksum = value.pop("reproducibility_checksum")
        require(checksum == canonical_hash(value), "artifact_checksum_drift")
        require(
            value["code_references"] == [base.ref(ROOT / p) for p in [*OWNED, TEST, SPEC]],
            "code_drift",
        )
        work = source(Path(value["root"]))
        data = fit(work)
        fitted = read(value["fitted_heads_reference"])
        require(
            all(
                fitted[k] == data[k]
                for k in ["heads", "choices", "policies", "frozen_parameters_sha256"]
            )
            and fitted["feature_names"] == work["feature_names"],
            "head_drift",
        )
        payload = read(value["full_prediction_reference"])
        require(
            payload["rows"] == data["predictions"]
            and payload["fitted_heads_reference"] == value["fitted_heads_reference"],
            "prediction_drift",
        )
        sealed = read(value["prediction_seal_reference"])
        require(
            sealed["payload_sha256"] == canonical_hash(data["predictions"])
            and sealed["full_prediction_reference"] == value["full_prediction_reference"]
            and sealed["fitted_heads_reference"] == value["fitted_heads_reference"]
            and sealed["source_references"] == work["sources"]
            and sealed["access_audit"] == data["audit"]
            and sealed["test300_label_access_count"] == 0
            and sealed["full_item_count"] == 900
            and sealed["predictions_per_item"] == 21,
            "seal_drift",
        )
        phases = list(value["phase_timings_s"].values())
        require(
            bool(phases)
            and phases[0]["start_s"] == 0
            and all(
                p["end_s"] >= p["start_s"] and p["duration_s"] == p["end_s"] - p["start_s"]
                for p in phases
            )
            and all(a["end_s"] == b["start_s"] for a, b in zip(phases, phases[1:]))
            and phases[-1]["end_s"] == value["duration_s"],
            "phase_drift",
        )
        refs = {
            k: value[k]
            for k in [
                "fitted_heads_reference",
                "full_prediction_reference",
                "prediction_seal_reference",
            ]
        }
        clock = dict(
            phases=value["phase_timings_s"],
            boundary=value["duration_s"],
            started_at=value["task_started_at"],
            ended_at=value["task_ended_at"],
            started_ns=value["task_started_monotonic_ns"],
            ended_ns=value["task_ended_monotonic_ns"],
        )
        expected = build(
            work,
            data,
            refs,
            value["gate_check_summary"],
            value["owned_statement_coverage"],
            value["health_run"],
            value["run_date"],
            clock,
        )
        require(
            all(value.get(k) == v for k, v in expected.items() if k != "runner_identity"),
            "aggregate_drift",
        )
        require(
            not any("TAUTOLOGY" in k and isinstance(v, (int, float)) for k, v in value.items()),
            "tautology_alias",
        )
        return dict(passed=True)
    except (OSError, ValueError, KeyError, TypeError) as error:
        return dict(passed=False, error=str(error))


def qualify(raw: Path) -> tuple[list[Json], Json]:
    """Run every owned/importing test and account for every new executable statement."""
    raw.mkdir(parents=True, exist_ok=True)
    consumers = code_importers(ROOT, OWNED, TEST)
    tests = sorted({TEST, *(p for p in consumers if p.startswith("tests/"))})
    py = str(ROOT / ".venv/bin/python")
    jobs = [
        (
            "owned_pytest",
            [
                "env",
                "COVERAGE_FILE=" + str(raw / "coverage"),
                py,
                "-m",
                "coverage",
                "run",
                "--rcfile=/dev/null",
                "--include=" + ",".join(OWNED),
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
        ("spec", [py, "scripts/check_spec_coverage.py", *tests]),
    ]
    checks = []
    for name, argv in jobs:
        progress(name + "_before")
        checks.append(command(name, argv, raw / "logs", 600.0))
        progress(name + "_after")
    progress("AST_importer_and_coverage_before")
    checks.append(
        dict(
            name="ast_importer_check",
            passed=True,
            importers=consumers,
            tested=tests,
            method="Python AST static and literal dynamic imports",
        )
    )
    cov = Coverage(data_file=str(raw / "coverage"), config_file=False)
    cov.set_option("report:exclude_lines", [])
    cov.load()
    files: list[Json] = []
    for path in OWNED:
        _, statements, excluded, missing, _ = cov.analysis2(str(ROOT / path))
        files.append(
            dict(path=path, statements=len(statements), excluded=excluded, missing=missing)
        )
    total = sum(f["statements"] for f in files)
    missing_total = sum(len(f["missing"]) for f in files)
    coverage = dict(
        percent_covered=100.0 * (total - missing_total) / total if total else 0.0,
        missing=missing_total,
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
    progress("AST_importer_and_coverage_after")
    return checks, coverage


def run_checks(candidate: Path, raw: Path) -> list[Json]:
    """Replay outside the checkout before independent adversarial and verdict checks."""
    py = str(ROOT / ".venv/bin/python")
    jobs = [
        (
            "cold_replay",
            [
                "env",
                "--unset=PYTHONPATH",
                "--chdir=/tmp",
                py,
                str(ROOT / CLI),
                "--verify",
                str(candidate),
            ],
        ),
        ("verifier_check", [py, "scripts/adversarial_verify.py", "--json", str(candidate)]),
        ("row_lint", [py, "scripts/verdict_row_consistency_lint.py", "--strict", str(candidate)]),
    ]
    checks = []
    for name, argv in jobs:
        progress(name + "_before")
        receipt = command(name, argv, raw, 300.0)
        if name == "verifier_check":
            receipt = verifier_check(receipt)
        checks.append(receipt)
        progress(name + "_after")
    return checks


def main(argv: list[str] | None = None) -> int:
    """Fit and seal, qualify owned code, run bounded health once, then publish."""
    clock = timing.clock_state()
    parser = argparse.ArgumentParser()
    parser.add_argument("--date", default="20261208")
    parser.add_argument("--output", type=Path, default=ROOT / "results" / (NAME + ".json"))
    parser.add_argument("--raw", type=Path)
    parser.add_argument("--verify", type=Path)
    args = parser.parse_args(argv)
    if args.verify:
        result = replay(args.verify)
        print(json.dumps(result), flush=True)
        return int(not result["passed"])
    if args.date != "20261208":
        parser.error("date must be 20261208")
    raw = args.raw or ROOT / "results/raw" / NAME / str(time.time_ns())
    write(raw / "task_clock.json", clock)
    stop = threading.Event()
    thread = threading.Thread(target=timing.heartbeat, args=(stop,), daemon=True)
    thread.start()
    try:
        work = source(ROOT)
        timing.mark(clock, "01_authentication")
        data = fit(work)
        timing.mark(clock, "02_fitting_and_certification")
        require(clock["boundary"] <= 3300, "measurement_process_safety_deadline")
        refs = seal(data, raw, metadata(args.date, clock["phases"]), work)
        timing.mark(clock, "03_sealing")
        progress("owned_gates_before")
        checks, coverage = qualify(raw / "checks")
        timing.mark(clock, "04_owned_gates")
        health: Json = dict(
            ran=[], passed=[], failed=[], timeouts=[], wall_time_s=0.0, affects_gate=False
        )
        candidate = raw / "candidate.json"
        for stage in ["preflight", "qualified"]:
            publish(candidate, build(work, data, refs, checks, coverage, health, args.date, clock))
            checks[:] = [r for r in checks if r["name"] not in QA] + run_checks(
                candidate, raw / "checks" / stage
            )
        timing.mark(clock, "05_external_gates")
        progress("post_gate_health_before")
        health = health_run(raw / "health")
        timing.mark(clock, "06_post_gate_health")
        progress("publication_before")
        timing.mark(clock, "07_publication_preparation")
        write(raw / "task_clock.json", clock)
        publish(args.output, build(work, data, refs, checks, coverage, health, args.date, clock))
        progress(
            "FINAL publication_after ready="
            + str(ready(data, checks, coverage))
            + " arms=21 label_access_count=600 TEST300_label_access=0"
        )
        return int(not ready(data, checks, coverage))
    finally:
        stop.set()
        thread.join()
