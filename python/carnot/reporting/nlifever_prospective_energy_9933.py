"""REQ-NLIFEVER-9933: seal prospective decisions before TEST300 annotations open.

Small CPU heads learn from admitted features. Generator weights remain frozen.
Numerical calibration diagnostics do not establish target exchangeability.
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
from scipy.special import expit

from carnot.reporting import tool_prospective_energy_9920 as reference
from carnot.reporting import dialogue_prospective_energy_9812 as base
from carnot.reporting import prmbench_prospective_energy_9868 as methods
from carnot.reporting import summ_prospective_energy_9894 as timing
from carnot.reporting import tool_admission_9919 as admission
from carnot.reporting.qa_prospective_energy_9825 import cp_upper
from carnot.reporting.current_work_receipt import canonical_hash
from carnot.reporting.pad512_runtime_runner_9774 import command
from carnot.reporting.ragtruth_admission_v824 import require
from carnot.reporting.static_energy_v822 import temperature
from carnot.reporting.v828_contract import verifier_check
from carnot.testing.code_importers import code_importers

Json = dict[str, Any]
ROOT = Path(__file__).resolve().parents[3]
NAME = "experiment_9933_v838_nlifever_prospective_energy"
CLI = f"scripts/experiments/{NAME}.py"
TEST = "tests/python/test_v838_nlifever_prospective_energy_9933.py"
SPEC = "openspec/capabilities/v838-nlifever-static-9933/spec.md"
OWNED = ["python/carnot/reporting/nlifever_prospective_energy_9933.py", CLI]
POLICY, SEED = "current_milestone_only_v1", 9933
PRIMARY, CONTROL = reference.PRIMARY, reference.CONTROL
TEMPORAL = ["temporal_bipartite_energy", "temporal_bipartite_prob_control"]
TRAINED = [
    PRIMARY,
    CONTROL,
    "combined_rich",
    *TEMPORAL,
    "kan_tsl_energy",
    "svgp_kan_energy",
    "legacy_raw_energy",
    "length_only",
]
TRANSFERS = {
    "tool_localized_transfer": ("tool", PRIMARY),
    "tool_combined_transfer": ("tool", "combined_rich"),
    "readme_localized_transfer": ("readme", PRIMARY),
    "summ_transfer": ("summ", PRIMARY),
    "gsmplus_transfer": ("gsmplus", PRIMARY),
    "prmbench_transfer": ("prmbench", PRIMARY),
    "fever_contradiction_transfer": ("fever_contradiction", PRIMARY),
    "qa_transfer": ("qa", PRIMARY),
    "dialogue_transfer": ("dialogue", PRIMARY),
    "general_transfer": ("general", PRIMARY),
}
ARMS = [*TRAINED, *TRANSFERS]
QA = ["cold_replay", "verifier_check", "row_lint"]
REQUIRED = [
    "owned_pytest",
    "ruff",
    "format",
    "mypy",
    "spec",
    "ast_importer_check",
    "owned_statement_coverage",
    *QA,
]
PINS = {
    "contract": (
        "results/experiment_9926_v838_contract.json",
        "sha256:e5793a13f014bc7e1ffcae6a0be8e84d17152a64c0c57b40aff99dfc2b7a2b6c",
    ),
    "authority": (
        "results/experiment_9927_v838_nlifever_cohort_authority.json",
        "sha256:14a03a571c2d6ee1696922e9006bfbdf501072b740758b6a8107eb882934d62f",
    ),
    "admission": (
        "results/experiment_9932_v838_nlifever_admission.json",
        "sha256:edcbfbde67334c2ad26f50781d72a0e536e470031142ab0f8db37719dfdba459",
    ),
}
read, write, publish = reference.read, reference.write, reference.publish
raw_score, probability = reference.raw_score, reference.probability
health_run = reference.health_run


def progress(phase: str) -> None:
    """Flush boundaries so supervision can distinguish CPU work from a stall."""
    print("[exp9933] " + phase, flush=True)


def population(rows: list[Json]) -> None:
    """Unique cids prevent one context from crossing training and evaluation folds."""
    require(
        len(rows) == len({r["item_id"] for r in rows}) == len({r["cid"] for r in rows}) == 900
        and [r["selection_order"] for r in rows] == list(range(900))
        and [r["static_role"] for r in rows]
        == ["TRAIN360"] * 360 + ["CAL240"] * 240 + ["TEST300"] * 300
        and all(r["item_id"].startswith("nli_fever:") for r in rows),
        "population_drift",
    )


def source(root: Path) -> Json:
    """Authenticate public operands and all retained heads without decoding labels."""
    progress("authentication_before")
    refs = {k: dict(path=str(root / p), sha256=h) for k, (p, h) in PINS.items()}
    contract, authority, admitted = [read(refs[k]) for k in PINS]
    require(
        all(
            type(v["experiment_id"]) is int
            and v["experiment_id"] == n
            and v["milestone"] == "2026.12.838"
            for v, n in [(contract, 9926), (authority, 9927), (admitted, 9932)]
        ),
        "identity_drift",
    )
    refs.update(
        features=admitted["admitted_features_reference"],
        temporal=admitted["temporal_bipartite_features_reference"],
        roster=authority["public_roster_reference"],
        protocol=authority["protocol_reference"],
        role_seal=authority["role_seal_reference"],
    )
    features, temporal, public, protocol, role_seal = [
        read(refs[k]) for k in ["features", "temporal", "roster", "protocol", "role_seal"]
    ]
    rows = deepcopy(features["rows"])
    population(rows)
    population(public["rows"])
    population(temporal["rows"])
    require(
        protocol["primary"] == PRIMARY
        and protocol["comparator"] == CONTROL
        and protocol["pure_cal240"]["fst_cp"]["q_start"] == 0.15
        and protocol["pure_cal240"]["fst_cp"]["n_min"] == 29
        and protocol["pure_cal240"]["fst_cp"]["alpha"] == 0.1
        and protocol["pure_cal240"]["fst_cp"]["delta_primary"] == 0.05
        and role_seal["public_roster_reference"] == refs["roster"]
        and role_seal["protocol_reference"] == refs["protocol"]
        and authority["roles_sealed_timestamp_ns"] < authority["label_materialization_timestamp_ns"]
        and authority["exposure_overlap_count"] == 0,
        "protocol_or_custody_drift",
    )
    names = deepcopy(features["feature_names"])
    names[TEMPORAL[0]] = (
        names["localized_energy_summary_11"] + temporal["feature_names"][TEMPORAL[0]]
    )
    names[TEMPORAL[1]] = names[CONTROL] + temporal["feature_names"][TEMPORAL[1]]
    for row, pub, addition in zip(rows, public["rows"], temporal["rows"], strict=True):
        require(
            all(
                row[k] == pub[k] == addition[k]
                for k in [
                    "item_id",
                    "cid",
                    "selection_order",
                    "static_role",
                    "evidence_length_tertile",
                    "answer_token_count",
                ]
            ),
            "alignment_drift",
        )
        for group in TEMPORAL:
            require(
                len(addition["features"][group]) == 7
                and row["features"][group][-7:] == addition["features"][group],
                "temporal_feature_drift",
            )
        row["features"][TEMPORAL[0]] = (
            row["features"]["localized_energy_summary_11"] + addition["features"][TEMPORAL[0]]
        )
        row["answer_length_tertile"] = row["evidence_length_tertile"]
        for group in [PRIMARY, CONTROL, *TEMPORAL, "legacy_raw_energy"]:
            values = np.asarray(row["features"][group])
            require(
                values.shape == (len(names[group]),) and np.isfinite(values).all(), "feature_drift"
            )
    frozen = {}
    for domain, number in [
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
    require(
        admitted["target_model"]["sha256"] == admission.MODEL_HASH
        and admitted["target_model"]["inference_invoked"] is False,
        "model_drift",
    )
    progress("authentication_after")
    return dict(
        root=str(root),
        rows=rows,
        protocol=protocol,
        frozen_heads=frozen,
        sources=refs,
        vault=authority["evaluator_labels_reference"],
        target_model=admitted["target_model"],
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
                and value["cid"] == row["cid"]
                and type(value["label"]) is int
                and value["label"] in [0, 1]
                and value["fever_gold_label"] == ["SUPPORTS", "NOT ENOUGH INFO"][value["label"]],
                "annotation_shape",
            )
            result.append(value["label"])
    return np.asarray(result, dtype=float)


def train(arm: str, rows: list[Json], y: Any, primary: Json) -> Json:
    """Reuse validated CPU learners while binding temporal columns to their own head."""
    require(
        arm in TRAINED and bool(rows) and all(r["static_role"] == "TRAIN360" for r in rows),
        "train_only_required",
    )
    if arm in TEMPORAL:
        mapped = [dict(r, features={PRIMARY: r["features"][arm]}) for r in rows]
        head = reference.train(PRIMARY, mapped, y, {})
        head["feature_groups"] = [arm]
        return head
    return reference.train(arm, rows, y, primary)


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
    """Simultaneous group CP diagnostics protect selection across frozen candidates."""
    groups = {}
    delta = 0.05 / (3 * len(cuts))
    for group in reference.TERTILES:
        mask = np.asarray([r["evidence_length_tertile"] == group for r in rows])
        grid: list[Json] = []
        for cut in cuts:
            accepted = mask & (p <= cut)
            n, k = int(accepted.sum()), int(y[accepted].sum())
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
        groups[group] = dict(
            calibration_count=int(mask.sum()),
            certified=chosen is not None,
            threshold=chosen["threshold"] if chosen else None,
            grid=grid,
        )
    return dict(
        groups=groups,
        delta_per_group=0.05 / 3,
        delta_per_candidate=delta,
        diagnostic_only=True,
        target_certificate_claimed=False,
        citation="https://arxiv.org/abs/2607.24562",
        adaptation="Single-level evidence-length hierarchy; simultaneous CP across leaves and frozen cuts; no fitted parent fallback",
        assumptions="Within-group binomial sampling and stable conditional risk are not established by stratified source selection",
    )


def csa(p: Any, y: Any, cuts: list[float]) -> Json:
    """Fixed predictable bets yield a full CAL e-process under the stated risky null."""
    alpha, delta = 0.1, 0.05
    stakes = np.asarray([0.05, 0.1, 0.2, 0.4, 0.8]) / (1 - alpha)
    grid = []
    for cut in cuts:
        increments = np.where(
            (p <= cut)[:, None], np.log1p(stakes[None, :] * (alpha - y[:, None])), 0.0
        )
        processes = np.exp(np.cumsum(increments, axis=0)).mean(axis=1)
        crossed = bool(np.max(processes) >= len(cuts) / delta)
        grid.append(
            dict(
                threshold=cut,
                accepted_count=int((p <= cut).sum()),
                eprocess=processes.tolist(),
                running_max=np.maximum.accumulate(processes).tolist(),
                crossed=crossed,
            )
        )
    return dict(
        alpha=alpha,
        delta=delta,
        grid=grid,
        crossing_boundary=len(cuts) / delta,
        stakes=stakes.tolist(),
        order="sealed CAL240 selection_order",
        diagnostic_only=True,
        target_certificate_claimed=False,
        citation="https://arxiv.org/abs/2605.20270",
        adaptation="Mixture of five fixed betting products with Ville and Bonferroni over TRAIN-frozen cuts; no RLVR policy update",
        assumptions="Supermartingale requires conditional accepted error >=alpha under each risky null and predictable acceptance; no future selective-risk or RLVR-filtration guarantee established",
    )


def fit(work: Json) -> Json:
    """Decode TRAIN, freeze heads and choices, then decode CAL; never decode TEST."""
    rows = work["rows"]
    population(rows)
    progress("TRAIN360_label_access_before")
    y = authorized_labels(rows[:360], work["vault"])
    audit: list[Json] = [
        dict(phase="train360_fit", label_item_ids=[r["item_id"] for r in rows[:360]])
    ]
    progress("TRAIN360_label_access_after; nine_arm_OOF_fitting_before")
    heads, choices = pure_fit(rows[:360], y, work["frozen_heads"])
    frozen_hash = canonical_hash(dict(heads=heads, choices=choices))
    audit.append(
        dict(
            phase="all_heads_and_choices_frozen",
            sha256=frozen_hash,
            cal240_touched_before_pure_cert=False,
        )
    )
    progress("nine_arm_OOF_fitting_after; Pure_CAL240_certification_before")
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
        fst = reference.fst_cp(cp, cy, cuts)
        policies[arm] = dict(
            lane_a=reference.lane_a(cp, cy),
            fst_cp=fst,
            hgcrc=hgcrc(rows[360:600], cp, cy, cuts),
            dscp=reference.dscp(rows, p, cy),
            csa=csa(cp, cy, cuts),
            eclosure=methods.eclosure(cp, cy, cuts),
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
                    policies[arm]["hgcrc"]["groups"][rows[i]["evidence_length_tertile"]][
                        "threshold"
                    ]
                    is not None
                    and p[i]
                    <= policies[arm]["hgcrc"]["groups"][rows[i]["evidence_length_tertile"]][
                        "threshold"
                    ]
                ),
            )
        progress("certification_arm_after_" + arm)
    require(
        frozen_hash == canonical_hash(dict(heads=heads, choices=choices))
        and all(
            heads[arm] == work["frozen_heads"][domain][name]
            for arm, (domain, name) in TRANSFERS.items()
        ),
        "head_mutation",
    )
    progress("Pure_CAL240_certification_after; TEST300_label_access=0")
    return dict(
        heads=heads,
        choices=choices,
        policies=policies,
        predictions=predictions,
        diagnostics=diagnostics,
        audit=audit,
        frozen_parameters_sha256=frozen_hash,
    )


def metadata(date: str, phases: Json) -> Json:
    """Pin generator provenance without attributing historical inference to this run."""
    result = reference.metadata(date, phases)
    result.update(
        experiment_id=9933,
        task_id="exp9933-nlifever-prospective-energy",
        milestone="2026.12.838",
        inference_substrate="no_model_load_v838_nlifever_prospective_static",
        random_seed=SEED,
        runner_identity=dict(cli=CLI, executable=sys.executable, numpy_version=np.__version__),
        phase_timing_basis="closed disjoint monotonic spans since runner entry; append-only; no disk mtime; timings never gate",
    )
    return result


def seal(data: Json, raw: Path, meta: Json, work: Json) -> Json:
    """Bind all 900 by 19 predictions and portable parameters before TEST evaluation."""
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
            predictions_per_item=19,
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
        len(data.get("predictions", [])) == 900
        and all(len(r["arms"]) == 19 for r in data["predictions"])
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
        honest_verdict="complete_" + verdict + "_v838_nlifever_prospective_static",
        verdict_class=verdict,
        nlifever_static_predictions_ready_score=score,
        arm_count=19,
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
        methodology="Nine TRAIN360 CPU heads with five cid-disjoint OOF temperatures; ten unchanged zero-shot heads from nine SHA256-authenticated authorities. Primary canonical localized energy and matched probability-length control retain admitted columns. Temporal energy uses 11 canonical summary features plus seven admitted energy/bipartite-inspired additions; its probability control uses probability-length plus seven probability additions. Signed entropy differences are trace proxies, not semantic SEP (https://arxiv.org/abs/2512.05156). Width-three temporal pooling is inspired by https://arxiv.org/abs/2608.18115, not a BiGRU reproduction. Cubic-spline TSL and sparse variational GP are finite binary adaptations. All parameters, temperatures and TRAIN OOF quantile sequences freeze before CAL240 decoding. Primary-first FST-CP stops at the first failed cut; q_start=.15, n_min=29, alpha=.10, delta=.05; other arms and alphas are diagnostic. Lane A uses finite-grid CP, mixture betting and Hoeffding. HG-CRC is a single-level group CP adaptation with simultaneous leaf/candidate bounds. DS-CP proximity-weighted residual ranks do not establish density ratios or shifted exchangeability. CSA is a mixture of five predictable betting products, with Ville/Bonferroni over frozen cuts and explicit risky-null assumptions; it does not establish the paper's RLVR or future pathwise guarantees. E-closure controls marginal bounded loss under finite exchangeability, not conditional accepted risk. Only 600 individual TRAIN360/CAL240 annotation records decoded per fit; TEST300 labels never decoded. No heldout efficacy, target certificate, generator load, inference or generator weight updates.",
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
            and sealed["predictions_per_item"] == 19,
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
            receipt["max_severity"] = max(
                [
                    0,
                    *[
                        r["max_severity"]
                        for r in receipt.get("verifier_report", {}).get("reports", [])
                    ],
                ]
            )
            receipt["passed"] = receipt["passed"] and receipt["max_severity"] == 0
        checks.append(receipt)
        progress(name + "_after")
    return checks


def main(argv: list[str] | None = None) -> int:
    """Fit and seal, qualify owned code, run bounded health once, then publish."""
    clock = timing.clock_state()
    parser = argparse.ArgumentParser()
    parser.add_argument("--date", default="20261207")
    parser.add_argument("--output", type=Path, default=ROOT / "results" / (NAME + ".json"))
    parser.add_argument("--raw", type=Path)
    parser.add_argument("--verify", type=Path)
    args = parser.parse_args(argv)
    if args.verify:
        result = replay(args.verify)
        print(json.dumps(result), flush=True)
        return int(not result["passed"])
    if args.date != "20261207":
        parser.error("date must be 20261207")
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
            + " arms=19 label_access_count=600 TEST300_label_access=0"
        )
        return int(not ready(data, checks, coverage))
    finally:
        stop.set()
        thread.join()
