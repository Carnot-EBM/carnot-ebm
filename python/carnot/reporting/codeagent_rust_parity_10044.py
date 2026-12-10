"""REQ-RUST-10044: replay frozen code-agent heads without opening annotations.

Numerical deployment parity does not establish efficacy or exchangeability.
Calibration loss operands come from sealed TRAIN/CAL rank diagnostics only.
"""

from __future__ import annotations

import argparse
from copy import deepcopy
from datetime import UTC, datetime
import json
import math
import os
from pathlib import Path
import re
import sys
from tempfile import TemporaryDirectory
import time
from typing import Any

from coverage import Coverage
import numpy as np
from pygments import lex
from pygments.lexers import RustLexer
from pygments.token import Comment, String

from carnot.reporting.acl_prospective_energy_9987 import probability, raw_score
from carnot.reporting.current_work_receipt import atomic_json, canonical_hash, sha256_file
from carnot.reporting.pad512_runtime_runner_9774 import command
from carnot.reporting.readme_rust_parity_9911 import accept
from carnot.reporting.summ_rust_parity_9898 import decision, read, reference, require
from carnot.reporting.summ_rust_parity_9898 import unsafe_scan as token_unsafe_scan
from carnot.reporting.tool_rust_parity_9924 import covariates
from carnot.reporting.codeagent_prospective_energy_10040 import (
    ARMS,
    TOKEN_FEATURES,
    population,
    ebh,
    fdr_decisions,
    smoothed_p,
)
from carnot.reporting.readme_prospective_energy_9907 import tail_p
from scipy.special import expit
from carnot.testing.code_importers import code_importers

Json = dict[str, Any]
ROOT = Path(__file__).resolve().parents[3]
EXPERIMENT, TASK, MILESTONE = 10044, "exp10044-codeagent-rust-parity", "2026.12.846"
NAME = "experiment_10044_v846_codeagent_rust_parity"
CLI = f"scripts/experiments/{NAME}.py"
TEST = "tests/python/test_v846_codeagent_rust_parity_10044.py"
RUST = "crates/carnot-core/src/bin/contrastive_energy_10044.rs"
SPEC = "openspec/capabilities/v846-codeagent-rust-parity-10044/spec.md"
OWNED = ["python/carnot/reporting/codeagent_rust_parity_10044.py", CLI]
CORE, TOKENS = ARMS, list(TOKEN_FEATURES)
METHODS = ["fst_cp", "ecrc", "hoeffding", "empirical_bernstein", "eclosure"]
ALPHAS, ROLES = ["0.1", "0.2", "0.4"], ["TRAIN180", "CAL150", "TEST180"]
POLICY = "current_milestone_only_v1"
QA = ["cold_replay", "verifier_check", "row_lint"]
REQUIRED = [
    "owned_pytest",
    "ruff",
    "format",
    "mypy",
    "spec",
    "rustfmt",
    "cargo_clippy",
    "cargo_test",
    "cargo_build",
    "zero_unsafe",
    "rust_line_coverage",
    "ast_importers",
    "owned_statement_coverage",
    "nonmutation",
    *QA,
]
PINS = {
    "experiment_10039_v846_codeagent_admission.json": "sha256:f24f1a438339d0307924c132f1b5bb7acc68e4c356637e118286901e0926bb2d",
    "experiment_10040_v846_codeagent_prospective_energy.json": "sha256:45340dab735b6c518d020074878da4255ab923d3fd5fe405329d7d8a16bd43ec",
}

PHASES = [
    "launch",
    "input_load",
    "compute",
    "owned_gates",
    "cold_replay",
    "artifact_gates",
    "health_run",
    "publication",
]


def progress(message: str) -> None:
    """Flush each boundary so the operator can distinguish work from a stall."""
    print("[exp10044] " + message, flush=True)


def clock_state(began: float | None = None, started_at: str | None = None) -> Json:
    """Count heavy imports from the actual runner entry, never an earlier file."""
    return dict(
        began=time.monotonic() if began is None else began,
        started_at=started_at or datetime.now(UTC).isoformat(),
        boundary=0.0,
        phases={},
    )


def mark(clock: Json, phase: str, path: Path) -> None:
    """Close adjacent spans and retain append-only evidence of their boundaries."""
    end = time.monotonic() - clock["began"]
    require(phase not in clock["phases"] and end >= clock["boundary"], "invalid phase sequence")
    span = dict(start_s=clock["boundary"], end_s=end, duration_s=end - clock["boundary"])
    with path.open("a") as stream:
        stream.write(json.dumps(dict(phase=phase, **span)) + "\n")
        stream.flush()
        os.fsync(stream.fileno())
    clock["phases"][phase] = span
    clock["boundary"] = end
    progress(phase + "_after")


def verifier_check(report: Json, timed_out: bool, exit_code: int) -> bool:
    """Accept clean or info-only diagnostics; missing and higher severity fail."""
    return bool(
        not timed_out
        and report.get("loaded") is True
        and report.get("max_severity", 99) <= 0
        and report.get("warning_count", 1) == report.get("critical_count", 1) == 0
        and all(f.get("severity") == "info" for f in report.get("flags", []))
        and exit_code in (0, 1)
    )


def unsafe_scan(path: Path) -> Json:
    """Strip comment and string tokens before scanning executable unsafe blocks."""
    scan = token_unsafe_scan(path)
    code = "".join(
        v for t, v in lex(path.read_text(), RustLexer()) if t not in Comment and t not in String
    )
    count = len(re.findall(r"\bunsafe\s*\{", code))
    return dict(
        scan,
        unsafe_block_count=count,
        passed=scan["passed"] and count == 0,
        scanner="Rust keyword lexer, comment/string-stripped regex and compiler forbid",
    )


def residual_operands(rows: list[Json], sealed: list[Json], policy: Json) -> list[float]:
    """Recover omitted numerical CAL losses from full-rank TRAIN/CAL diagnostics.

    The linear system uses no TEST rows and opens no annotation source. Binary
    masses must exactly explain the authenticated ranks before they can be used.
    """
    z = (covariates(rows[:330]) - policy["center"]) / policy["scale"]
    weights = np.exp(-0.5 * np.minimum(np.mean((z[:, None] - z[None, 180:330]) ** 2, axis=2), 1400))
    weights[np.arange(180, 330), np.arange(150)] = 0.0
    p = np.asarray([r["arms"][CORE[0]]["probability"] for r in sealed[:330]])
    low, high = np.minimum(p[180:], 1 - p[180:]), np.maximum(p[180:], 1 - p[180:])
    scores = np.stack([p, 1 - p], axis=1)
    lower = low[None, None, :] >= scores[:, :, None]
    delta = (high[None, None, :] >= scores[:, :, None]).astype(float) - lower
    matrix = (weights[:, None, :] * delta).reshape(-1, 150)
    rhs = (
        np.asarray(policy["label_candidate_pvalues"][:330]) * (1 + weights.sum(1)[:, None])
        - 1
        - (weights[:, None, :] * lower).sum(2)
    ).ravel()
    solution, _, rank, _ = np.linalg.lstsq(matrix, rhs, rcond=None)
    masses = np.rint(solution)
    require(
        rank == 150
        and bool(np.isin(masses, [0, 1]).all())
        and float(np.max(np.abs(matrix @ masses - rhs))) <= 1e-10,
        "CAL operand drift",
    )
    residual = np.where(masses > 0, high, low)
    return list((residual != p[180:]).astype(float).tolist())


def sources(root: Path) -> Json:
    """Authenticate only public operands; annotation references remain unopened."""
    progress("Exp10039_Exp10040_authentication_before")
    refs = [reference(root / "results" / name) for name in PINS]
    require(all(r["sha256"] == PINS[Path(r["path"]).name] for r in refs), "upstream hash drift")
    admitted, frozen = [read(r) for r in refs]
    require(
        admitted["label_access_count"] == frozen["test180_label_access_count"] == 0
        and frozen["evaluator_vault_opened"] is False
        and frozen["cal150_touched_before_pure_cert"] is False,
        "label seal drift",
    )
    links = [
        admitted["split_views_reference"],
        admitted["admitted_token_traces_reference"],
        frozen["fitted_heads_reference"],
        frozen["full_prediction_reference"],
        frozen["token_prediction_reference"],
        frozen["prediction_seal_reference"],
    ]
    static, traces, fitted, predictions, tokens, seal = [read(r) for r in links]
    require(
        seal["predictions_per_item"] == 25
        and seal["token_head_count"] == 3
        and seal["test180_label_access_count"] == seal["test180_span_access_count"] == 0
        and seal["item_payload_sha256"] == canonical_hash(predictions["rows"])
        and seal["token_payload_sha256"] == canonical_hash(tokens["rows"])
        and seal["fitted_heads_reference"]
        == predictions["fitted_heads_reference"]
        == tokens["fitted_heads_reference"]
        == links[2]
        and seal["full_prediction_reference"] == links[3]
        and seal["token_prediction_reference"] == links[4],
        "prediction seal drift",
    )
    require(
        set(fitted["heads"]) == set(fitted["policies"]) == set(CORE)
        and set(fitted["token_heads"]) == set(fitted["token_policies"]) == set(TOKENS),
        "head drift",
    )
    rows = [r for role in ROLES for r in static["splits"][role]["rows"]]
    population(rows)
    for aligned in [predictions["rows"], tokens["rows"], traces["rows"]]:
        require(
            [(r["item_id"], r["static_role"]) for r in rows]
            == [(r["item_id"], r["static_role"]) for r in aligned],
            "alignment drift",
        )
    # Native scoring needs four signals; omit bulky unused top-k diagnostics.
    fields = {f for h in fitted["token_heads"].values() for f in h["features"]}
    traces["rows"] = [
        {k: r[k] for k in ["item_id", "static_role", "answer_byte_offsets", *sorted(fields)]}
        for r in traces["rows"]
    ]
    losses = residual_operands(rows, predictions["rows"], fitted["policies"][CORE[0]]["dscp"])
    policies = deepcopy(fitted["policies"])
    orders = {}
    for n in range(151):
        rng = np.random.default_rng(10040)
        orders[str(n)] = [rng.permutation(n).tolist() for _ in range(20)]
    sealed = deepcopy(predictions["rows"])
    for arm in CORE:
        p = policies[arm]
        cp = [r["arms"][arm]["probability"] for r in sealed[180:330]]
        p["dscp"].update(
            residuals=np.abs(np.asarray(losses) - cp).tolist(),
            rank_scores=[r["arms"][arm]["probability"] for r in sealed],
        )
        # These banks have a single fixed alpha; retain it across the adapter.
        cs = p["csa"]
        cg = [
            dict(t, final_wealth=t["eprocess"][-1], maximum_wealth=max(t["eprocess"]))
            for t in cs["grid"]
        ]
        p["csa"] = dict(
            targets={
                a: dict(grid=cg, stakes=cs["stakes"], boundary=cs["crossing_boundary"])
                for a in ALPHAS
            }
        )
        p["hgcrc"] = dict(
            targets={
                a: {
                    g: t if t["threshold"] is not None else None
                    for g, t in p["hgcrc"]["groups"].items()
                }
                for a in ALPHAS
            }
        )
        bank = deepcopy(p["clift"]["bank"])
        for b in bank:
            if b["chosen"] is not None:
                b["chosen"]["threshold"] *= b["polarity"]
        p["clift"] = dict(targets={a: bank for a in ALPHAS})
        for i, row in enumerate(sealed):
            v = row["arms"][arm]
            v["accept"] = {
                m: {a: accept(p[m]["targets"][a], v["probability"]) for a in ALPHAS}
                for m in METHODS
            }
            require(v["accept"]["fst_cp"] == v["fst_cp_accept"], "FST seal drift")
            v["dscp_sets"] = {
                a: [
                    j for j, x in enumerate(p["dscp"]["label_candidate_pvalues"][i]) if x > float(a)
                ]
                for a in ALPHAS
            }
    token_policies = deepcopy(fitted["token_policies"])
    for arm in TOKENS:
        faithful = [
            r["arms"][arm]["probability"]
            for r, y in zip(tokens["rows"][180:330], losses, strict=True)
            if y == 0
        ]
        require(
            len(faithful) == 75
            and [max(v) for v in faithful] == token_policies[arm]["null_context_maxima"],
            "token null drift",
        )
        token_policies[arm]["pooled_null"] = sorted(v for row in faithful for v in row)
        require(
            canonical_hash([v for row in faithful for v in row])
            == token_policies[arm]["faithful_token_null_sha256"],
            "token pooled hash drift",
        )
    progress(
        "Exp10039_Exp10040_authentication_after items=510 heads=25 token_heads=3 annotation_files_opened=0"
    )
    return dict(
        input=dict(
            heads=fitted["heads"],
            policies=policies,
            rows=rows,
            cal_losses=losses,
            permutation_orders=orders,
            traces=traces["rows"],
            token_heads=fitted["token_heads"],
            token_policies=token_policies,
            rank_token_rows=tokens["rows"],
            target_model=frozen["target_model"],
        ),
        sealed=sealed,
        sealed_tokens=tokens["rows"],
        frozen=dict(policies=policies),
        source_references=refs + links,
        target_model=frozen["target_model"],
    )


def diagnostics(p: Any, losses: Any, policy: Json, orders: Json) -> Json:
    """Recompute betting wealth, variance bounds, CSA and SLICE from operands.

    Permutations are frozen integer recipes; neither language receives expected
    wealth or expected e-values as computational inputs.
    """
    cp, y = np.asarray(p[180:330]), np.asarray(losses)
    grids = {}
    csa: Json = {}
    for alpha in ALPHAS:
        a = float(alpha)
        grid = []
        for cut in policy["ecrc"]["threshold_sequence"]:
            selected = cp <= cut
            sp, sy = cp[selected], y[selected]
            n, k = len(sy), float(sy.sum())
            indices = [
                np.argsort(sp, kind="stable"),
                np.argsort(-sp, kind="stable"),
                *[np.asarray(o, dtype=int) for o in orders[str(n)]],
            ]
            ordered = np.asarray([sy[o] for o in indices])
            prior = (np.cumsum(ordered, axis=1) - ordered) / np.maximum(np.arange(n), 1)
            stakes = np.clip((a - prior) / (a * (1 - a)), 0, 0.5)
            stakes[:, :1] = 0.0
            wealth = np.log1p(stakes * (a - ordered)).sum(axis=1)
            mean = k / n if n else 0.0
            logterm = math.log(40)
            h = min(1.0, mean + math.sqrt(logterm / (2 * n))) if n else 1.0
            b = (
                min(
                    1.0,
                    mean
                    + math.sqrt(2 * mean * (1 - mean) * logterm / n)
                    + 7 * logterm / (3 * (n - 1)),
                )
                if n > 1
                else 1.0
            )
            grid.append(
                dict(
                    threshold=cut,
                    accepted_count=n,
                    errors=int(k),
                    hoeffding_upper=h,
                    empirical_bernstein_upper=b,
                    final_logwealths=wealth.tolist(),
                    minimum_final_logwealth=float(wealth.min()),
                    passed=bool(n >= 29 and wealth.min() >= math.log(20)),
                )
            )
        grids[alpha] = grid
        csa[alpha] = []
        frozen = policy["csa"]["targets"][alpha]
        for candidate in frozen["grid"]:
            logs = np.cumsum(
                np.where(
                    (cp <= candidate["threshold"])[:, None],
                    np.log1p(np.asarray(frozen["stakes"])[None, :] * (0.1 - y[:, None])),
                    0,
                ),
                axis=0,
            )
            wealth = np.exp(logs).mean(axis=1)
            csa[alpha].append(
                dict(
                    final_wealth=float(wealth[-1]),
                    maximum_wealth=float(wealth.max()),
                    crossed=bool(wealth.max() >= frozen["boundary"]),
                )
            )
    scores = np.exp(np.abs(y - cp))
    pairs = 2 * scores[::2] / (scores[::2] + scores[1::2])
    target = np.exp(np.abs(np.asarray([0, 1])[None, :] - np.asarray(p)[:, None]))
    ev = 151 * target / (target + scores.sum())
    return dict(
        bounds=grids,
        csa=csa,
        slice=dict(
            paired_cal_evalues=pairs.tolist(),
            cumulative_log_eprocess=np.cumsum(np.log(pairs)).tolist(),
            candidate_evalues=ev.tolist(),
            targets={
                a: dict(
                    pair_process_crossed=bool(
                        np.max(np.cumsum(np.log(pairs))) >= math.log(1 / float(a))
                    ),
                    rejected_label_candidates=(ev >= 1 / float(a)).tolist(),
                )
                for a in ALPHAS
            },
        ),
    )


def evaluate(data: Json) -> Json:
    """Score features independently, then apply every frozen decision bank."""
    source = data["input"]
    rows = [
        dict(item_id=r["item_id"], static_role=r["static_role"], arms={}) for r in source["rows"]
    ]
    numerical = {}
    for arm in CORE:
        progress("python_head_" + arm)
        h, policy = source["heads"][arm], source["policies"][arm]
        raw, probabilities = raw_score(h, source["rows"]), probability(h, source["rows"])
        numerical[arm] = diagnostics(
            probabilities, source["cal_losses"], policy, source["permutation_orders"]
        )
        ds = policy["dscp"]
        z = (covariates(source["rows"]) - ds["center"]) / ds["scale"]
        residual = np.asarray(ds["residuals"])
        for i, row in enumerate(rows):
            p = float(probabilities[i])
            # Freeze discrete tie membership by item, preserving nearby unequal scores.
            rank_p = ds["rank_scores"][i]
            require(abs(rank_p - p) <= 1e-12, "rank score drift")
            weights = np.exp(-0.5 * np.minimum(np.mean((z[180:330] - z[i]) ** 2, axis=1), 1400))
            if 180 <= i < 330:
                weights[i - 180] = 0.0
            total = float(weights.sum())
            pv = [
                (1 + float(weights[residual >= abs(c - rank_p)].sum())) / (1 + total)
                for c in [0, 1]
            ]
            selected = {m: {a: accept(policy[m]["targets"][a], p) for a in ALPHAS} for m in METHODS}
            hg = {
                a: {
                    g: t is not None and p <= t["threshold"]
                    for g, t in policy["hgcrc"]["targets"][a].items()
                }
                for a in ALPHAS
            }
            csa = {
                a: [
                    bool(t["crossed"] and p <= t["threshold"])
                    for t in policy["csa"]["targets"][a]["grid"]
                ]
                for a in ALPHAS
            }
            clift = {
                a: [
                    bool(t["chosen"] is not None and t["polarity"] * p <= t["chosen"]["threshold"])
                    for t in policy["clift"]["targets"][a]
                ]
                for a in ALPHAS
            }
            row["arms"][arm] = dict(
                probability=p,
                raw_score=float(raw[i]),
                decision=decision(p),
                selective_accept=selected,
                hgcrc_accept=hg,
                csa_accept=csa,
                clift_accept=clift,
                dscp=dict(
                    pvalues=pv,
                    prediction_sets={
                        a: [j for j, v in enumerate(pv) if v > float(a)] for a in ALPHAS
                    },
                    effective_size=total**2 / max(float(weights @ weights), 1e-180),
                ),
            )
    token_rows, corrections = token_evaluate(source)
    return dict(rows=rows, diagnostics=numerical, token_rows=token_rows, corrections=corrections)


def token_evaluate(source: Json) -> tuple[list[Json], Json]:
    """Score tokens from features; use authenticated ranks only for discrete ties."""
    rows = []
    for i, trace in enumerate(source["traces"]):
        if i % 50 == 0:
            progress(f"python_token_item_{i}")
        arms = {}
        for arm in TOKENS:
            h, policy = source["token_heads"][arm], source["token_policies"][arm]
            x = np.column_stack([trace[f] for f in h["features"]])
            p = expit(((x - h["mean"]) / h["std"]) @ h["weights"] + h["bias"])
            rank = source["rank_token_rows"][i]["arms"][arm]
            require(numeric_diff(p, rank["probability"]) <= 1e-12, "token rank score drift")
            null = policy["null_context_maxima"]
            scores = np.asarray(rank["probability"])
            ev = (
                76 * np.exp(8 * p) / (np.exp(8 * p) + np.exp(8 * np.asarray(null)).sum())
            ).tolist()
            windows = []
            for j in range(0, len(p), 8):
                end = min(j + 8, len(p))
                score = float(p[j:end].mean())
                rank_score = rank["windows"][j // 8]["score"]
                require(abs(score - rank_score) <= 1e-12, "window rank score drift")
                g = math.exp(8 * score)
                windows.append(
                    dict(
                        start=j,
                        end=end,
                        start_byte=trace["answer_byte_offsets"][j][0],
                        end_byte=trace["answer_byte_offsets"][end - 1][1],
                        score=score,
                        pvalue=tail_p(null, [rank_score])[0],
                        smoothed_pvalue=smoothed_p(
                            null, [rank_score], [f"{arm}:{trace['item_id']}:window:{j}"]
                        )[0],
                        evalue=76 * g / (g + float(np.exp(8 * np.asarray(null)).sum())),
                    )
                )
            arms[arm] = dict(
                probability=p.tolist(),
                evalues=ev,
                pvalues=tail_p(null, scores),
                smoothed_pvalues=smoothed_p(
                    null, scores, [f"{arm}:{trace['item_id']}:token:{j}" for j in range(len(p))]
                ),
                pooled_token_pvalues_diagnostic=tail_p(policy["pooled_null"], scores),
                windows=windows,
            )
        rows.append(
            dict(
                item_id=trace["item_id"],
                static_role=trace["static_role"],
                answer_byte_offsets=trace["answer_byte_offsets"],
                arms=arms,
            )
        )
    corrections = {}
    for arm in TOKENS:
        result: Json = {}
        for name, field in [("discrete", "pvalue"), ("smoothed", "smoothed_pvalue")]:
            families = dict(
                token=[v for r in rows[330:] for v in r["arms"][arm][field + "s"]],
                window=[w[field] for r in rows[330:] for w in r["arms"][arm]["windows"]],
            )
            result[name] = {
                str(q): {
                    family + "_" + method: fdr_decisions(values, q / divisor)
                    for family, values in families.items()
                    for method, divisor in [
                        ("bh", 1.0),
                        ("by", float(np.sum(1 / np.arange(1, len(values) + 1)))),
                    ]
                }
                for q in [0.1, 0.2]
            }
        families = dict(
            token=[v for r in rows[330:] for v in r["arms"][arm]["evalues"]],
            window=[w["evalue"] for r in rows[330:] for w in r["arms"][arm]["windows"]],
        )
        result["betting_ebh"] = {
            str(q): {f + "_ebh": ebh(v, q) for f, v in families.items()} for q in [0.1, 0.2]
        }
        corrections[arm] = result
    return rows, corrections


def tree_diff(actual: Any, expected: Any) -> float:
    """Compare complete nested evidence, including exact integer and boolean decisions."""
    if isinstance(expected, dict):
        require(isinstance(actual, dict) and set(actual) == set(expected), "nested keys drift")
        return max((tree_diff(actual[k], v) for k, v in expected.items()), default=0.0)
    if isinstance(expected, list):
        require(isinstance(actual, list) and len(actual) == len(expected), "nested length drift")
        return max((tree_diff(a, b) for a, b in zip(actual, expected, strict=True)), default=0.0)
    if type(expected) is float:
        require(
            isinstance(actual, (int, float)) and math.isfinite(actual) and math.isfinite(expected),
            "numeric scalar/nonfinite drift",
        )
        return float(abs(actual - expected))
    require(type(actual) is type(expected) and actual == expected, "nested decision drift")
    return 0.0


def token_compare(data: Json, python: Json, rust: Json) -> Json:
    """Audit every token/span statistic and the original frozen FDR decisions."""
    breakdown = {}
    for arm in TOKENS:
        diff, score_diff, evalue_diff = 0.0, 0.0, 0.0
        for i, expected in enumerate(data["sealed_tokens"]):
            for output in [python, rust]:
                actual = output["token_rows"][i]
                require(
                    actual["item_id"] == expected["item_id"]
                    and actual["static_role"] == expected["static_role"]
                    and actual["answer_byte_offsets"] == expected["answer_byte_offsets"],
                    "token identity drift",
                )
                a, e = actual["arms"][arm], expected["arms"][arm]
                diff = max(diff, tree_diff(a, e))
                score_diff = max(
                    score_diff,
                    numeric_diff(a["probability"], e["probability"]),
                    numeric_diff(
                        [w["score"] for w in a["windows"]], [w["score"] for w in e["windows"]]
                    ),
                )
                evalue_diff = max(
                    evalue_diff,
                    numeric_diff(a["evalues"], e["evalues"]),
                    numeric_diff(
                        [w["evalue"] for w in a["windows"]], [w["evalue"] for w in e["windows"]]
                    ),
                )
        policy = data["input"]["token_policies"][arm]
        expected_corrections = {k: policy[k] for k in ["discrete", "smoothed", "betting_ebh"]}
        ebh_diff = max(
            tree_diff(output["corrections"][arm], expected_corrections) for output in [python, rust]
        )
        require(diff <= 1e-12 and ebh_diff <= 1e-12, "token/span numerical drift")
        breakdown[arm] = dict(
            max_abs_diff=diff,
            token_score_diff=score_diff,
            max_abs_ebh_span_diff=max(ebh_diff, evalue_diff),
        )
    return dict(
        token_max_abs_diff=max(v["token_score_diff"] for v in breakdown.values()),
        max_abs_ebh_span_diff=max(v["max_abs_ebh_span_diff"] for v in breakdown.values()),
        token_parity_breakdown=breakdown,
    )


def numeric_diff(a: Any, b: Any) -> float:
    """Reject nonfinite and misaligned arrays before reducing numerical errors."""
    left, right = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    require(
        left.shape == right.shape
        and left.size > 0
        and bool(np.isfinite(left).all() and np.isfinite(right).all()),
        "numeric shape/nonfinite drift",
    )
    return float(np.max(np.abs(left - right)))


def compare(data: Json, python: Json, rust: Json) -> Json:
    """Compare independent languages and authenticated original predictions."""
    ids = [(r["item_id"], r["static_role"]) for r in data["input"]["rows"]]
    breakdown = {}
    for output in [python, rust]:
        require(
            [(r["item_id"], r["static_role"]) for r in output["rows"]] == ids
            and all(set(r["arms"]) == set(CORE) for r in output["rows"]),
            "prediction order/head drift",
        )
    for arm in CORE:
        frozen = data["frozen"]["policies"][arm]
        splits = {}
        for role in ROLES:
            diff, dsmax = 0.0, 0.0
            for i, (_, r) in enumerate(ids):
                if r != role:
                    continue
                expected, py = data["sealed"][i]["arms"][arm], python["rows"][i]["arms"][arm]
                for output in [python, rust]:
                    actual = output["rows"][i]["arms"][arm]
                    diff = max(
                        diff,
                        numeric_diff([actual["probability"]], [expected["probability"]]),
                        numeric_diff([actual["probability"]], [py["probability"]]),
                    )
                    dsmax = max(
                        dsmax,
                        numeric_diff(
                            actual["dscp"]["pvalues"], frozen["dscp"]["label_candidate_pvalues"][i]
                        ),
                    )
                    require(
                        diff <= 1e-12
                        and dsmax <= 1e-12
                        and numeric_diff([actual["raw_score"]], [expected["raw_score"]]) <= 1e-9,
                        "item numeric drift",
                    )
                    require(
                        all(
                            actual[k] == py[k]
                            for k in [
                                "decision",
                                "selective_accept",
                                "hgcrc_accept",
                                "csa_accept",
                                "clift_accept",
                            ]
                        )
                        and actual["selective_accept"] == expected["accept"]
                        and actual["dscp"]["prediction_sets"] == expected["dscp_sets"]
                        and numeric_diff(
                            [actual["dscp"]["effective_size"]],
                            [frozen["dscp"]["effective_calibration_sizes"][i]],
                        )
                        <= 1e-9,
                        "item decision drift",
                    )
            splits[role] = dict(
                item_count=sum(r == role for _, r in ids),
                max_abs_prob_diff=diff,
                max_abs_dscp_pvalue_diff=dsmax,
            )
        boundmax, slicemax, csamax = 0.0, 0.0, 0.0
        for output in [python, rust]:
            d = output["diagnostics"][arm]
            for a in ALPHAS:
                # Include every frozen cut, including cuts beyond the first failure.
                for actual, independent in zip(
                    d["bounds"][a], python["diagnostics"][arm]["bounds"][a], strict=True
                ):
                    boundmax = max(
                        boundmax,
                        numeric_diff(actual["final_logwealths"], independent["final_logwealths"]),
                        numeric_diff(
                            [
                                actual["minimum_final_logwealth"],
                                actual["hoeffding_upper"],
                                actual["empirical_bernstein_upper"],
                            ],
                            [
                                independent["minimum_final_logwealth"],
                                independent["hoeffding_upper"],
                                independent["empirical_bernstein_upper"],
                            ],
                        ),
                    )
                    require(
                        all(
                            actual[k] == independent[k]
                            for k in ["accepted_count", "errors", "passed"]
                        ),
                        "bound decision drift",
                    )
                for index, t in enumerate(frozen["ecrc"]["targets"][a]["tested"]):
                    actual = d["bounds"][a][index]
                    boundmax = max(
                        boundmax,
                        numeric_diff(actual["final_logwealths"], t["betting"]["final_logwealths"]),
                        numeric_diff(
                            [actual["empirical_bernstein_upper"], actual["hoeffding_upper"]],
                            [t["empirical_bernstein_upper"], t["hoeffding_upper"]],
                        ),
                    )
                    require(actual["passed"] == t["passed"], "betting decision drift")
                for actual, expected in zip(
                    d["csa"][a], frozen["csa"]["targets"][a]["grid"], strict=True
                ):
                    csamax = max(
                        csamax,
                        float(
                            np.max(
                                np.abs(
                                    np.asarray([actual["final_wealth"], actual["maximum_wealth"]])
                                    / np.asarray(
                                        [expected["final_wealth"], expected["maximum_wealth"]]
                                    )
                                    - 1
                                )
                            )
                        ),
                    )
                    require(actual["crossed"] == expected["crossed"], "CSA decision drift")
                s, f = d["slice"]["targets"][a], frozen["slice"]["targets"][a]
                require(
                    s["pair_process_crossed"] == f["pair_process_crossed"]
                    and s["rejected_label_candidates"][330:] == f["test_rejected_label_candidates"],
                    "SLICE decision drift",
                )
            for key in ["paired_cal_evalues", "cumulative_log_eprocess"]:
                slicemax = max(slicemax, numeric_diff(d["slice"][key], frozen["slice"][key]))
            slicemax = max(
                slicemax,
                numeric_diff(
                    d["slice"]["candidate_evalues"][330:], frozen["slice"]["test_candidate_evalues"]
                ),
                numeric_diff(
                    d["slice"]["candidate_evalues"],
                    python["diagnostics"][arm]["slice"]["candidate_evalues"],
                ),
            )
        require(boundmax <= 1e-12 and slicemax <= 1e-12 and csamax <= 1e-12, "numerical lane drift")
        breakdown[arm] = dict(
            splits=splits,
            max_abs_prob_diff=max(v["max_abs_prob_diff"] for v in splits.values()),
            max_abs_ecrc_bound_diff=boundmax,
            max_abs_slice_evalue_diff=slicemax,
            max_rel_csa_wealth_diff=csamax,
        )
    return dict(
        item_count=510,
        head_count=25,
        token_head_count=3,
        **token_compare(data, python, rust),
        label_access_count=0,
        unsafe_block_count=0,
        max_abs_prob_diff_all_heads=max(v["max_abs_prob_diff"] for v in breakdown.values()),
        max_abs_ecrc_bound_diff=max(v["max_abs_ecrc_bound_diff"] for v in breakdown.values()),
        max_abs_slice_evalue_diff=max(v["max_abs_slice_evalue_diff"] for v in breakdown.values()),
        decision_agreement_rate=1.0,
        parity_breakdown=breakdown,
        rows=[dict(head=a, item_count=510, status="completed") for a in CORE],
        per_unit_rows=[
            dict(
                item_id=p["item_id"],
                static_role=p["static_role"],
                python=p,
                rust=r,
                python_tokens=pt,
                rust_tokens=rt,
            )
            for p, r, pt, rt in zip(
                python["rows"], rust["rows"], python["token_rows"], rust["token_rows"], strict=True
            )
        ],
        numerical_diagnostics=dict(python=python["diagnostics"], rust=rust["diagnostics"]),
    )


def measure(data: Json, raw: Path) -> Json:
    """Measure one batch excluding IO/startup; speedup never enters readiness."""
    atomic_json(raw / "operands.json", data["input"])
    progress("python_batch_before")
    began = time.perf_counter()
    python = evaluate(data)
    python_ms = (time.perf_counter() - began) * 1000
    progress("python_batch_after")
    receipt = command(
        "rust_evaluation",
        [
            str(ROOT / "target/release/contrastive_energy_10044"),
            str(raw / "operands.json"),
            str(raw / "rust_predictions.json"),
        ],
        raw / "logs",
        180,
    )
    require(receipt["passed"], "Rust evaluation failed")
    progress("rust_all_510_items_after")
    rust_ms = float(Path(receipt["stderr_reference"]["path"]).read_text().strip().split("=")[-1])
    result = compare(data, python, json.loads((raw / "rust_predictions.json").read_bytes()))
    progress("float64_parity_at_most_1e-12_verified")
    return dict(
        result,
        python_batch_ms=python_ms,
        rust_batch_ms=rust_ms,
        descriptive_batch_speedup_x=python_ms / rust_ms,
        timing_scope="single CPU float64 batch; excludes IO and process startup; descriptive only",
        current_work_receipts=[
            dict(
                operation="codeagent_native_parity",
                model_loaded=False,
                generated_tokens=0,
                receipt=receipt,
            )
        ],
    )


def protected() -> Json:
    """Keep frozen reference implementations and operator control bytes unchanged."""
    return {
        p: sha256_file(ROOT / p)
        for p in [
            "crates/carnot-core/src/bin/contrastive_energy_10016.rs",
            "crates/carnot-core/src/bin/contrastive_energy_10030.rs",
            "python/carnot/reporting/truthfulqa_rust_parity_10030.py",
            "scripts/experiments/experiment_10030_v845_truthfulqa_rust_parity.py",
            "python/carnot/reporting/wiki_rust_parity_10016.py",
            "scripts/experiments/experiment_10016_v844_wiki_rust_parity.py",
            "tests/python/test_v844_wiki_rust_parity_10016.py",
            "python/carnot/reporting/historical_contract_inputs.py",
            "scripts/research_conductor.py",
            "Cargo.toml",
            "crates/carnot-core/Cargo.toml",
        ]
    }


def build(
    data: Json, result: Json, checks: list[Json], coverage: Json, date: str, clock: Json
) -> Json:
    """Readiness depends only on complete owned checks and numerical evidence."""
    names = [c["name"] for c in checks]
    score = int(
        len(names) == len(set(names))
        and set(REQUIRED) <= set(names)
        and all(c["passed"] for c in checks)
        and coverage.get("percent_covered") == 100.0
        and coverage.get("missing") == coverage.get("excluded") == 0
        and result.get("item_count") == 510
        and result.get("head_count") == 25
        and result.get("token_head_count") == 3
        and result.get("label_access_count") == result.get("unsafe_block_count") == 0
        and all(
            math.isfinite(result.get(k, math.inf)) and result[k] <= 1e-12
            for k in [
                "max_abs_prob_diff_all_heads",
                "max_abs_ecrc_bound_diff",
                "max_abs_slice_evalue_diff",
                "token_max_abs_diff",
                "max_abs_ebh_span_diff",
            ]
        )
        and result.get("decision_agreement_rate") == 1.0
    )
    verdict = "positive" if score else "disqualified"
    return dict(
        result,
        experiment_id=EXPERIMENT,
        task_id=TASK,
        milestone=MILESTONE,
        gate_policy=POLICY,
        run_date=date,
        verdict_class=verdict,
        honest_verdict="complete_" + verdict + "_v846_codeagent_rust_parity",
        codeagent_rust_parity_ready_score=score,
        target_model=data["target_model"],
        MODEL_SPECS=[],
        inference_substrate_class="no_model_load",
        verifier_is_oracle=False,
        generated_tokens=0,
        random_seed=10044,
        runner_identity=dict(
            executable=sys.executable, pid=os.getpid(), cli=CLI, host=os.uname().nodename
        ),
        duration_s=clock["boundary"],
        phase_timing_basis="runner-entry append-only disjoint closed monotonic spans; publication includes evidence serialization and draft commit; final atomic primary commit excluded; reported measurements never gate",
        phase_timings_s=deepcopy(clock["phases"]),
        task_timestamps=dict(
            started_at_utc=clock["started_at"],
            ended_at_utc=datetime.now(UTC).isoformat(),
            wall_time_s=clock["boundary"],
            started_monotonic_s=clock["began"],
            ended_monotonic_s=clock["began"] + clock["boundary"],
        ),
        task_clock_reference=dict(
            clock="time.monotonic", origin_s=clock["began"], utc_origin=clock["started_at"]
        ),
        health_run=dict(ran=[], passed=[], failed=[], timeouts=[], affects_gate=False),
        owned_statement_coverage=coverage,
        gate_check_summary=deepcopy(checks),
        source_references=data["source_references"],
        code_references=[reference(ROOT / p) for p in [*OWNED, TEST, RUST, SPEC, *protected()]],
        methodology="Independent Python and zero-unsafe Rust float64 replay of 510 code-agent items and all 25 frozen heads. Pure-CAL150 FST-CP, Betting e-CRC clipped-Kelly logwealth with 22 frozen integer order recipes, Hoeffding and Empirical Bernstein, SLICE disjoint pairs and candidate e-values, HG-CRC group decision banks, DS-CP, CSA, CLIFT and e-Closure. Recover omitted CAL numerical loss operands from full-rank authenticated TRAIN/CAL diagnostics only. No evaluator files, TEST annotations, fitting, model load or inference. All group banks are replayed without claiming unopened per-item group assignments. Frozen certificate replay proves deployment parity, not efficacy or exchangeability. Three token/span heads, discrete CiteGuard, Smoothed-CT and Betting e-BH are independently replayed. Authenticated per-hypothesis ranks preserve exact discrete ties. Speedup is descriptive.",
    )


def publish(path: Path, value: Json) -> None:
    """Retain bulky evidence with task provenance and authenticate the primary JSON."""
    if isinstance(value["per_unit_rows"], list):
        row_count = len(value["per_unit_rows"])
        sidecar = Path(value.get("work_directory", path.parent)) / "per_unit_rows.json"
        keys = [
            "experiment_id",
            "task_id",
            "milestone",
            "gate_policy",
            "target_model",
            "MODEL_SPECS",
            "inference_substrate_class",
            "verifier_is_oracle",
            "runner_identity",
            "phase_timing_basis",
            "phase_timings_s",
            "task_timestamps",
            "task_clock_reference",
        ]
        atomic_json(sidecar, dict({k: value[k] for k in keys}, rows=value["per_unit_rows"]))
        value["per_unit_rows"] = dict(reference(sidecar), row_count=row_count)
    if (
        isinstance(value.get("numerical_diagnostics"), dict)
        and "path" not in value["numerical_diagnostics"]
    ):
        numerical = Path(value.get("work_directory", path.parent)) / "numerical_diagnostics.json"
        atomic_json(numerical, value["numerical_diagnostics"])
        value["numerical_diagnostics"] = reference(numerical)
    value.pop("reproducibility_checksum", None)
    value["reproducibility_checksum"] = canonical_hash(value)
    atomic_json(path, value)


def run(name: str, argv: list[str], raw: Path, timeout: float = 600) -> Json:
    """Print flushed boundaries around bounded, heartbeat-enabled child work."""
    progress(name + "_before")
    receipt = command(name, argv, raw, timeout)
    progress(name + "_after passed=" + str(receipt["passed"]))
    return receipt


def rust_coverage(raw: Path) -> Json:
    """Use LLVM counters for this binary only, without rebuilding dependencies."""
    raw.mkdir(parents=True, exist_ok=True)
    receipts = []
    executables = []
    for kind, profile in [("main", "dev"), ("tests", "test")]:
        receipt = run(
            "rust_instrument_" + kind,
            [
                "cargo",
                "rustc",
                "-p",
                "carnot-core",
                "--bin",
                "contrastive_energy_10044",
                "--features",
                "serde_json/float_roundtrip",
                "--profile",
                profile,
                "--message-format=json",
                "--",
                "-Cinstrument-coverage",
                "-Copt-level=0",
            ],
            raw,
            600,
        )
        receipts.append(receipt)
        require(receipt["passed"], "Rust instrumentation failed")
        messages = [
            json.loads(line)
            for line in Path(receipt["stdout_reference"]["path"]).read_text().splitlines()
        ]
        executables.append(next(m["executable"] for m in messages if m.get("executable")))
    data = sources(ROOT)
    atomic_json(raw / "operands.json", data["input"])
    for kind, executable, arguments in [
        (
            "main",
            executables[0],
            [str(raw / "operands.json"), str(raw / "predictions.json")],
        ),
        ("tests", executables[1], []),
    ]:
        receipt = run(
            "rust_profile_" + kind,
            [
                "env",
                "LLVM_PROFILE_FILE=" + str(raw / ("profile-" + kind + "-%p.profraw")),
                executable,
                *arguments,
            ],
            raw,
            120,
        )
        receipts.append(receipt)
        require(receipt["passed"], "Rust instrumented execution failed")
    invalid = run(
        "rust_profile_invalid_usage",
        ["env", "LLVM_PROFILE_FILE=" + str(raw / "profile-invalid-%p.profraw"), executables[0]],
        raw,
        120,
    )
    invalid["passed"] = (
        not invalid["passed"] and not invalid["timed_out"] and invalid["exit_code"] != 0
    )
    invalid["expected_nonzero_exit"] = True
    receipts.append(invalid)
    require(invalid["passed"], "invalid CLI did not fail closed")
    merged = raw / "merged.profdata"
    receipt = run(
        "rust_coverage_merge",
        [
            "llvm-profdata",
            "merge",
            "-sparse",
            *[str(p) for p in raw.glob("profile-*.profraw")],
            "-o",
            str(merged),
        ],
        raw,
        120,
    )
    receipts.append(receipt)
    require(receipt["passed"], "Rust coverage merge failed")
    receipt = run(
        "rust_coverage_export",
        [
            "llvm-cov",
            "export",
            executables[0],
            "-object=" + executables[1],
            "-instr-profile=" + str(merged),
            str(ROOT / RUST),
        ],
        raw,
        120,
    )
    receipts.append(receipt)
    require(receipt["passed"], "Rust coverage export failed")
    report = json.loads(Path(receipt["stdout_reference"]["path"]).read_bytes())
    summary = next(
        f["summary"] for f in report["data"][0]["files"] if f["filename"] == str(ROOT / RUST)
    )
    # Dev/test crate hashes create duplicate mappings in LLVM's aggregate summary.
    # Count physical executable source lines from the emitted LCOV counters, and
    # retain the raw summary so that the different denominators stay auditable.
    receipt = run(
        "rust_coverage_lcov",
        [
            "llvm-cov",
            "export",
            "-format=lcov",
            executables[0],
            "-object=" + executables[1],
            "-instr-profile=" + str(merged),
            str(ROOT / RUST),
        ],
        raw,
        120,
    )
    receipts.append(receipt)
    require(receipt["passed"], "Rust source line export failed")
    counters: dict[int, int] = {}
    for line in Path(receipt["stdout_reference"]["path"]).read_text().splitlines():
        if line.startswith("DA:"):
            location, hits = [int(v) for v in line[3:].split(",")[:2]]
            counters[location] = counters.get(location, 0) + hits
    count, covered = len(counters), sum(v > 0 for v in counters.values())
    lines = dict(count=count, covered=covered, percent=100 * covered / count if count else 0.0)
    functions = summary["functions"]
    return dict(
        name="rust_line_coverage",
        passed=lines["count"] > 0 and lines["percent"] == 100.0 and functions["percent"] == 100.0,
        lines=lines,
        functions=functions,
        llvm_summary=summary,
        line_coverage_basis="union of actual LCOV DA counters across main and unit executables; no exclusions",
        excluded=0,
        receipts=receipts,
    )


def qualify(raw: Path) -> tuple[list[Json], Json]:
    """Run only owned checks and AST-discovered tests importing the new module."""
    progress("ast_importers_before")
    consumers = code_importers(ROOT, OWNED, TEST)
    tests = sorted({TEST, *(p for p in consumers if p.startswith("tests/"))})
    progress("ast_importers_after")
    py, cov_file = str(ROOT / ".venv/bin/python"), raw / "coverage"
    jobs = [
        (
            "owned_pytest",
            [
                "env",
                "COVERAGE_FILE=" + str(cov_file),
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
        ("spec", [py, "scripts/check_spec_coverage.py", *tests, RUST]),
        ("rustfmt", ["rustfmt", "--check", "--edition", "2021", RUST]),
        (
            "cargo_clippy",
            [
                "env",
                "RUSTC_WORKSPACE_WRAPPER=clippy-driver",
                "cargo",
                "rustc",
                "-p",
                "carnot-core",
                "--bin",
                "contrastive_energy_10044",
                "--features",
                "serde_json/float_roundtrip",
                "--",
                "-D",
                "warnings",
            ],
        ),
        (
            "cargo_test",
            [
                "cargo",
                "test",
                "-p",
                "carnot-core",
                "--bin",
                "contrastive_energy_10044",
                "--features",
                "serde_json/float_roundtrip",
            ],
        ),
        (
            "cargo_build",
            [
                "cargo",
                "build",
                "--release",
                "-p",
                "carnot-core",
                "--bin",
                "contrastive_energy_10044",
                "--features",
                "serde_json/float_roundtrip",
            ],
        ),
    ]
    checks = [run(name, argv, raw / "logs") for name, argv in jobs]
    next(c for c in checks if c["name"] == "cargo_clippy")["scope"] = (
        "clippy-driver -D warnings on owned binary; exact package clippy diagnostics retained in post-gate health_run"
    )
    progress("zero_unsafe_before")
    scan = unsafe_scan(ROOT / RUST)
    progress("zero_unsafe_after passed=" + str(scan["passed"]))
    checks.extend(
        [
            scan,
            rust_coverage(raw / "native_coverage"),
            dict(
                name="ast_importers",
                passed=all(p in tests for p in consumers if p.startswith("tests/")),
                observed=consumers,
                inspection="Python AST import inspection",
            ),
        ]
    )
    progress("owned_statement_coverage_before")
    cov = Coverage(data_file=str(cov_file), config_file=False)
    cov.load()
    per_file: list[Json] = []
    for path in OWNED:
        _, statements, exclusions, misses, _ = cov.analysis2(str(ROOT / path))
        per_file.append(
            dict(path=path, statements=len(statements), excluded=exclusions, missing=misses)
        )
    total = sum(r["statements"] for r in per_file)
    missing, excluded = (
        sum(len(r["missing"]) for r in per_file),
        sum(len(r["excluded"]) for r in per_file),
    )
    coverage = dict(
        percent_covered=100 * (total - missing) / total if total else 0.0,
        missing=missing,
        excluded=excluded,
        per_file=per_file,
    )
    checks.append(
        dict(
            name="owned_statement_coverage",
            passed=bool(total) and missing == excluded == 0,
            observed=coverage,
        )
    )
    progress("owned_statement_coverage_after percent=" + str(coverage["percent_covered"]))
    return checks, coverage


def health_run(raw: Path) -> Json:
    """Run the complete historical suite once after gates, bounded to 600 seconds."""
    began = time.monotonic()
    receipts = []
    for name, argv, limit in [
        ("repository_fmt", ["cargo", "fmt", "--check"], 30),
        (
            "repository_clippy",
            [
                "cargo",
                "clippy",
                "-p",
                "carnot-core",
                "--bin",
                "contrastive_energy_10044",
                "--",
                "-D",
                "warnings",
            ],
            30,
        ),
        ("repository_health", [str(ROOT / ".venv/bin/pytest"), "tests/python", "-q"], 600),
    ]:
        receipts.append(
            run(name, argv, raw, min(limit, max(0.01, 600 - (time.monotonic() - began))))
        )
    details = [
        line
        for receipt in receipts
        for key in ["stdout_reference", "stderr_reference"]
        for line in Path(receipt[key]["path"]).read_text(errors="replace").splitlines()
        if any(marker in line for marker in ["FAILED", "ERROR", "E   ", "error:", "Diff in"])
    ]
    return dict(
        ran=receipts,
        passed=[r["name"] for r in receipts if r["passed"]],
        failed=[r["name"] for r in receipts if not r["passed"]],
        timeouts=[r["name"] for r in receipts if r["timed_out"]],
        failure_details=details,
        wall_time_s=time.monotonic() - began,
        affects_gate=False,
    )


def replay(path: Path) -> Json:
    """Authenticate retained bytes and recompute science in a fresh native process."""
    artifact = json.loads(path.read_bytes())
    checksum = artifact.pop("reproducibility_checksum")
    require(checksum == canonical_hash(artifact), "artifact checksum drift")
    for ref in artifact["code_references"] + artifact["source_references"]:
        require(sha256_file(Path(ref["path"])) == ref["sha256"], "replay evidence drift")
    data = sources(ROOT)
    with TemporaryDirectory(prefix="exp10044-cold-") as directory:
        fresh = measure(data, Path(directory))
    for key in [
        "item_count",
        "head_count",
        "label_access_count",
        "unsafe_block_count",
        "max_abs_prob_diff_all_heads",
        "max_abs_ecrc_bound_diff",
        "max_abs_slice_evalue_diff",
        "token_max_abs_diff",
        "max_abs_ebh_span_diff",
        "token_head_count",
        "token_parity_breakdown",
        "decision_agreement_rate",
        "parity_breakdown",
        "rows",
        "per_unit_rows",
        "numerical_diagnostics",
    ]:
        actual = (
            read(artifact[key])["rows"]
            if key == "per_unit_rows"
            else read(artifact[key])
            if key == "numerical_diagnostics"
            else artifact[key]
        )
        require(actual == fresh[key], "replay scientific drift: " + key)
    expected = build(
        data,
        fresh,
        artifact["gate_check_summary"],
        artifact["owned_statement_coverage"],
        artifact["run_date"],
        clock_state(),
    )
    for key in [
        "experiment_id",
        "task_id",
        "milestone",
        "gate_policy",
        "random_seed",
        "codeagent_rust_parity_ready_score",
        "verdict_class",
        "honest_verdict",
        "target_model",
        "MODEL_SPECS",
    ]:
        require(
            type(artifact[key]) is type(expected[key]) and artifact[key] == expected[key],
            "replay identity/readiness drift: " + key,
        )
    return dict(passed=True, item_count=510, label_access_count=0)


def qa(candidate: Path, raw: Path, names: list[str]) -> list[Json]:
    """Use one verifier predicate and preserve raw diagnostic logs."""
    py = str(ROOT / ".venv/bin/python")
    jobs = dict(
        cold_replay=[
            "env",
            "--unset=PYTHONPATH",
            py,
            "-u",
            str(ROOT / CLI),
            "--replay",
            str(candidate),
        ],
        verifier_check=[py, "scripts/adversarial_verify.py", str(candidate), "--json"],
        row_lint=[py, "scripts/verdict_row_consistency_lint.py", "--strict", str(candidate)],
    )
    checks = []
    for name in names:
        receipt = run(name, jobs[name], raw, 360)
        if name == "verifier_check":
            try:
                reports = json.loads(Path(receipt["stdout_reference"]["path"]).read_bytes())[
                    "reports"
                ]
                require(
                    isinstance(reports, list)
                    and len(reports) == 1
                    and isinstance(reports[0], dict),
                    "invalid verifier reports",
                )
                for report in reports:
                    for severity in ["warning", "critical"]:
                        report.setdefault(
                            severity + "_count",
                            sum(f.get("severity") == severity for f in report["flags"]),
                        )
                receipt["passed"] = all(
                    verifier_check(r, receipt["timed_out"], receipt["exit_code"]) for r in reports
                )
                receipt["report"] = reports
            except (ValueError, OSError, KeyError, TypeError):
                receipt["passed"] = False
        checks.append(receipt)
    return checks


def main(argv: list[str] | None = None, clock: Json | None = None) -> int:
    """Run current-work gates, bounded health and final authenticated publication."""
    clock = clock_state() if clock is None else clock
    progress("startup")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--date", default="20261210")
    parser.add_argument("--replay", type=Path)
    args = parser.parse_args(argv)
    if args.replay:
        print(json.dumps(replay(args.replay)), flush=True)
        return 0
    raw = ROOT / "results/raw" / NAME / str(time.time_ns())
    raw.mkdir(parents=True, exist_ok=True)
    events, candidate = raw / "phase_events.jsonl", raw / "candidate.json"
    mark(clock, "launch", events)
    baseline = protected()
    progress("input_load_before")
    data = sources(ROOT)
    mark(clock, "input_load", events)
    progress("compute_before")
    # Build the production executable before measuring or invoking native tests.
    receipt = run(
        "initial_cargo_build",
        [
            "cargo",
            "build",
            "--release",
            "-p",
            "carnot-core",
            "--bin",
            "contrastive_energy_10044",
            "--features",
            "serde_json/float_roundtrip",
        ],
        raw / "logs",
    )
    require(receipt["passed"], "release build failed")
    result = measure(data, raw)
    mark(clock, "compute", events)
    require(clock["boundary"] <= 3300, "measurement safety deadline")
    progress("owned_gates_before")
    checks, coverage = qualify(raw)
    checks.append(
        dict(name="nonmutation", passed=baseline == protected(), observed=canonical_hash(baseline))
    )
    mark(clock, "owned_gates", events)
    for stage in ["preflight", "qualified"]:
        value = build(data, result, checks, coverage, args.date, clock)
        value["work_directory"] = str(raw)
        publish(candidate, value)
        current = qa(candidate, raw / stage, ["cold_replay"])
        if stage == "preflight":
            mark(clock, "cold_replay", events)
        current += qa(candidate, raw / stage, ["verifier_check", "row_lint"])
        checks = [c for c in checks if c["name"] not in QA] + current
    mark(clock, "artifact_gates", events)
    value = build(data, result, checks, coverage, args.date, clock)
    require(value["codeagent_rust_parity_ready_score"] == 1, "owned qualification failed")
    progress("health_run_before")
    health = health_run(raw / "health")
    mark(clock, "health_run", events)
    progress("publication_before")
    value = build(data, result, checks, coverage, args.date, clock)
    value.update(health_run=health, work_directory=str(raw))
    publish(candidate, value)
    mark(clock, "publication", events)
    require(clock["boundary"] <= 4800, "process safety deadline")
    value.update(
        duration_s=clock["boundary"],
        phase_timings_s=deepcopy(clock["phases"]),
        task_timestamps=dict(
            value["task_timestamps"],
            ended_at_utc=datetime.now(UTC).isoformat(),
            wall_time_s=clock["boundary"],
            ended_monotonic_s=clock["began"] + clock["boundary"],
        ),
        phase_events_reference=reference(events),
    )
    publish(ROOT / "results" / (NAME + ".json"), value)
    progress(
        "published verdict="
        + value["verdict_class"]
        + " probability_diff="
        + str(result["max_abs_prob_diff_all_heads"])
        + " coverage="
        + str(coverage["percent_covered"])
    )
    return 0
