"""REQ-REPORT-9515-V812: admit exact archived answers without new model work.

Original human authority fixes the population. Separate preprocessing states
keep future answers and evaluator targets outside each fit.
"""

from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
from typing import Any

import numpy as np

from carnot.reporting import logits_shard_v822 as shard
from carnot.reporting.online_methods_9132 import transform
from carnot.reporting.current_work_receipt import (
    atomic_json,
    canonical_hash,
    sha256_file,
    validate_current_work_receipt,
)

Json = dict[str, Any]
ROOT = Path(__file__).resolve().parents[3]
POLICY, SEED = "current_milestone_only_v1", 8229729
MODE = "single_pass_padded_n256_cap1024"
NAME, TASK = "experiment_9729_v822_logit_admission", "exp9729-logit-admission"
CLI, TEST = f"scripts/experiments/{NAME}.py", "tests/python/test_logit_admission_v822.py"
OWNED = [
    "python/carnot/reporting/logit_admission_v822.py",
    "python/carnot/reporting/logit_admission_runner_v822.py",
    CLI,
]
MODEL_SPECS: list[Json] = []
PINS = {
    "results/experiment_9097_v776_human_authority.json": (
        "sha256:24c9e0983d9a4eb0aa5a488b5467386e57d6f13b79447f0f3a2f3d1c68e25532",
        "source_ready_score",
    ),
    "results/experiment_9724_v822_logit_runtime.json": (
        "sha256:bbc5f68033127cda7d870745a346f328d8f2a7dbebfca12ed6d96bab64ae9112",
        "logit_runtime_ready_score",
    ),
    "results/experiment_9726_v822_logits_a.json": (
        "sha256:0cd68547bd39214a752d202fd30e9d84542a342d6f8d22874e9538b7be04925e",
        "logits_a_ready_score",
    ),
    "results/experiment_9727_v822_logits_b.json": (
        "sha256:8eedaf4ca32a9f355dacc3f51b98207f59bb8de11ece4b1cf2890606a4543ff2",
        "logits_b_ready_score",
    ),
    "results/experiment_9728_v822_logits_c.json": (
        "sha256:e82077939ff958aeb1a1aa69aad6dc0a15d12e3e96d6dcadff5f49a0d38e9950",
        "logits_c_ready_score",
    ),
    "results/experiment_9126_v778_logit_methods.json": (
        "sha256:16cd3742f2ec4dea0d67b6503e3d9e4dd84f7a3898fdbe15087065208ed1a1fb",
        "methods_ready_score",
    ),
    "results/experiment_9132_v778_online_methods.json": (
        "sha256:f59a4197962a8591757d094b480082a9abcad40e81ecd2e1bf6244218802bd55",
        "online_methods_ready_score",
    ),
}
ref, read, progress, operand = shard.ref, shard.read, shard.progress, shard.operand


def inspect(root: Path) -> Json:
    """Authenticate exact paths before fields and retain every failed operand."""
    work: Json = dict(checks=[], sources=[], shards=[], works=[], authority=dict(rows=[]))
    loaded = []
    for name, (digest, field) in PINS.items():
        path = root / name
        observed = ref(path)["sha256"] or "missing_file"
        work["checks"].append(operand(path, "sha256", digest, observed))
        value = json.loads(path.read_bytes()) if observed == digest else {}
        work["checks"].append(
            operand(
                path,
                field,
                1,
                value.get(field, "missing_file" if observed == "missing_file" else "missing_field"),
            )
        )
        work["sources"].append(dict(ref(path), imported_fields=[field]))
        loaded.append(value)
    work["authority"], work["runtime"] = loaded[:2]
    work["shards"] = loaded[2:5]
    if not all(r["passed"] for r in work["checks"]):
        return work
    try:
        for value in work["shards"]:
            original = read(value["work_reference"])
            if read(value["feature_shard_reference"])["rows"] != value["rows"]:
                raise ValueError("feature_shard_drift")
            work["works"].append(original)
            for reference in [
                value["work_reference"],
                value["feature_shard_reference"],
                *original["sources"],
            ]:
                if sha256_file(Path(reference["path"])) != reference["sha256"]:
                    raise ValueError("source_drift:" + reference["path"])
                work["sources"].append(reference)
        vocabularies = []
        for source in work["shards"]:
            receipt = source["current_work_receipts"][0]
            if (
                validate_current_work_receipt(receipt)
                or receipt["invocation_counts"]["forward_calls_completed"] != 300
            ):
                raise ValueError("upstream_current_work_drift")
            vocabularies.extend(
                r["receipt"]["vocabulary"]
                for r in source["preconditions_checked"]
                if r["resource"] == "embedded_tokenizer_cuda_residency"
            )
        if vocabularies != [248320] * 3 or len({r["pad_token_id"] for r in work["shards"]}) != 1:
            raise ValueError("embedded_tokenizer_dimension_or_padding_drift")
        work["vocabulary"] = 248320
        work["online"] = read(loaded[6]["initial_roster_reference"])
        work["sources"].extend(
            [loaded[6]["initial_roster_reference"], loaded[5]["static_protocol_reference"]]
        )
        if read(loaded[5]["static_protocol_reference"]) != shard.methods.protocol():
            raise ValueError("static_protocol_drift")
        work["evaluator_reference"] = work["authority"]["evaluator_label_reference"]
        read(work["evaluator_reference"])
        work["sources"].append(work["evaluator_reference"])
    except (OSError, ValueError, KeyError, TypeError) as error:
        work["checks"].append(operand(root, "transitive_custody", True, str(error)))
    return work


def fit_view(rows: list[Json], fit_qids: set[str], role: str) -> Json:
    """Fit medians and population scaling only on the declared training groups."""
    x = np.asarray([r["features"] for r in rows], dtype=float)
    selected = np.asarray([r["qid"] in fit_qids for r in rows])
    train = x[selected]
    if not len(train) or np.any(np.all(np.isnan(train), axis=0)):
        raise ValueError("missing_training_feature")
    median = np.nanmedian(train, axis=0)
    filled = np.where(np.isnan(x), median, x)
    mean, scale = filled[selected].mean(axis=0), filled[selected].std(axis=0)
    scale[scale == 0] = 1
    standardized = (filled - mean) / scale
    fitted = dict(
        median=median.tolist(),
        mean=mean.tolist(),
        scale=scale.tolist(),
        minimum=standardized[selected].min(axis=0).tolist(),
        maximum=standardized[selected].max(axis=0).tolist(),
    )
    transformed = transform(x, fitted) if role == "initial100" else standardized
    return dict(
        fit_role=role,
        fit_qids=sorted(fit_qids),
        fit_unit_ids=[r["unit_id"] for r, flag in zip(rows, selected, strict=True) if flag],
        fitted=fitted,
        rows=[
            dict(r, transformed_features=z.tolist()) for r, z in zip(rows, transformed, strict=True)
        ],
    )


def diagnostics(
    row: Json, value: Json, *, vocabulary: int | None = None
) -> tuple[Json, list[Json]]:
    """Keep entropy and surprise sequences; candidate identities use retained vectors only."""
    tokens = value["token_statistics"]
    prepared = row["prepared"]
    prefix = bytes.fromhex(prepared["prefix_bytes_hex"])
    if (
        len(prepared["question_tokens"]) > 256
        or len(prepared["answer_tokens"]) > 768
        or len(prepared["prefix_tokens"]) != value["prefix_length"]
        or len(prepared["prefix_tokens"]) + len(tokens) - 1 > 256
        or not prefix.startswith(b"Question:\n")
        or not prefix.endswith(b"\nAnswer:\n")
        or [r["token_id"] for r in tokens] != prepared["answer_tokens"]
        or value["features"] != row["features"]
    ):
        raise ValueError("token_boundary_cap_or_feature_drift")
    positions, parity = [], []
    raw = value["raw_vectors"]
    vectors = np.load(Path(raw["path"]), allow_pickle=False) if raw else []
    for i, token in enumerate(tokens):
        if vocabulary is not None and token["vocabulary_size"] != vocabulary:
            raise ValueError("full_vocabulary_dimension_drift")
        sampled = i < len(vectors)
        if sampled:
            vector = vectors[i]
            top = np.argsort(-vector, kind="stable")[:5]
            if not math.isclose(
                float(np.exp(vector.max() - token["logsumexp"])),
                token["max_probability"],
                abs_tol=1e-10,
            ):
                raise ValueError("raw_probability_drift")
            positions.append(
                dict(
                    answer_position=i,
                    top_token_ids=top.tolist(),
                    probabilities=np.exp(vector[top] - token["logsumexp"]).tolist(),
                )
            )
        parity.append(
            dict(
                unit_id=row["unit_id"],
                qid=row["qid"],
                sibling=row["sibling"],
                **token,
                raw_vector_recomputed=sampled,
                scalar_parity=True,
                adjacent_pair_retained=i + 1 < len(tokens),
                exclusion_reason=None,
            )
        )
    nll = [r["nll"] for r in tokens]
    view = {
        k: row[k]
        for k in [
            "unit_id",
            "qid",
            "sibling",
            "role",
            "group_id",
            "status",
            "features",
            "token_count",
        ]
    }
    view.update(
        token_entropy_sequence=[r["entropy"] for r in tokens],
        token_surprise_sequence=nll,
        tail_surprise=dict(
            max=max(nll),
            quantiles=dict(
                zip(
                    ["q90", "q95", "q99"], np.quantile(nll, [0.9, 0.95, 0.99]).tolist(), strict=True
                )
            ),
            upper_decile_mean=float(np.mean(sorted(nll)[-max(1, math.ceil(len(nll) / 10)) :])),
        ),
        guri=dict(
            positions=positions,
            supported_positions=len(positions),
            total_positions=len(tokens),
            support="retained full-vocabulary sample only",
        ),
        cap_accounting=dict(
            question_retained=len(prepared["question_tokens"]),
            answer_retained=len(tokens),
            question_cap=256,
            answer_cap=768,
            physical_pad_length=256,
            original_unclipped_counts="not retained by producer; no inferred counts",
        ),
    )
    return view, parity


def admit(work: Json) -> Json:
    """Require all original slots and the same padded runtime before fitting either view."""
    original = work["authority"]["rows"]
    rows = [r for source in work["shards"] for r in source["rows"]]
    expected = {r["unit_id"]: r for r in original}
    if (
        len(original) != 900
        or len(expected) != 900
        or len(rows) != 900
        or {r["unit_id"] for r in rows} != set(expected)
    ):
        raise ValueError("exact_900_population_required")
    qids = sorted({r["qid"] for r in original})
    roles = {
        role: {r["qid"] for r in original if r["role"] == role} for role in ["TRAIN", "CAL", "TEST"]
    }
    if len(qids) != 300 or [len(roles[k]) for k in roles] != [150, 50, 100]:
        raise ValueError("original_partition_drift")
    config = work["runtime"]["qualified_runtime_config"]
    if config["mode"] != MODE or config["pad_length"] != 256 or config["cap_length"] != 1024:
        raise ValueError("padded_config_required")
    features, reductions = [], []
    for index, (source, source_work) in enumerate(zip(work["shards"], work["works"], strict=True)):
        progress(f"admit_shard_{index}_before")
        if source["qualified_runtime_config"] != config or source_work["config"] != config:
            raise ValueError("runtime_config_drift")
        for field in ["model", "native_libraries", "protocol"]:
            if source_work[field] != work["runtime"]["work"][field]:
                raise ValueError("runtime_identity_drift:" + field)
        if sorted({r["qid"] for r in source["rows"]}) != qids[index * 100 : (index + 1) * 100]:
            raise ValueError("shard_overlap_or_membership")
        shard.verify_rows(source_work, source["rows"])
        texts = {r["unit_id"]: r for r in source_work["roster"]}
        for number, row in enumerate(source["rows"]):
            if number % 30 == 0:
                progress(f"admit_shard_{index}_answer_{number}")
            authority = expected[row["unit_id"]]
            text = texts[row["unit_id"]]
            if (
                any(row[k] != authority[k] for k in ["qid", "role", "group_id"])
                or row["sibling"] != authority["generator"]
                or row["condition"] != MODE
                or set(text)
                - {"unit_id", "qid", "sibling", "question", "answer_text", "role", "group_id"}
                or any(
                    "sha256:" + hashlib.sha256(text[k].encode()).hexdigest() != authority[h]
                    for k, h in [("question", "question_sha256"), ("answer_text", "answer_sha256")]
                )
            ):
                raise ValueError("original_identity_or_label_leak")
            if row["status"] != "completed" or not row["token_count"]:
                raise ValueError("failed_or_empty_slot_retained")
            value = read(row["statistics_reference"])
            view, parity = diagnostics(row, value, vocabulary=work.get("vocabulary"))
            features.append(view)
            reductions.extend(parity)
        progress(f"admit_shard_{index}_after")
    by_id = {r["unit_id"]: r for r in rows}
    features_by_id = {r["unit_id"]: r for r in features}
    ordered = [by_id[r["unit_id"]] for r in original]
    features = [features_by_id[r["unit_id"]] for r in original]
    initial = work["online"]["initial_group_roster"]
    stream = [q for block in work["online"]["stream_roster"] for q in block]
    if (
        len(initial) != 100
        or len(set(initial)) != 100
        or len(stream) != 50
        or len(set(stream)) != 50
        or set(initial) & set(stream)
        or set(initial) | set(stream) != roles["TRAIN"]
    ):
        raise ValueError("online_initial100_stream50_drift")
    online = fit_view(features, set(initial), "initial100")
    online["stream_roster"] = work["online"]["stream_roster"]
    for row in online["rows"]:
        row["online_role"] = (
            "initial100"
            if row["qid"] in initial
            else "stream50"
            if row["qid"] in stream
            else row["role"]
        )
    return dict(
        rows=ordered,
        raw_reduction_rows=reductions,
        static=fit_view(features, roles["TRAIN"], "TRAIN150"),
        online=online,
        evaluator_reference=work["evaluator_reference"],
        population_checksum=canonical_hash(
            [{k: r[k] for k in ["unit_id", "qid", "role", "group_id"]} for r in original]
        ),
    )
