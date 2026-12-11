"""Seal RAGTruth QA roles and exact source annotations without inference.

The trusted sampler reads source labels for balance. Public roles are sealed
before the TEST evaluator is created. Replay never reads that private file.
"""

from __future__ import annotations

from collections import Counter
from datetime import datetime, UTC
import hashlib
import json
import re
import unicodedata
from pathlib import Path
import time
from typing import Any

from carnot.reporting.acl_cohort_authority_9966 import target_model
from carnot.reporting.ragtruth_summary_cohort_authority_10090 import PRIOR as RAGTRUTH_PRIOR
from carnot.reporting.fever_gold_cohort_authority_9830 import vault_blob, write_vault
from carnot.reporting.halueval_general_cohort_9763 import (
    MODEL_SHA256,
    ROOT,
    hash_value,
    load_tokenizer,
    read_reference,
    reference,
    shingles,
    write_json,
)
from carnot.reporting.nlifever_cohort_authority_9927 import auc
from carnot.reporting.summ_cohort_authority_9888 import document_hash

Json = dict[str, Any]
SEED, GATE_POLICY = 10104, "current_milestone_only_v1"
SOURCES = {k: ROOT / f"data/ragtruth/{k}.jsonl" for k in ("source_info", "response")}
SOURCE_SHA256 = dict(
    source_info="sha256:0dffc26ea9f3c1c3d7c7e8336b56ef1646e3cec876edffcca3c9c624d12d578b",
    response="sha256:e4c2e4ac24fff676d8984cc61c35d791612fadc58015335d97dd632375e18073",
)
PRIOR = (*RAGTRUTH_PRIOR, 10090)
ROLES = dict(TRAIN240=240, CAL180=180, TEST180=180)
SHARDS = dict(a=[0, 200], b=[200, 400], c=[400, 600])
SEVERITIES = {
    "Evident Conflict",
    "Evident Baseless Info",
    "Subtle Conflict",
    "Subtle Baseless Info",
}
ANNOTATION_FIELDS = {"label", "hallucination_spans", "severity_tags"}
PUBLIC_FIELDS = {
    "item_id",
    "source_id",
    "source_row_id",
    "source_split",
    "source_model",
    "context_sha256",
    "context",
    "question",
    "passages",
    "lexical_retrieval_coverage",
    "prompt",
    "answer",
    "tokens_cond",
    "tokens_uncond",
    "total_tokens_cond",
    "total_tokens_uncond",
    "answer_start",
    "answer_start_uncond",
    "answer_token_count",
    "static_role",
    "selection_order",
    "shard",
}


class InputAuthenticationError(ValueError):
    """Approved source or vocabulary bytes do not match."""


def progress(phase: str) -> None:
    """Flush a timestamp so long work stays visible."""
    print(f"[exp10104] phase={phase} timestamp={datetime.now(UTC).isoformat()}", flush=True)


def identity() -> Json:
    """Bind evidence to this task and its fixed seed."""
    return dict(
        experiment_id=10104,
        task_id="exp10104-ragtruth-qa-cohort-authority",
        milestone="2026.12.851",
        random_seed=SEED,
        gate_policy=GATE_POLICY,
    )


def stamp(value: Json) -> Json:
    """Hash canonical semantic fields without the checksum field."""
    return dict(
        value,
        reproducibility_checksum=hash_value(
            {k: v for k, v in value.items() if k != "reproducibility_checksum"}
        ),
    )


def envelope(ref: Json) -> Json:
    """Distinguish vocabulary access from loaded inference weights."""
    return dict(
        **identity(),
        target_model=target_model(ref),
        MODEL_SPECS=[],
        inference_substrate="authenticated_gguf_vocabulary_only",
        inference_substrate_class="no_model_load",
        verifier_is_oracle=False,
    )


def protocol() -> Json:
    """Freeze source, token, pairing and split rules before vault creation."""
    return dict(
        dataset="RAGTruth/QA",
        seed=SEED,
        token_budget=1024,
        official_range=[5, 25],
        roles=ROLES,
        shards=SHARDS,
        templates=dict(
            conditional="{prompt}\n\nAnswer:\n{answer}",
            unconditional="Answer:\n{answer}",
            add_bos=False,
            special=False,
        ),
        pairing="min absolute answer token length difference; response id tie break",
        selection="Seed 10104 ranks sources. Assign forced classes first. Admit all official sources into TEST180.",
        annotation_boundary="Source labels set balance. Publish TRAIN240 and CAL180 annotations. Seal public roles before TEST vault creation.",
        lexical_coverage=dict(
            reference="https://arxiv.org/abs/2610.22615",
            method="Unique normalized question or answer words found in passages, divided by each word set size.",
            normalization="Unicode NFKC, case folding, Unicode word matching. Empty sets score zero.",
            interpretation="Label-free lexical proxies. These do not reproduce semantic drift or measure factual support.",
        ),
        scientific_efficacy_measured=False,
    )


def lexical_coverage(question: str, passages: str, answer: str) -> dict[str, float]:
    """Measure word recall without labels. Lexical overlap cannot prove factual support."""
    words = [
        set(re.findall(r"\w+", unicodedata.normalize("NFKC", text).casefold()))
        for text in (question, passages, answer)
    ]
    return {
        name: len(words[i] & words[1]) / max(1, len(words[i]))
        for i, name in ((0, "question_word_recall"), (2, "answer_word_recall"))
    }


def project(sources: list[Json], responses: list[Json]) -> list[Json]:
    """Keep only good QA rows with exact character spans and known tags."""
    source_map = {r["source_id"]: r for r in sources if r.get("task_type") == "QA"}
    clean = []
    for row in responses:
        source = source_map.get(row.get("source_id"))
        if (
            not source
            or not isinstance(source.get("source_info"), dict)
            or not all(
                isinstance(source["source_info"].get(k), str) and source["source_info"][k].strip()
                for k in ("question", "passages")
            )
            or row.get("quality") != "good"
            or row.get("split") not in ("test", "train")
            or not all(
                isinstance(v, str) and v.strip()
                for v in (
                    row.get("response"),
                    row.get("model"),
                    source.get("prompt"),
                )
            )
        ):
            continue
        spans = row.get("labels")
        if not isinstance(spans, list) or any(
            not isinstance(s, dict)
            or type(s.get("start")) is not int
            or type(s.get("end")) is not int
            or not 0 <= s["start"] < s["end"] <= len(row["response"])
            or s.get("text") != row["response"][s["start"] : s["end"]]
            or s.get("label_type") not in SEVERITIES
            for s in spans
        ):
            continue
        question, passages = (source["source_info"][k] for k in ("question", "passages"))
        context = f"Question:\n{question}\n\nPassages:\n{passages}"
        clean.append(
            dict(
                item_id="ragtruth:" + row["id"],
                source_id=row["source_id"],
                source_row_id=row["id"],
                source_split=row["split"],
                source_model=row["model"],
                context=context,
                question=question,
                passages=passages,
                lexical_retrieval_coverage=lexical_coverage(question, passages, row["response"]),
                context_sha256=document_hash(context),
                prompt="Context:\n" + context,
                answer=row["response"],
                _label=int(bool(spans)),
                _spans=spans,
                _severity_tags=sorted({s["label_type"].split()[0] for s in spans}),
            )
        )
    return clean


def measure(model: Any, row: Json) -> Json:
    """Require equal answer token slices and at most 1024 tokens per prompt."""
    result: Json = {}
    tails = []
    for name, prefix in (("cond", row["prompt"] + "\n\nAnswer:\n"), ("uncond", "Answer:\n")):
        start = model.tokenize(prefix.encode(), add_bos=False, special=False)
        tokens = model.tokenize((prefix + row["answer"]).encode(), add_bos=False, special=False)
        if not 0 < len(start) < len(tokens) <= 1024 or tokens[: len(start)] != start:
            raise ValueError("token budget or answer boundary drift")
        result.update(
            {
                f"tokens_{name}": tokens,
                f"total_tokens_{name}": len(tokens),
                "answer_start" + ("_uncond" if name == "uncond" else ""): len(start),
            }
        )
        tails.append(tokens[len(start) :])
    if tails[0] != tails[1]:
        raise ValueError("answer token slice drift")
    return dict(result, answer_token_count=len(tails[0]))


def inventory(root: Path, candidates: list[Json]) -> Json:
    """Scan every retained roster for the exact 33 authorities, with no vault access."""
    progress("exposure_index_before")
    index: dict[str, set[str]] = {}
    heartbeat = time.monotonic()
    for row in candidates:
        for field in ("context", "answer"):
            for shingle in shingles(row[field]):
                index.setdefault(shingle, set()).add(row["item_id"])
        if time.monotonic() - heartbeat >= 60:
            progress("exposure_index_heartbeat")
            heartbeat = time.monotonic()
    paths, authorities = [], set()
    for directory in sorted((root / "results/raw").glob("experiment_*")):
        parts = directory.name.split("_")
        if len(parts) > 2 and parts[1].isdigit() and int(parts[1]) in PRIOR:
            retained = sorted(directory.rglob("public_roster.json"))
            paths.extend(retained)
            if retained:
                authorities.add(int(parts[1]))
    if set(PRIOR) != authorities:
        raise ValueError("missing prior roster authorities")
    hits: set[str] = set()

    def visit(value: Any) -> None:
        if isinstance(value, dict):
            for key, child in value.items():
                if not key.startswith("tokens_"):
                    visit(child)
        elif isinstance(value, list):
            if value and not isinstance(value[0], (int, float)):
                for child in value:
                    visit(child)
        elif isinstance(value, str):
            for shingle in shingles(value):
                hits.update(index.get(shingle, ()))

    refs = []
    for path in paths:
        ref = reference(path)
        visit(read_reference(ref))
        refs.append(ref)
        progress(f"exposure_roster_{len(refs)}_of_{len(paths)}")
    return dict(
        files=refs,
        files_checked=len(refs),
        required_authorities=list(PRIOR),
        overlap_response_ids=sorted(hits),
        shingle_words=12,
        scope="All retained V823 through V850 public rosters. Pretraining and unrecorded exposure remain unknown.",
    )


def group(rows: list[Json]) -> list[Json]:
    """Keep the closest faithful and hallucinated response pair for each source."""
    groups: dict[str, list[Json]] = {}
    for row in rows:
        groups.setdefault(row["context_sha256"], []).append(row)
    candidates = []
    for key, variants in sorted(groups.items()):
        if (
            len({r["source_id"] for r in variants}) != 1
            or len({r["source_split"] for r in variants}) != 1
        ):
            continue
        classes = [[r for r in variants if r["_label"] == label] for label in (0, 1)]
        pair: tuple[Json, ...]
        if all(classes):
            pair = min(
                ((a, b) for a in classes[0] for b in classes[1]),
                key=lambda p: (
                    abs(p[0]["answer_token_count"] - p[1]["answer_token_count"]),
                    p[0]["source_row_id"],
                    p[1]["source_row_id"],
                ),
            )
        else:
            pair = (min(variants, key=lambda r: (r["answer_token_count"], r["source_row_id"])),)
        candidates.append(
            dict(
                context_sha256=key,
                source_id=pair[0]["source_id"],
                source_split=pair[0]["source_split"],
                _pool_severity_tags=sorted({tag for r in variants for tag in r["_severity_tags"]}),
                _variants=list(pair),
            )
        )
    return candidates


def admission(
    root: Path, sources: dict[str, Path], model_path: Path, factory: Any = None
) -> tuple[list[Json], Json, Json]:
    """Authenticate bytes before parsing and use the frozen vocabulary once."""
    progress("authentication_before")
    refs, model_ref = {k: reference(p) for k, p in sources.items()}, reference(model_path)
    if (
        set(refs) != set(SOURCE_SHA256)
        or any(refs[k]["sha256"] != SOURCE_SHA256[k] for k in refs)
        or model_ref["sha256"] != MODEL_SHA256
    ):
        raise InputAuthenticationError("source/tokenizer authentication failed")
    progress("authentication_after_jsonl_load_before")
    source_rows = [json.loads(line) for line in sources["source_info"].read_text().splitlines()]
    response_rows = [json.loads(line) for line in sources["response"].read_text().splitlines()]
    candidates = project(source_rows, response_rows)
    progress("jsonl_load_after_tokenizer_before")
    model = load_tokenizer(model_path, factory)
    progress("tokenizer_after_tokenization_before")
    measured = []
    excluded = dict(tokens=0, shingle_overlap=0)
    heartbeat = time.monotonic()
    try:
        for i, row in enumerate(candidates):
            try:
                measured.append(dict(row, **measure(model, row)))
            except ValueError:
                excluded["tokens"] += 1
            if (i + 1) % 500 == 0 or time.monotonic() - heartbeat >= 60:
                progress(f"tokenization_{i + 1}_of_{len(candidates)}")
                heartbeat = time.monotonic()
    finally:
        model.close()
    progress("tokenization_after_exposure_before")
    inv = inventory(root, measured)
    blocked = set(inv["overlap_response_ids"])
    clean = group([r for r in measured if r["item_id"] not in blocked])
    excluded["shingle_overlap"] = sum(r["item_id"] in blocked for r in measured)
    inv.update(source_references=refs, model_reference=model_ref)
    progress(f"exposure_after_unique_eligible_{len(clean)}")
    return clean, inv, excluded


def rank(row: Json) -> str:
    """Use this milestone seed and source text hash for stable ranks."""
    return hashlib.sha256(f"{SEED}:rank:{row['context_sha256']}".encode()).hexdigest()


def assign(pool: list[Json], capacities: dict[int, int], all_required: bool = False) -> list[Json]:
    """Use forced classes before flexible sources so a valid balance stays feasible."""
    result = []
    left = capacities.copy()
    ordered = sorted(pool, key=lambda r: (len(r["_variants"]), rank(r)))
    for row in ordered:
        options = [r for r in row["_variants"] if left[r["_label"]] > 0]
        if not options:
            if all_required:
                raise ValueError("official class capacity exceeded")
            continue
        choice = min(options, key=lambda r: (-left[r["_label"]], r["_label"]))
        left[choice["_label"]] -= 1
        result.append(choice)
    if not all_required and any(left.values()):
        raise ValueError("insufficient class pool")
    return result


def partition(candidates: list[Json]) -> list[Json]:
    """Admit every official source, then use disjoint train sources for all roles."""
    progress("partition_before")
    official = [r for r in candidates if r["source_split"] == "test"]
    if (
        not 5 <= len(official) <= 25
        or len({r["context_sha256"] for r in candidates}) != len(candidates)
        or len({r["source_id"] for r in candidates}) != len(candidates)
        or any(r["source_split"] not in ("test", "train") for r in candidates)
    ):
        raise ValueError("official holdout or source independence drift")
    official_rows = assign(official, {0: 90, 1: 90}, all_required=True)
    counts = Counter(r["_label"] for r in official_rows)
    train = assign(
        [r for r in candidates if r["source_split"] == "train"],
        {label: 300 - counts[label] for label in (0, 1)},
    )
    roles: dict[str, list[Json]] = {role: [] for role in ROLES}
    roles["TEST180"] = official_rows
    for label in (0, 1):
        pool = sorted([r for r in train if r["_label"] == label], key=rank)
        need = 90 - counts[label]
        roles["TEST180"].extend(pool[:need])
        roles["TRAIN240"].extend(pool[need : need + 120])
        roles["CAL180"].extend(pool[need + 120 : need + 210])
    selected = [
        dict(r, static_role=role) for role, rows in roles.items() for r in sorted(rows, key=rank)
    ]
    progress("partition_after")
    return [dict(r, selection_order=i, shard="abc"[i // 200]) for i, r in enumerate(selected)]


def public_rows(selected: list[Json]) -> list[Json]:
    """Publish train and calibration annotations. Keep TEST annotations private."""
    return [
        dict(
            {k: r[k] for k in sorted(PUBLIC_FIELDS)},
            **(
                dict(
                    label=r["_label"],
                    hallucination_spans=r["_spans"],
                    severity_tags=r["_severity_tags"],
                )
                if r["static_role"] != "TEST180"
                else {}
            ),
        )
        for r in selected
    ]


def validate_public(rows: list[Json]) -> None:
    """Reject leaks, duplicate sources, role drift and changed answer token slices."""
    if (
        len(rows) != 600
        or len({r["source_id"] for r in rows}) != 600
        or len({r["context_sha256"] for r in rows}) != 600
    ):
        raise ValueError("public source independence drift")
    for i, row in enumerate(rows):
        role = "TRAIN240" if i < 240 else "CAL180" if i < 420 else "TEST180"
        fields = PUBLIC_FIELDS | (ANNOTATION_FIELDS if role != "TEST180" else set())
        if set(row) != fields:
            raise ValueError("public annotation leak or schema drift")
        if role != "TEST180" and (
            type(row["label"]) is not int
            or row["label"] not in (0, 1)
            or row["label"] != int(bool(row["hallucination_spans"]))
            or row["severity_tags"]
            != sorted({s["label_type"].split()[0] for s in row["hallucination_spans"]})
        ):
            raise ValueError("public annotation drift")
        if (
            row["selection_order"] != i
            or row["static_role"] != role
            or row["shard"] != "abc"[i // 200]
            or row["source_split"] not in ("test", "train")
            or (role != "TEST180" and row["source_split"] != "train")
            or row["context"] != f"Question:\n{row['question']}\n\nPassages:\n{row['passages']}"
            or row["lexical_retrieval_coverage"]
            != lexical_coverage(row["question"], row["passages"], row["answer"])
            or row["context_sha256"] != document_hash(row["context"])
            or row["item_id"] != "ragtruth:" + row["source_row_id"]
        ):
            raise ValueError("public role or source drift")
        a, b = row["answer_start"], row["answer_start_uncond"]
        if not (
            0 < a < len(row["tokens_cond"]) == row["total_tokens_cond"] <= 1024
            and 0 < b < len(row["tokens_uncond"]) == row["total_tokens_uncond"] <= 1024
            and row["tokens_cond"][a:] == row["tokens_uncond"][b:]
            and len(row["tokens_cond"]) - a == row["answer_token_count"]
        ):
            raise ValueError("public token drift")


def summarize(selected: list[Json], clean: list[Json], inv: Json, excluded: Json) -> Json:
    """Reduce counts and length covariates from selected source rows."""
    labels = [r["_label"] for r in selected]
    metrics = [
        {
            k: r[k]
            for k in (
                "item_id",
                "static_role",
                "source_split",
                "shard",
                "total_tokens_cond",
                "answer_token_count",
            )
        }
        for r in selected
    ]
    severity = Counter(
        "Faithful" if not r["_label"] else "+".join(r["_severity_tags"]) for r in selected
    )
    return dict(
        total_item_count=len(selected),
        unique_source_count=len({r["source_id"] for r in selected}),
        role_counts=dict(Counter(r["static_role"] for r in selected)),
        role_class_counts={
            role: {
                name: sum(r["static_role"] == role and r["_label"] == label for r in selected)
                for label, name in enumerate(("faith", "hallu"))
            }
            for role in ROLES
        },
        official_test_admitted_count=sum(r["source_split"] == "test" for r in selected),
        eligible_split_counts=dict(Counter(r["source_split"] for r in clean)),
        prior_exposure_overlap_count=sum(
            r["item_id"] in set(inv["overlap_response_ids"]) for r in selected
        ),
        prior_rosters_checked=inv["files_checked"],
        excluded_counts=excluded,
        max_token_length=max(r["total_tokens_cond"] for r in selected),
        gt512_fraction=sum(r["total_tokens_cond"] > 512 for r in selected) / len(selected),
        answer_len_auroc=auc(labels, [r["answer_token_count"] for r in selected]),
        ctx_len_auroc=auc(labels, [r["answer_start"] for r in selected]),
        severity_stratum_counts=dict(severity),
        severity_pool_summary=dict(
            eligible_unique_sources=len(clean),
            source_class_counts=dict(
                forced0=sum({v["_label"] for v in r["_variants"]} == {0} for r in clean),
                forced1=sum({v["_label"] for v in r["_variants"]} == {1} for r in clean),
                flex=sum(len(r["_variants"]) == 2 for r in clean),
            ),
            eligible_sources_by_severity={
                tag: sum(tag in r["_pool_severity_tags"] for r in clean)
                for tag in ("Evident", "Subtle")
            },
            selected_stratum_counts=dict(severity),
        ),
        lexical_retrieval_coverage_summary=dict(
            label_free=True,
            reference="https://arxiv.org/abs/2610.22615",
            interpretation="Lexical word recall proxies. No semantic coverage or detector efficacy claim.",
            scores={
                key: dict(
                    mean=sum(r["lexical_retrieval_coverage"][key] for r in selected)
                    / len(selected),
                    minimum=min(r["lexical_retrieval_coverage"][key] for r in selected),
                    maximum=max(r["lexical_retrieval_coverage"][key] for r in selected),
                )
                for key in ("question_word_recall", "answer_word_recall")
            },
        ),
        shard_boundaries=SHARDS,
        rows=metrics,
        per_unit_rows=metrics,
    )


def evaluator_rows(selected: list[Json]) -> list[Json]:
    """Keep exact binary labels, spans and severity tags inside TEST180 only."""
    return [
        dict(
            item_id=r["item_id"],
            static_role=r["static_role"],
            label=r["_label"],
            hallucination_spans=r["_spans"],
            severity_tags=r["_severity_tags"],
        )
        for r in selected
        if r["static_role"] == "TEST180"
    ]


def build(
    root: Path, raw: Path, sources: dict[str, Path], model_path: Path, factory: Any = None
) -> Json:
    """Seal public roles before exclusive creation of the unopened TEST vault."""
    clean, inv, excluded = admission(root, sources, model_path, factory)
    selected = partition(clean)
    meta = envelope(inv["model_reference"])
    rows = public_rows(selected)
    validate_public(rows)
    progress("public_seal_before")
    public = write_json(raw / "public_roster.json", stamp(dict(meta, rows=rows)))
    annotations = write_json(
        raw / "train_cal_annotations.json",
        stamp(
            dict(
                meta,
                rows=[
                    {k: r[k] for k in ("item_id", "static_role", *sorted(ANNOTATION_FIELDS))}
                    for r in rows
                    if r["static_role"] != "TEST180"
                ],
            )
        ),
    )
    shards = {
        k: write_json(raw / f"shard_{k}.json", stamp(dict(meta, rows=rows[a:b])))
        for k, (a, b) in SHARDS.items()
    }
    sealed_ns = time.monotonic_ns()
    seal = write_json(
        raw / "role_seal.json",
        stamp(
            dict(
                meta,
                public_roster_reference=public,
                train_cal_annotations_reference=annotations,
                shard_roster_references=shards,
                protocol=protocol(),
                roles_sealed_timestamp_ns=sealed_ns,
            )
        ),
    )
    progress("public_seal_after_vault_creation_before")
    materialized_ns = time.monotonic_ns()
    metadata = dict(public_roster_sha256=public["sha256"], role_seal_sha256=seal["sha256"])
    vault = write_vault(
        raw / "evaluator_vault.json", stamp(dict(meta, **metadata, rows=evaluator_rows(selected)))
    )
    inv_ref = write_json(raw / "exposure_inventory.json", stamp(dict(meta, **inv)))
    progress("vault_creation_after_evaluator_vault_unopened_true")
    return stamp(
        dict(
            meta,
            **summarize(selected, clean, inv, excluded),
            root=str(root.resolve()),
            public_roster_reference=public,
            train_cal_annotations_reference=annotations,
            role_seal_reference=seal,
            shard_roster_references=shards,
            evaluator_vault_reference=vault,
            inventory_reference=inv_ref,
            source_references=inv["source_references"],
            model_reference=inv["model_reference"],
            roles_sealed_timestamp_ns=sealed_ns,
            label_materialization_timestamp_ns=materialized_ns,
            vault_metadata=metadata,
            roles_sealed_before_label_access=True,
            evaluator_vault_unopened=True,
            source_annotations_accessed_for_stratification=True,
            roles_sealed_before_label_access_scope="Evaluator creation only. Sampler reads source annotations for validity and balance.",
        )
    )


def verify_work(work: Json, factory: Any = None) -> bool:
    """Rebuild source-derived evidence and expected vault bytes without vault reads."""
    progress("cold_replay_before")
    if stamp(work) != work:
        raise ValueError("work checksum drift")
    meta = envelope(work["model_reference"])
    public = read_reference(work["public_roster_reference"])
    rows = public["rows"]
    validate_public(rows)
    seal = read_reference(work["role_seal_reference"])
    if (
        any(work[k] != v for k, v in meta.items())
        or public != stamp(dict(meta, rows=rows))
        or seal
        != stamp(
            dict(
                meta,
                public_roster_reference=work["public_roster_reference"],
                train_cal_annotations_reference=work["train_cal_annotations_reference"],
                shard_roster_references=work["shard_roster_references"],
                protocol=protocol(),
                roles_sealed_timestamp_ns=work["roles_sealed_timestamp_ns"],
            )
        )
        or not work["roles_sealed_before_label_access"]
        or not work["evaluator_vault_unopened"]
        or not work["roles_sealed_timestamp_ns"] < work["label_materialization_timestamp_ns"]
    ):
        raise ValueError("public seal or tokenizer provenance drift")
    if read_reference(work["train_cal_annotations_reference"]) != stamp(
        dict(
            meta,
            rows=[
                {k: r[k] for k in ("item_id", "static_role", *sorted(ANNOTATION_FIELDS))}
                for r in rows
                if r["static_role"] != "TEST180"
            ],
        )
    ):
        raise ValueError("train calibration annotation drift")
    for key, (a, b) in SHARDS.items():
        if read_reference(work["shard_roster_references"][key]) != stamp(
            dict(meta, rows=rows[a:b])
        ):
            raise ValueError("shard roster drift")
    clean, inv, excluded = admission(
        Path(work["root"]),
        {k: Path(v["path"]) for k, v in work["source_references"].items()},
        Path(work["model_reference"]["path"]),
        factory,
    )
    selected = partition(clean)
    if (
        rows != public_rows(selected)
        or read_reference(work["inventory_reference"]) != stamp(dict(meta, **inv))
        or any(work[k] != v for k, v in summarize(selected, clean, inv, excluded).items())
    ):
        raise ValueError("replayed reduction drift")
    metadata = dict(
        public_roster_sha256=work["public_roster_reference"]["sha256"],
        role_seal_sha256=work["role_seal_reference"]["sha256"],
    )
    blob = vault_blob(stamp(dict(meta, **metadata, rows=evaluator_rows(selected))))
    ref = work["evaluator_vault_reference"]
    stat = Path(ref["path"]).stat()
    if (
        metadata != work["vault_metadata"]
        or ref["sha256"] != "sha256:" + hashlib.sha256(blob).hexdigest()
        or stat.st_size != len(blob)
        or stat.st_mode & 0o222
    ):
        raise ValueError("private evaluator vault drift")
    progress("cold_replay_after_identical_roster_and_expected_vault_digest_vault_unopened_true")
    return True
