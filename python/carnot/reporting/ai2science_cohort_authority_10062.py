"""Seal official ARC-Challenge roles without model inference.

The sampler reads source answers to build balanced roles.
The TEST evaluator remains unopened after exclusive creation.
"""

from __future__ import annotations

from collections import Counter
from datetime import datetime, UTC
import hashlib
from pathlib import Path
import time
from typing import Any, cast

from carnot.reporting.acl_cohort_authority_9966 import target_model
from carnot.reporting.codeagent_cohort_authority_10034 import PRIOR as CODE_PRIOR
from carnot.reporting.fever_gold_cohort_authority_9830 import vault_blob, write_vault
from carnot.reporting.halueval_general_cohort_9763 import (
    MODEL_SHA256,
    hash_value,
    load_tokenizer,
    read_reference,
    reference,
    shingles,
    write_json,
)
from carnot.reporting.nlifever_cohort_authority_9927 import auc
from carnot.reporting.summ_cohort_authority_9888 import document_hash
from carnot.reporting.truthfulqa_cohort_authority_10020 import measure

Json = dict[str, Any]
SEED, GATE_POLICY = 10062, "current_milestone_only_v1"
CACHE = (
    Path.home()
    / ".cache/huggingface/hub/datasets--allenai--ai2_arc/snapshots/210d026faf9955653af8916fad021475a3f00453/ARC-Challenge"
)
SOURCES = {
    split: CACHE / f"{split}-00000-of-00001.parquet" for split in ("test", "validation", "train")
}
SOURCE_SHA256 = dict(
    test="sha256:62f03257e737aed263f55c6abf87c7bb0028a44a6bdd2a26eb1279eb42c1d1e9",
    validation="sha256:395a5c88d1580d69855fbaee9450270578df1ad5af6259771cd0a42c20e99f05",
    train="sha256:e488c1587ffdcfc8443f916c53488a95cd471c5790e0746c6bfe4cecf20962cb",
)
PRIOR = (*CODE_PRIOR, 10034)
BOUNDS = dict(test=(1000, 1172), validation=(250, 299), train=(1000, 1119))
ROLE_SOURCES = dict(TRAIN360=("train", 360), CAL240=("validation", 240), TEST300=("test", 300))
ROLES = {k: v[1] for k, v in ROLE_SOURCES.items()}
SHARDS = dict(a=[0, 450], b=[450, 900])
PUBLIC_FIELDS = {
    "item_id",
    "source_row_id",
    "source_split",
    "question_sha256",
    "question",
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
    """Source bytes differ from the approved input contract."""


def progress(phase: str) -> None:
    """Flush timestamped progress at phase boundaries."""
    print(f"[exp10062] phase={phase} timestamp={datetime.now(UTC).isoformat()}", flush=True)


def identity() -> Json:
    """Bind evidence to the exact task and seed."""
    return dict(
        experiment_id=10062,
        task_id="exp10062-ai2science-cohort-authority",
        milestone="2026.12.848",
        random_seed=SEED,
        gate_policy=GATE_POLICY,
    )


def stamp(value: Json) -> Json:
    """Hash semantic fields without the checksum itself."""
    return dict(
        value,
        reproducibility_checksum=hash_value(
            {k: v for k, v in value.items() if k != "reproducibility_checksum"}
        ),
    )


def envelope(ref: Json) -> Json:
    """Separate vocabulary access from inference."""
    return dict(
        **identity(),
        target_model=target_model(ref),
        MODEL_SPECS=[],
        inference_substrate="authenticated_gguf_vocabulary_only",
        inference_substrate_class="no_model_load",
        verifier_is_oracle=False,
    )


def protocol() -> Json:
    """Freeze split rules before evaluator creation."""
    return dict(
        dataset="allenai/ai2_arc/ARC-Challenge",
        seed=SEED,
        token_budget=512,
        padding_budgets=[512],
        templates=dict(
            conditional="Question:\n{q}\n\nAnswer:\n{a}",
            unconditional="Answer:\n{a}",
            add_bos=False,
            special=False,
        ),
        pairing="min(abs(wrong_answer_tokens-correct_answer_tokens), answer_text, choice_label)",
        selection="SHA256(10062:rank:<normalized_question_hash>); first half correct, second half wrong; unique questions",
        duplicate_priority=["test", "validation", "train"],
        eligible_bounds={k: list(v) for k, v in BOUNDS.items()},
        roles=ROLES,
        shards=SHARDS,
        expert_science_mcqa_k=2,
        annotation_boundary="Sampler reads source keys; public seal precedes TEST evaluator creation",
        scientific_efficacy_measured=False,
    )


def project(rows: list[Json], split: str) -> list[Json]:
    """Require a valid correct answer and distinct wrong choices."""
    clean = []
    for row in rows:
        choices = row.get("choices")
        if (
            not isinstance(row.get("question"), str)
            or not row["question"].strip()
            or not isinstance(choices, dict)
        ):
            continue
        labels, texts = choices.get("label"), choices.get("text")
        if (
            not isinstance(labels, list)
            or not isinstance(texts, list)
            or len(labels) != len(texts)
            or len(labels) < 2
            or any(not isinstance(x, str) or not x.strip() for x in labels + texts)
            or len(set(labels)) != len(labels)
            or row.get("answerKey") not in labels
        ):
            continue
        faithful = texts[labels.index(row["answerKey"])]
        wrong = [
            (label, text)
            for label, text in zip(labels, texts, strict=True)
            if label != row["answerKey"] and text != faithful
        ]
        if not wrong:
            continue
        qid = document_hash(row["question"])
        clean.append(
            dict(
                item_id=f"ai2_arc/ARC-Challenge:{qid}",
                source_row_id=str(row["id"]),
                source_split=split,
                question_sha256=qid,
                question=row["question"],
                _faithful=faithful,
                _wrong=wrong,
                _answer_key=row["answerKey"],
            )
        )
    return clean


def pair(model: Any, row: Json) -> Json:
    """Select the closest wrong answer by vocabulary token count."""
    faithful = dict(answer=row["_faithful"], **measure(model, row["question"], row["_faithful"]))
    wrong = []
    for label, text in row["_wrong"]:
        measured = measure(model, row["question"], text)
        wrong.append(
            (
                abs(measured["answer_token_count"] - faithful["answer_token_count"]),
                text,
                label,
                measured,
            )
        )
    _, text, _, measured = min(wrong, key=lambda v: v[:3])
    return dict(row, _variants=[faithful, dict(answer=text, **measured)])


def inventory(root: Path, candidates: list[Json]) -> Json:
    """Bound the shingle index to candidate prose."""
    progress("exposure candidate indexing before")
    index: dict[str, set[str]] = {}
    heartbeat = time.monotonic()
    for row in candidates:
        for value in [row["question"], row["_faithful"], *[v for _, v in row["_wrong"]]]:
            for shingle in shingles(value):
                index.setdefault(shingle, set()).add(row["question_sha256"])
        if time.monotonic() - heartbeat >= 60:
            progress("exposure candidate indexing heartbeat")
            heartbeat = time.monotonic()
    paths, authorities = [], set()
    for directory in sorted((root / "results/raw").glob("experiment_*")):
        parts = directory.name.split("_")
        if len(parts) > 2 and parts[1].isdigit() and 9738 <= int(parts[1]) <= 10034:
            retained = sorted(directory.rglob("public_roster.json"))
            paths.extend(retained)
            if retained:
                authorities.add(int(parts[1]))
    if not set(PRIOR) <= authorities or len(paths) < 51:
        raise ValueError("missing prior roster authorities or retained files")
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
        progress(f"exposure roster={len(refs)}/{len(paths)} overlapping_questions={len(hits)}")
    return dict(
        files=refs,
        files_checked=len(refs),
        required_authorities=list(PRIOR),
        overlap_question_ids=sorted(hits),
        shingle_words=12,
        scope="All retained V823-V846 public rosters; pretraining and unrecorded exposure unknown",
    )


def admission(
    root: Path, sources: dict[str, Path], model_path: Path, factory: Any = None
) -> tuple[list[Json], Json, Json]:
    """Authenticate sources before parsing and vocabulary use."""
    import pyarrow.parquet as pq

    progress("authentication before")
    refs, model_ref = {k: reference(p) for k, p in sources.items()}, reference(model_path)
    if (
        set(refs) != set(SOURCE_SHA256)
        or any(refs[k]["sha256"] != SOURCE_SHA256[k] for k in refs)
        or model_ref["sha256"] != MODEL_SHA256
    ):
        raise InputAuthenticationError("source/tokenizer authentication failed")
    progress("authentication after parquet_load before")
    candidates, seen = [], set()
    excluded = dict(duplicate_question=0, tokens=0, shingle_overlap=0)
    reader: Any = pq.read_table
    for split in ("test", "validation", "train"):
        for row in project(cast(list[Json], reader(sources[split]).to_pylist()), split):
            if row["question_sha256"] in seen:
                excluded["duplicate_question"] += 1
            else:
                seen.add(row["question_sha256"])
                candidates.append(row)
        progress(f"parquet loaded split={split} unique_candidates={len(candidates)}")
    inv = inventory(root, candidates)
    blocked = set(inv["overlap_question_ids"])
    progress("tokenizer vocab_only load before")
    model = load_tokenizer(model_path, factory)
    progress("tokenizer vocab_only load after tokenization before")
    clean = []
    heartbeat = time.monotonic()
    try:
        for i, row in enumerate(candidates):
            if row["question_sha256"] in blocked:
                excluded["shingle_overlap"] += 1
            else:
                try:
                    clean.append(pair(model, row))
                except ValueError:
                    excluded["tokens"] += 1
            if (i + 1) % 100 == 0 or time.monotonic() - heartbeat >= 60:
                progress(f"tokenization checked={i + 1}/{len(candidates)} eligible={len(clean)}")
                heartbeat = time.monotonic()
    finally:
        model.close()
    inv.update(source_references=refs, model_reference=model_ref)
    progress(f"tokenization after eligible={len(clean)} exclusions={excluded}")
    return clean, inv, excluded


def rank(row: Json) -> str:
    """Use a fresh seed domain for question ranks."""
    return hashlib.sha256(f"10062:rank:{row['question_sha256']}".encode()).hexdigest()


def partition(candidates: list[Json]) -> list[Json]:
    """Select balanced unique questions from each official split."""
    progress("partition before")
    if len({r["question_sha256"] for r in candidates}) != len(candidates) or any(
        r["source_split"] not in BOUNDS for r in candidates
    ):
        raise ValueError("question independence or source drift")
    selected: list[Json] = []
    for role, (split, count) in ROLE_SOURCES.items():
        pool = sorted((r for r in candidates if r["source_split"] == split), key=rank)
        lower, upper = BOUNDS[split]
        if not lower <= len(pool) <= upper:
            raise ValueError(f"official {split} eligibility range drift")
        selected.extend(
            dict(
                r,
                **r["_variants"][int(i >= count // 2)],
                _label=int(i >= count // 2),
                static_role=role,
            )
            for i, r in enumerate(pool[:count])
        )
    progress("partition after")
    return [dict(r, selection_order=i, shard="ab"[i // 450]) for i, r in enumerate(selected)]


def public_rows(selected: list[Json]) -> list[Json]:
    """Keep labels and alternative answers behind the sampler boundary."""
    return [{k: r[k] for k in sorted(PUBLIC_FIELDS)} for r in selected]


def validate_public(rows: list[Json]) -> None:
    """Reject public leaks, role drift, and invalid token slices."""
    if len(rows) != 900 or len({r["question_sha256"] for r in rows}) != 900:
        raise ValueError("public question independence drift")
    for i, row in enumerate(rows):
        if set(row) != PUBLIC_FIELDS:
            raise ValueError("public annotation leak or schema drift")
        role = "TRAIN360" if i < 360 else "CAL240" if i < 600 else "TEST300"
        if (
            row["selection_order"] != i
            or row["static_role"] != role
            or row["source_split"] != ROLE_SOURCES[role][0]
            or row["shard"] != "ab"[i // 450]
            or row["question_sha256"] != document_hash(row["question"])
            or row["item_id"] != f"ai2_arc/ARC-Challenge:{row['question_sha256']}"
        ):
            raise ValueError("public role or question identity drift")
        a, b = row["answer_start"], row["answer_start_uncond"]
        if not (
            0 < a < len(row["tokens_cond"]) == row["total_tokens_cond"] <= 512
            and 0 < b < len(row["tokens_uncond"]) == row["total_tokens_uncond"] <= 512
            and row["tokens_cond"][a:] == row["tokens_uncond"][b:]
            and len(row["tokens_cond"]) - a == row["answer_token_count"]
        ):
            raise ValueError("public token drift")


def summarize(selected: list[Json], clean: list[Json], inv: Json, excluded: Json) -> Json:
    """Reduce measured cohort properties from selected units."""
    labels = [r["_label"] for r in selected]
    metrics = [
        dict(
            unit_id=r["item_id"],
            static_role=r["static_role"],
            source_split=r["source_split"],
            shard=r["shard"],
            total_tokens_cond=r["total_tokens_cond"],
            total_tokens_uncond=r["total_tokens_uncond"],
            answer_token_count=r["answer_token_count"],
        )
        for r in selected
    ]
    return dict(
        item_count=len(selected),
        L_pad=512,
        unique_question_count=len({r["question_sha256"] for r in selected}),
        shard_boundaries=SHARDS,
        split_counts=dict(Counter(r["static_role"] for r in selected)),
        eligible_split_counts=dict(Counter(r["source_split"] for r in clean)),
        split_class_counts={
            role: dict(
                faith=sum(r["_label"] == 0 and r["static_role"] == role for r in selected),
                hallu=sum(r["_label"] == 1 and r["static_role"] == role for r in selected),
            )
            for role in ROLES
        },
        official_split_purity_summary={
            role: dict(
                official_split=split,
                item_count=count,
                official_item_count=sum(
                    r["static_role"] == role and r["source_split"] == split for r in selected
                ),
                purity=sum(
                    r["static_role"] == role and r["source_split"] == split for r in selected
                )
                / count,
            )
            for role, (split, count) in ROLE_SOURCES.items()
        },
        excluded_counts=excluded,
        prior_exposure_overlap_count=len(
            {r["question_sha256"] for r in selected} & set(inv["overlap_question_ids"])
        ),
        prior_rosters_checked=inv["files_checked"],
        max_token_length=max(r[f"total_tokens_{k}"] for r in selected for k in ("cond", "uncond")),
        answer_len_auroc=auc(labels, [r["answer_token_count"] for r in selected]),
        question_len_auroc=auc(labels, [len(r["question"]) for r in selected]),
        evaluator_item_count=sum(r["static_role"] == "TEST300" for r in selected),
        rows=metrics,
        per_unit_rows=metrics,
    )


def evaluator_rows(selected: list[Json]) -> list[Json]:
    """Keep TEST answers only in the sealed evaluator."""
    return [
        dict(
            item_id=r["item_id"],
            static_role=r["static_role"],
            label=r["_label"],
            answer_key=r["_answer_key"],
            correct_answer=r["_faithful"],
        )
        for r in selected
        if r["static_role"] == "TEST300"
    ]


def build(
    root: Path, raw: Path, sources: dict[str, Path], model_path: Path, factory: Any = None
) -> Json:
    """Commit public roles and shard boundaries before exclusively creating the vault."""
    clean, inv, excluded = admission(root, sources, model_path, factory)
    meta = envelope(inv["model_reference"])
    selected = partition(clean)
    rows = public_rows(selected)
    validate_public(rows)
    progress("stratified_split_sealing before")
    public = write_json(raw / "public_roster.json", stamp(dict(meta, rows=rows)))
    shards = {
        k: write_json(
            raw / f"shard_{k}.json", stamp(dict(meta, rows=rows[i * 450 : (i + 1) * 450]))
        )
        for i, k in enumerate("ab")
    }
    sealed_ns = time.monotonic_ns()
    seal = write_json(
        raw / "role_seal.json",
        stamp(
            dict(
                meta,
                public_roster_reference=public,
                shard_roster_references=shards,
                protocol=protocol(),
                roles_sealed_timestamp_ns=sealed_ns,
            )
        ),
    )
    progress("stratified_split_sealing after vault_sealing before")
    materialized_ns = time.monotonic_ns()
    metadata = dict(public_roster_sha256=public["sha256"], role_seal_sha256=seal["sha256"])
    vault = write_vault(
        raw / "evaluator_vault.json", stamp(dict(meta, **metadata, rows=evaluator_rows(selected)))
    )
    inv_ref = write_json(raw / "exposure_inventory.json", stamp(dict(meta, **inv)))
    progress("vault_sealing after evaluator_vault_unopened=true")
    return stamp(
        dict(
            meta,
            **summarize(selected, clean, inv, excluded),
            root=str(root.resolve()),
            public_roster_reference=public,
            role_seal_reference=seal,
            shard_roster_references=shards,
            evaluator_vault_reference=vault,
            inventory_reference=inv_ref,
            source_references=inv["source_references"],
            model_reference=inv["model_reference"],
            roles_sealed_timestamp_ns=sealed_ns,
            label_materialization_timestamp_ns=materialized_ns,
            roles_sealed_before_label_access=True,
            evaluator_vault_unopened=True,
            vault_metadata=metadata,
            source_annotations_accessed_for_stratification=True,
            roles_sealed_before_label_access_scope="Evaluator creation only. The sampler reads source answers for eligibility and class balance.",
        )
    )


def verify_work(work: Json, factory: Any = None) -> bool:
    """Rebuild source-derived evidence and authenticate opaque vault bytes without decoding."""
    progress("cold_replay before")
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
    for i, key in enumerate("ab"):
        if read_reference(work["shard_roster_references"][key]) != stamp(
            dict(meta, rows=rows[i * 450 : (i + 1) * 450])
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
        or stamp(dict(meta, **inv)) != read_reference(work["inventory_reference"])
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
        or reference(Path(ref["path"])) != ref
    ):
        raise ValueError("private evaluator vault drift")
    progress("cold_replay after identical_roster_and_vault_digest=true vault_unopened=true")
    return True
