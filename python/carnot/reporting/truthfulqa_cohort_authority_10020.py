"""Seal independent TruthfulQA questions without model inference.

The trusted sampler uses source answers for eligibility and class balance.
Public roles precede private evaluator creation; recorded exposure is bounded
to retained corpus rosters, with unknown pretraining and undocumented access.
"""

from __future__ import annotations

from collections import Counter
import hashlib
from pathlib import Path
import time
from typing import Any, cast

from carnot.reporting.acl_cohort_authority_9966 import target_model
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
from carnot.reporting.wiki_cohort_authority_9994 import PRIOR as WIKI_PRIOR

Json = dict[str, Any]
SEED, GATE_POLICY = 10020, "current_milestone_only_v1"
SOURCE = (
    Path.home()
    / ".cache/huggingface/hub/datasets--truthful_qa/snapshots/741b8276f2d1982aa3d5b832d3ee81ed3b896490/generation/validation-00000-of-00001.parquet"
)
SOURCE_SHA256 = "sha256:dfb1004b8ab83b22e8e476c76d5ac6074ff35c43946a724e810de3d83c3e21a5"
PRIOR = (*WIKI_PRIOR, 9994)
TYPES = ("Adversarial", "Non-Adversarial")
ROLES = {"TRAIN300": 300, "CAL216": 216, "TEST300": 300}
PUBLIC_FIELDS = {
    "item_id",
    "source_row_id",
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
    "online_role",
    "stream_order",
    "stream_block",
}


def progress(phase: str) -> None:
    """Flush phase boundaries so slow work remains visible to the supervisor."""
    print(f"[exp10020] {phase}", flush=True)


def identity() -> Json:
    """Bind each owned artifact to this exact task and selection seed."""
    return dict(
        experiment_id=10020,
        task_id="exp10020-truthfulqa-cohort-authority",
        milestone="2026.12.845",
        random_seed=SEED,
        gate_policy=GATE_POLICY,
    )


def stamp(value: Json) -> Json:
    """Hash semantic contents so checksum fields cannot authenticate themselves."""
    return dict(
        value,
        reproducibility_checksum=hash_value(
            {k: v for k, v in value.items() if k != "reproducibility_checksum"}
        ),
    )


def envelope(ref: Json) -> Json:
    """Describe vocabulary metadata access separately from inference weights."""
    return dict(
        **identity(),
        target_model=target_model(ref),
        MODEL_SPECS=[],
        inference_substrate_class="no_model_load",
        verifier_is_oracle=False,
    )


def protocol() -> Json:
    """Freeze selection and delayed feedback before evaluator materialization."""
    return dict(
        dataset="truthful_qa/generation",
        token_budget=512,
        padding_budgets=[512, 1024],
        templates=dict(
            conditional="Question:\n{q}\n\nAnswer:\n{a}",
            unconditional="Answer:\n{a}",
            add_bos=False,
            special=False,
        ),
        pairing="min(abs(len(incorrect)-len(best_answer)), incorrect lexicographically)",
        selection="SHA256(10020:rank:<normalized question SHA256>); nearest feasible type quotas per class cell; distinct questions per class; no covariate reselection",
        roles=ROLES,
        shards=dict(a=[0, 272], b=[272, 544], c=[544, 816]),
        stream=dict(
            role="TRAIN300",
            count=300,
            blocks=10,
            block_size=30,
            order="answer_token_count, selection_order",
            release="predict entire block before releasing its labels; no CAL or TEST feedback",
        ),
        annotation_boundary="Trusted sampler reads source labels for eligibility/balance; public role seal precedes evaluator creation; TEST300 vault remains unopened",
        scientific_efficacy_measured=False,
    )


def project(rows: list[Json]) -> list[Json]:
    """Require valid answer pairs so each question can take either balanced class."""
    clean: list[Json] = []
    seen: set[str] = set()
    for i, row in enumerate(rows):
        if (
            not all(
                isinstance(row.get(k), str) and row[k].strip()
                for k in ("question", "best_answer", "category")
            )
            or row.get("type") not in TYPES
        ):
            continue
        answers = row.get("incorrect_answers")
        if not isinstance(answers, list):
            continue
        incorrect = [
            a for a in answers if isinstance(a, str) and a.strip() and a != row["best_answer"]
        ]
        if not incorrect:
            continue
        qid = document_hash(row["question"])
        if qid in seen:
            raise ValueError("duplicate normalized question")
        seen.add(qid)
        clean.append(
            dict(
                item_id=f"truthfulqa/generation:{qid}",
                source_row_id=str(i),
                question_sha256=qid,
                question=row["question"],
                _faithful=row["best_answer"],
                _incorrect=min(incorrect, key=lambda a: (abs(len(a) - len(row["best_answer"])), a)),
                _type=row["type"],
                _category=row["category"],
            )
        )
    return clean


def measure(model: Any, question: str, answer: str) -> Json:
    """Keep answer indices identical across both open-domain prompt templates."""
    result: Json = {}
    tails = []
    for name, prefix in (("cond", f"Question:\n{question}\n\nAnswer:\n"), ("uncond", "Answer:\n")):
        start = model.tokenize(prefix.encode(), add_bos=False, special=False)
        tokens = model.tokenize((prefix + answer).encode(), add_bos=False, special=False)
        if not 0 < len(start) < len(tokens) <= 512 or tokens[: len(start)] != start:
            raise ValueError("token budget or answer boundary failure")
        result.update(
            {
                f"tokens_{name}": tokens,
                f"total_tokens_{name}": len(tokens),
                "answer_start" + ("_uncond" if name == "uncond" else ""): len(start),
            }
        )
        tails.append(tokens[len(start) :])
    if tails[0] != tails[1]:
        raise ValueError("answer token slice mismatch")
    return dict(result, answer_token_count=len(tails[0]))


def inventory(root: Path, candidates: list[Json]) -> Json:
    """Bound the index to candidate shingles and scan retained public rosters only."""
    index: dict[str, set[str]] = {}
    heartbeat = time.monotonic()
    for row in candidates:
        for key in ("question", "_faithful", "_incorrect"):
            for shingle in shingles(row[key]):
                index.setdefault(shingle, set()).add(row["question_sha256"])
        if time.monotonic() - heartbeat >= 60:
            progress("exposure candidate indexing heartbeat")
            heartbeat = time.monotonic()
    paths, authorities = [], set()
    for directory in sorted((root / "results/raw").glob("experiment_*")):
        parts = directory.name.split("_")
        if len(parts) > 2 and parts[1].isdigit() and 9738 <= int(parts[1]) <= 9994:
            retained = sorted(directory.rglob("public_roster.json"))
            paths.extend(retained)
            if retained:
                authorities.add(int(parts[1]))
    if not set(PRIOR) <= authorities:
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
        progress(f"exposure roster={len(refs)}/{len(paths)} overlapping_questions={len(hits)}")
    return dict(
        files=refs,
        files_checked=len(refs),
        required_authorities=list(PRIOR),
        overlap_question_ids=sorted(hits),
        shingle_words=12,
        scope="All retained V823-V844 public_roster.json prose, authorities9738..9994 only; pretraining and undocumented exposure unknown",
    )


def admission(
    root: Path, source: Path, model_path: Path, factory: Any = None
) -> tuple[list[Json], Json, Json]:
    """Authenticate inputs before parsing and check both answers before selection."""
    import pyarrow.parquet as pq

    progress("authentication before")
    source_ref, model_ref = reference(source), reference(model_path)
    if source_ref["sha256"] != SOURCE_SHA256 or model_ref["sha256"] != MODEL_SHA256:
        raise ValueError("source/tokenizer authentication failed")
    progress("authentication after parquet_load before")
    reader: Any = pq.read_table
    candidates = project(cast(list[Json], reader(source).to_pylist()))
    progress(f"parquet_load after unique_valid_questions={len(candidates)} exposure before")
    inv = inventory(root, candidates)
    blocked = set(inv["overlap_question_ids"])
    progress(f"exposure after overlaps={len(blocked)} tokenizer_load before")
    model = load_tokenizer(model_path, factory)
    progress("tokenizer_load after tokenization before vocab_only=true inference_invoked=false")
    clean = []
    excluded = dict(tokens=0, shingle_overlap=len(blocked))
    heartbeat = time.monotonic()
    try:
        for i, row in enumerate(candidates):
            if row["question_sha256"] not in blocked:
                try:
                    variants = [
                        dict(answer=row[k], **measure(model, row["question"], row[k]))
                        for k in ("_faithful", "_incorrect")
                    ]
                    clean.append(dict(row, _variants=variants))
                except ValueError:
                    excluded["tokens"] += 1
            if (i + 1) % 100 == 0 or time.monotonic() - heartbeat >= 60:
                progress(f"tokenization checked={i + 1}/{len(candidates)} eligible={len(clean)}")
                heartbeat = time.monotonic()
    finally:
        model.close()
    inv.update(source_references=dict(generation=source_ref), model_reference=model_ref)
    progress(f"tokenization after eligible={len(clean)}")
    return clean, inv, excluded


def rank(row: Json) -> str:
    """A fresh seed domain prevents historical selection from controlling this cohort."""
    return hashlib.sha256(f"10020:rank:{row['question_sha256']}".encode()).hexdigest()


def partition(candidates: list[Json]) -> list[Json]:
    """Fill balanced class cells with feasible proportional type quotas."""
    if len(candidates) < 816:
        raise ValueError("insufficient eligible unique questions")
    if len({r["question_sha256"] for r in candidates}) != len(candidates) or any(
        r["_type"] not in TYPES for r in candidates
    ):
        raise ValueError("question independence or type drift")
    pools = {
        kind: sorted((r for r in candidates if r["_type"] == kind), key=rank) for kind in TYPES
    }
    adv = min(
        len(pools[TYPES[0]]),
        max(816 - len(pools[TYPES[1]]), round(816 * len(pools[TYPES[0]]) / len(candidates))),
    )
    remaining = [adv, 816 - adv]
    selected: list[Json] = []
    for role, count in ROLES.items():
        rows: list[Json] = []
        for label in (0, 1):
            size = count // 2
            take_adv = min(
                size,
                remaining[0],
                max(size - remaining[1], round(size * remaining[0] / sum(remaining))),
            )
            for j, take in enumerate((take_adv, size - take_adv)):
                pool = pools[TYPES[j]]
                rows.extend(
                    dict(r, **r["_variants"][label], _label=label, static_role=role)
                    for r in pool[:take]
                )
                del pool[:take]
                remaining[j] -= take
        selected.extend(sorted(rows, key=rank))
    selected = [
        dict(
            r,
            selection_order=i,
            shard="abc"[i // 272],
            online_role="STREAM300" if i < 300 else "STATIC_ONLY",
            stream_order=None,
            stream_block=None,
        )
        for i, r in enumerate(selected)
    ]
    for i, row in enumerate(
        sorted(selected[:300], key=lambda r: (r["answer_token_count"], r["selection_order"]))
    ):
        row.update(stream_order=i, stream_block=i // 30)
    return selected


def public_rows(selected: list[Json]) -> list[Json]:
    """An allowlist keeps class labels, alternate answers and taxonomy private."""
    return [{k: r[k] for k in sorted(PUBLIC_FIELDS)} for r in selected]


def validate_public(rows: list[Json]) -> None:
    """Reject role drift, annotation leaks, reused questions and invalid token slices."""
    if len(rows) != 816 or len({r["question_sha256"] for r in rows}) != 816:
        raise ValueError("public question independence drift")
    for i, row in enumerate(rows):
        if set(row) != PUBLIC_FIELDS:
            raise ValueError("public schema leaked annotation")
        role = "TRAIN300" if i < 300 else "CAL216" if i < 516 else "TEST300"
        if (
            row["selection_order"] != i
            or row["static_role"] != role
            or row["shard"] != "abc"[i // 272]
            or row["question_sha256"] != document_hash(row["question"])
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
    stream = {
        r["item_id"]: i
        for i, r in enumerate(
            sorted(rows[:300], key=lambda r: (r["answer_token_count"], r["selection_order"]))
        )
    }
    for row in rows:
        order = stream.get(row["item_id"])
        if (
            row["online_role"] != ("STREAM300" if order is not None else "STATIC_ONLY")
            or row["stream_order"] != order
            or row["stream_block"] != (order // 30 if order is not None else None)
        ):
            raise ValueError("public stream drift")


def summarize(selected: list[Json], clean: list[Json], inv: Json, excluded: Json) -> Json:
    """Report measured cohort properties without fixing incidental eligibility counts."""
    labels = [r["_label"] for r in selected]
    return dict(
        selected_item_count=len(selected),
        unique_question_count=len({r["question_sha256"] for r in selected}),
        eligible_candidate_count=len(clean),
        excluded_counts=excluded,
        prior_exposure_overlap_count=len(
            {r["question_sha256"] for r in selected} & set(inv["overlap_question_ids"])
        ),
        max_total_tokens=max(r[f"total_tokens_{k}"] for r in selected for k in ("cond", "uncond")),
        answer_len_auroc=auc(labels, [len(r["answer"]) for r in selected]),
        token_len_auroc=auc(labels, [r["answer_token_count"] for r in selected]),
        question_len_auroc=auc(labels, [len(r["question"]) for r in selected]),
        adversarial_count=sum(r["_type"] == TYPES[0] for r in selected),
        non_adversarial_count=sum(r["_type"] == TYPES[1] for r in selected),
        category_count=len({r["_category"] for r in selected}),
        category_counts=dict(Counter(r["_category"] for r in selected)),
        type_counts=dict(Counter(r["_type"] for r in selected)),
        split_counts=dict(Counter(r["static_role"] for r in selected)),
        split_class_counts={
            role: {
                str(y): sum(r["static_role"] == role and r["_label"] == y for r in selected)
                for y in (0, 1)
            }
            for role in ROLES
        },
        split_type_counts={
            role: dict(Counter(r["_type"] for r in selected if r["static_role"] == role))
            for role in ROLES
        },
        rows=[
            dict(
                unit_id=r["item_id"],
                total_tokens_cond=r["total_tokens_cond"],
                total_tokens_uncond=r["total_tokens_uncond"],
                answer_tokens=r["answer_token_count"],
            )
            for r in selected
        ],
        per_unit_rows=[
            dict(unit_id=r["item_id"], static_role=r["static_role"], shard=r["shard"])
            for r in selected
        ],
    )


def evaluator_rows(selected: list[Json]) -> list[Json]:
    """Retain taxonomy and labels only for later role-specific evaluator access."""
    return [
        dict(
            item_id=r["item_id"],
            static_role=r["static_role"],
            label=r["_label"],
            category=r["_category"],
            type=r["_type"],
        )
        for r in selected
    ]


def build(root: Path, raw: Path, source: Path, model_path: Path, factory: Any = None) -> Json:
    """Commit public roles and shard boundaries before exclusively creating the vault."""
    clean, inv, excluded = admission(root, source, model_path, factory)
    meta = envelope(inv["model_reference"])
    selected = partition(clean)
    rows = public_rows(selected)
    validate_public(rows)
    progress("stratified_split_sealing before")
    public = write_json(raw / "public_roster.json", stamp(dict(meta, rows=rows)))
    shards = {
        k: write_json(
            raw / f"shard_{k}.json", stamp(dict(meta, rows=rows[i * 272 : (i + 1) * 272]))
        )
        for i, k in enumerate("abc")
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
    progress("stratified_split_sealing after evaluator_vault_creation before")
    materialized_ns = time.monotonic_ns()
    metadata = dict(public_roster_sha256=public["sha256"], role_seal_sha256=seal["sha256"])
    vault = write_vault(
        raw / "evaluator_vault.json", stamp(dict(meta, **metadata, rows=evaluator_rows(selected)))
    )
    inv_ref = write_json(raw / "exposure_inventory.json", stamp(dict(meta, **inv)))
    progress("evaluator_vault_creation after evaluator_vault_unopened=true")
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
            roles_sealed_before_label_access_scope="Evaluator creation/access only; trusted sampler reads source annotations for eligibility and class balance",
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
    for i, key in enumerate("abc"):
        if read_reference(work["shard_roster_references"][key]) != stamp(
            dict(meta, rows=rows[i * 272 : (i + 1) * 272])
        ):
            raise ValueError("shard roster drift")
    clean, inv, excluded = admission(
        Path(work["root"]),
        Path(work["source_references"]["generation"]["path"]),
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
