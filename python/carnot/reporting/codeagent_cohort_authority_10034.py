"""Seal code-agent roles and private span annotations without model inference.

The trusted sampler checks source annotations for eligibility and class balance.
Consumers receive only prose, token slices and roles committed before the vault.
"""

from __future__ import annotations

from collections import Counter
import hashlib
import json
from pathlib import Path
from statistics import median
import time
from typing import Any, cast

from carnot.reporting.acl_cohort_authority_9966 import (
    CACHE,
    PUBLIC_FIELDS as ACL_PUBLIC_FIELDS,
    measure,
    span_fraction,
    target_model,
)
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

Json = dict[str, Any]
SEED, GATE_POLICY = 10034, "current_milestone_only_v1"
SOURCES = dict(
    test=CACHE / "test-00000-of-00001.parquet",
    train2=CACHE / "train-00002-of-00003.parquet",
)
SOURCE_SHA256 = dict(
    test="sha256:b0c28111ce1dfe21a3d8082438b561c7001cd8e5406cf5c1c3b48aa156524572",
    train2="sha256:1a88072ec680fad260d1e2e9e72ab0f82d29b1bd7613a79e2943190cb6036b7d",
)
PRIOR = (
    9738,
    9747,
    9750,
    9760,
    9763,
    9773,
    9785,
    9794,
    9796,
    9804,
    9809,
    9817,
    9822,
    9830,
    9835,
    9843,
    9862,
    9875,
    9888,
    9901,
    9914,
    9927,
    9940,
    9952,
    9980,
    9994,
    10006,
    10019,
    10020,
)
PUBLIC_FIELDS = ACL_PUBLIC_FIELDS | {"shard"}
ROLES = dict(TRAIN180=180, CAL150=150, TEST180=180)
SHARDS = dict(a=[0, 170], b=[170, 340], c=[340, 510])
MIN_OFFICIAL, MAX_OFFICIAL = 40, 90


def progress(phase: str) -> None:
    """Flush boundaries so the supervisor can distinguish work from a stall."""
    print(f"[exp10034] {phase}", flush=True)


def identity() -> Json:
    """Bind all owned evidence to the exact task and methodology seed."""
    return dict(
        experiment_id=10034,
        task_id="exp10034-codeagent-cohort-authority",
        milestone="2026.12.846",
        random_seed=SEED,
        gate_policy=GATE_POLICY,
    )


def stamp(value: Json) -> Json:
    """Bind canonical semantic contents, excluding the checksum itself."""
    return dict(
        value,
        reproducibility_checksum=hash_value(
            {k: v for k, v in value.items() if k != "reproducibility_checksum"}
        ),
    )


def envelope(ref: Json) -> Json:
    """Distinguish vocabulary metadata from loaded inference weights."""
    return dict(
        **identity(),
        target_model=target_model(ref),
        MODEL_SPECS=[],
        inference_substrate_class="no_model_load",
        verifier_is_oracle=False,
    )


def protocol() -> Json:
    """Commit eligibility and role rules before the private evaluator exists."""
    return dict(
        dataset="lettucedetect-code-agent",
        source_citation="arXiv:2607.00895",
        license="CC-BY-4.0",
        seed=SEED,
        token_budget=1024,
        templates=dict(
            conditional="Context:\n{context}\n\nQuestion:\n{question}\n\nAnswer:\n",
            unconditional="Question:\n{question}\n\nAnswer:\n",
            add_bos=False,
            special=False,
        ),
        selection="All clean official rows in TEST180; seed10034 SHA256 context ranks fill balanced TEST180, TRAIN180, CAL150 from disjoint train-00002; no covariate reselection",
        roles=ROLES,
        shards=SHARDS,
        official_range=[MIN_OFFICIAL, MAX_OFFICIAL],
        annotation_boundary="Trusted sampler reads source labels/spans for balance; public roles precede evaluator materialization; TEST evaluator remains unopened",
        lettucedetect_subcorpora_registered=5,
        l_pad_1024_k=3,
        span_localization_k=4,
        scientific_efficacy_measured=False,
    )


def project(rows: list[Json], split: str) -> list[Json]:
    """Keep exact source spans and taxonomy behind the sampler boundary."""
    clean = []
    for i, raw in enumerate(rows):
        if raw.get("dataset") != "lettucedetect-code-agent" or not all(
            isinstance(raw.get(k), str) and raw[k].strip()
            for k in ("context", "question", "answer")
        ):
            continue
        spans = raw.get("labels")
        if not isinstance(spans, list) or any(
            not isinstance(s, dict)
            or type(s.get("start")) is not int
            or type(s.get("end")) is not int
            or not 0 <= s["start"] < s["end"] <= len(raw["answer"])
            for s in spans
        ):
            continue
        try:
            label = json.loads(raw["metadata"])["is_hallucinated"]
            if type(label) is not bool or label != bool(spans):
                continue
        except (ValueError, KeyError, TypeError):
            continue
        sid = str(raw.get("_row_index", i))
        clean.append(
            dict(
                item_id=f"lettucedetect-code-agent:{split}:{sid}",
                source_row_id=sid,
                source_split=split,
                context_sha256=document_hash(raw["context"]),
                **{k: raw[k] for k in ("context", "question", "answer")},
                _label=int(label),
                _spans=spans,
                _category=raw.get("category"),
                _subcategory=raw.get("subcategory"),
            )
        )
    return clean


def inventory(root: Path, candidates: list[Json]) -> Json:
    """Inspect only retained corpus rosters, bounded to candidate shingles."""
    index: dict[str, set[str]] = {}
    heartbeat = time.monotonic()
    for row in candidates:
        for field in ("context", "question", "answer"):
            for shingle in shingles(row[field]):
                index.setdefault(shingle, set()).add(row["context_sha256"])
        if time.monotonic() - heartbeat >= 60:
            progress("exposure candidate indexing heartbeat")
            heartbeat = time.monotonic()
    split_by_id = {r["context_sha256"]: r["source_split"] for r in candidates}
    cross: set[str] = set()
    for owners in index.values():
        if len({split_by_id[key] for key in owners}) > 1:
            cross.update(owners)
    paths, authorities = [], set()
    for directory in sorted((root / "results/raw").glob("experiment_*")):
        parts = directory.name.split("_")
        if len(parts) > 2 and parts[1].isdigit() and 9738 <= int(parts[1]) <= 10020:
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
        progress(f"exposure roster={len(refs)}/{len(paths)} overlapping_contexts={len(hits)}")
    return dict(
        files=refs,
        files_checked=len(refs),
        required_authorities=list(PRIOR),
        overlap_context_ids=sorted(hits),
        cross_source_context_ids=sorted(cross),
        shingle_words=12,
        scope="All retained V823-V845 public_roster.json prose only; pretraining and unrecorded exposure unknown",
    )


def admission(
    root: Path, sources: dict[str, Path], model_path: Path, factory: Any = None
) -> tuple[list[Json], Json, Json]:
    """Authenticate before parsing, then tokenize once per prioritized context."""
    import pyarrow as pa
    import pyarrow.compute as pc
    import pyarrow.parquet as pq

    progress("authentication before")
    refs, model_ref = {k: reference(p) for k, p in sources.items()}, reference(model_path)
    if (
        set(refs) != set(SOURCE_SHA256)
        or any(refs[k]["sha256"] != SOURCE_SHA256[k] for k in refs)
        or model_ref["sha256"] != MODEL_SHA256
    ):
        raise ValueError("source/tokenizer authentication failed")
    progress("authentication after parquet_projection before")
    candidates = []
    read_table: Any = pq.read_table
    equal: Any = getattr(pc, "equal")
    for split in ("test", "train2"):
        table = read_table(
            sources[split],
            columns=[
                "dataset",
                "context",
                "question",
                "answer",
                "labels",
                "metadata",
                "category",
                "subcategory",
            ],
        )
        table = table.append_column("_row_index", pa.array(range(table.num_rows)))
        candidates.extend(
            project(
                cast(
                    list[Json],
                    table.filter(equal(table["dataset"], "lettucedetect-code-agent")).to_pylist(),
                ),
                split,
            )
        )
        progress(f"parquet loaded split={split} projected_candidates={len(candidates)}")
    progress("parquet_projection after tokenizer_load before")
    model = load_tokenizer(model_path, factory)
    progress("tokenizer_load after tokenization before")
    clean = []
    excluded = dict(tokens=0, shingle_overlap=0, duplicate_context=0, cross_source_overlap=0)
    source_ids = {
        split: {r["context_sha256"] for r in candidates if r["source_split"] == split}
        for split in SOURCES
    }
    crossing_ids = source_ids["test"] & source_ids["train2"]
    seen: set[str] = set()
    heartbeat = time.monotonic()
    try:
        for i, row in enumerate(candidates):
            if row["context_sha256"] in crossing_ids:
                excluded["cross_source_overlap"] += 1
            elif row["context_sha256"] in seen:
                excluded["duplicate_context"] += 1
            else:
                seen.add(row["context_sha256"])
                try:
                    clean.append(dict(row, **measure(model, row)))
                except ValueError:
                    excluded["tokens"] += 1
            if (i + 1) % 2000 == 0 or time.monotonic() - heartbeat >= 60:
                progress(f"tokenization checked={i + 1}/{len(candidates)} eligible={len(clean)}")
                heartbeat = time.monotonic()
    finally:
        model.close()
    progress(f"tokenization after eligible={len(clean)} exposure before")
    inv = inventory(root, clean)
    blocked = set(inv["overlap_context_ids"])
    cross = set(inv["cross_source_context_ids"])
    admitted = [r for r in clean if r["context_sha256"] not in blocked | cross]
    excluded["shingle_overlap"] = sum(r["context_sha256"] in blocked for r in clean)
    excluded["cross_source_overlap"] += sum(r["context_sha256"] in cross for r in clean)
    inv.update(source_references=refs, model_reference=model_ref)
    progress(f"exposure after eligible={len(admitted)} exclusions={excluded}")
    return admitted, inv, excluded


def rank(row: Json) -> str:
    """A fresh seed domain fixes selection independently of source row order."""
    return hashlib.sha256(f"10034:rank:{row['context_sha256']}".encode()).hexdigest()


def partition(candidates: list[Json]) -> list[Json]:
    """Retain all clean official rows and check each train pool algebraically."""
    progress("deterministic_partitioning before")
    if len({r["context_sha256"] for r in candidates}) != len(candidates) or any(
        r["source_split"] not in SOURCES
        or type(r["_label"]) is not int
        or r["_label"] not in (0, 1)
        for r in candidates
    ):
        raise ValueError("context independence or source/class drift")
    official = [r for r in candidates if r["source_split"] == "test"]
    if not MIN_OFFICIAL <= len(official) <= MAX_OFFICIAL:
        raise ValueError("official holdout range drift")
    roles: dict[str, list[Json]] = dict(TRAIN180=[], CAL150=[], TEST180=official.copy())
    for label in (0, 1):
        pool = sorted(
            [r for r in candidates if r["source_split"] == "train2" and r["_label"] == label],
            key=rank,
        )
        official_class = sum(r["_label"] == label for r in official)
        need = 90 - official_class
        if (
            sum(r["_label"] == label for r in candidates) < 255
            or not 0 <= need <= 90
            or len(pool) < need + 90 + 75
        ):
            raise ValueError("insufficient class pool")
        roles["TEST180"].extend(pool[:need])
        roles["TRAIN180"].extend(pool[need : need + 90])
        roles["CAL150"].extend(pool[need + 90 : need + 165])
    selected = [
        dict(row, static_role=role)
        for role, rows in roles.items()
        for row in sorted(rows, key=rank)
    ]
    progress("deterministic_partitioning after")
    return [dict(row, selection_order=i, shard="abc"[i // 170]) for i, row in enumerate(selected)]


def public_rows(selected: list[Json]) -> list[Json]:
    """An explicit allowlist keeps annotations and class strata private."""
    return [{k: r[k] for k in sorted(PUBLIC_FIELDS)} for r in selected]


def validate_public(rows: list[Json]) -> None:
    """Reject annotation leaks, context reuse, mixed TEST provenance and bad slices."""
    if len(rows) != 510 or len({r["context_sha256"] for r in rows}) != 510:
        raise ValueError("public context independence drift")
    for i, row in enumerate(rows):
        if set(row) != PUBLIC_FIELDS:
            raise ValueError("public schema leaked annotation or changed fields")
        role = "TRAIN180" if i < 180 else "CAL150" if i < 330 else "TEST180"
        if (
            row["selection_order"] != i
            or row["static_role"] != role
            or row["source_split"] not in SOURCES
            or (row["source_split"] == "test" and role != "TEST180")
            or row["shard"] != "abc"[i // 170]
            or row["context_sha256"] != document_hash(row["context"])
        ):
            raise ValueError("public role or identity drift")
        a, b = row["answer_start"], row["answer_start_uncond"]
        if not (
            0 < a < len(row["tokens_cond"]) == row["total_tokens_cond"] <= 1024
            and 0 < b < len(row["tokens_uncond"]) == row["total_tokens_uncond"] <= 1024
            and row["tokens_cond"][a:] == row["tokens_uncond"][b:]
            and len(row["tokens_cond"]) - a == row["answer_token_count"]
        ):
            raise ValueError("public token drift")


def summarize(selected: list[Json], clean: list[Json], inv: Json, excluded: Json) -> Json:
    """Reduce measured units instead of fixing candidate counts or covariates."""
    labels = [r["_label"] for r in selected]
    return dict(
        item_count=len(selected),
        shard_boundaries=SHARDS,
        unique_context_count=len({r["context_sha256"] for r in selected}),
        split_counts=dict(Counter(r["static_role"] for r in selected)),
        class_counts=dict(hallu=sum(labels), faith=len(labels) - sum(labels)),
        split_class_counts={
            role: dict(
                hallu=sum(r["_label"] for r in selected if r["static_role"] == role),
                faith=sum(1 - r["_label"] for r in selected if r["static_role"] == role),
            )
            for role in ("TRAIN180", "CAL150", "TEST180")
        },
        eligible_candidate_count=len(clean),
        official_test_eligible_count=sum(r["source_split"] == "test" for r in clean),
        eligible_split_class_counts={
            split: dict(
                faith=sum(r["source_split"] == split and r["_label"] == 0 for r in clean),
                hallu=sum(r["source_split"] == split and r["_label"] == 1 for r in clean),
            )
            for split in SOURCES
        },
        official_test_rows_admitted=sum(
            r["source_split"] == "test" and r["static_role"] == "TEST180" for r in selected
        ),
        train_test_rows_admitted=sum(
            r["source_split"] != "test" and r["static_role"] == "TEST180" for r in selected
        ),
        excluded_counts=excluded,
        overlap_excluded_count=excluded["shingle_overlap"],
        prior_exposure_overlap_count=len(
            {r["context_sha256"] for r in selected} & set(inv["overlap_context_ids"])
        ),
        max_total_tokens=max(r[f"total_tokens_{k}"] for r in selected for k in ("cond", "uncond")),
        gt512_fraction=sum(
            max(r["total_tokens_cond"], r["total_tokens_uncond"]) > 512 for r in selected
        )
        / len(selected),
        answer_len_auroc=auc(labels, [len(r["answer"]) for r in selected]),
        ctx_len_auroc=auc(labels, [len(r["context"]) for r in selected]),
        median_hallu_span_fraction=median(
            span_fraction(r["_spans"], len(r["answer"])) for r in selected if r["_label"]
        ),
        rows=[
            dict(
                unit_id=r["item_id"],
                total_tokens_cond=r["total_tokens_cond"],
                total_tokens_uncond=r["total_tokens_uncond"],
            )
            for r in selected
        ],
        per_unit_rows=[
            dict(unit_id=r["item_id"], static_role=r["static_role"], source_split=r["source_split"])
            for r in selected
        ],
    )


def evaluator_rows(selected: list[Json]) -> list[Json]:
    """Preserve exact span dictionaries and source taxonomy for private evaluators."""
    return [
        dict(
            item_id=r["item_id"],
            static_role=r["static_role"],
            label=r["_label"],
            character_spans=r["_spans"],
            category=r["_category"],
            subcategory=r["_subcategory"],
        )
        for r in selected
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
            raw / f"shard_{k}.json", stamp(dict(meta, rows=rows[i * 170 : (i + 1) * 170]))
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
            dict(meta, rows=rows[i * 170 : (i + 1) * 170])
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
