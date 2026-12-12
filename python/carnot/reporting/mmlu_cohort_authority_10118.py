"""Seal unique MMLU questions with official split custody.

The sampler reads source keys to balance classes. Replay never opens the TEST vault.
"""

from __future__ import annotations

from collections import Counter
from datetime import datetime, UTC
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
from carnot.reporting.ragtruth_qa_cohort_authority_10104 import PRIOR as QA_PRIOR
from carnot.reporting.summ_cohort_authority_9888 import document_hash

Json = dict[str, Any]
SEED, GATE_POLICY = 10118, "current_milestone_only_v1"
CACHE = (
    Path.home()
    / ".cache/huggingface/hub/datasets--cais--mmlu/snapshots/c30699e8356da336a370243923dbaf21066bb9fe/all"
)
SOURCES = {k: CACHE / f"{k}-00000-of-00001.parquet" for k in ("validation", "test")}
SOURCE_SHA256 = dict(
    validation="sha256:66cdf0b090ccb657d18d13cd81e31fdc55c3467da9642ffb178653268a97c8ef",
    test="sha256:74a41822ce7d3def56e1682f958469c04642a5336a5ce912fa375fdb90fb25d7",
)
PRIOR = (*QA_PRIOR, 10104)
BOUNDS = dict(validation=(1400, 1531), test=(11000, 14042))
ROLES = dict(TRAIN360=360, CAL240=240, TEST300=300)
SHARDS = dict(a=[0, 300], b=[300, 600], c=[600, 900])
DISCIPLINES = {
    **dict.fromkeys(
        (
            "abstract_algebra",
            "anatomy",
            "astronomy",
            "college_biology",
            "college_chemistry",
            "college_computer_science",
            "college_mathematics",
            "college_physics",
            "computer_security",
            "conceptual_physics",
            "electrical_engineering",
            "elementary_mathematics",
            "high_school_biology",
            "high_school_chemistry",
            "high_school_computer_science",
            "high_school_mathematics",
            "high_school_physics",
            "high_school_statistics",
            "machine_learning",
        ),
        "STEM",
    ),
    **dict.fromkeys(
        (
            "formal_logic",
            "high_school_european_history",
            "high_school_us_history",
            "high_school_world_history",
            "international_law",
            "jurisprudence",
            "logical_fallacies",
            "moral_disputes",
            "moral_scenarios",
            "philosophy",
            "prehistory",
            "professional_law",
            "world_religions",
        ),
        "Humanities",
    ),
    **dict.fromkeys(
        (
            "econometrics",
            "high_school_geography",
            "high_school_government_and_politics",
            "high_school_macroeconomics",
            "high_school_microeconomics",
            "high_school_psychology",
            "human_sexuality",
            "professional_psychology",
            "public_relations",
            "security_studies",
            "sociology",
            "us_foreign_policy",
        ),
        "Social Sciences",
    ),
    **dict.fromkeys(
        (
            "business_ethics",
            "clinical_knowledge",
            "college_medicine",
            "global_facts",
            "human_aging",
            "management",
            "marketing",
            "medical_genetics",
            "miscellaneous",
            "nutrition",
            "professional_accounting",
            "professional_medicine",
            "virology",
        ),
        "Other",
    ),
}
PUBLIC_FIELDS = {
    "item_id",
    "source_row_id",
    "source_split",
    "question_sha256",
    "question",
    "answer",
    "subject",
    "macro_discipline",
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
    """Source or vocabulary bytes differ from the approved contract."""


def progress(phase: str) -> None:
    """Flush a timestamp at each phase boundary."""
    print(f"[exp10118] phase={phase} timestamp={datetime.now(UTC).isoformat()}", flush=True)


def identity() -> Json:
    """Bind evidence to this task and its fixed seed."""
    return dict(
        experiment_id=10118,
        task_id="exp10118-mmlu-cohort-authority",
        milestone="2026.12.852",
        random_seed=SEED,
        gate_policy=GATE_POLICY,
    )


def stamp(value: Json) -> Json:
    """Hash all semantic fields except the checksum field."""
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
    """Freeze source, pairing, subject, split, and shard rules before vault creation."""
    return dict(
        dataset="cais/mmlu",
        seed=SEED,
        token_budget=1024,
        templates=dict(
            conditional="Question:\n{q}\n\nAnswer:\n{a}",
            unconditional="Answer:\n{a}",
            add_bos=False,
            special=False,
        ),
        pairing="min(abs(wrong_tokens-correct_tokens), answer_text, choice_index)",
        selection="SHA256(10118:rank:question_hash); correct half then incorrect half; unique questions",
        duplicate_priority=["validation", "test"],
        eligible_bounds={k: list(v) for k, v in BOUNDS.items()},
        roles=ROLES,
        shards=SHARDS,
        macro_disciplines=DISCIPLINES,
        zero_shift_c2_k=3,
        annotation_boundary="Sampler reads source keys. Public role seal precedes TEST vault creation.",
        scientific_efficacy_measured=False,
    )


def project(rows: list[Json], split: str) -> list[Json]:
    """Keep valid questions with one correct choice and a distinct distractor."""
    clean = []
    for i, row in enumerate(rows):
        q, choices, key, subject = (
            row.get(k) for k in ("question", "choices", "answer", "subject")
        )
        if (
            not isinstance(q, str)
            or not q.strip()
            or not isinstance(subject, str)
            or subject not in DISCIPLINES
            or not isinstance(choices, list)
            or len(choices) != 4
            or any(not isinstance(v, str) or not v.strip() for v in choices)
            or type(key) is not int
            or not 0 <= key < 4
        ):
            continue
        wrong = [(j, text) for j, text in enumerate(choices) if j != key and text != choices[key]]
        if not wrong:
            continue
        qid = document_hash(q)
        clean.append(
            dict(
                item_id=f"cais/mmlu:{qid}",
                source_row_id=f"{split}:{i}",
                source_split=split,
                question_sha256=qid,
                question=q,
                subject=subject,
                macro_discipline=DISCIPLINES[subject],
                _faithful=choices[key],
                _wrong=wrong,
                _answer_key=key,
            )
        )
    return clean


def measure(model: Any, question: str, answer: str) -> Json:
    """Require matching answer slices within both 1024-token prompts."""
    result: Json = {}
    tails = []
    for name, prefix in (("cond", f"Question:\n{question}\n\nAnswer:\n"), ("uncond", "Answer:\n")):
        start = model.tokenize(prefix.encode(), add_bos=False, special=False)
        tokens = model.tokenize((prefix + answer).encode(), add_bos=False, special=False)
        if not 0 < len(start) < len(tokens) <= 1024 or tokens[: len(start)] != start:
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


def pair(model: Any, row: Json) -> Json:
    """Choose the closest distractor with stable text and index tie breaks."""
    faithful = dict(answer=row["_faithful"], **measure(model, row["question"], row["_faithful"]))
    wrong = []
    for index, text in row["_wrong"]:
        measured = measure(model, row["question"], text)
        wrong.append(
            (
                abs(measured["answer_token_count"] - faithful["answer_token_count"]),
                text,
                index,
                measured,
            )
        )
    _, text, _, measured = min(wrong, key=lambda v: v[:3])
    return dict(row, _variants=[faithful, dict(answer=text, **measured)])


def row_shingles(row: Json) -> set[str]:
    """Scan the question and every distinct answer choice."""
    return set().union(
        *(shingles(v) for v in [row["question"], row["_faithful"], *[v for _, v in row["_wrong"]]])
    )


def inventory(root: Path, candidates: list[Json]) -> Json:
    """Scan the 54-file baseline and every extra identical retained copy."""
    progress("exposure_index_before")
    index: dict[str, set[str]] = {}
    heartbeat = time.monotonic()
    for row in candidates:
        for shingle in row_shingles(row):
            index.setdefault(shingle, set()).add(row["question_sha256"])
        if time.monotonic() - heartbeat >= 60:
            progress("exposure_index_heartbeat")
            heartbeat = time.monotonic()
    paths, authorities = [], set()
    for number in PRIOR:
        retained = sorted(
            p
            for d in (root / "results/raw").glob(f"experiment_{number}_*")
            for p in d.rglob("public_roster.json")
        )
        paths.extend(retained)
        if retained:
            authorities.add(number)
    if set(PRIOR) != authorities or len(paths) < 54:
        raise ValueError("missing prior roster authorities or baseline files")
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

    refs: list[Json] = []
    for path in paths:
        ref = reference(path)
        if len(refs) >= 54 and ref["sha256"] not in {r["sha256"] for r in refs[:54]}:
            raise ValueError("new unmatched retained roster exceeds frozen baseline")
        visit(read_reference(ref))
        refs.append(ref)
        progress(f"exposure_roster_{len(refs)}_of_{len(paths)}_hits_{len(hits)}")
    return dict(
        files=refs,
        files_checked=54,
        retained_roster_files_checked=len(refs),
        additional_identical_roster_copies_checked=len(refs) - 54,
        required_authorities=list(PRIOR),
        overlap_question_ids=sorted(hits),
        shingle_words=12,
        scope="All retained V823-V851 public rosters. Pretraining and unrecorded exposure remain unknown.",
    )


def deduplicate(candidates: list[Json]) -> tuple[list[Json], Json]:
    """Give validation priority over test hashes and twelve-word shingles."""
    selected: list[Json] = []
    seen: set[tuple[str, str]] = set()
    validation_shingles: set[str] = set()
    validation_ids: set[str] = set()
    excluded = dict(duplicate_question=0, cross_split=0)
    heartbeat = time.monotonic()
    for split in ("validation", "test"):
        for row in (r for r in candidates if r["source_split"] == split):
            qid, prose = row["question_sha256"], row_shingles(row)
            if split == "test" and (qid in validation_ids or prose & validation_shingles):
                excluded["cross_split"] += 1
            elif (split, qid) in seen:
                excluded["duplicate_question"] += 1
            else:
                selected.append(row)
                seen.add((split, qid))
                if split == "validation":
                    validation_ids.add(qid)
                    validation_shingles.update(prose)
            if time.monotonic() - heartbeat >= 60:
                progress("cross_split_deduplication_heartbeat")
                heartbeat = time.monotonic()
    return selected, excluded


def admission(
    root: Path, sources: dict[str, Path], model_path: Path, factory: Any = None
) -> tuple[list[Json], Json, Json]:
    """Authenticate bytes before parsing and vocabulary access."""
    import pyarrow.parquet as pq

    progress("authentication_before")
    refs, model_ref = {k: reference(p) for k, p in sources.items()}, reference(model_path)
    if (
        set(refs) != set(SOURCE_SHA256)
        or any(refs[k]["sha256"] != SOURCE_SHA256[k] for k in refs)
        or model_ref["sha256"] != MODEL_SHA256
    ):
        raise InputAuthenticationError("source/tokenizer authentication failed")
    progress("authentication_after_parquet_before")
    candidates = []
    reader: Any = pq.read_table
    for split in ("validation", "test"):
        candidates.extend(project(cast(list[Json], reader(sources[split]).to_pylist()), split))
        progress(f"parquet_after_split_{split}_candidates_{len(candidates)}")
    inv = inventory(root, candidates)
    blocked = set(inv["overlap_question_ids"])
    excluded = dict(tokens=0, shingle_overlap=0)
    progress("tokenizer_vocab_only_load_before")
    model = load_tokenizer(model_path, factory)
    progress("tokenizer_vocab_only_load_after_tokenization_before")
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
                progress(f"tokenization_checked_{i + 1}_of_{len(candidates)}_eligible_{len(clean)}")
                heartbeat = time.monotonic()
    finally:
        model.close()
    clean, duplicates = deduplicate(clean)
    excluded.update(duplicates)
    inv.update(source_references=refs, model_reference=model_ref)
    progress(f"admission_after_clean_{len(clean)}_exclusions_{excluded}")
    return clean, inv, excluded


def rank(row: Json) -> str:
    """Use the milestone seed and normalized question hash."""
    return hashlib.sha256(f"10118:rank:{row['question_sha256']}".encode()).hexdigest()


def partition(candidates: list[Json]) -> list[Json]:
    """Select balanced roles with unique validation and test questions."""
    progress("partition_before")
    if len({r["question_sha256"] for r in candidates}) != len(candidates) or any(
        r["source_split"] not in BOUNDS for r in candidates
    ):
        raise ValueError("question independence or source drift")
    pools = {
        split: sorted((r for r in candidates if r["source_split"] == split), key=rank)
        for split in BOUNDS
    }
    for split, pool in pools.items():
        lower, upper = BOUNDS[split]
        if not lower <= len(pool) <= upper:
            raise ValueError(f"official {split} eligibility range drift")
    selected: list[Json] = []
    for role, count in ROLES.items():
        pool = pools["test" if role == "TEST300" else "validation"]
        offset = 360 if role == "CAL240" else 0
        selected.extend(
            dict(
                r,
                **r["_variants"][int(i >= count // 2)],
                _label=int(i >= count // 2),
                static_role=role,
            )
            for i, r in enumerate(pool[offset : offset + count])
        )
    progress("partition_after")
    return [dict(r, selection_order=i, shard="abc"[i // 300]) for i, r in enumerate(selected)]


def public_rows(selected: list[Json]) -> list[Json]:
    """Keep labels and alternative answers behind the sampler boundary."""
    return [{k: r[k] for k in sorted(PUBLIC_FIELDS)} for r in selected]


def validate_public(rows: list[Json]) -> None:
    """Reject annotation leaks, role drift, and changed token slices."""
    if len(rows) != 900 or len({r["question_sha256"] for r in rows}) != 900:
        raise ValueError("public question independence drift")
    for i, row in enumerate(rows):
        if set(row) != PUBLIC_FIELDS:
            raise ValueError("public annotation leak or schema drift")
        role = "TRAIN360" if i < 360 else "CAL240" if i < 600 else "TEST300"
        if (
            row["selection_order"] != i
            or row["static_role"] != role
            or row["source_split"] != ("test" if role == "TEST300" else "validation")
            or row["shard"] != "abc"[i // 300]
            or row["question_sha256"] != document_hash(row["question"])
            or row["item_id"] != f"cais/mmlu:{row['question_sha256']}"
            or row["macro_discipline"] != DISCIPLINES.get(row["subject"])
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
    """Reduce cohort counts and length covariates from selected units."""
    labels = [r["_label"] for r in selected]
    validation = [r for r in selected if r["source_split"] == "validation"]
    val_shingles = set().union(*(row_shingles(r) for r in validation))
    val_ids = {r["question_sha256"] for r in validation}
    metrics = [
        dict(
            unit_id=r["item_id"],
            static_role=r["static_role"],
            source_split=r["source_split"],
            subject=r["subject"],
            macro_discipline=r["macro_discipline"],
            shard=r["shard"],
            total_tokens_cond=r["total_tokens_cond"],
            total_tokens_uncond=r["total_tokens_uncond"],
            answer_token_count=r["answer_token_count"],
        )
        for r in selected
    ]
    return dict(
        total_item_count=len(selected),
        unique_question_count=len({r["question_sha256"] for r in selected}),
        role_counts=dict(Counter(r["static_role"] for r in selected)),
        role_class_counts={
            role: dict(
                faith=sum(r["_label"] == 0 and r["static_role"] == role for r in selected),
                hallu=sum(r["_label"] == 1 and r["static_role"] == role for r in selected),
            )
            for role in ROLES
        },
        official_test_admitted_count=sum(r["source_split"] == "test" for r in selected),
        eligible_split_counts=dict(Counter(r["source_split"] for r in clean)),
        excluded_counts=excluded,
        subject_count=len({r["subject"] for r in selected}),
        macro_discipline_counts={
            d: sum(r["macro_discipline"] == d for r in selected)
            for d in sorted(set(DISCIPLINES.values()))
        },
        answer_len_auroc=auc(labels, [r["answer_token_count"] for r in selected]),
        prompt_len_auroc=auc(labels, [r["total_tokens_cond"] for r in selected]),
        prior_rosters_checked=inv["files_checked"],
        retained_roster_files_checked=inv["retained_roster_files_checked"],
        additional_identical_roster_copies_checked=inv[
            "additional_identical_roster_copies_checked"
        ],
        prior_exposure_overlap_count=len(
            {r["question_sha256"] for r in selected} & set(inv["overlap_question_ids"])
        ),
        cross_split_overlap_count=sum(
            r["question_sha256"] in val_ids or bool(row_shingles(r) & val_shingles)
            for r in selected
            if r["source_split"] == "test"
        ),
        max_token_length=max(r[f"total_tokens_{k}"] for r in selected for k in ("cond", "uncond")),
        shard_boundaries=SHARDS,
        zero_shift_c2_k=3,
        rows=metrics,
        per_unit_rows=metrics,
    )


def evaluator_rows(selected: list[Json]) -> list[Json]:
    """Keep TEST source keys and binary labels only in the private evaluator."""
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
    """Seal public roles and shards before exclusive TEST vault creation."""
    clean, inv, excluded = admission(root, sources, model_path, factory)
    meta = envelope(inv["model_reference"])
    selected = partition(clean)
    rows = public_rows(selected)
    validate_public(rows)
    progress("public_role_sealing_before")
    public = write_json(raw / "public_roster.json", stamp(dict(meta, rows=rows)))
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
                shard_roster_references=shards,
                protocol=protocol(),
                roles_sealed_timestamp_ns=sealed_ns,
            )
        ),
    )
    progress("public_role_sealing_after_vault_creation_before")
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
            shard_roster_references=shards,
            role_seal_reference=seal,
            evaluator_vault_reference=vault,
            inventory_reference=inv_ref,
            source_references=inv["source_references"],
            model_reference=inv["model_reference"],
            roles_sealed_timestamp_ns=sealed_ns,
            label_materialization_timestamp_ns=materialized_ns,
            roles_sealed_before_label_access=sealed_ns < materialized_ns,
            evaluator_vault_unopened=True,
            vault_metadata=metadata,
        )
    )


def verify_work(work: Json, factory: Any = None) -> bool:
    """Rebuild source evidence and expected vault bytes without private file reads."""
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
    progress("cold_replay_after_vault_unopened_true")
    return True
