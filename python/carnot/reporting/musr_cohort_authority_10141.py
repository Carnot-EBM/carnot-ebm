"""Seal MuSR narratives before private evaluator creation.

Source keys support balanced sampling. Replay never reads the TEST vault.
Pretraining exposure remains unknown. This authority measures no detector efficacy.
"""

from __future__ import annotations

import ast
from collections import Counter
import csv
from datetime import datetime, UTC
import hashlib
from pathlib import Path
import time
from typing import Any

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
from carnot.reporting.mmlu_cohort_authority_10118 import PRIOR as MMLU_PRIOR
from carnot.reporting.mmlu_cohort_authority_10118 import pair, row_shingles
from carnot.reporting.nlifever_cohort_authority_9927 import auc
from carnot.reporting.summ_cohort_authority_9888 import document_hash

Json = dict[str, Any]
SEED, GATE_POLICY = 10141, "current_milestone_only_v1"
CACHE = (
    Path.home()
    / ".cache/huggingface/hub/datasets--TAUR-Lab--MuSR/snapshots/7c365b439a222150f317764d4f16ae6c96d7d94a"
)
SOURCE_SHA256 = dict(
    team_allocation="sha256:ddbef3bb61857a7cc3b73db62fac4605679e1b7ff4357d57fdfcf91f7caaa1f8",
    object_placements="sha256:98cd17d2c9ea53664e274365e901c90dfcaa40d17547dfbd369f1cd26fd2a81c",
    murder_mystery="sha256:ce19b6dc0b953f698e79528c72705804bc97e772a4303734808971f63ce233a7",
)
SOURCES = {k: CACHE / f"{k}.csv" for k in SOURCE_SHA256}
PRIOR = (*MMLU_PRIOR, 10118)
ROLES = dict(TRAIN120=120, CAL90=90, TEST90=90)
QUOTAS = dict(
    TRAIN120=dict(team_allocation=98, object_placements=14, murder_mystery=8),
    CAL90=dict(team_allocation=74, object_placements=10, murder_mystery=6),
    TEST90=dict(team_allocation=72, object_placements=12, murder_mystery=6),
)
PUBLIC_FIELDS = set(
    [
        "item_id",
        "source_row_id",
        "source_split",
        "narrative_sha256",
        "narrative",
        "question_sha256",
        "question",
        "answer",
        "subtask",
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
    ]
)


class InputAuthenticationError(ValueError):
    """Source or tokenizer bytes differ from the frozen contract."""


def progress(phase: str) -> None:
    """Flush a timestamp at each phase boundary."""
    print(f"[exp10141] phase={phase} timestamp={datetime.now(UTC).isoformat()}", flush=True)


def identity() -> Json:
    """Bind evidence to this task and its fixed seed."""
    return dict(
        experiment_id=10141,
        task_id="exp10141-musr-cohort-authority",
        milestone="2026.12.853",
        random_seed=SEED,
        gate_policy=GATE_POLICY,
    )


def stamp(value: Json) -> Json:
    """Hash semantic fields except the checksum field."""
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
        forward_passes=0,
        generated_tokens=0,
        pretraining_exposure_status="unknown",
    )


def protocol() -> Json:
    """Freeze source, pairing, split, and shard rules before vault creation."""
    return dict(
        dataset="TAUR-Lab/MuSR",
        seed=SEED,
        token_budget=1024,
        templates=dict(
            conditional="Question:\n{narrative}\n\n{question}\n\nAnswer:\n{answer}",
            unconditional="Answer:\n{answer}",
            add_bos=False,
            special=False,
        ),
        pairing="min(abs(wrong_tokens-correct_tokens), answer_text, choice_index)",
        deduplication="normalized narrative; subtask then numeric source index",
        selection="SHA256(10141:rank:narrative_hash); faithful half then incorrect half per role and subtask",
        roles=ROLES,
        subtask_quotas=QUOTAS,
        shards=dict(a=[0, 300]),
        zero_shift_c2_k=1,
        annotation_boundary="Sampler reads source keys. Public role seal precedes TEST vault creation.",
        scientific_efficacy_measured=False,
    )


def project(rows: list[Json], subtask: str) -> list[Json]:
    """Validate source keys before pairing distinct choices."""
    clean = []
    for i, row in enumerate(rows):
        narrative, question = row["narrative"], row["question"]
        try:
            choices, key = ast.literal_eval(row["choices"]), int(row["answer_index"])
        except (ValueError, SyntaxError):
            continue
        if (
            not narrative.strip()
            or not question.strip()
            or not isinstance(choices, list)
            or not choices
            or any(not isinstance(v, str) or not v.strip() for v in choices)
            or not 0 <= key < len(choices)
            or choices[key] != row["answer_choice"]
        ):
            continue
        wrong = [(j, text) for j, text in enumerate(choices) if j != key and text != choices[key]]
        if not wrong:
            continue
        nid = document_hash(narrative)
        combined = narrative + "\n\n" + question
        clean.append(
            dict(
                item_id=f"TAUR-Lab/MuSR:{nid}",
                source_row_id=f"{subtask}:{i}",
                source_split="test",
                _source_index=i,
                narrative_sha256=nid,
                narrative=narrative,
                question_sha256=document_hash(combined),
                question=combined,
                subtask=subtask,
                _faithful=choices[key],
                _wrong=wrong,
                _answer_key=key,
            )
        )
    return clean


def inventory(root: Path, candidates: list[Json]) -> Json:
    """Scan every retained public roster with exact twelve-word shingles."""
    progress("56_roster_shingle_scan_before")
    index: dict[str, set[str]] = {}
    heartbeat = time.monotonic()
    for row in candidates:
        for shingle in row_shingles(row):
            index.setdefault(shingle, set()).add(row["narrative_sha256"])
        if time.monotonic() - heartbeat >= 60:
            progress("shingle_index_heartbeat")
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
    if set(PRIOR) != authorities or len(paths) != 56:
        raise ValueError("retained roster count or authority drift")
    hits: set[str] = set()

    def visit(value: Any) -> None:
        nonlocal heartbeat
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
        if time.monotonic() - heartbeat >= 60:
            progress("roster_scan_heartbeat")
            heartbeat = time.monotonic()

    refs = []
    for path in paths:
        ref = reference(path)
        visit(read_reference(ref))
        refs.append(ref)
        progress(f"exposure_roster_{len(refs)}_of_56_hits_{len(hits)}")
    progress("56_roster_shingle_scan_after")
    return dict(
        files=refs,
        files_checked=len(refs),
        required_authorities=list(PRIOR),
        overlap_narrative_ids=sorted(hits),
        shingle_words=12,
        scope="All retained V823-V852 public rosters. Pretraining and unrecorded exposure remain unknown.",
    )


def deduplicate(candidates: list[Json]) -> tuple[list[Json], int]:
    """Keep the first source row for each normalized narrative."""
    selected, seen = [], set()
    for row in sorted(candidates, key=lambda r: (r["subtask"], r["_source_index"])):
        if row["narrative_sha256"] not in seen:
            selected.append(row)
            seen.add(row["narrative_sha256"])
    return selected, len(candidates) - len(selected)


def admission(
    root: Path, sources: dict[str, Path], model_path: Path, factory: Any = None
) -> tuple[list[Json], Json, Json]:
    """Authenticate bytes before parsing and vocabulary access."""
    progress("authentication_before")
    refs, model_ref = {k: reference(p) for k, p in sources.items()}, reference(model_path)
    if (
        set(refs) != set(SOURCE_SHA256)
        or any(refs[k]["sha256"] != SOURCE_SHA256[k] for k in refs)
        or model_ref["sha256"] != MODEL_SHA256
    ):
        raise InputAuthenticationError("source/tokenizer authentication failed")
    progress("authentication_after_csv_before")
    candidates = []
    for subtask in sorted(sources):
        with sources[subtask].open(newline="") as stream:
            candidates.extend(project(list(csv.DictReader(stream)), subtask))
        progress(f"csv_after_{subtask}_candidates_{len(candidates)}")
    inv = inventory(root, candidates)
    blocked = set(inv["overlap_narrative_ids"])
    excluded = dict(tokens=0, shingle_overlap=0)
    progress("tokenizer_vocab_only_load_before")
    model = load_tokenizer(model_path, factory)
    progress("tokenizer_vocab_only_load_after_tokenization_before")
    clean = []
    heartbeat = time.monotonic()
    try:
        for i, row in enumerate(candidates):
            if row["narrative_sha256"] in blocked:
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
    excluded["duplicate_narrative"] = duplicates
    inv.update(source_references=refs, model_reference=model_ref)
    progress(f"tokenization_after_unique_{len(clean)}_exclusions_{excluded}")
    return clean, inv, excluded


def rank(row: Json) -> str:
    """Use the milestone seed and normalized narrative hash."""
    return hashlib.sha256(f"10141:rank:{row['narrative_sha256']}".encode()).hexdigest()


def partition(candidates: list[Json]) -> list[Json]:
    """Balance both classes within each role and subtask."""
    progress("partition_before")
    if len({r["narrative_sha256"] for r in candidates}) != len(candidates) or any(
        r["subtask"] not in SOURCES for r in candidates
    ):
        raise ValueError("narrative independence or subtask drift")
    pools = {s: sorted((r for r in candidates if r["subtask"] == s), key=rank) for s in SOURCES}
    selected: list[Json] = []
    for role, quotas in QUOTAS.items():
        for subtask, count in quotas.items():
            if len(pools[subtask]) < count:
                raise ValueError("insufficient subtask pool")
            selected.extend(
                dict(
                    r,
                    **r["_variants"][int(i >= count // 2)],
                    _label=int(i >= count // 2),
                    static_role=role,
                )
                for i, r in enumerate(pools[subtask][:count])
            )
            pools[subtask] = pools[subtask][count:]
    progress("partition_after")
    return [dict(r, selection_order=i, shard="a") for i, r in enumerate(selected)]


def public_rows(selected: list[Json]) -> list[Json]:
    """Keep labels and alternative answers behind the sampler boundary."""
    return [{k: r[k] for k in sorted(PUBLIC_FIELDS)} for r in selected]


def validate_public(rows: list[Json]) -> None:
    """Reject annotation leaks, role drift, and changed token slices."""
    if len(rows) != 300 or len({r["narrative_sha256"] for r in rows}) != 300:
        raise ValueError("public narrative independence drift")
    for i, row in enumerate(rows):
        if set(row) != PUBLIC_FIELDS:
            raise ValueError("public annotation leak or schema drift")
        role = "TRAIN120" if i < 120 else "CAL90" if i < 210 else "TEST90"
        if (
            row["selection_order"] != i
            or row["static_role"] != role
            or row["source_split"] != "test"
            or row["shard"] != "a"
            or row["question_sha256"] != document_hash(row["question"])
            or row["narrative_sha256"] != document_hash(row["narrative"])
            or row["item_id"] != f"TAUR-Lab/MuSR:{row['narrative_sha256']}"
            or row["subtask"] not in SOURCES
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
    metrics = [
        dict(
            unit_id=r["item_id"],
            static_role=r["static_role"],
            subtask=r["subtask"],
            shard=r["shard"],
            total_tokens_cond=r["total_tokens_cond"],
            total_tokens_uncond=r["total_tokens_uncond"],
            answer_token_count=r["answer_token_count"],
        )
        for r in selected
    ]
    return dict(
        total_item_count=len(selected),
        unique_narrative_count=len({r["narrative_sha256"] for r in selected}),
        role_counts=dict(Counter(r["static_role"] for r in selected)),
        role_class_counts={
            role: dict(
                faith=sum(r["_label"] == 0 and r["static_role"] == role for r in selected),
                hallu=sum(r["_label"] == 1 and r["static_role"] == role for r in selected),
            )
            for role in ROLES
        },
        subtask_counts=dict(Counter(r["subtask"] for r in selected)),
        role_subtask_class_counts={
            role: {
                s: dict(
                    faith=sum(
                        r["_label"] == 0 and r["static_role"] == role and r["subtask"] == s
                        for r in selected
                    ),
                    hallu=sum(
                        r["_label"] == 1 and r["static_role"] == role and r["subtask"] == s
                        for r in selected
                    ),
                )
                for s in SOURCES
            }
            for role in ROLES
        },
        eligible_subtask_counts=dict(Counter(r["subtask"] for r in clean)),
        excluded_counts=excluded,
        answer_len_auroc=auc(labels, [r["answer_token_count"] for r in selected]),
        prompt_len_auroc=auc(labels, [r["total_tokens_cond"] for r in selected]),
        gt512_fraction=sum(r["total_tokens_cond"] > 512 for r in selected) / len(selected),
        prior_rosters_checked=inv["files_checked"],
        prior_exposure_overlap_count=len(
            {r["narrative_sha256"] for r in selected} & set(inv["overlap_narrative_ids"])
        ),
        max_token_length=max(r[f"total_tokens_{k}"] for r in selected for k in ("cond", "uncond")),
        shard_boundaries=dict(a=[0, 300]),
        zero_shift_c2_k=1,
        rows=metrics,
        per_unit_rows=metrics,
    )


def evaluator_rows(selected: list[Json]) -> list[Json]:
    """Keep TEST source keys and binary labels in the private evaluator."""
    return [
        dict(
            item_id=r["item_id"],
            static_role=r["static_role"],
            label=r["_label"],
            answer_key=r["_answer_key"],
            correct_answer=r["_faithful"],
        )
        for r in selected
        if r["static_role"] == "TEST90"
    ]


def build(
    root: Path, raw: Path, sources: dict[str, Path], model_path: Path, factory: Any = None
) -> Json:
    """Seal public roles and shard before exclusive TEST vault creation."""
    clean, inv, excluded = admission(root, sources, model_path, factory)
    meta = envelope(inv["model_reference"])
    selected = partition(clean)
    rows = public_rows(selected)
    validate_public(rows)
    progress("public_role_sealing_before")
    public = write_json(raw / "public_roster.json", stamp(dict(meta, rows=rows)))
    shard = write_json(raw / "shard_a.json", stamp(dict(meta, rows=rows)))
    sealed_ns = time.monotonic_ns()
    seal = write_json(
        raw / "role_seal.json",
        stamp(
            dict(
                meta,
                public_roster_reference=public,
                shard_roster_reference=shard,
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
            shard_roster_reference=shard,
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
    """Rebuild evidence and expected vault bytes without private reads."""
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
                shard_roster_reference=work["shard_roster_reference"],
                protocol=protocol(),
                roles_sealed_timestamp_ns=work["roles_sealed_timestamp_ns"],
            )
        )
        or not work["roles_sealed_before_label_access"]
        or not work["evaluator_vault_unopened"]
        or not work["roles_sealed_timestamp_ns"] < work["label_materialization_timestamp_ns"]
    ):
        raise ValueError("public seal or tokenizer provenance drift")
    if read_reference(work["shard_roster_reference"]) != stamp(dict(meta, rows=rows)):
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
