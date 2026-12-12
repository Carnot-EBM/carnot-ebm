"""Seal long summarization documents before private evaluator creation.

Vocabulary access measures lengths without inference. Replay never opens the vault.
Pretraining exposure remains unknown. This authority measures no scientific efficacy.
"""

from __future__ import annotations

from collections import Counter
from datetime import datetime, UTC
import hashlib
from pathlib import Path
import time
from typing import Any

from carnot.reporting.fever_gold_cohort_authority_9830 import vault_blob, write_vault
from carnot.reporting.halueval_general_cohort_9763 import (
    MODEL_SHA256,
    hash_value,
    load_tokenizer,
    read_columns,
    read_reference,
    reference,
    shingles,
    write_json,
)
from carnot.reporting.musr_cohort_authority_10141 import PRIOR as MUSR_PRIOR
from carnot.reporting.nlifever_cohort_authority_9927 import auc
from carnot.reporting.summ_cohort_authority_9888 import (
    document_hash,
    measure,
    project,
    target_model,
)

Json = dict[str, Any]
SEED, GATE_POLICY = 10153, "current_milestone_only_v1"
SOURCE = (
    Path.home()
    / ".cache/huggingface/hub/datasets--pminervini--HaluEval/snapshots/12a856119f03975a94509091e8cada3e6be6ead7/summarization/data-00000-of-00001.parquet"
)
SOURCE_SHA256 = "sha256:cd76d30208ac70446426a7f124c00c62c5e257077e46455f3e928cf888ae48cf"
PRIOR = (*MUSR_PRIOR, 10141)
ROLES = dict(TRAIN240=240, CAL180=180, TEST180=180)
SHARDS = dict(a=[0, 300], b=[300, 600])
PUBLIC_FIELDS = {
    "item_id",
    "source_row_id",
    "document_sha256",
    "document",
    "candidate",
    "tokens_cond",
    "tokens_uncond",
    "total_tokens_cond",
    "total_tokens_uncond",
    "answer_start",
    "answer_start_uncond",
    "answer_end",
    "answer_end_uncond",
    "answer_token_count",
    "static_role",
    "selection_order",
    "shard",
}


class InputAuthenticationError(ValueError):
    """Changed bytes cannot support the frozen source contract."""


def progress(phase: str) -> None:
    """Flush timestamps so slow phases remain visible."""
    print(f"[exp10153] phase={phase} timestamp={datetime.now(UTC).isoformat()}", flush=True)


def identity() -> Json:
    """Bind each receipt to this task and fixed seed."""
    return dict(
        experiment_id=10153,
        task_id="exp10153-summ-long-cohort-authority",
        milestone="2026.12.854",
        random_seed=SEED,
        gate_policy=GATE_POLICY,
    )


def stamp(value: Json) -> Json:
    """Bind semantic values without hashing the checksum itself."""
    return dict(
        value,
        reproducibility_checksum=hash_value(
            {k: v for k, v in value.items() if k != "reproducibility_checksum"}
        ),
    )


def envelope(ref: Json) -> Json:
    """Distinguish tokenizer metadata from model inference."""
    return dict(
        **identity(),
        target_model=target_model(ref),
        MODEL_SPECS=[],
        inference_substrate="authenticated_gguf_vocabulary_only",
        inference_substrate_class="no_model_load",
        verifier_is_oracle=False,
        forward_passes=0,
        generated_tokens=0,
        scientific_efficacy_measured=False,
        pretraining_exposure_status="unknown",
    )


def protocol() -> Json:
    """Freeze eligibility, selection, and roles before private creation."""
    return dict(
        dataset="pminervini/HaluEval/summarization",
        seed=SEED,
        token_budget=1024,
        templates=dict(
            conditional="Document:\n{document}\n\nSummary:\n{candidate}",
            unconditional="Summary:\n{candidate}",
            add_bos=False,
            special=False,
        ),
        eligibility="512 < min(lr, lh); max(lr, lh) <= 1024; standalone answer token difference <= 8",
        admission="eligible_count >= 600",
        deduplication="first normalized document",
        prior_authorities=list(PRIOR),
        prior_rosters=57,
        shingle_words=12,
        exposure_scope="Document shingles against every retained public prose body",
        selection="ascending SHA256(10153:rank:document_hash); first 600; alternating classes",
        roles=ROLES,
        shards=SHARDS,
        zero_shift_c2_k=2,
        scientific_efficacy_measured=False,
    )


def eligible(rows: list[Json], model: Any) -> tuple[list[Json], Json]:
    """Check both summary arms before selecting a document or class."""
    clean = []
    excluded = dict(tokens=0, shingle_overlap=0)
    heartbeat = time.monotonic()
    for i, row in enumerate(rows):
        try:
            if len(model.tokenize(row["document"].encode(), add_bos=False, special=False)) > 1024:
                raise ValueError("document exceeds budget")
            arms = [measure(model, row, row[k]) for k in ("right_summary", "hallucinated_summary")]
            answer_lengths = [
                len(model.tokenize(row[k].encode(), add_bos=False, special=False))
                for k in ("right_summary", "hallucinated_summary")
            ]
            if (
                min(a["total_tokens_cond"] for a in arms) <= 512
                or max(a[f"total_tokens_{k}"] for a in arms for k in ("cond", "uncond")) > 1024
                or abs(answer_lengths[0] - answer_lengths[1]) > 8
            ):
                raise ValueError("paired token eligibility failed")
            clean.append(dict(row, arms=arms))
        except ValueError:
            excluded["tokens"] += 1
        if (i + 1) % 250 == 0 or time.monotonic() - heartbeat >= 60:
            progress(f"tokenization_checked_{i + 1}_of_{len(rows)}_eligible_{len(clean)}")
            heartbeat = time.monotonic()
    return clean, excluded


def inventory(root: Path, candidates: list[Json]) -> Json:
    """Scan all retained public prose with exact twelve-word document shingles."""
    progress("57_roster_shingle_scan_before")
    index: dict[str, set[str]] = {}
    heartbeat = time.monotonic()
    for row in candidates:
        for shingle in shingles(row["document"]):
            index.setdefault(shingle, set()).add(row["document_sha256"])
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
    if set(PRIOR) != authorities or len(paths) != 57:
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
        progress(f"exposure_roster_{len(refs)}_of_57_hits_{len(hits)}")
    progress("57_roster_shingle_scan_after")
    return dict(
        files=refs,
        files_checked=len(refs),
        required_authorities=list(PRIOR),
        overlap_document_ids=sorted(hits),
        shingle_words=12,
        scope="All retained V823-V853 public rosters. Pretraining and unrecorded exposure remain unknown.",
    )


def admission(
    root: Path, source: Path, model_path: Path, factory: Any = None
) -> tuple[list[Json], Json, Json]:
    """Authenticate cached bytes before parsing or vocabulary access."""
    progress("authentication_before")
    source_ref, model_ref = reference(source), reference(model_path)
    if source_ref["sha256"] != SOURCE_SHA256 or model_ref["sha256"] != MODEL_SHA256:
        raise InputAuthenticationError("source/tokenizer authentication failed")
    progress("authentication_after_parquet_before")
    candidates = project(
        read_columns(source, ["document", "right_summary", "hallucinated_summary"])
    )
    progress(f"parquet_after_unique_{len(candidates)}_tokenizer_vocab_only_load_before")
    model = load_tokenizer(model_path, factory)
    progress("tokenizer_vocab_only_load_after_tokenization_before")
    try:
        token_clean, excluded = eligible(candidates, model)
    finally:
        model.close()
    progress("tokenization_after")
    inv = inventory(root, token_clean)
    blocked = set(inv["overlap_document_ids"])
    clean = [r for r in token_clean if r["document_sha256"] not in blocked]
    excluded["shingle_overlap"] = len(token_clean) - len(clean)
    inv.update(source_reference=source_ref, model_reference=model_ref)
    progress(f"admission_after_eligible_{len(clean)}")
    return clean, inv, excluded


def rank(row: Json) -> str:
    """Rank normalized documents independently of candidate outcomes."""
    return hashlib.sha256(f"10153:rank:{row['document_sha256']}".encode()).hexdigest()


def partition(candidates: list[Json]) -> list[Json]:
    """Admit any sufficient pool and balance one class per unique document."""
    progress("partition_before")
    if len({r["document_sha256"] for r in candidates}) != len(candidates):
        raise ValueError("document independence drift")
    if len(candidates) < 600:
        raise ValueError("need at least 600 eligible unique documents")
    selected = []
    for i, row in enumerate(sorted(candidates, key=rank)[:600]):
        label = i % 2
        selected.append(
            dict(
                row,
                **row["arms"][label],
                _label=label,
                candidate=row["right_summary" if label == 0 else "hallucinated_summary"],
                item_id="halueval/summarization-long:" + row["document_sha256"],
                static_role="TRAIN240" if i < 240 else "CAL180" if i < 420 else "TEST180",
                selection_order=i,
                shard="a" if i < 300 else "b",
            )
        )
    progress("partition_after")
    return selected


def public_rows(selected: list[Json]) -> list[Json]:
    """Keep labels and alternative summaries behind the sampler boundary."""
    return [{k: r[k] for k in sorted(PUBLIC_FIELDS)} for r in selected]


def validate_public(rows: list[Json]) -> None:
    """Reject annotation leaks, role changes, and changed token slices."""
    if len(rows) != 600 or len({r["document_sha256"] for r in rows}) != 600:
        raise ValueError("public document independence drift")
    for i, row in enumerate(rows):
        if set(row) != PUBLIC_FIELDS:
            raise ValueError("public annotation leak or schema drift")
        if (
            row["selection_order"] != i
            or row["static_role"] != ("TRAIN240" if i < 240 else "CAL180" if i < 420 else "TEST180")
            or row["shard"] != ("a" if i < 300 else "b")
            or row["document_sha256"] != document_hash(row["document"])
            or row["item_id"] != "halueval/summarization-long:" + row["document_sha256"]
        ):
            raise ValueError("public role or identity drift")
        a, b = row["answer_start"], row["answer_start_uncond"]
        if not (
            0 < a < row["answer_end"] == len(row["tokens_cond"]) == row["total_tokens_cond"] <= 1024
            and row["total_tokens_cond"] > 512
            and 0
            < b
            < row["answer_end_uncond"]
            == len(row["tokens_uncond"])
            == row["total_tokens_uncond"]
            <= 1024
            and row["tokens_cond"][a:] == row["tokens_uncond"][b:]
            and len(row["tokens_cond"]) - a == row["answer_token_count"]
        ):
            raise ValueError("public token drift")


def summarize(selected: list[Json], clean: list[Json], inv: Json, excluded: Json) -> Json:
    """Reduce counts and length covariates from selected document units."""
    labels = [r["_label"] for r in selected]
    metrics = [
        dict(
            unit_id=r["item_id"],
            static_role=r["static_role"],
            shard=r["shard"],
            total_tokens_cond=r["total_tokens_cond"],
            total_tokens_uncond=r["total_tokens_uncond"],
            answer_token_count=r["answer_token_count"],
        )
        for r in selected
    ]
    return dict(
        total_item_count=len(selected),
        unique_document_count=len({r["document_sha256"] for r in selected}),
        eligible_count=len(clean),
        role_counts=dict(Counter(r["static_role"] for r in selected)),
        role_class_counts={
            role: dict(
                faith=sum(r["_label"] == 0 and r["static_role"] == role for r in selected),
                hallu=sum(r["_label"] == 1 and r["static_role"] == role for r in selected),
            )
            for role in ROLES
        },
        excluded_counts=excluded,
        answer_len_auroc=auc(labels, [r["answer_token_count"] for r in selected]),
        prompt_len_auroc=auc(labels, [r["total_tokens_cond"] for r in selected]),
        gt512_fraction=sum(r["total_tokens_cond"] > 512 for r in selected) / len(selected),
        prior_rosters_checked=inv["files_checked"],
        prior_exposure_overlap_count=len(
            {r["document_sha256"] for r in selected} & set(inv["overlap_document_ids"])
        ),
        max_token_length=max(r[f"total_tokens_{k}"] for r in selected for k in ("cond", "uncond")),
        shard_boundaries=SHARDS,
        zero_shift_c2_k=2,
        rows=metrics,
        per_unit_rows=metrics,
    )


def evaluator_rows(selected: list[Json]) -> list[Json]:
    """Keep TEST labels and the faithful source summary in the private evaluator."""
    return [
        dict(
            item_id=r["item_id"],
            static_role=r["static_role"],
            label=r["_label"],
            right_summary=r["right_summary"],
        )
        for r in selected
        if r["static_role"] == "TEST180"
    ]


def build(root: Path, raw: Path, source: Path, model_path: Path, factory: Any = None) -> Json:
    """Seal public roles and shards before exclusive private TEST vault creation."""
    clean, inv, excluded = admission(root, source, model_path, factory)
    meta = envelope(inv["model_reference"])
    selected = partition(clean)
    rows = public_rows(selected)
    validate_public(rows)
    progress("public_role_sealing_before")
    public = write_json(raw / "public_roster.json", stamp(dict(meta, rows=rows)))
    shards = {
        s: write_json(raw / f"shard_{s}.json", stamp(dict(meta, rows=rows[a:b])))
        for s, (a, b) in SHARDS.items()
    }
    sealed_ns = time.monotonic_ns()
    seal = write_json(
        raw / "role_seal.json",
        stamp(
            dict(
                meta,
                public_roster_reference=public,
                shard_roster_reference=shards,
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
            shard_roster_reference=shards,
            role_seal_reference=seal,
            evaluator_vault_reference=vault,
            inventory_reference=inv_ref,
            source_reference=inv["source_reference"],
            model_reference=inv["model_reference"],
            roles_sealed_timestamp_ns=sealed_ns,
            label_materialization_timestamp_ns=materialized_ns,
            roles_sealed_before_label_access=sealed_ns < materialized_ns,
            evaluator_vault_unopened=True,
            vault_metadata=metadata,
        )
    )


def verify_work(work: Json, factory: Any = None) -> bool:
    """Rebuild evidence and expected private bytes without opening the vault."""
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
    for s, (a, b) in SHARDS.items():
        if read_reference(work["shard_roster_reference"][s]) != stamp(dict(meta, rows=rows[a:b])):
            raise ValueError("shard roster drift")
    clean, inv, excluded = admission(
        Path(work["root"]),
        Path(work["source_reference"]["path"]),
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
