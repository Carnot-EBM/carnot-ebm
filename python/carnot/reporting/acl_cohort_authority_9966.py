"""Seal scientific synthesis contexts before private evaluator materialization.

The trusted sampler reads source annotations for validity and class balance.
Public consumers receive only prose, token metadata and immutable role choices.
"""

from __future__ import annotations

from collections import Counter
import hashlib
import json
from pathlib import Path
from statistics import median
import time
from typing import Any, cast

from carnot.reporting.fever_gold_cohort_authority_9830 import vault_blob, write_vault
from carnot.reporting.halueval_general_cohort_9763 import (
    MODEL,
    MODEL_SHA256,
    ROOT,
    load_tokenizer,
    read_reference,
    reference,
    shingles,
    write_json,
)
from carnot.reporting.nlifever_cohort_authority_9927 import auc
from carnot.reporting.summ_cohort_authority_9888 import document_hash

Json = dict[str, Any]
SEED, GATE_POLICY = 9966, "current_milestone_only_v1"
CACHE = (
    Path.home()
    / ".cache/carnot/lettucedetect-code-hallucination/866a7c5392c3cf87e4fbc2b3808815d524f54331/data"
)
SOURCES = dict(
    test=CACHE / "test-00000-of-00001.parquet", train=CACHE / "train-00000-of-00003.parquet"
)
SOURCE_SHA256 = dict(
    test="sha256:b0c28111ce1dfe21a3d8082438b561c7001cd8e5406cf5c1c3b48aa156524572",
    train="sha256:a96134e12a283527daf507aa8635d30e0d53bb4b4fc1435e1513435c989fd534",
)
PRIOR = (9738, 9750, 9763, 9794, 9804, 9817, 9830, 9843, 9862, 9875, 9888, 9901, 9914, 9927, 9940)
TOKEN_FIELDS = {
    "tokens_cond",
    "tokens_uncond",
    "total_tokens_cond",
    "total_tokens_uncond",
    "answer_start",
    "answer_start_uncond",
    "answer_token_count",
}
PUBLIC_FIELDS = {
    "item_id",
    "source_row_id",
    "source_split",
    "context_sha256",
    "context",
    "question",
    "answer",
    "static_role",
    "selection_order",
    *TOKEN_FIELDS,
}


def progress(phase: str) -> None:
    """Flush real boundaries so the supervisor can distinguish work from a stall."""
    print(f"[exp9966] {phase}", flush=True)


def identity() -> Json:
    """Keep task identity explicit so copied historical identities cannot pass."""
    return dict(experiment_id=9966, task_id="exp9966-acl-cohort-authority", milestone="2026.12.841")


def target_model(ref: Json) -> Json:
    """A vocabulary read is provenance and never evidence of model inference."""
    return dict(
        reference=ref,
        hf_id="unsloth/Qwen3.8-27B-GGUF",
        quantization="Q4_K_M",
        sha256=MODEL_SHA256,
        role="gguf_tokenizer_metadata_only",
        vocab_only=True,
        n_gpu_layers=0,
        inference_invoked=False,
        weights_loaded_for_inference=False,
    )


def envelope(ref: Json) -> Json:
    """Carry the same provenance on every owned data artifact."""
    return dict(
        **identity(),
        gate_policy=GATE_POLICY,
        target_model=target_model(ref),
        MODEL_SPECS=[],
        inference_substrate_class="no_model_load",
        verifier_is_oracle=False,
    )


def project(rows: list[Json], split: str) -> list[Json]:
    """Validate Unicode character offsets before any source row can vote."""
    clean: list[Json] = []
    seen: set[str] = set()
    for i, raw in enumerate(rows):
        if raw.get("dataset") != "lettucedetect-acl" or not all(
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
        context_id = document_hash(raw["context"])
        if context_id in seen:
            continue
        seen.add(context_id)
        sid = str(raw.get("_row_index", i))
        clean.append(
            dict(
                item_id=f"lettucedetect-acl:{split}:{sid}",
                source_row_id=sid,
                source_split=split,
                context_sha256=context_id,
                **{k: raw[k] for k in ("context", "question", "answer")},
                _label=int(label),
                _spans=[dict(start=s["start"], end=s["end"]) for s in spans],
            )
        )
    return clean


def measure(model: Any, row: Json) -> Json:
    """Compare identical answer token slices under both literal prompts."""
    result: Json = {}
    tails = []
    for name, prefix in (
        ("cond", f"Context:\n{row['context']}\n\nQuestion:\n{row['question']}\n\nAnswer:\n"),
        ("uncond", f"Question:\n{row['question']}\n\nAnswer:\n"),
    ):
        start = model.tokenize(prefix.encode(), add_bos=False, special=False)
        tokens = model.tokenize((prefix + row["answer"]).encode(), add_bos=False, special=False)
        if len(tokens) > 1024 or tokens[: len(start)] != start or len(tokens) <= len(start):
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
    """Index candidate prose and inspect corpus rosters, never historical archives."""
    index: dict[str, set[str]] = {}
    for row in candidates:
        for field in ("context", "question", "answer"):
            for shingle in shingles(row[field]):
                index.setdefault(shingle, set()).add(row["context_sha256"])
    paths, authorities = [], set()
    for directory in sorted((root / "results/raw").glob("experiment_*")):
        parts = directory.name.split("_")
        if len(parts) > 2 and parts[1].isdigit() and 9738 <= int(parts[1]) <= 9964:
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
        shingle_words=12,
        scope="Candidate context/question/answer versus all retained V823-V840 corpus roster prose; pretraining exposure unknown",
    )


def admission(
    root: Path, sources: dict[str, Path], model_path: Path, factory: Any = None
) -> tuple[list[Json], Json, Json]:
    """Authenticate bytes before parsing; tokenize locally without inference."""
    import pyarrow as pa
    import pyarrow.compute as pc
    import pyarrow.parquet as pq

    progress("authentication before")
    refs, model_ref = {k: reference(p) for k, p in sources.items()}, reference(model_path)
    if (
        set(refs) != {"test", "train"}
        or any(refs[k]["sha256"] != SOURCE_SHA256[k] for k in refs)
        or model_ref["sha256"] != MODEL_SHA256
    ):
        raise ValueError("source/tokenizer authentication failed")
    candidates = []
    read_table: Any = pq.read_table
    equal: Any = getattr(pc, "equal")
    for split in ("test", "train"):
        table = read_table(
            sources[split],
            columns=["dataset", "context", "question", "answer", "labels", "metadata"],
        )
        table = table.append_column("_row_index", pa.array(range(table.num_rows)))
        candidates.extend(
            project(
                cast(
                    list[Json],
                    table.filter(equal(table["dataset"], "lettucedetect-acl")).to_pylist(),
                ),
                split,
            )
        )
    progress(f"authentication after candidates={len(candidates)} tokenizer_load before")
    model = load_tokenizer(model_path, factory)
    progress("tokenizer_load after tokenization before")
    clean = []
    excluded = dict(tokens=0, shingle_overlap=0, duplicate_context=0)
    seen: set[str] = set()
    try:
        for i, row in enumerate(candidates):
            try:
                measured = measure(model, row)
                if row["context_sha256"] in seen:
                    excluded["duplicate_context"] += 1
                else:
                    seen.add(row["context_sha256"])
                    clean.append(dict(row, **measured))
            except ValueError:
                excluded["tokens"] += 1
            if (i + 1) % 250 == 0:
                progress(f"tokenization checked={i + 1}/{len(candidates)} eligible={len(clean)}")
    finally:
        model.close()
    progress(f"tokenization after eligible={len(clean)} exposure before")
    inv = inventory(root, clean)
    blocked = set(inv["overlap_context_ids"])
    admitted = [r for r in clean if r["context_sha256"] not in blocked]
    excluded["shingle_overlap"] = len(clean) - len(admitted)
    inv.update(source_references=refs, model_reference=model_ref)
    progress(f"exposure after eligible={len(admitted)} exclusions={excluded}")
    return admitted, inv, excluded


def rank(row: Json) -> str:
    """A fresh seed domain fixes selection independently of source row order."""
    return hashlib.sha256(f"9966:rank:{row['context_sha256']}".encode()).hexdigest()


def partition(candidates: list[Json]) -> list[Json]:
    """Keep the entire eligible official holdout, then allocate balanced train pools."""
    official = [r for r in candidates if r["source_split"] == "test"]
    if len(official) != 78 or len({r["context_sha256"] for r in candidates}) != len(candidates):
        raise ValueError("official holdout or context independence drift")
    roles: dict[str, list[Json]] = {"TRAIN300": [], "CAL240": [], "TEST300": official.copy()}
    for label in (0, 1):
        pool = sorted(
            [r for r in candidates if r["source_split"] == "train" and r["_label"] == label],
            key=rank,
        )
        need = 150 - sum(r["_label"] == label for r in official)
        if not 0 <= need <= 150 or len(pool) < need + 270:
            raise ValueError("insufficient class pool")
        roles["TEST300"].extend(pool[:need])
        roles["TRAIN300"].extend(pool[need : need + 150])
        roles["CAL240"].extend(pool[need + 150 : need + 270])
    selected: list[Json] = []
    for role, rows in roles.items():
        selected.extend(dict(r, static_role=role) for r in sorted(rows, key=rank))
    return [dict(r, selection_order=i) for i, r in enumerate(selected)]


def public_rows(selected: list[Json]) -> list[Json]:
    """An explicit allowlist keeps source annotations and class strata private."""
    return [{k: r[k] for k in sorted(PUBLIC_FIELDS)} for r in selected]


def validate_public(rows: list[Json]) -> None:
    """Reject annotation leaks, context reuse, changed roles and invalid token slices."""
    if len(rows) != 840 or len({r["context_sha256"] for r in rows}) != 840:
        raise ValueError("public context independence drift")
    for i, row in enumerate(rows):
        if set(row) != PUBLIC_FIELDS:
            raise ValueError("public schema leaked annotation or changed fields")
        role = "TRAIN300" if i < 300 else "CAL240" if i < 540 else "TEST300"
        if (
            row["selection_order"] != i
            or row["static_role"] != role
            or (row["source_split"] == "test" and role != "TEST300")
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


def span_fraction(spans: list[Json], length: int) -> float:
    """Count the span union so overlapping source annotations cannot inflate coverage."""
    covered, end = 0, 0
    for span in sorted(spans, key=lambda s: s["start"]):
        covered += max(0, span["end"] - max(end, span["start"]))
        end = max(end, span["end"])
    return covered / length


def summarize(selected: list[Json], inv: Json, excluded: Json, eligible: int) -> Json:
    """Reduce sealed units rather than hand-entering headline counts or covariates."""
    labels = [r["_label"] for r in selected]
    return dict(
        cohort_size=len(selected),
        unique_context_count=len({r["context_sha256"] for r in selected}),
        split_counts=dict(Counter(r["static_role"] for r in selected)),
        class_counts=dict(hallu=sum(labels), faith=len(labels) - sum(labels)),
        split_class_counts={
            role: dict(
                hallu=sum(r["_label"] for r in selected if r["static_role"] == role),
                faith=sum(1 - r["_label"] for r in selected if r["static_role"] == role),
            )
            for role in ("TRAIN300", "CAL240", "TEST300")
        },
        eligible_candidate_count=eligible,
        excluded_counts=excluded,
        excluded_shingle_overlap_count=excluded["shingle_overlap"],
        prior_exposure_overlap_count=len(
            {r["context_sha256"] for r in selected} & set(inv["overlap_context_ids"])
        ),
        official_test_count=sum(r["source_split"] == "test" for r in selected),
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
    """Materialize only TEST300 annotations after the public role commitment."""
    return [
        dict(item_id=r["item_id"], label=r["_label"], character_spans=r["_spans"])
        for r in selected
        if r["static_role"] == "TEST300"
    ]


def blocked_summary(clean: list[Json], inv: Json, excluded: Json) -> Json:
    """Preserve measured eligibility without claiming that an unsealed cohort exists."""
    summary = summarize([dict(r, static_role="UNSEALED") for r in clean], inv, excluded, len(clean))
    return dict(
        summary,
        cohort_size=0,
        unique_context_count=0,
        split_counts={},
        class_counts=dict(hallu=0, faith=0),
        eligible_class_counts=summary["class_counts"],
        eligible_unique_context_count=summary["unique_context_count"],
        requested_cohort_size=840,
        requested_official_test_count=78,
        observed_eligible_official_test_count=sum(r["source_split"] == "test" for r in clean),
        official_test_count=0,
        public_roster_reference=None,
        evaluator_vault_reference=None,
        roles_sealed_before_label_access=False,
        evaluator_vault_unopened=True,
        blocking_reason="Pinned source eligibility does not reproduce the required 78 official test rows; no public roles or private evaluator vault were materialized",
        diagnostic_rows_scope="Eligible candidates only; UNSEALED means these rows are not a cohort",
    )


def build(
    root: Path, raw: Path, sources: dict[str, Path], model_path: Path, factory: Any = None
) -> Json:
    """Write public roles before exclusive evaluator creation, and never reopen labels."""
    clean, inv, excluded = admission(root, sources, model_path, factory)
    meta = envelope(inv["model_reference"])
    if sum(r["source_split"] == "test" for r in clean) != 78:
        progress("authority blocked official_test_count mismatch; no evaluator materialized")
        inv_ref = write_json(raw / "exposure_inventory.json", dict(meta, **inv))
        return dict(
            meta,
            **blocked_summary(clean, inv, excluded),
            root=str(root.resolve()),
            source_references=inv["source_references"],
            model_reference=inv["model_reference"],
            inventory_reference=inv_ref,
        )
    selected = partition(clean)
    rows = public_rows(selected)
    validate_public(rows)
    progress("public_seal before")
    public = write_json(raw / "public_roster.json", dict(meta, rows=rows))
    sealed_ns = time.monotonic_ns()
    seal = write_json(
        raw / "role_seal.json",
        dict(
            meta,
            public_roster_reference=public,
            roles_sealed_timestamp_ns=sealed_ns,
            seed=SEED,
            annotation_boundary="Source annotations used for balance; evaluator materialization follows role sealing",
        ),
    )
    progress("public_seal after evaluator_materialization before")
    materialized_ns = time.monotonic_ns()
    vault_metadata = dict(public_roster_sha256=public["sha256"], role_seal_sha256=seal["sha256"])
    vault = write_vault(
        raw / "evaluator_vault.json", dict(meta, **vault_metadata, rows=evaluator_rows(selected))
    )
    inv_ref = write_json(raw / "exposure_inventory.json", dict(meta, **inv))
    progress("evaluator_materialization after vault_unopened=true")
    return dict(
        meta,
        **summarize(selected, inv, excluded, len(clean)),
        root=str(root.resolve()),
        public_roster_reference=public,
        role_seal_reference=seal,
        evaluator_vault_reference=vault,
        inventory_reference=inv_ref,
        source_references=inv["source_references"],
        model_reference=inv["model_reference"],
        roles_sealed_timestamp_ns=sealed_ns,
        label_materialization_timestamp_ns=materialized_ns,
        roles_sealed_before_label_access=True,
        evaluator_vault_unopened=True,
        vault_metadata=vault_metadata,
        source_annotations_accessed_for_stratification=True,
        roles_sealed_before_label_access_scope="Evaluator vault creation/access only; trusted sampler reads source labels for validation and balance",
    )


def verify_work(work: Json, factory: Any = None) -> bool:
    """Replay source-derived public rows and private digests without opening the vault."""
    progress("cold_replay before")
    meta = envelope(work["model_reference"])
    if work.get("blocking_reason"):
        clean, inv, excluded = admission(
            Path(work["root"]),
            {k: Path(v["path"]) for k, v in work["source_references"].items()},
            Path(work["model_reference"]["path"]),
            factory,
        )
        if any(
            work[k] != v for k, v in dict(meta, **blocked_summary(clean, inv, excluded)).items()
        ) or dict(meta, **inv) != read_reference(work["inventory_reference"]):
            raise ValueError("blocked eligibility replay drift")
        progress("cold_replay after reproduced_blocked_eligibility=true vault_materialized=false")
        return True
    rows = read_reference(work["public_roster_reference"])["rows"]
    validate_public(rows)
    seal = read_reference(work["role_seal_reference"])
    if (
        any(work[k] != v for k, v in meta.items())
        or not work["roles_sealed_before_label_access"]
        or not work["evaluator_vault_unopened"]
        or not (
            seal["roles_sealed_timestamp_ns"]
            == work["roles_sealed_timestamp_ns"]
            < work["label_materialization_timestamp_ns"]
        )
        or seal["public_roster_reference"] != work["public_roster_reference"]
    ):
        raise ValueError("public seal or tokenizer provenance drift")
    clean, inv, excluded = admission(
        Path(work["root"]),
        {k: Path(v["path"]) for k, v in work["source_references"].items()},
        Path(work["model_reference"]["path"]),
        factory,
    )
    selected = partition(clean)
    if (
        rows != public_rows(selected)
        or dict(meta, **inv) != read_reference(work["inventory_reference"])
        or any(work[k] != v for k, v in summarize(selected, inv, excluded, len(clean)).items())
    ):
        raise ValueError("replayed reduction drift")
    metadata = dict(
        public_roster_sha256=work["public_roster_reference"]["sha256"],
        role_seal_sha256=work["role_seal_reference"]["sha256"],
    )
    blob = vault_blob(dict(meta, **metadata, rows=evaluator_rows(selected)))
    ref = work["evaluator_vault_reference"]
    stat = Path(ref["path"]).stat()
    if (
        metadata != work["vault_metadata"]
        or ref["sha256"] != "sha256:" + hashlib.sha256(blob).hexdigest()
        or stat.st_size != len(blob)
        or stat.st_mode & 0o222
    ):
        raise ValueError("private evaluator vault drift")
    progress(
        "cold_replay after identical_roster_and_expected_vault_digest=true vault_unopened=true"
    )
    return True
