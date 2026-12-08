"""Seal ACL roles with range-checked official retention and no evaluator exposure.

The source sampler reads labels for eligibility and balance. Public consumers
receive only prose and sealed roles; the evaluator vault is written afterwards.
"""

from __future__ import annotations

import hashlib
from pathlib import Path
import time
from typing import Any

from carnot.reporting.acl_cohort_authority_9966 import (
    admission,
    evaluator_rows,
    public_rows,
    summarize,
    target_model,
    validate_public,
)
from carnot.reporting.fever_gold_cohort_authority_9830 import vault_blob, write_vault
from carnot.reporting.halueval_general_cohort_9763 import read_reference, write_json

Json = dict[str, Any]
SEED, GATE_POLICY = 9980, "current_milestone_only_v1"
MIN_OFFICIAL, MAX_OFFICIAL = 75, 150


def progress(phase: str) -> None:
    """Flush phase boundaries so the supervisor can observe ongoing work."""
    print(f"[exp9980] {phase}", flush=True)


def identity() -> Json:
    """Bind every artifact to this task instead of a copied historical identity."""
    return dict(experiment_id=9980, task_id="exp9980-acl-cohort-authority", milestone="2026.12.842")


def envelope(ref: Json) -> Json:
    """Carry tokenizer provenance on every owned data artifact."""
    return dict(
        **identity(),
        gate_policy=GATE_POLICY,
        target_model=target_model(ref),
        MODEL_SPECS=[],
        inference_substrate_class="no_model_load",
        verifier_is_oracle=False,
    )


def rank(row: Json) -> str:
    """A fresh seed domain fixes selection independently of source row order."""
    return hashlib.sha256(f"9980:rank:{row['context_sha256']}".encode()).hexdigest()


def partition(candidates: list[Json]) -> list[Json]:
    """Keep the entire eligible official holdout, then allocate balanced train pools."""
    official = [r for r in candidates if r["source_split"] == "test"]
    if not MIN_OFFICIAL <= len(official) <= MAX_OFFICIAL or len(
        {r["context_sha256"] for r in candidates}
    ) != len(candidates):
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


def build(
    root: Path, raw: Path, sources: dict[str, Path], model_path: Path, factory: Any = None
) -> Json:
    """Write public roles before exclusive evaluator creation, and never reopen labels."""
    clean, inv, excluded = admission(root, sources, model_path, factory)
    meta = envelope(inv["model_reference"])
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
        min_official_test_count=MIN_OFFICIAL,
        max_official_test_count=MAX_OFFICIAL,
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
    rows = read_reference(work["public_roster_reference"])["rows"]
    validate_public(rows)
    seal = read_reference(work["role_seal_reference"])
    if (
        any(work[k] != v for k, v in meta.items())
        or work["min_official_test_count"] != MIN_OFFICIAL
        or work["max_official_test_count"] != MAX_OFFICIAL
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
