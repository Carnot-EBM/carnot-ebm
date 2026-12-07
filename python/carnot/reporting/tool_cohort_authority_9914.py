"""Seal tool-output items with independent SWE instances and private source taxonomy.

Only the trusted sampler reads source annotations. Public roles and protocol are
sealed before evaluator materialization, so downstream models cannot read labels.
"""

from __future__ import annotations

from collections import Counter
import hashlib
import json
from pathlib import Path
import time
from typing import Any, cast

from carnot.reporting import fever_gold_cohort_authority_9830 as f
from carnot.reporting import halueval_general_cohort_9763 as g
from carnot.reporting import readme_cohort_authority_9901 as previous
from carnot.reporting import summ_cohort_authority_9888 as prior

Json = dict[str, Any]
ROOT, MODEL, MODEL_SHA256 = g.ROOT, g.MODEL, g.MODEL_SHA256
SOURCES = dict(train=previous.SOURCES["train"])
SOURCE_SHA256 = previous.SOURCE_SHA256["train"]
SEED, GATE_POLICY = 9914, "current_milestone_only_v1"
PRIOR = (*previous.PRIOR, 9901)
TERTILES = previous.TERTILES
PUBLIC_FIELDS = previous.PUBLIC_FIELDS | {"instance_id"}
CATEGORIES = {"unsupported_addition", "fabricated_reference", "contradiction"}
SUBCATEGORIES = {"claim", "value", "identifier", "section", "behavior", "numerical"}
TOOLS = {
    "python",
    "grep",
    "test_output",
    "read_file",
    "git_log",
    "coverage",
    "lint_output",
    "ls",
    "build_output",
    "curl",
    "type_check",
    "git_diff",
    "git_blame",
    "pip_install",
}
measure = previous.measure


def progress(phase: str) -> None:
    """Flush boundaries to make real work visible to the supervising process."""
    print(f"[exp9914] {phase}", flush=True)


def cached_rows(source: Path) -> list[Json]:
    """Retain parquet row identity before filtering the pinned dataset."""
    import pyarrow as pa
    import pyarrow.compute as pc
    import pyarrow.parquet as pq

    read_table: Any = pq.read_table
    equal: Any = getattr(pc, "equal")
    table = read_table(
        source,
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
    return cast(
        list[Json], table.filter(equal(table["dataset"], "lettucedetect-tool-output")).to_pylist()
    )


def project(rows: list[Json], split: str) -> list[Json]:
    """Check character offsets in decoded Unicode while preserving source taxonomy."""
    clean = []
    for i, raw in enumerate(rows):
        if raw.get("dataset") != "lettucedetect-tool-output" or not all(
            isinstance(raw.get(k), str) and raw[k].strip()
            for k in ("context", "question", "answer")
        ):
            continue
        try:
            for k in ("context", "question", "answer"):
                raw[k].encode("utf-8", errors="strict")
            meta = json.loads(raw["metadata"])
            label, instance, tool = meta["is_hallucinated"], meta["instance_id"], meta["tool_type"]
            spans = raw["labels"]
            if (
                type(label) is not bool
                or not isinstance(instance, str)
                or not instance.strip()
                or not isinstance(tool, str)
                or not tool.strip()
                or not isinstance(spans, list)
                or label != bool(spans)
            ):
                continue
            category, subcategory = raw["category"], raw["subcategory"]
            if (label and (category not in CATEGORIES or subcategory not in SUBCATEGORIES)) or (
                not label and (category is not None or subcategory is not None)
            ):
                continue
            if any(
                not isinstance(s, dict)
                or type(s.get("start")) is not int
                or type(s.get("end")) is not int
                or not 0 <= s["start"] < s["end"] <= len(raw["answer"])
                or s.get("category") != category
                or s.get("subcategory") != subcategory
                or s.get("label") != category
                for s in spans
            ):
                continue
        except (ValueError, KeyError, TypeError, UnicodeError):
            continue
        sid = str(raw.get("_row_index", i))
        clean.append(
            dict(
                item_id=f"lettucedetect-tool-output:{split}:{sid}",
                source_row_id=sid,
                source_split=split,
                instance_id=instance,
                context_sha256=prior.document_hash(raw["context"]),
                **{k: raw[k] for k in ("context", "question", "answer")},
                _label=int(label),
                _spans=[dict(s) for s in spans],
                _category=category,
                _subcategory=subcategory,
                _tool_type=tool,
            )
        )
    return clean


def rank(row: Json) -> str:
    """Resolve alternative source rows using a fresh deterministic hash domain."""
    return hashlib.sha256(
        f"9914:rank:{row['context_sha256']}:{row['source_row_id']}".encode()
    ).hexdigest()


def inventory(root: Path, candidates: list[Json]) -> Json:
    """Index candidate prose only, then stream historical public prose through it."""
    index: dict[str, set[str]] = {}
    for row in candidates:
        for field in ("context", "question", "answer"):
            for shingle in g.shingles(row[field]):
                index.setdefault(shingle, set()).add(row["context_sha256"])
    hits: set[str] = set()
    files = []
    heartbeat = time.monotonic()

    def visit(value: Any, field: str = "") -> None:
        if isinstance(value, dict):
            for key, child in value.items():
                if not key.startswith("tokens_"):
                    visit(child, key)
        elif isinstance(value, list):
            if value and not isinstance(value[0], (int, float)):
                for child in value:
                    visit(child, field)
        elif isinstance(value, str) and field in prior.PROSE | {"context", "question", "answer"}:
            for shingle in g.shingles(value):
                hits.update(index.get(shingle, ()))

    paths_by_exp: dict[int, list[Path]] = {exp: [] for exp in PRIOR}
    for directory in sorted((root / "results/raw").glob("experiment_*")):
        parts = directory.name.split("_")
        if len(parts) > 2 and parts[1].isdigit() and 9738 <= int(parts[1]) <= 9901:
            retained = sorted(directory.rglob("public_roster.json"))
            if retained:
                paths_by_exp.setdefault(int(parts[1]), []).extend(retained)
    for exp, paths in sorted(paths_by_exp.items()):
        if not paths:
            raise ValueError(f"missing prior cohort {exp}")
        for path in paths:
            ref = g.reference(path)
            visit(g.read_reference(ref))
            files.append(ref)
            if time.monotonic() - heartbeat >= 30:
                progress(f"exposure heartbeat files={len(files)}")
                heartbeat = time.monotonic()
        progress(f"exposure prior={exp} overlapping_contexts={len(hits)}")
    return dict(
        files=files,
        files_checked=len(files),
        prior_experiments=sorted(paths_by_exp),
        required_authority_experiments=list(PRIOR),
        overlap_context_ids=sorted(hits),
        shingle_words=12,
        indexed_candidate_contexts=len(candidates),
        scope="All candidate context/question/answer versus all prior public roster prose; unknown pretraining exposure",
    )


def admission(
    root: Path, sources: dict[str, Path], model_path: Path, factory: Any = None
) -> tuple[list[Json], Json, Json]:
    """Authenticate before parsing and close the metadata tokenizer on every exit."""
    progress("authentication before")
    if (
        set(sources) != {"train"}
        or g.reference(sources["train"])["sha256"] != SOURCE_SHA256
        or g.reference(model_path)["sha256"] != MODEL_SHA256
    ):
        raise ValueError("source/tokenizer authentication failed")
    progress("authentication after parquet_read before")
    candidates = project(cached_rows(sources["train"]), "train")
    progress(f"parquet_read after candidates={len(candidates)} tokenizer_load before")
    model = g.load_tokenizer(model_path, factory)
    progress("tokenizer_load after tokenization before")
    clean = []
    excluded = dict(tokens=0, exposure=0)
    heartbeat = time.monotonic()
    try:
        for i, row in enumerate(candidates):
            try:
                clean.append(dict(row, **measure(model, row)))
            except ValueError:
                excluded["tokens"] += 1
            if time.monotonic() - heartbeat >= 30:
                progress(
                    f"tokenization heartbeat checked={i + 1}/{len(candidates)} eligible={len(clean)}"
                )
                heartbeat = time.monotonic()
    finally:
        model.close()
    progress(f"tokenization after eligible={len(clean)} exposure_scan before")
    inv = inventory(root, clean)
    blocked = {r["instance_id"] for r in clean if r["context_sha256"] in inv["overlap_context_ids"]}
    admitted = [r for r in clean if r["instance_id"] not in blocked]
    excluded["exposure"] = len(clean) - len(admitted)
    progress(f"exposure_scan after admitted={len(admitted)} excluded={excluded}")
    return admitted, inv, excluded


def partition(candidates: list[Json]) -> list[Json]:
    """Choose one row per instance before label-independent length stratification."""
    unique, seen_instances, seen_contexts = [], set(), set()
    for row in sorted(candidates, key=rank):
        if row["instance_id"] in seen_instances or row["context_sha256"] in seen_contexts:
            continue
        seen_instances.add(row["instance_id"])
        seen_contexts.add(row["context_sha256"])
        unique.append(row)
    ordered = sorted(unique, key=lambda r: (r["answer_token_count"], rank(r)))
    buckets: dict[tuple[int, str], list[Json]] = {}
    for j, tertile in enumerate(TERTILES):
        group = ordered[j * len(ordered) // 3 : (j + 1) * len(ordered) // 3]
        for label in (0, 1):
            buckets[label, tertile] = sorted(
                [dict(r, answer_length_tertile=tertile) for r in group if r["_label"] == label],
                key=rank,
            )
    if any(len(rows) < 150 for rows in buckets.values()):
        raise ValueError(
            f"insufficient instance/class/length strata: {[(k, len(v)) for k, v in buckets.items()]}"
        )
    selected = []
    for block in range(12):
        selected.extend(
            sorted(
                [
                    dict(r, static_role="TRAIN360")
                    for label in (0, 1)
                    for tertile in TERTILES
                    for r in buckets[label, tertile][block * 5 : (block + 1) * 5]
                ],
                key=rank,
            )
        )
    for role, begin, end in [("CAL240", 60, 100), ("TEST300", 100, 150)]:
        selected.extend(
            sorted(
                [
                    dict(r, static_role=role)
                    for label in (0, 1)
                    for tertile in TERTILES
                    for r in buckets[label, tertile][begin:end]
                ],
                key=rank,
            )
        )
    return [
        dict(
            r,
            selection_order=i,
            shard="ABC"[i // 300],
            stream_order=i if i < 360 else None,
            stream_block=i // 30 if i < 360 else None,
        )
        for i, r in enumerate(selected)
    ]


def protocol() -> Json:
    """Freeze item and localization analyses before any evaluator label release."""
    plan = previous.protocol()
    plan.update(
        seed=SEED,
        item_arms=[
            "localized_contrastive_energy",
            "probability_length_rich",
            "combined_rich",
            "legacy_raw_energy",
            "energy_donor",
            "length_only",
            "kan_tsl_energy",
            "svgp_kan_energy",
            "readme_localized_transfer",
            "readme_combined_transfer",
            "summ_transfer",
            "gsmplus_transfer",
            "prmbench_transfer",
            "fever_transfer",
            "qa_transfer",
            "dialogue_transfer",
            "general_transfer",
        ],
        transfer_authorities=[9907, 9894, 9881, 9868, 9838, 9825, 9812, 9799],
        selection=dict(
            rank="ascending SHA256(9914:rank:<context_sha256>:<source_row_id>)",
            identity="one SWE instance_id and normalized context per entire cohort",
            tertiles="After rank-first instance/context admission; label-independent ascending answer_token_count and rank ties; floor(j*N/3)",
            train="First 60 per class/tertile, twelve rank-ordered blocks of five",
            cal="Next 40 per class/tertile",
            test="Next 50 per class/tertile",
            roles="0:360 TRAIN360;360:600 CAL240;600:900 TEST300; all from pinned train parquet",
        ),
        ds_cp=dict(
            citation="2510.05566",
            diagnostic_only=True,
            plan="TRAIN-only score/threshold family; pure CAL240 covariate-proximity reweighted diagnostic; frozen TEST300; report assumptions",
        ),
    )
    plan["annotation_boundary"] = dict(
        source_annotations_accessed_for_stratification=True,
        roles_sealed_before_label_access_scope="Evaluator materialization only; trusted source sampling inspects annotations; no model sees labels",
        evaluator_release="Evaluator only after all feature/head/threshold commitments; no feedback to consumers",
    )
    plan["localization"].update(
        citations=["2607.00895", "2608.18115"],
        feature_count=6,
        energy_features=[
            "delta_E_tok_ctx_t",
            "delta_M_ctx_t",
            "delta_D_ctx_t",
            "local_w5_mean_delta_E_tok_ctx_t",
            "local_w5_max_delta_E_tok_ctx_t",
            "within_item_z_delta_E_tok_ctx_t",
        ],
        probability_features=[
            "nll_cond_t",
            "entropy_cond_t",
            "local_w5_mean_nll_cond_t",
            "local_w5_max_nll_cond_t",
            "within_item_z_nll_cond_t",
            "local_w5_mean_entropy_cond_t",
        ],
        heads=[
            "token_contrastive_energy_temporal",
            "token_prob_entropy_temporal",
            "token_combined_temporal",
            "legacy_token_contrastive_energy",
        ],
        temporal_window_size=5,
        symmetry="Centered five-token windows clipped to answer; population z-scores, zero for constant items; same transformations for energy and probability",
        combined="All twelve features; legacy ablation only delta_E_tok_ctx_t and delta_M_ctx_t",
        extra_gpu_forward_passes=0,
        fitting="TRAIN360 only; freeze six-feature head and window aggregation before CAL240 and TEST300",
    )
    plan["pure_cal240"]["fst_cp"]["alpha"] = 0.10
    plan["citeguard"].update(
        families=[
            "pooled-window BH",
            "pooled-window e-BH",
            "within-document BH",
            "within-document e-BH",
        ],
        windows="Frozen nonoverlapping 8-answer-token windows; retain final short window",
        e_values="TRAIN-frozen nonnegative p-to-e calibration with null expectation <=1; report validity assumptions",
        multiplicity="Report pooled and within-document families separately; BH requires independence/PRDS; e-BH permits dependent valid e-values",
        calibration="Pooled faithful CAL240 window scores; within-document family_size=W_doc; retain V836 per-item-max as separate diagnostic; no token independence/exchangeability claim",
    )
    return plan


def target_model(ref: Json) -> Json:
    """Distinguish authenticated vocabulary metadata from model inference."""
    return previous.target_model(ref) | dict(sha256=MODEL_SHA256)


def public_rows(selected: list[Json]) -> list[Json]:
    """An explicit allowlist prevents new source metadata from escaping later."""
    return [{k: r[k] for k in sorted(PUBLIC_FIELDS)} for r in selected]


def labels(selected: list[Json]) -> list[Json]:
    """Preserve source taxonomy and character offsets only for the evaluator."""
    return [
        dict(
            item_id=r["item_id"],
            label=r["_label"],
            character_spans=r["_spans"],
            category=r["_category"],
            subcategory=r["_subcategory"],
            tool_type=r["_tool_type"],
        )
        for r in selected
    ]


def validate_public(rows: list[Json]) -> None:
    """Reject leaked annotation fields, repeated instances and invalid prompt slices."""
    if any(set(r) != PUBLIC_FIELDS for r in rows):
        raise ValueError("public schema leakage")
    if not (
        len(rows)
        == len({r["instance_id"] for r in rows})
        == len({r["context_sha256"] for r in rows})
        == len({r["item_id"] for r in rows})
        == 900
    ):
        raise ValueError("public independence drift")
    for i, r in enumerate(rows):
        if (
            r["selection_order"] != i
            or r["static_role"] != ("TRAIN360" if i < 360 else "CAL240" if i < 600 else "TEST300")
            or r["source_split"] != "train"
            or r["shard"] != "ABC"[i // 300]
            or r["stream_order"] != (i if i < 360 else None)
            or r["stream_block"] != (i // 30 if i < 360 else None)
        ):
            raise ValueError("public role drift")
        a, b = r["answer_start"], r["answer_start_uncond"]
        if not (
            0 < a < r["answer_end"] == len(r["tokens_cond"]) == r["total_tokens_cond"] <= 512
            and 0
            < b
            < r["answer_end_uncond"]
            == len(r["tokens_uncond"])
            == r["total_tokens_uncond"]
            <= 512
            and r["tokens_cond"][a:] == r["tokens_uncond"][b:]
            and len(r["tokens_cond"]) - a == r["answer_token_count"]
        ):
            raise ValueError("public token drift")


def reductions(rows: list[Json], inv: Json) -> Json:
    """Reduce sealed public units so headline counts have a single authority."""
    return dict(
        item_count=len(rows),
        unique_instance_id_count=len({r["instance_id"] for r in rows}),
        unique_context_count=len({r["context_sha256"] for r in rows}),
        split_counts=dict(Counter(r["static_role"] for r in rows)),
        train_count=360,
        cal_count=240,
        test_count=300,
        max_total_tokens=max(r[f"total_tokens_{k}"] for r in rows for k in ("cond", "uncond")),
        exposure_overlap_count=len(
            {r["context_sha256"] for r in rows} & set(inv["overlap_context_ids"])
        ),
        public_roster_contains_no_labels_or_taxonomy=all(set(r) == PUBLIC_FIELDS for r in rows),
        rows=[
            dict(
                unit_id=r["item_id"],
                total_tokens_cond=r["total_tokens_cond"],
                total_tokens_uncond=r["total_tokens_uncond"],
            )
            for r in rows
        ],
        per_unit_rows=[
            dict(
                unit_id=r["item_id"],
                static_role=r["static_role"],
                shard=r["shard"],
                answer_length_tertile=r["answer_length_tertile"],
            )
            for r in rows
        ],
    )


def build(
    root: Path, raw: Path, sources: dict[str, Path], model_path: Path, factory: Any = None
) -> Json:
    """Seal roles before exclusive evaluator creation; never reopen retained labels."""
    clean, inv, excluded = admission(root, sources, model_path, factory)
    selected = partition(clean)
    rows = public_rows(selected)
    validate_public(rows)
    progress("vault_sealing before")
    refs = dict(
        public_roster_reference=g.write_json(raw / "public_roster.json", dict(rows=rows)),
        protocol_reference=g.write_json(raw / "protocol.json", protocol()),
    )
    sealed_ns = time.monotonic_ns()
    refs["role_seal_reference"] = g.write_json(
        raw / "role_seal.json", dict(refs, roles_sealed_timestamp_ns=sealed_ns)
    )
    for shard in "ABC":
        refs[f"shard_{shard}_reference"] = g.write_json(
            raw / f"shard_{shard}.json", dict(rows=[r for r in rows if r["shard"] == shard])
        )
    materialized_ns = time.monotonic_ns()
    metadata = dict(
        public_roster_sha256=refs["public_roster_reference"]["sha256"],
        protocol_sha256=refs["protocol_reference"]["sha256"],
    )
    refs["evaluator_labels_reference"] = f.write_vault(
        raw / "evaluator_labels.json", dict(metadata, rows=labels(selected))
    )
    refs["vault_sidecar_reference"] = g.write_json(
        raw / "evaluator_labels.sha256.json", refs["evaluator_labels_reference"]
    )
    Path(refs["vault_sidecar_reference"]["path"]).chmod(0o400)
    refs["inventory_reference"] = g.write_json(raw / "exposure_inventory.json", inv)
    progress("vault_sealing after evaluator_vault_unopened=true")
    model_ref = g.reference(model_path)
    return dict(
        refs,
        **reductions(rows, inv),
        root=str(root.resolve()),
        source_references={k: g.reference(p) for k, p in sources.items()},
        model_reference=model_ref,
        target_model=target_model(model_ref),
        excluded_counts=excluded,
        eligible_train_count=len(clean),
        roles_sealed_timestamp_ns=sealed_ns,
        label_materialization_timestamp_ns=materialized_ns,
        roles_sealed_before_label_access=sealed_ns < materialized_ns,
        roles_sealed_before_label_access_scope=protocol()["annotation_boundary"][
            "roles_sealed_before_label_access_scope"
        ],
        source_annotations_accessed_for_stratification=True,
        evaluator_labels_unopened=True,
        vault_preserves_taxonomy_and_spans=True,
        vault_metadata=metadata,
        gate_policy=GATE_POLICY,
    )


def verify_work(work: Json, factory: Any = None) -> bool:
    """Reconstruct public data and private digests without opening retained labels."""
    progress("cold_replay before")
    rows = g.read_reference(work["public_roster_reference"])["rows"]
    validate_public(rows)
    if g.read_reference(work["protocol_reference"]) != protocol() or work[
        "target_model"
    ] != target_model(work["model_reference"]):
        raise ValueError("protocol/tokenizer drift")
    seal = g.read_reference(work["role_seal_reference"])
    if not (
        seal["roles_sealed_timestamp_ns"]
        == work["roles_sealed_timestamp_ns"]
        < work["label_materialization_timestamp_ns"]
        and all(seal[k] == work[k] for k in ("public_roster_reference", "protocol_reference"))
    ):
        raise ValueError("role seal chronology drift")
    sources = {k: Path(ref["path"]) for k, ref in work["source_references"].items()}
    clean, inv, excluded = admission(
        Path(work["root"]), sources, Path(work["model_reference"]["path"]), factory
    )
    selected = partition(clean)
    if (
        rows != public_rows(selected)
        or inv != g.read_reference(work["inventory_reference"])
        or excluded != work["excluded_counts"]
        or any(work[k] != v for k, v in reductions(rows, inv).items())
        or not all(
            work[k]
            for k in (
                "vault_preserves_taxonomy_and_spans",
                "evaluator_labels_unopened",
                "roles_sealed_before_label_access",
                "source_annotations_accessed_for_stratification",
            )
        )
    ):
        raise ValueError("replayed reduction drift")
    for shard in "ABC":
        if g.read_reference(work[f"shard_{shard}_reference"])["rows"] != [
            r for r in rows if r["shard"] == shard
        ]:
            raise ValueError("public shard drift")
    metadata = dict(
        public_roster_sha256=work["public_roster_reference"]["sha256"],
        protocol_sha256=work["protocol_reference"]["sha256"],
    )
    blob = f.vault_blob(dict(metadata, rows=labels(selected)))
    ref = work["evaluator_labels_reference"]
    stat = Path(ref["path"]).stat()
    sidecar = Path(work["vault_sidecar_reference"]["path"])
    if (
        work["vault_metadata"] != metadata
        or ref["sha256"] != "sha256:" + hashlib.sha256(blob).hexdigest()
        or g.read_reference(work["vault_sidecar_reference"]) != ref
        or stat.st_size != len(blob)
        or stat.st_mode & 0o222
        or sidecar.stat().st_mode & 0o222
    ):
        raise ValueError("private evaluator vault drift")
    progress("cold_replay after identical_roster_protocol_vault_hashes=true vault_unopened=true")
    return True
