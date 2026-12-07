"""Seal a balanced README corpus without exposing source annotations to consumers.

Source annotations are necessary for valid spans and balanced sampling. Only this
trusted authority sees them; the public roster has an explicit allowlist, and the
separate evaluator vault is created after role and protocol seals and never read.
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
from carnot.reporting import summ_cohort_authority_9888 as prior

Json = dict[str, Any]
ROOT, MODEL, MODEL_SHA256 = g.ROOT, g.MODEL, g.MODEL_SHA256
CACHE = (
    Path.home()
    / ".cache/carnot/lettucedetect-code-hallucination/866a7c5392c3cf87e4fbc2b3808815d524f54331/data"
)
SOURCES = dict(
    train=CACHE / "train-00000-of-00003.parquet", test=CACHE / "test-00000-of-00001.parquet"
)
SOURCE_SHA256 = dict(
    train="sha256:a96134e12a283527daf507aa8635d30e0d53bb4b4fc1435e1513435c989fd534",
    test="sha256:b0c28111ce1dfe21a3d8082438b561c7001cd8e5406cf5c1c3b48aa156524572",
)
SEED, GATE_POLICY = 9901, "current_milestone_only_v1"
PRIOR = (9738, 9750, 9763, 9794, 9804, 9817, 9830, 9843, 9862, 9875, 9888)
TERTILES = ("short", "medium", "long")
PUBLIC_FIELDS = {
    "item_id",
    "source_row_id",
    "source_split",
    "context_sha256",
    "context",
    "question",
    "answer",
    "answer_length_tertile",
    "selection_order",
    "static_role",
    "shard",
    "stream_order",
    "stream_block",
    *prior.TOKEN_FIELDS,
}


def progress(phase: str) -> None:
    """Flush boundaries so a supervisor can distinguish real work from a stall."""
    print(f"[exp9901] {phase}", flush=True)


def cached_rows(source: Path) -> list[Json]:
    """Read only local parquet bytes and preserve original source row identities."""
    import pyarrow as pa
    import pyarrow.compute as pc
    import pyarrow.parquet as pq

    read_table: Any = pq.read_table
    equal: Any = getattr(pc, "equal")
    table = read_table(
        source, columns=["dataset", "context", "question", "answer", "labels", "metadata"]
    )
    table = table.append_column("_row_index", pa.array(range(table.num_rows)))
    return cast(
        list[Json], table.filter(equal(table["dataset"], "lettucedetect-readme")).to_pylist()
    )


def project(rows: list[Json], split: str) -> list[Json]:
    """Validate source annotations privately; malformed or duplicate contexts cannot vote twice."""
    clean, seen = [], set()
    for i, raw in enumerate(rows):
        if raw.get("dataset") != "lettucedetect-readme" or not all(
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
            metadata = json.loads(raw["metadata"])
            label = metadata["is_hallucinated"]
            if type(label) is not bool or label != bool(spans):
                continue
        except (ValueError, KeyError, TypeError):
            continue
        identity = prior.document_hash(raw["context"])
        if identity in seen:
            continue
        seen.add(identity)
        sid = str(raw.get("_row_index", i))
        clean.append(
            dict(
                item_id=f"lettucedetect-readme:{split}:{sid}",
                source_row_id=sid,
                source_split=split,
                context_sha256=identity,
                **{k: raw[k] for k in ("context", "question", "answer")},
                _label=int(label),
                _spans=[dict(start=s["start"], end=s["end"]) for s in spans],
            )
        )
    return clean


def rank(row: Json) -> str:
    """A fresh hash domain prevents historical selection order from carrying forward."""
    return hashlib.sha256(f"9901:rank:{row['context_sha256']}".encode()).hexdigest()


def measure(model: Any, row: Json) -> Json:
    """Require identical answer tokens so contrastive scores compare the same text."""
    result: Json = {}
    tails = []
    for name, prefix in [
        ("cond", f"Context:\n{row['context']}\n\nQuestion:\n{row['question']}\n\nAnswer:\n"),
        ("uncond", f"Question:\n{row['question']}\n\nAnswer:\n"),
    ]:
        start = model.tokenize(prefix.encode(), add_bos=False, special=False)
        tokens = model.tokenize((prefix + row["answer"]).encode(), add_bos=False, special=False)
        if len(tokens) > 512:
            raise ValueError("prompt exceeds token budget")
        if tokens[: len(start)] != start or not tokens[len(start) :]:
            raise ValueError("answer boundary merged or empty")
        suffix = "_uncond" if name == "uncond" else ""
        result.update(
            {
                f"tokens_{name}": tokens,
                f"total_tokens_{name}": len(tokens),
                "answer_start" + suffix: len(start),
                "answer_end" + suffix: len(tokens),
            }
        )
        tails.append(tokens[len(start) :])
    if tails[0] != tails[1]:
        raise ValueError("answer boundary mismatch")
    return dict(result, answer_token_count=len(tails[0]))


def inventory(root: Path, candidates: list[Json], test_contexts: list[str]) -> Json:
    """Index only candidate shingles, then stream prior prose through that bounded index."""
    index: dict[str, set[str]] = {}
    for row in candidates:
        for shingle in g.shingles(row["context"]):
            index.setdefault(shingle, set()).add(row["context_sha256"])
    hits: set[str] = set()
    cross: set[str] = set()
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
        elif isinstance(value, str) and field in prior.PROSE | {"context", "answer"}:
            for shingle in g.shingles(value):
                hits.update(index.get(shingle, ()))

    for exp in PRIOR:
        paths = sorted((root / "results/raw").glob(f"experiment_{exp}_*/**/public_roster.json"))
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
    test_ids = {prior.document_hash(ctx) for ctx in test_contexts}
    for ctx in test_contexts:
        for shingle in g.shingles(ctx):
            cross.update(index.get(shingle, ()))
        if time.monotonic() - heartbeat >= 30:
            progress("cross_split exposure heartbeat")
            heartbeat = time.monotonic()
    train_ids = {r["context_sha256"] for r in candidates if r["source_split"] == "train"}
    return dict(
        files=files,
        files_checked=len(files),
        prior_experiments=list(PRIOR),
        overlap_context_ids=sorted(hits),
        cross_split_context_ids=sorted(train_ids & (cross | test_ids)),
        shingle_words=12,
        indexed_candidate_contexts=len(candidates),
        scope="Eligible context shingles versus prior public prose and all official test contexts; unknown pretraining exposure",
    )


def admission(
    root: Path, sources: dict[str, Path], model_path: Path, factory: Any = None
) -> tuple[list[Json], Json, Json]:
    """Authenticate before parsing; token work and exposure indexes stay corpus bounded."""
    progress("authentication before")
    if (
        any(g.reference(p)["sha256"] != SOURCE_SHA256[k] for k, p in sources.items())
        or g.reference(model_path)["sha256"] != MODEL_SHA256
    ):
        raise ValueError("source/tokenizer authentication failed")
    progress("authentication after parquet_scanning before")
    raw = {k: cached_rows(p) for k, p in sources.items()}
    test_contexts = [r["context"] for r in raw["test"] if isinstance(r.get("context"), str)]
    candidates = [r for k in ("train", "test") for r in project(raw[k], k)]
    progress(f"parquet_scanning after unique_candidates={len(candidates)} tokenizer_load before")
    model = g.load_tokenizer(model_path, factory)
    progress("tokenizer_load after tokenization before")
    clean = []
    excluded = dict(tokens=0, exposure=0, cross_split=0)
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
    progress(f"tokenization after eligible={len(clean)} exposure_check before")
    inv = inventory(root, clean, test_contexts)
    blocked, cross = set(inv["overlap_context_ids"]), set(inv["cross_split_context_ids"])
    admitted = []
    for row in clean:
        if row["context_sha256"] in blocked:
            excluded["exposure"] += 1
        elif row["source_split"] == "train" and row["context_sha256"] in cross:
            excluded["cross_split"] += 1
        else:
            admitted.append(row)
    progress(f"exposure_check after admitted={len(admitted)} exclusions={excluded}")
    return admitted, inv, excluded


def partition(candidates: list[Json]) -> list[Json]:
    """Private stratification guarantees class balance without encoding labels in row order."""
    buckets: dict[tuple[str, int, str], list[Json]] = {}
    for split in ("train", "test"):
        ordered = sorted(
            [r for r in candidates if r["source_split"] == split],
            key=lambda r: (r["answer_token_count"], rank(r)),
        )
        for j, tertile in enumerate(TERTILES):
            group = ordered[j * len(ordered) // 3 : (j + 1) * len(ordered) // 3]
            for label in (0, 1):
                buckets[split, label, tertile] = sorted(
                    [dict(r, answer_length_tertile=tertile) for r in group if r["_label"] == label],
                    key=rank,
                )
    if any(len(rows) < (100 if key[0] == "train" else 50) for key, rows in buckets.items()):
        raise ValueError("insufficient source/class/length strata")
    selected = []
    # Five rows per class/tertile in every stream block preserve balance at shard boundaries.
    for block in range(12):
        selected.extend(
            sorted(
                [
                    dict(r, static_role="TRAIN360")
                    for label in (0, 1)
                    for tertile in TERTILES
                    for r in buckets["train", label, tertile][block * 5 : (block + 1) * 5]
                ],
                key=rank,
            )
        )
    for role, split, begin, end in [("CAL240", "train", 60, 100), ("TEST300", "test", 0, 50)]:
        selected.extend(
            sorted(
                [
                    dict(r, static_role=role)
                    for label in (0, 1)
                    for tertile in TERTILES
                    for r in buckets[split, label, tertile][begin:end]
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
    """Freeze analyses before evaluator release; an authority seal is not a scientific win."""
    return dict(
        seed=SEED,
        primary="localized_contrastive_energy",
        comparator="probability_length_rich",
        templates=dict(
            conditional="Context:\n{context}\n\nQuestion:\n{question}\n\nAnswer:\n{answer}",
            unconditional="Question:\n{question}\n\nAnswer:\n{answer}",
            add_bos=False,
            special=False,
            L_pad=512,
        ),
        selection=dict(
            rank="ascending SHA256(9901:rank:<context_sha256>)",
            identity="NFKC/casefold/whitespace normalized context",
            tertiles="Within source split without labels, ascending answer token count, rank ties, floor(j*N/3) boundaries; then balance classes inside each bin",
            train="First 60 per class/tertile; twelve blocks, five per class/tertile, rank within block",
            cal="Next 40 per train class/tertile; rank order",
            test="First 50 per official test class/tertile; rank order",
            roles="0:360 TRAIN360;360:600 CAL240;600:900 TEST300",
            shards="0:300 A Exp9903;300:600 B Exp9904;600:900 C Exp9905",
        ),
        annotation_boundary=dict(
            source_annotations_accessed_for_stratification=True,
            roles_sealed_before_label_access_scope="Evaluator label materialization/access only; source eligibility and balancing necessarily inspect source annotations",
            vault_embargo_experiments=[9903, 9904, 9905, 9906, 9907, 9908, 9910, 9911],
            evaluator_release="Exp9909 evaluator-only audit after feature/head commitments; no feedback to embargoed consumers",
        ),
        item_replication=dict(
            gap="GAP-ORACLE-DISTINCT",
            metrics=["paired AUROC difference", "paired Brier improvement"],
            primary_success="Both paired 95% bootstrap intervals >0 on sealed TEST300",
            bootstrap=dict(seed=SEED, draws=10000, unit="unique context", paired=True),
            controls=["probability_length_rich", "legacy_raw_energy", "combined_rich"],
            verifier_is_oracle=False,
            cheap_executable_oracle=False,
        ),
        localization=dict(
            citations=["2607.00895", "TokenHD 2605.12384", "PALIMPSEST 2026"],
            metrics=["token AUROC", "span AUROC", "Top-K precision"],
            score="Frozen TRAIN-only token contrastive logp(unconditional)-logp(conditional); larger means hallucinated",
            ground_truth="Character half-open spans mapped to UTF-8 token offsets; overlap >0 defines positive token; special/prefix/padding excluded",
            aggregation="Per-context token AUROC on mixed-label answers and pooled micro AUROC; span score mean over frozen token windows; report single-class omissions",
            span_windows="Fixed nonoverlapping 8-answer-token windows, final short window retained; positive iff overlaps gold characters",
            top_k=[1, 3, 5, 10],
            ties="answer token order",
            uncertainty="Paired context bootstrap; no token independence claim; gold data only in evaluator",
        ),
        pure_cal240=dict(
            fitting="All heads, probability baselines, length transforms, temperatures and ascending threshold candidates frozen from TRAIN360 OOF only",
            calibration="Only CAL240 certifies; TEST300 evaluated once after all thresholds freeze",
            fst_cp=dict(
                name="Primary-First Hierarchical Pure-CAL240 FST-CP",
                q_start=0.15,
                delta_primary=0.05,
                n_min=29,
                primary_alpha=0.10,
                alpha_diagnostics=[0.20, 0.40],
                quantile_step=0.05,
                rule="At frozen ascending TRAIN OOF thresholds: CAL n accepted, k errors; UCB=1 if n=0 or k=n else beta.isf(.05,k+1,n-k). Require n>=29 and UCB<=.10; stop on first failure, take last pass; no skipping",
                multiplicity="Only primary head at alpha=.10 is confirmatory; secondary heads and other alphas diagnostic, no recycled delta",
            ),
        ),
        cfc_pac=dict(
            citation="2603.27403",
            groups=list(TERTILES),
            alpha=0.10,
            delta_per_group=0.05 / 3,
            status="separate diagnostic conditional analysis",
            plan="TRAIN-only thresholds, CAL240 group certification with simultaneous delta/3; frozen TEST300 once",
        ),
        citeguard=dict(
            citation="2609.15830",
            method="BH-FDR",
            q=0.05,
            null_cal_items=120,
            item_p="(1 + count(null CAL score >= TEST score))/121; higher score means hallucination",
            span_fdr="Separate preregistered family of all fixed TEST token windows; calibrate context maxima on 120 faithful CAL items, conservative window p-values, BH at .05",
            assumptions="Report null exchangeability and BH independence/PRDS assumptions; use BY sensitivity for arbitrary dependence; no unconditional span-FDR guarantee",
            diagnostic_only=True,
        ),
        e_closure=dict(
            citation="2610.35821",
            scope="marginal expected loss only",
            plan="Freeze bounded loss and e-value construction on TRAIN360; CAL240 calibration; one TEST300 evaluation; report assumptions",
            diagnostic_only=True,
        ),
        fairness="Same context, answer tokens, length controls, labels, train/cal/test and L_pad=512 for all arms",
        scientific_efficacy_measured=False,
        target_certificate_claimed=False,
        verifier_is_oracle=False,
    )


def target_model(ref: Json) -> Json:
    """Declare tokenizer metadata explicitly so a vocabulary read cannot imply inference."""
    return dict(
        reference=ref,
        sha256=MODEL_SHA256,
        hf_id="unsloth/Qwen3.8-27B-GGUF",
        role="gguf_tokenizer_metadata_only",
        vocab_only=True,
        n_gpu_layers=0,
        inference_invoked=False,
        inference_weights_loaded=False,
    )


def public_rows(selected: list[Json]) -> list[Json]:
    """An allowlist prevents private annotation and class-stratum fields from escaping."""
    return [{k: r[k] for k in sorted(PUBLIC_FIELDS)} for r in selected]


def labels(selected: list[Json]) -> list[Json]:
    """Materialize evaluator annotations only after immutable public role and protocol seals."""
    return [
        dict(item_id=r["item_id"], label=r["_label"], character_spans=r["_spans"]) for r in selected
    ]


def validate_public(rows: list[Json]) -> None:
    """Reject public schema, independence, role and token drift before consumers run."""
    if len(rows) != 900 or len({r["context_sha256"] for r in rows}) != 900:
        raise ValueError("public independence drift")
    for i, r in enumerate(rows):
        if set(r) != PUBLIC_FIELDS:
            raise ValueError("public schema contains unexpected fields")
        role = "TRAIN360" if i < 360 else "CAL240" if i < 600 else "TEST300"
        if (
            r["selection_order"] != i
            or r["static_role"] != role
            or r["shard"] != "ABC"[i // 300]
            or r["source_split"] != ("test" if i >= 600 else "train")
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
    """Derive counts from sealed units so headline claims cannot diverge from the roster."""
    ids = {r["context_sha256"] for r in rows}
    train_ids = {r["context_sha256"] for r in rows if r["source_split"] == "train"}
    counts = Counter(r["static_role"] for r in rows)
    return dict(
        item_count=len(rows),
        unique_context_count=len(ids),
        train_count=counts["TRAIN360"],
        cal_count=counts["CAL240"],
        test_count=counts["TEST300"],
        test_official_split_only=all(
            r["source_split"] == "test" for r in rows if r["static_role"] == "TEST300"
        ),
        max_total_tokens=max(r[f"total_tokens_{k}"] for r in rows for k in ("cond", "uncond")),
        prose_shingle_overlap_count=len(ids & set(inv["overlap_context_ids"])),
        train_test_shingle_overlap_count=len(train_ids & set(inv["cross_split_context_ids"])),
        public_roster_has_zero_labels_and_spans=all(set(r) == PUBLIC_FIELDS for r in rows),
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
    """Write the public authority first, then an exclusive, unopened evaluator vault."""
    clean, inv, excluded = admission(root, sources, model_path, factory)
    selected = partition(clean)
    rows = public_rows(selected)
    validate_public(rows)
    progress("sealing before")
    refs = dict(
        public_roster_reference=g.write_json(raw / "public_roster.json", dict(rows=rows)),
        protocol_reference=g.write_json(raw / "protocol.json", protocol()),
    )
    sealed_ns = time.monotonic_ns()
    refs["role_seal_reference"] = g.write_json(
        raw / "role_seal.json",
        dict(
            refs,
            roles_sealed_timestamp_ns=sealed_ns,
            scope="Evaluator label materialization; private source stratification acknowledged",
        ),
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
    refs["inventory_reference"] = g.write_json(raw / "exposure_inventory.json", inv)
    progress("sealing after evaluator_vault_unopened=true")
    model_ref = g.reference(model_path)
    return dict(
        refs,
        **reductions(rows, inv),
        root=str(root.resolve()),
        source_references={k: g.reference(p) for k, p in sources.items()},
        model_reference=model_ref,
        target_model=target_model(model_ref),
        eligible_train_count=sum(r["source_split"] == "train" for r in clean),
        eligible_test_count=sum(r["source_split"] == "test" for r in clean),
        excluded_counts=excluded,
        roles_sealed_timestamp_ns=sealed_ns,
        label_materialization_timestamp_ns=materialized_ns,
        roles_sealed_before_label_access=sealed_ns < materialized_ns,
        roles_sealed_before_label_access_scope=protocol()["annotation_boundary"][
            "roles_sealed_before_label_access_scope"
        ],
        source_annotations_accessed_for_stratification=True,
        evaluator_labels_unopened=True,
        vault_metadata=metadata,
        gate_policy=GATE_POLICY,
    )


def verify_work(work: Json, factory: Any = None) -> bool:
    """Recompute expected vault bytes from source without opening the retained vault."""
    progress("cold_replay before")
    rows = g.read_reference(work["public_roster_reference"])["rows"]
    validate_public(rows)
    if (
        g.read_reference(work["protocol_reference"]) != protocol()
        or work["target_model"] != target_model(work["model_reference"])
        or not work["source_annotations_accessed_for_stratification"]
    ):
        raise ValueError("protocol or tokenizer provenance drift")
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
    expected_rows = public_rows(selected)
    if (
        rows != expected_rows
        or inv != g.read_reference(work["inventory_reference"])
        or excluded != work["excluded_counts"]
        or any(work[k] != v for k, v in reductions(expected_rows, inv).items())
        or any(work["source_references"][k] != g.reference(p) for k, p in sources.items())
        or work["model_reference"] != g.reference(Path(work["model_reference"]["path"]))
        or work["eligible_train_count"] != sum(r["source_split"] == "train" for r in clean)
        or work["eligible_test_count"] != sum(r["source_split"] == "test" for r in clean)
        or not work["roles_sealed_before_label_access"]
        or not work["evaluator_labels_unopened"]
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
    stat = Path(work["evaluator_labels_reference"]["path"]).stat()
    if (
        work["vault_metadata"] != metadata
        or work["evaluator_labels_reference"]["sha256"]
        != "sha256:" + hashlib.sha256(blob).hexdigest()
        or stat.st_size != len(blob)
        or stat.st_mode & 0o222
    ):
        raise ValueError("private evaluator vault drift")
    progress("cold_replay after identical_roster_protocol_vault_hashes=true vault_unopened=true")
    return True
