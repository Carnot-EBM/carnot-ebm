"""Seal independent HaluEval documents before binary candidate assignment.

The evaluator vault is written exclusively and never read. Tokenization uses
only authenticated GGUF vocabulary metadata; this authority measures no efficacy.
"""

from __future__ import annotations

from collections import Counter
import hashlib
import os
from pathlib import Path
import time
import unicodedata
from typing import Any

from carnot.reporting import fever_gold_cohort_authority_9830 as f
from carnot.reporting import halueval_general_cohort_9763 as g
from carnot.reporting import gsmplus_cohort_authority_9875 as prior

Json = dict[str, Any]
ROOT, MODEL, MODEL_SHA256 = g.ROOT, g.MODEL, g.MODEL_SHA256
SOURCE = (
    Path.home()
    / ".cache/huggingface/datasets/pminervini___halu_eval/summarization/0.0.0/12a856119f03975a94509091e8cada3e6be6ead7/halu_eval-data.arrow"
)
SOURCE_SHA256 = "sha256:0207d029e4d3a36d69dc81766949f97b3fd0bb48e0755e476482095998161fc4"
SEED = 9888
GATE_POLICY = "current_milestone_only_v1"
TERTILES = ("short", "medium", "long")
PRIOR = (9738, 9750, 9763, 9794, 9804, 9817, 9830, 9843, 9862, 9875)
PROSE = prior.PROSE | {"document", "summary", "right_summary", "hallucinated_summary"}
ROLE_FIELDS = {
    "item_id",
    "source_row_id",
    "document_sha256",
    "document",
    "summary_length_tertile",
    "selection_order",
    "static_role",
    "shard",
}
TOKEN_FIELDS = prior.TOKEN_FIELDS


def progress(phase: str) -> None:
    """Flush boundaries and loop heartbeats for the supervising operator."""
    print(f"[exp9888] {phase}", flush=True)


def document_hash(document: str) -> str:
    """Normalize document identity independently of candidate outcome."""
    return hashlib.sha256(
        " ".join(unicodedata.normalize("NFKC", document).casefold().split()).encode()
    ).hexdigest()


def cached_rows(source: Path) -> list[Json]:
    """Require the exact local Arrow cache with network access disabled."""
    os.environ["HF_DATASETS_OFFLINE"] = "1"
    os.environ["HF_HUB_OFFLINE"] = "1"
    import datasets

    load_dataset: Any = getattr(datasets, "load_dataset")
    dataset = load_dataset(
        "pminervini/HaluEval", "summarization", split="data", download_mode="reuse_cache_if_exists"
    )
    if [Path(row["filename"]).resolve() for row in dataset.cache_files] != [source.resolve()]:
        raise ValueError("unexpected dataset cache")
    return list(dataset)


def project(rows: list[Json]) -> list[Json]:
    """Reject malformed pairs and retain the first normalized document only."""
    clean, seen = [], set()
    for i, raw in enumerate(rows):
        keys = ("document", "right_summary", "hallucinated_summary")
        if not all(isinstance(raw.get(k), str) and raw[k].strip() for k in keys):
            continue
        row = {k: raw[k] for k in keys}
        identity = document_hash(row["document"])
        if identity in seen or document_hash(row["right_summary"]) == document_hash(
            row["hallucinated_summary"]
        ):
            continue
        seen.add(identity)
        clean.append(dict(row, source_row_id=str(i), document_sha256=identity))
    return clean


def inventory(root: Path, candidates: list[Json]) -> Json:
    """Bound the shingle index to eligible documents and visit prior prose bodies."""
    index: dict[str, set[str]] = {}
    for row in candidates:
        for shingle in g.shingles(row["document"]):
            index.setdefault(shingle, set()).add(row["document_sha256"])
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
        elif isinstance(value, str) and field in PROSE:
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
            if time.monotonic() - heartbeat >= 60:
                progress(f"exposure heartbeat files={len(files)}")
                heartbeat = time.monotonic()
        progress(f"exposure prior={exp} files={len(files)} overlapping_documents={len(hits)}")
    return dict(
        files=files,
        files_checked=len(files),
        prior_experiments=list(PRIOR),
        overlap_document_ids=sorted(hits),
        shingle_words=12,
        normalization="NFKC/casefold/Unicode words per prose body",
        scope="All ten prior public rosters; unrecorded exposure and pretraining unknown",
    )


def measure(model: Any, row: Json, candidate: str) -> Json:
    """Tokenize both literal prompts with exact identical answer token slices."""
    result: Json = {}
    suffixes = []
    for name, prefix in [
        ("cond", f"Document:\n{row['document']}\n\nSummary:\n"),
        ("uncond", "Summary:\n"),
    ]:
        start = model.tokenize(prefix.encode(), add_bos=False, special=False)
        tokens = model.tokenize((prefix + candidate).encode(), add_bos=False, special=False)
        tail = "_uncond" if name == "uncond" else ""
        result.update(
            {
                f"tokens_{name}": tokens,
                f"total_tokens_{name}": len(tokens),
                "answer_start" + tail: len(start),
                "answer_end" + tail: len(tokens),
            }
        )
        suffixes.append(tokens[len(start) :])
        if tokens[: len(start)] != start:
            raise ValueError("candidate token boundary merged")
    if not suffixes[0] or suffixes[0] != suffixes[1]:
        raise ValueError("candidate token boundary mismatch")
    result["answer_token_count"] = len(suffixes[0])
    return result


def rank(row: Json) -> str:
    """Use a fresh hash domain independent of candidate outcome."""
    return hashlib.sha256(f"9888:rank:{row['document_sha256']}".encode()).hexdigest()


def eligible(rows: list[Json], model: Any) -> tuple[list[Json], Json]:
    """Check both candidate arms before selecting any document or candidate."""
    clean = []
    rejected = dict(tokens=0, exposure=0)
    heartbeat = time.monotonic()
    for i, row in enumerate(sorted(rows, key=rank)):
        try:
            if len(model.tokenize(row["document"].encode(), add_bos=False, special=False)) > 512:
                raise ValueError("document exceeds budget")
            arms = [measure(model, row, row[k]) for k in ("right_summary", "hallucinated_summary")]
            if max(a[f"total_tokens_{k}"] for a in arms for k in ("cond", "uncond")) > 512:
                raise ValueError("prompt exceeds budget")
            clean.append(dict(row, arms=arms))
        except ValueError:
            rejected["tokens"] += 1
        if time.monotonic() - heartbeat >= 30:
            progress(
                f"tokenization heartbeat checked={i + 1}/{len(rows)} eligible_pairs={len(clean)}"
            )
            heartbeat = time.monotonic()
    return clean, rejected


def partition(candidates: list[Json]) -> list[Json]:
    """Select ranked documents within paired-length tertiles and interleave them."""
    ordered = sorted(
        candidates, key=lambda r: (sum(a["answer_token_count"] for a in r["arms"]), rank(r))
    )
    n = len(ordered)
    groups = [sorted(ordered[j * n // 3 : (j + 1) * n // 3], key=rank)[:300] for j in range(3)]
    if any(len(group) != 300 for group in groups):
        raise ValueError("need 300 independent documents per summary-length tertile")
    return [
        dict(
            row,
            item_id="halueval/summarization:" + row["source_row_id"],
            summary_length_tertile=TERTILES[i % 3],
            selection_order=i,
            static_role="TRAIN450" if i < 450 else "CAL150" if i < 600 else "TEST300",
            shard="ABC"[i // 300],
        )
        for i, row in enumerate(row for group in zip(*groups, strict=True) for row in group)
    ]


def protocol() -> Json:
    """Freeze primary-first certification and every secondary analysis before labels."""
    base = prior.protocol()
    pure = base["zero_leakage_pure_cal150"]
    pure["temperature"]["assignment"] = "within label and summary-length tertile: index%5"
    fst = pure["fst_cp"]
    fst.update(
        name="Primary-First Hierarchical Pure-CAL150 OOF-Quantile FST-CP",
        delta_primary=0.05,
        primary_alpha=0.1,
        support_plans={str(a): prior.support_plan(a, 0.05) for a in (0.1, 0.2, 0.4)},
        multiplicity="Single pre-registered primary head at alpha=.10 uses full delta_primary=.05. Other alpha levels and all secondary heads are diagnostic only. Any future confirmatory secondary family requires a separate preregistered adjusted budget; primary success does not recycle the same delta into unadjusted tests.",
        rule="At frozen ascending TRAIN450 OOF thresholds: n=accepted CAL150, k=errors; upper=1 for n=0 or k=n, else beta.isf(delta_primary,k+1,n-k); stop on first upper>primary_alpha; choose last pass; no skip",
        formula="n_min=ceil(ln(delta_primary)/ln(1-alpha)); q_start=max(.25,ceil(((n_min+5)/150)/.05)*.05)",
    )
    return dict(
        primary="localized_contrastive_energy",
        comparator="probability_length_rich",
        fairness=base["fairness"],
        features=base["features"],
        templates=dict(
            conditional="Document:\n{document}\n\nSummary:\n{candidate}",
            unconditional="Summary:\n{candidate}",
            add_bos=False,
            special=False,
            L_pad=512,
        ),
        selection=dict(
            seed=SEED,
            rank="ascending SHA256(9888:rank:<document_sha256>)",
            independent_unit="NFKC/casefold/whitespace normalized unique document",
            tertiles="sort by sum of both summary token lengths, rank ties; floor(j*N/3) boundaries; select first 300 ranked in each; interleave short/medium/long",
            roles="0:450 TRAIN450; 450:600 CAL150; 600:900 TEST300",
            shards="0:300 A; 300:600 B; 600:900 C",
            labels="After candidate-free role/protocol seal: (selection_order//3)%2; 0=right_summary; 1=hallucinated_summary",
        ),
        zero_leakage_pure_cal150=pure,
        lane_a=dict(
            methods=["SAFER", "SCoRE", "SCRC"],
            selective_certification=base["lane_a"],
            status="diagnostic only; no primary delta allocation",
        ),
        lane_b2=dict(
            cfc_pac=dict(
                citation="2603.27403",
                conditional_groups=list(TERTILES),
                plan="Fit heads/temperature and threshold candidates on TRAIN450 OOF. Freeze .10 accepted-risk target, delta .05/(3 tertiles) for simultaneous conditional CFC-PAC thresholds on CAL150; TEST300 once; separate diagnostic analysis, no primary certificate.",
            ),
            citeguard=dict(
                citation="2609.15830",
                method="BH-FDR",
                q=0.05,
                plan="Freeze summary-level groundedness p-value construction on TRAIN450; split-conformal rank p-values from CAL150 for TEST summaries; BH step-up across one frozen TEST300 family; report dependence assumptions and conditional validity separately.",
            ),
        ),
        lane_b3=dict(e_closure=pure["e_closure"], status="marginal expected loss only; diagnostic"),
        concor=dict(
            name="Contrastive Grounding Margin",
            diagnostic_only=True,
            formula="mean logp(candidate|document)-mean logp(candidate); same answer tokens; no label-based document choice",
        ),
        transfer_matrix=dict(
            sources=[
                "RAGTruth",
                "HaluEval/general",
                "HaluEval/dialogue",
                "HaluEval/qa",
                "FEVER",
                "HaluEval/summarization",
            ],
            plan="6x6 frozen source-to-target matrix; source TRAIN-only transforms/heads, target TRAIN OOF temperature/threshold sequence; target CAL-only certification; report each target TEST once with no cross-target label feedback; diagnostic only",
        ),
        bootstrap=dict(
            seed=SEED,
            draws=10000,
            sample_size=300,
            paired=True,
            unit="independent TEST300 document",
        ),
        target_certificate_claimed=False,
        scientific_efficacy_measured=False,
        verifier_is_oracle=False,
    )


def target_model(ref: Json) -> Json:
    """Declare the exact embedded tokenizer source without claiming model inference."""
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


def labels(rows: list[Json]) -> list[Json]:
    """Derive binary outcomes only for an already sealed role assignment."""
    return [dict(item_id=r["item_id"], label=(r["selection_order"] // 3) % 2) for r in rows]


def public_rows(selected: list[Json]) -> list[Json]:
    """Materialize one candidate per sealed role without exposing outcome columns."""
    return [
        dict(
            {k: row[k] for k in ROLE_FIELDS},
            candidate=row[
                "right_summary"
                if (row["selection_order"] // 3) % 2 == 0
                else "hallucinated_summary"
            ],
            **row["arms"][(row["selection_order"] // 3) % 2],
        )
        for row in selected
    ]


def verify_seal(seal_ref: Json) -> Json:
    """Check public structure and tokens, without requesting evaluator bytes."""
    seal = g.read_reference(seal_ref)
    if g.read_reference(seal["protocol_reference"]) != protocol():
        raise ValueError("protocol drift")
    rows = g.read_reference(seal["public_roster_reference"])["rows"]
    roles = g.read_reference(seal["role_roster_reference"])["rows"]
    if (
        len(rows) != 900
        or len({r["document_sha256"] for r in rows}) != 900
        or roles != [{k: r[k] for k in ROLE_FIELDS} for r in rows]
        or Counter(r["summary_length_tertile"] for r in rows) != dict.fromkeys(TERTILES, 300)
    ):
        raise ValueError("roster independence or roles drift")
    for i, row in enumerate(rows):
        if (
            set(row) != ROLE_FIELDS | TOKEN_FIELDS | {"candidate"}
            or row["selection_order"] != i
            or row["static_role"] != ("TRAIN450" if i < 450 else "CAL150" if i < 600 else "TEST300")
            or row["shard"] != "ABC"[i // 300]
            or row["summary_length_tertile"] != TERTILES[i % 3]
            or row["item_id"] != "halueval/summarization:" + row["source_row_id"]
        ):
            raise ValueError("public role/schema drift")
        a, b = row["answer_start"], row["answer_start_uncond"]
        if not (
            0 < a < row["answer_end"] == len(row["tokens_cond"]) == row["total_tokens_cond"] <= 512
            and 0
            < b
            < row["answer_end_uncond"]
            == len(row["tokens_uncond"])
            == row["total_tokens_uncond"]
            <= 512
            and row["tokens_cond"][a:] == row["tokens_uncond"][b:]
            and len(row["tokens_cond"]) - a == row["answer_token_count"] >= 1
        ):
            raise ValueError("public token drift")
    for shard in "ABC":
        if g.read_reference(seal[f"shard_{shard}_reference"])["rows"] != [
            r for r in rows if r["shard"] == shard
        ]:
            raise ValueError("public shard drift")
    return dict(rows=rows)


def reductions(rows: list[Json]) -> Json:
    """Recompute all headline counts directly from public experimental units."""
    return dict(
        item_count=len(rows),
        unique_document_count=len({r["document_sha256"] for r in rows}),
        max_total_tokens=max(r[f"total_tokens_{k}"] for r in rows for k in ("cond", "uncond")),
        prose_shingle_overlap_count=0,
        tertile_counts=dict(Counter(r["summary_length_tertile"] for r in rows)),
        split_counts=dict(Counter(r["static_role"] for r in rows)),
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
                summary_length_tertile=r["summary_length_tertile"],
            )
            for r in rows
        ],
    )


def admission(
    root: Path, source: Path, model_path: Path, factory: Any
) -> tuple[list[Json], Json, Json]:
    """Authenticate inputs, bound token work, then exclude all prior prose exposure."""
    progress("authentication_before")
    if (
        g.reference(source)["sha256"] != SOURCE_SHA256
        or g.reference(model_path)["sha256"] != MODEL_SHA256
    ):
        raise ValueError("source/tokenizer authentication failed")
    progress("authentication_after cached_dataset_before")
    candidates = project(cached_rows(source))
    progress(f"cached_dataset_after unique_documents={len(candidates)} tokenizer_metadata_before")
    model = g.load_tokenizer(model_path, factory)
    progress("tokenizer_metadata_after dual_arm_filter_before")
    try:
        token_clean, rejected = eligible(candidates, model)
    finally:
        model.close()
    progress(f"dual_arm_filter_after eligible={len(token_clean)} exposure_before")
    inv = inventory(root, token_clean)
    blocked = set(inv["overlap_document_ids"])
    clean = [r for r in token_clean if r["document_sha256"] not in blocked]
    rejected["exposure"] = len(token_clean) - len(clean)
    progress(f"exposure_after eligible_clean={len(clean)} rejected={rejected['exposure']}")
    return clean, rejected, inv


def build(root: Path, raw: Path, source: Path, model_path: Path, factory: Any = None) -> Json:
    """Seal candidate-free roles before assigning candidates and creating the vault."""
    began = time.monotonic()
    clean, rejected, inv = admission(root, source, model_path, factory)
    selected = partition(clean)
    admitted_at = time.monotonic() - began
    progress("role_seal_before")
    role_ref = g.write_json(
        raw / "role_roster.json", dict(rows=[{k: r[k] for k in ROLE_FIELDS} for r in selected])
    )
    protocol_ref = g.write_json(raw / "protocol.json", protocol())
    role_seal = g.write_json(
        raw / "role_seal.json",
        dict(
            role_roster_reference=role_ref,
            protocol_reference=protocol_ref,
            sealed_monotonic_ns=time.monotonic_ns(),
        ),
    )
    sealed_ns = g.read_reference(role_seal)["sealed_monotonic_ns"]
    progress("role_seal_after candidate_assignment_before")
    assigned_ns = time.monotonic_ns()
    rows = public_rows(selected)
    refs = dict(public_roster_reference=g.write_json(raw / "public_roster.json", dict(rows=rows)))
    for shard in "ABC":
        refs[f"shard_{shard}_reference"] = g.write_json(
            raw / f"shard_{shard}.json", dict(rows=[r for r in rows if r["shard"] == shard])
        )
    refs.update(
        role_roster_reference=role_ref,
        role_seal_reference=role_seal,
        protocol_reference=protocol_ref,
        source_reference=g.reference(source),
        model_reference=g.reference(model_path),
        inventory_reference=g.write_json(raw / "exposure_inventory.json", inv),
    )
    seal_ref = g.write_json(
        raw / "seal.json",
        dict(
            refs,
            roles_sealed_monotonic_ns=sealed_ns,
            label_assignment_monotonic_ns=assigned_ns,
            eligible_identity_checksum=g.hash_value([r["source_row_id"] for r in clean]),
        ),
    )
    verify_seal(seal_ref)
    progress("candidate_assignment_after evaluator_vault_before")
    metadata = dict(
        public_seal_sha256=seal_ref["sha256"], label_assignment_monotonic_ns=assigned_ns
    )
    label_ref = f.write_vault(raw / "evaluator_labels.json", dict(metadata, rows=labels(rows)))
    progress("evaluator_vault_after unopened=true")
    return dict(
        refs,
        **reductions(rows),
        seal_reference=seal_ref,
        evaluator_labels_reference=label_ref,
        label_metadata=metadata,
        label_assignment_monotonic_ns=assigned_ns,
        root=str(root.resolve()),
        eligible_candidate_count=len(clean),
        eligible_unique_document_count=len({r["document_sha256"] for r in clean}),
        excluded_counts=rejected,
        roles_sealed_before_label_access=True,
        evaluator_labels_unopened=True,
        target_model=target_model(refs["model_reference"]),
        gate_policy=GATE_POLICY,
        preregistered_protocol=protocol(),
        phase_timings_s=dict(
            admission=dict(start_s=0.0, end_s=admitted_at, duration_s=admitted_at),
            sealing=dict(
                start_s=admitted_at,
                end_s=time.monotonic() - began,
                duration_s=time.monotonic() - began - admitted_at,
            ),
        ),
    )


def verify_work(work: Json, factory: Any = None) -> bool:
    """Reproduce public selection and expected vault digest without reading labels."""
    progress("cold_replay_before")
    for key, expected in [("source_reference", SOURCE_SHA256), ("model_reference", MODEL_SHA256)]:
        if work[key]["sha256"] != expected or g.reference(Path(work[key]["path"])) != work[key]:
            raise ValueError("work authentication drift")
    if work["target_model"] != target_model(work["model_reference"]):
        raise ValueError("tokenizer provenance drift")
    seal = g.read_reference(work["seal_reference"])
    checked = verify_seal(work["seal_reference"])["rows"]
    if any(work[k] != v for k, v in seal.items() if k.endswith("_reference")):
        raise ValueError("work authority drift")
    role_seal = g.read_reference(work["role_seal_reference"])
    if (
        role_seal["role_roster_reference"] != work["role_roster_reference"]
        or role_seal["protocol_reference"] != work["protocol_reference"]
        or not role_seal["sealed_monotonic_ns"]
        == seal["roles_sealed_monotonic_ns"]
        < work["label_assignment_monotonic_ns"]
        == seal["label_assignment_monotonic_ns"]
    ):
        raise ValueError("role seal chronology drift")
    clean, rejected, inv = admission(
        Path(work["root"]),
        Path(work["source_reference"]["path"]),
        Path(work["model_reference"]["path"]),
        factory,
    )
    if inv != g.read_reference(work["inventory_reference"]):
        raise ValueError("inventory drift")
    rows = public_rows(partition(clean))
    if (
        rows != checked
        or rejected != work["excluded_counts"]
        or len(clean) != work["eligible_candidate_count"]
        or g.hash_value([r["source_row_id"] for r in clean]) != seal["eligible_identity_checksum"]
        or work["preregistered_protocol"] != protocol()
        or any(work[k] != v for k, v in reductions(rows).items())
    ):
        raise ValueError("replayed reduction drift")
    expected_blob = f.vault_blob(dict(work["label_metadata"], rows=labels(rows)))
    stat = Path(work["evaluator_labels_reference"]["path"]).stat()
    if (
        work["label_metadata"]
        != dict(
            public_seal_sha256=work["seal_reference"]["sha256"],
            label_assignment_monotonic_ns=work["label_assignment_monotonic_ns"],
        )
        or work["evaluator_labels_reference"]["sha256"]
        != "sha256:" + hashlib.sha256(expected_blob).hexdigest()
        or stat.st_size != len(expected_blob)
        or stat.st_mode & 0o222
    ):
        raise ValueError("evaluator vault drift")
    progress("cold_replay_after vault_unopened=true")
    return True
