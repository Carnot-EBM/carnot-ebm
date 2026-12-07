"""Seal extrinsic NLI-FEVER claims while keeping evaluator outcomes private.

Trusted sampling reads source labels for balance. Consumers receive only public
prose, token boundaries and frozen roles; the evaluator vault is never reopened.
"""

from __future__ import annotations

from collections import Counter
import hashlib
import json
from pathlib import Path
import time
from typing import Any, cast
import unicodedata

from carnot.reporting import fever_gold_cohort_authority_9830 as f
from carnot.reporting import halueval_general_cohort_9763 as g
from carnot.reporting import readme_cohort_authority_9901 as previous

Json = dict[str, Any]
ROOT, MODEL, MODEL_SHA256 = g.ROOT, g.MODEL, g.MODEL_SHA256
CACHE = (
    Path.home()
    / ".cache/huggingface/datasets/pietrolesci___nli_fever/default/0.0.0/1eddac63112eee1fdf1966e0bca27a5ff248c772"
)
SOURCES = {s: CACHE / f"nli_fever-{s}.arrow" for s in ("dev", "train")}
SOURCE_SHA256 = dict(
    dev="sha256:e2c4a9bdbffd7ca046c603747d17284eeced38db35c495c177ce048a31ee0074",
    train="sha256:2219966a6fc48c4bf39260314d5137a01816a65d709d3d95a28a7f9d017ea6b7",
)
CONTRACT = ROOT / "results/experiment_9926_v838_contract.json"
CONTRACT_SHA256 = "sha256:e5793a13f014bc7e1ffcae6a0be8e84d17152a64c0c57b40aff99dfc2b7a2b6c"
EXCLUDED = ROOT / "results/experiment_9843_v831_prmbench_cohort_authority.json"
EXCLUDED_SHA256 = "sha256:1aef6594dd6bdd4f43b126e75c40136c831429683f472fc1d19d1b71680462b6"
SEED, GATE_POLICY = 9927, "current_milestone_only_v1"
PRIOR = (9738, 9750, 9763, 9794, 9804, 9817, 9830, 9862, 9875, 9888, 9901, 9914)
TERTILES = ("short", "medium", "long")
PUBLIC_FIELDS = {
    "item_id",
    "cid",
    "source_row_id",
    "source_split",
    "claim",
    "evidence",
    "claim_sha256",
    "evidence_sha256",
    "conditional_prompt",
    "unconditional_prompt",
    "tokens_cond",
    "tokens_uncond",
    "total_tokens_cond",
    "total_tokens_uncond",
    "answer_start",
    "answer_end",
    "answer_start_uncond",
    "answer_end_uncond",
    "answer_token_count",
    "evidence_length_tertile",
    "selection_order",
    "static_role",
    "shard",
    "stream_order",
    "stream_block",
}


def progress(phase: str) -> None:
    """Flush real boundaries so the supervisor can distinguish work from a stall."""
    print(f"[exp9927] {phase}", flush=True)


def normalized(text: str) -> str:
    """Case and spacing variants must not become independent statistical units."""
    return " ".join(unicodedata.normalize("NFKC", text).casefold().split())


def cached_rows(source: Path, split: str) -> list[Json]:
    """Bound train scanning before conversion; preserve official Arrow row identity."""
    import pyarrow as pa

    table: Any = pa.ipc.open_stream(str(source)).read_all()
    if split == "train":
        table = table.slice(0, 15000)
    return cast(list[Json], table.to_pylist())


def project(rows: list[Json], split: str) -> list[Json]:
    """Source labels select the intended extrinsic regime only inside this authority."""
    clean = []
    for i, raw in enumerate(rows):
        if (
            raw.get("fever_gold_label") not in ("SUPPORTS", "NOT ENOUGH INFO")
            or not all(isinstance(raw.get(k), str) for k in ("premise", "hypothesis"))
            or type(raw.get("cid")) is not int
        ):
            continue
        claim, evidence = raw["premise"].strip(), raw["hypothesis"].strip()
        if len(claim) < 15 or not 120 <= len(evidence) <= 450:
            continue
        clean.append(
            dict(
                item_id=f"nli_fever:{split}:{i}",
                source_row_id=str(i),
                source_split=split,
                cid=raw["cid"],
                claim=claim,
                evidence=evidence,
                claim_sha256=g.hash_value(normalized(claim)),
                evidence_sha256=g.hash_value(normalized(evidence)),
                _label=int(raw["fever_gold_label"] == "NOT ENOUGH INFO"),
                _gold=raw["fever_gold_label"],
            )
        )
    return clean


def rank(row: Json) -> str:
    """The seed domain prevents inherited selection order from choosing claims."""
    return hashlib.sha256(f"9927:rank:{row['item_id']}:{row['cid']}".encode()).hexdigest()


def measure(model: Any, row: Json) -> Json:
    """Score identical claim tokens under both literal, unpadded prompt templates."""
    result: Json = {}
    tails = []
    for name, prefix in (
        ("cond", "Evidence:\n" + row["evidence"] + "\n\nClaim:\n"),
        ("uncond", "Claim:\n"),
    ):
        prompt = prefix + row["claim"]
        start = model.tokenize(prefix.encode(), add_bos=False, special=False)
        tokens = model.tokenize(prompt.encode(), add_bos=False, special=False)
        if len(tokens) > 500 or tokens[: len(start)] != start or not tokens[len(start) :]:
            raise ValueError("token budget or claim boundary failure")
        suffix = "_uncond" if name == "uncond" else ""
        result.update(
            {
                f"tokens_{name}": tokens,
                f"total_tokens_{name}": len(tokens),
                "answer_start" + suffix: len(start),
                "answer_end" + suffix: len(tokens),
                "conditional_prompt" if name == "cond" else "unconditional_prompt": prompt,
            }
        )
        tails.append(tokens[len(start) :])
    if tails[0] != tails[1]:
        raise ValueError("claim token mismatch")
    return dict(result, answer_token_count=len(tails[0]))


def inventory(root: Path, candidates: list[Json], dev: list[Json]) -> Json:
    """Index bounded candidate prose and stream only historical roster bodies."""
    index: dict[str, set[str]] = {}
    for row in candidates:
        for field in ("claim", "evidence"):
            for shingle in g.shingles(row[field]):
                index.setdefault(shingle, set()).add(row["item_id"])
    hits: set[str] = set()
    files = []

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
            for shingle in g.shingles(value):
                hits.update(index.get(shingle, ()))

    paths: dict[int, list[Path]] = {e: [] for e in PRIOR}
    for directory in sorted((root / "results/raw").glob("experiment_*")):
        parts = directory.name.split("_")
        if (
            len(parts) > 2
            and parts[1].isdigit()
            and 9738 <= int(parts[1]) <= 9914
            and int(parts[1]) != 9843
        ):
            retained = sorted(directory.rglob("public_roster.json"))
            if retained:
                paths.setdefault(int(parts[1]), []).extend(retained)
    for exp, retained in sorted(paths.items()):
        if not retained:
            raise ValueError(f"missing prior cohort {exp}")
        for path in retained:
            ref = g.reference(path)
            visit(g.read_reference(ref))
            files.append(ref)
            progress(f"exposure prior={exp} files={len(files)} hits={len(hits)}")
    dev_cids = {r["cid"] for r in dev}
    dev_hashes = {r[k] for r in dev for k in ("claim_sha256", "evidence_sha256")}
    cross: set[str] = set()
    for row in dev:
        for field in ("claim", "evidence"):
            for shingle in g.shingles(row[field]):
                cross.update(index.get(shingle, ()))
    blocked = [
        r["item_id"]
        for r in candidates
        if r["source_split"] == "train"
        and (
            r["cid"] in dev_cids
            or r["item_id"] in cross
            or r["claim_sha256"] in dev_hashes
            or r["evidence_sha256"] in dev_hashes
        )
    ]
    return dict(
        files=files,
        files_checked=len(files),
        prior_experiments=sorted(paths),
        required_authority_experiments=list(PRIOR),
        excluded_unevaluated_experiments=[9843],
        overlap_item_ids=sorted(hits),
        cross_split_item_ids=sorted(blocked),
        shingle_words=12,
        dev_candidates_checked=len(dev),
        scope="All prior public roster prose; all dev candidates; pretraining exposure unknown",
    )


def admission(
    root: Path, sources: dict[str, Path], model_path: Path, factory: Any = None
) -> tuple[list[Json], Json, Json]:
    """Authenticate bytes before parsing; cross-split checks include rejected dev rows."""
    progress("authentication before")
    if (
        set(sources) != {"dev", "train"}
        or any(g.reference(p)["sha256"] != SOURCE_SHA256.get(s) for s, p in sources.items())
        or g.reference(model_path)["sha256"] != MODEL_SHA256
        or g.reference(CONTRACT)["sha256"] != CONTRACT_SHA256
        or g.reference(EXCLUDED)["sha256"] != EXCLUDED_SHA256
    ):
        raise ValueError("source/tokenizer/contract authentication failed")
    contract, excluded_authority = (
        json.loads(CONTRACT.read_text()),
        json.loads(EXCLUDED.read_text()),
    )
    if not (
        contract["contract_ready_score"] == 1
        and contract["experiment_id"] == 9926
        and excluded_authority["experiment_id"] == 9843
        and excluded_authority["verdict_class"] == "disqualified"
        and excluded_authority["generated_tokens"] == 0
        and excluded_authority["target_model"]["inference_invoked"] is False
        and excluded_authority["target_model"]["inference_weights_loaded"] is False
    ):
        raise ValueError("contract/exposure exception authentication failed")
    progress("authentication after arrow_read before")
    projected = {s: project(cached_rows(p, s), s) for s, p in sources.items()}
    candidates = projected["dev"] + projected["train"]
    progress(f"arrow_read after candidates={len(candidates)} exposure_scan before")
    inv = inventory(root, candidates, projected["dev"])
    blocked, cross = set(inv["overlap_item_ids"]), set(inv["cross_split_item_ids"])
    progress("exposure_scan after tokenizer_load before vocab_only=true")
    model = g.load_tokenizer(model_path, factory)
    progress("tokenizer_load after admission before")
    clean: list[Json] = []
    seen: dict[str, set[Any]] = {k: set() for k in ("cid", "claim_sha256", "evidence_sha256")}
    excluded = dict(exposure=0, cross_split=0, duplicate=0, tokens=0)
    heartbeat = time.monotonic()
    try:
        for i, row in enumerate(
            sorted(candidates, key=lambda r: (r["source_split"] != "dev", rank(r)))
        ):
            if row["item_id"] in blocked:
                excluded["exposure"] += 1
            elif row["item_id"] in cross:
                excluded["cross_split"] += 1
            elif any(row[k] in seen[k] for k in seen):
                excluded["duplicate"] += 1
            else:
                try:
                    measured = measure(model, row)
                except ValueError:
                    excluded["tokens"] += 1
                else:
                    clean.append(dict(row, **measured))
                    for k in seen:
                        seen[k].add(row[k])
            if time.monotonic() - heartbeat >= 30:
                progress(
                    f"admission heartbeat checked={i + 1}/{len(candidates)} clean={len(clean)}"
                )
                heartbeat = time.monotonic()
    finally:
        model.close()
    progress(f"admission after eligible={len(clean)} exclusions={excluded}")
    return clean, inv, excluded


def auc(labels_: list[int], values: list[int]) -> float:
    """Pairwise ties count half, so a constant length cannot appear predictive."""
    positive = [v for y, v in zip(labels_, values, strict=True) if y == 1]
    negative = [v for y, v in zip(labels_, values, strict=True) if y == 0]
    return sum((p > n) + 0.5 * (p == n) for p in positive for n in negative) / (
        len(positive) * len(negative)
    )


def partition(candidates: list[Json]) -> tuple[list[Json], Json]:
    """Freeze shared covariate cutpoints before balanced, label-independent ranking."""
    progress("split_sampling before")
    dev_lengths = sorted(len(r["evidence"]) for r in candidates if r["source_split"] == "dev")
    if len(dev_lengths) < 300:
        raise ValueError("insufficient dev strata")
    cuts = [dev_lengths[j * len(dev_lengths) // 3 - 1] for j in (1, 2)]
    buckets: dict[tuple[str, int, str], list[Json]] = {}
    for split in ("dev", "train"):
        for label in (0, 1):
            for j, tertile in enumerate(TERTILES):
                buckets[split, label, tertile] = sorted(
                    [
                        dict(r, evidence_length_tertile=tertile)
                        for r in candidates
                        if r["source_split"] == split
                        and r["_label"] == label
                        and sum(len(r["evidence"]) > cut for cut in cuts) == j
                    ],
                    key=rank,
                )
    if any(len(v) < (50 if k[0] == "dev" else 100) for k, v in buckets.items()):
        raise ValueError("insufficient source/class/evidence-length strata")
    selected = []
    for block in range(12):
        selected.extend(
            sorted(
                [
                    dict(r, static_role="TRAIN360")
                    for label in (0, 1)
                    for t in TERTILES
                    for r in buckets["train", label, t][block * 5 : (block + 1) * 5]
                ],
                key=rank,
            )
        )
    for role, split, begin, end in (("CAL240", "train", 60, 100), ("TEST300", "dev", 0, 50)):
        selected.extend(
            sorted(
                [
                    dict(r, static_role=role)
                    for label in (0, 1)
                    for t in TERTILES
                    for r in buckets[split, label, t][begin:end]
                ],
                key=rank,
            )
        )
    test = [r for r in selected if r["static_role"] == "TEST300"]
    balance: Json = dict(
        band_chars=[120, 450],
        tertile_upper_cutpoints_chars=cuts,
        cutpoint_basis="label-independent eligible official dev lengths; shared across roles",
        claim_len_auroc=auc([r["_label"] for r in test], [len(r["claim"]) for r in test]),
        evidence_len_auroc=auc([r["_label"] for r in test], [len(r["evidence"]) for r in test]),
        per_role_class_tertile_counts={
            role: {
                str(y): dict(
                    Counter(
                        r["evidence_length_tertile"]
                        for r in selected
                        if r["static_role"] == role and r["_label"] == y
                    )
                )
                for y in (0, 1)
            }
            for role in ("TRAIN360", "CAL240", "TEST300")
        },
    )
    if not all(0.42 < balance[k] < 0.58 for k in ("claim_len_auroc", "evidence_len_auroc")):
        raise ValueError("length shortcut balance failed; no resampling allowed")
    progress(
        f"split_sampling after n={len(selected)} length_aurocs={balance['claim_len_auroc']},{balance['evidence_len_auroc']}"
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
    ], balance


def protocol() -> Json:
    """Preregister comparisons and error budgets before any evaluator materialization."""
    return dict(
        seed=SEED,
        primary="localized_contrastive_energy",
        comparator="probability_length_rich",
        energy_definition="E(y|ctx) - E(y)",
        temporal_arms=["temporal_bipartite_energy", "temporal_bipartite_prob_control"],
        templates=dict(
            conditional="Evidence:\n{evidence}\n\nClaim:\n{claim}",
            unconditional="Claim:\n{claim}",
            add_bos=False,
            special=False,
            max_tokens=500,
            L_pad=512,
        ),
        selection=dict(
            rank="ascending SHA256(9927:rank:<item_id>:<cid>)",
            train_prefix_rows=15000,
            dev="entire official dev",
            tertiles="eligible dev evidence lengths, shared cutpoints; no labels",
            roles="0:360 TRAIN360;360:600 CAL240 from train;600:900 TEST300 from dev",
            strata="60/40/50 per class per tertile; no resampling on AUROC",
            exposure="all Exp9738..9914 roster copies except authenticated zero-forward Exp9843",
        ),
        annotation_boundary=dict(
            source_annotations_accessed_for_stratification=True,
            scope="roles sealed before evaluator materialization only; trusted sampler reads source annotations",
            release="evaluator-only after feature/head/threshold commitments; no feedback to consumers",
        ),
        cross_regime_transfer=dict(
            source_authorities=[9894, 9838],
            contrast="V835 HaluEval Summ extrinsic versus V831 FEVER SUPPORTS/REFUTES intrinsic; frozen source heads on same NLI-FEVER TEST300",
            target_certificate_claimed=False,
        ),
        pure_cal240=dict(
            fitting="TRAIN360 OOF only; freeze heads, transforms and threshold candidates before CAL240; TEST300 once",
            fst_cp=dict(
                name="Pure-CAL240 Primary-First FST-CP",
                q_start=0.15,
                n_min=29,
                alpha=0.10,
                delta_primary=0.05,
                quantile_step=0.05,
                rule="ascending TRAIN OOF thresholds; CAL accepted n,k; UCB=1 if n=0 or k=n else beta.isf(.05,k+1,n-k); n>=29 and UCB<=.10; stop first failure, no skipping",
                multiplicity="primary only confirmatory; other heads/alphas diagnostic",
            ),
        ),
        hg_crc=dict(
            groups=list(TERTILES),
            covariate="evidence_length_tertile",
            alpha=0.10,
            delta_per_group=0.05 / 3,
            plan="TRAIN-frozen family, CAL240 group calibration, TEST300 once; report exchangeability assumptions",
            diagnostic_only=True,
        ),
        ds_cp=dict(
            plan="TRAIN-frozen thresholds; pure CAL240 covariate-proximity reweighting; frozen TEST300; report shift assumptions",
            diagnostic_only=True,
        ),
        csa=dict(
            plan="TRAIN-frozen scores; CAL240 faithful null item p=(1+count(null score>=test))/121; BH and e-BH families separately; report exchangeability/PRDS/e-value assumptions",
            diagnostic_only=True,
        ),
        e_closure=dict(
            plan="TRAIN-frozen bounded loss and valid e-values; CAL240 calibration; TEST300 once; marginal expected loss only",
            diagnostic_only=True,
        ),
        bootstrap=dict(seed=SEED, draws=10000, unit="unique cid", paired=True),
        scientific_efficacy_measured=False,
        target_certificate_claimed=False,
        verifier_is_oracle=False,
    )


def target_model(ref: Json) -> Json:
    """Vocabulary metadata is provenance, never evidence of a model forward pass."""
    return previous.target_model(ref) | dict(sha256=MODEL_SHA256)


def public_rows(selected: list[Json]) -> list[Json]:
    """An allowlist keeps source labels from escaping through later metadata additions."""
    return [{k: r[k] for k in sorted(PUBLIC_FIELDS)} for r in selected]


def labels(selected: list[Json]) -> list[Json]:
    """Convert trusted sampling annotations to evaluator rows only after public sealing."""
    return [
        dict(
            item_id=r["item_id"],
            cid=r["cid"],
            label=r["_label"],
            fever_gold_label=r["_gold"],
            evidence_length_tertile=r["evidence_length_tertile"],
        )
        for r in selected
    ]


def validate_public(rows: list[Json]) -> None:
    """Reject drift in independence, roles, literal prompts and matching answer slices."""
    if any(set(r) != PUBLIC_FIELDS for r in rows):
        raise ValueError("public schema leakage")
    if len(rows) != 900 or any(
        len({r[k] for r in rows}) != 900
        for k in ("cid", "claim_sha256", "evidence_sha256", "item_id")
    ):
        raise ValueError("public independence drift")
    for i, r in enumerate(rows):
        if (
            r["selection_order"] != i
            or r["shard"] != "ABC"[i // 300]
            or r["static_role"] != ("TRAIN360" if i < 360 else "CAL240" if i < 600 else "TEST300")
            or r["source_split"] != ("train" if i < 600 else "dev")
            or r["stream_order"] != (i if i < 360 else None)
            or r["stream_block"] != (i // 30 if i < 360 else None)
        ):
            raise ValueError("public role drift")
        a, b = r["answer_start"], r["answer_start_uncond"]
        if not (
            0 < a < r["answer_end"] == len(r["tokens_cond"]) == r["total_tokens_cond"] <= 500
            and 0
            < b
            < r["answer_end_uncond"]
            == len(r["tokens_uncond"])
            == r["total_tokens_uncond"]
            <= 500
            and r["tokens_cond"][a:] == r["tokens_uncond"][b:]
            and r["answer_token_count"] == len(r["tokens_cond"]) - a
            and len(r["claim"]) >= 15
            and 120 <= len(r["evidence"]) <= 450
            and r["claim_sha256"] == g.hash_value(normalized(r["claim"]))
            and r["evidence_sha256"] == g.hash_value(normalized(r["evidence"]))
            and r["conditional_prompt"]
            == "Evidence:\n" + r["evidence"] + "\n\nClaim:\n" + r["claim"]
            and r["unconditional_prompt"] == "Claim:\n" + r["claim"]
        ):
            raise ValueError("public prompt/token drift")


def reductions(rows: list[Json], inv: Json) -> Json:
    """Derive headline counts from the actual public units rather than handwritten totals."""
    ids = {r["item_id"] for r in rows}
    return dict(
        item_count=len(rows),
        unique_cid_count=len({r["cid"] for r in rows}),
        unique_claim_count=len({r["claim_sha256"] for r in rows}),
        unique_evidence_count=len({r["evidence_sha256"] for r in rows}),
        split_counts=dict(Counter(r["static_role"] for r in rows)),
        exposure_overlap_count=len(ids & set(inv["overlap_item_ids"])),
        cross_split_overlap_count=len(ids & set(inv["cross_split_item_ids"])),
        public_roster_contains_no_labels=all(set(r) == PUBLIC_FIELDS for r in rows),
        max_total_tokens=max(r[f"total_tokens_{s}"] for r in rows for s in ("cond", "uncond")),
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
                evidence_length_tertile=r["evidence_length_tertile"],
            )
            for r in rows
        ],
    )


def build(
    root: Path, raw: Path, sources: dict[str, Path], model_path: Path, factory: Any = None
) -> Json:
    """Seal durable public commitments before exclusively creating the evaluator vault."""
    clean, inv, excluded = admission(root, sources, model_path, factory)
    selected, balance = partition(clean)
    rows = public_rows(selected)
    validate_public(rows)
    progress("vault_sealing before public_roles")
    refs = dict(
        public_roster_reference=g.write_json(raw / "public_roster.json", dict(rows=rows)),
        protocol_reference=g.write_json(raw / "protocol.json", protocol()),
    )
    for shard in "ABC":
        refs[f"shard_{shard}_reference"] = g.write_json(
            raw / f"shard_{shard}.json", dict(rows=[r for r in rows if r["shard"] == shard])
        )
    sealed_ns = time.monotonic_ns()
    refs["role_seal_reference"] = g.write_json(
        raw / "role_seal.json", dict(refs, roles_sealed_timestamp_ns=sealed_ns)
    )
    materialized_ns = time.monotonic_ns()
    metadata = dict(
        public_roster_sha256=refs["public_roster_reference"]["sha256"],
        protocol_sha256=refs["protocol_reference"]["sha256"],
        role_seal_sha256=refs["role_seal_reference"]["sha256"],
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
        source_references={s: g.reference(p) for s, p in sources.items()},
        model_reference=model_ref,
        target_model=target_model(model_ref),
        contract_reference=g.reference(CONTRACT),
        excluded_unevaluated_authority_reference=g.reference(EXCLUDED),
        excluded_counts=excluded,
        eligible_counts=dict(Counter(r["source_split"] for r in clean)),
        evidence_length_band_balance_summary=balance,
        vault_metadata=metadata,
        roles_sealed_timestamp_ns=sealed_ns,
        label_materialization_timestamp_ns=materialized_ns,
        roles_sealed_before_label_access=sealed_ns < materialized_ns,
        roles_sealed_before_label_access_scope=protocol()["annotation_boundary"]["scope"],
        source_annotations_accessed_for_stratification=True,
        evaluator_labels_unopened=True,
        gate_policy=GATE_POLICY,
    )


def verify_work(work: Json, factory: Any = None) -> bool:
    """Reconstruct expected vault bytes from sources without opening the retained vault."""
    progress("cold_replay before")
    rows = g.read_reference(work["public_roster_reference"])["rows"]
    validate_public(rows)
    if g.read_reference(work["protocol_reference"]) != protocol() or work[
        "target_model"
    ] != target_model(work["model_reference"]):
        raise ValueError("protocol/tokenizer drift")
    seal = g.read_reference(work["role_seal_reference"])
    public_refs = [
        "public_roster_reference",
        "protocol_reference",
        *[f"shard_{s}_reference" for s in "ABC"],
    ]
    if not (
        seal["roles_sealed_timestamp_ns"]
        == work["roles_sealed_timestamp_ns"]
        < work["label_materialization_timestamp_ns"]
        and all(seal[k] == work[k] for k in public_refs)
        and work["roles_sealed_before_label_access"]
    ):
        raise ValueError("role seal chronology drift")
    clean, inv, excluded = admission(
        Path(work["root"]),
        {s: Path(ref["path"]) for s, ref in work["source_references"].items()},
        Path(work["model_reference"]["path"]),
        factory,
    )
    selected, balance = partition(clean)
    if (
        rows != public_rows(selected)
        or inv != g.read_reference(work["inventory_reference"])
        or excluded != work["excluded_counts"]
        or balance != work["evidence_length_band_balance_summary"]
        or any(work[k] != v for k, v in reductions(rows, inv).items())
        or work["contract_reference"] != g.reference(CONTRACT)
        or work["excluded_unevaluated_authority_reference"] != g.reference(EXCLUDED)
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
        role_seal_sha256=work["role_seal_reference"]["sha256"],
    )
    blob = f.vault_blob(dict(metadata, rows=labels(selected)))
    ref = work["evaluator_labels_reference"]
    stat = Path(ref["path"]).stat()
    if (
        work["vault_metadata"] != metadata
        or ref["sha256"] != "sha256:" + hashlib.sha256(blob).hexdigest()
        or g.read_reference(work["vault_sidecar_reference"]) != ref
        or stat.st_size != len(blob)
        or stat.st_mode & 0o222
        or Path(work["vault_sidecar_reference"]["path"]).stat().st_mode & 0o222
    ):
        raise ValueError("private evaluator vault drift")
    progress(
        "cold_replay after identical_roster_protocol_shards_vault_hashes=true vault_unopened=true"
    )
    return True
